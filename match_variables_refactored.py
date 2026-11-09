"""ATUS -> ACS variable matching (V4).

Builds a ranked list of candidate ACS variables for each ATUS variable so a
human can review them. It does NOT harmonize variables automatically.

Pipeline
    1. Load the ATUS and ACS (household + person) data dictionaries (.rds).
    2. Classify each variable into a rough domain; drop ATUS time-use variables.
    3. Retrieve top-K ACS candidates per ATUS variable with a bi-encoder.
    4. Rerank with a cross-encoder + harmonization heuristics + reciprocal check.
    5. Label each pair with a match_type and export review files.

Usage
    python match_variables.py --repo-root ../fusionData
"""

from __future__ import annotations

import argparse
import hashlib
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pyreadr
from sentence_transformers import CrossEncoder, SentenceTransformer

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

BI_ENCODER_MODEL = "sentence-transformers/all-mpnet-base-v2"
CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

RETRIEVAL_TOP_K = 25  # candidates retrieved per ATUS variable
FINAL_TOP_K = 5  # candidates kept after reranking

ATUS_PATTERN = "survey-processed/**/ATUS_2015-2019_H_dictionary.rds"
ACS_H_PATTERN = "survey-processed/**/ACS_2019_H_dictionary.rds"
ACS_P_PATTERN = "survey-processed/**/ACS_2019_P_dictionary.rds"

SCRIPT_DIR = Path(__file__).resolve().parent
CACHE_DIR = SCRIPT_DIR / ".cache" / "embeddings"

MATCH_TYPE_ORDER = {
    "exact_match": 1,
    "close_match": 2,
    "derived_match": 3,
    "partial_overlap": 4,
    "weak_related": 5,
    "no_match": 6,
}

# ---------------------------------------------------------------------------
# Compiled patterns (compiled once instead of on every call)
# ---------------------------------------------------------------------------

DOMAIN_RULES = [
    ("geography", re.compile(r"region|division|state|county|fips|census")),
    ("demographic", re.compile(r"sex|gender|age|race|hispanic|citizen|citizenship|marital|spouse|partner")),
    ("labor", re.compile(r"employ|labor|labour|work|job|class of worker|occupation|industry|earn|wage|income")),
    ("household", re.compile(r"household|family|children|child|parent|relationship|persons|people")),
    ("housing", re.compile(r"telephone|internet|computer|housing|rent|bedroom|rooms|fuel|vehicle|mortgage|property")),
    ("time_use", re.compile(r"^t\d{8}$|activity|diary|total time|minutes|hours|where_|with_|who_|at_home|away_from_home")),
    ("derived", re.compile(r"derived|summary|index|score|flag")),
]

COMPATIBLE_DOMAINS = {
    ("demographic", "household"),
    ("household", "demographic"),
    ("labor", "demographic"),
    ("demographic", "labor"),
    ("housing", "household"),
    ("household", "housing"),
}

ATUS_DROP_PATTERNS = [
    re.compile(p)
    for p in [r"^t\d{8}$", r"^t_", r"total time", r"with child present", r"n\.e\.c\.", r"alone$", r"diary", r"activity"]
]

UNIVERSE_RULES = {
    "employed": re.compile(r"employed|at work|has job|class of worker"),
    "unemployed": re.compile(r"unemployed|looking for work"),
    "labor_force": re.compile(r"labor force|lf"),
    "child": re.compile(r"child|children|under 18|< 18"),
    "spouse_partner": re.compile(r"spouse|partner|married"),
    "immigrant": re.compile(r"immigrant|foreign born|citizenship|year of entry|naturalization"),
    "disabled": re.compile(r"disability|difficulty|disabled"),
    "household": re.compile(r"household|family|persons in household"),
    "housing_unit": re.compile(r"house|apartment|housing unit|renter|owner"),
}

BAD_ACS_PATTERNS = [
    re.compile(p)
    for p in [r"^serial", r"^repw", r"^pwgt", r"^wgt", r"weight", r"puma", r"adjinc", r"id$", r"flag"]
]

VALUE_NOISE_TERMS = [
    "respondent refused to answer",
    "respondent didn't know",
    "don't know",
    "refused",
    "blank",
    "missing",
    "not in universe",
]

STOPWORDS = frozenset(
    {
        "the", "a", "an", "of", "to", "in", "for", "and", "or", "is", "are",
        "this", "that", "with", "without", "total", "time", "respondent",
        "household", "person", "number", "yes", "no", "min", "median",
        "mean", "max", "variable", "description", "categories", "type", "level",
    }
)
TOKEN_RE = re.compile(r"[a-z0-9]+")


# ---------------------------------------------------------------------------
# Loading and text cleaning
# ---------------------------------------------------------------------------


def load_dictionary(repo_root: Path, pattern: str) -> pd.DataFrame:
    matches = sorted(repo_root.glob(pattern))
    if not matches:
        raise FileNotFoundError(f"No file found for: {repo_root / pattern}")
    if len(matches) > 1:
        print(f"Warning: {len(matches)} files match {pattern}; using {matches[0]}")

    path = matches[0]
    print(f"Loading: {path}")
    df = next(iter(pyreadr.read_r(str(path)).values()))
    print(f"Loaded {len(df)} variables.")
    return df


def clean_text(x) -> str:
    if pd.isna(x):
        return ""
    return str(x).replace("\n", " ").strip()


def is_numeric_summary(values: str) -> bool:
    text = values.lower()
    return all(word in text for word in ("min:", "median:", "mean:", "max:"))


def clean_values_for_matching(values: str) -> str:
    # Numeric summaries create fake similarity, so exclude them from matching.
    if is_numeric_summary(values):
        return ""
    lowered = values.lower()
    for term in VALUE_NOISE_TERMS:
        lowered = lowered.replace(term, "")
    return lowered


def token_set(text: str) -> frozenset[str]:
    return frozenset(t for t in TOKEN_RE.findall(clean_text(text).lower()) if t not in STOPWORDS and len(t) > 1)


def jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


# ---------------------------------------------------------------------------
# Per-variable features (computed ONCE per variable, not once per pair)
# ---------------------------------------------------------------------------


def classify_domain(variable: str, description: str) -> str:
    text = f"{variable} {description}".lower()
    for domain, pattern in DOMAIN_RULES:
        if pattern.search(text):
            return domain
    return "other"


def extract_universe_tags(description: str, values: str) -> frozenset[str]:
    text = f"{description} {values}".lower()
    return frozenset(tag for tag, pattern in UNIVERSE_RULES.items() if pattern.search(text))


def should_drop_atus_variable(variable: str, description: str, domain: str) -> bool:
    text = f"{variable} {description}".lower()
    return domain == "time_use" or any(p.search(text) for p in ATUS_DROP_PATTERNS)


def is_bad_acs_variable(variable: str) -> bool:
    name = variable.lower()
    return any(p.search(name) for p in BAD_ACS_PATTERNS)


def build_match_text(rec: dict) -> str:
    parts = [
        f"variable name: {rec['variable_clean']}",
        f"description: {rec['description_clean']}",
        f"categories: {rec['values_clean']}",
        f"type: {rec['type_clean']}",
        f"level: {rec['respondent_clean']}",
        f"domain: {rec['domain']}",
    ]
    return " | ".join(p for p in parts if p.strip())


def featurize(df: pd.DataFrame) -> list[dict]:
    """Turn a dictionary DataFrame into a list of dicts with all derived features."""
    records = []
    for row in df.to_dict("records"):
        variable = clean_text(row["variable"])
        description = clean_text(row["description"])
        values = clean_text(row["values"])
        vtype = clean_text(row["type"])
        values_clean = clean_values_for_matching(values)

        rec = {
            **row,  # keep survey / vintage / respondent etc.
            "variable": row["variable"],
            "description": row["description"],
            "variable_clean": variable,
            "description_clean": description,
            "values_raw": values,
            "values_clean": values_clean,
            "type": row["type"],
            "respondent": row["respondent"],
            "domain": classify_domain(variable, description),
            "universe_tags": extract_universe_tags(description, values),
            "is_categorical": vtype.lower() in {"fct", "ord", "chr"},
            "type_clean": vtype,
            "respondent_clean": clean_text(row["respondent"]),
            "desc_tokens": token_set(description),
            "name_tokens": token_set(variable),
            "value_tokens": token_set(values_clean),
            "is_bad_acs": is_bad_acs_variable(variable),
        }
        rec["match_text"] = build_match_text(rec)
        records.append(rec)
    return records


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


def universe_penalty(donor: dict, acs: dict) -> tuple[float, str]:
    d, a = donor["universe_tags"], acs["universe_tags"]
    if not d and not a:
        return 0.0, ""
    shared = d & a
    if shared:
        return 0.0, f"compatible universe tags: {sorted(shared)}"
    return -0.12, f"universe mismatch: donor={sorted(d)}, acs={sorted(a)}"


def heuristic_score(donor: dict, acs: dict) -> tuple[float, str]:
    """Harmonization-aware score added on top of semantic similarity."""
    score = 0.0
    reasons = []

    dd, ad = donor["domain"], acs["domain"]
    if dd != ad and (dd, ad) not in COMPATIBLE_DOMAINS:
        score -= 0.35
        reasons.append(f"incompatible domains: {dd} vs {ad} -0.350")
    elif dd == ad:
        score += 0.10
        reasons.append(f"same domain: {dd} +0.100")
    else:
        score += 0.03
        reasons.append(f"related domains: {dd} vs {ad} +0.030")

    label_overlap = jaccard(donor["desc_tokens"], acs["desc_tokens"])
    if label_overlap > 0:
        boost = 0.30 * label_overlap
        score += boost
        reasons.append(f"label overlap +{boost:.3f}")

    name_overlap = jaccard(donor["name_tokens"], acs["name_tokens"])
    if name_overlap > 0:
        boost = 0.25 * name_overlap
        score += boost
        reasons.append(f"variable-name overlap +{boost:.3f}")

    if donor["is_categorical"] and acs["is_categorical"]:
        level_overlap = jaccard(donor["value_tokens"], acs["value_tokens"])
        if level_overlap > 0:
            boost = 0.25 * level_overlap
            score += boost
            reasons.append(f"category overlap +{boost:.3f}")

    if donor["type_clean"] == acs["type_clean"]:
        score += 0.03
        reasons.append("same type +0.030")

    if donor["respondent_clean"] == acs["respondent_clean"]:
        score += 0.03
        reasons.append("same respondent level +0.030")

    penalty, universe_reason = universe_penalty(donor, acs)
    score += penalty
    if universe_reason:
        reasons.append(universe_reason + (f" {penalty:.3f}" if penalty < 0 else ""))

    if acs["is_bad_acs"]:
        score -= 0.30
        reasons.append("penalized ID/weight/geography-like ACS variable -0.300")

    return score, "; ".join(reasons)


def classify_match_type(row) -> str:
    """Convert continuous scores into conservative human-review categories."""
    if not row["reciprocal_top_k"]:
        return "no_match" if row["final_score"] < 0.65 else "weak_related"

    sim, final = row["embedding_similarity"], row["final_score"]
    if sim >= 0.88 and final >= 1.10:
        return "exact_match"
    if sim >= 0.75 and final >= 0.90:
        return "close_match"
    if sim >= 0.65 and final >= 0.80:
        return "derived_match"
    if sim >= 0.55 and final >= 0.70:
        return "partial_overlap"
    if sim >= 0.45:
        return "weak_related"
    return "no_match"


# ---------------------------------------------------------------------------
# Embeddings (cached) and retrieval
# ---------------------------------------------------------------------------


def encode_cached(model: SentenceTransformer, model_name: str, texts: list[str], label: str) -> np.ndarray:
    """Encode texts, reusing a disk cache keyed by model name + text content."""
    key = hashlib.sha256((model_name + "\x00" + "\x00".join(texts)).encode("utf-8")).hexdigest()[:24]
    path = CACHE_DIR / f"{key}.npy"
    if path.exists():
        print(f"Using cached {label} embeddings: {path.name}")
        return np.load(path)

    print(f"Generating {label} embeddings...")
    emb = model.encode(texts, normalize_embeddings=True, show_progress_bar=True, batch_size=64)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.save(path, emb)
    return emb


def top_k_indices(sim: np.ndarray, k: int, axis: int) -> np.ndarray:
    """Indices of the k largest entries along `axis` (unordered), via partial sort."""
    k = min(k, sim.shape[axis])
    idx = np.argpartition(-sim, k - 1, axis=axis)
    return idx[:, :k] if axis == 1 else idx[:k, :]


def reciprocal_mask(sim: np.ndarray, k: int) -> np.ndarray:
    """mask[d, a] is True if donor d is among the top-k donors for ACS variable a."""
    top_donors = top_k_indices(sim, k, axis=0)  # (k, n_acs)
    mask = np.zeros(sim.shape, dtype=bool)
    cols = np.broadcast_to(np.arange(sim.shape[1]), top_donors.shape)
    mask[top_donors, cols] = True
    return mask


# ---------------------------------------------------------------------------
# Candidate generation
# ---------------------------------------------------------------------------


def build_candidates(donors: list[dict], receivers: list[dict], args) -> pd.DataFrame:
    print("\nLoading bi-encoder model...")
    bi_encoder = SentenceTransformer(BI_ENCODER_MODEL)
    donor_emb = encode_cached(bi_encoder, BI_ENCODER_MODEL, [d["match_text"] for d in donors], "ATUS")
    receiver_emb = encode_cached(bi_encoder, BI_ENCODER_MODEL, [r["match_text"] for r in receivers], "ACS")

    print("\nComputing cosine similarity...")
    sim = donor_emb @ receiver_emb.T  # embeddings are L2-normalized, so dot product == cosine
    recip = reciprocal_mask(sim, RETRIEVAL_TOP_K)

    # Retrieval: top-K ACS candidates per donor, ordered best-first (deterministic).
    cand_idx = top_k_indices(sim, RETRIEVAL_TOP_K, axis=1)
    order = np.argsort(-np.take_along_axis(sim, cand_idx, axis=1), axis=1, kind="stable")
    cand_idx = np.take_along_axis(cand_idx, order, axis=1)

    print("\nLoading cross-encoder reranker...")
    cross_encoder = CrossEncoder(CROSS_ENCODER_MODEL)

    # One batched call for ALL pairs instead of one tiny call per donor.
    pairs = [(donors[i]["match_text"], receivers[j]["match_text"]) for i in range(len(donors)) for j in cand_idx[i]]
    print(f"\nScoring {len(pairs)} candidate pairs with the cross-encoder...")
    cross_scores = np.asarray(cross_encoder.predict(pairs, batch_size=args.batch_size, show_progress_bar=True))
    cross_scores = cross_scores.reshape(cand_idx.shape)

    rows = []
    for i, donor in enumerate(donors):
        candidates = []
        for pos, j in enumerate(cand_idx[i]):
            acs = receivers[j]
            embedding_score = float(sim[i, j])
            cross_score = float(cross_scores[i, pos])
            h_score, reason = heuristic_score(donor, acs)
            is_recip = bool(recip[i, j])
            reciprocal_bonus = 0.10 if is_recip else -0.05
            # Cross-encoder scores are not cosine values, so scale lightly.
            cross_component = cross_score / 10.0
            final_score = embedding_score + h_score + reciprocal_bonus + cross_component

            candidates.append(
                {
                    "donor_survey": donor["survey"],
                    "donor_year": donor["vintage"],
                    "donor_level": donor["respondent"],
                    "donor_domain": donor["domain"],
                    "donor_var": donor["variable"],
                    "donor_label": donor["description"],
                    "donor_type": donor["type"],
                    "donor_levels": donor["values_raw"],
                    "acs_year": acs["vintage"],
                    "acs_level": acs["respondent"],
                    "acs_domain": acs["domain"],
                    "acs_var": acs["variable"],
                    "acs_label": acs["description"],
                    "acs_type": acs["type"],
                    "acs_levels": acs["values_raw"],
                    "embedding_similarity": round(embedding_score, 4),
                    "cross_encoder_score": round(cross_score, 4),
                    "cross_component": round(cross_component, 4),
                    "heuristic_score": round(h_score, 4),
                    "reciprocal_top_k": is_recip,
                    "reciprocal_bonus": reciprocal_bonus,
                    "final_score": round(final_score, 4),
                    "possible_match_reason": reason,
                    "review_status": "",
                    "manual_match": "",
                    "review_notes": "",
                }
            )

        candidates.sort(key=lambda r: r["final_score"], reverse=True)
        for rank, row in enumerate(candidates[:FINAL_TOP_K], start=1):
            row["rank"] = rank
            rows.append(row)

    results = pd.DataFrame(rows)
    results["match_type"] = results.apply(classify_match_type, axis=1)
    results["match_type_order"] = results["match_type"].map(MATCH_TYPE_ORDER)
    return results


# ---------------------------------------------------------------------------
# Gold-pair handling
# ---------------------------------------------------------------------------


def norm(series: pd.Series) -> pd.Series:
    return series.astype(str).str.lower().str.strip()


def load_gold(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        print(f"\nNo manual gold-pair file found at {path}. Gold highlighting skipped.")
        return None
    gold = pd.read_csv(path)
    gold["donor_var_clean"] = norm(gold["donor_var"])
    gold["acs_var_clean"] = norm(gold["acs_var"])
    return gold.drop_duplicates(["donor_var_clean", "acs_var_clean"]).reset_index(drop=True)


def attach_gold(results: pd.DataFrame, gold: pd.DataFrame | None) -> pd.DataFrame:
    results["donor_var_clean"] = norm(results["donor_var"])
    results["acs_var_clean"] = norm(results["acs_var"])
    results["already_gold_pair"] = False
    results["gold_acs_var"] = ""
    results["gold_pair_found_for_donor"] = False

    if gold is not None:
        gold_pairs = set(zip(gold["donor_var_clean"], gold["acs_var_clean"]))
        donor_to_gold = gold.groupby("donor_var_clean")["acs_var_clean"].agg(lambda x: "; ".join(sorted(set(x)))).to_dict()

        results["already_gold_pair"] = [
            (d, a) in gold_pairs for d, a in zip(results["donor_var_clean"], results["acs_var_clean"])
        ]
        results["gold_acs_var"] = results["donor_var_clean"].map(donor_to_gold).fillna("")
        results["gold_pair_found_for_donor"] = results.groupby("donor_var_clean")["already_gold_pair"].transform("any")

    results["review_status"] = results["already_gold_pair"].map({True: "already_gold", False: ""})
    return results


REVIEW_COLUMNS = [
    "review_status", "already_gold_pair", "gold_acs_var", "gold_pair_found_for_donor",
    "manual_match", "review_notes",
    "donor_var", "donor_label", "donor_domain", "donor_level", "donor_type",
    "rank", "match_type",
    "acs_var", "acs_label", "acs_domain", "acs_level", "acs_type",
    "heuristic_score", "final_score", "embedding_similarity", "cross_encoder_score",
    "reciprocal_top_k", "possible_match_reason",
]  # fmt: skip


def export_results(results: pd.DataFrame, gold: pd.DataFrame | None, scored_donors: set[str], out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)

    cols = [c for c in REVIEW_COLUMNS if c in results.columns]
    review = results.sort_values(
        ["donor_domain", "donor_var", "already_gold_pair", "match_type_order", "heuristic_score", "final_score", "rank"],
        ascending=[True, True, False, True, False, False, True],
    )[cols]

    strong = results["match_type"].isin(["exact_match", "close_match", "derived_match"])
    new_candidates = results[~results["already_gold_pair"] & strong].copy()

    if gold is not None:
        captured = set(
            zip(
                results.loc[results["already_gold_pair"], "donor_var_clean"],
                results.loc[results["already_gold_pair"], "acs_var_clean"],
            )
        )
        gold = gold.copy()
        gold["captured_in_model_top5"] = [(d, a) in captured for d, a in zip(gold["donor_var_clean"], gold["acs_var_clean"])]
        gold["donor_was_scored"] = gold["donor_var_clean"].isin(scored_donors)
        missed = gold[~gold["captured_in_model_top5"]].copy()
    else:
        missed = pd.DataFrame()

    paths = {
        "review": out_dir / "review_top5_grouped.csv",
        "missed": out_dir / "gold_pairs_missed.csv",
        "new": out_dir / "model_new_candidates.csv",
        "debug": out_dir / "full_top5_debug.csv",
    }
    review.to_csv(paths["review"], index=False)
    missed.to_csv(paths["missed"], index=False)
    new_candidates.to_csv(paths["new"], index=False)
    results.to_csv(paths["debug"], index=False)

    print(f"\nRun folder: {out_dir}")
    for name, path in paths.items():
        print(f"Saved {name}: {path}")

    print("\nMatch type counts:")
    print(results["match_type"].value_counts())

    if gold is not None:
        scored = gold[gold["donor_was_scored"]]
        print("\nGold-pair check:")
        print(f"Gold pairs total (deduplicated): {len(gold)}")
        print(f"  ...whose ATUS variable was scored (not filtered out): {len(scored)}")
        print(f"  ...captured in model top {FINAL_TOP_K}: {int(scored['captured_in_model_top5'].sum())}")
        print(f"  ...missed: {int((~scored['captured_in_model_top5']).sum())}")

    return review


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo-root", type=Path, default=Path("../fusionData"), help="Path to the fusionData repo.")
    p.add_argument("--gold", type=Path, default=SCRIPT_DIR / "data" / "manual_gold_pairs.csv",
                   help="CSV with columns donor_var, acs_var (optional).")  # fmt: skip
    p.add_argument("--output-dir", type=Path, default=SCRIPT_DIR / "outputs", help="Base folder for run_<timestamp>/ output.")
    p.add_argument("--batch-size", type=int, default=64, help="Cross-encoder batch size.")
    return p.parse_args()


def main():
    args = parse_args()
    out_dir = args.output_dir / f"run_{datetime.now():%Y%m%d_%H%M%S}"

    atus_df = load_dictionary(args.repo_root, ATUS_PATTERN)
    acs_df = pd.concat(
        [load_dictionary(args.repo_root, ACS_H_PATTERN), load_dictionary(args.repo_root, ACS_P_PATTERN)],
        ignore_index=True,
    )

    atus_all = featurize(atus_df)
    donors = [
        r for r in atus_all
        if not should_drop_atus_variable(clean_text(r["variable"]), clean_text(r["description"]), r["domain"])
    ]  # fmt: skip
    receivers = featurize(acs_df)
    print(f"\nFiltered ATUS variables: {len(atus_all)} -> {len(donors)}")

    results = build_candidates(donors, receivers, args)

    gold = load_gold(args.gold)
    results = attach_gold(results, gold)
    scored_donors = set(norm(pd.Series([d["variable"] for d in donors])))
    review = export_results(results, gold, scored_donors, out_dir)

    print("\nTop 30 rows from review_top5_grouped:")
    print(review.head(30)[["review_status", "already_gold_pair", "gold_acs_var", "donor_var", "donor_label",
                           "rank", "acs_var", "acs_label", "match_type", "heuristic_score", "final_score"]])  # fmt: skip


if __name__ == "__main__":
    main()
