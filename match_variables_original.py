# V4: Statistical harmonization logic for ATUS -> ACS matching
# ------------------------------------------------------------
# Main upgrades from V3:
# 1. Adds variable-domain classification before matching.
# 2. Adds universe compatibility penalties.
# 3. Adds reciprocal matching logic.
# 4. Adds cross-encoder reranking after embedding retrieval.
# 5. Adds match_type labels: exact_match, close_match, derived_match,
#    partial_overlap, weak_related, no_match.
#
# Important framing:
# This script does NOT automatically harmonize variables.
# It creates a ranked candidate list for human review.

# Libraries and dependencies

from pathlib import Path
from datetime import datetime
import re

import pandas as pd
import pyreadr
from sentence_transformers import SentenceTransformer, CrossEncoder
from sklearn.metrics.pairwise import cosine_similarity


# Config

REPO_ROOT = Path("../fusionData")
BASE_OUTPUT_DIR = Path("outputs")
RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S")
OUTPUT_DIR = BASE_OUTPUT_DIR / f"run_{RUN_ID}"
GOLD_PATH = BASE_OUTPUT_DIR / "manual_gold_pairs.csv"

BI_ENCODER_MODEL = "sentence-transformers/all-mpnet-base-v2"
CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# Retrieve more candidates first, then rerank down.
RETRIEVAL_TOP_K = 25
FINAL_TOP_K = 5

ATUS_PATTERN = "survey-processed/**/ATUS_2015-2019_H_dictionary.rds"
ACS_H_PATTERN = "survey-processed/**/ACS_2019_H_dictionary.rds"
ACS_P_PATTERN = "survey-processed/**/ACS_2019_P_dictionary.rds"


# Basic loading / cleaning functions; helpers for domain classification and universe compatibility logic; and text processing for matching and scoring.

def load_dictionary(pattern):
    matches = list(REPO_ROOT.glob(pattern))

    if not matches:
        raise FileNotFoundError(f"No file found for: {pattern}")

    path = matches[0]
    print(f"Loading: {path}")

    result = pyreadr.read_r(str(path))
    df = next(iter(result.values()))

    print(f"Loaded {len(df)} variables.")
    return df


def clean_text(x):
    if pd.isna(x):
        return ""
    return str(x).replace("\n", " ").strip()


def is_numeric_summary(values):
    text = clean_text(values).lower()
    return all(word in text for word in ["min:", "median:", "mean:", "max:"])


def is_categorical(row):
    return clean_text(row["type"]).lower() in {"fct", "ord", "chr"}


def clean_values_for_matching(row):
    values = clean_text(row["values"])

    # Numeric summaries cause fake similarity, so exclude them from matching.
    if is_numeric_summary(values):
        return ""

    remove_terms = [
        "respondent refused to answer",
        "respondent didn't know",
        "don't know",
        "refused",
        "blank",
        "missing",
        "not in universe",
    ]

    lowered = values.lower()

    for term in remove_terms:
        lowered = lowered.replace(term, "")

    return lowered

# Domain classification

def classify_domain(row):
    """
    Classifies each variable into a rough harmonization domain.
    This prevents activity/time-use variables from being compared against
    ACS demographic or housing variables.
    """

    var = clean_text(row["variable"]).lower()
    label = clean_text(row["description"]).lower()
    text = f"{var} {label}"

    if re.search(r"region|division|state|county|fips|census", text):
        return "geography"

    if re.search(r"sex|gender|age|race|hispanic|citizen|citizenship|marital|spouse|partner", text):
        return "demographic"

    if re.search(r"employ|labor|labour|work|job|class of worker|occupation|industry|earn|wage|income", text):
        return "labor"

    if re.search(r"household|family|children|child|parent|relationship|persons|people", text):
        return "household"

    if re.search(r"telephone|internet|computer|housing|rent|bedroom|rooms|fuel|vehicle|mortgage|property", text):
        return "housing"

    if re.search(r"^t\d{8}$|activity|diary|total time|minutes|hours|where_|with_|who_|at_home|away_from_home", text):
        return "time_use"

    if re.search(r"derived|summary|index|score|flag", text):
        return "derived"

    return "other"


def domains_are_compatible(donor_domain, acs_domain):
    """
    Allows close domains but blocks clearly incompatible ones.
    """

    if donor_domain == acs_domain:
        return True

    compatible_pairs = {
        ("demographic", "household"),
        ("household", "demographic"),
        ("labor", "demographic"),
        ("demographic", "labor"),
        ("housing", "household"),
        ("household", "housing"),
    }

    return (donor_domain, acs_domain) in compatible_pairs


def should_drop_atus_variable(row):
    """
    Drops ATUS variables that are very unlikely to have ACS equivalents.
    This focuses the prototype on harmonizable survey metadata rather than
    ATUS activity-duration outcomes.
    """

    domain = classify_domain(row)
    var = clean_text(row["variable"]).lower()
    label = clean_text(row["description"]).lower()
    text = f"{var} {label}"

    drop_patterns = [
        r"^t\d{8}$",
        r"^t_",
        r"total time",
        r"with child present",
        r"n\.e\.c\.",
        r"alone$",
        r"diary",
        r"activity",
    ]

    return domain == "time_use" or any(re.search(p, text) for p in drop_patterns)

# Universe compatibility

def extract_universe_tags(row):
    """
    Extracts rough universe constraints from labels and values.
    These are not perfect, but they help detect when two variables describe
    similar concepts over different populations.
    """

    text = f"{clean_text(row['description'])} {clean_text(row['values'])}".lower()
    tags = set()

    rules = {
        "employed": r"employed|at work|has job|class of worker",
        "unemployed": r"unemployed|looking for work",
        "labor_force": r"labor force|lf",
        "child": r"child|children|under 18|< 18",
        "spouse_partner": r"spouse|partner|married",
        "immigrant": r"immigrant|foreign born|citizenship|year of entry|naturalization",
        "disabled": r"disability|difficulty|disabled",
        "household": r"household|family|persons in household",
        "housing_unit": r"house|apartment|housing unit|renter|owner",
    }

    for tag, pattern in rules.items():
        if re.search(pattern, text):
            tags.add(tag)

    return tags


def universe_penalty(donor_row, acs_row):
    """
    Penalizes pairs where one variable has a specific universe restriction and
    the other does not. Example: employed persons vs all persons.
    """

    donor_tags = extract_universe_tags(donor_row)
    acs_tags = extract_universe_tags(acs_row)

    if not donor_tags and not acs_tags:
        return 0.0, ""

    shared = donor_tags & acs_tags

    if shared:
        return 0.0, f"compatible universe tags: {sorted(shared)}"

    # If one side is specific and the other is generic, apply a moderate penalty.
    if donor_tags or acs_tags:
        return -0.12, f"universe mismatch: donor={sorted(donor_tags)}, acs={sorted(acs_tags)}"

    return 0.0, ""

# Text and token scoring

def build_match_text(row):
    values = clean_values_for_matching(row)
    domain = classify_domain(row)

    parts = [
        f"variable name: {clean_text(row['variable'])}",
        f"description: {clean_text(row['description'])}",
        f"categories: {values}",
        f"type: {clean_text(row['type'])}",
        f"level: {clean_text(row['respondent'])}",
        f"domain: {domain}",
    ]

    return " | ".join([p for p in parts if p.strip()])


def token_set(text):
    stopwords = {
        "the", "a", "an", "of", "to", "in", "for", "and", "or", "is", "are",
        "this", "that", "with", "without", "total", "time", "respondent",
        "household", "person", "number", "yes", "no", "min", "median",
        "mean", "max", "variable", "description", "categories", "type", "level"
    }

    tokens = re.findall(r"[a-z0-9]+", clean_text(text).lower())
    return set(t for t in tokens if t not in stopwords and len(t) > 1)


def token_overlap(a, b):
    a_tokens = token_set(a)
    b_tokens = token_set(b)

    if not a_tokens or not b_tokens:
        return 0.0

    return len(a_tokens & b_tokens) / len(a_tokens | b_tokens)


def is_bad_acs_variable(var_name):
    var_name = clean_text(var_name).lower()

    bad_patterns = [
        r"^serial",
        r"^repw",
        r"^pwgt",
        r"^wgt",
        r"weight",
        r"puma",
        r"adjinc",
        r"id$",
        r"flag",
    ]

    return any(re.search(pattern, var_name) for pattern in bad_patterns)


# Statistical harmonization scoring

def heuristic_score(donor_row, acs_row):
    """
    Adds harmonization-aware scoring beyond semantic similarity.
    """

    score = 0.0
    reasons = []

    donor_domain = donor_row["domain"]
    acs_domain = acs_row["domain"]

    if not domains_are_compatible(donor_domain, acs_domain):
        score -= 0.35
        reasons.append(f"incompatible domains: {donor_domain} vs {acs_domain} -0.350")
    elif donor_domain == acs_domain:
        score += 0.10
        reasons.append(f"same domain: {donor_domain} +0.100")
    else:
        score += 0.03
        reasons.append(f"related domains: {donor_domain} vs {acs_domain} +0.030")

    label_overlap = token_overlap(donor_row["description"], acs_row["description"])
    name_overlap = token_overlap(donor_row["variable"], acs_row["variable"])

    if label_overlap > 0:
        boost = 0.30 * label_overlap
        score += boost
        reasons.append(f"label overlap +{boost:.3f}")

    if name_overlap > 0:
        boost = 0.25 * name_overlap
        score += boost
        reasons.append(f"variable-name overlap +{boost:.3f}")

    if is_categorical(donor_row) and is_categorical(acs_row):
        level_overlap = token_overlap(
            clean_values_for_matching(donor_row),
            clean_values_for_matching(acs_row)
        )

        if level_overlap > 0:
            boost = 0.25 * level_overlap
            score += boost
            reasons.append(f"category overlap +{boost:.3f}")

    if clean_text(donor_row["type"]) == clean_text(acs_row["type"]):
        score += 0.03
        reasons.append("same type +0.030")

    if clean_text(donor_row["respondent"]) == clean_text(acs_row["respondent"]):
        score += 0.03
        reasons.append("same respondent level +0.030")

    penalty, universe_reason = universe_penalty(donor_row, acs_row)
    score += penalty

    if universe_reason:
        reasons.append(universe_reason + (f" {penalty:.3f}" if penalty < 0 else ""))

    if is_bad_acs_variable(acs_row["variable"]):
        score -= 0.30
        reasons.append("penalized ID/weight/geography-like ACS variable -0.300")

    return score, "; ".join(reasons)


def classify_match_type(row):
    """
    Converts continuous scores into human-review categories.
    These are intentionally conservative.
    """

    if not row["reciprocal_top_k"]:
        if row["final_score"] < 0.65:
            return "no_match"
        return "weak_related"

    if row["embedding_similarity"] >= 0.88 and row["final_score"] >= 1.10:
        return "exact_match"

    if row["embedding_similarity"] >= 0.75 and row["final_score"] >= 0.90:
        return "close_match"

    if row["embedding_similarity"] >= 0.65 and row["final_score"] >= 0.80:
        return "derived_match"

    if row["embedding_similarity"] >= 0.55 and row["final_score"] >= 0.70:
        return "partial_overlap"

    if row["embedding_similarity"] >= 0.45:
        return "weak_related"

    return "no_match"


# Load data

atus_df = load_dictionary(ATUS_PATTERN)
acs_h_df = load_dictionary(ACS_H_PATTERN)
acs_p_df = load_dictionary(ACS_P_PATTERN)

acs_df = pd.concat([acs_h_df, acs_p_df], ignore_index=True)

original_atus_count = len(atus_df)

atus_df["domain"] = atus_df.apply(classify_domain, axis=1)
acs_df["domain"] = acs_df.apply(classify_domain, axis=1)

atus_df = atus_df[
    ~atus_df.apply(should_drop_atus_variable, axis=1)
].reset_index(drop=True)

print(f"\nFiltered ATUS variables: {original_atus_count} -> {len(atus_df)}")

atus_df["match_text"] = atus_df.apply(build_match_text, axis=1)
acs_df["match_text"] = acs_df.apply(build_match_text, axis=1)

donor_df = atus_df.reset_index(drop=True).copy()
receiver_df = acs_df.reset_index(drop=True).copy()



# Bi-encoder retrieval

print("\nLoading bi-encoder model...")
bi_encoder = SentenceTransformer(BI_ENCODER_MODEL)

print("\nGenerating ATUS embeddings...")
donor_embeddings = bi_encoder.encode(
    donor_df["match_text"].tolist(),
    normalize_embeddings=True,
    show_progress_bar=True,
)

print("\nGenerating ACS embeddings...")
receiver_embeddings = bi_encoder.encode(
    receiver_df["match_text"].tolist(),
    normalize_embeddings=True,
    show_progress_bar=True,
)

print("\nComputing cosine similarity...")
similarity_matrix = cosine_similarity(donor_embeddings, receiver_embeddings)


# Reciprocal matching setup

# donor_to_acs_top: best ACS candidates for each ATUS variable
donor_to_acs_top = {
    donor_pos: set(similarity_matrix[donor_pos].argsort()[::-1][:RETRIEVAL_TOP_K])
    for donor_pos in range(similarity_matrix.shape[0])
}

# acs_to_donor_top: best ATUS candidates for each ACS variable
acs_to_donor_top = {
    acs_pos: set(similarity_matrix[:, acs_pos].argsort()[::-1][:RETRIEVAL_TOP_K])
    for acs_pos in range(similarity_matrix.shape[1])
}


# Cross-encoder reranking

print("\nLoading cross-encoder reranker...")
cross_encoder = CrossEncoder(CROSS_ENCODER_MODEL)

rows = []

for donor_pos, donor_row in donor_df.iterrows():
    candidate_positions = list(donor_to_acs_top[donor_pos])

    cross_pairs = [
        (donor_row["match_text"], receiver_df.iloc[acs_pos]["match_text"])
        for acs_pos in candidate_positions
    ]

    cross_scores = cross_encoder.predict(cross_pairs)

    candidate_rows = []

    for acs_pos, cross_score in zip(candidate_positions, cross_scores):
        acs_row = receiver_df.iloc[acs_pos]

        embedding_score = float(similarity_matrix[donor_pos, acs_pos])
        h_score, reason = heuristic_score(donor_row, acs_row)

        reciprocal_top_k = donor_pos in acs_to_donor_top[acs_pos]

        reciprocal_bonus = 0.10 if reciprocal_top_k else -0.05

        # Cross-encoder scores are not cosine values, so scale lightly.
        cross_component = float(cross_score) / 10.0

        final_score = (
            embedding_score
            + h_score
            + reciprocal_bonus
            + cross_component
        )

        candidate_rows.append({
            "donor_survey": donor_row["survey"],
            "donor_year": donor_row["vintage"],
            "donor_level": donor_row["respondent"],
            "donor_domain": donor_row["domain"],
            "donor_var": donor_row["variable"],
            "donor_label": donor_row["description"],
            "donor_type": donor_row["type"],
            "donor_levels": clean_text(donor_row["values"]),

            "acs_year": acs_row["vintage"],
            "acs_level": acs_row["respondent"],
            "acs_domain": acs_row["domain"],
            "acs_var": acs_row["variable"],
            "acs_label": acs_row["description"],
            "acs_type": acs_row["type"],
            "acs_levels": clean_text(acs_row["values"]),

            "embedding_similarity": round(embedding_score, 4),
            "cross_encoder_score": round(float(cross_score), 4),
            "cross_component": round(cross_component, 4),
            "heuristic_score": round(h_score, 4),
            "reciprocal_top_k": reciprocal_top_k,
            "reciprocal_bonus": reciprocal_bonus,
            "final_score": round(final_score, 4),
            "possible_match_reason": reason,

            "review_status": "",
            "manual_match": "",
            "review_notes": "",
        })

    top_candidates = sorted(
        candidate_rows,
        key=lambda x: x["final_score"],
        reverse=True,
    )[:FINAL_TOP_K]

    for rank, row in enumerate(top_candidates, start=1):
        row["rank"] = rank
        rows.append(row)

# Export
# ------------------------------------------------------------
# Simple review workflow:
# 1. Export top 5 ACS candidates per ATUS variable.
# 2. Mark whether each candidate is already in the manual gold-pair list.
# 3. Show the known gold ACS variable beside each donor variable.
# 4. Create one clean grouped review file plus two diagnostic files.

results = pd.DataFrame(rows)
results["match_type"] = results.apply(classify_match_type, axis=1)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

match_type_order = {
    "exact_match": 1,
    "close_match": 2,
    "derived_match": 3,
    "partial_overlap": 4,
    "weak_related": 5,
    "no_match": 6,
}

results["match_type_order"] = results["match_type"].map(match_type_order)

# Default gold-pair columns if no manual file exists.
results["already_gold_pair"] = False
results["gold_acs_var"] = ""
results["gold_pair_found_for_donor"] = False

if GOLD_PATH.exists():
    gold = pd.read_csv(GOLD_PATH)

    gold["donor_var_clean"] = gold["donor_var"].astype(str).str.lower().str.strip()
    gold["acs_var_clean"] = gold["acs_var"].astype(str).str.lower().str.strip()

    gold_pairs = set(zip(gold["donor_var_clean"], gold["acs_var_clean"]))

    donor_to_gold_acs = (
        gold.groupby("donor_var_clean")["acs_var_clean"]
        .apply(lambda x: "; ".join(sorted(set(x))))
        .to_dict()
    )

    results["donor_var_clean"] = results["donor_var"].astype(str).str.lower().str.strip()
    results["acs_var_clean"] = results["acs_var"].astype(str).str.lower().str.strip()

    results["already_gold_pair"] = results.apply(
        lambda r: (r["donor_var_clean"], r["acs_var_clean"]) in gold_pairs,
        axis=1,
    )

    results["gold_acs_var"] = results["donor_var_clean"].map(donor_to_gold_acs).fillna("")

    results["gold_pair_found_for_donor"] = results.groupby("donor_var_clean")[
        "already_gold_pair"
    ].transform("any")

else:
    print(f"\nNo manual gold-pair file found at {GOLD_PATH}. Gold highlighting skipped.")

# Review status defaults:
# already_gold = known human pair
# blank = needs review
results["review_status"] = results["already_gold_pair"].map(
    {True: "already_gold", False: ""}
)

# Main review file:
# Keep all top-5 candidates, but sort so known gold matches appear first
# within each ATUS variable, followed by strongest model candidates.
review_columns = [
    "review_status",
    "already_gold_pair",
    "gold_acs_var",
    "gold_pair_found_for_donor",
    "manual_match",
    "review_notes",

    "donor_var",
    "donor_label",
    "donor_domain",
    "donor_level",
    "donor_type",

    "rank",
    "match_type",

    "acs_var",
    "acs_label",
    "acs_domain",
    "acs_level",
    "acs_type",

    "heuristic_score",
    "final_score",
    "embedding_similarity",
    "cross_encoder_score",
    "reciprocal_top_k",
    "possible_match_reason",
]

review_columns = [col for col in review_columns if col in results.columns]

review_top5_grouped = (
    results
    .sort_values(
        [
            "donor_domain",
            "donor_var",
            "already_gold_pair",
            "match_type_order",
            "heuristic_score",
            "final_score",
            "rank",
        ],
        ascending=[
            True,
            True,
            False,
            True,
            False,
            False,
            True,
        ],
    )
    [review_columns]
)

# Missed gold pairs:
# Gold pairs where the known ACS variable did not appear in the model top 5.
if GOLD_PATH.exists():
    captured_gold_pairs = set(
        zip(
            results.loc[results["already_gold_pair"], "donor_var_clean"],
            results.loc[results["already_gold_pair"], "acs_var_clean"],
        )
    )

    gold["captured_in_model_top5"] = gold.apply(
        lambda r: (r["donor_var_clean"], r["acs_var_clean"]) in captured_gold_pairs,
        axis=1,
    )

    gold_pairs_missed = gold[~gold["captured_in_model_top5"]].copy()

    # New model candidates:
    # Strong model suggestions that are not already in the known gold list.
    model_new_candidates = results[
        (~results["already_gold_pair"])
        & (results["match_type"].isin(["exact_match", "close_match", "derived_match"]))
    ].copy()

else:
    gold_pairs_missed = pd.DataFrame()
    model_new_candidates = results[
        results["match_type"].isin(["exact_match", "close_match", "derived_match"])
    ].copy()

# Output paths
review_path = OUTPUT_DIR / "review_top5_grouped.csv"
missed_path = OUTPUT_DIR / "gold_pairs_missed.csv"
new_path = OUTPUT_DIR / "model_new_candidates.csv"
debug_path = OUTPUT_DIR / "full_top5_debug.csv"

review_top5_grouped.to_csv(review_path, index=False)
gold_pairs_missed.to_csv(missed_path, index=False)
model_new_candidates.to_csv(new_path, index=False)
results.to_csv(debug_path, index=False)

print(f"\nRun folder: {OUTPUT_DIR}")
print(f"Saved main review file: {review_path}")
print(f"Saved missed gold pairs: {missed_path}")
print(f"Saved new model candidates: {new_path}")
print(f"Saved full debug output: {debug_path}")

print("\nMatch type counts:")
print(results["match_type"].value_counts())

print(f"\nLooking for manual gold file at: {GOLD_PATH}")

if GOLD_PATH.exists():
    total_gold = len(gold)
    captured_count = len(captured_gold_pairs)
    missed_count = len(gold_pairs_missed)

    print("\nGold-pair check:")
    print(f"Gold pairs total: {total_gold}")
    print(f"Captured in model top 5: {captured_count}")
    print(f"Missed from model top 5: {missed_count}")

print("\nTop 30 rows from review_top5_grouped:")
print(
    review_top5_grouped.head(30)[[
        "review_status",
        "already_gold_pair",
        "gold_acs_var",
        "donor_var",
        "donor_label",
        "rank",
        "acs_var",
        "acs_label",
        "match_type",
        "heuristic_score",
        "final_score",
    ]]
)
# # Export; old version made it difficult to understand. 
# results = pd.DataFrame(rows)

# results["match_type"] = results.apply(classify_match_type, axis=1)

# OUTPUT_DIR.mkdir(exist_ok=True)

# all_csv_path = OUTPUT_DIR / "v4_atus_to_acs_2019_harmonization_top10.csv"
# rank1_csv_path = OUTPUT_DIR / "v4_atus_to_acs_2019_rank1_candidates.csv"
# review_csv_path = OUTPUT_DIR / "v4_atus_to_acs_2019_review_candidates.csv"

# results.to_csv(all_csv_path, index=False)

# rank1 = (
#     results[results["rank"] == 1]
#     .sort_values("final_score", ascending=False)
# )

# review_candidates = results[
#     results["match_type"].isin([
#         "exact_match",
#         "close_match",
#         "derived_match",
#         "partial_overlap",
#     ])
# ].sort_values("final_score", ascending=False)

# rank1.to_csv(rank1_csv_path, index=False)
# review_candidates.to_csv(review_csv_path, index=False)

# print(f"\nSaved full top-{FINAL_TOP_K}: {all_csv_path}")
# print(f"Saved rank-1 candidates: {rank1_csv_path}")
# print(f"Saved human-review candidates: {review_csv_path}")

# print("\nMatch type counts:")
# print(results["match_type"].value_counts())

# print("\nTop 30 human-review candidates:")
# print(
#     review_candidates.head(30)[[
#         "donor_var",
#         "donor_label",
#         "donor_domain",
#         "acs_var",
#         "acs_label",
#         "acs_domain",
#         "acs_level",
#         "embedding_similarity",
#         "cross_encoder_score",
#         "heuristic_score",
#         "reciprocal_top_k",
#         "final_score",
#         "match_type",
#         "rank",
#     ]]
# )


# # V3 fixes some issues with the initial version, adds more details to the match text, and implements a heuristic scoring system to boost likely matches and penalize likely non-matches. 
# # Also applies the method to larger subsets of variables and exports results for review.
# # Uses a slower but more robust embedding model (MPNet).

# from pathlib import Path
# import re

# import pandas as pd
# import pyreadr
# from sentence_transformers import SentenceTransformer
# from sklearn.metrics.pairwise import cosine_similarity


# REPO_ROOT = Path("../fusionData")
# OUTPUT_DIR = Path("outputs")

# TOP_K = 10
# MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"

# ATUS_PATTERN = "survey-processed/**/ATUS_2015-2019_H_dictionary.rds"
# ACS_H_PATTERN = "survey-processed/**/ACS_2019_H_dictionary.rds"
# ACS_P_PATTERN = "survey-processed/**/ACS_2019_P_dictionary.rds"

# # Helper functions

# def load_dictionary(pattern):
#     matches = list(REPO_ROOT.glob(pattern))
#     if not matches:
#         raise FileNotFoundError(f"No file found for: {pattern}")

#     path = matches[0]
#     print(f"Loading: {path}")

#     result = pyreadr.read_r(str(path))
#     df = next(iter(result.values()))
#     print(f"Loaded {len(df)} variables.")

#     return df


# def clean_text(x):
#     if pd.isna(x):
#         return ""
#     return str(x).replace("\n", " ").strip()


# def is_numeric_summary(values):
#     text = clean_text(values).lower()
#     return all(word in text for word in ["min:", "median:", "mean:", "max:"])


# def is_categorical(row):
#     return clean_text(row["type"]).lower() in {"fct", "ord", "chr"}


# def clean_values_for_matching(row):
#     values = clean_text(row["values"])

#     if is_numeric_summary(values):
#         return ""

#     remove_terms = [
#         "respondent refused to answer",
#         "respondent didn't know",
#         "don't know",
#         "refused",
#         "blank",
#         "missing",
#         "not in universe",
#     ]

#     lowered = values.lower()
#     for term in remove_terms:
#         lowered = lowered.replace(term, "")

#     return lowered


# def is_probably_unharmonizable_atus(row):
#     var = clean_text(row["variable"]).lower()
#     label = clean_text(row["description"]).lower()

#     bad_patterns = [
#         r"^t\d{8}$",          # ATUS activity duration codes
#         r"^t_",               # derived time-use categories
#         r"^at_home$",
#         r"^away_from_home$",
#         r"^where_",
#         r"^with_",
#         r"^who_",
#         r"diary",
#         r"total time",
#         r"with child present",
#         r"alone$",
#         r"n\.e\.c\.",
#     ]

#     combined = f"{var} {label}"
#     return any(re.search(p, combined) for p in bad_patterns)


# def build_match_text(row):
#     values = clean_values_for_matching(row)

#     parts = [
#         f"variable name: {clean_text(row['variable'])}",
#         f"description: {clean_text(row['description'])}",
#         f"categories: {values}",
#         f"type: {clean_text(row['type'])}",
#         f"level: {clean_text(row['respondent'])}",
#     ]

#     return " | ".join([p for p in parts if p.strip()])


# def token_set(text):
#     stopwords = {
#         "the", "a", "an", "of", "to", "in", "for", "and", "or", "is", "are",
#         "this", "that", "with", "without", "total", "time", "respondent",
#         "household", "person", "number", "yes", "no", "min", "median",
#         "mean", "max"
#     }

#     tokens = re.findall(r"[a-z0-9]+", clean_text(text).lower())
#     return set(t for t in tokens if t not in stopwords and len(t) > 1)


# def token_overlap(a, b):
#     a_tokens = token_set(a)
#     b_tokens = token_set(b)

#     if not a_tokens or not b_tokens:
#         return 0.0

#     return len(a_tokens & b_tokens) / len(a_tokens | b_tokens)


# def is_bad_acs_variable(var_name):
#     var_name = clean_text(var_name).lower()

#     bad_patterns = [
#         r"^serial",
#         r"^repw",
#         r"^pwgt",
#         r"^wgt",
#         r"weight",
#         r"puma",
#         r"adjinc",
#         r"id$",
#         r"flag",
#     ]

#     return any(re.search(pattern, var_name) for pattern in bad_patterns)


# def heuristic_score(donor_row, acs_row):
#     score = 0.0
#     reasons = []

#     label_overlap = token_overlap(donor_row["description"], acs_row["description"])
#     name_overlap = token_overlap(donor_row["variable"], acs_row["variable"])

#     if label_overlap > 0:
#         boost = 0.30 * label_overlap
#         score += boost
#         reasons.append(f"label overlap +{boost:.3f}")

#     if name_overlap > 0:
#         boost = 0.20 * name_overlap
#         score += boost
#         reasons.append(f"variable-name overlap +{boost:.3f}")

#     # Only compare levels for categorical variables
#     if is_categorical(donor_row) and is_categorical(acs_row):
#         level_overlap = token_overlap(
#             clean_values_for_matching(donor_row),
#             clean_values_for_matching(acs_row)
#         )

#         if level_overlap > 0:
#             boost = 0.25 * level_overlap
#             score += boost
#             reasons.append(f"category overlap +{boost:.3f}")

#     # Type match matters, but not too much
#     if clean_text(donor_row["type"]) == clean_text(acs_row["type"]):
#         score += 0.03
#         reasons.append("same type +0.030")

#     # Level match should not overpower semantic match
#     if clean_text(donor_row["respondent"]) == clean_text(acs_row["respondent"]):
#         score += 0.03
#         reasons.append("same respondent level +0.030")

#     if is_bad_acs_variable(acs_row["variable"]):
#         score -= 0.30
#         reasons.append("penalized ID/weight/geography-like ACS variable -0.300")

#     return score, "; ".join(reasons)

# # Load dictionaries

# atus_df = load_dictionary(ATUS_PATTERN)
# acs_h_df = load_dictionary(ACS_H_PATTERN)
# acs_p_df = load_dictionary(ACS_P_PATTERN)

# acs_df = pd.concat([acs_h_df, acs_p_df], ignore_index=True)

# # Keep original count for reporting
# original_atus_count = len(atus_df)

# # Remove likely non-harmonizable ATUS activity/time-use variables
# atus_df = atus_df[
#     ~atus_df.apply(is_probably_unharmonizable_atus, axis=1)
# ].reset_index(drop=True)

# print(f"\nFiltered ATUS variables: {original_atus_count} -> {len(atus_df)}")

# atus_df["match_text"] = atus_df.apply(build_match_text, axis=1)
# acs_df["match_text"] = acs_df.apply(build_match_text, axis=1)

# donor_df = atus_df.reset_index(drop=True).copy()
# receiver_df = acs_df.reset_index(drop=True).copy()


# # NLP embeddings

# print("\nLoading embedding model...")
# model = SentenceTransformer(MODEL_NAME)

# print("\nGenerating ATUS embeddings...")
# donor_embeddings = model.encode(
#     donor_df["match_text"].tolist(),
#     normalize_embeddings=True,
#     show_progress_bar=True,
# )

# print("\nGenerating ACS embeddings...")
# receiver_embeddings = model.encode(
#     receiver_df["match_text"].tolist(),
#     normalize_embeddings=True,
#     show_progress_bar=True,
# )

# print("\nComputing cosine similarity...")
# similarity_matrix = cosine_similarity(donor_embeddings, receiver_embeddings)

# # Rank candidates

# rows = []

# for donor_pos, donor_row in donor_df.iterrows():
#     similarities = similarity_matrix[donor_pos]
#     candidate_rows = []

#     for acs_pos, acs_row in receiver_df.iterrows():
#         embedding_score = float(similarities[acs_pos])
#         h_score, reason = heuristic_score(donor_row, acs_row)
#         final_score = embedding_score + h_score

#         candidate_rows.append({
#             "donor_survey": donor_row["survey"],
#             "donor_year": donor_row["vintage"],
#             "donor_level": donor_row["respondent"],
#             "donor_var": donor_row["variable"],
#             "donor_label": donor_row["description"],
#             "donor_type": donor_row["type"],
#             "donor_levels": clean_text(donor_row["values"]),
#             "acs_year": acs_row["vintage"],
#             "acs_level": acs_row["respondent"],
#             "acs_var": acs_row["variable"],
#             "acs_label": acs_row["description"],
#             "acs_type": acs_row["type"],
#             "acs_levels": clean_text(acs_row["values"]),
#             "embedding_similarity": round(embedding_score, 4),
#             "heuristic_score": round(h_score, 4),
#             "final_score": round(final_score, 4),
#             "possible_match_reason": reason,
#             "review_status": "",
#             "manual_match": "",
#             "review_notes": "",
#         })

#     top_candidates = sorted(
#         candidate_rows,
#         key=lambda x: x["final_score"],
#         reverse=True,
#     )[:TOP_K]

#     for rank, row in enumerate(top_candidates, start=1):
#         row["rank"] = rank
#         rows.append(row)

# # Export

# results = pd.DataFrame(rows)
# OUTPUT_DIR.mkdir(exist_ok=True)

# all_csv_path = OUTPUT_DIR / "atus_to_acs_2019_filtered_top10_matches.csv"
# best_csv_path = OUTPUT_DIR / "atus_to_acs_2019_filtered_rank1_candidates.csv"
# strong_csv_path = OUTPUT_DIR / "atus_to_acs_2019_strong_candidates.csv"

# results.to_csv(all_csv_path, index=False)

# best_pairs = (
#     results[results["rank"] == 1]
#     .sort_values("final_score", ascending=False)
# )

# strong_candidates = results[
#     (results["rank"] <= 3)
#     & (results["embedding_similarity"] >= 0.45)
#     & (results["final_score"] >= 0.55)
# ].sort_values("final_score", ascending=False)

# best_pairs.to_csv(best_csv_path, index=False)
# strong_candidates.to_csv(strong_csv_path, index=False)

# print(f"\nSaved full top-{TOP_K}: {all_csv_path}")
# print(f"Saved rank-1 candidates: {best_csv_path}")
# print(f"Saved strong review candidates: {strong_csv_path}")

# print("\nTop 30 strong candidates:")
# print(
#     strong_candidates.head(30)[[
#         "donor_var",
#         "donor_label",
#         "acs_var",
#         "acs_label",
#         "acs_level",
#         "embedding_similarity",
#         "heuristic_score",
#         "final_score",
#         "rank",
#     ]]
# )

# # V2 Adding more details to the match text and testing on larger subsets, with heuristic scoring.

# from pathlib import Path
# import re

# import pandas as pd
# import pyreadr
# from sentence_transformers import SentenceTransformer
# from sklearn.metrics.pairwise import cosine_similarity

# # Config

# REPO_ROOT = Path("../fusionData")
# TOP_K = 10
# MODEL_NAME = "all-MiniLM-L6-v2"

# DONOR_PATTERN = "survey-processed/**/ATUS_2015-2019_H_dictionary.rds"
# ACS_PATTERN = "survey-processed/**/ACS_2019_H_dictionary.rds"

# OUTPUT_DIR = Path("outputs")

# # Helper functions

# def load_dictionary(pattern):
#     matches = list(REPO_ROOT.glob(pattern))

#     if not matches:
#         raise FileNotFoundError(f"No file found for: {pattern}")

#     path = matches[0]
#     print(f"\nLoading: {path}")

#     result = pyreadr.read_r(str(path))
#     df = next(iter(result.values()))

#     print(f"Loaded {len(df)} variables.")
#     return df


# def clean_text(x):
#     if pd.isna(x):
#         return ""
#     return str(x).replace("\n", " ").strip()


# def build_match_text(row):
#     return " | ".join([
#         clean_text(row["variable"]),
#         clean_text(row["description"]),
#         clean_text(row["values"]),
#         f"type:{clean_text(row['type'])}",
#         f"level:{clean_text(row['respondent'])}",
#     ])


# def token_set(text):
#     return set(re.findall(r"[a-z0-9]+", clean_text(text).lower()))


# def token_overlap(a, b):
#     a_tokens = token_set(a)
#     b_tokens = token_set(b)

#     if not a_tokens or not b_tokens:
#         return 0.0

#     return len(a_tokens & b_tokens) / len(a_tokens | b_tokens)


# def is_bad_acs_variable(var_name):
#     var_name = clean_text(var_name).lower()

#     bad_patterns = [
#         r"^serial",
#         r"^repw",
#         r"^pwgt",
#         r"^wgt",
#         r"weight",
#         r"puma",
#         r"adjinc",
#         r"id$",
#         r"flag",
#     ]

#     return any(re.search(pattern, var_name) for pattern in bad_patterns)


# def heuristic_score(donor_row, acs_row):
#     score = 0.0
#     reasons = []

#     label_overlap = token_overlap(
#         donor_row["description"],
#         acs_row["description"]
#     )

#     level_overlap = token_overlap(
#         donor_row["values"],
#         acs_row["values"]
#     )

#     name_overlap = token_overlap(
#         donor_row["variable"],
#         acs_row["variable"]
#     )

#     if label_overlap > 0:
#         boost = 0.20 * label_overlap
#         score += boost
#         reasons.append(f"label overlap +{boost:.3f}")

#     if level_overlap > 0:
#         boost = 0.15 * level_overlap
#         score += boost
#         reasons.append(f"value/category overlap +{boost:.3f}")

#     if name_overlap > 0:
#         boost = 0.10 * name_overlap
#         score += boost
#         reasons.append(f"variable-name overlap +{boost:.3f}")

#     if clean_text(donor_row["type"]) == clean_text(acs_row["type"]):
#         score += 0.05
#         reasons.append("same type +0.050")

#     if clean_text(donor_row["respondent"]) == clean_text(acs_row["respondent"]):
#         score += 0.05
#         reasons.append("same respondent level +0.050")

#     if is_bad_acs_variable(acs_row["variable"]):
#         score -= 0.20
#         reasons.append("penalized ID/weight/geography-like ACS variable -0.200")

#     return score, "; ".join(reasons)

# # Load data

# atus_df = load_dictionary(DONOR_PATTERN)
# acs_df = load_dictionary(ACS_PATTERN)

# atus_df["match_text"] = atus_df.apply(build_match_text, axis=1)
# acs_df["match_text"] = acs_df.apply(build_match_text, axis=1)

# donor_df = atus_df.reset_index(drop=True).copy()
# receiver_df = acs_df.reset_index(drop=True).copy()

# # NLP embeddings

# print("\nLoading embedding model...")
# model = SentenceTransformer(MODEL_NAME)

# print("\nGenerating donor embeddings...")
# donor_embeddings = model.encode(
#     donor_df["match_text"].tolist(),
#     normalize_embeddings=True,
#     show_progress_bar=True,
# )

# print("\nGenerating ACS embeddings...")
# receiver_embeddings = model.encode(
#     receiver_df["match_text"].tolist(),
#     normalize_embeddings=True,
#     show_progress_bar=True,
# )

# print("\nComputing cosine similarity...")
# similarity_matrix = cosine_similarity(
#     donor_embeddings,
#     receiver_embeddings,
# )

# # Rank candidates

# rows = []

# for donor_pos, donor_row in donor_df.iterrows():
#     similarities = similarity_matrix[donor_pos]
#     candidate_rows = []

#     for acs_pos, acs_row in receiver_df.iterrows():
#         embedding_score = float(similarities[acs_pos])
#         h_score, reason = heuristic_score(donor_row, acs_row)
#         final_score = embedding_score + h_score

#         candidate_rows.append({
#             "donor_survey": donor_row["survey"],
#             "donor_year": donor_row["vintage"],
#             "donor_level": donor_row["respondent"],
#             "donor_var": donor_row["variable"],
#             "donor_label": donor_row["description"],
#             "donor_type": donor_row["type"],
#             "donor_levels": clean_text(donor_row["values"]),
#             "acs_year": acs_row["vintage"],
#             "acs_level": acs_row["respondent"],
#             "acs_var": acs_row["variable"],
#             "acs_label": acs_row["description"],
#             "acs_type": acs_row["type"],
#             "acs_levels": clean_text(acs_row["values"]),
#             "embedding_similarity": round(embedding_score, 4),
#             "heuristic_score": round(h_score, 4),
#             "final_score": round(final_score, 4),
#             "possible_match_reason": reason,
#             "review_status": "",
#             "manual_match": "",
#             "review_notes": "",
#         })

#     top_candidates = sorted(
#         candidate_rows,
#         key=lambda x: x["final_score"],
#         reverse=True,
#     )[:TOP_K]

#     for rank, row in enumerate(top_candidates, start=1):
#         row["rank"] = rank
#         rows.append(row)

# # Export results

# results = pd.DataFrame(rows)

# OUTPUT_DIR.mkdir(exist_ok=True)

# all_csv_path = OUTPUT_DIR / "atus_2015_2019_to_acs_2019_all_top10_matches.csv"
# all_json_path = OUTPUT_DIR / "atus_2015_2019_to_acs_2019_all_top10_matches.json"
# best_csv_path = OUTPUT_DIR / "atus_2015_2019_to_acs_2019_best_rank1_candidates.csv"

# results.to_csv(all_csv_path, index=False)
# results.to_json(all_json_path, orient="records", indent=2)

# best_pairs = (
#     results[results["rank"] == 1]
#     .sort_values("final_score", ascending=False)
# )

# best_pairs.to_csv(best_csv_path, index=False)

# print(f"\nSaved full top-{TOP_K} CSV: {all_csv_path}")
# print(f"Saved full top-{TOP_K} JSON: {all_json_path}")
# print(f"Saved best rank-1 CSV: {best_csv_path}")

# print("\nTop 30 rank-1 candidate matches by final score:")
# print(
#     best_pairs.head(30)[[
#         "donor_var",
#         "donor_label",
#         "acs_var",
#         "acs_label",
#         "embedding_similarity",
#         "heuristic_score",
#         "final_score",
#         "rank",
#     ]]
# )

# V1 Testing NLP-based variable matching using sentence embeddings and cosine similarity.
# from pathlib import Path

# import pyreadr
# import pandas as pd

# from sentence_transformers import SentenceTransformer
# from sklearn.metrics.pairwise import cosine_similarity


# repo_root = Path("../fusionData")


# def load_dictionary(pattern):
#     matches = list(repo_root.glob(pattern))

#     if len(matches) == 0:
#         raise FileNotFoundError(f"No file found for: {pattern}")

#     path = matches[0]

#     print(f"\nLoading: {path}")

#     result = pyreadr.read_r(str(path))

#     df = next(iter(result.values()))

#     return df


# def build_match_text(row):
#     parts = [
#         str(row["variable"]),
#         str(row["description"]),
#         str(row["values"]),
#         f"type:{row['type']}",
#         f"level:{row['respondent']}"
#     ]

#     return " | ".join(parts)


# # Load dictionaries

# recs_df = load_dictionary(
#     "survey-processed/**/RECS_2015_H_dictionary.rds"
# )

# acs_df = load_dictionary(
#     "survey-processed/**/ACS_2015_H_dictionary.rds"
# )

# # Build semantic text

# recs_df["match_text"] = recs_df.apply(
#     build_match_text,
#     axis=1
# )

# acs_df["match_text"] = acs_df.apply(
#     build_match_text,
#     axis=1
# )

# # SMALL TEST SUBSETS

# recs_small = recs_df.head(10).copy()
# acs_small = acs_df.head(50).copy()

# # Load NLP embedding model

# print("\nLoading embedding model...")

# model = SentenceTransformer(
#     "all-MiniLM-L6-v2"
# )

# # Generate embeddings

# print("\nGenerating embeddings...")

# recs_embeddings = model.encode(
#     recs_small["match_text"].tolist(),
#     normalize_embeddings=True
# )

# acs_embeddings = model.encode(
#     acs_small["match_text"].tolist(),
#     normalize_embeddings=True
# )

# # Compute similarity matrix

# similarity_matrix = cosine_similarity(
#     recs_embeddings,
#     acs_embeddings
# )

# # Retrieve top matches

# TOP_K = 5

# for i, donor_row in recs_small.iterrows():

#     similarities = similarity_matrix[i]

#     top_indices = similarities.argsort()[::-1][:TOP_K]

#     print("\n" + "=" * 80)

#     print(f"\nDONOR VARIABLE:")
#     print(f"{donor_row['variable']}")
#     print(f"{donor_row['description']}")

#     print("\nTOP MATCHES:\n")

#     for rank, idx in enumerate(top_indices, start=1):

#         acs_row = acs_small.iloc[idx]

#         score = similarities[idx]

#         print(
#             f"{rank}. "
#             f"{acs_row['variable']} "
#             f"({acs_row['description']}) "
#             f"score={score:.4f}"
#         )

# V2 Adding more details to the match text and testing on larger subsets.

# from pathlib import Path
# import re

# import pyreadr
# import pandas as pd
# from sentence_transformers import SentenceTransformer
# from sklearn.metrics.pairwise import cosine_similarity


# repo_root = Path("../fusionData")
# TOP_K = 10


# def load_dictionary(pattern):
#     matches = list(repo_root.glob(pattern))
#     if len(matches) == 0:
#         raise FileNotFoundError(f"No file found for: {pattern}")

#     path = matches[0]
#     print(f"\nLoading: {path}")

#     result = pyreadr.read_r(str(path))
#     return next(iter(result.values()))


# def clean_text(x):
#     if pd.isna(x):
#         return ""
#     return str(x).replace("\n", " ").strip()


# def build_match_text(row):
#     return " | ".join([
#         clean_text(row["variable"]),
#         clean_text(row["description"]),
#         clean_text(row["values"]),
#         f"type:{clean_text(row['type'])}",
#         f"level:{clean_text(row['respondent'])}"
#     ])


# def token_set(text):
#     return set(re.findall(r"[a-z0-9]+", clean_text(text).lower()))


# def token_overlap(a, b):
#     a_tokens = token_set(a)
#     b_tokens = token_set(b)

#     if not a_tokens or not b_tokens:
#         return 0

#     return len(a_tokens & b_tokens) / len(a_tokens | b_tokens)


# def heuristic_score(donor_row, acs_row):
#     score = 0
#     reasons = []

#     label_overlap = token_overlap(
#         donor_row["description"],
#         acs_row["description"]
#     )

#     level_overlap = token_overlap(
#         donor_row["values"],
#         acs_row["values"]
#     )

#     name_overlap = token_overlap(
#         donor_row["variable"],
#         acs_row["variable"]
#     )

#     if label_overlap > 0:
#         score += 0.20 * label_overlap
#         reasons.append("label overlap")

#     if level_overlap > 0:
#         score += 0.15 * level_overlap
#         reasons.append("category/value overlap")

#     if name_overlap > 0:
#         score += 0.10 * name_overlap
#         reasons.append("variable-name overlap")

#     if donor_row["type"] == acs_row["type"]:
#         score += 0.05
#         reasons.append("same type")

#     if donor_row["respondent"] == acs_row["respondent"]:
#         score += 0.05
#         reasons.append("same respondent level")

#     bad_patterns = r"weight|repw|serial|id|puma|st|adjinc|flag"
#     if re.search(bad_patterns, str(acs_row["variable"]), re.IGNORECASE):
#         score -= 0.20
#         reasons.append("penalized ID/weight/geography-like variable")

#     return score, "; ".join(reasons)


# atus_df = load_dictionary(
#     "survey-processed/**/ATUS_2015-2019_H_dictionaryset.rds"
# )

# acs_df = load_dictionary(
#     "survey-processed/**/ACS_2019_H_dictionary.rds"
# )

# atus_df["match_text"] = atus_df.apply(build_match_text, axis=1)
# acs_df["match_text"] = acs_df.apply(build_match_text, axis=1)

# # Use all variables now
# donor_df = atus_df.copy()
# receiver_df = acs_df.copy()

# print("\nLoading embedding model...")
# model = SentenceTransformer("all-MiniLM-L6-v2")

# print("\nGenerating embeddings...")
# donor_embeddings = model.encode(
#     donor_df["match_text"].tolist(),
#     normalize_embeddings=True,
#     show_progress_bar=True
# )

# receiver_embeddings = model.encode(
#     receiver_df["match_text"].tolist(),
#     normalize_embeddings=True,
#     show_progress_bar=True
# )

# similarity_matrix = cosine_similarity(
#     donor_embeddings,
#     receiver_embeddings
# )

# rows = []

# for donor_pos, donor_row in donor_df.reset_index(drop=True).iterrows():
#     similarities = similarity_matrix[donor_pos]

#     candidate_rows = []

#     for acs_pos, acs_row in receiver_df.reset_index(drop=True).iterrows():
#         embedding_score = similarities[acs_pos]
#         h_score, reason = heuristic_score(donor_row, acs_row)
#         final_score = embedding_score + h_score

#         candidate_rows.append({
#             "donor_survey": donor_row["survey"],
#             "donor_year": donor_row["vintage"],
#             "donor_level": donor_row["respondent"],
#             "donor_var": donor_row["variable"],
#             "donor_label": donor_row["description"],
#             "donor_type": donor_row["type"],
#             "donor_levels": clean_text(donor_row["values"]),
#             "acs_year": acs_row["vintage"],
#             "acs_level": acs_row["respondent"],
#             "acs_var": acs_row["variable"],
#             "acs_label": acs_row["description"],
#             "acs_type": acs_row["type"],
#             "acs_levels": clean_text(acs_row["values"]),
#             "embedding_similarity": round(float(embedding_score), 4),
#             "heuristic_score": round(float(h_score), 4),
#             "final_score": round(float(final_score), 4),
#             "possible_match_reason": reason,
#             "review_status": ""
#         })

#     top_candidates = sorted(
#         candidate_rows,
#         key=lambda x: x["final_score"],
#         reverse=True
#     )[:TOP_K]

#     for rank, row in enumerate(top_candidates, start=1):
#         row["rank"] = rank
#         rows.append(row)

# results = pd.DataFrame(rows)

# outputs_dir = Path("outputs")
# outputs_dir.mkdir(exist_ok=True)

# csv_path = outputs_dir / "atus_2015_2019_to_acs_2015_matches.csv"
# json_path = outputs_dir / "atus_2015_2019_to_acs_2015_matches.json"

# results.to_csv(csv_path, index=False)
# results.to_json(json_path, orient="records", indent=2)

# print(f"\nSaved CSV: {csv_path}")
# print(f"Saved JSON: {json_path}")

# print("\nTop 30 candidate matches by final score:")
# print(
#     results.sort_values("final_score", ascending=False)
#     .head(30)[[
#         "donor_var",
#         "donor_label",
#         "acs_var",
#         "acs_label",
#         "embedding_similarity",
#         "heuristic_score",
#         "final_score",
#         "rank"
#     ]]
# )

