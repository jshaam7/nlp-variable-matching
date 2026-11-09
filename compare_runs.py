"""Compare two runs' full_top5_debug.csv (e.g. original vs refactored script).

Usage:
    python compare_runs.py outputs/run_A/full_top5_debug.csv outputs/run_B/full_top5_debug.csv
"""

import sys

import pandas as pd

KEY = ["donor_var", "rank"]
COLS = [
    "acs_var", "embedding_similarity", "cross_encoder_score", "heuristic_score",
    "reciprocal_top_k", "final_score", "match_type", "possible_match_reason",
    "already_gold_pair", "gold_acs_var",
]  # fmt: skip


def load(path):
    df = pd.read_csv(path)
    return df.sort_values(KEY).reset_index(drop=True)[KEY + [c for c in COLS if c in df.columns]]


def main(a_path, b_path):
    a, b = load(a_path), load(b_path)
    print(f"rows: {len(a)} vs {len(b)}")
    m = a.merge(b, on=KEY, suffixes=("_a", "_b"), how="outer", indicator=True)
    print("row overlap:", m["_merge"].value_counts().to_dict())
    both = m[m["_merge"] == "both"]
    total_bad = 0
    for c in COLS:
        if f"{c}_a" not in both:
            continue
        x, y = both[f"{c}_a"], both[f"{c}_b"]
        if x.dtype.kind == "f":
            bad = ~(((x - y).abs() < 1e-3) | (x.isna() & y.isna()))  # tolerate GPU/CPU float noise
        else:
            bad = ~((x == y) | (x.isna() & y.isna()))
        total_bad += int(bad.sum())
        print(f"{c:24s} mismatches: {int(bad.sum())}")
    ok = total_bad == 0 and bool(m["_merge"].eq("both").all())
    print("\nRESULT:", "identical" if ok else "DIFFERENCES FOUND")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
