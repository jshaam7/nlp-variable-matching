# ATUS → ACS Variable Matching

Semi-automated candidate matching between survey data dictionaries, built to support
survey fusion work in the [`fusionData`](../fusionData) pipeline. For every
American Time Use Survey (ATUS) variable, the script proposes a ranked shortlist of
American Community Survey (ACS) variables that might measure the same concept.

> **This does not harmonize variables automatically.** It produces ranked candidates
> for a human to review. Every suggestion should be checked against the survey
> documentation (universe, categories, coding) before use.

## How it works

`match_variables_original.py` (original) and `match_variables_refactored.py` implement the same
retrieve-then-rerank pipeline; the refactored one adds CLI options, batching and an
embedding cache. Pipeline:

1. **Load** the ATUS (2015–2019, household file) and ACS 2019 (household + person)
   data dictionaries from `fusionData/survey-processed/` (`.rds`).
2. **Classify and filter.** Each variable gets a rough domain (geography,
   demographic, labor, household, housing, time-use, derived, other). ATUS time-use /
   activity-duration variables are dropped because they have no ACS equivalent.
3. **Retrieve.** Variable name, description, categories, type, level and domain are
   joined into one text string and embedded with
   `sentence-transformers/all-mpnet-base-v2`. The top 25 ACS candidates per ATUS
   variable are taken by cosine similarity.
4. **Rerank.** Candidates are rescored with
   `cross-encoder/ms-marco-MiniLM-L-6-v2` plus hand-built harmonization heuristics:
   domain compatibility, label / name / category token overlap, matching type and
   respondent level, universe-compatibility penalties, a penalty for ID / weight /
   flag-like ACS variables, and a **reciprocal** bonus when the ATUS variable is also
   in the ACS variable's own top 25.
5. **Label and export.** The top 5 per ATUS variable are labeled
   `exact_match`, `close_match`, `derived_match`, `partial_overlap`, `weak_related`
   or `no_match`, then written to CSV for review.

If a manual gold-pair file is provided, known-correct pairs are flagged and the
script reports how many the model recovered in its top 5.

## Repository layout

```
.
├── match_variables_original.py             # original V4 script (unchanged, reference)
├── match_variables_refactored.py  # refactored version under test (same scoring, faster)
├── compare_runs.py                # diffs two runs' full_top5_debug.csv
├── requirements.txt        # direct Python dependencies
├── requirements-lock.txt   # exact pinned environment (pip freeze)
├── data/                   # inputs such as manual_gold_pairs.csv  (git-ignored)
└── outputs/                # run results, one folder per run       (git-ignored)
```

## Setup

Requires Python 3.11+ (recent pandas releases require it) and a local checkout of
`fusionData` containing the processed dictionaries.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install -r requirements.txt            # flexible
# or: pip install -r requirements-lock.txt # exact reproduction
```

The first run downloads the two Hugging Face models (a few hundred MB). A GPU is
used automatically if PyTorch can see one; CPU works but is slower.

## Usage

```bash
python match_variables_refactored.py --repo-root ../fusionData
```

The original script has no options: run it from this folder with `fusionData` at
`../fusionData` and the gold file at `outputs/manual_gold_pairs.csv`.

### Testing the refactor against the original

```bash
python match_variables_original.py
python match_variables_refactored.py --gold outputs/manual_gold_pairs.csv
python compare_runs.py outputs/run_<original>/full_top5_debug.csv outputs/run_<refactored>/full_top5_debug.csv
```

Expect `identical` (float scores are compared to 1e-3 to allow for GPU/CPU noise).

| Option          | Default                     | Purpose                                         |
|-----------------|-----------------------------|-------------------------------------------------|
| `--repo-root`   | `../fusionData`             | Location of the `fusionData` repo               |
| `--gold`        | `data/manual_gold_pairs.csv`| Optional hand-built reference pairs             |
| `--output-dir`  | `outputs/`                  | Parent folder for `run_<timestamp>/` results    |
| `--batch-size`  | `64`                        | Cross-encoder batch size (lower if out of memory)|

**Gold-pair file.** Optional CSV with at least `donor_var` and `acs_var` columns
(ATUS variable, matching ACS variable). Matching is case-insensitive.

## Outputs

Each run writes a new folder, `outputs/run_YYYYMMDD_HHMMSS/`:

| File                       | What it contains                                                                 |
|----------------------------|----------------------------------------------------------------------------------|
| `review_top5_grouped.csv`  | **Start here.** Top 5 candidates per ATUS variable, grouped by domain, known gold pairs first, with blank `manual_match` / `review_notes` columns to fill in |
| `model_new_candidates.csv` | Strong suggestions (`exact` / `close` / `derived`) that are *not* already gold pairs |
| `gold_pairs_missed.csv`    | Gold pairs the model did not return in its top 5 (useful for tuning)             |
| `full_top5_debug.csv`      | Every column and score component, for debugging the scoring                      |

### Handling outputs

- `outputs/` and `data/` are **git-ignored on purpose**. Results are regenerated by
  running the script and are timestamped, so they would bloat the repo and produce
  noisy diffs.
- **Share results** by sending the reviewed CSV directly, or attach it to a GitHub
  Release. Do not commit it.
- **Keep reviewed decisions** you want to preserve by copying the
  `manual_match` / `review_notes` work into a small, curated file (for example an
  updated `manual_gold_pairs.csv`) and storing that somewhere durable. If you want
  that one file versioned, add an exception to `.gitignore`, e.g.
  `!data/manual_gold_pairs.csv`.
- **Embeddings are cached** in `.cache/embeddings/` (also ignored). Delete the folder
  to force a re-encode; it rebuilds automatically if variable text or the model changes.
- Never commit survey microdata or large processed files. This repo only needs the
  data *dictionaries* (variable metadata), which are read from `fusionData`.

## Tuning

Thresholds and weights live at the top of the script and in
`heuristic_score` / `classify_match_type`. The score weights and cut-offs are
hand-set, not learned, so the gold pairs are the best way to check changes: re-run
and compare `gold_pairs_missed.csv` before and after.

## Version history

Earlier iterations (V1–V3: plain embeddings → heuristics → larger subsets) are
preserved in Git history rather than as commented-out code in the script.
