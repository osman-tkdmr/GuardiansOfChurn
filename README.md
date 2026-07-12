# Guardians of Churn

An end-to-end customer-churn prediction system for a Turkish telecom operator, built as a bootcamp
capstone and reworked here into a leakage-safe, production-minded pipeline. Churn is modeled
independently for three customer segments — **broadband**, **prepaid**, **postpaid** — each with
its own feature set, class balance, and ensemble of LightGBM, XGBoost, CatBoost, and a PyTorch MLP,
tuned with Optuna and benchmarked against a reference PySpark RandomForest baseline.

## Highlights

- **Leakage-safe by construction.** A single stratified train/test split is assigned once on raw
  data (`helper.assign_split`) and threaded through every later stage — the KNN imputer, the
  RandomForest feature selector, and every model's CV fold are fit on train rows only, recovered
  downstream via `model_utils.split_from_column` rather than re-split at each stage.
- **Business framing, not just AUC.** Churn is a rare event (0.3%–2.9% depending on segment), so
  the primary metric is ROC-AUC — but the pipeline also reports **precision/recall/lift at the
  top-k% riskiest customers** (`model_utils.lift_and_precision_at_k`), translating model quality
  into a number a retention team can act on directly ("targeting the riskiest 5% captures X% of
  actual churners").
- **Cost-aware hyperparameter search.** Each segment has ~3.3M rows, so HPO runs Optuna over a
  stratified subsample with internal 3-fold cross-validation and per-fold pruning (rather than a
  single noisy train/val split), then re-fits the winning configuration with full 5-fold CV on the
  complete training set.
- **Resumable by default.** Optuna studies persist to SQLite and CV fold artifacts are cached to
  disk, so an interrupted multi-hour run picks up where it left off instead of recomputing
  everything.
- **Interpretable where it counts.** A weighted 4-model ensemble has no single SHAP explanation, so
  SHAP summary plots are generated per GBM component instead — giving stakeholders a feature-level
  explanation layer the ensemble itself can't provide.

## Results

Test-set ROC-AUC, 5-fold CV ensemble vs. individual models vs. baseline (last full run —
see note below):

| Segment   | Baseline (RF) | LightGBM | XGBoost | CatBoost | MLP    | **Ensemble** | Δ vs. baseline |
|-----------|---------------|----------|---------|----------|--------|--------------|-----------------|
| Broadband | 0.6284        | 0.6226   | 0.6352  | 0.6299   | 0.6304 | **0.6330**   | +0.0046         |
| Prepaid   | 0.7099        | 0.7093   | 0.7112  | 0.7116   | 0.7099 | **0.7113**   | +0.0014         |
| Postpaid  | 0.7792        | 0.7826   | 0.7822  | 0.7821   | 0.7815 | **0.7821**   | +0.0029         |

Full per-segment metrics (OOF + test ROC-AUC/PR-AUC, ensemble weights, and the precision/lift-at-k
table) land in `models/<segment>/{summary.json,ensemble_weights.json,lift_table.csv}`; the
cross-segment rollup above is `models/summary_all_segments.csv`.

> **Note:** this table is from the run predating the latest round of fixes (HPO moved from a
> single train/val split to 3-fold CV, two feature-engineering scale bugs corrected). Numbers will
> shift slightly once the pipeline is re-run end-to-end — see [Running](#running).

Churn rate varies sharply by segment, which is why ROC-AUC (rather than accuracy) is the primary
metric and every model uses class weighting (`scale_pos_weight` / `auto_class_weights="Balanced"` /
weighted `BCEWithLogitsLoss`) instead of resampling.

## Pipeline

Six stages, run in order, each consuming the previous stage's output from `Data/`:

1. **`1-download_files.py`** — downloads the 10 source `capstone.N.jsonl.gz` files.
2. **`2-jsonls2csv.py`** — flattens JSONL into `all_data.csv` via DuckDB, one-hot encoding the
   `apps` list column.
3. **`3-analysis.ipynb`** — EDA, splits `all_data.csv` by `service_type` into per-segment CSVs, and
   assigns a single stratified 85/15 train/test split (`helper.assign_split`) before any imputation
   or feature selection is fit.
4. **`4-miss_filling.ipynb`** — per-segment KNN imputation (`helper.knn_imputation`), fit only on
   train rows, producing `filled_<segment>.csv`.
5. **`5-feature_engineering.ipynb`** — per-segment feature engineering (ratios, interaction terms,
   time-based features, satisfaction/risk composite scores, log transforms) and feature selection,
   producing fully numeric `model_ready_<segment>.csv`.
6. **`6-model.ipynb`** — Optuna HPO with internal 3-fold CV, a final 5-fold CV per model, Optuna-
   weighted ensembling, evaluation (ROC-AUC/PR-AUC + precision/lift-at-k), and SHAP
   interpretability, for all three segments, using shared logic from `model_utils.py`.

The train/test split from step 3 flows through every later stage untouched — no stage re-splits
the data, which would leak information between the imputer/feature-selector and the eventual model
evaluation.

`helper.py` holds the EDA/imputation utilities used by notebooks 3–4. `model_utils.py` holds all
HPO/CV/ensemble/evaluation logic for notebook 6, shared across the three segments so training logic
is never duplicated per segment.

## Setup

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/). From the repo root:

```bash
uv sync
```

## Running

```bash
uv run python 1-download_files.py
uv run python 2-jsonls2csv.py
# then run 3-analysis.ipynb, 4-miss_filling.ipynb, 5-feature_engineering.ipynb in order
```

For `6-model.ipynb`, a `SMOKE_TEST` flag near the top switches between a fast sanity run and the
full training run:

- `SMOKE_TEST = True` — tiny subsample, ~3 Optuna trials/model with 2-fold HPO-CV, 2-fold final
  CV, 5 MLP epochs. Confirms the pipeline runs end-to-end in minutes. Writes to
  `models_smoketest/` / `optuna_studies_smoketest/`.
- `SMOKE_TEST = False` — full run: 400k-row HPO subsample with 3-fold HPO-CV, 60 Optuna
  trials/GBM (40 for MLP), 5-fold final CV, up to 50 MLP epochs. Writes to `models/` /
  `optuna_studies/`. Takes on the order of hours; intended for a headless run, e.g.
  `jupyter nbconvert --execute 6-model.ipynb`.

Always run the smoke test first. Optuna studies (`optuna_studies*/*.db`) and CV fold outputs are
resumable/cached, so an interrupted or re-run notebook picks up where it left off instead of
recomputing everything — except after a hyperparameter-search change like the HPO-CV redesign, in
which case delete `models/` first, since the CV-fold cache is keyed on file existence, not on the
hyperparameters that produced it.

## Project structure

```
1-download_files.py         # download raw JSONL
2-jsonls2csv.py              # flatten JSONL -> CSV (DuckDB)
3-analysis.ipynb             # EDA + segment split + train/test split
4-miss_filling.ipynb         # KNN missing-value imputation
5-feature_engineering.ipynb  # feature engineering + selection
6-model.ipynb                # HPO, CV, ensembling, evaluation, SHAP
helper.py                    # shared EDA/imputation helpers (notebooks 3-4)
model_utils.py                # shared HPO/CV/ensemble/eval logic (notebook 6)
models/                      # trained model artifacts, per segment/model
optuna_studies/               # Optuna HPO study databases (sqlite)
models_smoketest/, optuna_studies_smoketest/   # smoke-test counterparts
```

Raw and intermediate data (`Data/`) is gitignored — multi-GB CSV/JSONL files never belong in
version control. Notebook outputs are cleared before commit to keep diffs readable; re-run the
pipeline (or the smoke test) to reproduce them.

## Tech stack

Python 3.12 · pandas · scikit-learn · LightGBM · XGBoost · CatBoost · PyTorch · Optuna · SHAP ·
DuckDB · uv

## License

MIT — see `LICENSE`.
