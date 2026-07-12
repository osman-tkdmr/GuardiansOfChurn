# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A telecom customer-churn prediction pipeline (Turkish telco capstone project). Raw JSONL customer
records are downloaded, cleaned, split into three customer segments (**broadband**, **prepaid**,
**postpaid**), and modeled independently with an ensemble of GBMs + a PyTorch MLP. Primary metric
is ROC-AUC, compared against a reference PySpark RandomForest baseline
(`BASELINE_AUC` in `model_utils.py`).

This directory (`My_solution_after_camp/`) is the actual project; the git repo root is one level up
(`GuardiansOfChurn/`), which also contains the sibling `Data/` directory (gitignored — multi-GB
CSV/JSONL files, never committed) and the `uv`-managed `pyproject.toml` / `.venv` for the whole repo.
Notebook markdown/prose is largely in Turkish.

## Pipeline (run in order)

Each stage reads/writes `../Data/*.csv` and must be run before the next:

1. `1-download_files.py` — downloads the 10 `capstone.N.jsonl.gz` source files into `../Data/`.
2. `2-jsonls2csv.py` — uses DuckDB to flatten the JSONL files into `../Data/all_data.csv`, one-hot
   encoding the `apps` list column into individual boolean app columns.
3. `3-analysis.ipynb` — EDA, splits `all_data.csv` by `service_type` into per-segment CSVs, and
   assigns the train/test split (`helper.assign_split`) **once**, before any imputation or feature
   selection.
4. `4-miss_filling.ipynb` — per-segment KNN-based missing-value imputation (`helper.knn_imputation`),
   fit only on train rows, producing `filled_<segment>.csv`.
5. `5-feature_engineering.ipynb` — per-segment feature engineering (ratios, interaction terms,
   time-based features, satisfaction/risk composite scores, log transforms) and feature selection,
   producing fully numeric `model_ready_<segment>.csv` files consumed directly by modeling.
6. `6-model.ipynb` — HPO, cross-validation, ensembling, evaluation, and SHAP interpretability for
   all three segments, using `model_utils.py`.

`helper.py` backs notebooks 3–4 (EDA + imputation helpers). `model_utils.py` backs notebook 6
(HPO/CV/ensemble/eval helpers), and is intentionally the single place all three segments' training
logic lives — notebook 6 never reimplements this logic per segment, it just calls these functions
with different data.

## The train/test split is load-bearing — do not re-split downstream

`helper.assign_split` performs one stratified 85/15 split on the raw data in notebook 3, before
imputation or feature selection are fit, and stores the result as a `split` column that flows
through every later CSV. Notebooks 4–6 must fit all statistics (KNN imputer, feature selectors,
models) **only** on rows where `split == "train"`, then apply to `test` rows.

Modeling stage recovers this split via `model_utils.split_from_column` rather than drawing a fresh
random split — re-splitting at that stage would let rows used to fit the upstream imputer/feature
selector leak into the modeling test set (or vice versa). If you touch splitting logic anywhere in
the pipeline, preserve this single-split-flows-through-everything invariant.

## Running the modeling notebook (`6-model.ipynb`)

Controlled by a `SMOKE_TEST` flag near the top of the notebook:

- `SMOKE_TEST = True`: tiny subsample, ~3 Optuna trials per model, 2-fold CV, 5 MLP epochs — verifies
  the pipeline runs end-to-end in minutes. Writes to `optuna_studies_smoketest/` and
  `models_smoketest/` (via `model_utils.configure_run(smoke_test=True)`).
- `SMOKE_TEST = False`: full run — 400k subsample for HPO, 60 Optuna trials per GBM (40 for MLP),
  5-fold CV, 50 MLP epochs. Writes to `optuna_studies/` and `models/`. Takes on the order of hours;
  intended to run headless, e.g. `jupyter nbconvert --execute 6-model.ipynb`.

**Always run the smoke test and confirm it passes before flipping to a full run.**

Optuna studies persist to sqlite (`optuna_studies*/​<segment>_<model>.db`) and are resumable —
`run_hpo` only runs the remaining trials needed to reach `n_trials`, so re-running after an
interruption continues rather than restarting. `run_cv_oof` similarly skips recomputation if
`oof.npy`/`fold_scores.json` already exist for a segment/model (pass `force=True` to override).

Per-segment/per-model artifacts land in `models<_smoketest>/<segment>/<model_name>/`: one
`foldN.joblib` (GBMs) or `foldN.pt` + `foldN_scaler.joblib` (MLP) per CV fold, plus `oof.npy`,
`test_pred.npy`, `fold_scores.json`. Ensemble weights and per-segment summaries land at
`models<_smoketest>/<segment>/ensemble_weights.json` and `summary.json`, with an
all-segment rollup at `models<_smoketest>/summary_all_segments.csv`.

## Segment-specific modeling notes

- LightGBM needs sanitized column names (`model_utils.sanitize_column_names` /
  `NEEDS_SANITIZED_NAMES`); XGBoost/CatBoost/MLP use the raw feature-engineered column names.
- All four models share one dispatch point, `model_utils.fit_one_model`, keyed by
  `model_name in {"lightgbm", "xgboost", "catboost", "mlp"}` — new models should be added as a new
  builder/fit pair wired into `BUILDERS`/`FIT_FUNCS`/`PARAM_SUGGESTERS`, not as a parallel code path.
- Class imbalance is handled per-library: `scale_pos_weight` for LightGBM/XGBoost,
  `auto_class_weights="Balanced"` for CatBoost, a weighted `BCEWithLogitsLoss` for the MLP.
- SHAP interpretability (`compute_shap_values`/`plot_shap_summary`) only covers the three GBMs
  (`shap.TreeExplainer`) — the ensemble and MLP have no direct SHAP equivalent, so SHAP is run per
  fold-0 GBM model as a proxy for feature importance.

## Environment

Python 3.12, dependency-managed with `uv` (`pyproject.toml`/`uv.lock` live at the repo root,
`GuardiansOfChurn/`, one level above this directory). Key libraries: `duckdb` (stage 2), `pandas`/
`scikit-learn` (imputation, feature engineering), `lightgbm`/`xgboost`/`catboost`/`torch` (modeling),
`optuna` (HPO + ensemble weighting), `shap` (interpretability). There is no test suite — this is a
notebook-driven pipeline; correctness is checked by running the smoke test and inspecting the
resulting metrics/summary tables, not by unit tests.
