"""Reusable HPO / CV / ensemble / evaluation logic for model.ipynb.

Shared across the three churn segments (broadband, prepaid, postpaid): each
segment calls the same functions here with its own data, so the training
logic itself is never duplicated per segment.
"""
from __future__ import annotations

import gc
import json
import random
import re
from pathlib import Path

import catboost as cb
import joblib
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import shap
import torch
import torch.nn as nn
import xgboost as xgb
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

optuna.logging.set_verbosity(optuna.logging.WARNING)

# --------------------------------------------------------------------------
# Constants / paths
# --------------------------------------------------------------------------
SEED = 42
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent / "Data"
STUDIES_DIR = BASE_DIR / "optuna_studies"
ARTIFACTS_DIR = BASE_DIR / "models"

MODEL_NAMES = ["lightgbm", "xgboost", "catboost", "mlp"]
NEEDS_SANITIZED_NAMES = {"lightgbm": True, "xgboost": False, "catboost": False, "mlp": False}
BASELINE_AUC = {"Broadband": 0.6284, "Postpaid": 0.7792, "Prepaid": 0.7099}
EARLY_STOPPING_ROUNDS = 50


def configure_run(smoke_test: bool = False) -> tuple[Path, Path]:
    """Point STUDIES_DIR/ARTIFACTS_DIR at real or smoke-test paths. Call once at notebook startup."""
    global STUDIES_DIR, ARTIFACTS_DIR
    suffix = "_smoketest" if smoke_test else ""
    STUDIES_DIR = BASE_DIR / f"optuna_studies{suffix}"
    ARTIFACTS_DIR = BASE_DIR / f"models{suffix}"
    STUDIES_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    return STUDIES_DIR, ARTIFACTS_DIR


def set_global_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --------------------------------------------------------------------------
# Data loading / splitting
# --------------------------------------------------------------------------
def load_segment(segment: str, downcast: bool = True) -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / f"model_ready_{segment}.csv")
    if downcast:
        float_cols = df.select_dtypes(include="float64").columns
        int_cols = df.select_dtypes(include="int64").columns
        df[float_cols] = df[float_cols].astype(np.float32)
        df[int_cols] = df[int_cols].astype(np.int32)
    df["churn"] = df["churn"].astype(np.int8)
    return df


def sanitize_column_names(columns) -> dict[str, str]:
    mapping = {}
    seen = {}
    for col in columns:
        sanitized = re.sub(r"[^0-9a-zA-Z_]+", "_", col)
        if sanitized[:1].isdigit():
            sanitized = f"f_{sanitized}"
        if sanitized in seen:
            seen[sanitized] += 1
            sanitized = f"{sanitized}_{seen[sanitized]}"
        else:
            seen[sanitized] = 0
        mapping[col] = sanitized
    return mapping


def get_feature_matrix(df: pd.DataFrame, model_name: str, column_mapping: dict) -> pd.DataFrame:
    if NEEDS_SANITIZED_NAMES.get(model_name, False):
        return df.rename(columns=column_mapping)
    return df


def make_holdout_split(df: pd.DataFrame, target: str = "churn", test_size: float = 0.15, seed: int = SEED):
    train_df, test_df = train_test_split(df, test_size=test_size, stratify=df[target], random_state=seed)
    assert set(train_df.index).isdisjoint(set(test_df.index)), "train/test index overlap detected"
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


def split_from_column(df: pd.DataFrame, split_col: str = "split"):
    """Recover the train/test split assigned upstream (helper.assign_split, before the KNN
    imputer and RandomForest feature-selector in notebooks 4/5 were fit) instead of drawing a
    fresh random split here — re-splitting at the modeling stage would let rows that were used
    to fit the imputer/feature-selector land in the modeling test set (or vice versa), which is
    exactly the train/test leakage make_holdout_split is meant to prevent in the first place."""
    values = set(df[split_col].unique())
    assert values <= {"train", "test"}, f"unexpected values in '{split_col}': {values}"
    train_df = df[df[split_col] == "train"].drop(columns=[split_col]).reset_index(drop=True)
    test_df = df[df[split_col] == "test"].drop(columns=[split_col]).reset_index(drop=True)
    assert len(train_df) > 0 and len(test_df) > 0, "empty train or test split"
    return train_df, test_df


def compute_pos_weight(y) -> float:
    y = np.asarray(y)
    n_pos = (y == 1).sum()
    n_neg = (y == 0).sum()
    return float(n_neg / max(n_pos, 1))


def stratified_subsample_split(df_train: pd.DataFrame, target: str = "churn",
                                subsample_n: int = 400_000, seed: int = SEED) -> pd.DataFrame:
    """Draw ONE stratified subsample, to be split into CV folds inside objective_fn."""
    n = min(subsample_n, len(df_train))
    subsample, _ = train_test_split(df_train, train_size=n, stratify=df_train[target], random_state=seed)
    return subsample.reset_index(drop=True)


# --------------------------------------------------------------------------
# Hyperparameter search spaces
# --------------------------------------------------------------------------
def suggest_lightgbm_params(trial: optuna.Trial) -> dict:
    return {
        "num_leaves": trial.suggest_int("num_leaves", 16, 255, log=True),
        "max_depth": trial.suggest_int("max_depth", 4, 12),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "min_child_samples": trial.suggest_int("min_child_samples", 5, 200, log=True),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
        "bagging_fraction": trial.suggest_float("bagging_fraction", 0.5, 1.0),
        "bagging_freq": 1,
        "feature_fraction": trial.suggest_float("feature_fraction", 0.5, 1.0),
    }


def suggest_xgboost_params(trial: optuna.Trial) -> dict:
    return {
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 20, log=True),
        "gamma": trial.suggest_float("gamma", 1e-8, 5.0, log=True),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
    }


def suggest_catboost_params(trial: optuna.Trial) -> dict:
    return {
        "depth": trial.suggest_int("depth", 4, 10),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 10.0, log=True),
        "random_strength": trial.suggest_float("random_strength", 1e-8, 10.0, log=True),
        "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 1.0),
    }


def suggest_mlp_params(trial: optuna.Trial) -> dict:
    n_layers = trial.suggest_int("n_layers", 1, 4)
    hidden_dims = [trial.suggest_categorical(f"hidden_dim_{i}", [32, 64, 128, 256]) for i in range(n_layers)]
    return {
        "hidden_dims": hidden_dims,
        "dropout": trial.suggest_float("dropout", 0.0, 0.5),
        "lr": trial.suggest_float("lr", 1e-4, 1e-2, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
        "batch_size": trial.suggest_categorical("batch_size", [256, 512, 1024, 2048]),
    }


PARAM_SUGGESTERS = {
    "lightgbm": suggest_lightgbm_params,
    "xgboost": suggest_xgboost_params,
    "catboost": suggest_catboost_params,
    "mlp": suggest_mlp_params,
}


def normalize_params(model_name: str, raw_params: dict) -> dict:
    """optuna study.best_params is flat (e.g. hidden_dim_0, hidden_dim_1, ...) for MLP;
    reshape it back into the structured dict fit_one_model expects. No-op for the 3 GBMs."""
    if model_name != "mlp":
        return dict(raw_params)
    n_layers = raw_params["n_layers"]
    hidden_dims = [raw_params[f"hidden_dim_{i}"] for i in range(n_layers)]
    return {
        "hidden_dims": hidden_dims,
        "dropout": raw_params["dropout"],
        "lr": raw_params["lr"],
        "weight_decay": raw_params["weight_decay"],
        "batch_size": raw_params["batch_size"],
    }


# --------------------------------------------------------------------------
# Model builders (GBMs) + fit wrappers (early stopping differs per library)
# --------------------------------------------------------------------------
def build_lightgbm_model(params: dict, pos_weight: float, seed: int) -> lgb.LGBMClassifier:
    return lgb.LGBMClassifier(
        **params, n_estimators=2000, scale_pos_weight=pos_weight,
        random_state=seed, n_jobs=-1, verbosity=-1,
    )


def build_xgboost_model(params: dict, pos_weight: float, seed: int) -> xgb.XGBClassifier:
    return xgb.XGBClassifier(
        **params, n_estimators=2000, scale_pos_weight=pos_weight,
        random_state=seed, n_jobs=-1, eval_metric="auc", tree_method="hist",
        early_stopping_rounds=EARLY_STOPPING_ROUNDS,
    )


def build_catboost_model(params: dict, pos_weight: float, seed: int) -> cb.CatBoostClassifier:
    # CatBoost recomputes class weights internally from whatever y is passed to .fit(),
    # so it doesn't need the externally-computed pos_weight (kept in the signature for
    # a uniform (params, pos_weight, seed) builder interface across the 3 GBMs).
    return cb.CatBoostClassifier(
        **params, iterations=2000, auto_class_weights="Balanced",
        random_seed=seed, thread_count=-1, verbose=False,
    )


BUILDERS = {"lightgbm": build_lightgbm_model, "xgboost": build_xgboost_model, "catboost": build_catboost_model}


def fit_lightgbm(model, X_tr, y_tr, X_val, y_val):
    model.fit(
        X_tr, y_tr, eval_set=[(X_val, y_val)], eval_metric="auc",
        callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False), lgb.log_evaluation(0)],
    )
    return model


def fit_xgboost(model, X_tr, y_tr, X_val, y_val):
    model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
    return model


def fit_catboost(model, X_tr, y_tr, X_val, y_val):
    model.fit(
        X_tr, y_tr, eval_set=(X_val, y_val),
        early_stopping_rounds=EARLY_STOPPING_ROUNDS, use_best_model=True, verbose=False,
    )
    return model


FIT_FUNCS = {"lightgbm": fit_lightgbm, "xgboost": fit_xgboost, "catboost": fit_catboost}


def fit_gbm(model_name: str, model, X_tr, y_tr, X_val, y_val):
    return FIT_FUNCS[model_name](model, X_tr, y_tr, X_val, y_val)


# --------------------------------------------------------------------------
# MLP (PyTorch)
# --------------------------------------------------------------------------
class MLPNet(nn.Module):
    def __init__(self, n_features: int, hidden_dims: list[int], dropout: float):
        super().__init__()
        layers = []
        in_dim = n_features
        for h in hidden_dims:
            layers += [nn.Linear(in_dim, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
            in_dim = h
        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_mlp(params: dict, X_tr, y_tr, X_val, y_val, pos_weight: float, seed: int,
              max_epochs: int = 50, patience: int = 5, trial: optuna.Trial | None = None) -> "FittedMLP":
    torch.manual_seed(seed)
    device = get_device()

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(np.asarray(X_tr, dtype=np.float32))
    X_val_s = scaler.transform(np.asarray(X_val, dtype=np.float32))

    y_tr_arr = np.asarray(y_tr, dtype=np.float32)
    y_val_arr = np.asarray(y_val, dtype=np.float32)

    train_ds = TensorDataset(torch.from_numpy(X_tr_s), torch.from_numpy(y_tr_arr))
    train_loader = DataLoader(train_ds, batch_size=params["batch_size"], shuffle=True)

    model = MLPNet(X_tr_s.shape[1], params["hidden_dims"], params["dropout"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=params["lr"], weight_decay=params["weight_decay"])
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, dtype=torch.float32, device=device))

    X_val_t = torch.from_numpy(X_val_s).to(device)

    best_auc = -np.inf
    best_state = None
    epochs_no_improve = 0

    for epoch in range(max_epochs):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_proba = torch.sigmoid(model(X_val_t)).cpu().numpy()
        val_auc = roc_auc_score(y_val_arr, val_proba)

        if trial is not None:
            trial.report(val_auc, epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

        if val_auc > best_auc:
            best_auc = val_auc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                break

    model.load_state_dict(best_state)
    return FittedMLP(model, scaler, device, params, best_val_auc=best_auc)


# --------------------------------------------------------------------------
# Fitted-model wrappers (uniform .predict_proba / .save / .load across all 4 models)
# --------------------------------------------------------------------------
class FittedGBM:
    def __init__(self, model):
        self.model = model

    def predict_proba(self, X):
        return self.model.predict_proba(X)[:, 1]

    def save(self, path_stub: Path):
        joblib.dump(self.model, f"{path_stub}.joblib")

    @classmethod
    def load(cls, path_stub: Path) -> "FittedGBM":
        return cls(joblib.load(f"{path_stub}.joblib"))


class FittedMLP:
    def __init__(self, model: MLPNet, scaler: StandardScaler, device: torch.device, params: dict,
                 best_val_auc: float | None = None):
        self.model = model
        self.scaler = scaler
        self.device = device
        self.params = params
        self.best_val_auc = best_val_auc

    def predict_proba(self, X):
        self.model.eval()
        Xs = self.scaler.transform(np.asarray(X, dtype=np.float32))
        with torch.no_grad():
            proba = torch.sigmoid(self.model(torch.from_numpy(Xs).to(self.device))).cpu().numpy()
        return proba

    def save(self, path_stub: Path):
        torch.save({"state_dict": self.model.state_dict(), "params": self.params}, f"{path_stub}.pt")
        joblib.dump(self.scaler, f"{path_stub}_scaler.joblib")

    @classmethod
    def load(cls, path_stub: Path, n_features: int) -> "FittedMLP":
        device = get_device()
        ckpt = torch.load(f"{path_stub}.pt", map_location=device, weights_only=False)
        model = MLPNet(n_features, ckpt["params"]["hidden_dims"], ckpt["params"]["dropout"]).to(device)
        model.load_state_dict(ckpt["state_dict"])
        scaler = joblib.load(f"{path_stub}_scaler.joblib")
        return cls(model, scaler, device, ckpt["params"])


def fit_one_model(model_name: str, params: dict, X_tr, y_tr, X_val, y_val, seed: int, trial=None):
    """Single dispatch point used by both the HPO objective and the final 5-fold CV runner."""
    pos_weight = compute_pos_weight(y_tr)
    if model_name == "mlp":
        return train_mlp(params, X_tr, y_tr, X_val, y_val, pos_weight, seed, trial=trial)
    model = BUILDERS[model_name](params, pos_weight, seed)
    model = fit_gbm(model_name, model, X_tr, y_tr, X_val, y_val)
    return FittedGBM(model)


# --------------------------------------------------------------------------
# Optuna HPO
# --------------------------------------------------------------------------
def objective_fn(trial: optuna.Trial, model_name: str, X, y, seed: int = SEED,
                  cv_folds: int = 3) -> float:
    """CV-mean AUC across cv_folds StratifiedKFold splits of the HPO subsample. Pruning is
    per-fold (not per-epoch): MLP's per-epoch trial.report inside train_mlp would collide
    step-indices across folds (fold 2's epoch 0 overwrites fold 1's epoch 0 in Optuna's flat
    step->value dict), so every model is fit with trial=None per fold and the fold-mean AUC
    is reported/pruned on once per fold instead."""
    params = PARAM_SUGGESTERS[model_name](trial)
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    fold_aucs = []
    for fold_idx, (tr_idx, val_idx) in enumerate(skf.split(X, y)):
        X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
        y_tr, y_val = y.iloc[tr_idx], y.iloc[val_idx]
        fitted = fit_one_model(model_name, params, X_tr, y_tr, X_val, y_val, seed + fold_idx, trial=None)
        fold_aucs.append(float(roc_auc_score(y_val, fitted.predict_proba(X_val))))

        trial.report(float(np.mean(fold_aucs)), step=fold_idx)
        if trial.should_prune():
            raise optuna.TrialPruned()
    return float(np.mean(fold_aucs))


def run_hpo(model_name: str, segment: str, X, y, n_trials: int,
            cv_folds: int = 3, seed: int = SEED) -> optuna.Study:
    STUDIES_DIR.mkdir(parents=True, exist_ok=True)
    # study name is versioned by cv_folds so old single-split-scored trials (from before the
    # CV redesign) are never mixed into the new CV-mean trial history
    study_name = f"{segment}_{model_name}_cv{cv_folds}"
    storage = f"sqlite:///{STUDIES_DIR / f'{study_name}.db'}"
    study = optuna.create_study(
        study_name=study_name, storage=storage, direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed),
        # n_warmup_steps is in units of "folds reported" now (was epoch-scale before the CV
        # redesign) — with only cv_folds steps total, a value of 5 would never allow pruning
        pruner=optuna.pruners.MedianPruner(n_warmup_steps=1),
        load_if_exists=True,
    )
    n_completed = sum(1 for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE)
    remaining = max(0, n_trials - n_completed)
    if remaining > 0:
        study.optimize(
            lambda trial: objective_fn(trial, model_name, X, y, seed, cv_folds),
            n_trials=remaining, show_progress_bar=False,
        )
    return study


# --------------------------------------------------------------------------
# Full-data 5-fold CV / OOF runner
# --------------------------------------------------------------------------
def run_cv_oof(model_name: str, segment: str, X_train_full: pd.DataFrame, y_train_full,
               best_params: dict, X_test: pd.DataFrame | None = None,
               n_splits: int = 5, seed: int = SEED, force: bool = False) -> dict:
    out_dir = ARTIFACTS_DIR / segment / model_name
    out_dir.mkdir(parents=True, exist_ok=True)
    oof_path = out_dir / "oof.npy"
    test_path = out_dir / "test_pred.npy"
    scores_path = out_dir / "fold_scores.json"

    if not force and oof_path.exists() and scores_path.exists() and (X_test is None or test_path.exists()):
        cached_oof = np.load(oof_path)
        cached_test = np.load(test_path) if test_path.exists() else None
        stale = cached_oof.shape[0] != len(X_train_full) or (
            X_test is not None and cached_test is not None and cached_test.shape[0] != len(X_test)
        )
        if not stale:
            return {
                "oof_pred": cached_oof,
                "test_pred": cached_test,
                "fold_scores": json.loads(scores_path.read_text()),
            }
        print(f"[run_cv_oof] stale cache for {segment}/{model_name} "
              f"(cached oof len={cached_oof.shape[0]}, expected {len(X_train_full)}) — recomputing")

    X = X_train_full.reset_index(drop=True)
    y = pd.Series(np.asarray(y_train_full)).reset_index(drop=True)

    oof_pred = np.full(len(X), np.nan, dtype=np.float64)
    test_pred = np.zeros(len(X_test), dtype=np.float64) if X_test is not None else None
    fold_aucs = []

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for fold_idx, (tr_idx, val_idx) in enumerate(skf.split(X, y)):
        X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
        y_tr, y_val = y.iloc[tr_idx], y.iloc[val_idx]
        fold_seed = seed + fold_idx

        fitted = fit_one_model(model_name, best_params, X_tr, y_tr, X_val, y_val, fold_seed)
        val_proba = fitted.predict_proba(X_val)
        oof_pred[val_idx] = val_proba
        fold_aucs.append(float(roc_auc_score(y_val, val_proba)))
        fitted.save(out_dir / f"fold{fold_idx}")

        if X_test is not None:
            test_pred += fitted.predict_proba(X_test) / n_splits

        del fitted
        gc.collect()

    assert not np.isnan(oof_pred).any(), "OOF predictions contain NaN — not every row was covered exactly once"

    fold_scores = {"fold_auc": fold_aucs, "mean": float(np.mean(fold_aucs)), "std": float(np.std(fold_aucs))}
    np.save(oof_path, oof_pred)
    if test_pred is not None:
        np.save(test_path, test_pred)
    scores_path.write_text(json.dumps(fold_scores))

    return {"oof_pred": oof_pred, "test_pred": test_pred, "fold_scores": fold_scores}


# --------------------------------------------------------------------------
# Ensemble (Optuna-tuned weighted blend of OOF predictions)
# --------------------------------------------------------------------------
def optimize_ensemble_weights(y_true, oof_preds: dict[str, np.ndarray], n_trials: int = 200,
                               seed: int = SEED) -> dict[str, float]:
    model_names = list(oof_preds.keys())
    y_true = np.asarray(y_true)

    def _objective(trial: optuna.Trial) -> float:
        raw = np.array([trial.suggest_float(f"w_{m}", 0.0, 1.0) for m in model_names])
        weights = raw / raw.sum() if raw.sum() > 0 else np.full(len(model_names), 1.0 / len(model_names))
        blend = sum(w * oof_preds[m] for w, m in zip(weights, model_names))
        return roc_auc_score(y_true, blend)

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(_objective, n_trials=n_trials, show_progress_bar=False)

    raw = np.array([study.best_params[f"w_{m}"] for m in model_names])
    weights = raw / raw.sum() if raw.sum() > 0 else np.full(len(model_names), 1.0 / len(model_names))
    return {m: float(w) for m, w in zip(model_names, weights)}


def apply_ensemble(preds: dict[str, np.ndarray], weights: dict[str, float]) -> np.ndarray:
    return sum(weights[m] * preds[m] for m in preds)


# --------------------------------------------------------------------------
# Evaluation / reporting
# --------------------------------------------------------------------------
def evaluate_predictions(y_true, y_pred_proba) -> dict:
    return {
        "roc_auc": float(roc_auc_score(y_true, y_pred_proba)),
        "pr_auc": float(average_precision_score(y_true, y_pred_proba)),
    }


def lift_and_precision_at_k(y_true, y_pred_proba, k_fractions: list[float] = [0.01, 0.05, 0.1, 0.2]) -> pd.DataFrame:
    """Precision/recall/lift when targeting the top-k fraction of customers by predicted churn
    risk — translates ROC-AUC/PR-AUC into a retention-campaign framing (how many actual churners
    would a campaign targeting the top-k% riskiest customers capture, vs. targeting at random)."""
    y_true = np.asarray(y_true)
    y_pred_proba = np.asarray(y_pred_proba)
    n = len(y_true)
    order = np.argsort(-y_pred_proba)
    y_sorted = y_true[order]
    overall_rate = y_true.mean()

    rows = []
    for k in k_fractions:
        n_targeted = max(1, int(round(k * n)))
        targeted = y_sorted[:n_targeted]
        n_churners_in_k = int(targeted.sum())
        precision = n_churners_in_k / n_targeted
        recall = n_churners_in_k / max(1, int(y_true.sum()))
        lift = precision / overall_rate if overall_rate > 0 else np.nan
        rows.append({
            "k_fraction": k, "n_targeted": n_targeted,
            "precision_at_k": precision, "recall_at_k": recall,
            "lift": lift, "overall_churn_rate": float(overall_rate),
        })
    return pd.DataFrame(rows)


def build_summary_table(all_segment_results: dict) -> pd.DataFrame:
    rows = []
    for segment, res in all_segment_results.items():
        baseline = BASELINE_AUC.get(segment.capitalize())
        for model_name, metrics in res.items():
            test_auc = metrics.get("test_auc")
            rows.append({
                "segment": segment,
                "model": model_name,
                "oof_auc": metrics.get("oof_auc"),
                "oof_pr_auc": metrics.get("oof_pr_auc"),
                "test_auc": test_auc,
                "test_pr_auc": metrics.get("test_pr_auc"),
                "baseline_auc": baseline,
                "delta_vs_baseline": (test_auc - baseline) if (test_auc is not None and baseline is not None) else None,
            })
    return pd.DataFrame(rows)


def plot_segment_comparison(summary_df: pd.DataFrame):
    segments = summary_df["segment"].unique()
    fig, axes = plt.subplots(1, len(segments), figsize=(6 * len(segments), 5), sharey=True)
    if len(segments) == 1:
        axes = [axes]
    for ax, segment in zip(axes, segments):
        sub = summary_df[summary_df["segment"] == segment]
        ax.bar(sub["model"], sub["test_auc"], color="#4C72B0")
        baseline = sub["baseline_auc"].iloc[0] if not sub.empty else None
        if baseline is not None and not pd.isna(baseline):
            ax.axhline(baseline, color="#C44E52", linestyle="--", label=f"Baseline ({baseline:.4f})")
            ax.legend()
        ax.set_title(segment.capitalize())
        ax.set_ylabel("Test ROC-AUC")
        ax.set_ylim(0.5, 1.0)
        ax.grid(axis="y", alpha=0.3)
        ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------
# Interpretability (SHAP) — GBMs only, MLP has no TreeExplainer equivalent
# --------------------------------------------------------------------------
def load_fold_model(segment: str, model_name: str, fold_idx: int = 0) -> FittedGBM:
    return FittedGBM.load(ARTIFACTS_DIR / segment / model_name / f"fold{fold_idx}")


def compute_shap_values(model, X_sample: pd.DataFrame, sample_size: int = 5000, seed: int = SEED):
    if len(X_sample) > sample_size:
        X_sample = X_sample.sample(n=sample_size, random_state=seed)
    explainer = shap.TreeExplainer(model)
    return explainer(X_sample), X_sample


def plot_shap_summary(shap_values, top_n: int = 20):
    shap.summary_plot(shap_values, max_display=top_n, show=False)
    fig = plt.gcf()
    fig.tight_layout()
    return fig
