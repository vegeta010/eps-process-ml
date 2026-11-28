"""Phase 4: Leak-Free Predictive Modeling, Bootstrap Ensembles & SHAP Attribution.

Trains and evaluates pre-batch process models on data/processed/master_batches.parquet
following AGENTS.md guardrails:
  - Features strictly limited to recipe_controllable + context (NO downstream leakage,
    NO mid-batch telemetry, NO confounded mid-batch interventions).
  - Chronological 80/20 train/holdout split + 5-fold TimeSeriesSplit CV on train only.
  - Preprocessing fit strictly inside each fold (zero leakage).
  - Benchmarks: Naive Rolling Baseline, RidgeCV, Regularized LightGBM, Regularized XGBoost.
  - Slice-based error analysis by Reactor and Beads Type + 95% bootstrap MAE CIs.
  - SHAP beeswarm, top-10 dependence plots, and chronological residual drift plots on holdout.
  - Saves 25-model block-bootstrap LightGBM ensembles to models/<target>_bundle.joblib
    for Phase 5 safety-constrained setpoint optimization.

Outputs:
  - models/<target>_bundle.joblib
  - outputs/reports/model_evaluation.xlsx
  - outputs/charts/shap_beeswarm_<target>.png
  - outputs/charts/shap_dependence_<target>.png
  - outputs/charts/residuals_<target>.png
  - data/modeling_summary.json (safe aggregate metrics only, no raw rows)
"""

from __future__ import annotations

import json
import math
import warnings
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import shap
import xgboost as xgb
import xlsxwriter
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

CONFIG_PATH = Path("config/process_config.yaml")
MASTER_PATH = Path("data/processed/master_batches.parquet")
MODELS_DIR = Path("models")
CHARTS_DIR = Path("outputs/charts")
REPORT_XLSX = Path("outputs/reports/model_evaluation.xlsx")
SUMMARY_JSON = Path("data/modeling_summary.json")

# Physical sanity ranges to prevent data-entry decimal typos from corrupting regression loss
TARGET_SPECS: list[dict[str, Any]] = [
    {"col": "actual_cycle_min", "label": "Total Cycle Time (min)", "min": 300.0, "max": 2880.0, "top_dep": 10, "robust_loss": True},
    {"col": "process_cycle_excl_holding_min", "label": "Process Cycle Excl. Holding (min)", "min": 300.0, "max": 2400.0, "top_dep": 10, "robust_loss": True},
    {"col": "stage_heat_60_to_90_min", "label": "Heating 60->90°C (min)", "min": 20.0, "max": 240.0, "top_dep": 6, "robust_loss": True},
    {"col": "stage_bead_growth_hardening_min", "label": "Bead Growth & Hardening (min)", "min": 20.0, "max": 600.0, "top_dep": 6, "robust_loss": True},
    {"col": "stage_final_cooling_min", "label": "Final Cooling Duration (min)", "min": 15.0, "max": 720.0, "top_dep": 6, "robust_loss": True},
    {"col": "qc_mbs", "label": "Mean Bead Size MBS (mm)", "min": 0.25, "max": 2.50, "top_dep": 10, "robust_loss": False},
    {"col": "qc_yield_422", "label": "Grade 422 Yield (%)", "min": 0.0, "max": 100.0, "top_dep": 6, "robust_loss": False},
    {"col": "lot_pentane_pct_mean", "label": "Post-Lotting Pentane (%)", "min": 2.0, "max": 12.0, "top_dep": 6, "robust_loss": False},
    {"col": "lot_density_gpl_mean", "label": "Post-Lotting Density (g/L)", "min": 6.0, "max": 30.0, "top_dep": 6, "robust_loss": False},
    {"col": "lot_rmtv_ppm_mean", "label": "Post-Lotting RMTV (ppm)", "min": 10.0, "max": 10000.0, "top_dep": 6, "robust_loss": False},
    {"col": "lot_molecular_wt_mean", "label": "Post-Lotting Molecular Wt", "min": 50000.0, "max": 500000.0, "top_dep": 6, "robust_loss": False},
]

# Optional / mutually exclusive additives where NaN means 0.0 kg charged (NOT median!)
ZERO_FILL_ADDITIVES = {
    "chem_8d_polywax",
    "chem_8d_sasol_wax",
    "chem_amsd",
    "chem_10h_brominated_sp",
    "chem_5p",
}

# Calendar / high-cardinality person IDs that overfit on 3-month plant history
DROP_OVERFIT_CONTEXT = {
    "batch_start_month",
    "batch_start_dow",
    "batch_start_hour",
    "operator_start",
    "shift_incharge_start",
    "cw_pre2h_inlet_temp_c",
    "cw_pre2h_outlet_temp_c",
    "steam_pre2h_pressure_mean",
    "steam_pre2h_pressure_min",
}


# ---------------------------------------------------------------------------
# Preprocessing & Model Builders (Strictly In-Fold Safe)
# ---------------------------------------------------------------------------

def select_active_features(
    train_df: pd.DataFrame, candidate_cols: list[str]
) -> tuple[list[str], list[str], list[str]]:
    """Select non-constant physics/recipe features using ONLY training rows."""
    num_cols: list[str] = []
    cat_cols: list[str] = []
    for col in candidate_cols:
        if col in DROP_OVERFIT_CONTEXT or col not in train_df.columns:
            continue
        s = train_df[col]
        if col in ZERO_FILL_ADDITIVES:
            # Optional additives: keep if at least 10 non-zero observations exist in train
            s_filled = pd.to_numeric(s, errors="coerce").fillna(0.0)
            if int((s_filled > 0).sum()) < 10 or s_filled.nunique() < 2:
                continue
            num_cols.append(col)
            continue
        if s.isna().mean() > 0.70:
            continue
        if s.nunique(dropna=True) < 2:
            continue
        if pd.api.types.is_numeric_dtype(s):
            num_cols.append(col)
        else:
            cat_cols.append(col)
    return num_cols + cat_cols, num_cols, cat_cols


class TreePreprocessor:
    """In-fold safe imputer (0.0 for optional additives, median otherwise) + ordinal encoder."""

    def __init__(self, num_cols: list[str], cat_cols: list[str]) -> None:
        self.num_cols = list(num_cols)
        self.cat_cols = list(cat_cols)
        self.feature_names = self.num_cols + self.cat_cols
        self.num_fill_: dict[str, float] = {}
        self.cat_encoder_: OrdinalEncoder | None = None
        self.cat_categories_: dict[str, list[str]] = {}

    def fit(self, df: pd.DataFrame) -> "TreePreprocessor":
        for c in self.num_cols:
            if c in ZERO_FILL_ADDITIVES:
                self.num_fill_[c] = 0.0
            else:
                med = pd.to_numeric(df[c], errors="coerce").median()
                self.num_fill_[c] = float(med) if pd.notna(med) else 0.0
        if self.cat_cols:
            cat_df = df[self.cat_cols].fillna("__MISSING__").astype(str)
            self.cat_encoder_ = OrdinalEncoder(
                handle_unknown="use_encoded_value",
                unknown_value=-1,
                dtype=np.float64,
            )
            self.cat_encoder_.fit(cat_df)
            for c, cats in zip(self.cat_cols, self.cat_encoder_.categories_):
                self.cat_categories_[c] = [str(x) for x in cats]
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out: dict[str, Any] = {}
        for c in self.num_cols:
            out[c] = pd.to_numeric(df[c], errors="coerce").fillna(self.num_fill_[c]).astype(np.float64)
        if self.cat_cols and self.cat_encoder_ is not None:
            cat_df = df[self.cat_cols].fillna("__MISSING__").astype(str)
            enc = self.cat_encoder_.transform(cat_df)
            for idx, c in enumerate(self.cat_cols):
                out[c] = enc[:, idx]
        return pd.DataFrame(out, index=df.index)


def build_ridge_pipeline(num_cols: list[str], cat_cols: list[str]) -> Pipeline:
    zero_num = [c for c in num_cols if c in ZERO_FILL_ADDITIVES]
    med_num = [c for c in num_cols if c not in ZERO_FILL_ADDITIVES]
    transformers = []
    if zero_num:
        transformers.append(
            ("znum", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value=0.0)), ("sc", StandardScaler())]), zero_num)
        )
    if med_num:
        transformers.append(
            ("mnum", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), med_num)
        )
    if cat_cols:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="constant", fill_value="__MISSING__")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                cat_cols,
            )
        )
    pre = ColumnTransformer(transformers=transformers, remainder="drop")
    return Pipeline([("pre", pre), ("model", RidgeCV(alphas=np.logspace(-1, 4, 25)))])


def make_lgbm(
    cfg: dict[str, Any], seed: int = 42, n_train: int = 200, robust_loss: bool = False
) -> lgb.LGBMRegressor:
    min_child = max(12, min(22, n_train // 12))
    return lgb.LGBMRegressor(
        objective="regression_l1" if robust_loss else "regression",
        max_depth=3,
        num_leaves=7,
        min_child_samples=min_child,
        learning_rate=0.03,
        n_estimators=160,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_alpha=1.0,
        reg_lambda=5.0,
        random_state=seed,
        n_jobs=4,
        verbose=-1,
    )


def make_xgb(
    cfg: dict[str, Any], seed: int = 42, n_train: int = 200, robust_loss: bool = False
) -> xgb.XGBRegressor:
    min_child = max(8, min(18, n_train // 15))
    return xgb.XGBRegressor(
        objective="reg:absoluteerror" if robust_loss else "reg:squarederror",
        max_depth=3,
        min_child_weight=min_child,
        learning_rate=0.03,
        n_estimators=160,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=1.0,
        reg_lambda=5.0,
        random_state=seed,
        n_jobs=4,
        verbosity=0,
    )


def compute_recency_weights(n: int, half_life: float = 140.0) -> np.ndarray:
    """Mild causal exponential recency weighting (strictly inside training set)."""
    age = np.arange(n - 1, -1, -1, dtype=np.float64)
    w = np.power(0.5, age / half_life)
    return w / np.mean(w)


def fit_block_bootstrap_ensemble(
    X_full: pd.DataFrame,
    y_full: np.ndarray,
    cfg: dict[str, Any],
    n_models: int = 25,
    block_size: int = 8,
    robust_loss: bool = False,
) -> list[lgb.LGBMRegressor]:
    """Moving-block bootstrap ensemble preserving temporal autocorrelation."""
    n = len(X_full)
    rng = np.random.default_rng(2026)
    models: list[lgb.LGBMRegressor] = []
    max_start = max(1, n - block_size)
    base_w = compute_recency_weights(n)

    for i in range(n_models):
        idx_list: list[int] = []
        while len(idx_list) < n:
            start = int(rng.integers(0, max_start))
            idx_list.extend(range(start, min(start + block_size, n)))
        idx = np.array(idx_list[:n], dtype=int)
        model = make_lgbm(cfg, seed=100 + i, n_train=n, robust_loss=robust_loss)
        model.fit(X_full.iloc[idx], y_full[idx], sample_weight=base_w[idx])
        models.append(model)
    return models


def naive_rolling_predict(
    train_df: pd.DataFrame, eval_df: pd.DataFrame, target_col: str, window: int = 20
) -> np.ndarray:
    """Causal trailing-20-batch median by beads_type (falls back to global train median)."""
    global_med = float(train_df[target_col].tail(window).median())
    group_meds: dict[str, float] = {}
    if "beads_type" in train_df.columns:
        for bt, grp in train_df.groupby("beads_type"):
            group_meds[str(bt)] = float(grp[target_col].tail(window).median())
    preds = []
    for bt in eval_df["beads_type"].fillna("__MISSING__").astype(str):
        preds.append(group_meds.get(bt, global_med))
    return np.array(preds, dtype=np.float64)


def bootstrap_mae_ci(
    y_true: np.ndarray, y_pred: np.ndarray, n_boot: int = 500, seed: int = 42
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    errs = np.abs(y_true - y_pred)
    n = len(errs)
    if n < 5:
        m = float(np.mean(errs))
        return m, m
    means = [float(np.mean(errs[rng.integers(0, n, size=n)])) for _ in range(n_boot)]
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


# ---------------------------------------------------------------------------
# Plotting Helpers
# ---------------------------------------------------------------------------

def plot_residuals_over_time(
    train_dates: pd.Series,
    y_train: np.ndarray,
    pred_train: np.ndarray,
    test_dates: pd.Series,
    y_test: np.ndarray,
    pred_test: np.ndarray,
    title: str,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))

    # Left: Actual vs Predicted
    axes[0].scatter(y_train, pred_train, s=16, alpha=0.35, color="#4A5568", label="Train (80%)")
    axes[0].scatter(y_test, pred_test, s=28, alpha=0.85, color="#C53030", label="Chronological Holdout (20%)")
    lo = min(float(np.min(y_train)), float(np.min(y_test)), float(np.min(pred_test)))
    hi = max(float(np.max(y_train)), float(np.max(y_test)), float(np.max(pred_test)))
    axes[0].plot([lo, hi], [lo, hi], "k--", lw=1.2)
    axes[0].set_xlabel("Actual")
    axes[0].set_ylabel("Predicted (LightGBM)")
    axes[0].set_title(f"{title} — Actual vs Predicted")
    axes[0].legend(loc="best", fontsize=8.5)

    # Right: Residuals over time (drift check)
    res_tr = y_train - pred_train
    res_te = y_test - pred_test
    axes[1].scatter(train_dates, res_tr, s=14, alpha=0.35, color="#4A5568", label="Train Residuals")
    axes[1].scatter(test_dates, res_te, s=26, alpha=0.85, color="#C53030", label="Holdout Residuals")
    axes[1].axhline(0.0, color="black", ls="--", lw=1.1)
    if len(test_dates) > 0:
        axes[1].axvline(test_dates.iloc[0], color="#2B6CB0", ls=":", lw=1.5, label="Holdout Cutoff")
    axes[1].set_xlabel("Batch Start Date")
    axes[1].set_ylabel("Residual (Actual − Predicted)")
    axes[1].set_title(f"{title} — Chronological Residual Drift")
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    axes[1].legend(loc="best", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_shap_artifacts(
    lgbm_model: lgb.LGBMRegressor,
    X_holdout: pd.DataFrame,
    title: str,
    target_col: str,
    top_dep: int,
) -> list[dict[str, Any]]:
    explainer = shap.TreeExplainer(lgbm_model)
    shap_values = explainer.shap_values(X_holdout)
    if isinstance(shap_values, list):
        shap_values = shap_values[0]
    shap_arr = np.asarray(shap_values, dtype=np.float64)

    mean_abs = np.mean(np.abs(shap_arr), axis=0)
    order = np.argsort(mean_abs)[::-1]
    feature_names = list(X_holdout.columns)

    # 1. Beeswarm plot
    plt.figure(figsize=(10, 6.2))
    shap.summary_plot(
        shap_arr,
        X_holdout,
        max_display=15,
        show=False,
    )
    plt.title(f"SHAP Root-Cause Summary (Holdout) — {title}", fontsize=11)
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / f"shap_beeswarm_{target_col}.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 2. Top-N feature dependence grid
    k = min(top_dep, len(order))
    ncols = 5 if k >= 10 else 3
    nrows = math.ceil(k / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.6 * ncols, 3.2 * nrows))
    axes_flat = np.atleast_1d(axes).ravel()
    for i in range(len(axes_flat)):
        ax = axes_flat[i]
        if i >= k:
            ax.axis("off")
            continue
        f_idx = int(order[i])
        f_name = feature_names[f_idx]
        x_vals = X_holdout.iloc[:, f_idx].values
        s_vals = shap_arr[:, f_idx]
        ax.scatter(x_vals, s_vals, s=22, alpha=0.75, c=s_vals, cmap="coolwarm", edgecolors="none")
        ax.axhline(0.0, color="#4A5568", ls="--", lw=0.9)
        ax.set_title(f"#{i+1}: {f_name}\n(mean|SHAP|={mean_abs[f_idx]:.3f})", fontsize=8.5)
        ax.set_xlabel("Feature Value", fontsize=7.5)
        ax.set_ylabel("SHAP Impact", fontsize=7.5)
        ax.tick_params(labelsize=7.5)
    fig.suptitle(f"Top-{k} SHAP Feature Dependence (Holdout) — {title}", fontsize=11, y=1.01)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / f"shap_dependence_{target_col}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    top_drivers = []
    for rank, idx in enumerate(order[:12], start=1):
        f_name = feature_names[int(idx)]
        # Signed Spearman correlation between feature value and its SHAP impact (directionality)
        x_col = X_holdout.iloc[:, int(idx)].values
        s_col = shap_arr[:, int(idx)]
        direction = "flat"
        if np.std(x_col) > 1e-12 and np.std(s_col) > 1e-12:
            corr = float(np.corrcoef(x_col, s_col)[0, 1])
            direction = "positive" if corr > 0.1 else "negative" if corr < -0.1 else "non-monotonic"
        top_drivers.append(
            {
                "rank": rank,
                "feature": f_name,
                "mean_abs_shap": round(float(mean_abs[int(idx)]), 4),
                "direction": direction,
            }
        )
    return top_drivers


# ---------------------------------------------------------------------------
# Excel Export
# ---------------------------------------------------------------------------

def _write_sheet(wb: xlsxwriter.Workbook, name: str, df: pd.DataFrame, hdr_fmt: Any) -> None:
    ws = wb.add_worksheet(name[:31])
    ws.write_row(0, 0, list(df.columns), hdr_fmt)
    for r_idx, row in enumerate(df.itertuples(index=False), start=1):
        for c_idx, val in enumerate(row):
            if val is None or (isinstance(val, float) and (math.isnan(val) or math.isinf(val))):
                ws.write_blank(r_idx, c_idx, None)
            elif isinstance(val, (int, np.integer)):
                ws.write_number(r_idx, c_idx, int(val))
            elif isinstance(val, (float, np.floating)):
                ws.write_number(r_idx, c_idx, round(float(val), 4))
            else:
                ws.write_string(r_idx, c_idx, str(val))
    for c_idx, col in enumerate(df.columns):
        width = max(len(str(col)), *(len(str(x)) for x in df[col].head(40))) if len(df) else len(str(col))
        ws.set_column(c_idx, c_idx, min(width + 3, 40))


# ---------------------------------------------------------------------------
# Main Training Pipeline
# ---------------------------------------------------------------------------

def run_training() -> None:
    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    pl_df = pl.read_parquet(MASTER_PATH)
    pdf = pl_df.to_pandas().sort_values("batch_start_time").reset_index(drop=True)

    # Derived clean in-reactor process cycle time (excluding downstream waiting queue holding time)
    pdf["process_cycle_excl_holding_min"] = pdf["actual_cycle_min"] - pdf["stage_batch_holding_min"].fillna(0.0)

    # Strictly pre-batch features ONLY (recipe_controllable + context)
    controllable_cfg = list(cfg["features"]["recipe_controllable"])
    context_cfg = list(cfg["features"]["context"])
    candidate_features = controllable_cfg + context_cfg

    holdout_frac = float(cfg["modeling"]["holdout_fraction"])
    cv_splits_cfg = int(cfg["modeling"]["cv_splits"])
    bootstrap_n = int(cfg["modeling"]["bootstrap_n"])
    slice_cols = list(cfg["modeling"]["slice_columns"])

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)

    model_rows: list[dict[str, Any]] = []
    slice_rows: list[dict[str, Any]] = []
    shap_rows: list[dict[str, Any]] = []
    sanity_rows: list[dict[str, Any]] = []
    summary_targets: dict[str, Any] = {}

    for spec in TARGET_SPECS:
        tcol = spec["col"]
        tlabel = spec["label"]
        robust = bool(spec.get("robust_loss", False))
        if tcol not in pdf.columns:
            continue

        raw_valid = pdf.dropna(subset=[tcol, "batch_start_time"]).copy()
        n_raw = len(raw_valid)
        mask_sane = (raw_valid[tcol] >= spec["min"]) & (raw_valid[tcol] <= spec["max"])
        n_dropped_insane = int((~mask_sane).sum())
        df_t = raw_valid.loc[mask_sane].sort_values("batch_start_time").reset_index(drop=True)
        n_clean = len(df_t)

        sanity_rows.append(
            {
                "target": tcol,
                "label": tlabel,
                "n_non_null": n_raw,
                "dropped_out_of_physical_range": n_dropped_insane,
                "valid_min": spec["min"],
                "valid_max": spec["max"],
                "n_clean": n_clean,
            }
        )

        if n_clean < 80:
            print(f"[SKIP] {tcol}: only {n_clean} clean rows (<80).")
            continue

        # Strict chronological 80/20 split
        split_idx = int(round(n_clean * (1.0 - holdout_frac)))
        train_df = df_t.iloc[:split_idx].copy()
        test_df = df_t.iloc[split_idx:].copy()

        # Feature selection strictly on train_df
        active_feats, num_cols, cat_cols = select_active_features(train_df, candidate_features)
        active_controllables = [c for c in controllable_cfg if c in active_feats]
        active_contexts = [c for c in context_cfg if c in active_feats]

        y_train = train_df[tcol].astype(np.float64).values
        y_test = test_df[tcol].astype(np.float64).values

        # 1. TimeSeriesSplit CV strictly inside train_df
        n_splits = min(cv_splits_cfg, max(3, len(train_df) // 35))
        tscv = TimeSeriesSplit(n_splits=n_splits)

        cv_metrics: dict[str, list[tuple[float, float]]] = {
            "Naive_Rolling": [],
            "Ridge": [],
            "LightGBM": [],
            "XGBoost": [],
        }

        for tr_i, va_i in tscv.split(train_df):
            tr_fold = train_df.iloc[tr_i]
            va_fold = train_df.iloc[va_i]
            y_tr_f = y_train[tr_i]
            y_va_f = y_train[va_i]
            w_tr_f = compute_recency_weights(len(tr_fold))

            # Naive rolling
            p_naive = naive_rolling_predict(tr_fold, va_fold, tcol)
            cv_metrics["Naive_Rolling"].append(
                (float(mean_absolute_error(y_va_f, p_naive)), float(root_mean_squared_error(y_va_f, p_naive)))
            )

            # Ridge (in-fold preprocessing)
            ridge = build_ridge_pipeline(num_cols, cat_cols)
            ridge.fit(tr_fold[active_feats], y_tr_f, model__sample_weight=w_tr_f)
            p_ridge = ridge.predict(va_fold[active_feats])
            cv_metrics["Ridge"].append(
                (float(mean_absolute_error(y_va_f, p_ridge)), float(root_mean_squared_error(y_va_f, p_ridge)))
            )

            # Tree preprocessing strictly inside fold
            tpre = TreePreprocessor(num_cols, cat_cols).fit(tr_fold)
            X_tr_f = tpre.transform(tr_fold)
            X_va_f = tpre.transform(va_fold)

            lgbm_f = make_lgbm(cfg, seed=42, n_train=len(tr_fold), robust_loss=robust)
            lgbm_f.fit(X_tr_f, y_tr_f, sample_weight=w_tr_f)
            p_lgb = lgbm_f.predict(X_va_f)
            cv_metrics["LightGBM"].append(
                (float(mean_absolute_error(y_va_f, p_lgb)), float(root_mean_squared_error(y_va_f, p_lgb)))
            )

            xgb_f = make_xgb(cfg, seed=42, n_train=len(tr_fold), robust_loss=robust)
            xgb_f.fit(X_tr_f, y_tr_f, sample_weight=w_tr_f)
            p_xgb = xgb_f.predict(X_va_f)
            cv_metrics["XGBoost"].append(
                (float(mean_absolute_error(y_va_f, p_xgb)), float(root_mean_squared_error(y_va_f, p_xgb)))
            )

        # 2. Final fit on 80% train_df -> evaluate on untouched 20% holdout test_df
        w_train = compute_recency_weights(len(train_df))
        tpre_holdout = TreePreprocessor(num_cols, cat_cols).fit(train_df)
        X_train_t = tpre_holdout.transform(train_df)
        X_test_t = tpre_holdout.transform(test_df)

        pred_naive_te = naive_rolling_predict(train_df, test_df, tcol)

        ridge_final = build_ridge_pipeline(num_cols, cat_cols)
        ridge_final.fit(train_df[active_feats], y_train, model__sample_weight=w_train)
        pred_ridge_te = ridge_final.predict(test_df[active_feats])

        lgbm_holdout = make_lgbm(cfg, seed=42, n_train=len(train_df), robust_loss=robust)
        lgbm_holdout.fit(X_train_t, y_train, sample_weight=w_train)
        pred_lgb_tr = lgbm_holdout.predict(X_train_t)
        pred_lgb_te = lgbm_holdout.predict(X_test_t)

        xgb_holdout = make_xgb(cfg, seed=42, n_train=len(train_df), robust_loss=robust)
        xgb_holdout.fit(X_train_t, y_train, sample_weight=w_train)
        pred_xgb_te = xgb_holdout.predict(X_test_t)

        holdout_preds = {
            "Naive_Rolling": pred_naive_te,
            "Ridge": pred_ridge_te,
            "LightGBM": pred_lgb_te,
            "XGBoost": pred_xgb_te,
        }

        target_model_summary = {}
        for m_name, p_te in holdout_preds.items():
            cv_mae = float(np.mean([x[0] for x in cv_metrics[m_name]]))
            cv_rmse = float(np.mean([x[1] for x in cv_metrics[m_name]]))
            te_mae = float(mean_absolute_error(y_test, p_te))
            te_rmse = float(root_mean_squared_error(y_test, p_te))
            te_r2 = float(r2_score(y_test, p_te))
            ci_lo, ci_hi = bootstrap_mae_ci(y_test, p_te)
            row = {
                "target": tcol,
                "label": tlabel,
                "model": m_name,
                "n_train": len(train_df),
                "n_holdout": len(test_df),
                "n_features": len(active_feats),
                "cv_mae": round(cv_mae, 4),
                "cv_rmse": round(cv_rmse, 4),
                "holdout_mae": round(te_mae, 4),
                "holdout_mae_ci95_lo": round(ci_lo, 4),
                "holdout_mae_ci95_hi": round(ci_hi, 4),
                "holdout_rmse": round(te_rmse, 4),
                "holdout_r2": round(te_r2, 4),
            }
            model_rows.append(row)
            target_model_summary[m_name] = row

        # 3. Slice-based holdout evaluation (LightGBM)
        test_eval = test_df.copy()
        test_eval["_y_true"] = y_test
        test_eval["_y_pred"] = pred_lgb_te
        for scol in slice_cols:
            if scol not in test_eval.columns:
                continue
            for sval, grp in test_eval.groupby(scol):
                if len(grp) < 3:
                    continue
                slice_rows.append(
                    {
                        "target": tcol,
                        "slice_col": scol,
                        "slice_val": str(sval),
                        "n_holdout": int(len(grp)),
                        "lgbm_mae": round(float(mean_absolute_error(grp["_y_true"], grp["_y_pred"])), 4),
                        "lgbm_rmse": round(float(root_mean_squared_error(grp["_y_true"], grp["_y_pred"])), 4),
                        "mean_bias_pred_minus_actual": round(float((grp["_y_pred"] - grp["_y_true"]).mean()), 4),
                    }
                )

        # 4. Charts: Residual drift + SHAP Beeswarm & Dependence on holdout
        plot_residuals_over_time(
            train_df["batch_start_time"],
            y_train,
            pred_lgb_tr,
            test_df["batch_start_time"],
            y_test,
            pred_lgb_te,
            tlabel,
            CHARTS_DIR / f"residuals_{tcol}.png",
        )
        top_drivers = plot_shap_artifacts(
            lgbm_holdout,
            X_test_t,
            tlabel,
            tcol,
            top_dep=int(spec["top_dep"]),
        )
        for drv in top_drivers:
            shap_rows.append({"target": tcol, **drv})

        # 5. Train 25-model block-bootstrap ensemble on ALL clean historical batches for Phase 5
        active_full, num_full, cat_full = select_active_features(df_t, candidate_features)
        tpre_full = TreePreprocessor(num_full, cat_full).fit(df_t)
        X_full_t = tpre_full.transform(df_t)
        y_full = df_t[tcol].astype(np.float64).values
        ensemble = fit_block_bootstrap_ensemble(
            X_full_t, y_full, cfg, n_models=bootstrap_n, block_size=8, robust_loss=robust
        )

        bundle = {
            "target_col": tcol,
            "target_label": tlabel,
            "n_total_clean": n_clean,
            "feature_names": active_full,
            "num_cols": num_full,
            "cat_cols": cat_full,
            "controllable_cols": [c for c in controllable_cfg if c in active_full],
            "context_cols": [c for c in context_cfg if c in active_full],
            "preprocessor": tpre_full,
            "ensemble_models": ensemble,
            "holdout_metrics": target_model_summary,
            "top_shap_drivers": top_drivers,
        }
        joblib.dump(bundle, MODELS_DIR / f"{tcol}_bundle.joblib", compress=3)

        summary_targets[tcol] = {
            "label": tlabel,
            "n_clean": n_clean,
            "dropped_typos": n_dropped_insane,
            "n_train": len(train_df),
            "n_holdout": len(test_df),
            "holdout_date_range": [
                str(test_df["batch_start_time"].min()),
                str(test_df["batch_start_time"].max()),
            ],
            "n_features": len(active_feats),
            "active_controllables": active_controllables,
            "models": target_model_summary,
            "top_5_shap_drivers": top_drivers[:5],
        }

        lgb_m = target_model_summary["LightGBM"]
        nv_m = target_model_summary["Naive_Rolling"]
        rg_m = target_model_summary["Ridge"]
        xgb_m = target_model_summary["XGBoost"]
        print(
            f"[{tcol:31s}] n={n_clean:3d} (drop={n_dropped_insane}) | Holdout MAE: "
            f"Naive={nv_m['holdout_mae']:.3f}, Ridge={rg_m['holdout_mae']:.3f}, "
            f"LGBM={lgb_m['holdout_mae']:.3f} (R2={lgb_m['holdout_r2']:.2f}), XGB={xgb_m['holdout_mae']:.3f}"
        )

    # Export Excel report
    REPORT_XLSX.parent.mkdir(parents=True, exist_ok=True)
    wb = xlsxwriter.Workbook(str(REPORT_XLSX))
    hdr_fmt = wb.add_format({"bold": True, "bg_color": "#1F4E78", "font_color": "#FFFFFF", "border": 1})
    _write_sheet(wb, "Model_Comparison", pd.DataFrame(model_rows), hdr_fmt)
    _write_sheet(wb, "Slice_Metrics_Holdout", pd.DataFrame(slice_rows), hdr_fmt)
    _write_sheet(wb, "Top_SHAP_Drivers", pd.DataFrame(shap_rows), hdr_fmt)
    _write_sheet(wb, "Target_Sanity_Audit", pd.DataFrame(sanity_rows), hdr_fmt)
    wb.close()

    # Export safe aggregate summary JSON
    SUMMARY_JSON.write_text(
        json.dumps(
            {
                "targets": summary_targets,
                "slice_metrics": slice_rows,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"\nSaved evaluation report -> {REPORT_XLSX}")
    print(f"Saved model bundles     -> {MODELS_DIR}/ ({len(summary_targets)} targets x {bootstrap_n} bootstrap LGBMs)")
    print(f"Saved summary JSON      -> {SUMMARY_JSON}")


if __name__ == "__main__":
    run_training()
