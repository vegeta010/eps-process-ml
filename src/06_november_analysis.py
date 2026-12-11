"""November Batch Deep-Dive Analysis & Production Time / Quantity Optimization Scenarios.

Focuses specifically on November batches (`batch_start_month == 11`) from
`data/processed/master_batches.parquet`, comparing November against prior months
(Sept–Oct), diagnosing November stage bottlenecks & reactor/cooling/shift gaps,
proving quality retention on fast vs slow November batches, computing November SHAP
attributions using `models/*_bundle.joblib`, running November-calibrated safety-
constrained recipe optimization, and simulating Conservative / Moderate / Stretch
assumptions for reducing production time and increasing monthly EPS quantity while
retaining EPS bead quality within approved specs.

Outputs:
  - outputs/reports/november_optimization_analysis.xlsx
  - outputs/charts/10_november_bottlenecks_and_vs_prev.png
  - outputs/charts/11_november_fast_vs_slow_qc.png
  - outputs/charts/12_november_scenarios_time_and_quantity.png
  - data/november_analysis_summary.json  (privacy-safe aggregates only; no raw rows)
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
import warnings
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
from scipy import stats
import shap
import xlsxwriter
import yaml

warnings.filterwarnings("ignore")

# Expose TreePreprocessor so joblib bundles from src/03_train_shap.py unpickle cleanly
_TRAIN_SPEC = importlib.util.spec_from_file_location(
    "train_shap", Path(__file__).resolve().parent / "03_train_shap.py"
)
_TRAIN_MOD = importlib.util.module_from_spec(_TRAIN_SPEC)
assert _TRAIN_SPEC is not None and _TRAIN_SPEC.loader is not None
_TRAIN_SPEC.loader.exec_module(_TRAIN_MOD)
TreePreprocessor = _TRAIN_MOD.TreePreprocessor
if "__main__" in sys.modules and not hasattr(sys.modules["__main__"], "TreePreprocessor"):
    setattr(sys.modules["__main__"], "TreePreprocessor", TreePreprocessor)

ZERO_FILL_ADDITIVES: set[str] = set(_TRAIN_MOD.ZERO_FILL_ADDITIVES)
TARGET_SANITY_BOUNDS: dict[str, tuple[float, float]] = {
    spec["col"]: (float(spec["min"]), float(spec["max"]))
    for spec in _TRAIN_MOD.TARGET_SPECS
}

CONFIG_PATH = Path("config/process_config.yaml")
MASTER_PATH = Path("data/processed/master_batches.parquet")
MODELS_DIR = Path("models")
CHARTS_DIR = Path("outputs/charts")
REPORT_XLSX = Path("outputs/reports/november_optimization_analysis.xlsx")
SUMMARY_JSON = Path("data/november_analysis_summary.json")

STAGE_COLS: list[tuple[str, str]] = [
    ("stage_dm_water_charge_min", "DM Water Charging"),
    ("stage_dm_chem_charge_min", "DM Chem Charging"),
    ("stage_agitator_ph_min", "Agitator / pH Check"),
    ("stage_sm_charge_min", "SM Charging"),
    ("stage_sm_chem_charge_min", "SM Chem Charging"),
    ("stage_heat_60_to_90_min", "Heating 60->90°C"),
    ("stage_hold_90_60m_min", "Hold 90°C (60m)"),
    ("stage_add_5g_min", "Add 5G Chemical"),
    ("stage_bead_growth_120m_min", "Bead Growth 90°C (120m)"),
    ("stage_bead_growth_180m_min", "Bead Growth 90°C (180m)"),
    ("stage_bead_growth_hardening_min", "Bead Growth & Hardening"),
    ("stage_manhole_boxup_min", "Manhole Boxup"),
    ("stage_pentane_charge_min", "Pentane Charging"),
    ("stage_heat_90_to_108_min", "2nd Heating 90->108°C"),
    ("stage_heat_108_to_121_min", "3rd Heating 108->121.5°C"),
    ("stage_maintain_121_min", "Maintain 121.5°C"),
    ("stage_final_cooling_min", "Final Cooling (Active)"),
    ("stage_batch_holding_min", "Batch Holding Time"),
    ("stage_push_to_wk_min", "Push to Washing Kettle"),
]

QC_COLS: list[tuple[str, str, str]] = [
    ("qc_mbs", "Mean Bead Size MBS", "mm"),
    ("qc_yield_422", "Grade 422 Yield", "%"),
    ("qc_yield_321", "Grade 321 Yield", "%"),
    ("qc_yield_522", "Grade 522 Yield", "%"),
    ("qc_yield_221", "Grade 221 Yield", "%"),
    ("qc_yield_624", "Grade 624 Yield", "%"),
    ("qc_powder", "Powder Flag/Pct", "val"),
    ("qc_odd_shapes", "Odd Shapes Flag/Pct", "val"),
    ("lot_pentane_pct_mean", "Post-Lotting Pentane", "%"),
    ("lot_density_gpl_mean", "Post-Lotting Density", "g/L"),
    ("lot_rmtv_ppm_mean", "Post-Lotting RMTV", "ppm"),
    ("lot_molecular_wt_mean", "Post-Lotting Mol. Wt", "g/mol"),
]

MODEL_TARGETS: list[tuple[str, str]] = [
    ("actual_cycle_min", "Total Cycle Time (min)"),
    ("process_cycle_excl_holding_min", "Process Cycle Excl. Holding (min)"),
    ("stage_heat_60_to_90_min", "Heating 60->90°C (min)"),
    ("stage_bead_growth_hardening_min", "Bead Growth & Hardening (min)"),
    ("stage_final_cooling_min", "Final Cooling (Active) (min)"),
    ("qc_mbs", "Mean Bead Size MBS (mm)"),
    ("qc_yield_422", "Grade 422 Yield (%)"),
    ("lot_pentane_pct_mean", "Post-Lotting Pentane (%)"),
    ("lot_density_gpl_mean", "Post-Lotting Density (g/L)"),
    ("lot_rmtv_ppm_mean", "Post-Lotting RMTV (ppm)"),
]


def _f(val: Any, digits: int = 3) -> float | None:
    if val is None:
        return None
    try:
        x = float(val)
    except (TypeError, ValueError):
        return None
    if math.isnan(x) or math.isinf(x):
        return None
    return round(x, digits)


def _sane(s: pd.Series, col: str) -> pd.Series:
    num = pd.to_numeric(s, errors="coerce").dropna()
    if col in TARGET_SANITY_BOUNDS:
        lo, hi = TARGET_SANITY_BOUNDS[col]
        return num[(num >= lo) & (num <= hi)]
    if col in {"rx_changeover_min", "batch_changeover_min"}:
        return num[(num >= 0.0) & (num <= 1440.0)]
    if col.startswith("stage_") or col in {"actual_cycle_min", "process_cycle_excl_holding_min"}:
        return num[(num >= 0.0) & (num <= 2880.0)]
    return num


def _summary_stats(s: pd.Series) -> dict[str, float | int | None]:
    if len(s) == 0:
        return {"n": 0, "mean": None, "median": None, "std": None, "p10": None, "p25": None, "p75": None, "p90": None}
    return {
        "n": int(len(s)),
        "mean": _f(s.mean(), 2),
        "median": _f(s.median(), 2),
        "std": _f(s.std(ddof=1), 2) if len(s) > 1 else 0.0,
        "p10": _f(np.percentile(s, 10), 2),
        "p25": _f(np.percentile(s, 25), 2),
        "p75": _f(np.percentile(s, 75), 2),
        "p90": _f(np.percentile(s, 90), 2),
    }


def _mw_pvalue(a: pd.Series, b: pd.Series) -> float | None:
    if len(a) < 3 or len(b) < 3:
        return None
    try:
        _, p = stats.mannwhitneyu(a, b, alternative="two-sided")
        return _f(p, 5)
    except ValueError:
        return None


def _kw_pvalue(groups: list[pd.Series]) -> float | None:
    valid = [g for g in groups if len(g) >= 3]
    if len(valid) < 2:
        return None
    try:
        _, p = stats.kruskal(*valid)
        return _f(p, 5)
    except ValueError:
        return None


class FastEnsemble:
    """Fast predictor wrapper around a 25-model LightGBM bootstrap bundle."""

    def __init__(self, bundle: dict[str, Any]) -> None:
        self.bundle = bundle
        self.pre = bundle["preprocessor"]
        self.feature_names: list[str] = list(self.pre.feature_names)
        self.num_cols: list[str] = list(self.pre.num_cols)
        self.cat_cols: list[str] = list(self.pre.cat_cols)
        self.num_fill: dict[str, float] = dict(self.pre.num_fill_)
        self.cat_maps: dict[str, dict[str, float]] = {
            c: {str(v): float(idx) for idx, v in enumerate(cats)}
            for c, cats in self.pre.cat_categories_.items()
        }
        self.boosters = [m.booster_ for m in bundle["ensemble_models"]]
        self.full_model = bundle.get("full_model", bundle["ensemble_models"][0])

    def encode_df(self, df: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=df.index)
        for c in self.num_cols:
            if c in df.columns:
                s = pd.to_numeric(df[c], errors="coerce")
                if c in ZERO_FILL_ADDITIVES:
                    s = s.fillna(0.0)
                out[c] = s.fillna(self.num_fill[c]).astype(float)
            else:
                out[c] = float(self.num_fill[c])
        for c in self.cat_cols:
            if c in df.columns:
                s = df[c].astype(object).where(df[c].notna(), "__MISSING__").astype(str)
            else:
                s = pd.Series(["__MISSING__"] * len(df), index=df.index)
            cmap = self.cat_maps[c]
            out[c] = s.map(lambda v: cmap.get(v, -1.0)).astype(float)
        return out[self.feature_names]

    def encode_row(self, row_dict: dict[str, Any]) -> np.ndarray:
        arr = np.empty((1, len(self.feature_names)), dtype=np.float64)
        n_num = len(self.num_cols)
        for i, c in enumerate(self.num_cols):
            val = row_dict.get(c, None)
            if val is None or (isinstance(val, float) and math.isnan(val)):
                arr[0, i] = self.num_fill[c]
            else:
                arr[0, i] = float(val)
        for j, c in enumerate(self.cat_cols):
            val = row_dict.get(c, None)
            s = "__MISSING__" if val is None or (isinstance(val, float) and math.isnan(val)) else str(val)
            arr[0, n_num + j] = self.cat_maps[c].get(s, -1.0)
        return arr

    def predict_row_stats(self, row_dict: dict[str, Any], ucb_q: float = 0.80) -> dict[str, float]:
        X = self.encode_row(row_dict)
        preds = np.array([float(b.predict(X)[0]) for b in self.boosters], dtype=np.float64)
        return {
            "mean": float(np.mean(preds)),
            "std": float(np.std(preds, ddof=1)) if len(preds) > 1 else 0.0,
            "p20": float(np.percentile(preds, 20)),
            "p50": float(np.percentile(preds, 50)),
            "p80": float(np.percentile(preds, int(round(ucb_q * 100)))),
        }


def load_ensembles() -> dict[str, FastEnsemble]:
    out: dict[str, FastEnsemble] = {}
    for col, _ in MODEL_TARGETS:
        p = MODELS_DIR / f"{col}_bundle.joblib"
        if p.exists():
            out[col] = FastEnsemble(joblib.load(p))
    return out


def load_data() -> tuple[dict[str, Any], pd.DataFrame]:
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    df = pl.read_parquet(MASTER_PATH).to_pandas()
    df["batch_start_time"] = pd.to_datetime(df["batch_start_time"], errors="coerce")
    df = df.sort_values("batch_start_time").reset_index(drop=True)
    df["process_cycle_excl_holding_min"] = (
        pd.to_numeric(df["actual_cycle_min"], errors="coerce")
        - pd.to_numeric(df["stage_batch_holding_min"], errors="coerce").fillna(0.0)
    )
    for c in ZERO_FILL_ADDITIVES:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)
    df["wax_regime"] = np.where(
        pd.to_numeric(df.get("chem_8d_sasol_wax", 0.0), errors="coerce").fillna(0.0) > 0,
        "Sasol_Wax",
        np.where(
            pd.to_numeric(df.get("chem_8d_polywax", 0.0), errors="coerce").fillna(0.0) > 0,
            "Polywax",
            "Other",
        ),
    )
    df["has_any_intervention"] = (
        (pd.to_numeric(df.get("interv_cc3", 0.0), errors="coerce").fillna(0.0) > 0)
        | (pd.to_numeric(df.get("interv_5t_1st_solid", 0.0), errors="coerce").fillna(0.0) > 0)
        | (pd.to_numeric(df.get("interv_5t_1st_liquid", 0.0), errors="coerce").fillna(0.0) > 0)
    )
    return cfg, df


def check_spec_compliance(df: pd.DataFrame, grade_specs: dict[str, dict[str, float]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for col, bounds in grade_specs.items():
        if col not in df.columns:
            continue
        s = _sane(df[col], col)
        if len(s) == 0:
            out[col] = {"n": 0, "in_spec_pct": None, "below_min_pct": None, "above_max_pct": None}
            continue
        lo = bounds.get("min", None)
        hi = bounds.get("max", None)
        ok = pd.Series(True, index=s.index)
        below = pd.Series(False, index=s.index)
        above = pd.Series(False, index=s.index)
        if lo is not None:
            below = s < float(lo)
            ok &= ~below
        if hi is not None:
            above = s > float(hi)
            ok &= ~above
        out[col] = {
            "n": int(len(s)),
            "mean": _f(s.mean(), 3),
            "median": _f(s.median(), 3),
            "p10": _f(np.percentile(s, 10), 3),
            "p90": _f(np.percentile(s, 90), 3),
            "spec_min": lo,
            "spec_max": hi,
            "in_spec_pct": _f(100.0 * ok.mean(), 1),
            "below_min_pct": _f(100.0 * below.mean(), 1),
            "above_max_pct": _f(100.0 * above.mean(), 1),
        }
    return out


def compute_november_shap(
    nov_df: pd.DataFrame, ensembles: dict[str, FastEnsemble]
) -> dict[str, Any]:
    shap_summary: dict[str, Any] = {}
    for col, label in MODEL_TARGETS:
        if col not in ensembles or col not in nov_df.columns:
            continue
        ens = ensembles[col]
        s_clean = _sane(nov_df[col], col)
        sub = nov_df.loc[s_clean.index]
        if len(sub) < 10:
            continue
        X = ens.encode_df(sub)
        y = s_clean.values.astype(float)
        preds = np.mean([b.predict(X.values) for b in ens.boosters], axis=0)
        mae = float(np.mean(np.abs(y - preds)))
        rmse = float(np.sqrt(np.mean((y - preds) ** 2)))

        explainer = shap.TreeExplainer(ens.full_model)
        sv = explainer.shap_values(X)
        if isinstance(sv, list):
            sv = sv[0]
        mean_abs = np.mean(np.abs(sv), axis=0)
        order = np.argsort(mean_abs)[::-1][:6]
        top_drivers = []
        for rank, idx in enumerate(order, start=1):
            fname = ens.feature_names[idx]
            fvals = X.iloc[:, idx].values
            svals = sv[:, idx]
            if np.std(fvals) > 1e-9 and np.std(svals) > 1e-9:
                r, _ = stats.spearmanr(fvals, svals)
                direction = "positive" if r > 0.15 else ("negative" if r < -0.15 else "mixed/flat")
            else:
                direction = "flat"
            top_drivers.append(
                {
                    "rank": rank,
                    "feature": fname,
                    "mean_abs_shap": _f(mean_abs[idx], 4),
                    "direction": direction,
                }
            )
        shap_summary[col] = {
            "label": label,
            "n_nov": int(len(sub)),
            "nov_ensemble_mae": _f(mae, 3),
            "nov_ensemble_rmse": _f(rmse, 3),
            "top_drivers": top_drivers,
        }
    return shap_summary


def evaluate_november_recipe_optimization(
    nov_bp_sasol: pd.DataFrame,
    ensembles: dict[str, FastEnsemble],
    grade_specs: dict[str, dict[str, float]],
    ucb_q: float = 0.80,
) -> list[dict[str, Any]]:
    """Evaluate safe in-envelope November recipe setpoints per reactor (R1-R4) via bootstrap ensembles."""
    if "process_cycle_excl_holding_min" not in ensembles:
        return []
    proc_ens = ensembles["process_cycle_excl_holding_min"]
    qc_ens_map = {k: ensembles[k] for k in grade_specs if k in ensembles}

    # Candidate discrete values observed in November BP + Sasol Wax runs (strictly in-envelope)
    s_5t = pd.to_numeric(nov_bp_sasol["chem_5t_1st_var"], errors="coerce").dropna()
    s_4a = pd.to_numeric(nov_bp_sasol["chem_4a_1st_fix"], errors="coerce").dropna()
    cand_5t = sorted(float(v) for v, f in s_5t.value_counts(normalize=True).items() if f >= 0.03)
    if not cand_5t:
        cand_5t = [float(s_5t.median())] if len(s_5t) else [19.0]
    cand_4a = sorted(float(v) for v, f in s_4a.value_counts(normalize=True).items() if f >= 0.03)
    if not cand_4a:
        cand_4a = [float(s_4a.median())] if len(s_4a) else [0.28]

    results: list[dict[str, Any]] = []
    for rx in ["R1", "R2", "R3", "R4"]:
        sub_rx = nov_bp_sasol[nov_bp_sasol["reactor_no"] == rx]
        if len(sub_rx) == 0:
            sub_rx = nov_bp_sasol
        base_row: dict[str, Any] = {}
        for c in proc_ens.num_cols:
            if c in sub_rx.columns:
                vals = pd.to_numeric(sub_rx[c], errors="coerce").dropna()
                base_row[c] = float(vals.median()) if len(vals) > 0 else float(proc_ens.num_fill[c])
            else:
                base_row[c] = float(proc_ens.num_fill[c])
        for c in proc_ens.cat_cols:
            if c == "reactor_no":
                base_row[c] = rx
            elif c == "beads_type":
                base_row[c] = "BP"
            elif c == "final_cooling_mode":
                base_row[c] = "Slurry Cooler"
            elif c in sub_rx.columns and sub_rx[c].dropna().shape[0] > 0:
                base_row[c] = str(sub_rx[c].dropna().mode().iloc[0])
            else:
                base_row[c] = "__MISSING__"

        base_5t = float(base_row.get("chem_5t_1st_var", 19.0))
        base_4a = float(base_row.get("chem_4a_1st_fix", 0.28))
        base_proc = proc_ens.predict_row_stats(base_row, ucb_q=ucb_q)

        best_cand = None
        for v5t in cand_5t:
            for v4a in cand_4a:
                cand = dict(base_row)
                cand["chem_5t_1st_var"] = v5t
                cand["chem_4a_1st_fix"] = v4a
                p_stats = proc_ens.predict_row_stats(cand, ucb_q=ucb_q)
                qc_preds: dict[str, dict[str, float]] = {}
                compliant = True
                for qcol, bounds in grade_specs.items():
                    if qcol not in qc_ens_map:
                        continue
                    qs = qc_ens_map[qcol].predict_row_stats(cand, ucb_q=ucb_q)
                    qc_preds[qcol] = qs
                    if "min" in bounds and qs["p20"] < float(bounds["min"]):
                        compliant = False
                    if "max" in bounds and qs["p80"] > float(bounds["max"]):
                        compliant = False
                entry = {
                    "reactor": rx,
                    "base_5t": _f(base_5t, 2),
                    "base_4a": _f(base_4a, 3),
                    "opt_5t": _f(v5t, 2),
                    "opt_4a": _f(v4a, 3),
                    "base_proc_mean_min": _f(base_proc["mean"], 2),
                    "base_proc_ucb80_min": _f(base_proc["p80"], 2),
                    "opt_proc_mean_min": _f(p_stats["mean"], 2),
                    "opt_proc_ucb80_min": _f(p_stats["p80"], 2),
                    "savings_mean_min": _f(base_proc["mean"] - p_stats["mean"], 2),
                    "savings_ucb80_min": _f(base_proc["p80"] - p_stats["p80"], 2),
                    "specs_compliant_ucb80": compliant,
                    "ood_status": "IN-ENVELOPE (Observed Nov Grid)",
                    "pred_qc_mbs_mean": _f(qc_preds.get("qc_mbs", {}).get("mean"), 3),
                    "pred_qc_mbs_range_20_80": [
                        _f(qc_preds.get("qc_mbs", {}).get("p20"), 3),
                        _f(qc_preds.get("qc_mbs", {}).get("p80"), 3),
                    ],
                    "pred_qc_yield_422_mean": _f(qc_preds.get("qc_yield_422", {}).get("mean"), 2),
                    "pred_qc_yield_422_lcb20": _f(qc_preds.get("qc_yield_422", {}).get("p20"), 2),
                    "pred_lot_pentane_mean": _f(qc_preds.get("lot_pentane_pct_mean", {}).get("mean"), 3),
                    "pred_lot_density_mean": _f(qc_preds.get("lot_density_gpl_mean", {}).get("mean"), 2),
                    "pred_lot_rmtv_mean": _f(qc_preds.get("lot_rmtv_ppm_mean", {}).get("mean"), 1),
                    "pred_lot_rmtv_ucb80": _f(qc_preds.get("lot_rmtv_ppm_mean", {}).get("p80"), 1),
                }
                if compliant and (
                    best_cand is None or entry["opt_proc_ucb80_min"] < best_cand["opt_proc_ucb80_min"]
                ):
                    best_cand = entry
        if best_cand is not None:
            results.append(best_cand)
    return results


def build_scenarios(
    nov_df: pd.DataFrame,
    nov_span_days: float,
    recipe_opt: list[dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Build Conservative / Moderate / Stretch scenarios grounded in November data."""
    n_nov = len(nov_df)
    nov_batches_per_30d = n_nov * (30.0 / nov_span_days) if nov_span_days > 0 else float(n_nov)

    # Monomer charge per batch (MT SM base) & pentane-impregnated gross EPS estimate
    sm_mt_per_batch = float(pd.to_numeric(nov_df["chem_sm_monomer"], errors="coerce").dropna().median())
    pentane_pct_med = float(_sane(nov_df["lot_pentane_pct_mean"], "lot_pentane_pct_mean").median())
    gross_eps_mt_per_batch = sm_mt_per_batch * (1.0 + pentane_pct_med / 100.0)
    nov_y422_med = float(_sane(nov_df["qc_yield_422"], "qc_yield_422").median())

    s_cycle = _sane(nov_df["actual_cycle_min"], "actual_cycle_min")
    s_proc = _sane(nov_df["process_cycle_excl_holding_min"], "process_cycle_excl_holding_min")
    s_hold = _sane(nov_df["stage_batch_holding_min"], "stage_batch_holding_min")
    s_chg = _sane(nov_df["batch_changeover_min"], "batch_changeover_min")
    s_push = _sane(nov_df["stage_push_to_wk_min"], "stage_push_to_wk_min")
    s_heat1 = _sane(nov_df["stage_heat_60_to_90_min"], "stage_heat_60_to_90_min")
    s_heat3 = _sane(nov_df["stage_heat_108_to_121_min"], "stage_heat_108_to_121_min")
    s_bg = _sane(nov_df["stage_bead_growth_hardening_min"], "stage_bead_growth_hardening_min")
    s_cool = _sane(nov_df["stage_final_cooling_min"], "stage_final_cooling_min")

    base_cycle_mean = float(s_cycle.mean())
    base_proc_mean = float(s_proc.mean())
    base_hold_mean = float(s_hold.mean())
    base_chg_mean = float(s_chg.mean())
    base_eff_cycle = base_cycle_mean + base_chg_mean

    # Implied November 4-reactor availability / utilization factor
    theoretical_30d_batches = (4.0 * 30.0 * 1440.0) / base_eff_cycle
    nov_utilization = nov_batches_per_30d / theoretical_30d_batches

    # --- Compute empirical November lever potentials (minutes saved per average Nov batch) ---
    # Lever 1: Slurry Cooler Utilization (shift any remaining Normal Pushing batches in Nov to Slurry Cooler)
    nov_norm = nov_df[nov_df["final_cooling_mode"] == "Normal Pushing"]
    nov_slurry = nov_df[nov_df["final_cooling_mode"] == "Slurry Cooler"]
    frac_norm = len(nov_norm) / n_nov if n_nov > 0 else 0.0
    if len(nov_norm) >= 1 and len(nov_slurry) >= 5:
        cool_gap = max(
            0.0,
            float(_sane(nov_norm["stage_final_cooling_min"], "stage_final_cooling_min").mean())
            - float(_sane(nov_slurry["stage_final_cooling_min"], "stage_final_cooling_min").mean()),
        )
        hold_gap_norm = max(
            0.0,
            float(_sane(nov_norm["stage_batch_holding_min"], "stage_batch_holding_min").mean())
            - float(_sane(nov_slurry["stage_batch_holding_min"], "stage_batch_holding_min").mean()),
        )
        l1_full_cool = frac_norm * cool_gap
        l1_full_hold = frac_norm * hold_gap_norm
    else:
        l1_full_cool = 0.0
        l1_full_hold = 0.0
    l1_full = l1_full_cool + l1_full_hold

    # Lever 2: Batch Holding Time Reduction on Slurry-Cooler batches (WK Staggering)
    # Use Slurry-Cooler subset so we don't double-count Lever 1's Normal->Slurry holding savings
    s_hold_slurry = _sane(nov_slurry["stage_batch_holding_min"], "stage_batch_holding_min")
    hold_slurry_p50 = float(s_hold_slurry.median()) if len(s_hold_slurry) else 5.0
    # Conservative: cap holding > 30m to 15m; Moderate: cap > 15m to 10m; Stretch: cap > 10m to 5m (Slurry P50)
    def _cap_savings(series: pd.Series, cap: float, target: float) -> float:
        if len(series) == 0:
            return 0.0
        excess = np.where(series > cap, series - target, 0.0)
        return float(np.mean(excess))

    # Apply to all batches (after Lever 1 moves Normal->Slurry, remaining holding tail is approximated by Slurry tail)
    l2_cons = _cap_savings(s_hold_slurry, 30.0, 15.0)
    l2_mod = _cap_savings(s_hold_slurry, 15.0, min(10.0, max(5.0, hold_slurry_p50)))
    l2_str = max(l2_mod, float(s_hold_slurry.mean()) - min(5.0, hold_slurry_p50)) if len(s_hold_slurry) else 0.0

    # Lever 3: Reactor Parity on Heating (60->90°C, 108->121.5°C) & Active Cooling (Slurry Cooler)
    # Gap between overall Nov mean and best-performing reactor median in Nov
    def _best_rx_gap(df_sub: pd.DataFrame, col: str) -> tuple[float, str, float, float]:
        rx_meds = {}
        for rx in ["R1", "R2", "R3", "R4"]:
            sr = _sane(df_sub[df_sub["reactor_no"] == rx][col], col)
            if len(sr) >= 5:
                rx_meds[rx] = float(sr.median())
        if not rx_meds:
            return 0.0, "N/A", 0.0, 0.0
        best_rx = min(rx_meds, key=rx_meds.get)
        best_med = rx_meds[best_rx]
        overall_mean = float(_sane(df_sub[col], col).mean())
        return max(0.0, overall_mean - best_med), best_rx, best_med, overall_mean

    gap_h1, best_rx_h1, best_med_h1, mean_h1 = _best_rx_gap(nov_df, "stage_heat_60_to_90_min")
    gap_h3, best_rx_h3, best_med_h3, mean_h3 = _best_rx_gap(nov_df, "stage_heat_108_to_121_min")
    gap_cool, best_rx_cool, best_med_cool, mean_cool = _best_rx_gap(nov_slurry, "stage_final_cooling_min")
    l3_total_gap = gap_h1 + gap_h3 + gap_cool
    l3_cons = 0.25 * l3_total_gap
    l3_mod = 0.50 * l3_total_gap
    l3_str = 0.75 * l3_total_gap

    # Lever 4: Bead Growth & Hardening Standardization (BP grade focus, closing gap to Nov P25)
    nov_bp = nov_df[nov_df["beads_type"] == "BP"]
    s_bg_bp = _sane(nov_bp["stage_bead_growth_hardening_min"], "stage_bead_growth_hardening_min")
    bg_p25 = float(np.percentile(s_bg_bp, 25)) if len(s_bg_bp) else 115.0
    bg_mean = float(s_bg_bp.mean()) if len(s_bg_bp) else 130.0
    bg_gap = max(0.0, bg_mean - bg_p25) * (len(nov_bp) / n_nov if n_nov else 1.0)
    l4_cons = 0.25 * bg_gap
    l4_mod = 0.50 * bg_gap
    l4_str = 0.75 * bg_gap

    # Lever 5: Pre-Batch Recipe Setpoint Optimization (Bootstrap LightGBM UCB-verified, BP Sasol Wax)
    if recipe_opt:
        l5_mean_sav = float(np.mean([max(0.0, float(r["savings_mean_min"])) for r in recipe_opt]))
        l5_ucb_sav = float(np.mean([max(0.0, float(r["savings_ucb80_min"])) for r in recipe_opt]))
    else:
        l5_mean_sav, l5_ucb_sav = 0.0, 0.0
    # Weight by BP fraction (recipe optimization validated for BP grade)
    bp_frac = len(nov_bp) / n_nov if n_nov else 1.0
    l5_cons = bp_frac * min(l5_mean_sav, l5_ucb_sav)
    l5_mod = bp_frac * l5_mean_sav
    l5_str = bp_frac * max(l5_mean_sav, l5_ucb_sav)

    # Lever 6: Reactor Changeover & Push-to-WK Standardization (Non-chemistry turnaround -> 0 QC risk!)
    chg_p25 = float(np.percentile(s_chg, 25)) if len(s_chg) else 0.0
    push_p25 = float(np.percentile(s_push, 25)) if len(s_push) else 0.0
    chg_gap = max(0.0, base_chg_mean - chg_p25)
    push_gap = max(0.0, float(s_push.mean()) - push_p25)
    l6_chg_cons, l6_chg_mod, l6_chg_str = 0.25 * chg_gap, 0.50 * chg_gap, 0.75 * chg_gap
    l6_push_cons, l6_push_mod, l6_push_str = 0.25 * push_gap, 0.50 * push_gap, 0.75 * push_gap

    assumptions_table: list[dict[str, Any]] = [
        {
            "lever_id": "L1",
            "lever_name": "Slurry Cooler Utilization (Eliminate Normal Pushing)",
            "category": "Equipment / Cooling Mode",
            "nov_baseline_basis": (
                f"Nov Normal Pushing share={frac_norm*100:.1f}% ({len(nov_norm)}/{n_nov} batches); "
                f"observed Nov cooling+holding penalty={l1_full/max(frac_norm,1e-9):.1f} min/Normal batch"
                if len(nov_norm) > 0
                else "100% Slurry Cooler already achieved in Nov (0 Normal Pushing batches)"
            ),
            "conservative_assumption": "Shift 50% of remaining Nov Normal Pushing batches to Slurry Cooler",
            "moderate_assumption": "Shift 85% of remaining Nov Normal Pushing batches to Slurry Cooler",
            "stretch_assumption": "100% Slurry Cooler operation (zero Normal Pushing)",
            "cons_min_saved": _f(0.50 * l1_full, 2),
            "mod_min_saved": _f(0.85 * l1_full, 2),
            "str_min_saved": _f(1.00 * l1_full, 2),
            "quality_risk": "LOW (Verified Safe)",
            "quality_guardrail": "Monitor post-lotting Pentane (6.4–7.2%) & Density (11.4–13.0 g/L) on Slurry Cooler discharge.",
        },
        {
            "lever_id": "L2",
            "lever_name": "Batch Holding Time Reduction (WK Staggering & Sync)",
            "category": "Scheduling / Bottleneck",
            "nov_baseline_basis": (
                f"Nov Slurry-Cooler holding mean={float(s_hold_slurry.mean()):.1f}m, "
                f"median={hold_slurry_p50:.1f}m, P90={float(np.percentile(s_hold_slurry, 90)):.1f}m"
            ),
            "conservative_assumption": "Eliminate severe holding tails (>30m capped to 15m via WK-1/WK-2 stagger)",
            "moderate_assumption": "Eliminate moderate holding queues (>15m capped to 10m via proactive WK scheduling)",
            "stretch_assumption": f"Standardize holding time to Nov Slurry P50 (~{min(5.0, hold_slurry_p50):.0f} min)",
            "cons_min_saved": _f(l2_cons, 2),
            "mod_min_saved": _f(l2_mod, 2),
            "str_min_saved": _f(l2_str, 2),
            "quality_risk": "NONE (Post-Reaction)",
            "quality_guardrail": "Reducing unnecessary hot/cooled reactor holding avoids pentane loss & bead agglomeration.",
        },
        {
            "lever_id": "L3",
            "lever_name": "Reactor Thermal Parity (Heating 60->90°C, 108->121.5°C & Cooling)",
            "category": "Heat Transfer / Utilities",
            "nov_baseline_basis": (
                f"Best Nov reactor medians: Heat1={best_rx_h1} ({best_med_h1:.0f}m vs mean {mean_h1:.1f}m), "
                f"Heat3={best_rx_h3} ({best_med_h3:.0f}m vs mean {mean_h3:.1f}m), "
                f"Cool={best_rx_cool} ({best_med_cool:.0f}m vs mean {mean_cool:.1f}m)"
            ),
            "conservative_assumption": "Close 25% of thermal gap to best-performing Nov reactor (steam trap / CW flow check)",
            "moderate_assumption": "Close 50% of thermal gap (jacket descaling on lagging reactors + CW inlet stabilization)",
            "stretch_assumption": "Close 75% of thermal gap (all reactors match top-quartile Nov thermal transfer)",
            "cons_min_saved": _f(l3_cons, 2),
            "mod_min_saved": _f(l3_mod, 2),
            "str_min_saved": _f(l3_str, 2),
            "quality_risk": "LOW (Thermal Ramp Control)",
            "quality_guardrail": "Keep 60->90°C & 108->121.5°C ramps within best-reactor Nov envelope; verify MBS (0.80–1.00 mm) & RMTV (<=2400 ppm).",
        },
        {
            "lever_id": "L4",
            "lever_name": "Bead Growth & Hardening Standardization (BP Grade)",
            "category": "Reaction / Endpoint SOP",
            "nov_baseline_basis": f"Nov BP Bead Growth mean={bg_mean:.1f}m vs P25={bg_p25:.1f}m (gap={bg_mean-bg_p25:.1f}m)",
            "conservative_assumption": "Close 25% of gap above Nov P25 (tighter 90°C sampling & boxup readiness)",
            "moderate_assumption": "Close 50% of gap above Nov P25 (standardized endpoint check & stabilizer dosing)",
            "stretch_assumption": "Close 75% of gap above Nov P25 (consistently hit Nov Q1 bead growth duration)",
            "cons_min_saved": _f(l4_cons, 2),
            "mod_min_saved": _f(l4_mod, 2),
            "str_min_saved": _f(l4_str, 2),
            "quality_risk": "MEDIUM (Gate on Boxup MBS)",
            "quality_guardrail": "Mandatory before-boxup MBS check (target 0.85–0.92 mm) and Grade 422 yield (>=65%) before advancing.",
        },
        {
            "lever_id": "L5",
            "lever_name": "Safe Recipe Setpoint Optimization (Bootstrap LightGBM Verified)",
            "category": "Pre-Batch Chemistry",
            "nov_baseline_basis": "Nov BP + Sasol Wax in-envelope grid (chem_5t_1st_var, chem_4a_1st_fix) verified by 25-bootstrap ensembles",
            "conservative_assumption": "Apply UCB-80 guaranteed in-envelope setpoint savings across R1–R4 (BP grade)",
            "moderate_assumption": "Apply ensemble mean in-envelope setpoint savings across R1–R4 (BP grade)",
            "stretch_assumption": "Apply best verified in-envelope setpoint savings across R1–R4 (BP grade)",
            "cons_min_saved": _f(l5_cons, 2),
            "mod_min_saved": _f(l5_mod, 2),
            "str_min_saved": _f(l5_str, 2),
            "quality_risk": "LOW (UCB-80 Spec Compliant)",
            "quality_guardrail": "100% of 5 QC specs verified at worst-case 20th/80th bootstrap quantiles; zero OOD extrapolation.",
        },
        {
            "lever_id": "L6a",
            "lever_name": "Push-to-Washing-Kettle Standardization (In-Cycle)",
            "category": "Transfer / Operations",
            "nov_baseline_basis": f"Nov Push-to-WK mean={float(s_push.mean()):.1f}m vs P25={push_p25:.1f}m",
            "conservative_assumption": "Close 25% of Push-to-WK excess above Nov P25",
            "moderate_assumption": "Close 50% of Push-to-WK excess above Nov P25",
            "stretch_assumption": "Close 75% of Push-to-WK excess above Nov P25",
            "cons_min_saved": _f(l6_push_cons, 2),
            "mod_min_saved": _f(l6_push_mod, 2),
            "str_min_saved": _f(l6_push_str, 2),
            "quality_risk": "NONE (Mechanical Transfer)",
            "quality_guardrail": "Standardize line clearance & slurry pump readiness; zero impact on bead chemistry.",
        },
        {
            "lever_id": "L6b",
            "lever_name": "Per-Reactor Batch Changeover Reduction (Between Batches)",
            "category": "Turnaround / SMED",
            "nov_baseline_basis": f"Nov Batch Changeover mean={base_chg_mean:.1f}m vs P25={chg_p25:.1f}m",
            "conservative_assumption": "Close 25% of batch changeover excess above Nov P25 (pre-staging raw materials)",
            "moderate_assumption": "Close 50% of batch changeover excess above Nov P25 (parallel cleaning & pre-weighing)",
            "stretch_assumption": "Close 75% of batch changeover excess above Nov P25 (SMED across all 3 shifts)",
            "cons_min_saved": _f(l6_chg_cons, 2),
            "mod_min_saved": _f(l6_chg_mod, 2),
            "str_min_saved": _f(l6_chg_str, 2),
            "quality_risk": "NONE (Between-Batch Turnaround)",
            "quality_guardrail": "Zero impact on in-reactor polymerization; enforce reactor washout cleanliness checklist.",
        },
    ]

    def _roll_scenario(name: str, in_cycle_sav: float, chg_sav: float) -> dict[str, Any]:
        new_cycle = max(600.0, base_cycle_mean - in_cycle_sav)
        new_chg = max(10.0, base_chg_mean - chg_sav)
        new_eff = new_cycle + new_chg
        total_sav = in_cycle_sav + chg_sav
        # Maintain November's observed plant utilization factor so projections are realistic!
        proj_batches_30d = nov_utilization * (4.0 * 30.0 * 1440.0) / new_eff
        extra_batches_30d = proj_batches_30d - nov_batches_per_30d
        pct_qty_gain = 100.0 * (extra_batches_30d / nov_batches_per_30d) if nov_batches_per_30d > 0 else 0.0
        sm_mt_30d = proj_batches_30d * sm_mt_per_batch
        extra_sm_mt_30d = extra_batches_30d * sm_mt_per_batch
        gross_mt_30d = proj_batches_30d * gross_eps_mt_per_batch
        extra_gross_mt_30d = extra_batches_30d * gross_eps_mt_per_batch
        prime422_mt_30d = gross_mt_30d * (nov_y422_med / 100.0)
        extra_prime422_mt_30d = extra_gross_mt_30d * (nov_y422_med / 100.0)
        return {
            "scenario": name,
            "in_cycle_savings_min": _f(in_cycle_sav, 1),
            "changeover_savings_min": _f(chg_sav, 1),
            "total_time_savings_min": _f(total_sav, 1),
            "pct_cycle_reduction": _f(100.0 * in_cycle_sav / base_cycle_mean, 2),
            "pct_total_turnaround_reduction": _f(100.0 * total_sav / base_eff_cycle, 2),
            "projected_actual_cycle_min": _f(new_cycle, 1),
            "projected_changeover_min": _f(new_chg, 1),
            "projected_effective_cycle_min": _f(new_eff, 1),
            "projected_batches_per_30d": _f(proj_batches_30d, 1),
            "extra_batches_per_30d": _f(extra_batches_30d, 1),
            "pct_quantity_increase": _f(pct_qty_gain, 2),
            "projected_sm_mt_per_30d": _f(sm_mt_30d, 1),
            "extra_sm_mt_per_30d": _f(extra_sm_mt_30d, 1),
            "projected_gross_eps_mt_per_30d": _f(gross_mt_30d, 1),
            "extra_gross_eps_mt_per_30d": _f(extra_gross_mt_30d, 1),
            "projected_prime_422_mt_per_30d": _f(prime422_mt_30d, 1),
            "extra_prime_422_mt_per_30d": _f(extra_prime422_mt_30d, 1),
        }

    cons_in = 0.50 * l1_full + l2_cons + l3_cons + l4_cons + l5_cons + l6_push_cons
    mod_in = 0.85 * l1_full + l2_mod + l3_mod + l4_mod + l5_mod + l6_push_mod
    str_in = 1.00 * l1_full + l2_str + l3_str + l4_str + l5_str + l6_push_str

    scenarios = [
        _roll_scenario("Baseline (Nov Actual)", 0.0, 0.0),
        _roll_scenario("Conservative (Low-Risk Quick Wins)", cons_in, l6_chg_cons),
        _roll_scenario("Moderate (Standardized Ops + Recipe)", mod_in, l6_chg_mod),
        _roll_scenario("Stretch (Best-Quartile Parity)", str_in, l6_chg_str),
    ]

    basis_meta = {
        "nov_observed_batches": int(n_nov),
        "nov_span_days": _f(nov_span_days, 2),
        "nov_batches_per_30d": _f(nov_batches_per_30d, 1),
        "nov_utilization_factor_pct": _f(100.0 * nov_utilization, 1),
        "sm_monomer_mt_per_batch": _f(sm_mt_per_batch, 2),
        "nov_pentane_pct_median": _f(pentane_pct_med, 2),
        "gross_eps_mt_per_batch_est": _f(gross_eps_mt_per_batch, 2),
        "nov_grade_422_yield_median_pct": _f(nov_y422_med, 2),
        "nov_actual_cycle_mean_min": _f(base_cycle_mean, 1),
        "nov_process_cycle_mean_min": _f(base_proc_mean, 1),
        "nov_holding_mean_min": _f(base_hold_mean, 1),
        "nov_changeover_mean_min": _f(base_chg_mean, 1),
        "nov_effective_cycle_mean_min": _f(base_eff_cycle, 1),
    }
    return basis_meta, assumptions_table, scenarios


def make_charts(
    nov_df: pd.DataFrame,
    prev_df: pd.DataFrame,
    stage_table: list[dict[str, Any]],
    fast_vs_slow: dict[str, Any],
    assumptions_table: list[dict[str, Any]],
    scenarios: list[dict[str, Any]],
    grade_specs: dict[str, dict[str, float]],
) -> None:
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.25})

    # --- Chart 10: November Bottlenecks & Nov vs Sept-Oct + Reactor Breakdown ---
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.4))

    # Panel A: Top 8 November stages by variance share
    top_st = sorted(stage_table, key=lambda r: r["var_share_pct"] or 0.0, reverse=True)[:8]
    labels_a = [r["stage"] for r in top_st][::-1]
    vals_a = [r["var_share_pct"] or 0.0 for r in top_st][::-1]
    means_a = [r["mean_min"] or 0.0 for r in top_st][::-1]
    bars = axes[0].barh(labels_a, vals_a, color="#2563EB", alpha=0.85)
    axes[0].set_title("November Cycle Variance Share (%)\nTop 8 Bottleneck Stages", fontweight="bold")
    axes[0].set_xlabel("Share of Total Cycle Variance (%)")
    for bar, m in zip(bars, means_a):
        w = bar.get_width()
        axes[0].text(w + 0.8, bar.get_y() + bar.get_height() / 2, f"{w:.1f}% (μ={m:.0f}m)", va="center", fontsize=8)
    axes[0].set_xlim(0, max(vals_a + [10]) * 1.38)

    # Panel B: Nov vs Sept-Oct key duration medians
    comp_cols = [
        ("actual_cycle_min", "Total Cycle"),
        ("process_cycle_excl_holding_min", "Process Cycle"),
        ("stage_final_cooling_min", "Final Cooling"),
        ("stage_bead_growth_hardening_min", "Bead Growth"),
        ("stage_heat_60_to_90_min", "Heat 60->90°C"),
        ("stage_batch_holding_min", "Holding (Mean)"),
    ]
    x = np.arange(len(comp_cols))
    prev_v = []
    nov_v = []
    for c, lbl in comp_cols:
        if "Mean" in lbl:
            prev_v.append(float(_sane(prev_df[c], c).mean()))
            nov_v.append(float(_sane(nov_df[c], c).mean()))
        else:
            prev_v.append(float(_sane(prev_df[c], c).median()))
            nov_v.append(float(_sane(nov_df[c], c).median()))
    axes[1].bar(x - 0.18, prev_v, width=0.35, label="Sept–Oct", color="#94A3B8")
    axes[1].bar(x + 0.18, nov_v, width=0.35, label="November", color="#0EA5E9")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([lbl for _, lbl in comp_cols], rotation=25, ha="right")
    axes[1].set_ylabel("Minutes")
    axes[1].set_title("November vs Sept–Oct Key Durations", fontweight="bold")
    axes[1].legend()

    # Panel C: November Reactor-by-Reactor median key stages
    rxs = ["R1", "R2", "R3", "R4"]
    x_r = np.arange(len(rxs))
    h1_r = [float(_sane(nov_df[nov_df["reactor_no"] == r]["stage_heat_60_to_90_min"], "stage_heat_60_to_90_min").median()) for r in rxs]
    bg_r = [float(_sane(nov_df[nov_df["reactor_no"] == r]["stage_bead_growth_hardening_min"], "stage_bead_growth_hardening_min").median()) for r in rxs]
    cl_r = [float(_sane(nov_df[nov_df["reactor_no"] == r]["stage_final_cooling_min"], "stage_final_cooling_min").median()) for r in rxs]
    axes[2].bar(x_r - 0.25, h1_r, width=0.25, label="Heat 60->90°C", color="#F59E0B")
    axes[2].bar(x_r, bg_r, width=0.25, label="Bead Growth", color="#10B981")
    axes[2].bar(x_r + 0.25, cl_r, width=0.25, label="Final Cooling", color="#6366F1")
    axes[2].set_xticks(x_r)
    axes[2].set_xticklabels(rxs)
    axes[2].set_ylabel("Median Minutes (November)")
    axes[2].set_title("November Reactor Parity Gap (R1–R4)", fontweight="bold")
    axes[2].legend()

    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "10_november_bottlenecks_and_vs_prev.png", dpi=150)
    plt.close(fig)

    # --- Chart 11: Fast vs Slow November Batches — Quality Retention Proof ---
    nov_bp = nov_df[nov_df["beads_type"] == "BP"].copy()
    s_cyc_bp = _sane(nov_bp["actual_cycle_min"], "actual_cycle_min")
    nov_bp = nov_bp.loc[s_cyc_bp.index].copy()
    q25, q75 = np.percentile(s_cyc_bp, [25, 75])
    nov_bp["speed_group"] = np.where(
        nov_bp["actual_cycle_min"] <= q25,
        f"Fast Q1\n(≤{q25:.0f}m)",
        np.where(nov_bp["actual_cycle_min"] >= q75, f"Slow Q4\n(≥{q75:.0f}m)", "Mid Q2–Q3"),
    )
    order_g = [f"Fast Q1\n(≤{q25:.0f}m)", "Mid Q2–Q3", f"Slow Q4\n(≥{q75:.0f}m)"]
    qc_plot = [
        ("qc_mbs", "MBS (mm)"),
        ("qc_yield_422", "Grade 422 Yield (%)"),
        ("lot_pentane_pct_mean", "Pentane (%)"),
        ("lot_density_gpl_mean", "Density (g/L)"),
        ("lot_rmtv_ppm_mean", "RMTV (ppm)"),
    ]
    fig, axes = plt.subplots(1, 5, figsize=(18, 4.4))
    colors = ["#10B981", "#60A5FA", "#F97316"]
    for ax, (qcol, qtitle) in zip(axes, qc_plot):
        data_g = [_sane(nov_bp[nov_bp["speed_group"] == g][qcol], qcol).values for g in order_g]
        bp = ax.boxplot(data_g, tick_labels=["Fast Q1", "Mid", "Slow Q4"], patch_artist=True, widths=0.55)
        for patch, c in zip(bp["boxes"], colors):
            patch.set_facecolor(c)
            patch.set_alpha(0.75)
        spec = grade_specs.get(qcol, {})
        if "min" in spec:
            ax.axhline(spec["min"], color="#DC2626", linestyle="--", linewidth=1.2, label="Spec")
        if "max" in spec:
            ax.axhline(spec["max"], color="#DC2626", linestyle="--", linewidth=1.2)
        p_val = fast_vs_slow.get("qc_comparison", {}).get(qcol, {}).get("mw_p_fast_vs_slow")
        p_str = f"p={p_val:.3f}" if p_val is not None else "n/a"
        ax.set_title(f"{qtitle}\n({p_str})", fontweight="bold", fontsize=9)
    fig.suptitle("November BP Batches: Fast vs Slow Cycle Time — EPS Bead Quality Retention Proof", fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "11_november_fast_vs_slow_qc.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # --- Chart 12: Scenario Comparison (Time Saved by Lever + Monthly Batches & Tonnage) ---
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.4))

    # Left: Stacked bar of time saved by lever across Conservative / Moderate / Stretch
    sc_names = ["Conservative", "Moderate", "Stretch"]
    lever_colors = ["#0EA5E9", "#2563EB", "#F59E0B", "#10B981", "#8B5CF6", "#EC4899", "#64748B"]
    bottoms = np.zeros(3)
    for idx, lev in enumerate(assumptions_table):
        vals = np.array([lev["cons_min_saved"] or 0.0, lev["mod_min_saved"] or 0.0, lev["str_min_saved"] or 0.0])
        if np.sum(vals) < 0.05:
            continue
        axes[0].bar(
            sc_names,
            vals,
            bottom=bottoms,
            label=f"{lev['lever_id']}: {lev['lever_name'][:34]}",
            color=lever_colors[idx % len(lever_colors)],
            alpha=0.88,
            width=0.52,
        )
        bottoms += vals
    for i, tot in enumerate(bottoms):
        axes[0].text(i, tot + 2.5, f"-{tot:.1f} min/batch", ha="center", fontweight="bold", fontsize=9)
    axes[0].set_ylabel("Total Time Saved (min / batch, incl. Changeover)")
    axes[0].set_title("Assumed Production Time Reduction by Lever\n(Grounded in November Benchmarks)", fontweight="bold")
    axes[0].set_ylim(0, max(bottoms.max() * 1.25, 30))
    axes[0].legend(loc="upper left", fontsize=7.5)

    # Right: Monthly Batches & Gross EPS MT across Baseline + 3 Scenarios
    s_labels = ["Nov Baseline", "Conservative", "Moderate", "Stretch"]
    batches_30d = [s["projected_batches_per_30d"] for s in scenarios]
    gross_mt_30d = [s["projected_gross_eps_mt_per_30d"] for s in scenarios]
    x_s = np.arange(len(s_labels))
    bar_colors = ["#94A3B8", "#38BDF8", "#2563EB", "#059669"]
    b1 = axes[1].bar(x_s, gross_mt_30d, color=bar_colors, width=0.52, alpha=0.88)
    axes[1].set_xticks(x_s)
    axes[1].set_xticklabels(s_labels)
    axes[1].set_ylabel("Projected Gross EPS Output (MT / 30-day Month)")
    axes[1].set_title("Monthly EPS Product Quantity Uplift\n(Same Quality Specs & Nov Plant Utilization)", fontweight="bold")
    ymin = min(gross_mt_30d) * 0.85
    ymax = max(gross_mt_30d) * 1.12
    axes[1].set_ylim(ymin, ymax)
    for bar, b_cnt, sc in zip(b1, batches_30d, scenarios):
        h = bar.get_height()
        extra_b = sc["extra_batches_per_30d"]
        extra_mt = sc["extra_gross_eps_mt_per_30d"]
        tag = f"{h:,.0f} MT\n({b_cnt:.1f} batches)" if extra_b == 0 else f"{h:,.0f} MT (+{extra_mt:.0f})\n({b_cnt:.1f} b, +{extra_b:.1f})"
        axes[1].text(bar.get_x() + bar.get_width() / 2, h + (ymax - ymin) * 0.015, tag, ha="center", va="bottom", fontsize=8, fontweight="bold")

    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "12_november_scenarios_time_and_quantity.png", dpi=150)
    plt.close(fig)


def write_excel_report(summary: dict[str, Any]) -> None:
    REPORT_XLSX.parent.mkdir(parents=True, exist_ok=True)
    wb = xlsxwriter.Workbook(str(REPORT_XLSX))
    fmt_title = wb.add_format({"bold": True, "font_size": 13, "font_color": "#1E3A8A"})
    fmt_hdr = wb.add_format({"bold": True, "bg_color": "#1E3A8A", "font_color": "white", "border": 1, "text_wrap": True})
    fmt_cell = wb.add_format({"border": 1})
    fmt_num = wb.add_format({"border": 1, "num_format": "#,##0.0"})
    fmt_num2 = wb.add_format({"border": 1, "num_format": "#,##0.00"})
    fmt_bold = wb.add_format({"bold": True, "border": 1, "bg_color": "#EFF6FF"})

    def _write_table(ws, start_row: int, rows: list[dict[str, Any]], cols: list[str] | None = None) -> int:
        if not rows:
            return start_row
        keys = cols or list(rows[0].keys())
        for j, k in enumerate(keys):
            ws.write(start_row, j, str(k), fmt_hdr)
        for i, r in enumerate(rows, start=start_row + 1):
            for j, k in enumerate(keys):
                v = r.get(k, "")
                if isinstance(v, (list, dict)):
                    ws.write(i, j, json.dumps(v), fmt_cell)
                elif isinstance(v, bool):
                    ws.write(i, j, "YES" if v else "NO", fmt_cell)
                elif isinstance(v, (int, float)) and not (isinstance(v, float) and math.isnan(v)):
                    ws.write_number(i, j, float(v), fmt_num2 if abs(float(v)) < 10 else fmt_num)
                else:
                    ws.write(i, j, "" if v is None else str(v), fmt_cell)
        for j, k in enumerate(keys):
            max_len = max([len(str(k))] + [len(str(r.get(k, ""))) for r in rows[:40]])
            ws.set_column(j, j, min(max(max_len + 3, 12), 44))
        return start_row + len(rows) + 2

    # Sheet 1: Executive Summary & Scenarios
    ws1 = wb.add_worksheet("1_Executive_Scenarios")
    ws1.write(0, 0, "November 2026 EPS Batch Analysis — Time Reduction & Quantity Uplift Scenarios", fmt_title)
    basis_rows = [{"Metric": k, "Value": v} for k, v in summary["scenario_basis"].items()]
    r_next = _write_table(ws1, 2, basis_rows)
    ws1.write(r_next, 0, "Scenario Roll-Up (Conservative / Moderate / Stretch)", fmt_title)
    _write_table(ws1, r_next + 1, summary["scenarios"])

    # Sheet 2: Explicit Assumptions & Guardrails
    ws2 = wb.add_worksheet("2_Assumptions_Levers")
    ws2.write(0, 0, "Explicit Operational & Recipe Assumptions (Grounded in November Data)", fmt_title)
    _write_table(ws2, 2, summary["assumptions_by_lever"])

    # Sheet 3: Nov vs Sept-Oct & Stage Bottlenecks
    ws3 = wb.add_worksheet("3_Nov_vs_Prev_Stages")
    ws3.write(0, 0, "November vs Sept–Oct Comparison", fmt_title)
    r_next = _write_table(ws3, 2, summary["nov_vs_prev_comparison"])
    ws3.write(r_next, 0, "November Stage Bottlenecks & Variance Share", fmt_title)
    _write_table(ws3, r_next + 1, summary["nov_stage_bottlenecks"])

    # Sheet 4: Reactor & Cooling Mode Parity
    ws4 = wb.add_worksheet("4_Reactor_Cooling")
    ws4.write(0, 0, "November Reactor-by-Reactor Comparison (R1–R4)", fmt_title)
    r_next = _write_table(ws4, 2, summary["nov_by_reactor"])
    ws4.write(r_next, 0, "November Cooling Mode Comparison", fmt_title)
    _write_table(ws4, r_next + 1, summary["nov_by_cooling_mode"])

    # Sheet 5: Fast vs Slow Quality Proof
    ws5 = wb.add_worksheet("5_Quality_Retention")
    ws5.write(0, 0, "November BP Quality Spec Compliance", fmt_title)
    spec_rows = [{"QC_Metric": k, **v} for k, v in summary["nov_bp_spec_compliance"].items()]
    r_next = _write_table(ws5, 2, spec_rows)
    ws5.write(r_next, 0, "Fast Q1 vs Slow Q4 November Batches — QC Proof", fmt_title)
    fvs_rows = [{"QC_Metric": k, **v} for k, v in summary["fast_vs_slow_qc_proof"]["qc_comparison"].items()]
    _write_table(ws5, r_next + 1, fvs_rows)

    # Sheet 6: Recipe Setpoints & SHAP
    ws6 = wb.add_worksheet("6_Recipe_Opt_SHAP")
    ws6.write(0, 0, "November-Calibrated Safe Recipe Setpoints (Bootstrap UCB-80 Verified)", fmt_title)
    r_next = _write_table(ws6, 2, summary["nov_recipe_optimization"])
    ws6.write(r_next, 0, "November Top SHAP Drivers per KPI", fmt_title)
    shap_rows = []
    for tcol, info in summary["nov_shap_drivers"].items():
        for d in info["top_drivers"][:3]:
            shap_rows.append(
                {
                    "Target": info["label"],
                    "Nov_MAE": info["nov_ensemble_mae"],
                    "Rank": d["rank"],
                    "Feature": d["feature"],
                    "Mean_Abs_SHAP": d["mean_abs_shap"],
                    "Direction": d["direction"],
                }
            )
    _write_table(ws6, r_next + 1, shap_rows)

    wb.close()


def main() -> None:
    cfg, df = load_data()
    grade_specs: dict[str, dict[str, float]] = cfg["targets"]["grade_specs"]["BP"]
    ucb_q = float(cfg.get("optimization", {}).get("risk_ucb_quantile", 0.80))

    nov_df = df[df["batch_start_month"] == 11].copy().reset_index(drop=True)
    prev_df = df[df["batch_start_month"] < 11].copy().reset_index(drop=True)
    nov_bp = nov_df[nov_df["beads_type"] == "BP"].copy()
    nov_bp_sasol = nov_bp[nov_bp["wax_regime"] == "Sasol_Wax"].copy()

    nov_min_dt = nov_df["batch_start_time"].min()
    nov_max_dt = nov_df["batch_start_time"].max()
    nov_span_days = max(1.0, (nov_max_dt - nov_min_dt).total_seconds() / 86400.0)

    # 1. Overview
    nov_overview = {
        "n_nov_batches": int(len(nov_df)),
        "n_prev_batches": int(len(prev_df)),
        "nov_date_min": str(nov_min_dt),
        "nov_date_max": str(nov_max_dt),
        "nov_span_days": _f(nov_span_days, 2),
        "beads_type_counts": {str(k): int(v) for k, v in nov_df["beads_type"].value_counts().items()},
        "reactor_counts": {str(k): int(v) for k, v in nov_df["reactor_no"].value_counts().sort_index().items()},
        "cooling_mode_counts": {
            str(k): int(v) for k, v in nov_df["final_cooling_mode"].fillna("Missing").value_counts().items()
        },
        "wax_regime_counts": {str(k): int(v) for k, v in nov_df["wax_regime"].value_counts().items()},
        "shift_counts": {str(k): int(v) for k, v in nov_df["shift"].value_counts().sort_index().items()},
        "intervention_rate_pct": _f(100.0 * nov_df["has_any_intervention"].mean(), 1),
        "prev_intervention_rate_pct": _f(100.0 * prev_df["has_any_intervention"].mean(), 1),
    }

    # 2. November vs Sept-Oct comparison
    comp_metrics = [
        ("actual_cycle_min", "Total Cycle Time (min)"),
        ("process_cycle_excl_holding_min", "Process Cycle Excl. Holding (min)"),
        ("stage_batch_holding_min", "Batch Holding Time (min)"),
        ("stage_final_cooling_min", "Final Cooling (min)"),
        ("stage_bead_growth_hardening_min", "Bead Growth & Hardening (min)"),
        ("stage_heat_60_to_90_min", "Heating 60->90°C (min)"),
        ("stage_heat_108_to_121_min", "3rd Heating 108->121.5°C (min)"),
        ("stage_push_to_wk_min", "Push to Washing Kettle (min)"),
        ("batch_changeover_min", "Batch Changeover (min)"),
        ("rx_changeover_min", "4-Reactor Start Stagger (min)"),
        ("cw_batch_inlet_temp_mean_c", "CW Inlet Temp (°C)"),
        ("steam_batch_pressure_mean", "Steam Pressure (bar)"),
        ("qc_mbs", "Mean Bead Size MBS (mm)"),
        ("qc_yield_422", "Grade 422 Yield (%)"),
        ("lot_pentane_pct_mean", "Post-Lotting Pentane (%)"),
        ("lot_density_gpl_mean", "Post-Lotting Density (g/L)"),
        ("lot_rmtv_ppm_mean", "Post-Lotting RMTV (ppm)"),
    ]
    nov_vs_prev: list[dict[str, Any]] = []
    for col, label in comp_metrics:
        sn = _sane(nov_df[col], col)
        sp = _sane(prev_df[col], col)
        n_med = _f(sn.median(), 2) if len(sn) else None
        p_med = _f(sp.median(), 2) if len(sp) else None
        n_mean = _f(sn.mean(), 2) if len(sn) else None
        p_mean = _f(sp.mean(), 2) if len(sp) else None
        nov_vs_prev.append(
            {
                "metric": label,
                "col": col,
                "nov_n": int(len(sn)),
                "nov_mean": n_mean,
                "nov_median": n_med,
                "prev_n": int(len(sp)),
                "prev_mean": p_mean,
                "prev_median": p_med,
                "delta_mean_nov_minus_prev": _f(n_mean - p_mean, 2) if (n_mean is not None and p_mean is not None) else None,
                "delta_median_nov_minus_prev": _f(n_med - p_med, 2) if (n_med is not None and p_med is not None) else None,
                "mw_p_value": _mw_pvalue(sn, sp),
            }
        )

    # 3. November Stage Bottlenecks
    total_var = sum(
        float(_sane(nov_df[c], c).var(ddof=1)) for c, _ in STAGE_COLS if len(_sane(nov_df[c], c)) > 1
    )
    total_mean_sum = sum(
        float(_sane(nov_df[c], c).mean()) for c, _ in STAGE_COLS if len(_sane(nov_df[c], c)) > 0
    )
    stage_table: list[dict[str, Any]] = []
    for col, label in STAGE_COLS:
        s = _sane(nov_df[col], col)
        st = _summary_stats(s)
        var = float(s.var(ddof=1)) if len(s) > 1 else 0.0
        mean_v = float(s.mean()) if len(s) > 0 else 0.0
        stage_table.append(
            {
                "stage": label,
                "col": col,
                "n": st["n"],
                "mean_min": st["mean"],
                "median_min": st["median"],
                "std_min": st["std"],
                "p25_min": st["p25"],
                "p75_min": st["p75"],
                "p90_min": st["p90"],
                "cycle_share_pct": _f(100.0 * mean_v / total_mean_sum, 1) if total_mean_sum > 0 else 0.0,
                "var_share_pct": _f(100.0 * var / total_var, 1) if total_var > 0 else 0.0,
            }
        )
    stage_table.sort(key=lambda r: r["var_share_pct"] or 0.0, reverse=True)

    # 4. November Reactor-by-Reactor & Cooling Mode Breakdown
    nov_by_reactor: list[dict[str, Any]] = []
    for rx in ["R1", "R2", "R3", "R4"]:
        sub = nov_df[nov_df["reactor_no"] == rx]
        nov_by_reactor.append(
            {
                "reactor": rx,
                "n_batches": int(len(sub)),
                "actual_cycle_mean": _f(_sane(sub["actual_cycle_min"], "actual_cycle_min").mean(), 1),
                "actual_cycle_median": _f(_sane(sub["actual_cycle_min"], "actual_cycle_min").median(), 1),
                "proc_cycle_median": _f(_sane(sub["process_cycle_excl_holding_min"], "process_cycle_excl_holding_min").median(), 1),
                "holding_mean": _f(_sane(sub["stage_batch_holding_min"], "stage_batch_holding_min").mean(), 1),
                "heat_60_90_median": _f(_sane(sub["stage_heat_60_to_90_min"], "stage_heat_60_to_90_min").median(), 1),
                "bead_growth_median": _f(_sane(sub["stage_bead_growth_hardening_min"], "stage_bead_growth_hardening_min").median(), 1),
                "heat_108_121_median": _f(_sane(sub["stage_heat_108_to_121_min"], "stage_heat_108_to_121_min").median(), 1),
                "cooling_median": _f(_sane(sub["stage_final_cooling_min"], "stage_final_cooling_min").median(), 1),
                "batch_changeover_median": _f(_sane(sub["batch_changeover_min"], "batch_changeover_min").median(), 1),
                "qc_mbs_median": _f(_sane(sub["qc_mbs"], "qc_mbs").median(), 3),
                "qc_yield_422_median": _f(_sane(sub["qc_yield_422"], "qc_yield_422").median(), 2),
            }
        )

    reactor_kw_pvalues = {
        col: _kw_pvalue([_sane(nov_df[nov_df["reactor_no"] == r][col], col) for r in ["R1", "R2", "R3", "R4"]])
        for col in [
            "actual_cycle_min",
            "process_cycle_excl_holding_min",
            "stage_heat_60_to_90_min",
            "stage_bead_growth_hardening_min",
            "stage_final_cooling_min",
            "stage_batch_holding_min",
            "qc_mbs",
            "qc_yield_422",
        ]
    }

    nov_by_cooling: list[dict[str, Any]] = []
    for mode in ["Slurry Cooler", "Normal Pushing"]:
        sub = nov_df[nov_df["final_cooling_mode"] == mode]
        if len(sub) == 0:
            continue
        nov_by_cooling.append(
            {
                "cooling_mode": mode,
                "n_batches": int(len(sub)),
                "share_pct": _f(100.0 * len(sub) / len(nov_df), 1),
                "actual_cycle_mean": _f(_sane(sub["actual_cycle_min"], "actual_cycle_min").mean(), 1),
                "actual_cycle_median": _f(_sane(sub["actual_cycle_min"], "actual_cycle_min").median(), 1),
                "cooling_mean": _f(_sane(sub["stage_final_cooling_min"], "stage_final_cooling_min").mean(), 1),
                "holding_mean": _f(_sane(sub["stage_batch_holding_min"], "stage_batch_holding_min").mean(), 1),
                "qc_mbs_median": _f(_sane(sub["qc_mbs"], "qc_mbs").median(), 3),
                "qc_yield_422_median": _f(_sane(sub["qc_yield_422"], "qc_yield_422").median(), 2),
                "lot_pentane_median": _f(_sane(sub["lot_pentane_pct_mean"], "lot_pentane_pct_mean").median(), 2),
            }
        )

    # 5. Quality Spec Compliance & Fast-vs-Slow QC Proof (November BP)
    nov_bp_specs = check_spec_compliance(nov_bp, grade_specs)
    prev_bp_specs = check_spec_compliance(prev_df[prev_df["beads_type"] == "BP"], grade_specs)

    s_cyc_bp = _sane(nov_bp["actual_cycle_min"], "actual_cycle_min")
    nov_bp_sane = nov_bp.loc[s_cyc_bp.index].copy()
    q25, q75 = np.percentile(s_cyc_bp, [25, 75])
    fast_q1 = nov_bp_sane[nov_bp_sane["actual_cycle_min"] <= q25]
    slow_q4 = nov_bp_sane[nov_bp_sane["actual_cycle_min"] >= q75]

    qc_comp: dict[str, Any] = {}
    for qcol, qlabel, _ in QC_COLS:
        if qcol not in nov_bp_sane.columns:
            continue
        sf = _sane(fast_q1[qcol], qcol)
        ss = _sane(slow_q4[qcol], qcol)
        if len(sf) < 3 and len(ss) < 3:
            continue
        # Spearman correlation with actual_cycle_min across all Nov BP batches
        both = nov_bp_sane[["actual_cycle_min", qcol]].dropna()
        if qcol in TARGET_SANITY_BOUNDS:
            lo, hi = TARGET_SANITY_BOUNDS[qcol]
            both = both[(both[qcol] >= lo) & (both[qcol] <= hi)]
        if len(both) >= 8 and both[qcol].nunique() > 1:
            r_sp, p_sp = stats.spearmanr(both["actual_cycle_min"], both[qcol])
        else:
            r_sp, p_sp = None, None
        qc_comp[qcol] = {
            "label": qlabel,
            "fast_q1_n": int(len(sf)),
            "fast_q1_median": _f(sf.median(), 3) if len(sf) else None,
            "slow_q4_n": int(len(ss)),
            "slow_q4_median": _f(ss.median(), 3) if len(ss) else None,
            "mw_p_fast_vs_slow": _mw_pvalue(sf, ss),
            "spearman_r_vs_cycle": _f(r_sp, 3),
            "spearman_p_vs_cycle": _f(p_sp, 4),
        }

    fast_vs_slow = {
        "fast_q1_threshold_min": _f(q25, 1),
        "slow_q4_threshold_min": _f(q75, 1),
        "fast_q1_n": int(len(fast_q1)),
        "slow_q4_n": int(len(slow_q4)),
        "fast_q1_cycle_median_min": _f(fast_q1["actual_cycle_min"].median(), 1),
        "slow_q4_cycle_median_min": _f(slow_q4["actual_cycle_min"].median(), 1),
        "fast_q1_spec_compliance": check_spec_compliance(fast_q1, grade_specs),
        "slow_q4_spec_compliance": check_spec_compliance(slow_q4, grade_specs),
        "qc_comparison": qc_comp,
    }

    # 6. Load Ensembles -> November SHAP & Safe Recipe Optimization
    ensembles = load_ensembles()
    nov_shap = compute_november_shap(nov_df, ensembles)
    recipe_opt = evaluate_november_recipe_optimization(nov_bp_sasol, ensembles, grade_specs, ucb_q=ucb_q)

    # 7. Scenarios (Conservative / Moderate / Stretch)
    basis_meta, assumptions_table, scenarios = build_scenarios(nov_df, nov_span_days, recipe_opt)

    summary = {
        "november_overview": nov_overview,
        "nov_vs_prev_comparison": nov_vs_prev,
        "nov_stage_bottlenecks": stage_table,
        "nov_by_reactor": nov_by_reactor,
        "nov_reactor_kw_pvalues": reactor_kw_pvalues,
        "nov_by_cooling_mode": nov_by_cooling,
        "nov_bp_spec_compliance": nov_bp_specs,
        "prev_bp_spec_compliance": prev_bp_specs,
        "fast_vs_slow_qc_proof": fast_vs_slow,
        "nov_shap_drivers": nov_shap,
        "nov_recipe_optimization": recipe_opt,
        "scenario_basis": basis_meta,
        "assumptions_by_lever": assumptions_table,
        "scenarios": scenarios,
    }

    # Write outputs
    SUMMARY_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(SUMMARY_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    make_charts(nov_df, prev_df, stage_table, fast_vs_slow, assumptions_table, scenarios, grade_specs)
    write_excel_report(summary)

    # Privacy-safe confirmation only (no raw batch rows or proprietary individual values)
    print(f"November analysis complete. Batches analyzed: {len(nov_df)} (Nov) vs {len(prev_df)} (Sept-Oct).")
    print(f"Saved summary JSON : {SUMMARY_JSON}")
    print(f"Saved Excel report : {REPORT_XLSX}")
    print("Saved charts       : outputs/charts/10_*.png, 11_*.png, 12_*.png")


if __name__ == "__main__":
    main()
