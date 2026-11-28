"""Phase 5: Safety-Constrained Setpoint Optimization using Bootstrap LightGBM Ensembles + Optuna.

Optimizes pre-batch `recipe_controllable` levers for BP grade across R1-R4 under the current
Sasol Wax + Slurry Cooler operating regime in TWO clearly separated tiers:
  - Tier 1 (Sasol_Tight): Only levers with >=5% historical variation inside the 125 BP + Sasol Wax runs.
  - Tier 2 (BP_Wide):     All levers with safe 5th-95th percentile variation across all 411 BP runs
                          (keeping Sasol Wax + AMSD + Slurry Cooler locked), with explicit OOD tracking.

Uses fast LightGBM Booster predictions across all 25 block-bootstrap models per target,
minimizing risk-adjusted 80th-percentile UCB of `process_cycle_excl_holding_min` subject to:
  - Approved QC spec bounds (MBS, Grade 422 yield, Pentane %, Density, RMTV)
  - Marginal 5th-95th percentile lever bounds
  - Joint 5-NN standardized historical-envelope OOD constraint

Outputs:
  - outputs/reports/recommended_next_trials.xlsx
  - outputs/charts/06_optimization_pareto_and_savings.png
  - data/optimization_summary.json (safe aggregate summary only, no raw rows)
"""

from __future__ import annotations

import importlib.util
import json
import math
import warnings
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import polars as pl
import xlsxwriter
import yaml

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

# Expose TreePreprocessor in __main__ so joblib bundles pickled by 03_train_shap.py unpickle cleanly
_train_spec = importlib.util.spec_from_file_location("train_shap", Path(__file__).parent / "03_train_shap.py")
_train_mod = importlib.util.module_from_spec(_train_spec)
assert _train_spec and _train_spec.loader
_train_spec.loader.exec_module(_train_mod)
TreePreprocessor = _train_mod.TreePreprocessor

CONFIG_PATH = Path("config/process_config.yaml")
MASTER_PATH = Path("data/processed/master_batches.parquet")
MODELS_DIR = Path("models")
CHARTS_DIR = Path("outputs/charts")
REPORT_XLSX = Path("outputs/reports/recommended_next_trials.xlsx")
SUMMARY_JSON = Path("data/optimization_summary.json")

ZERO_FILL_ADDITIVES = {
    "chem_8d_polywax",
    "chem_8d_sasol_wax",
    "chem_amsd",
    "chem_10h_brominated_sp",
    "chem_5p",
}

ALL_BUNDLES = [
    "process_cycle_excl_holding_min",
    "actual_cycle_min",
    "stage_heat_60_to_90_min",
    "stage_bead_growth_hardening_min",
    "stage_final_cooling_min",
    "qc_mbs",
    "qc_yield_422",
    "lot_pentane_pct_mean",
    "lot_density_gpl_mean",
    "lot_rmtv_ppm_mean",
]


class FastEnsemble:
    """Zero-overhead NumPy wrapper around a 25-model LightGBM bootstrap bundle."""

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

    def predict_stats(self, row_dict: dict[str, Any], ucb_q: float = 0.80) -> dict[str, float]:
        X = self.encode_row(row_dict)
        preds = np.array([float(b.predict(X)[0]) for b in self.boosters], dtype=np.float64)
        return {
            "mean": float(np.mean(preds)),
            "std": float(np.std(preds, ddof=1)) if len(preds) > 1 else 0.0,
            "p10": float(np.percentile(preds, 10)),
            "p20": float(np.percentile(preds, 20)),
            "p50": float(np.percentile(preds, 50)),
            "p80": float(np.percentile(preds, int(round(ucb_q * 100)))),
            "p90": float(np.percentile(preds, 90)),
        }


def load_ensembles() -> dict[str, FastEnsemble]:
    out: dict[str, FastEnsemble] = {}
    for name in ALL_BUNDLES:
        p = MODELS_DIR / f"{name}_bundle.joblib"
        if p.exists():
            out[name] = FastEnsemble(joblib.load(p))
    return out


def build_lever_space_and_ood(
    bounds_df: pd.DataFrame,
    baseline_df: pd.DataFrame,
    controllable_cols: list[str],
    q_low: float,
    q_high: float,
    hard_bounds: dict[str, list[float]],
    cooling_mode: str,
    wax_regime: str,
) -> tuple[dict[str, dict[str, Any]], list[str], np.ndarray, np.ndarray, np.ndarray, float, np.ndarray]:
    """Determine locked vs optimizable levers, safe bounds, and joint 5-NN OOD envelope."""
    lever_meta: dict[str, dict[str, Any]] = {}
    opt_levers: list[str] = []

    for col in controllable_cols:
        if col not in bounds_df.columns:
            continue
        if col == "final_cooling_mode":
            lever_meta[col] = {
                "status": "LOCKED (Regime)",
                "type": "categorical",
                "baseline": cooling_mode,
                "p05": None,
                "p95": None,
                "unique_in_scope": int(bounds_df[col].nunique(dropna=True)),
            }
            continue

        # Baseline always comes from the current Sasol Wax operating regime
        sb = pd.to_numeric(baseline_df[col], errors="coerce")
        if col in ZERO_FILL_ADDITIVES:
            sb = sb.fillna(0.0)
        med = float(sb.dropna().median()) if len(sb.dropna()) > 0 else 0.0

        # Lock wax-switchover & FR-only additives under BP + Sasol Wax regime
        if wax_regime == "Sasol_Wax" and col in {"chem_8d_polywax", "chem_8d_sasol_wax", "chem_amsd", "chem_10h_brominated_sp", "chem_5p"}:
            lever_meta[col] = {
                "status": "LOCKED (BP + Sasol Regime)",
                "type": "numeric",
                "baseline": 0.0 if col == "chem_8d_polywax" else med,
                "p05": 0.0 if col == "chem_8d_polywax" else med,
                "p95": 0.0 if col == "chem_8d_polywax" else med,
                "unique_in_scope": 1,
            }
            continue

        s = pd.to_numeric(bounds_df[col], errors="coerce")
        if col in ZERO_FILL_ADDITIVES:
            s = s.fillna(0.0)
        s_valid = s.dropna()
        if len(s_valid) == 0:
            lever_meta[col] = {
                "status": "LOCKED (Missing)",
                "type": "numeric",
                "baseline": med,
                "p05": med,
                "p95": med,
                "unique_in_scope": 0,
            }
            continue

        p05 = float(np.percentile(s_valid, q_low * 100))
        p95 = float(np.percentile(s_valid, q_high * 100))
        if col in hard_bounds:
            p05 = max(p05, float(hard_bounds[col][0]))
            p95 = min(p95, float(hard_bounds[col][1]))

        vc = s_valid.value_counts(normalize=True)
        uniq_vals = sorted(float(v) for v in vc.index)

        # For discrete plant settings (<=6 distinct levels), include any level run in >=5% of batches
        if len(uniq_vals) <= 6:
            valid_discrete = sorted(float(v) for v, frac in vc.items() if frac >= 0.05)
            if med not in valid_discrete and any(abs(med - v) < 1e-6 for v in uniq_vals):
                valid_discrete = sorted(set(valid_discrete + [med]))
            if len(valid_discrete) >= 2:
                lever_meta[col] = {
                    "status": "OPTIMIZED (discrete)",
                    "type": "discrete",
                    "baseline": med,
                    "p05": min(valid_discrete),
                    "p95": max(valid_discrete),
                    "choices": valid_discrete,
                    "unique_in_scope": len(uniq_vals),
                }
                opt_levers.append(col)
            else:
                lever_meta[col] = {
                    "status": "LOCKED (Constant)",
                    "type": "numeric",
                    "baseline": med,
                    "p05": med,
                    "p95": med,
                    "unique_in_scope": len(uniq_vals),
                }
        else:
            if (p95 - p05) < 1e-9:
                lever_meta[col] = {
                    "status": "LOCKED (Constant)",
                    "type": "numeric",
                    "baseline": med,
                    "p05": med,
                    "p95": med,
                    "unique_in_scope": len(uniq_vals),
                }
            else:
                lever_meta[col] = {
                    "status": "OPTIMIZED (continuous)",
                    "type": "continuous",
                    "baseline": med,
                    "p05": p05,
                    "p95": p95,
                    "choices": None,
                    "unique_in_scope": len(uniq_vals),
                }
                opt_levers.append(col)

    # Joint historical-envelope OOD model (5-NN standardized Euclidean distance)
    if opt_levers:
        X_mat = np.column_stack(
            [
                pd.to_numeric(bounds_df[c], errors="coerce")
                .fillna(0.0 if c in ZERO_FILL_ADDITIVES else lever_meta[c]["baseline"])
                .values
                for c in opt_levers
            ]
        ).astype(np.float64)
        mu = np.mean(X_mat, axis=0)
        sd = np.std(X_mat, axis=0)
        sd = np.where(sd < 1e-9, 1.0, sd)
        Z = (X_mat - mu) / sd

        k = min(5, max(1, len(Z) - 1))
        # Fast pairwise distance matrix via broadcasting
        diffs = Z[:, None, :] - Z[None, :, :]
        dmat = np.linalg.norm(diffs, axis=2)
        dmat_sorted = np.sort(dmat, axis=1)
        hist_knn_arr = np.mean(dmat_sorted[:, 1 : k + 1], axis=1)
        # Floor cutoff at 0.35 std units when >95% of historical batches are identical discrete copies
        ood_cutoff = max(float(np.percentile(hist_knn_arr, 95)), 0.35)
    else:
        Z = np.zeros((len(bounds_df), 1))
        mu = np.zeros(1)
        sd = np.ones(1)
        hist_knn_arr = np.zeros(len(bounds_df))
        ood_cutoff = 1.0

    return lever_meta, opt_levers, Z, mu, sd, ood_cutoff, hist_knn_arr


def eval_ood_distance(
    cand_dict: dict[str, Any],
    opt_levers: list[str],
    Z_hist: np.ndarray,
    mu: np.ndarray,
    sd: np.ndarray,
    hist_knn_arr: np.ndarray,
) -> tuple[float, float]:
    if not opt_levers:
        return 0.0, 0.0
    x = np.array([float(cand_dict[c]) for c in opt_levers], dtype=np.float64)
    z = (x - mu) / sd
    dists = np.linalg.norm(Z_hist - z, axis=1)
    k = min(5, len(dists))
    knn_dist = float(np.mean(np.sort(dists)[:k]))
    ood_pct = float(np.mean(hist_knn_arr <= knn_dist) * 100.0)
    return knn_dist, ood_pct


def build_reactor_context(
    regime_df: pd.DataFrame, reactor_no: str, context_cols: list[str], beads_type: str
) -> dict[str, Any]:
    rx_df = regime_df[regime_df["reactor_no"] == reactor_no].tail(30)
    if len(rx_df) < 5:
        rx_df = regime_df.tail(30)

    ctx: dict[str, Any] = {}
    for c in context_cols:
        if c == "reactor_no":
            ctx[c] = reactor_no
        elif c == "beads_type":
            ctx[c] = beads_type
        elif c not in rx_df.columns:
            ctx[c] = np.nan
        elif pd.api.types.is_numeric_dtype(rx_df[c]):
            val = rx_df[c].median()
            if pd.isna(val):
                val = regime_df[c].median()
            ctx[c] = float(val) if pd.notna(val) else np.nan
        else:
            mode_s = rx_df[c].dropna().mode()
            if len(mode_s) == 0:
                mode_s = regime_df[c].dropna().mode()
            ctx[c] = str(mode_s.iloc[0]) if len(mode_s) > 0 else "__MISSING__"
    return ctx


def check_specs(
    qc_preds: dict[str, dict[str, float]], specs: dict[str, dict[str, float]]
) -> tuple[bool, bool, float, list[str]]:
    mean_ok = True
    robust_ok = True
    penalty = 0.0
    notes: list[str] = []

    for kpi, bounds in specs.items():
        if kpi not in qc_preds:
            continue
        p = qc_preds[kpi]
        scale = max(abs(bounds.get("max", 0.0) - bounds.get("min", 0.0)), abs(p["mean"]) * 0.1, 1e-3)
        if "min" in bounds:
            bmin = float(bounds["min"])
            if p["mean"] < bmin:
                mean_ok = False
                penalty += 400.0 * ((bmin - p["mean"]) / scale) ** 2 + 60.0
                notes.append(f"{kpi} mean<{bmin}")
            if p["p20"] < bmin:
                robust_ok = False
                penalty += 80.0 * ((bmin - p["p20"]) / scale)
        if "max" in bounds:
            bmax = float(bounds["max"])
            if p["mean"] > bmax:
                mean_ok = False
                penalty += 400.0 * ((p["mean"] - bmax) / scale) ** 2 + 60.0
                notes.append(f"{kpi} mean>{bmax}")
            if p["p80"] > bmax:
                robust_ok = False
                penalty += 80.0 * ((p["p80"] - bmax) / scale)
    return mean_ok, robust_ok, penalty, notes


def run_tier_for_reactor(
    tier_name: str,
    reactor_no: str,
    regime_df: pd.DataFrame,
    ensembles: dict[str, FastEnsemble],
    lever_meta: dict[str, dict[str, Any]],
    opt_levers: list[str],
    Z_hist: np.ndarray,
    mu: np.ndarray,
    sd: np.ndarray,
    ood_cutoff: float,
    hist_knn_arr: np.ndarray,
    cfg: dict[str, Any],
    n_trials: int = 200,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    opt_cfg = cfg["optimization"]
    beads_type = str(opt_cfg["target_beads_type"])
    obj_target = str(opt_cfg["primary_objective"])
    ucb_q = float(opt_cfg["risk_ucb_quantile"])
    top_k = int(opt_cfg["top_k_candidates"])
    specs = cfg["targets"]["grade_specs"].get(beads_type, {})

    ctx = build_reactor_context(regime_df, reactor_no, list(cfg["features"]["context"]), beads_type)

    baseline_row = dict(ctx)
    for col, m in lever_meta.items():
        baseline_row[col] = m["baseline"]

    base_preds = {k: ens.predict_stats(baseline_row, ucb_q) for k, ens in ensembles.items()}
    base_ood_d, base_ood_pct = eval_ood_distance(baseline_row, opt_levers, Z_hist, mu, sd, hist_knn_arr)
    base_mean_ok, base_rob_ok, _, base_notes = check_specs(base_preds, specs)

    baseline_record = {
        "tier": tier_name,
        "reactor_no": reactor_no,
        "candidate_rank": 0,
        "levers": {c: baseline_row[c] for c in lever_meta},
        "preds": base_preds,
        "ood_knn_dist": base_ood_d,
        "ood_percentile": base_ood_pct,
        "ood_flag": "IN-ENVELOPE" if base_ood_d <= ood_cutoff else "NEAR-BOUNDARY",
        "specs_mean_ok": base_mean_ok,
        "specs_robust80_ok": base_rob_ok,
        "spec_notes": "; ".join(base_notes) if base_notes else "ALL IN SPEC",
    }

    evaluated: list[dict[str, Any]] = []

    def objective(trial: optuna.Trial) -> float:
        cand = dict(ctx)
        for col, m in lever_meta.items():
            if col not in opt_levers:
                cand[col] = m["baseline"]
            elif m["type"] == "discrete":
                cand[col] = float(trial.suggest_categorical(col, m["choices"]))
            else:
                cand[col] = round(trial.suggest_float(col, m["p05"], m["p95"]), 2)

        ood_d, ood_pct = eval_ood_distance(cand, opt_levers, Z_hist, mu, sd, hist_knn_arr)
        ood_pen = 250.0 * (ood_d - ood_cutoff) ** 2 + 40.0 if ood_d > ood_cutoff else 0.0

        obj_stats = ensembles[obj_target].predict_stats(cand, ucb_q)
        qc_preds = {k: ensembles[k].predict_stats(cand, ucb_q) for k in specs if k in ensembles}
        mean_ok, rob_ok, spec_pen, notes = check_specs(qc_preds, specs)

        score = obj_stats["p80"] + spec_pen + ood_pen
        evaluated.append(
            {
                "score": score,
                "cand": cand,
                "ood_d": ood_d,
                "ood_pct": ood_pct,
                "mean_ok": mean_ok,
                "rob_ok": rob_ok,
                "notes": notes,
            }
        )
        return score

    sampler = optuna.samplers.TPESampler(seed=2026 + hash((tier_name, reactor_no)) % 1000)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    evaluated.sort(key=lambda r: (not r["mean_ok"], r["ood_d"] > ood_cutoff, r["score"]))

    selected: list[dict[str, Any]] = []
    selected_vecs: list[np.ndarray] = []

    def _norm_vec(cdict: dict[str, Any]) -> np.ndarray:
        if not opt_levers:
            return np.zeros(1)
        x = np.array([float(cdict[c]) for c in opt_levers], dtype=np.float64)
        return (x - mu) / sd

    for item in evaluated:
        v = _norm_vec(item["cand"])
        if any(np.linalg.norm(v - sv) < 0.25 for sv in selected_vecs):
            continue
        selected_vecs.append(v)
        full_preds = {k: ens.predict_stats(item["cand"], ucb_q) for k, ens in ensembles.items()}
        selected.append(
            {
                "tier": tier_name,
                "reactor_no": reactor_no,
                "candidate_rank": len(selected) + 1,
                "levers": {c: item["cand"][c] for c in lever_meta},
                "preds": full_preds,
                "ood_knn_dist": item["ood_d"],
                "ood_percentile": item["ood_pct"],
                "ood_flag": "IN-ENVELOPE" if item["ood_d"] <= ood_cutoff else "EXTRAPOLATED (REVIEW)",
                "specs_mean_ok": item["mean_ok"],
                "specs_robust80_ok": item["rob_ok"],
                "spec_notes": "; ".join(item["notes"]) if item["notes"] else "ALL IN SPEC",
            }
        )
        if len(selected) >= top_k:
            break

    return baseline_record, selected


def plot_optimization_summary(
    t1_base: dict[str, dict[str, Any]],
    t1_cands: dict[str, list[dict[str, Any]]],
    t2_cands: dict[str, list[dict[str, Any]]],
    specs: dict[str, dict[str, float]],
    obj_target: str,
    out_path: Path,
) -> None:
    reactors = sorted(t1_base.keys())
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))
    x = np.arange(len(reactors))
    w = 0.26

    # Panel 1: Process Cycle Excl Holding (Baseline vs Tier 1 vs Tier 2)
    b_m = [t1_base[r]["preds"][obj_target]["mean"] for r in reactors]
    b_err = [[t1_base[r]["preds"][obj_target]["mean"] - t1_base[r]["preds"][obj_target]["p10"] for r in reactors],
             [t1_base[r]["preds"][obj_target]["p90"] - t1_base[r]["preds"][obj_target]["mean"] for r in reactors]]
    t1_m = [t1_cands[r][0]["preds"][obj_target]["mean"] for r in reactors]
    t1_err = [[t1_cands[r][0]["preds"][obj_target]["mean"] - t1_cands[r][0]["preds"][obj_target]["p10"] for r in reactors],
              [t1_cands[r][0]["preds"][obj_target]["p90"] - t1_cands[r][0]["preds"][obj_target]["mean"] for r in reactors]]
    t2_m = [t2_cands[r][0]["preds"][obj_target]["mean"] for r in reactors]
    t2_err = [[t2_cands[r][0]["preds"][obj_target]["mean"] - t2_cands[r][0]["preds"][obj_target]["p10"] for r in reactors],
              [t2_cands[r][0]["preds"][obj_target]["p90"] - t2_cands[r][0]["preds"][obj_target]["mean"] for r in reactors]]

    axes[0].bar(x - w, b_m, w, color="#718096", alpha=0.85, label="Current Baseline (Sasol)")
    axes[0].errorbar(x - w, b_m, yerr=b_err, fmt="none", ecolor="#1A202C", capsize=3)
    axes[0].bar(x, t1_m, w, color="#2B6CB0", alpha=0.9, label="Tier 1: Sasol-Tight Trial #1")
    axes[0].errorbar(x, t1_m, yerr=t1_err, fmt="none", ecolor="#1A202C", capsize=3)
    axes[0].bar(x + w, t2_m, w, color="#38A169", alpha=0.9, label="Tier 2: All-BP Bounds Trial #1")
    axes[0].errorbar(x + w, t2_m, yerr=t2_err, fmt="none", ecolor="#1A202C", capsize=3)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(reactors)
    axes[0].set_ylabel("Process Cycle Excl. Holding (min)")
    axes[0].set_title("Predicted Cycle Time: Baseline vs Tier 1 & Tier 2 (P10–P90)")
    axes[0].set_ylim(bottom=min(min(b_m), min(t1_m), min(t2_m)) - 45)
    axes[0].legend(loc="lower right", fontsize=8)

    # Panel 2: Predicted Grade 422 Yield (%) vs Spec Floor
    b_y = [t1_base[r]["preds"]["qc_yield_422"]["mean"] for r in reactors]
    t1_y = [t1_cands[r][0]["preds"]["qc_yield_422"]["mean"] for r in reactors]
    t2_y = [t2_cands[r][0]["preds"]["qc_yield_422"]["mean"] for r in reactors]
    axes[1].bar(x - w, b_y, w, color="#718096", alpha=0.85, label="Baseline")
    axes[1].bar(x, t1_y, w, color="#2B6CB0", alpha=0.9, label="Tier 1")
    axes[1].bar(x + w, t2_y, w, color="#38A169", alpha=0.9, label="Tier 2")
    axes[1].axhline(specs["qc_yield_422"]["min"], color="#C53030", ls="--", lw=1.4, label=f"Spec Min ({specs['qc_yield_422']['min']}%)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(reactors)
    axes[1].set_ylabel("Predicted Grade 422 Yield (%)")
    axes[1].set_title("Grade 422 Yield vs Spec Floor")
    axes[1].set_ylim(58, max(max(b_y), max(t1_y), max(t2_y)) + 5)
    axes[1].legend(loc="lower right", fontsize=8)

    # Panel 3: MBS vs Pentane Spec Envelope
    palette = {"R1": "#2B6CB0", "R2": "#38A169", "R3": "#DD6B20", "R4": "#805AD5"}
    for r in reactors:
        axes[2].scatter(
            [c["preds"]["qc_mbs"]["mean"] for c in t2_cands[r]],
            [c["preds"]["lot_pentane_pct_mean"]["mean"] for c in t2_cands[r]],
            s=50, color=palette[r], alpha=0.85, label=f"{r} Tier-2 Top-5"
        )
        axes[2].scatter(
            [t1_base[r]["preds"]["qc_mbs"]["mean"]],
            [t1_base[r]["preds"]["lot_pentane_pct_mean"]["mean"]],
            s=85, marker="X", color=palette[r], edgecolors="black", linewidths=0.8
        )
    axes[2].axvline(specs["qc_mbs"]["min"], color="#C53030", ls="--", lw=1.1)
    axes[2].axvline(specs["qc_mbs"]["max"], color="#C53030", ls="--", lw=1.1)
    axes[2].axhline(specs["lot_pentane_pct_mean"]["min"], color="#C53030", ls="--", lw=1.1)
    axes[2].axhline(specs["lot_pentane_pct_mean"]["max"], color="#C53030", ls="--", lw=1.1)
    axes[2].set_xlabel("Predicted Mean Bead Size MBS (mm)")
    axes[2].set_ylabel("Predicted Post-Lotting Pentane (%)")
    axes[2].set_title("QC Spec Box (X = Baseline, Dots = Top-5 Trials)")
    axes[2].legend(loc="best", fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _write_df(wb: xlsxwriter.Workbook, name: str, df: pd.DataFrame, hdr_fmt: Any) -> None:
    ws = wb.add_worksheet(name[:31])
    ws.write_row(0, 0, list(df.columns), hdr_fmt)
    for r_idx, row in enumerate(df.itertuples(index=False), start=1):
        for c_idx, val in enumerate(row):
            if val is None or (isinstance(val, float) and (math.isnan(val) or math.isinf(val))):
                ws.write_blank(r_idx, c_idx, None)
            elif isinstance(val, (bool, np.bool_)):
                ws.write_string(r_idx, c_idx, "YES" if val else "NO")
            elif isinstance(val, (int, np.integer)):
                ws.write_number(r_idx, c_idx, int(val))
            elif isinstance(val, (float, np.floating)):
                ws.write_number(r_idx, c_idx, round(float(val), 3))
            else:
                ws.write_string(r_idx, c_idx, str(val))
    for c_idx, col in enumerate(df.columns):
        width = max(len(str(col)), *(len(str(x)) for x in df[col].head(40))) if len(df) else len(str(col))
        ws.set_column(c_idx, c_idx, min(width + 3, 38))


def run_optimization() -> None:
    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    opt_cfg = cfg["optimization"]
    beads_type = str(opt_cfg["target_beads_type"])
    reactors = list(opt_cfg["target_reactors"])
    wax_regime = str(opt_cfg["wax_regime"])
    cooling_mode = str(opt_cfg["cooling_mode"])
    obj_target = str(opt_cfg["primary_objective"])
    q_low, q_high = float(opt_cfg["marginal_quantiles"][0]), float(opt_cfg["marginal_quantiles"][1])
    specs = cfg["targets"]["grade_specs"].get(beads_type, {})

    ensembles = load_ensembles()
    pdf = pl.read_parquet(MASTER_PATH).to_pandas().sort_values("batch_start_time").reset_index(drop=True)

    bp_all_df = pdf[pdf["beads_type"] == beads_type].copy()
    sasol_df = bp_all_df[pd.to_numeric(bp_all_df["chem_8d_sasol_wax"], errors="coerce").fillna(0.0) > 0].copy()

    controllable_cols = list(cfg["features"]["recipe_controllable"])

    # Tier 1: Strict Sasol-Wax bounds (125 runs)
    t1_meta, t1_levers, t1_Z, t1_mu, t1_sd, t1_cut, t1_knn = build_lever_space_and_ood(
        sasol_df, sasol_df, controllable_cols, q_low, q_high, opt_cfg.get("hard_bounds", {}), cooling_mode, wax_regime
    )
    # Tier 2: Full-BP historical bounds (411 runs), still under Sasol Wax + Slurry Cooler
    t2_meta, t2_levers, t2_Z, t2_mu, t2_sd, t2_cut, t2_knn = build_lever_space_and_ood(
        bp_all_df, sasol_df, controllable_cols, q_low, q_high, opt_cfg.get("hard_bounds", {}), cooling_mode, wax_regime
    )

    print(f"Tier 1 (Sasol_Tight, n={len(sasol_df)}): {len(t1_levers)} levers -> {t1_levers} | OOD cutoff={t1_cut:.3f}")
    print(f"Tier 2 (BP_Wide,     n={len(bp_all_df)}): {len(t2_levers)} levers -> {t2_levers} | OOD cutoff={t2_cut:.3f}")

    t1_base, t1_cands = {}, {}
    t2_base, t2_cands = {}, {}
    for rx in reactors:
        t1_base[rx], t1_cands[rx] = run_tier_for_reactor(
            "Tier1_Sasol_Tight", rx, sasol_df, ensembles, t1_meta, t1_levers, t1_Z, t1_mu, t1_sd, t1_cut, t1_knn, cfg, n_trials=200
        )
        t2_base[rx], t2_cands[rx] = run_tier_for_reactor(
            "Tier2_BP_Wide", rx, sasol_df, ensembles, t2_meta, t2_levers, t2_Z, t2_mu, t2_sd, t2_cut, t2_knn, cfg, n_trials=300
        )

    exec_rows = []
    t1_rows = []
    t2_rows = []

    def _format_changes(b: dict[str, Any], cand: dict[str, Any], levers: list[str]) -> str:
        ch = []
        for c in levers:
            bv, tv = float(b["levers"][c]), float(cand["levers"][c])
            if abs(tv - bv) > 1e-4:
                ch.append(f"{c}: {bv:.2f} -> {tv:.2f}")
        return "; ".join(ch) if ch else "No change (baseline optimal)"

    for tier_label, bases, cands, levers, target_list in [
        ("Tier1_Sasol_Tight", t1_base, t1_cands, t1_levers, t1_rows),
        ("Tier2_BP_Wide", t2_base, t2_cands, t2_levers, t2_rows),
    ]:
        for rx in reactors:
            b = bases[rx]
            top1 = cands[rx][0]
            bp, tp = b["preds"], top1["preds"]
            exec_rows.append(
                {
                    "Tier": tier_label,
                    "Reactor": rx,
                    "Baseline_ProcCycle_Mean_min": bp[obj_target]["mean"],
                    "Baseline_ProcCycle_UCB80_min": bp[obj_target]["p80"],
                    "Trial1_ProcCycle_Mean_min": tp[obj_target]["mean"],
                    "Trial1_ProcCycle_UCB80_min": tp[obj_target]["p80"],
                    "Savings_Mean_min": bp[obj_target]["mean"] - tp[obj_target]["mean"],
                    "Savings_UCB80_min": bp[obj_target]["p80"] - tp[obj_target]["p80"],
                    "Trial1_BeadGrowth_min": tp["stage_bead_growth_hardening_min"]["mean"],
                    "Trial1_Cooling_min": tp["stage_final_cooling_min"]["mean"],
                    "Trial1_MBS_mm": tp["qc_mbs"]["mean"],
                    "Trial1_Yield422_pct": tp["qc_yield_422"]["mean"],
                    "Trial1_Pentane_pct": tp["lot_pentane_pct_mean"]["mean"],
                    "Trial1_Density_gpl": tp["lot_density_gpl_mean"]["mean"],
                    "Trial1_RMTV_ppm": tp["lot_rmtv_ppm_mean"]["mean"],
                    "OOD_Dist_5NN": top1["ood_knn_dist"],
                    "OOD_Status": top1["ood_flag"],
                    "Specs_Compliant": top1["specs_mean_ok"],
                    "Key_Lever_Changes": _format_changes(b, top1, levers),
                }
            )
            for rec in [b, *cands[rx]]:
                p = rec["preds"]
                row = {
                    "Reactor": rx,
                    "Rank": "Baseline" if rec["candidate_rank"] == 0 else f"Trial #{rec['candidate_rank']}",
                    "OOD_Status": rec["ood_flag"],
                    "OOD_Dist_5NN": rec["ood_knn_dist"],
                    "Specs_Mean_OK": rec["specs_mean_ok"],
                    "Specs_80pct_OK": rec["specs_robust80_ok"],
                    "Spec_Notes": rec["spec_notes"],
                    "ProcCycle_Mean_min": p[obj_target]["mean"],
                    "ProcCycle_Std_min": p[obj_target]["std"],
                    "ProcCycle_P10_min": p[obj_target]["p10"],
                    "ProcCycle_UCB80_min": p[obj_target]["p80"],
                    "Savings_vs_Base_min": bp[obj_target]["mean"] - p[obj_target]["mean"],
                    "BeadGrowth_Mean_min": p["stage_bead_growth_hardening_min"]["mean"],
                    "FinalCooling_Mean_min": p["stage_final_cooling_min"]["mean"],
                    "Heat60_90_Mean_min": p["stage_heat_60_to_90_min"]["mean"],
                    "Pred_MBS_mm": p["qc_mbs"]["mean"],
                    "Pred_Yield422_pct": p["qc_yield_422"]["mean"],
                    "Pred_Pentane_pct": p["lot_pentane_pct_mean"]["mean"],
                    "Pred_Density_gpl": p["lot_density_gpl_mean"]["mean"],
                    "Pred_RMTV_ppm": p["lot_rmtv_ppm_mean"]["mean"],
                }
                for c in levers:
                    row[f"LEVER_{c}"] = rec["levers"][c]
                target_list.append(row)

    bounds_rows = []
    for col in controllable_cols:
        if col not in t1_meta:
            continue
        m1, m2 = t1_meta[col], t2_meta[col]
        bounds_rows.append(
            {
                "Lever": col,
                "Sasol_Baseline_Median": m1["baseline"],
                "Tier1_Sasol_Status": m1["status"],
                "Tier1_P05": m1["p05"],
                "Tier1_P95": m1["p95"],
                "Tier2_AllBP_Status": m2["status"],
                "Tier2_P05": m2["p05"],
                "Tier2_P95": m2["p95"],
            }
        )

    guardrail_rows = [
        {"Category": "Regime", "Rule": "Beads Type / Wax / Cooling", "Setting": f"{beads_type} / {wax_regime} / {cooling_mode}"},
        {"Category": "OOD Safety", "Rule": "Tier 1 (Sasol) 5-NN Cutoff", "Setting": round(t1_cut, 4)},
        {"Category": "OOD Safety", "Rule": "Tier 2 (All-BP) 5-NN Cutoff", "Setting": round(t2_cut, 4)},
        {"Category": "Uncertainty", "Rule": "Bootstrap Ensemble", "Setting": "25 block-bootstrap LightGBM models; minimize P80 UCB"},
    ]
    for kpi, bnd in specs.items():
        guardrail_rows.append({"Category": "QC Spec", "Rule": kpi, "Setting": json.dumps(bnd)})
    guardrail_rows.append(
        {
            "Category": "Trial Protocol",
            "Rule": "Closed-Loop Validation",
            "Setting": "Verify thermal/pressure safety limits; test ONE lever change per batch; append trial data to data/raw/ and retrain.",
        }
    )

    REPORT_XLSX.parent.mkdir(parents=True, exist_ok=True)
    wb = xlsxwriter.Workbook(str(REPORT_XLSX))
    hdr_fmt = wb.add_format({"bold": True, "bg_color": "#1F4E78", "font_color": "#FFFFFF", "border": 1})
    _write_df(wb, "Executive_Summary", pd.DataFrame(exec_rows), hdr_fmt)
    _write_df(wb, "Tier1_Sasol_Tight_Trials", pd.DataFrame(t1_rows), hdr_fmt)
    _write_df(wb, "Tier2_BP_Wide_Trials", pd.DataFrame(t2_rows), hdr_fmt)
    _write_df(wb, "Lever_Operating_Bounds", pd.DataFrame(bounds_rows), hdr_fmt)
    _write_df(wb, "Spec_And_Safety_Guardrails", pd.DataFrame(guardrail_rows), hdr_fmt)
    wb.close()

    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    plot_optimization_summary(
        t1_base, t1_cands, t2_cands, specs, obj_target, CHARTS_DIR / "06_optimization_pareto_and_savings.png"
    )

    SUMMARY_JSON.write_text(
        json.dumps(
            {
                "tier1_levers": t1_levers,
                "tier2_levers": t2_levers,
                "tier1_ood_cutoff": round(t1_cut, 4),
                "tier2_ood_cutoff": round(t2_cut, 4),
                "executive_summary": exec_rows,
                "lever_bounds": bounds_rows,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    print(f"\nSaved candidate trial recipes -> {REPORT_XLSX}")
    print(f"Saved optimization visual     -> {CHARTS_DIR / '06_optimization_pareto_and_savings.png'}")
    print(f"Saved summary JSON            -> {SUMMARY_JSON}\n")
    for r in exec_rows:
        print(
            f"  [{r['Tier']:17s} | {r['Reactor']}] ProcCycle: {r['Baseline_ProcCycle_Mean_min']:.1f}m -> {r['Trial1_ProcCycle_Mean_min']:.1f}m "
            f"(Savings={r['Savings_Mean_min']:+.1f}m mean / {r['Savings_UCB80_min']:+.1f}m UCB80) | "
            f"MBS={r['Trial1_MBS_mm']:.2f}, Y422={r['Trial1_Yield422_pct']:.1f}%, Pent={r['Trial1_Pentane_pct']:.2f}%, "
            f"RMTV={r['Trial1_RMTV_ppm']:.0f} | {r['OOD_Status']} | SpecsOK={r['Specs_Compliant']}"
        )
        print(f"      Levers: {r['Key_Lever_Changes']}")


if __name__ == "__main__":
    run_optimization()
