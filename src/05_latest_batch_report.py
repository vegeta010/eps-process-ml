"""Latest-Batch Root-Cause Diagnostics, 30-Batch Peer Comparison & SHAP Attribution.

Analyzes the latest N batches (default 5) or specific Batch No(s) from
`data/processed/master_batches.parquet`, comparing all stage durations and
5 key QC metrics against a strictly causal recent 30-batch median for the same
Reactor & Beads Type, computing per-batch SHAP root-cause attributions from
`models/*_bundle.joblib`, inspecting in-batch operational context, and exporting:
  - outputs/reports/latest_batch_analysis.xlsx  (5-sheet formatted Excel report)
  - data/latest_batch_summary.json              (privacy-safe aggregate/delta digest)
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import re
import sys
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import polars as pl
import shap
import xlsxwriter
import yaml

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# Expose TreePreprocessor in both module scope and __main__ so joblib bundles
# created by src/03_train_shap.py unpickle cleanly under any invocation mode.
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
OPT_SUMMARY_PATH = Path("data/optimization_summary.json")
DEFAULT_REPORT_XLSX = Path("outputs/reports/latest_batch_analysis.xlsx")
SUMMARY_JSON = Path("data/latest_batch_summary.json")

BATCH_DIGITS_RE = re.compile(r"^\s*0*(\d+)(?:\.0+)?\s*$")

CYCLE_AND_STAGE_COLS: list[tuple[str, str]] = [
    ("actual_cycle_min", "Total Cycle Time (min)"),
    ("process_cycle_excl_holding_min", "Process Cycle Excl. Holding (min)"),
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

TOTAL_CYCLE_COLS = {"actual_cycle_min", "process_cycle_excl_holding_min"}

QC_SPECS_META: list[dict[str, Any]] = [
    {"col": "qc_mbs", "label": "Mean Bead Size MBS (mm)", "unit": "mm", "eps": 0.01, "min_phys_delta": 0.03},
    {"col": "qc_yield_422", "label": "Grade 422 Yield (%)", "unit": "%", "eps": 1.0, "min_phys_delta": 3.0},
    {"col": "lot_pentane_pct_mean", "label": "Post-Lotting Pentane (%)", "unit": "%", "eps": 0.05, "min_phys_delta": 0.15},
    {"col": "lot_density_gpl_mean", "label": "Post-Lotting Density (g/L)", "unit": "g/L", "eps": 0.1, "min_phys_delta": 0.4},
    {"col": "lot_rmtv_ppm_mean", "label": "Post-Lotting RMTV (ppm)", "unit": "ppm", "eps": 50.0, "min_phys_delta": 150.0},
]

SHAP_TARGETS: list[tuple[str, str]] = [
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


def normalize_batch_no(val: Any) -> str | None:
    """Canonicalize Batch No across float/int/string representations."""
    if val is None or isinstance(val, bool):
        return None
    s = re.sub(r"\s+", " ", str(val)).strip()
    if not s or s.lower() in {"none", "nan", "nat", "null", "n/a", "na", "-", "--"}:
        return None
    m = BATCH_DIGITS_RE.match(s)
    if m:
        num = int(m.group(1))
        return str(num) if num > 0 else None
    return s.upper()


def _safe_float(val: Any, digits: int = 3) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if math.isnan(f) or math.isinf(f):
        return None
    return round(f, digits)


def _filter_sane_series(s: pd.Series, col: str) -> pd.Series:
    num = pd.to_numeric(s, errors="coerce").dropna()
    if col in TARGET_SANITY_BOUNDS:
        lo, hi = TARGET_SANITY_BOUNDS[col]
        return num[(num >= lo) & (num <= hi)]
    if col.startswith("stage_") or col in TOTAL_CYCLE_COLS or col == "rx_changeover_min":
        return num[(num >= 0.0) & (num <= 2880.0)]
    return num


def compute_causal_baseline(
    df: pd.DataFrame,
    idx_b: int,
    reactor_no: str,
    beads_type: str,
    col: str,
    actual_val: float | None,
    window: int,
    eps: float,
) -> dict[str, Any]:
    """Compute strictly causal trailing-window baseline stats for (reactor_no, beads_type)."""
    prior = df.iloc[:idx_b]
    same_rx_bt = prior[(prior["reactor_no"] == reactor_no) & (prior["beads_type"] == beads_type)]

    scope = f"Same Reactor & Grade (last {window} batches)"
    valid = _filter_sane_series(same_rx_bt.tail(window)[col], col) if col in prior.columns else pd.Series(dtype=float)

    if len(valid) < 5 and col in prior.columns:
        all_valid_rx_bt = _filter_sane_series(same_rx_bt[col], col)
        if len(all_valid_rx_bt) >= 5:
            valid = all_valid_rx_bt.tail(window)
            scope = f"Same Reactor & Grade (last {window} non-null)"
        else:
            same_bt = prior[prior["beads_type"] == beads_type]
            valid_bt = _filter_sane_series(same_bt[col], col)
            if len(valid_bt) > 0:
                valid = valid_bt.tail(window)
                scope = "Fallback: Same Grade All Reactors"
            elif len(all_valid_rx_bt) > 0:
                valid = all_valid_rx_bt
                scope = "Same Reactor & Grade (limited <5)"
            else:
                scope = "No Prior Baseline"

    n_base = int(len(valid))
    if n_base == 0:
        return {
            "baseline_scope": scope,
            "baseline_n": 0,
            "median": None,
            "p25": None,
            "p75": None,
            "p10": None,
            "p90": None,
            "iqr": None,
            "delta": None,
            "delta_pct": None,
            "robust_z": None,
        }

    arr = valid.to_numpy(dtype=np.float64)
    p10, p25, med, p75, p90 = [float(x) for x in np.percentile(arr, [10, 25, 50, 75, 90])]
    iqr = p75 - p25

    delta: float | None = None
    delta_pct: float | None = None
    robust_z: float | None = None
    if actual_val is not None:
        delta = actual_val - med
        if abs(med) > 1e-9:
            delta_pct = (delta / abs(med)) * 100.0
        scale = max(iqr / 1.349, eps)
        robust_z = delta / scale

    return {
        "baseline_scope": scope,
        "baseline_n": n_base,
        "median": med,
        "p25": p25,
        "p75": p75,
        "p10": p10,
        "p90": p90,
        "iqr": iqr,
        "delta": delta,
        "delta_pct": delta_pct,
        "robust_z": robust_z,
    }


def classify_stage_status(col: str, actual_val: float | None, stats: dict[str, Any]) -> str:
    if actual_val is None:
        return "MISSING"
    delta = stats["delta"]
    delta_pct = stats["delta_pct"]
    rz = stats["robust_z"]
    if delta is None:
        return "NO_BASELINE"

    if col in TOTAL_CYCLE_COLS:
        if delta >= 60.0:
            return "BOTTLENECK_SEVERE"
        if delta >= 30.0:
            return "ELEVATED"
        if delta <= -30.0:
            return "FASTER_THAN_NORM"
        return "NORMAL"

    pct_ok_hi = delta_pct is not None and delta_pct >= 25.0
    if delta >= 30.0 or (delta >= 20.0 and pct_ok_hi and rz is not None and rz >= 2.0):
        return "BOTTLENECK_SEVERE"
    if delta >= 15.0 and ((delta_pct is not None and delta_pct >= 15.0) or (rz is not None and rz >= 1.5)):
        return "ELEVATED"
    if delta <= -15.0 and ((delta_pct is not None and delta_pct <= -15.0) or (rz is not None and rz <= -1.5)):
        return "FASTER_THAN_NORM"
    return "NORMAL"


def classify_qc_status(
    col: str,
    actual_val: float | None,
    stats: dict[str, Any],
    spec: dict[str, Any] | None,
    min_phys_delta: float,
) -> str:
    if actual_val is None:
        return "QC_PENDING"

    if spec:
        smin = spec.get("min")
        smax = spec.get("max")
        if smin is not None and actual_val < float(smin):
            return "OUT_OF_SPEC_LOW"
        if smax is not None and actual_val > float(smax):
            return "OUT_OF_SPEC_HIGH"

        if smin is not None and smax is not None:
            width = max(float(smax) - float(smin), 1e-6)
            margin = 0.10 * width
            if (actual_val - float(smin)) <= margin:
                return "NEAR_SPEC_LOW"
            if (float(smax) - actual_val) <= margin:
                return "NEAR_SPEC_HIGH"
        elif smin is not None:
            near_tol = 2.0 if col == "qc_yield_422" else max(0.05 * abs(float(smin)), 1e-6)
            if (actual_val - float(smin)) <= near_tol:
                return "NEAR_SPEC_LOW"
        elif smax is not None:
            near_tol = 150.0 if col == "lot_rmtv_ppm_mean" else max(0.05 * abs(float(smax)), 1e-6)
            if (float(smax) - actual_val) <= near_tol:
                return "NEAR_SPEC_HIGH"

    delta = stats["delta"]
    rz = stats["robust_z"]
    if delta is not None and rz is not None and abs(rz) >= 2.0 and abs(delta) >= min_phys_delta:
        return "ANOMALY_HIGH" if delta > 0 else "ANOMALY_LOW"

    return "IN_SPEC_NORMAL" if spec else "NORMAL"


def infer_wax_regime(row: pd.Series) -> str:
    sasol = _safe_float(row.get("chem_8d_sasol_wax"), 3) or 0.0
    poly = _safe_float(row.get("chem_8d_polywax"), 3) or 0.0
    if sasol > 0 and poly == 0:
        return "Sasol_Wax"
    if poly > 0 and sasol == 0:
        return "Polywax"
    if sasol > 0 and poly > 0:
        return "Mixed_Wax"
    return "Unknown"


def format_original_feature_value(row: pd.Series, feat: str) -> Any:
    val = row.get(feat, None)
    if feat in ZERO_FILL_ADDITIVES:
        f = _safe_float(val, 3)
        return 0.0 if f is None else f
    if val is None or (isinstance(val, float) and (math.isnan(val) or math.isinf(val))):
        return "__MISSING__"
    if isinstance(val, (int, float, np.integer, np.floating)):
        return round(float(val), 4)
    return str(val)


def compute_shap_for_selected(
    selected_df: pd.DataFrame,
    controllable_set: set[str],
    context_set: set[str],
) -> tuple[dict[tuple[str, str], dict[str, Any]], list[dict[str, Any]]]:
    """Compute ensemble-averaged SHAP attributions across all 25 bootstrap LGBMs per target."""
    preds_map: dict[tuple[str, str], dict[str, Any]] = {}
    shap_rows: list[dict[str, Any]] = []

    for tcol, tlabel in SHAP_TARGETS:
        bundle_path = MODELS_DIR / f"{tcol}_bundle.joblib"
        if not bundle_path.exists():
            continue
        bundle = joblib.load(bundle_path)
        pre = bundle["preprocessor"]
        models = bundle["ensemble_models"]
        feature_names: list[str] = list(pre.feature_names)

        X_sel = pre.transform(selected_df)
        n_rows = len(selected_df)
        n_feats = len(feature_names)

        all_shap = np.zeros((len(models), n_rows, n_feats), dtype=np.float64)
        all_preds = np.zeros((len(models), n_rows), dtype=np.float64)
        base_vals = np.zeros(len(models), dtype=np.float64)

        for m_idx, model in enumerate(models):
            explainer = shap.TreeExplainer(model)
            sv = explainer.shap_values(X_sel)
            if isinstance(sv, list):
                sv = sv[0]
            all_shap[m_idx] = np.asarray(sv, dtype=np.float64)
            base_vals[m_idx] = float(np.asarray(explainer.expected_value).ravel()[0])
            all_preds[m_idx] = np.asarray(model.predict(X_sel), dtype=np.float64)

        mean_shap = all_shap.mean(axis=0)
        mean_base = float(base_vals.mean())
        mean_pred = all_preds.mean(axis=0)
        std_pred = all_preds.std(axis=0, ddof=1) if len(models) > 1 else np.zeros(n_rows)

        for r_i in range(n_rows):
            row = selected_df.iloc[r_i]
            bno = str(row["batch_no"])
            rx = str(row["reactor_no"])
            bt = str(row["beads_type"])

            raw_act = _safe_float(row.get(tcol), 4)
            if raw_act is not None and tcol in TARGET_SANITY_BOUNDS:
                lo, hi = TARGET_SANITY_BOUNDS[tcol]
                if not (lo <= raw_act <= hi):
                    raw_act = None

            p_mean = float(mean_pred[r_i])
            p_std = float(std_pred[r_i])
            residual = (raw_act - p_mean) if raw_act is not None else None

            sv_row = mean_shap[r_i]
            order = np.argsort(np.abs(sv_row))[::-1][:5]

            top5_list: list[dict[str, Any]] = []
            for rank, f_idx in enumerate(order, start=1):
                fname = feature_names[int(f_idx)]
                s_val = float(sv_row[int(f_idx)])
                role = (
                    "recipe_controllable"
                    if fname in controllable_set
                    else "context"
                    if fname in context_set
                    else "other"
                )
                orig_val = format_original_feature_value(row, fname)
                direction = "INCREASES" if s_val > 0 else "DECREASES" if s_val < 0 else "NEUTRAL"
                rec = {
                    "batch_no": bno,
                    "reactor_no": rx,
                    "beads_type": bt,
                    "target": tcol,
                    "target_label": tlabel,
                    "actual_value": raw_act,
                    "base_value": round(mean_base, 4),
                    "ens_pred_mean": round(p_mean, 4),
                    "ens_pred_std": round(p_std, 4),
                    "residual_actual_minus_pred": round(residual, 4) if residual is not None else None,
                    "shap_rank": rank,
                    "feature": fname,
                    "feature_role": role,
                    "batch_feature_value": orig_val,
                    "shap_impact": round(s_val, 4),
                    "abs_shap_impact": round(abs(s_val), 4),
                    "direction": direction,
                }
                shap_rows.append(rec)
                top5_list.append(
                    {
                        "rank": rank,
                        "feature": fname,
                        "role": role,
                        "shap_impact": round(s_val, 3),
                        "direction": direction,
                    }
                )

            preds_map[(bno, tcol)] = {
                "actual": raw_act,
                "base_value": round(mean_base, 3),
                "pred_mean": round(p_mean, 3),
                "pred_std": round(p_std, 3),
                "residual": round(residual, 3) if residual is not None else None,
                "top5": top5_list,
            }

    return preds_map, shap_rows


def _build_opt_guidance_map() -> dict[str, dict[str, Any]]:
    if not OPT_SUMMARY_PATH.exists():
        return {}
    data = json.loads(OPT_SUMMARY_PATH.read_text(encoding="utf-8"))
    out: dict[str, dict[str, Any]] = {}
    for rec in data.get("executive_summary", []):
        tier = rec.get("Tier", "")
        rx = rec.get("Reactor", "")
        if rx:
            out.setdefault(rx, {})[tier] = rec
    return out


def _summarize_trial_direction(changes_str: str) -> str:
    """Convert raw 'lever: a -> b' string into directional guidance without raw setpoints."""
    if not changes_str or "No change" in changes_str:
        return "maintain baseline recipe"
    parts = []
    for chunk in changes_str.split(";"):
        chunk = chunk.strip()
        if ":" not in chunk or "->" not in chunk:
            continue
        lever, vals = chunk.split(":", 1)
        left, right = vals.split("->", 1)
        try:
            v0, v1 = float(left.strip()), float(right.strip())
            arrow = "increase" if v1 > v0 else "decrease" if v1 < v0 else "adjust"
            parts.append(f"{arrow} {lever.strip()}")
        except ValueError:
            parts.append(f"adjust {lever.strip()}")
    return ", ".join(parts) if parts else "adjust trial levers"


def _write_formatted_sheet(
    wb: xlsxwriter.Workbook,
    sheet_name: str,
    df: pd.DataFrame,
    hdr_fmt: Any,
    status_cols: set[str],
    status_formats: dict[str, Any],
) -> None:
    ws = wb.add_worksheet(sheet_name[:31])
    ws.freeze_panes(1, 0)
    ws.write_row(0, 0, list(df.columns), hdr_fmt)

    col_idx_map = {c: i for i, c in enumerate(df.columns)}
    for r_idx, row in enumerate(df.itertuples(index=False), start=1):
        for c_idx, val in enumerate(row):
            cname = df.columns[c_idx]
            fmt = None
            if cname in status_cols and val is not None:
                fmt = status_formats.get(str(val))
            if val is None or (isinstance(val, float) and (math.isnan(val) or math.isinf(val))):
                ws.write_blank(r_idx, c_idx, None, fmt)
            elif isinstance(val, (bool, np.bool_)):
                ws.write_string(r_idx, c_idx, "YES" if val else "NO", fmt)
            elif isinstance(val, (int, np.integer)):
                ws.write_number(r_idx, c_idx, int(val), fmt)
            elif isinstance(val, (float, np.floating)):
                ws.write_number(r_idx, c_idx, round(float(val), 4), fmt)
            else:
                ws.write_string(r_idx, c_idx, str(val), fmt)

    for c_idx, col in enumerate(df.columns):
        sample_lens = [len(str(x)) for x in df[col].head(60)] if len(df) else [0]
        width = max(len(str(col)), *sample_lens)
        ws.set_column(c_idx, c_idx, min(max(width + 3, 12), 48))

    if len(df) > 0:
        ws.autofilter(0, 0, len(df), len(df.columns) - 1)


def run_report(
    n_latest: int = 5,
    batch_nos: list[str] | None = None,
    window: int = 30,
    output_xlsx: Path = DEFAULT_REPORT_XLSX,
) -> dict[str, Any]:
    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    grade_specs: dict[str, dict[str, dict[str, float]]] = cfg.get("targets", {}).get("grade_specs", {})
    controllable_set = set(cfg["features"]["recipe_controllable"])
    context_set = set(cfg["features"]["context"])

    pl_df = pl.read_parquet(MASTER_PATH)
    pdf = (
        pl_df.to_pandas()
        .sort_values(["batch_start_time", "batch_no"])
        .reset_index(drop=True)
    )
    pdf["batch_no_norm"] = pdf["batch_no"].map(normalize_batch_no)
    pdf["process_cycle_excl_holding_min"] = (
        pd.to_numeric(pdf["actual_cycle_min"], errors="coerce")
        - pd.to_numeric(pdf["stage_batch_holding_min"], errors="coerce").fillna(0.0)
    )

    if batch_nos:
        norm_targets = []
        missing_inputs = []
        for raw_b in batch_nos:
            nb = normalize_batch_no(raw_b)
            if nb is None:
                missing_inputs.append(raw_b)
            else:
                norm_targets.append(nb)
        matched_indices: list[int] = []
        for nb in norm_targets:
            hits = pdf.index[pdf["batch_no_norm"] == nb].tolist()
            if not hits:
                missing_inputs.append(nb)
            else:
                matched_indices.extend(hits)
        # Preserve chronological order & deduplicate
        selected_indices = sorted(set(matched_indices))
        if missing_inputs:
            print(f"[WARN] Batch No(s) not found in master_batches.parquet: {missing_inputs}")
        if not selected_indices:
            raise ValueError("None of the requested Batch No(s) exist in master_batches.parquet.")
        selection_mode = f"Explicit Batch No selection ({len(selected_indices)} matched)"
    else:
        n_take = max(1, min(n_latest, len(pdf)))
        selected_indices = list(range(len(pdf) - n_take, len(pdf)))
        selection_mode = f"Latest {n_take} chronological batches"

    selected_df = pdf.iloc[selected_indices].copy()

    # Precompute SHAP + ensemble predictions for all selected batches
    preds_map, shap_rows = compute_shap_for_selected(selected_df, controllable_set, context_set)
    opt_guidance = _build_opt_guidance_map()

    stage_rows: list[dict[str, Any]] = []
    qc_rows: list[dict[str, Any]] = []
    exec_rows: list[dict[str, Any]] = []
    context_action_rows: list[dict[str, Any]] = []
    digest_batches: list[dict[str, Any]] = []

    for idx_b in selected_indices:
        row = pdf.iloc[idx_b]
        bno = str(row["batch_no"])
        rx = str(row["reactor_no"])
        bt = str(row["beads_type"])
        start_ts = str(row["batch_start_time"])
        cool_mode = str(row["final_cooling_mode"]) if pd.notna(row.get("final_cooling_mode")) else "UNKNOWN"
        wax_reg = infer_wax_regime(row)

        # 1. Stage & Cycle Duration Comparisons
        batch_stage_records: list[dict[str, Any]] = []
        flagged_stages: list[dict[str, Any]] = []
        for col, label in CYCLE_AND_STAGE_COLS:
            act_val = _safe_float(row.get(col), 3)
            if act_val is not None and col in TARGET_SANITY_BOUNDS:
                lo, hi = TARGET_SANITY_BOUNDS[col]
                if not (lo <= act_val <= hi):
                    act_val = None
            stats = compute_causal_baseline(pdf, idx_b, rx, bt, col, act_val, window=window, eps=1.0)
            status = classify_stage_status(col, act_val, stats)
            rec = {
                "batch_no": bno,
                "reactor_no": rx,
                "beads_type": bt,
                "batch_start_time": start_ts,
                "metric_col": col,
                "stage_label": label,
                "actual_min": act_val,
                "baseline_scope": stats["baseline_scope"],
                "baseline_n": stats["baseline_n"],
                "median_30b_min": _safe_float(stats["median"], 2),
                "p25_30b_min": _safe_float(stats["p25"], 2),
                "p75_30b_min": _safe_float(stats["p75"], 2),
                "p90_30b_min": _safe_float(stats["p90"], 2),
                "delta_min": _safe_float(stats["delta"], 2),
                "delta_pct": _safe_float(stats["delta_pct"], 1),
                "robust_z": _safe_float(stats["robust_z"], 2),
                "status_flag": status,
            }
            stage_rows.append(rec)
            batch_stage_records.append(rec)
            if status in {"BOTTLENECK_SEVERE", "ELEVATED", "FASTER_THAN_NORM", "MISSING"}:
                flagged_stages.append(rec)

        indiv_stages = [
            r for r in batch_stage_records
            if r["metric_col"] not in TOTAL_CYCLE_COLS and r["delta_min"] is not None
        ]
        indiv_pos = sorted([r for r in indiv_stages if r["delta_min"] > 0], key=lambda r: r["delta_min"], reverse=True)
        top1_stage = indiv_pos[0] if len(indiv_pos) >= 1 else None
        top2_stage = indiv_pos[1] if len(indiv_pos) >= 2 else None

        # 2. QC Metrics Comparisons
        specs_for_bt = grade_specs.get(bt, {})
        flagged_qc: list[dict[str, Any]] = []
        n_qc_avail = 0
        n_qc_oos = 0
        n_qc_near = 0
        n_qc_anom = 0

        for qmeta in QC_SPECS_META:
            qcol = qmeta["col"]
            qlabel = qmeta["label"]
            act_q = _safe_float(row.get(qcol), 4)
            if act_q is not None and qcol in TARGET_SANITY_BOUNDS:
                lo, hi = TARGET_SANITY_BOUNDS[qcol]
                if not (lo <= act_q <= hi):
                    act_q = None
            stats = compute_causal_baseline(
                pdf, idx_b, rx, bt, qcol, act_q, window=window, eps=float(qmeta["eps"])
            )
            spec = specs_for_bt.get(qcol)
            status = classify_qc_status(qcol, act_q, stats, spec, float(qmeta["min_phys_delta"]))

            if act_q is not None:
                n_qc_avail += 1
            if status.startswith("OUT_OF_SPEC"):
                n_qc_oos += 1
            elif status.startswith("NEAR_SPEC"):
                n_qc_near += 1
            elif status.startswith("ANOMALY"):
                n_qc_anom += 1

            pred_info = preds_map.get((bno, qcol), {})
            qrec = {
                "batch_no": bno,
                "reactor_no": rx,
                "beads_type": bt,
                "batch_start_time": start_ts,
                "qc_metric": qcol,
                "qc_label": qlabel,
                "unit": qmeta["unit"],
                "actual_value": act_q,
                "baseline_scope": stats["baseline_scope"],
                "baseline_n": stats["baseline_n"],
                "median_30b": _safe_float(stats["median"], 4),
                "p25_30b": _safe_float(stats["p25"], 4),
                "p75_30b": _safe_float(stats["p75"], 4),
                "delta_vs_median": _safe_float(stats["delta"], 4),
                "delta_pct": _safe_float(stats["delta_pct"], 1),
                "robust_z": _safe_float(stats["robust_z"], 2),
                "spec_min": spec.get("min") if spec else None,
                "spec_max": spec.get("max") if spec else None,
                "qc_status": status,
                "ens_pred_mean": pred_info.get("pred_mean"),
                "ens_pred_std": pred_info.get("pred_std"),
                "residual_actual_minus_pred": pred_info.get("residual"),
            }
            qc_rows.append(qrec)
            if status != "IN_SPEC_NORMAL" and status != "NORMAL":
                flagged_qc.append(qrec)

        # 3. In-Batch Operational Context & Root-Cause Synthesis
        act_rec = next(r for r in batch_stage_records if r["metric_col"] == "actual_cycle_min")
        proc_rec = next(r for r in batch_stage_records if r["metric_col"] == "process_cycle_excl_holding_min")
        hold_rec = next(r for r in batch_stage_records if r["metric_col"] == "stage_batch_holding_min")

        proc_pred = preds_map.get((bno, "process_cycle_excl_holding_min"), {})
        act_pred = preds_map.get((bno, "actual_cycle_min"), {})
        proc_resid = proc_pred.get("residual")

        # Changeover & utility comparisons vs 30-batch Reactor×Grade baseline
        rx_chg_val = _safe_float(row.get("rx_changeover_min"), 2)
        rx_chg_stats = compute_causal_baseline(pdf, idx_b, rx, bt, "rx_changeover_min", rx_chg_val, window=window, eps=5.0)
        steam_min_val = _safe_float(row.get("steam_batch_pressure_min"), 3)
        steam_min_stats = compute_causal_baseline(pdf, idx_b, rx, bt, "steam_batch_pressure_min", steam_min_val, window=window, eps=0.2)
        cw_in_val = _safe_float(row.get("cw_batch_inlet_temp_mean_c"), 3)
        cw_in_stats = compute_causal_baseline(pdf, idx_b, rx, bt, "cw_batch_inlet_temp_mean_c", cw_in_val, window=window, eps=0.5)

        interv_triggered: list[str] = []
        for ic in ("interv_cc3", "interv_5t_1st_solid", "interv_5t_1st_liquid"):
            iv = _safe_float(row.get(ic), 3)
            if iv is not None and iv > 0:
                interv_triggered.append(ic)

        ops_flags: list[str] = []
        actions: list[str] = []

        if cool_mode == "Normal Pushing":
            ops_flags.append("Cooling mode: Normal Pushing (not Slurry Cooler)")
            actions.append("Route next batch via Slurry Cooler (saves cooling & WK-wait time)")

        hold_act = hold_rec["actual_min"] or 0.0
        hold_delta = hold_rec["delta_min"] or 0.0
        if hold_act >= 30.0 or hold_delta >= 20.0:
            ops_flags.append(f"Holding time elevated ({hold_delta:+.1f}m vs 30-batch median)")
            actions.append("Stagger reactor finish/push schedule & verify Washing Kettle availability before cooling end")

        if top1_stage is not None and top1_stage["status_flag"] in {"BOTTLENECK_SEVERE", "ELEVATED"}:
            st_col = top1_stage["metric_col"]
            ops_flags.append(
                f"Primary stage bottleneck: {top1_stage['stage_label']} ({top1_stage['delta_min']:+.1f}m, {top1_stage['delta_pct']:+.1f}%)"
            )
            if st_col == "stage_bead_growth_hardening_min":
                actions.append("Inspect bead-growth/hardening kinetics & mid-batch 5T/CC3 stability before boxup")
            elif st_col == "stage_final_cooling_min":
                actions.append("Check Slurry Cooler PHE fouling, cooling-water delta-T, and cooling line routing")
            elif st_col == "stage_heat_60_to_90_min":
                actions.append("Verify header steam pressure stability & initial charge temperature during 60->90°C ramp")
            elif st_col == "stage_push_to_wk_min":
                actions.append("Inspect reactor-to-WK transfer line/valve restriction & WK vent/level readiness")

        if proc_resid is not None and proc_resid >= 30.0:
            ops_flags.append(f"Unexplained positive process-cycle residual ({proc_resid:+.1f}m vs pre-batch LGBM)")
            actions.append("Audit in-batch/utility execution (SHAP pre-batch features do not explain excess duration)")

        if rx_chg_stats["delta"] is not None and rx_chg_stats["delta"] >= 30.0:
            ops_flags.append(f"Reactor changeover elevated ({rx_chg_stats['delta']:+.1f}m vs 30-batch median)")
            actions.append("Standardize reactor turn-around/cleaning checklist to trim changeover delay")

        if steam_min_stats["delta"] is not None and steam_min_stats["delta"] <= -0.5:
            ops_flags.append(f"In-batch min steam pressure drop ({steam_min_stats['delta']:+.2f} vs 30-batch median)")
            actions.append("Check boiler/header steam pressure before 1st and 3rd heating ramps")

        if cw_in_stats["delta"] is not None and cw_in_stats["delta"] >= 1.5:
            ops_flags.append(f"Cooling water inlet temp warmer ({cw_in_stats['delta']:+.2f}°C vs 30-batch median)")
            actions.append("Verify cooling tower fan/approach temp prior to final cooling")

        if interv_triggered:
            ops_flags.append(f"Mid-batch interventions triggered: {', '.join(interv_triggered)}")
            actions.append("Review suspension stability / pre-batch 5T & 4A dispersion to avoid mid-batch emergency dosing")

        if n_qc_oos > 0 or n_qc_near > 0:
            for qr in flagged_qc:
                if qr["qc_status"].startswith(("OUT_OF_SPEC", "NEAR_SPEC")):
                    ops_flags.append(f"QC {qr['qc_metric']} {qr['qc_status']} (delta {qr['delta_vs_median']:+.3f})")
                    if qr["qc_metric"] == "qc_mbs":
                        actions.append("Tune pre-batch stabilizer (chem_5t_1st_var) to center MBS inside spec")
                    elif qr["qc_metric"] == "qc_yield_422":
                        actions.append("Shift MBS toward grade center to lift Grade 422 sieve yield above spec floor")
                    elif qr["qc_metric"] == "lot_pentane_pct_mean":
                        actions.append("Audit pentane charge / post-boxup sealing & holding loss to maintain pentane within spec")
                    elif qr["qc_metric"] == "lot_density_gpl_mean":
                        actions.append("Verify pentane retention & steaming/pre-expansion density drift")
                    elif qr["qc_metric"] == "lot_rmtv_ppm_mean":
                        actions.append("Check polymerization conversion / 121.5°C hold & initiator balance to keep RMTV below ceiling")
        elif n_qc_avail < len(QC_SPECS_META):
            pending_cols = [q["qc_metric"] for q in flagged_qc if q["qc_status"] == "QC_PENDING"]
            ops_flags.append(f"Pending lab/post-lotting QC for: {', '.join(pending_cols)}")
            actions.append("Backfill pending Reactor/After-lotting QC results once testing completes and re-run report")

        # Append reactor-specific Stage 4 optimization guidance (Tier 1 / Tier 2)
        rx_opt = opt_guidance.get(rx, {})
        t1_rec = rx_opt.get("Tier1_Sasol_Tight")
        t2_rec = rx_opt.get("Tier2_BP_Wide")
        if bt == "BP" and wax_reg == "Sasol_Wax" and t1_rec:
            t1_dir = _summarize_trial_direction(t1_rec.get("Key_Lever_Changes", ""))
            actions.append(
                f"For {rx} BP (Sasol Wax), Stage 4 Tier-1 IN-ENVELOPE trial ({t1_dir}) projects "
                f"{t1_rec['Savings_Mean_min']:+.1f}m mean / {t1_rec['Savings_UCB80_min']:+.1f}m UCB80 savings "
                "(see outputs/reports/recommended_next_trials.xlsx)"
            )
        if not actions:
            actions.append("Batch ran within historical Reactor×Grade norms; maintain standard Sasol Wax + Slurry Cooler SOP")

        # Deduplicate actions preserving order
        seen_act: set[str] = set()
        dedup_actions = [a for a in actions if not (a in seen_act or seen_act.add(a))]

        top3_proc_shap = proc_pred.get("top5", [])[:3]
        top3_shap_str = "; ".join(
            f"{d['feature']} ({d['shap_impact']:+.1f}m)" for d in top3_proc_shap
        )

        qc_overall = (
            "OUT_OF_SPEC"
            if n_qc_oos > 0
            else "NEAR_SPEC"
            if n_qc_near > 0
            else "ANOMALY"
            if n_qc_anom > 0
            else "PENDING_PARTIAL"
            if n_qc_avail < len(QC_SPECS_META)
            else "ALL_IN_SPEC"
        )
        flagged_qc_str = "; ".join(
            f"{q['qc_metric']}={q['qc_status']}" for q in flagged_qc if q["qc_status"] != "QC_PENDING"
        )
        pending_qc_str = ", ".join(q["qc_metric"] for q in flagged_qc if q["qc_status"] == "QC_PENDING")

        exec_rows.append(
            {
                "batch_no": bno,
                "reactor_no": rx,
                "beads_type": bt,
                "batch_start_time": start_ts,
                "wax_regime": wax_reg,
                "final_cooling_mode": cool_mode,
                "actual_cycle_min": act_rec["actual_min"],
                "actual_cycle_30b_median": act_rec["median_30b_min"],
                "actual_cycle_delta_min": act_rec["delta_min"],
                "actual_cycle_status": act_rec["status_flag"],
                "proc_cycle_excl_hold_min": proc_rec["actual_min"],
                "proc_cycle_30b_median": proc_rec["median_30b_min"],
                "proc_cycle_delta_min": proc_rec["delta_min"],
                "proc_cycle_lgbm_pred_min": proc_pred.get("pred_mean"),
                "proc_cycle_residual_min": proc_resid,
                "holding_min": hold_rec["actual_min"],
                "holding_delta_min": hold_rec["delta_min"],
                "top1_bottleneck_stage": top1_stage["stage_label"] if top1_stage else "None",
                "top1_bottleneck_delta_min": top1_stage["delta_min"] if top1_stage else 0.0,
                "top2_bottleneck_stage": top2_stage["stage_label"] if top2_stage else "None",
                "top2_bottleneck_delta_min": top2_stage["delta_min"] if top2_stage else 0.0,
                "qc_avail_count": f"{n_qc_avail}/{len(QC_SPECS_META)}",
                "qc_overall_status": qc_overall,
                "flagged_qc_metrics": flagged_qc_str if flagged_qc_str else "None",
                "pending_qc_metrics": pending_qc_str if pending_qc_str else "None",
                "top3_proc_cycle_shap_drivers": top3_shap_str,
                "recommended_next_actions": " | ".join(dedup_actions),
            }
        )

        context_action_rows.append(
            {
                "batch_no": bno,
                "reactor_no": rx,
                "beads_type": bt,
                "final_cooling_mode": cool_mode,
                "wax_regime": wax_reg,
                "rx_changeover_min": rx_chg_val,
                "rx_changeover_delta_min": _safe_float(rx_chg_stats["delta"], 2),
                "steam_batch_pressure_min": steam_min_val,
                "steam_pressure_delta": _safe_float(steam_min_stats["delta"], 3),
                "cw_batch_inlet_temp_mean_c": cw_in_val,
                "cw_inlet_delta_c": _safe_float(cw_in_stats["delta"], 3),
                "interventions_triggered": ", ".join(interv_triggered) if interv_triggered else "None",
                "operational_flags": " | ".join(ops_flags) if ops_flags else "None",
                "tier1_opt_guidance": _summarize_trial_direction(t1_rec.get("Key_Lever_Changes", "")) if t1_rec else "N/A",
                "tier2_opt_guidance": _summarize_trial_direction(t2_rec.get("Key_Lever_Changes", "")) if t2_rec else "N/A",
                "prioritized_next_batch_actions": " | ".join(dedup_actions),
            }
        )

        # Privacy-safe digest record (deltas, flags, SHAP impacts only — NO raw rows/dosages/comments)
        stage_anoms_safe = [
            {
                "metric": r["metric_col"],
                "label": r["stage_label"],
                "status": r["status_flag"],
                "delta_min": r["delta_min"],
                "delta_pct": r["delta_pct"],
                "robust_z": r["robust_z"],
                "baseline_scope": r["baseline_scope"],
                "baseline_n": r["baseline_n"],
            }
            for r in flagged_stages
            if r["status_flag"] != "MISSING"
        ]
        qc_flags_safe = [
            {
                "metric": q["qc_metric"],
                "status": q["qc_status"],
                "delta_vs_median": q["delta_vs_median"],
                "delta_pct": q["delta_pct"],
                "robust_z": q["robust_z"],
                "residual_vs_lgbm": q["residual_actual_minus_pred"],
                "baseline_scope": q["baseline_scope"],
                "baseline_n": q["baseline_n"],
            }
            for q in flagged_qc
        ]
        shap_safe = {}
        for tcol, _ in SHAP_TARGETS:
            pinfo = preds_map.get((bno, tcol))
            if pinfo:
                shap_safe[tcol] = {
                    "residual_actual_minus_pred": pinfo["residual"],
                    "ens_pred_std": pinfo["pred_std"],
                    "top_drivers": pinfo["top5"][:3],
                }

        digest_batches.append(
            {
                "batch_no": bno,
                "reactor_no": rx,
                "beads_type": bt,
                "batch_start_time": start_ts,
                "wax_regime": wax_reg,
                "final_cooling_mode": cool_mode,
                "actual_cycle_delta_min": act_rec["delta_min"],
                "actual_cycle_delta_pct": act_rec["delta_pct"],
                "actual_cycle_status": act_rec["status_flag"],
                "proc_cycle_delta_min": proc_rec["delta_min"],
                "proc_cycle_residual_min": proc_resid,
                "top_bottleneck_stages": [
                    {
                        "stage": s["stage_label"],
                        "metric": s["metric_col"],
                        "delta_min": s["delta_min"],
                        "delta_pct": s["delta_pct"],
                        "status": s["status_flag"],
                    }
                    for s in indiv_pos[:2]
                ],
                "flagged_stages": stage_anoms_safe,
                "qc_overall_status": qc_overall,
                "qc_avail_count": f"{n_qc_avail}/{len(QC_SPECS_META)}",
                "qc_flags": qc_flags_safe,
                "shap_summary": shap_safe,
                "operational_flags": ops_flags,
                "recommended_actions": dedup_actions,
            }
        )

    # Write 5-sheet Excel workbook
    output_xlsx.parent.mkdir(parents=True, exist_ok=True)
    wb = xlsxwriter.Workbook(str(output_xlsx))
    hdr_fmt = wb.add_format({"bold": True, "bg_color": "#1F4E78", "font_color": "#FFFFFF", "border": 1})
    fmt_red = wb.add_format({"bg_color": "#FED7D7", "font_color": "#9B2C2C", "bold": True})
    fmt_amber = wb.add_format({"bg_color": "#FEFCBF", "font_color": "#975A16", "bold": True})
    fmt_green = wb.add_format({"bg_color": "#C6F6D5", "font_color": "#22543D"})
    fmt_gray = wb.add_format({"bg_color": "#EDF2F7", "font_color": "#4A5568"})

    status_formats = {
        "BOTTLENECK_SEVERE": fmt_red,
        "OUT_OF_SPEC_LOW": fmt_red,
        "OUT_OF_SPEC_HIGH": fmt_red,
        "OUT_OF_SPEC": fmt_red,
        "ELEVATED": fmt_amber,
        "NEAR_SPEC_LOW": fmt_amber,
        "NEAR_SPEC_HIGH": fmt_amber,
        "NEAR_SPEC": fmt_amber,
        "ANOMALY_HIGH": fmt_amber,
        "ANOMALY_LOW": fmt_amber,
        "ANOMALY": fmt_amber,
        "IN_SPEC_NORMAL": fmt_green,
        "NORMAL": fmt_green,
        "FASTER_THAN_NORM": fmt_green,
        "ALL_IN_SPEC": fmt_green,
        "MISSING": fmt_gray,
        "QC_PENDING": fmt_gray,
        "PENDING_PARTIAL": fmt_gray,
        "NO_BASELINE": fmt_gray,
    }

    _write_formatted_sheet(
        wb,
        "Executive_Summary",
        pd.DataFrame(exec_rows),
        hdr_fmt,
        {"actual_cycle_status", "qc_overall_status"},
        status_formats,
    )
    _write_formatted_sheet(
        wb,
        "Stage_Duration_Comparison",
        pd.DataFrame(stage_rows),
        hdr_fmt,
        {"status_flag"},
        status_formats,
    )
    _write_formatted_sheet(
        wb,
        "QC_Metrics_Comparison",
        pd.DataFrame(qc_rows),
        hdr_fmt,
        {"qc_status"},
        status_formats,
    )
    _write_formatted_sheet(
        wb,
        "Per_Batch_SHAP_Drivers",
        pd.DataFrame(shap_rows),
        hdr_fmt,
        set(),
        status_formats,
    )
    _write_formatted_sheet(
        wb,
        "InBatch_Context_And_Actions",
        pd.DataFrame(context_action_rows),
        hdr_fmt,
        set(),
        status_formats,
    )
    wb.close()

    digest = {
        "scope": {
            "selection_mode": selection_mode,
            "n_batches": len(digest_batches),
            "window": window,
            "reactors": sorted({b["reactor_no"] for b in digest_batches}),
            "beads_types": sorted({b["beads_type"] for b in digest_batches}),
            "report_xlsx": str(output_xlsx),
        },
        "batches": digest_batches,
    }
    SUMMARY_JSON.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_JSON.write_text(json.dumps(digest, indent=2) + "\n", encoding="utf-8")

    # Print strictly privacy-safe executive digest (deltas, flags, SHAP names/impacts, actions — NO raw values)
    print(f"Latest-batch analysis complete ({selection_mode}, baseline window={window} prior same-Reactor×Grade batches)")
    print(f"Report written -> {output_xlsx}")
    print(f"Safe digest    -> {SUMMARY_JSON}\n")
    for b in digest_batches:
        cyc_d = f"{b['actual_cycle_delta_min']:+.1f}m" if b["actual_cycle_delta_min"] is not None else "N/A"
        proc_d = f"{b['proc_cycle_delta_min']:+.1f}m" if b["proc_cycle_delta_min"] is not None else "N/A"
        res_s = f"{b['proc_cycle_residual_min']:+.1f}m" if b["proc_cycle_residual_min"] is not None else "N/A"
        print(
            f"[Batch {b['batch_no']} | {b['reactor_no']} | {b['beads_type']} | {b['wax_regime']} | {b['final_cooling_mode']}] "
            f"TotalCycle delta={cyc_d} ({b['actual_cycle_status']}), ProcCycle delta={proc_d}, LGBM resid={res_s} | "
            f"QC={b['qc_overall_status']} ({b['qc_avail_count']} avail)"
        )
        if b["top_bottleneck_stages"]:
            b_str = "; ".join(
                f"{s['stage']} ({s['delta_min']:+.1f}m, {s['status']})" for s in b["top_bottleneck_stages"]
            )
            print(f"  Bottlenecks: {b_str}")
        non_pend_qc = [q for q in b["qc_flags"] if q["status"] != "QC_PENDING"]
        pend_qc = [q["metric"] for q in b["qc_flags"] if q["status"] == "QC_PENDING"]
        if non_pend_qc:
            q_str = "; ".join(
                f"{q['metric']}={q['status']} (delta={q['delta_vs_median']:+.3f}, z={q['robust_z']:+.2f})"
                if q["delta_vs_median"] is not None and q["robust_z"] is not None
                else f"{q['metric']}={q['status']}"
                for q in non_pend_qc
            )
            print(f"  QC flags   : {q_str}")
        if pend_qc:
            print(f"  QC pending : {', '.join(pend_qc)}")
        proc_shap = b["shap_summary"].get("process_cycle_excl_holding_min", {}).get("top_drivers", [])
        if proc_shap:
            sh_str = "; ".join(f"{d['feature']} [{d['role']}]: {d['shap_impact']:+.2f}m" for d in proc_shap)
            print(f"  Proc SHAP  : {sh_str}")
        print(f"  Actions    : {' | '.join(b['recommended_actions'][:3])}")

    return digest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare latest N batches (or specific Batch No(s)) against causal 30-batch Reactor×Grade medians with SHAP attribution."
    )
    parser.add_argument("--n-latest", type=int, default=5, help="Number of latest chronological batches to analyze (default: 5)")
    parser.add_argument("--batch", "--batch-no", dest="batch_nos", nargs="+", default=None, help="Specific Batch No(s) to analyze (overrides --n-latest)")
    parser.add_argument("--window", type=int, default=30, help="Causal prior batch window per Reactor & Beads Type (default: 30)")
    parser.add_argument("--output", type=Path, default=DEFAULT_REPORT_XLSX, help="Output Excel workbook path")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_report(
        n_latest=args.n_latest,
        batch_nos=args.batch_nos,
        window=args.window,
        output_xlsx=args.output,
    )
