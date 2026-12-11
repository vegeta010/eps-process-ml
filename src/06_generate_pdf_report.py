"""Generate a formatted, publication-grade multi-page A4 PDF report.

Combines plant-wide trends, leak-free LightGBM/SHAP evaluation, safety-constrained
setpoint optimization, and the latest 5-batch root-cause comparison (with 2 fresh
latest-batch diagnostic charts) into a self-contained HTML document rendered via
headless Google Chrome.

Outputs:
  - outputs/charts/10_latest_batches_stage_deltas.png
  - outputs/charts/11_latest_batches_qc_and_shap.png
  - outputs/reports/eps_latest_batch_report_varun_arya.pdf
"""

from __future__ import annotations

import argparse
import base64
import datetime as dt
import html
import json
import math
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CHARTS_DIR = Path("outputs/charts")
LATEST_XLSX = Path("outputs/reports/latest_batch_analysis.xlsx")
QUALITY_JSON = Path("data/quality_summary.json")
TRENDS_JSON = Path("data/trends_summary.json")
MODELING_JSON = Path("data/modeling_summary.json")
OPT_JSON = Path("data/optimization_summary.json")
LATEST_JSON = Path("data/latest_batch_summary.json")

DEFAULT_OUTPUT_PDF = Path("outputs/reports/eps_latest_batch_report_varun_arya.pdf")

CHART_10 = CHARTS_DIR / "10_latest_batches_stage_deltas.png"
CHART_11 = CHARTS_DIR / "11_latest_batches_qc_and_shap.png"


def _fmt_num(val: Any, digits: int = 1, signed: bool = False, suffix: str = "") -> str:
    if val is None:
        return "—"
    try:
        f = float(val)
    except (TypeError, ValueError):
        return html.escape(str(val))
    if math.isnan(f) or math.isinf(f):
        return "—"
    fmt = f"{{:{'+' if signed else ''}.{digits}f}}"
    return fmt.format(f) + suffix


def _badge_class(status: str) -> str:
    s = str(status).upper()
    if any(k in s for k in ("OUT_OF_SPEC", "BOTTLENECK_SEVERE")):
        return "badge-red"
    if any(k in s for k in ("NEAR_SPEC", "ELEVATED", "ANOMALY")):
        return "badge-amber"
    if any(k in s for k in ("IN_SPEC", "NORMAL", "FASTER_THAN_NORM", "ALL_IN_SPEC", "YES")):
        return "badge-green"
    return "badge-gray"


def _badge(status: Any) -> str:
    txt = str(status) if status is not None else "—"
    return f'<span class="badge {_badge_class(txt)}">{html.escape(txt)}</span>'


def _img_data_uri(path: Path) -> str:
    raw = path.read_bytes()
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:image/png;base64,{b64}"


def generate_latest_batch_charts(
    stage_df: pd.DataFrame,
    qc_df: pd.DataFrame,
    latest_digest: dict[str, Any],
) -> None:
    """Create Charts 10 and 11 summarizing latest-batch stage deltas, QC, and SHAP vs residual."""
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    batches = latest_digest.get("batches", [])
    batch_labels = [f"B{b['batch_no']} ({b['reactor_no']})" for b in batches]
    batch_nos = [str(b["batch_no"]) for b in batches]

    # --- Chart 10: Stage Duration Deltas vs 30-Batch Reactor x Grade Median ---
    focus_stages = [
        ("stage_bead_growth_hardening_min", "Bead Growth & Hardening"),
        ("stage_final_cooling_min", "Final Cooling (Active)"),
        ("stage_batch_holding_min", "Batch Holding Time"),
        ("stage_heat_60_to_90_min", "Heating 60->90°C"),
        ("stage_push_to_wk_min", "Push to Washing Kettle"),
        ("process_cycle_excl_holding_min", "Process Cycle (Excl. Hold)"),
    ]
    stage_df = stage_df.copy()
    stage_df["batch_no_str"] = stage_df["batch_no"].astype(str)

    fig, ax = plt.subplots(figsize=(11.5, 4.6))
    y_pos = np.arange(len(focus_stages))
    n_b = max(len(batch_nos), 1)
    bar_h = 0.78 / n_b
    palette = ["#2B6CB0", "#38A169", "#805AD5", "#DD6B20", "#C53030"]

    for b_idx, bno in enumerate(batch_nos):
        deltas = []
        for scol, _ in focus_stages:
            sub = stage_df[(stage_df["batch_no_str"] == bno) & (stage_df["metric_col"] == scol)]
            val = float(sub["delta_min"].iloc[0]) if len(sub) and pd.notna(sub["delta_min"].iloc[0]) else 0.0
            deltas.append(val)
        offset = (b_idx - (n_b - 1) / 2.0) * bar_h
        bars = ax.barh(
            y_pos + offset,
            deltas,
            height=bar_h * 0.9,
            color=palette[b_idx % len(palette)],
            alpha=0.88,
            label=batch_labels[b_idx],
        )
        for bar, dv in zip(bars, deltas):
            if abs(dv) >= 8.0:
                x_txt = dv + (1.5 if dv >= 0 else -1.5)
                ha = "left" if dv >= 0 else "right"
                ax.text(x_txt, bar.get_y() + bar.get_height() / 2.0, f"{dv:+.0f}m", va="center", ha=ha, fontsize=7.5)

    ax.axvline(0.0, color="#1A202C", lw=1.1)
    ax.axvline(30.0, color="#C53030", ls="--", lw=0.9, alpha=0.6, label="+30m Severe Stage Threshold")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([lbl for _, lbl in focus_stages], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Duration Delta vs. Causal 30-Batch Reactor × Grade Median (min)", fontsize=9)
    ax.set_title("Latest 5 Batches: Stage Duration Deviations vs. Same-Reactor/Grade Peer Baseline", fontsize=10.5, fontweight="bold")
    ax.grid(axis="x", linestyle=":", alpha=0.55)
    ax.legend(loc="lower right", fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(CHART_10, dpi=160, bbox_inches="tight")
    plt.close(fig)

    # --- Chart 11: Two-Panel QC Normalized Deviation & Pre-Batch SHAP vs Residual ---
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))

    # Left Panel: QC Robust-Z across available batches
    qc_df = qc_df.copy()
    qc_df["batch_no_str"] = qc_df["batch_no"].astype(str)
    qc_metrics = [
        ("qc_mbs", "MBS (mm)"),
        ("qc_yield_422", "Yield 422 (%)"),
        ("lot_pentane_pct_mean", "Pentane (%)"),
        ("lot_density_gpl_mean", "Density (g/L)"),
        ("lot_rmtv_ppm_mean", "RMTV (ppm)"),
    ]
    avail_batches = [b for b in batches if b.get("qc_avail_count", "0/5") != "0/5"]
    pending_batches = [b for b in batches if b.get("qc_avail_count", "0/5") == "0/5"]

    x_q = np.arange(len(qc_metrics))
    if avail_batches:
        w_q = 0.72 / len(avail_batches)
        q_colors = ["#DD6B20", "#C53030", "#2B6CB0", "#38A169", "#805AD5"]
        for i, b in enumerate(avail_batches):
            bno = str(b["batch_no"])
            z_vals = []
            statuses = []
            for qcol, _ in qc_metrics:
                sub = qc_df[(qc_df["batch_no_str"] == bno) & (qc_df["qc_metric"] == qcol)]
                zv = float(sub["robust_z"].iloc[0]) if len(sub) and pd.notna(sub["robust_z"].iloc[0]) else 0.0
                st = str(sub["qc_status"].iloc[0]) if len(sub) else ""
                z_vals.append(zv)
                statuses.append(st)
            off = (i - (len(avail_batches) - 1) / 2.0) * w_q
            bars = axes[0].bar(
                x_q + off,
                z_vals,
                width=w_q * 0.9,
                color=q_colors[i % len(q_colors)],
                alpha=0.88,
                label=f"B{bno} ({b['reactor_no']})",
            )
            for bar, zv, st in zip(bars, z_vals, statuses):
                if "NEAR_SPEC" in st or "OUT_OF_SPEC" in st:
                    tag = "NEAR" if "NEAR_SPEC" in st else "OOS"
                    y_t = zv + (0.12 if zv >= 0 else -0.18)
                    axes[0].text(bar.get_x() + bar.get_width() / 2.0, y_t, tag, ha="center", va="center", fontsize=6.8, fontweight="bold", color="#9B2C2C")

    axes[0].axhline(0.0, color="#1A202C", lw=1.0)
    axes[0].axhline(2.0, color="#C53030", ls="--", lw=0.8, alpha=0.6)
    axes[0].axhline(-2.0, color="#C53030", ls="--", lw=0.8, alpha=0.6)
    axes[0].set_xticks(x_q)
    axes[0].set_xticklabels([lbl for _, lbl in qc_metrics], fontsize=8.2, rotation=12)
    axes[0].set_ylabel("Robust Z-Score vs. 30-Batch Median", fontsize=8.8)
    axes[0].set_title("QC Metrics Deviation & Spec Proximity (Available QC)", fontsize=10, fontweight="bold")
    axes[0].grid(axis="y", linestyle=":", alpha=0.55)
    if pending_batches:
        pend_txt = "QC Pending (0/5): " + ", ".join(f"B{b['batch_no']} ({b['reactor_no']})" for b in pending_batches)
        axes[0].text(0.02, 0.03, pend_txt, transform=axes[0].transAxes, fontsize=7.5, bbox=dict(boxstyle="round,pad=0.3", facecolor="#EDF2F7", edgecolor="#CBD5E0"))
    axes[0].legend(loc="upper left", fontsize=7.8)

    # Right Panel: Pre-Batch SHAP Net Sum vs. In-Batch Unexplained Residual
    y_r = np.arange(len(batches))
    h_r = 0.28
    proc_resids = []
    bead_resids = []
    proc_shap_nets = []
    for b in batches:
        sm = b.get("shap_summary", {})
        pr = sm.get("process_cycle_excl_holding_min", {}).get("residual_actual_minus_pred")
        br = sm.get("stage_bead_growth_hardening_min", {}).get("residual_actual_minus_pred")
        top_p = sm.get("process_cycle_excl_holding_min", {}).get("top_drivers", [])
        net_s = sum(float(d.get("shap_impact", 0.0)) for d in top_p)
        proc_resids.append(float(pr) if pr is not None else 0.0)
        bead_resids.append(float(br) if br is not None else 0.0)
        proc_shap_nets.append(net_s)

    axes[1].barh(y_r - h_r, proc_shap_nets, height=h_r * 0.9, color="#2B6CB0", alpha=0.88, label="Proc Cycle Top-3 Pre-Batch SHAP (min)")
    axes[1].barh(y_r, proc_resids, height=h_r * 0.9, color="#DD6B20", alpha=0.88, label="Proc Cycle Unexplained Residual (min)")
    axes[1].barh(y_r + h_r, bead_resids, height=h_r * 0.9, color="#C53030", alpha=0.88, label="Bead Growth Unexplained Residual (min)")
    for idx in range(len(batches)):
        for offset, val in [(-h_r, proc_shap_nets[idx]), (0.0, proc_resids[idx]), (h_r, bead_resids[idx])]:
            if abs(val) >= 5.0:
                x_t = val + (1.5 if val >= 0 else -1.5)
                ha = "left" if val >= 0 else "right"
                axes[1].text(x_t, idx + offset, f"{val:+.0f}m", va="center", ha=ha, fontsize=7.2)

    axes[1].axvline(0.0, color="#1A202C", lw=1.0)
    axes[1].set_yticks(y_r)
    axes[1].set_yticklabels(batch_labels, fontsize=8.5)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Minutes (SHAP Attribution or Actual − Predicted)", fontsize=8.8)
    axes[1].set_title("Pre-Batch SHAP Drivers vs. Unexplained In-Batch Residuals", fontsize=10, fontweight="bold")
    axes[1].grid(axis="x", linestyle=":", alpha=0.55)
    axes[1].legend(loc="lower right", fontsize=7.5)

    fig.tight_layout()
    fig.savefig(CHART_11, dpi=160, bbox_inches="tight")
    plt.close(fig)


def build_html_report(
    author: str,
    quality: dict[str, Any],
    trends: dict[str, Any],
    modeling: dict[str, Any],
    opt: dict[str, Any],
    latest_digest: dict[str, Any],
    exec_df: pd.DataFrame,
    qc_df: pd.DataFrame,
) -> str:
    """Build self-contained HTML+CSS for headless Chrome A4 PDF rendering."""
    author_esc = html.escape(author)
    gen_date = dt.datetime.now().strftime("%Y-%m-%d %H:%M")

    ov = quality.get("overview", {})
    cyc_ov = trends.get("cycle_overview", {})
    n_total = ov.get("master_batches", 452)
    date_min = str(ov.get("date_min", ""))[:10]
    date_max = str(ov.get("date_max", ""))[:10]
    rx_counts = ", ".join(f"{k}: {v}" for k, v in ov.get("reactor_counts", {}).items())
    bt_counts = ", ".join(f"{k}: {v}" for k, v in ov.get("beads_type_counts", {}).items())

    batches = latest_digest.get("batches", [])
    b_nos_str = ", ".join(str(b["batch_no"]) for b in batches)
    bottlenecks = trends.get("top_bottlenecks_by_variance", [])
    hold_var = bottlenecks[0]["share_of_variance_pct"] if len(bottlenecks) > 0 else 0.0
    cool_var = bottlenecks[1]["share_of_variance_pct"] if len(bottlenecks) > 1 else 0.0

    # --- Executive Summary Table (Page 2) ---
    exec_rows_html = []
    for _, r in exec_df.iterrows():
        exec_rows_html.append(
            "<tr>"
            f"<td><strong>{html.escape(str(r['batch_no']))}</strong></td>"
            f"<td>{html.escape(str(r['reactor_no']))}</td>"
            f"<td>{html.escape(str(r['beads_type']))}</td>"
            f"<td>{html.escape(str(r['final_cooling_mode']))}</td>"
            f"<td class='num'>{_fmt_num(r['actual_cycle_min'], 0)}</td>"
            f"<td class='num'>{_fmt_num(r['actual_cycle_30b_median'], 0)}</td>"
            f"<td class='num'>{_fmt_num(r['actual_cycle_delta_min'], 1, signed=True)}</td>"
            f"<td>{_badge(r['actual_cycle_status'])}</td>"
            f"<td class='num'>{_fmt_num(r['proc_cycle_delta_min'], 1, signed=True)}</td>"
            f"<td class='num'>{_fmt_num(r['proc_cycle_residual_min'], 1, signed=True)}</td>"
            f"<td>{html.escape(str(r['top1_bottleneck_stage']))} ({_fmt_num(r['top1_bottleneck_delta_min'], 1, signed=True)}m)</td>"
            f"<td>{_badge(r['qc_overall_status'])} ({html.escape(str(r['qc_avail_count']))})</td>"
            "</tr>"
        )

    # --- QC Table (Page 3) ---
    qc_rows_html = []
    for _, r in qc_df.iterrows():
        spec_str = "—"
        has_min = pd.notna(r["spec_min"])
        has_max = pd.notna(r["spec_max"])
        if has_min and has_max:
            spec_str = f"[{_fmt_num(r['spec_min'], 2)}, {_fmt_num(r['spec_max'], 2)}]"
        elif has_min:
            spec_str = f"&ge; {_fmt_num(r['spec_min'], 1)}"
        elif has_max:
            spec_str = f"&le; {_fmt_num(r['spec_max'], 0)}"
        qc_rows_html.append(
            "<tr>"
            f"<td><strong>{html.escape(str(r['batch_no']))}</strong> ({html.escape(str(r['reactor_no']))})</td>"
            f"<td>{html.escape(str(r['qc_label']))}</td>"
            f"<td class='num'>{_fmt_num(r['actual_value'], 3)}</td>"
            f"<td class='num'>{_fmt_num(r['median_30b'], 3)}</td>"
            f"<td class='num'>{_fmt_num(r['delta_vs_median'], 3, signed=True)}</td>"
            f"<td class='num'>{_fmt_num(r['robust_z'], 2, signed=True)}</td>"
            f"<td class='num'>{spec_str}</td>"
            f"<td>{_badge(r['qc_status'])}</td>"
            f"<td class='num'>{_fmt_num(r['residual_actual_minus_pred'], 3, signed=True)}</td>"
            "</tr>"
        )

    # --- Per-Batch SHAP Summary Table (Page 3) ---
    shap_summary_rows = []
    for b in batches:
        sm = b.get("shap_summary", {})
        proc_info = sm.get("process_cycle_excl_holding_min", {})
        bead_info = sm.get("stage_bead_growth_hardening_min", {})
        top_p = "; ".join(f"{d['feature']} ({d['shap_impact']:+.1f}m)" for d in proc_info.get("top_drivers", []))
        top_b = "; ".join(f"{d['feature']} ({d['shap_impact']:+.1f}m)" for d in bead_info.get("top_drivers", []))
        shap_summary_rows.append(
            "<tr>"
            f"<td><strong>{html.escape(str(b['batch_no']))}</strong> ({html.escape(str(b['reactor_no']))})</td>"
            f"<td class='num'>{_fmt_num(proc_info.get('residual_actual_minus_pred'), 1, signed=True)}m</td>"
            f"<td>{html.escape(top_p)}</td>"
            f"<td class='num'>{_fmt_num(bead_info.get('residual_actual_minus_pred'), 1, signed=True)}m</td>"
            f"<td>{html.escape(top_b)}</td>"
            "</tr>"
        )

    # --- Plant-Wide Stage Bottlenecks Table (Page 4) ---
    bn_rows_html = []
    for item in bottlenecks[:7]:
        bn_rows_html.append(
            "<tr>"
            f"<td><strong>{html.escape(str(item['stage']))}</strong></td>"
            f"<td class='num'>{_fmt_num(item['mean_min'], 1)}</td>"
            f"<td class='num'>{_fmt_num(item['std_min'], 1)}</td>"
            f"<td class='num'>{_fmt_num(item['p10_min'], 0)} – {_fmt_num(item['p90_min'], 0)}</td>"
            f"<td class='num'>{_fmt_num(item['share_of_cycle_pct'], 1)}%</td>"
            f"<td class='num'><strong>{_fmt_num(item['share_of_variance_pct'], 1)}%</strong></td>"
            "</tr>"
        )

    # --- Model Comparison Table (Page 5) ---
    model_targets_order = [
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
    mod_targets = modeling.get("targets", {})
    mod_rows_html = []
    for tcol in model_targets_order:
        tinfo = mod_targets.get(tcol)
        if not tinfo:
            continue
        ms = tinfo.get("models", {})
        top_drv = ", ".join(d["feature"] for d in tinfo.get("top_5_shap_drivers", [])[:3])
        mod_rows_html.append(
            "<tr>"
            f"<td><strong>{html.escape(str(tinfo['label']))}</strong></td>"
            f"<td class='num'>{tinfo['n_clean']}</td>"
            f"<td class='num'>{_fmt_num(ms.get('Naive_Rolling', {}).get('holdout_mae'), 3)}</td>"
            f"<td class='num'>{_fmt_num(ms.get('Ridge', {}).get('holdout_mae'), 3)}</td>"
            f"<td class='num'><strong>{_fmt_num(ms.get('LightGBM', {}).get('holdout_mae'), 3)}</strong></td>"
            f"<td class='num'>{_fmt_num(ms.get('LightGBM', {}).get('holdout_r2'), 2)}</td>"
            f"<td class='num'>{_fmt_num(ms.get('XGBoost', {}).get('holdout_mae'), 3)}</td>"
            f"<td>{html.escape(top_drv)}</td>"
            "</tr>"
        )

    # --- Optimization Summary Table (Page 6) ---
    opt_rows_html = []
    for rec in opt.get("executive_summary", []):
        opt_rows_html.append(
            "<tr>"
            f"<td><strong>{html.escape(str(rec['Tier']))}</strong></td>"
            f"<td>{html.escape(str(rec['Reactor']))}</td>"
            f"<td class='num'>{_fmt_num(rec['Baseline_ProcCycle_Mean_min'], 1)}</td>"
            f"<td class='num'>{_fmt_num(rec['Trial1_ProcCycle_Mean_min'], 1)}</td>"
            f"<td class='num'><strong>{_fmt_num(rec['Savings_Mean_min'], 1, signed=True)}m</strong></td>"
            f"<td class='num'>{_fmt_num(rec['Savings_UCB80_min'], 1, signed=True)}m</td>"
            f"<td class='num'>{_fmt_num(rec['Trial1_MBS_mm'], 2)}</td>"
            f"<td class='num'>{_fmt_num(rec['Trial1_Yield422_pct'], 1)}%</td>"
            f"<td class='num'>{_fmt_num(rec['Trial1_Pentane_pct'], 2)}%</td>"
            f"<td class='num'>{_fmt_num(rec['Trial1_RMTV_ppm'], 0)}</td>"
            f"<td>{_badge(rec['OOD_Status'])}</td>"
            f"<td>{html.escape(str(rec['Key_Lever_Changes']))}</td>"
            "</tr>"
        )

    # --- Per-Batch Actions List (Page 6) ---
    action_cards_html = []
    for b in batches:
        acts_li = "".join(f"<li>{html.escape(str(a))}</li>" for a in b.get("recommended_actions", []))
        flags_str = "; ".join(b.get("operational_flags", [])) or "None"
        action_cards_html.append(
            f"<div class='action-item'>"
            f"<div class='action-hdr'>Batch {html.escape(str(b['batch_no']))} ({html.escape(str(b['reactor_no']))} · {html.escape(str(b['beads_type']))} · {html.escape(str(b['final_cooling_mode']))})</div>"
            f"<div class='action-flags'><strong>Flags:</strong> {html.escape(flags_str)}</div>"
            f"<ul>{acts_li}</ul>"
            f"</div>"
        )

    # Embed PNGs
    img_10 = _img_data_uri(CHART_10)
    img_11 = _img_data_uri(CHART_11)
    img_01 = _img_data_uri(CHARTS_DIR / "01_stage_bottlenecks.png")
    img_02 = _img_data_uri(CHARTS_DIR / "02_rolling_drift_cycle_by_reactor.png")
    img_04 = _img_data_uri(CHARTS_DIR / "04_rolling_drift_qc_kpis.png")
    img_06 = _img_data_uri(CHARTS_DIR / "06_optimization_pareto_and_savings.png")
    img_shap_proc = _img_data_uri(CHARTS_DIR / "shap_beeswarm_process_cycle_excl_holding_min.png")
    img_shap_bead = _img_data_uri(CHARTS_DIR / "shap_beeswarm_stage_bead_growth_hardening_min.png")

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>EPS Manufacturing Analytics Report — {author_esc}</title>
<style>
  @page {{
    size: A4 portrait;
    margin: 12mm 11mm 15mm 11mm;
    @bottom-left {{
      content: "EPS Manufacturing Analytics & Latest-Batch Report — Prepared by {author_esc}";
      font-family: 'DejaVu Sans', Arial, sans-serif;
      font-size: 7.5pt;
      color: #4A5568;
    }}
    @bottom-right {{
      content: "Page " counter(page) " of " counter(pages);
      font-family: 'DejaVu Sans', Arial, sans-serif;
      font-size: 7.5pt;
      color: #4A5568;
    }}
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: 'DejaVu Sans', 'Liberation Sans', Arial, sans-serif;
    font-size: 8.5pt;
    line-height: 1.38;
    color: #1A202C;
    margin: 0;
    padding: 0;
  }}
  .page-break {{ page-break-before: always; }}
  .hero {{
    background: linear-gradient(135deg, #1A365D 0%, #2B6CB0 100%);
    color: #FFFFFF;
    padding: 18px 20px;
    border-radius: 8px;
    margin-bottom: 12px;
  }}
  .hero h1 {{
    margin: 0 0 6px 0;
    font-size: 16.5pt;
    letter-spacing: -0.2px;
  }}
  .hero .subtitle {{
    font-size: 9.5pt;
    color: #E2E8F0;
    margin: 0 0 10px 0;
  }}
  .hero-meta {{
    display: flex;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 8px;
    font-size: 8.4pt;
    border-top: 1px solid rgba(255,255,255,0.25);
    padding-top: 8px;
  }}
  .author-pill {{
    background: #ECC94B;
    color: #1A202C;
    font-weight: 700;
    padding: 2px 9px;
    border-radius: 12px;
  }}
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 8px;
    margin-bottom: 12px;
  }}
  .kpi-card {{
    background: #F7FAFC;
    border: 1px solid #CBD5E0;
    border-top: 3px solid #2B6CB0;
    border-radius: 5px;
    padding: 8px 10px;
  }}
  .kpi-label {{
    font-size: 7.2pt;
    text-transform: uppercase;
    color: #4A5568;
    font-weight: 700;
  }}
  .kpi-val {{
    font-size: 13pt;
    font-weight: 700;
    color: #1A365D;
    margin: 2px 0;
  }}
  .kpi-sub {{
    font-size: 7.3pt;
    color: #4A5568;
  }}
  h2 {{
    font-size: 11.5pt;
    color: #1A365D;
    border-bottom: 2px solid #2B6CB0;
    padding-bottom: 3px;
    margin: 6px 0 8px 0;
  }}
  h3 {{
    font-size: 9.5pt;
    color: #2C5282;
    margin: 8px 0 5px 0;
  }}
  .callout {{
    border-left: 4px solid #2B6CB0;
    background: #F7FAFC;
    padding: 8px 11px;
    border-radius: 0 5px 5px 0;
    margin-bottom: 8px;
    break-inside: avoid;
  }}
  .callout-warn {{ border-left-color: #DD6B20; background: #FFFAF0; }}
  .callout-crit {{ border-left-color: #C53030; background: #FFF5F5; }}
  .callout-ok {{ border-left-color: #38A169; background: #F0FFF4; }}
  .callout h3 {{ margin: 0 0 4px 0; font-size: 9.2pt; }}
  .callout ul {{ margin: 3px 0 0 16px; padding: 0; }}
  .callout li {{ margin-bottom: 3px; }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin-bottom: 9px;
    font-size: 7.4pt;
    break-inside: avoid;
  }}
  th {{
    background: #1F4E78;
    color: #FFFFFF;
    text-align: left;
    padding: 4.5px 5px;
    font-weight: 700;
    border: 1px solid #1A365D;
  }}
  td {{
    padding: 4px 5px;
    border: 1px solid #CBD5E0;
    vertical-align: top;
  }}
  tr:nth-child(even) td {{ background: #F8FAFC; }}
  td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  .badge {{
    display: inline-block;
    padding: 1px 5px;
    border-radius: 3px;
    font-size: 6.7pt;
    font-weight: 700;
    white-space: nowrap;
  }}
  .badge-red {{ background: #FED7D7; color: #9B2C2C; }}
  .badge-amber {{ background: #FEFCBF; color: #975A16; }}
  .badge-green {{ background: #C6F6D5; color: #22543D; }}
  .badge-gray {{ background: #EDF2F7; color: #4A5568; }}
  .chart-box {{
    text-align: center;
    margin: 6px 0 8px 0;
    break-inside: avoid;
  }}
  .chart-box img {{
    max-width: 100%;
    max-height: 245px;
    height: auto;
    border: 1px solid #E2E8F0;
    border-radius: 4px;
  }}
  .chart-grid-2 {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px;
    margin-bottom: 6px;
    break-inside: avoid;
  }}
  .chart-grid-2 img {{
    width: 100%;
    max-height: 195px;
    object-fit: contain;
    border: 1px solid #E2E8F0;
    border-radius: 4px;
  }}
  .chart-caption {{
    font-size: 7.3pt;
    color: #4A5568;
    margin-top: 2px;
  }}
  .action-item {{
    border: 1px solid #CBD5E0;
    border-radius: 5px;
    padding: 6px 9px;
    margin-bottom: 5px;
    background: #FFFFFF;
    break-inside: avoid;
  }}
  .action-hdr {{
    font-weight: 700;
    color: #1A365D;
    font-size: 8.2pt;
  }}
  .action-flags {{
    font-size: 7.4pt;
    color: #744210;
    margin: 2px 0;
  }}
  .action-item ul {{
    margin: 2px 0 0 16px;
    padding: 0;
    font-size: 7.5pt;
  }}
  .signoff {{
    margin-top: 8px;
    padding: 8px 12px;
    background: #EDF2F7;
    border-left: 4px solid #1A365D;
    border-radius: 4px;
    display: flex;
    justify-content: space-between;
    font-size: 8.2pt;
    break-inside: avoid;
  }}
  .small-note {{ font-size: 7.4pt; color: #4A5568; margin: 2px 0 6px 0; }}
</style>
</head>
<body>

<!-- PAGE 1: COVER & EXECUTIVE SUMMARY -->
<div class="hero">
  <h1>EPS Manufacturing Analytics &amp; Latest-Batch Root-Cause Report</h1>
  <div class="subtitle">Chronological Process Modeling, SHAP Attribution, Safety-Constrained Optimization &amp; Latest-5 Batch Peer Audit</div>
  <div class="hero-meta">
    <div><span class="author-pill">Prepared by: {author_esc}</span></div>
    <div><strong>Generated:</strong> {html.escape(gen_date)}</div>
    <div><strong>Plant Dataset:</strong> {n_total} Batches ({html.escape(date_min)} &rarr; {html.escape(date_max)})</div>
    <div><strong>Latest Audit Scope:</strong> Batches {html.escape(b_nos_str)}</div>
  </div>
</div>

<div class="kpi-grid">
  <div class="kpi-card">
    <div class="kpi-label">Master Dataset</div>
    <div class="kpi-val">{n_total} Batches</div>
    <div class="kpi-sub">{html.escape(rx_counts)}<br/>Grades: {html.escape(bt_counts)}</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-label">Median Cycle Time</div>
    <div class="kpi-val">{_fmt_num(cyc_ov.get('actual_cycle_min_median'), 1)} min</div>
    <div class="kpi-sub">Mean {_fmt_num(cyc_ov.get('actual_cycle_min_mean'), 1)}m (Std {_fmt_num(cyc_ov.get('actual_cycle_min_std'), 1)}m)</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-label">Top Variance Drivers</div>
    <div class="kpi-val">{_fmt_num(hold_var + cool_var, 1)}%</div>
    <div class="kpi-sub">Holding {_fmt_num(hold_var, 1)}% + Cooling {_fmt_num(cool_var, 1)}%</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-label">Latest 5 Batches</div>
    <div class="kpi-val">2 / 5 QC Full</div>
    <div class="kpi-sub">3 Pending QC (2816–2818); 0 Out-of-Spec</div>
  </div>
</div>

<h2>Executive Summary &amp; Key Engineering Findings</h2>

<div class="callout callout-crit">
  <h3>1. Key Anomalies (Latest 5 Batches vs. Causal 30-Batch Reactor &times; Grade Medians)</h3>
  <ul>
    <li><strong>Severe Bead Growth &amp; Hardening Bottlenecks:</strong> <code>stage_bead_growth_hardening_min</code> ran severely above peer medians on Batch 2820 (R4: <strong>+81.5m / +66.5%</strong>, z=+8.14), Batch 2819 (R1: <strong>+65.5m / +55.3%</strong>, z=+6.55), and Batch 2817 (R3: <strong>+35.5m / +27.2%</strong>, z=+2.42), and was elevated on Batch 2816 (R4: <strong>+18.0m / +14.8%</strong>).</li>
    <li><strong>Near-Spec QC Margins (Batches 2819 &amp; 2820):</strong> Zero out-of-spec failures, but both batches hit <code>NEAR_SPEC_LOW</code> on <code>qc_mbs</code> (-0.075 to -0.090 mm) and <code>NEAR_SPEC_HIGH</code> on <code>lot_rmtv_ppm_mean</code> (+204 to +227 ppm). Batch 2820 also hit <code>NEAR_SPEC_HIGH</code> on <code>lot_pentane_pct_mean</code> (+0.200%).</li>
    <li><strong>Pending Lab/Lotting QC &amp; Utility Events:</strong> Batches 2816, 2817, and 2818 remain <code>QC_PENDING</code> (0/5 metrics). Batch 2817 (R3) experienced a +65.0m reactor changeover delay; Batch 2819 (R1) showed an in-batch minimum steam pressure drop (-0.55 vs. 30-batch median).</li>
  </ul>
</div>

<div class="callout callout-warn">
  <h3>2. Primary Cycle Bottlenecks &amp; Per-Batch SHAP Root-Cause Attribution</h3>
  <ul>
    <li><strong>Plant-Wide Bottlenecks:</strong> Across all {n_total} batches, <code>stage_batch_holding_min</code> (47.9% of variance) and <code>stage_final_cooling_min</code> (43.7%) dominate total cycle variance, followed by <code>stage_bead_growth_hardening_min</code> (6.4%).</li>
    <li><strong>Pre-Batch SHAP vs. In-Batch Execution:</strong> For <code>process_cycle_excl_holding_min</code>, using Slurry Cooler (<code>final_cooling_mode</code>) consistently cuts predicted cycle time by <strong>-14.4m to -17.0m</strong> across all 5 latest batches, while warmer pre-batch cooling water (<code>cw_pre8h_outlet_temp_c</code>) adds <strong>+11.5m to +11.7m</strong> on Batches 2819–2820. Crucially, large positive residuals on <code>stage_bead_growth_hardening_min</code> (+72.9m on 2820, +57.6m on 2819, +27.5m on 2817) confirm the hardening slowdowns are driven by <strong>in-batch kinetics/execution</strong> rather than pre-batch recipe inputs.</li>
  </ul>
</div>

<div class="callout callout-ok">
  <h3>3. Recommended Next-Batch Actions</h3>
  <ul>
    <li><strong>Audit Bead Growth &amp; Hardening Execution (R1, R3, R4):</strong> Inspect mid-batch suspension stability, 5T/CC3 dosing timing, and temperature hold control prior to boxup.</li>
    <li><strong>Center QC Margins &amp; Apply Tier-1 Optimization:</strong> Tune <code>chem_5t_1st_var</code> per Stage-4 Tier-1 IN-ENVELOPE guidance (<code>+3.1m to +4.1m</code> mean cycle savings across R1–R4 while remaining fully QC-compliant), stabilize header steam pressure for RMTV control, and audit R4 pentane charging/boxup sealing.</li>
    <li><strong>Standardize R3 Changeover &amp; Backfill Pending QC:</strong> Trim R3 turn-around delays and re-run <code>src/05_latest_batch_report.py</code> once lab/lotting QC for Batches 2816–2818 is logged.</li>
  </ul>
</div>

<!-- PAGE 2: LATEST 5 BATCHES CYCLE & STAGE COMPARISON -->
<div class="page-break"></div>
<h2>Latest 5 Batches: Cycle &amp; Stage Duration Comparison (vs. 30-Batch Peer Median)</h2>
<p class="small-note">Each batch is benchmarked against a strictly causal trailing 30-batch median for the exact same Reactor and Beads Type (all 5 latest batches are BP grade, Sasol Wax regime, Slurry Cooler).</p>

<table>
  <thead>
    <tr>
      <th>Batch</th>
      <th>Rx</th>
      <th>Grade</th>
      <th>Cooling</th>
      <th class="num">Total (m)</th>
      <th class="num">30B Med</th>
      <th class="num">&Delta; Total</th>
      <th>Cycle Status</th>
      <th class="num">&Delta; Proc</th>
      <th class="num">LGBM Resid</th>
      <th>#1 Bottleneck Stage (&Delta;)</th>
      <th>QC Status</th>
    </tr>
  </thead>
  <tbody>
    {''.join(exec_rows_html)}
  </tbody>
</table>

<div class="chart-box">
  <img src="{img_10}" alt="Latest 5 Batches Stage Duration Deltas" style="max-height: 320px;" />
  <div class="chart-caption">Figure 1: Per-batch duration deviations (minutes) relative to each Reactor &times; Grade's causal trailing 30-batch median.</div>
</div>

<!-- PAGE 3: QC METRICS & PER-BATCH SHAP -->
<div class="page-break"></div>
<h2>Latest 5 Batches: QC Compliance &amp; Per-Batch SHAP Root Causes</h2>

<h3>QC Metrics vs. 30-Batch Reactor &times; Grade Baseline &amp; Engineering Specs</h3>
<table>
  <thead>
    <tr>
      <th>Batch (Rx)</th>
      <th>QC Metric</th>
      <th class="num">Actual</th>
      <th class="num">30B Med</th>
      <th class="num">&Delta; vs Med</th>
      <th class="num">Robust Z</th>
      <th class="num">BP Spec</th>
      <th>Status</th>
      <th class="num">LGBM Resid</th>
    </tr>
  </thead>
  <tbody>
    {''.join(qc_rows_html)}
  </tbody>
</table>

<h3>Per-Batch Pre-Batch SHAP Drivers &amp; Unexplained Residuals</h3>
<table>
  <thead>
    <tr>
      <th>Batch (Rx)</th>
      <th class="num">Proc Resid</th>
      <th>Top 3 SHAP Drivers — Process Cycle (Excl. Holding)</th>
      <th class="num">Hardening Resid</th>
      <th>Top 3 SHAP Drivers — Bead Growth &amp; Hardening</th>
    </tr>
  </thead>
  <tbody>
    {''.join(shap_summary_rows)}
  </tbody>
</table>

<div class="chart-box">
  <img src="{img_11}" alt="QC Deviations and SHAP vs Residual" style="max-height: 235px;" />
  <div class="chart-caption">Figure 2: Left — QC robust Z-scores and spec-proximity flags (Batches 2816–2818 pending lab/lotting results); Right — Pre-batch SHAP contributions vs. unexplained in-batch residuals.</div>
</div>

<!-- PAGE 4: PLANT-WIDE BOTTLENECKS & CHRONOLOGICAL DRIFT -->
<div class="page-break"></div>
<h2>Plant-Wide Bottlenecks &amp; Chronological Performance Drift ({n_total} Batches)</h2>

<table>
  <thead>
    <tr>
      <th>Manufacturing Stage</th>
      <th class="num">Mean (min)</th>
      <th class="num">Std Dev (min)</th>
      <th class="num">P10 – P90 (min)</th>
      <th class="num">Share of Cycle</th>
      <th class="num">Share of Variance</th>
    </tr>
  </thead>
  <tbody>
    {''.join(bn_rows_html)}
  </tbody>
</table>

<div class="chart-box">
  <img src="{img_01}" alt="Stage Bottlenecks Pareto" style="max-height: 230px;" />
  <div class="chart-caption">Figure 3: Plant-wide stage duration distribution and variance Pareto across {n_total} chronological batches.</div>
</div>

<div class="chart-box">
  <img src="{img_02}" alt="Rolling Drift by Reactor" style="max-height: 225px;" />
  <div class="chart-caption">Figure 4: Rolling chronological cycle-time drift across Reactors R1–R4.</div>
</div>

<!-- PAGE 5: PREDICTIVE MODEL EVALUATION & GLOBAL SHAP -->
<div class="page-break"></div>
<h2>Leak-Free Model Evaluation (Chronological 80/20 Holdout) &amp; Global SHAP</h2>
<p class="small-note">Models are trained strictly on pre-batch <code>recipe_controllable</code> + <code>context</code> features with in-fold preprocessing and a strict chronological 20% holdout test set.</p>

<table>
  <thead>
    <tr>
      <th>Target KPI</th>
      <th class="num">N Clean</th>
      <th class="num">Naive MAE</th>
      <th class="num">Ridge MAE</th>
      <th class="num">LGBM MAE</th>
      <th class="num">LGBM R&sup2;</th>
      <th class="num">XGB MAE</th>
      <th>Top 3 Global Holdout SHAP Drivers</th>
    </tr>
  </thead>
  <tbody>
    {''.join(mod_rows_html)}
  </tbody>
</table>

<div class="chart-grid-2">
  <div class="chart-box">
    <img src="{img_shap_proc}" alt="SHAP Beeswarm Process Cycle" />
    <div class="chart-caption">Figure 5: Holdout SHAP summary — Process Cycle Excl. Holding.</div>
  </div>
  <div class="chart-box">
    <img src="{img_shap_bead}" alt="SHAP Beeswarm Bead Growth" />
    <div class="chart-caption">Figure 6: Holdout SHAP summary — Bead Growth &amp; Hardening.</div>
  </div>
</div>

<div class="chart-box">
  <img src="{img_04}" alt="Rolling QC KPI Trends" style="max-height: 190px;" />
  <div class="chart-caption">Figure 7: Rolling chronological drift across key reactor &amp; post-lotting QC KPIs.</div>
</div>

<!-- PAGE 6: SAFETY-CONSTRAINED OPTIMIZATION & ACTION PLAN -->
<div class="page-break"></div>
<h2>Safety-Constrained Setpoint Optimization &amp; Next-Batch Action Plan</h2>
<p class="small-note">25-model block-bootstrap LightGBM ensembles + Optuna minimizing P80 UCB of <code>process_cycle_excl_holding_min</code> subject to BP QC specs and 5-NN historical-envelope OOD bounds.</p>

<table>
  <thead>
    <tr>
      <th>Tier</th>
      <th>Rx</th>
      <th class="num">Base (m)</th>
      <th class="num">Trial (m)</th>
      <th class="num">Mean Sav</th>
      <th class="num">UCB80 Sav</th>
      <th class="num">MBS</th>
      <th class="num">Y422</th>
      <th class="num">Pent</th>
      <th class="num">RMTV</th>
      <th>OOD</th>
      <th>Lever Adjustments</th>
    </tr>
  </thead>
  <tbody>
    {''.join(opt_rows_html)}
  </tbody>
</table>

<div class="chart-box">
  <img src="{img_06}" alt="Optimization Pareto and Savings" style="max-height: 190px;" />
  <div class="chart-caption">Figure 8: Baseline vs. Tier-1 &amp; Tier-2 predicted cycle time, Grade 422 yield margin, and MBS–Pentane QC envelope.</div>
</div>

<h3>Prioritized Batch-Specific Engineering Actions</h3>
{''.join(action_cards_html)}

<div class="signoff">
  <div><strong>Prepared &amp; Compiled by:</strong> {author_esc}</div>
  <div><strong>Report Date:</strong> {html.escape(gen_date)}</div>
  <div><strong>Source Workbook:</strong> outputs/reports/latest_batch_analysis.xlsx</div>
</div>

</body>
</html>
"""
    return html_doc


def render_pdf_via_chrome(html_path: Path, pdf_path: Path) -> None:
    chrome_bin = shutil.which("google-chrome") or shutil.which("chromium") or shutil.which("chromium-browser")
    if not chrome_bin:
        raise RuntimeError("No Chromium/Google Chrome binary found for headless PDF rendering.")

    abs_html = html_path.resolve()
    abs_pdf = pdf_path.resolve()
    abs_pdf.parent.mkdir(parents=True, exist_ok=True)

    for headless_flag in ("--headless=new", "--headless"):
        cmd = [
            chrome_bin,
            headless_flag,
            "--disable-gpu",
            "--no-sandbox",
            "--disable-dev-shm-usage",
            "--no-pdf-header-footer",
            f"--print-to-pdf={abs_pdf}",
            f"file://{abs_html}",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode == 0 and abs_pdf.exists() and abs_pdf.stat().st_size > 0:
            return
    raise RuntimeError(f"Headless Chrome PDF export failed: {res.stderr.strip()}")


def get_pdf_page_count(pdf_path: Path) -> int | None:
    pdfinfo_bin = shutil.which("pdfinfo")
    if not pdfinfo_bin:
        return None
    res = subprocess.run([pdfinfo_bin, str(pdf_path)], capture_output=True, text=True)
    if res.returncode != 0:
        return None
    m = re.search(r"^Pages:\s*(\d+)", res.stdout, flags=re.MULTILINE)
    return int(m.group(1)) if m else None


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate executive PDF report with author attribution.")
    parser.add_argument("--author", type=str, default="Varun Arya", help="Author name displayed in the PDF report")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PDF, help="Output PDF path")
    args = parser.parse_args()

    quality = json.loads(QUALITY_JSON.read_text(encoding="utf-8"))
    trends = json.loads(TRENDS_JSON.read_text(encoding="utf-8"))
    modeling = json.loads(MODELING_JSON.read_text(encoding="utf-8"))
    opt = json.loads(OPT_JSON.read_text(encoding="utf-8"))
    latest_digest = json.loads(LATEST_JSON.read_text(encoding="utf-8"))

    exec_df = pd.read_excel(LATEST_XLSX, sheet_name="Executive_Summary", engine="openpyxl")
    stage_df = pd.read_excel(LATEST_XLSX, sheet_name="Stage_Duration_Comparison", engine="openpyxl")
    qc_df = pd.read_excel(LATEST_XLSX, sheet_name="QC_Metrics_Comparison", engine="openpyxl")

    generate_latest_batch_charts(stage_df, qc_df, latest_digest)
    html_str = build_html_report(args.author, quality, trends, modeling, opt, latest_digest, exec_df, qc_df)

    tmp_html = args.output.parent / ".tmp_pdf_report.html"
    tmp_html.parent.mkdir(parents=True, exist_ok=True)
    try:
        tmp_html.write_text(html_str, encoding="utf-8")
        render_pdf_via_chrome(tmp_html, args.output)
    finally:
        if tmp_html.exists():
            tmp_html.unlink()

    pages = get_pdf_page_count(args.output)
    size_kb = args.output.stat().st_size / 1024.0
    print(f"PDF report generated -> {args.output}")
    print(f"Author               -> {args.author}")
    print(f"New charts           -> {CHART_10}, {CHART_11}")
    print(f"PDF metadata         -> pages={pages if pages is not None else 'unknown'}, size={size_kb:.1f} KB")


if __name__ == "__main__":
    main()
