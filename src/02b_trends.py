"""Phase 3: Trend Analysis & Bottleneck Diagnostics for EPS Batch Manufacturing.

Reads data/processed/master_batches.parquet and config/process_config.yaml to analyze:
  1. Stage-by-stage cycle time distribution & variance contribution (bottleneck ranking)
  2. Rolling 30-batch chronological drift by reactor and bead type
  3. Reactor, bead type (BP vs FR), cooling mode (Slurry vs Normal), wax switchover,
     and mid-batch intervention comparisons (Mann-Whitney / Kruskal-Wallis tests)
  4. Spearman correlations between recipe/utility/stage variables and cycle + QC KPIs
  5. Outlier counts and distribution diagnostics

Outputs:
  - outputs/reports/trend_diagnostics.xlsx (formatted multi-sheet Excel report)
  - outputs/charts/01..05_*.png            (publication-ready bottleneck & drift charts)
  - data/trends_summary.json               (safe aggregate summary only, no raw rows)
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import seaborn as sns
import xlsxwriter
import yaml
from scipy import stats

CONFIG_PATH = Path("config/process_config.yaml")
MASTER_PATH = Path("data/processed/master_batches.parquet")
CHARTS_DIR = Path("outputs/charts")
REPORT_XLSX = Path("outputs/reports/trend_diagnostics.xlsx")
SUMMARY_JSON = Path("data/trends_summary.json")

sns.set_theme(style="whitegrid", context="notebook")

STAGE_COLS = [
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

KPI_COLS = [
    "actual_cycle_min",
    "stage_heat_60_to_90_min",
    "stage_bead_growth_hardening_min",
    "stage_heat_108_to_121_min",
    "stage_final_cooling_min",
    "stage_batch_holding_min",
    "qc_mbs",
    "qc_yield_221",
    "qc_yield_321",
    "qc_yield_422",
    "qc_yield_522",
    "qc_yield_624",
    "lot_pentane_pct_mean",
    "lot_density_gpl_mean",
    "lot_molecular_wt_mean",
    "lot_rmtv_ppm_mean",
]


def _safe_float(v: Any, digits: int = 3) -> float | None:
    if v is None:
        return None
    f = float(v)
    if math.isnan(f) or math.isinf(f):
        return None
    return round(f, digits)


def compute_stage_bottlenecks(pdf: pd.DataFrame) -> pd.DataFrame:
    rows = []
    total_mean_sum = 0.0
    total_var_sum = 0.0

    for col, label in STAGE_COLS:
        if col not in pdf.columns:
            continue
        s = pdf[col].dropna()
        if len(s) == 0:
            continue
        mean_v = float(s.mean())
        std_v = float(s.std(ddof=1)) if len(s) > 1 else 0.0
        var_v = std_v ** 2
        total_mean_sum += mean_v
        total_var_sum += var_v
        q10, q25, q50, q75, q90 = np.percentile(s, [10, 25, 50, 75, 90])
        rows.append(
            {
                "stage_col": col,
                "stage_label": label,
                "n": int(len(s)),
                "mean_min": mean_v,
                "std_min": std_v,
                "var_min2": var_v,
                "median_min": float(q50),
                "iqr_min": float(q75 - q25),
                "p10_min": float(q10),
                "p90_min": float(q90),
                "p90_p10_spread_min": float(q90 - q10),
            }
        )

    bdf = pd.DataFrame(rows)
    bdf["share_of_cycle_pct"] = (bdf["mean_min"] / max(total_mean_sum, 1e-9)) * 100.0
    bdf["share_of_variance_pct"] = (bdf["var_min2"] / max(total_var_sum, 1e-9)) * 100.0
    bdf = bdf.sort_values("share_of_variance_pct", ascending=False).reset_index(drop=True)
    return bdf


def compute_group_comparison(pdf: pd.DataFrame, group_col: str, metrics: list[str]) -> pd.DataFrame:
    rows = []
    sub = pdf.dropna(subset=[group_col])
    for metric in metrics:
        if metric not in sub.columns:
            continue
        groups = []
        for g_val, g_df in sub.groupby(group_col):
            vals = g_df[metric].dropna()
            if len(vals) == 0:
                continue
            groups.append(vals.values)
            q25, q50, q75 = np.percentile(vals, [25, 50, 75])
            rows.append(
                {
                    "group_col": group_col,
                    "group_val": str(g_val),
                    "metric": metric,
                    "n": int(len(vals)),
                    "mean": float(vals.mean()),
                    "std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
                    "median": float(q50),
                    "iqr": float(q75 - q25),
                }
            )
        # Attach Kruskal-Wallis / Mann-Whitney p-value across groups
        p_val = None
        if len(groups) == 2 and all(len(g) >= 5 for g in groups):
            try:
                p_val = float(stats.mannwhitneyu(groups[0], groups[1], alternative="two-sided").pvalue)
            except Exception:
                p_val = None
        elif len(groups) > 2 and all(len(g) >= 5 for g in groups):
            try:
                p_val = float(stats.kruskal(*groups).pvalue)
            except Exception:
                p_val = None
        for r in rows:
            if r["group_col"] == group_col and r["metric"] == metric:
                r["group_diff_pvalue"] = p_val
    return pd.DataFrame(rows)


def compute_chronological_drift(pdf: pd.DataFrame) -> pd.DataFrame:
    df_s = pdf.sort_values("batch_start_time").reset_index(drop=True)
    df_s["batch_idx"] = np.arange(len(df_s))

    rows = []
    scopes: list[tuple[str, pd.DataFrame]] = [("ALL", df_s)]
    for rx in sorted(df_s["reactor_no"].dropna().unique()):
        scopes.append((f"Reactor {rx}", df_s[df_s["reactor_no"] == rx]))
    for bt in sorted(df_s["beads_type"].dropna().unique()):
        scopes.append((f"Beads {bt}", df_s[df_s["beads_type"] == bt]))

    drift_metrics = [
        "actual_cycle_min",
        "stage_heat_60_to_90_min",
        "stage_bead_growth_hardening_min",
        "stage_heat_108_to_121_min",
        "stage_final_cooling_min",
        "stage_batch_holding_min",
        "qc_mbs",
        "qc_yield_422",
        "lot_pentane_pct_mean",
        "lot_molecular_wt_mean",
        "lot_rmtv_ppm_mean",
    ]

    for scope_name, sdf in scopes:
        for metric in drift_metrics:
            if metric not in sdf.columns:
                continue
            valid = sdf[["batch_idx", metric]].dropna()
            if len(valid) < 20:
                continue
            rho, pval = stats.spearmanr(valid["batch_idx"], valid[metric])
            mid = len(valid) // 2
            early = valid[metric].iloc[:mid]
            late = valid[metric].iloc[mid:]
            mw_p = float(stats.mannwhitneyu(early, late, alternative="two-sided").pvalue)
            rows.append(
                {
                    "scope": scope_name,
                    "metric": metric,
                    "n": int(len(valid)),
                    "spearman_rho_vs_time": float(rho) if not np.isnan(rho) else 0.0,
                    "spearman_p": float(pval) if not np.isnan(pval) else 1.0,
                    "early_half_median": float(early.median()),
                    "late_half_median": float(late.median()),
                    "median_shift_late_minus_early": float(late.median() - early.median()),
                    "early_vs_late_mw_p": mw_p,
                }
            )
    return pd.DataFrame(rows)


def compute_correlations(pdf: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    feature_groups = [
        ("recipe_controllable", cfg["features"]["recipe_controllable"]),
        ("in_batch_interventions", cfg["features"]["in_batch_interventions"]),
        ("context", cfg["features"]["context"]),
        ("mid_batch_telemetry", cfg["features"]["mid_batch_telemetry"]),
    ]
    kpi_targets = [
        "actual_cycle_min",
        "stage_bead_growth_hardening_min",
        "stage_final_cooling_min",
        "stage_batch_holding_min",
        "qc_mbs",
        "qc_yield_422",
        "qc_yield_321",
        "lot_pentane_pct_mean",
        "lot_molecular_wt_mean",
        "lot_density_gpl_mean",
        "lot_rmtv_ppm_mean",
    ]

    rows = []
    for role, cols in feature_groups:
        for col in cols:
            if col not in pdf.columns or not pd.api.types.is_numeric_dtype(pdf[col]):
                continue
            if pdf[col].nunique(dropna=True) < 2:
                continue
            for kpi in kpi_targets:
                if kpi not in pdf.columns or kpi == col:
                    continue
                valid = pdf[[col, kpi]].dropna()
                if len(valid) < 25 or valid[col].nunique() < 2 or valid[kpi].nunique() < 2:
                    continue
                rho, pval = stats.spearmanr(valid[col], valid[kpi])
                if np.isnan(rho):
                    continue
                rows.append(
                    {
                        "feature_role": role,
                        "feature": col,
                        "target_kpi": kpi,
                        "n": int(len(valid)),
                        "spearman_r": float(rho),
                        "abs_r": abs(float(rho)),
                        "p_value": float(pval),
                    }
                )
    cdf = pd.DataFrame(rows).sort_values("abs_r", ascending=False).reset_index(drop=True)
    return cdf


def compute_outlier_summary(pdf: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for metric in KPI_COLS:
        if metric not in pdf.columns:
            continue
        s = pdf[metric].dropna()
        if len(s) < 10:
            continue
        q25, q50, q75 = np.percentile(s, [25, 50, 75])
        iqr = q75 - q25
        low_fence = q25 - 1.5 * iqr
        high_fence = q75 + 1.5 * iqr
        n_low = int((s < low_fence).sum())
        n_high = int((s > high_fence).sum())
        rows.append(
            {
                "metric": metric,
                "n": int(len(s)),
                "median": float(q50),
                "iqr": float(iqr),
                "low_fence": float(low_fence),
                "high_fence": float(high_fence),
                "n_low_outliers": n_low,
                "n_high_outliers": n_high,
                "outlier_pct": round((n_low + n_high) / len(s) * 100.0, 1),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------

def plot_stage_bottlenecks(bdf: pd.DataFrame, out_path: Path) -> None:
    top_mean = bdf.sort_values("mean_min", ascending=True).tail(12)
    top_var = bdf.sort_values("share_of_variance_pct", ascending=True).tail(12)

    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5))

    # Left: Mean duration with P10-P90 range
    y = np.arange(len(top_mean))
    axes[0].barh(y, top_mean["mean_min"], color="#2B6CB0", alpha=0.85, label="Mean")
    xerr_low = np.maximum(0, top_mean["mean_min"] - top_mean["p10_min"])
    xerr_high = np.maximum(0, top_mean["p90_min"] - top_mean["mean_min"])
    axes[0].errorbar(
        top_mean["mean_min"],
        y,
        xerr=[xerr_low, xerr_high],
        fmt="o",
        color="#1A202C",
        capsize=3,
        markersize=4,
        label="P10–P90",
    )
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(top_mean["stage_label"], fontsize=9)
    axes[0].set_xlabel("Duration (minutes)")
    axes[0].set_title("Top 12 Stages by Mean Cycle Time (P10–P90)")
    axes[0].legend(loc="lower right")

    # Right: Share of Total Stage Variance %
    y2 = np.arange(len(top_var))
    colors = ["#C53030" if v >= 10 else "#DD6B20" if v >= 3 else "#4A5568" for v in top_var["share_of_variance_pct"]]
    bars = axes[1].barh(y2, top_var["share_of_variance_pct"], color=colors, alpha=0.9)
    axes[1].set_yticks(y2)
    axes[1].set_yticklabels(top_var["stage_label"], fontsize=9)
    axes[1].set_xlabel("Share of Summed Stage Variance (%)")
    axes[1].set_title("True Bottlenecks: Share of Cycle Time Variance (%)")
    for bar, val in zip(bars, top_var["share_of_variance_pct"]):
        axes[1].text(val + 0.6, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", fontsize=8.5)
    axes[1].set_xlim(0, max(top_var["share_of_variance_pct"].max() * 1.18, 10))

    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_rolling_cycle_drift(pdf: pd.DataFrame, out_path: Path) -> None:
    df_s = pdf.sort_values("batch_start_time").dropna(subset=["batch_start_time", "actual_cycle_min"]).copy()

    # Detect wax transition date (first Sasol wax batch)
    sasol_dates = df_s.loc[df_s["chem_8d_sasol_wax"].notna() & (df_s["chem_8d_sasol_wax"] > 0), "batch_start_time"]
    wax_switch_dt = sasol_dates.min() if len(sasol_dates) > 0 else None

    fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True)

    # Top panel: Overall rolling 30-batch median & IQR
    df_s["roll30_med"] = df_s["actual_cycle_min"].rolling(30, min_periods=10).median()
    df_s["roll30_q25"] = df_s["actual_cycle_min"].rolling(30, min_periods=10).quantile(0.25)
    df_s["roll30_q75"] = df_s["actual_cycle_min"].rolling(30, min_periods=10).quantile(0.75)

    axes[0].scatter(df_s["batch_start_time"], df_s["actual_cycle_min"], s=14, alpha=0.35, color="#4A5568", label="Batch Actual Cycle")
    axes[0].plot(df_s["batch_start_time"], df_s["roll30_med"], color="#2B6CB0", lw=2.2, label="Rolling 30-Batch Median")
    axes[0].fill_between(df_s["batch_start_time"], df_s["roll30_q25"], df_s["roll30_q75"], color="#63B3ED", alpha=0.25, label="Rolling IQR")
    if df_s["standard_cycle_min"].notna().any():
        std_val = float(df_s["standard_cycle_min"].median())
        axes[0].axhline(std_val, color="#C53030", ls="--", lw=1.4, label=f"Standard Time ({std_val:.0f} min)")
    if wax_switch_dt is not None:
        axes[0].axvline(wax_switch_dt, color="#805AD5", ls=":", lw=1.8, label="Sasol Wax / AMSD Start")
    axes[0].set_ylabel("Actual Cycle Time (min)")
    axes[0].set_title("Overall Rolling 30-Batch Cycle Time Drift")
    axes[0].legend(loc="upper left", ncol=3, fontsize=8.5)

    # Bottom panel: Rolling 20-batch median per reactor
    palette = {"R1": "#2B6CB0", "R2": "#38A169", "R3": "#DD6B20", "R4": "#C53030"}
    for rx, grp in df_s.groupby("reactor_no"):
        grp = grp.sort_values("batch_start_time")
        roll = grp["actual_cycle_min"].rolling(20, min_periods=8).median()
        axes[1].plot(grp["batch_start_time"], roll, lw=2.0, label=f"{rx} (n={len(grp)})", color=palette.get(str(rx)))
    if wax_switch_dt is not None:
        axes[1].axvline(wax_switch_dt, color="#805AD5", ls=":", lw=1.8)
    axes[1].set_ylabel("Rolling 20-Batch Median (min)")
    axes[1].set_xlabel("Batch Start Date")
    axes[1].set_title("Reactor-Level Cycle Time Drift (R1–R4)")
    axes[1].legend(loc="upper left", ncol=4, fontsize=9)
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))

    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_reactor_and_cooling_comparison(pdf: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # 1. Actual Cycle by Reactor
    d1 = pdf.dropna(subset=["reactor_no", "actual_cycle_min"])
    order_rx = sorted(d1["reactor_no"].unique())
    sns.boxplot(data=d1, x="reactor_no", y="actual_cycle_min", order=order_rx, ax=axes[0], palette="Set2", hue="reactor_no", legend=False)
    axes[0].set_title("Actual Cycle Time by Reactor")
    axes[0].set_xlabel("Reactor")
    axes[0].set_ylabel("Minutes")

    # 2. Actual Cycle by Beads Type (BP vs FR)
    d2 = pdf.dropna(subset=["beads_type", "actual_cycle_min"])
    sns.boxplot(data=d2, x="beads_type", y="actual_cycle_min", ax=axes[1], palette="pastel", hue="beads_type", legend=False)
    axes[1].set_title("Actual Cycle Time: BP vs FR")
    axes[1].set_xlabel("Beads Type")
    axes[1].set_ylabel("Minutes")

    # 3. Final Cooling Duration by Cooling Mode
    d3 = pdf.dropna(subset=["final_cooling_mode", "stage_final_cooling_min"])
    sns.boxplot(data=d3, x="final_cooling_mode", y="stage_final_cooling_min", ax=axes[2], palette="coolwarm", hue="final_cooling_mode", legend=False)
    axes[2].set_title("Final Cooling Time by Mode")
    axes[2].set_xlabel("Final Cooling Mode")
    axes[2].set_ylabel("Cooling Duration (min)")
    axes[2].tick_params(axis="x", rotation=15)

    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_rolling_qc_drift(pdf: pd.DataFrame, out_path: Path) -> None:
    df_s = pdf.sort_values("batch_start_time").dropna(subset=["batch_start_time"]).copy()
    sasol_dates = df_s.loc[df_s["chem_8d_sasol_wax"].notna() & (df_s["chem_8d_sasol_wax"] > 0), "batch_start_time"]
    wax_switch_dt = sasol_dates.min() if len(sasol_dates) > 0 else None

    panels = [
        ("qc_mbs", "Mean Bead Size (MBS, mm)", "#2B6CB0"),
        ("qc_yield_422", "Grade 422 Yield (%)", "#38A169"),
        ("lot_pentane_pct_mean", "Post-Lotting Pentane (%)", "#DD6B20"),
        ("lot_molecular_wt_mean", "Post-Lotting Molecular Weight", "#805AD5"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(14, 8), sharex=True)
    for ax, (col, title, color) in zip(axes.flat, panels):
        sub = df_s[["batch_start_time", col]].dropna()
        if len(sub) < 10:
            ax.set_title(f"{title} (insufficient data)")
            continue
        roll = sub[col].rolling(30, min_periods=10).median()
        q25 = sub[col].rolling(30, min_periods=10).quantile(0.25)
        q75 = sub[col].rolling(30, min_periods=10).quantile(0.75)
        ax.scatter(sub["batch_start_time"], sub[col], s=12, alpha=0.3, color="#718096")
        ax.plot(sub["batch_start_time"], roll, color=color, lw=2.2, label="Rolling 30-Batch Median")
        ax.fill_between(sub["batch_start_time"], q25, q75, color=color, alpha=0.18)
        if wax_switch_dt is not None:
            ax.axvline(wax_switch_dt, color="#C53030", ls=":", lw=1.4, label="Sasol Wax Start")
        ax.set_title(f"{title} (n={len(sub)})")
        ax.legend(loc="best", fontsize=8)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))

    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_correlation_heatmap(cdf: pd.DataFrame, out_path: Path) -> None:
    if cdf.empty:
        return
    # Pick top 18 features with highest max |r| across key KPIs
    top_feats = (
        cdf.groupby("feature")["abs_r"]
        .max()
        .sort_values(ascending=False)
        .head(18)
        .index.tolist()
    )
    kpis_show = [
        "actual_cycle_min",
        "stage_bead_growth_hardening_min",
        "stage_final_cooling_min",
        "stage_batch_holding_min",
        "qc_mbs",
        "qc_yield_422",
        "lot_pentane_pct_mean",
        "lot_molecular_wt_mean",
        "lot_rmtv_ppm_mean",
    ]
    piv = cdf[cdf["feature"].isin(top_feats) & cdf["target_kpi"].isin(kpis_show)].pivot(
        index="feature", columns="target_kpi", values="spearman_r"
    )
    piv = piv.reindex(index=top_feats, columns=[k for k in kpis_show if k in piv.columns])

    fig, ax = plt.subplots(figsize=(12, 8))
    sns.heatmap(
        piv,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0.0,
        vmin=-0.75,
        vmax=0.75,
        linewidths=0.5,
        ax=ax,
        cbar_kws={"label": "Spearman r"},
    )
    ax.set_title("Top Process & Utility Drivers vs Cycle Time & QC KPIs (Spearman r)")
    ax.set_xlabel("")
    ax.set_ylabel("")
    plt.xticks(rotation=30, ha="right", fontsize=9)
    plt.yticks(fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Excel Export
# ---------------------------------------------------------------------------

def _write_df_sheet(wb: xlsxwriter.Workbook, sheet_name: str, df: pd.DataFrame, hdr_fmt: Any) -> None:
    ws = wb.add_worksheet(sheet_name[:31])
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
        max_w = max(len(str(col)), *(len(str(x)) for x in df[col].head(50))) if len(df) > 0 else len(str(col))
        ws.set_column(c_idx, c_idx, min(max_w + 3, 42))


def export_excel_report(
    stage_df: pd.DataFrame,
    reactor_df: pd.DataFrame,
    beads_mode_df: pd.DataFrame,
    drift_df: pd.DataFrame,
    wax_interv_df: pd.DataFrame,
    corr_df: pd.DataFrame,
    outlier_df: pd.DataFrame,
    out_path: Path,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    wb = xlsxwriter.Workbook(str(out_path))
    hdr_fmt = wb.add_format({"bold": True, "bg_color": "#1F4E78", "font_color": "#FFFFFF", "border": 1})

    _write_df_sheet(wb, "Stage_Bottlenecks", stage_df, hdr_fmt)
    _write_df_sheet(wb, "Reactor_Comparison", reactor_df, hdr_fmt)
    _write_df_sheet(wb, "Beads_And_CoolingMode", beads_mode_df, hdr_fmt)
    _write_df_sheet(wb, "Chronological_Drift", drift_df, hdr_fmt)
    _write_df_sheet(wb, "Wax_And_Interventions", wax_interv_df, hdr_fmt)
    _write_df_sheet(wb, "Correlations_Cycle_QC", corr_df.head(250), hdr_fmt)
    _write_df_sheet(wb, "Outlier_Summary", outlier_df, hdr_fmt)
    wb.close()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run_trends() -> None:
    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    pl_df = pl.read_parquet(MASTER_PATH)
    pdf = pl_df.to_pandas()

    # Derived diagnostic flags (for group comparisons only)
    pdf["wax_regime"] = np.where(
        pdf["chem_8d_sasol_wax"].notna() & (pdf["chem_8d_sasol_wax"] > 0),
        "Sasol_Wax",
        np.where(pdf["chem_8d_polywax"].notna() & (pdf["chem_8d_polywax"] > 0), "Polywax_1000", "Unknown"),
    )
    has_interv = (
        pdf["interv_cc3"].notna()
        | pdf["interv_5t_1st_solid"].notna()
        | pdf["interv_5t_1st_liquid"].notna()
    )
    pdf["has_midbatch_intervention"] = np.where(has_interv, "Intervention_Added", "No_Intervention")

    # 1. Stage bottlenecks
    stage_df = compute_stage_bottlenecks(pdf)

    # 2. Group comparisons
    comp_metrics = [
        "actual_cycle_min",
        "stage_heat_60_to_90_min",
        "stage_bead_growth_hardening_min",
        "stage_heat_108_to_121_min",
        "stage_final_cooling_min",
        "stage_batch_holding_min",
        "qc_mbs",
        "qc_yield_422",
        "lot_pentane_pct_mean",
        "lot_molecular_wt_mean",
        "lot_rmtv_ppm_mean",
    ]
    reactor_df = compute_group_comparison(pdf, "reactor_no", comp_metrics)
    beads_df = compute_group_comparison(pdf, "beads_type", comp_metrics)
    cooling_df = compute_group_comparison(pdf, "final_cooling_mode", comp_metrics)
    beads_mode_df = pd.concat([beads_df, cooling_df], ignore_index=True)

    wax_df = compute_group_comparison(pdf[pdf["wax_regime"] != "Unknown"], "wax_regime", comp_metrics)
    interv_df = compute_group_comparison(pdf, "has_midbatch_intervention", comp_metrics)
    wax_interv_df = pd.concat([wax_df, interv_df], ignore_index=True)

    # 3. Chronological drift
    drift_df = compute_chronological_drift(pdf)

    # 4. Correlations & Outliers
    corr_df = compute_correlations(pdf, cfg)
    outlier_df = compute_outlier_summary(pdf)

    # 5. Charts & Excel report
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    plot_stage_bottlenecks(stage_df, CHARTS_DIR / "01_stage_bottlenecks.png")
    plot_rolling_cycle_drift(pdf, CHARTS_DIR / "02_rolling_drift_cycle_by_reactor.png")
    plot_reactor_and_cooling_comparison(pdf, CHARTS_DIR / "03_reactor_and_cooling_comparison.png")
    plot_rolling_qc_drift(pdf, CHARTS_DIR / "04_rolling_drift_qc_kpis.png")
    plot_correlation_heatmap(corr_df, CHARTS_DIR / "05_process_qc_correlation_heatmap.png")

    export_excel_report(
        stage_df,
        reactor_df,
        beads_mode_df,
        drift_df,
        wax_interv_df,
        corr_df,
        outlier_df,
        REPORT_XLSX,
    )

    # 6. Safe aggregate summary JSON (no raw rows)
    act = pdf["actual_cycle_min"].dropna()
    std = pdf["standard_cycle_min"].dropna()
    summary = {
        "cycle_overview": {
            "n_batches": int(len(act)),
            "standard_cycle_min_median": _safe_float(std.median(), 1) if len(std) else None,
            "actual_cycle_min_mean": _safe_float(act.mean(), 1),
            "actual_cycle_min_median": _safe_float(act.median(), 1),
            "actual_cycle_min_std": _safe_float(act.std(ddof=1), 1),
            "actual_cycle_min_p10": _safe_float(np.percentile(act, 10), 1),
            "actual_cycle_min_p90": _safe_float(np.percentile(act, 90), 1),
        },
        "top_bottlenecks_by_variance": [
            {
                "stage": r["stage_label"],
                "col": r["stage_col"],
                "mean_min": _safe_float(r["mean_min"], 1),
                "std_min": _safe_float(r["std_min"], 1),
                "p10_min": _safe_float(r["p10_min"], 1),
                "p90_min": _safe_float(r["p90_min"], 1),
                "share_of_cycle_pct": _safe_float(r["share_of_cycle_pct"], 1),
                "share_of_variance_pct": _safe_float(r["share_of_variance_pct"], 1),
            }
            for r in stage_df.head(8).to_dict(orient="records")
        ],
        "significant_group_differences_p_lt_0_05": [
            {
                "group_col": r["group_col"],
                "group_val": r["group_val"],
                "metric": r["metric"],
                "n": int(r["n"]),
                "median": _safe_float(r["median"], 2),
                "mean": _safe_float(r["mean"], 2),
                "p_value": _safe_float(r["group_diff_pvalue"], 5),
            }
            for r in pd.concat([reactor_df, beads_mode_df, wax_interv_df], ignore_index=True)
            .query("group_diff_pvalue < 0.05")
            .to_dict(orient="records")
        ],
        "significant_chronological_drifts_all_scope": [
            {
                "metric": r["metric"],
                "n": int(r["n"]),
                "spearman_rho": _safe_float(r["spearman_rho_vs_time"], 3),
                "spearman_p": _safe_float(r["spearman_p"], 5),
                "early_median": _safe_float(r["early_half_median"], 2),
                "late_median": _safe_float(r["late_half_median"], 2),
                "shift": _safe_float(r["median_shift_late_minus_early"], 2),
            }
            for r in drift_df.query("scope == 'ALL' and spearman_p < 0.05").to_dict(orient="records")
        ],
        "top_process_kpi_correlations": [
            {
                "role": r["feature_role"],
                "feature": r["feature"],
                "kpi": r["target_kpi"],
                "n": int(r["n"]),
                "spearman_r": _safe_float(r["spearman_r"], 3),
                "p_value": _safe_float(r["p_value"], 5),
            }
            for r in corr_df.query("p_value < 0.01").head(25).to_dict(orient="records")
        ],
        "outlier_summary": outlier_df.to_dict(orient="records"),
    }

    SUMMARY_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(f"Trend diagnostics complete -> {REPORT_XLSX}")
    print(f"Charts saved to -> {CHARTS_DIR}/ (5 PNGs)")
    print(f"Aggregate summary saved -> {SUMMARY_JSON}")
    print("\nTop 6 Bottleneck Stages (by Variance Share):")
    for item in summary["top_bottlenecks_by_variance"][:6]:
        print(
            f"  - {item['stage']:26s}: mean={item['mean_min']:5.1f}m | std={item['std_min']:5.1f}m "
            f"| P10-P90={item['p10_min']:.0f}-{item['p90_min']:.0f}m | var_share={item['share_of_variance_pct']:5.1f}%"
        )


if __name__ == "__main__":
    run_trends()
