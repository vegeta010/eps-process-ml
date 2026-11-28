"""Phase 6: Batch Holding-Time, Washing-Kettle Overlap & Delay Root-Cause Deep Dive.

Investigates the #1 cycle-time variance driver (`stage_batch_holding_min`, 47.9% of variance)
by reconstructing exact batch finish / holding / pushing / washing-kettle occupancy timelines:
  1. Loads `data/processed/master_batches.parquet` plus Washing Kettle occupancy intervals
     from `WASHING KETTLE DATA` / `WK - Level Data` and delay comment columns from `FMS`.
  2. Computes concurrency & staggering metrics at each batch's `ready_to_push_time`:
     - Number of washing kettles simultaneously occupied (`n_wk_occupied`)
     - Whether the assigned washing kettle was still occupied (`assigned_wk_busy`)
     - Number of other reactors simultaneously cooling, holding, or pushing
     - Inter-arrival gap since the previous reactor became ready to push (`inter_arrival_min`)
     - Shift / Hour-of-day / Reactor / Cooling-mode holding patterns
  3. Categorizes `FMS` holding & cooling comments locally into standardized engineering buckets
     (NEVER printing raw free-text comments to stdout or summary JSON).
  4. Estimates recoverable reactor-hours & incremental monthly batches from reactor staggering
     and Slurry Cooler utilization.

Outputs:
  - data/processed/holding_overlap.parquet       (enriched batch-level table for marimo)
  - outputs/reports/holding_time_deepdive.xlsx   (formatted multi-sheet Excel report)
  - outputs/charts/07_holding_by_overlap_and_stagger.png
  - outputs/charts/08_holding_root_cause_pareto.png
  - outputs/charts/09_reactor_wk_congestion_timeline.png
  - data/holding_summary.json                    (safe aggregate summary only, no raw rows/comments)
"""

from __future__ import annotations

import datetime as dt
import importlib.util
import json
import math
import re
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import seaborn as sns
import xlsxwriter
import yaml
from scipy import stats

sns.set_theme(style="whitegrid", context="notebook")

# Reuse clean parsers from src/02_build_master.py
_m_spec = importlib.util.spec_from_file_location("build_master", Path(__file__).parent / "02_build_master.py")
_m_mod = importlib.util.module_from_spec(_m_spec)
assert _m_spec and _m_spec.loader
_m_spec.loader.exec_module(_m_mod)

CONFIG_PATH = Path("config/process_config.yaml")
MASTER_PATH = Path("data/processed/master_batches.parquet")
OVERLAP_PARQUET = Path("data/processed/holding_overlap.parquet")
REPORT_XLSX = Path("outputs/reports/holding_time_deepdive.xlsx")
CHARTS_DIR = Path("outputs/charts")
SUMMARY_JSON = Path("data/holding_summary.json")

# Standardized engineering root-cause taxonomy for local regex classification (no raw text exported)
COMMENT_RULES: list[tuple[str, re.Pattern[str]]] = [
    ("Washing_Kettle_Full_or_Busy", re.compile(r"\b(w\.?k\.?|kettle|washing|level|full|empty|vacant|unload|busy|wait\w*\s+for\s+w)\b", re.I)),
    ("Slurry_Cooler_Busy_or_Issue", re.compile(r"\b(slurry|cooler|phe|chiller|cool\w*\s+line|normal\s+push)\b", re.I)),
    ("Downstream_Centrifuge_Dryer_Screen", re.compile(r"\b(centrifuge|dryer|screen|sieve|silo|pack|bag|fluid|blower|cyclone|box)\b", re.I)),
    ("Utility_Steam_CoolingWater_Power", re.compile(r"\b(steam|boiler|pressure|water|cooling\s+water|power|electric|tripp|voltage|air|compressor|nitrogen)\b", re.I)),
    ("Mechanical_Maintenance_Leak", re.compile(r"\b(leak|valve|pump|seal|motor|agitator|maint|repair|jam|choke|block|breakdown|sensor|instrument)\b", re.I)),
    ("Process_Bead_Temp_QC_Hold", re.compile(r"\b(temp|cool|bead|growth|sample|qc|lab|test|pentane|density|hardening|hold\s+for\s+temp|high\s+temp)\b", re.I)),
    ("Operator_Shift_Scheduling", re.compile(r"\b(shift|operator|manpower|handover|parallel|another\s+batch|same\s+time|overlap|clash|two\s+batch)\b", re.I)),
]


def classify_comment(text: str | None) -> str:
    if not text:
        return "No_Comment"
    s = str(text).strip()
    if not s or s.lower() in {"none", "nan", "na", "n/a", "-", "--", "ok", "nil"}:
        return "No_Comment"
    for category, pat in COMMENT_RULES:
        if pat.search(s):
            return category
    return "Other_Unclassified"


def extract_fms_comments(cfg: dict[str, Any]) -> pl.DataFrame:
    """Extract & locally categorize holding/cooling/push delay comments from FMS."""
    s = cfg["workbooks"]["sheets"]["fms"]
    _, records, _ = _m_mod.load_sheet_records(s["workbook"], s["sheet"], s["header_row"])

    rows = []
    for rec in records:
        batch_no = _m_mod.normalize_batch_no(_m_mod._get_col(rec, "Batch No"))
        if batch_no is None:
            continue
        reactor_no = _m_mod.normalize_reactor_no(_m_mod._get_col(rec, "Reactor"))
        c_cool_slurry = _m_mod._clean_str(_m_mod._get_col(rec, "Comment_19"))
        c_cool_normal = _m_mod._clean_str(_m_mod._get_col(rec, "Comment_20"))
        c_holding = _m_mod._clean_str(_m_mod._get_col(rec, "Comment_21"))
        c_push = _m_mod._clean_str(_m_mod._get_col(rec, "Comment_22"))
        c_changeover = _m_mod._clean_str(_m_mod._get_col(rec, "Comment Batch change over time"))

        combined_end = " | ".join(x for x in (c_holding, c_cool_slurry, c_cool_normal, c_push) if x)
        rows.append(
            {
                "batch_no": batch_no,
                "reactor_no": reactor_no,
                "has_holding_comment": bool(c_holding),
                "has_cooling_comment": bool(c_cool_slurry or c_cool_normal),
                "has_push_comment": bool(c_push),
                "holding_comment_cat": classify_comment(c_holding),
                "cooling_comment_cat": classify_comment(c_cool_slurry or c_cool_normal),
                "push_comment_cat": classify_comment(c_push),
                "endstage_comment_cat": classify_comment(combined_end if combined_end else None),
                "changeover_comment_cat": classify_comment(c_changeover),
            }
        )
    return (
        pl.DataFrame(rows, infer_schema_length=None)
        .unique(subset=["batch_no", "reactor_no"], keep="last", maintain_order=True)
    )


def extract_wk_intervals(cfg: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build clean Washing Kettle occupancy intervals [start_ts, empty_ts] from WASHING KETTLE DATA."""
    s = cfg["workbooks"]["sheets"]["washing_kettle"]
    _, records, _ = _m_mod.load_sheet_records(s["workbook"], s["sheet"], s["header_row"])

    rows = []
    n_invalid_ts = 0
    for rec in records:
        batch_no = _m_mod.normalize_batch_no(_m_mod._get_col(rec, "BATCH NO"))
        if batch_no is None:
            continue
        wk_id = _m_mod._clean_str(_m_mod._get_col(rec, "WASHING KETTLE"))
        t_start = _m_mod.parse_datetime(_m_mod._get_col(rec, "Date & Time"))
        t_fill_end = _m_mod.parse_datetime(_m_mod._get_col(rec, "Date & Time_1"))
        t_empty = _m_mod.parse_datetime(_m_mod._get_col(rec, "WASHING KETTLE EMPTY OUT DATE&TIME"))
        init_lvl = _m_mod.parse_float(_m_mod._get_col(rec, "WASHING KETTLE INITIAL LEVEL"))
        fin_lvl = _m_mod.parse_float(_m_mod._get_col(rec, "WASHING KETTLE FINAL LEVEL"))

        # Compute sane residence time; ignore corrupted entry typos (<0 min or >48h)
        res_min = None
        valid_interval = False
        if t_start is not None and t_empty is not None:
            diff_m = (t_empty - t_start).total_seconds() / 60.0
            if 5.0 <= diff_m <= 2880.0:
                res_min = diff_m
                valid_interval = True
            else:
                n_invalid_ts += 1

        rows.append(
            {
                "batch_no": batch_no,
                "wk_id_clean": wk_id.upper() if wk_id else None,
                "wk_fill_start_ts": t_start,
                "wk_fill_end_ts": t_fill_end,
                "wk_empty_ts": t_empty if valid_interval else None,
                "wk_clean_residence_min": res_min,
                "wk_valid_interval": valid_interval,
                "wk_init_lvl_clean": init_lvl,
                "wk_final_lvl_clean": fin_lvl,
            }
        )

    wk_df = pd.DataFrame(rows).drop_duplicates(subset=["batch_no"], keep="last")
    # For valid intervals, compute median residence to impute short missing empty_ts safely if needed
    med_res = float(wk_df["wk_clean_residence_min"].dropna().median()) if wk_df["wk_clean_residence_min"].notna().any() else 240.0
    meta = {
        "total_wk_rows": int(len(wk_df)),
        "valid_wk_intervals": int(wk_df["wk_valid_interval"].sum()),
        "invalid_wk_timestamp_typos": int(n_invalid_ts),
        "unique_kettles": sorted(wk_df["wk_id_clean"].dropna().unique().tolist()),
        "median_clean_wk_residence_min": round(med_res, 1),
    }
    return wk_df, meta


def compute_overlap_features(df: pd.DataFrame, wk_df: pd.DataFrame) -> pd.DataFrame:
    """Reconstruct exact per-batch ready-to-push timestamps and measure reactor + WK congestion."""
    # Merge WK interval metadata
    out = df.merge(
        wk_df[
            [
                "batch_no",
                "wk_id_clean",
                "wk_fill_start_ts",
                "wk_empty_ts",
                "wk_clean_residence_min",
                "wk_valid_interval",
            ]
        ],
        on="batch_no",
        how="left",
    )

    # Reconstruct batch end, push start, holding start (ready_to_push), and cooling start
    eff_end = []
    push_start = []
    ready_to_push = []
    cool_start = []

    for row in out.itertuples(index=False):
        s_ts = row.batch_start_time
        e_ts = row.batch_end_time
        act_m = row.actual_cycle_min
        hold_m = row.stage_batch_holding_min if pd.notna(row.stage_batch_holding_min) else 0.0
        push_m = row.stage_push_to_wk_min if pd.notna(row.stage_push_to_wk_min) else 35.0
        cool_m = row.stage_final_cooling_min if pd.notna(row.stage_final_cooling_min) else 135.0

        # Resolve effective batch end time
        if pd.notna(e_ts) and pd.notna(s_ts) and e_ts > s_ts and (e_ts - s_ts).total_seconds() < 48 * 3600:
            end_t = e_ts
        elif pd.notna(s_ts) and pd.notna(act_m) and 300 <= act_m <= 2880:
            end_t = s_ts + pd.Timedelta(minutes=float(act_m))
        else:
            end_t = pd.NaT

        if pd.notna(end_t):
            p_start = end_t - pd.Timedelta(minutes=float(push_m))
            r_ready = p_start - pd.Timedelta(minutes=float(hold_m))
            c_start = r_ready - pd.Timedelta(minutes=float(cool_m))
        else:
            p_start = r_ready = c_start = pd.NaT

        eff_end.append(end_t)
        push_start.append(p_start)
        ready_to_push.append(r_ready)
        cool_start.append(c_start)

    out["eff_end_ts"] = pd.to_datetime(eff_end)
    out["push_start_ts"] = pd.to_datetime(push_start)
    out["ready_to_push_ts"] = pd.to_datetime(ready_to_push)
    out["cool_start_ts"] = pd.to_datetime(cool_start)

    # Build valid WK occupancy interval list (excluding self batch)
    valid_wk = wk_df[wk_df["wk_valid_interval"] & wk_df["wk_fill_start_ts"].notna() & wk_df["wk_empty_ts"].notna()].copy()
    wk_intervals = list(
        zip(
            valid_wk["batch_no"].astype(str).tolist(),
            valid_wk["wk_id_clean"].fillna("").tolist(),
            valid_wk["wk_fill_start_ts"].tolist(),
            valid_wk["wk_empty_ts"].tolist(),
        )
    )

    # Pre-extract batch arrays for fast overlap counting
    b_nos = out["batch_no"].astype(str).tolist()
    r_nos = out["reactor_no"].astype(str).tolist()
    r_ready_list = out["ready_to_push_ts"].tolist()
    c_start_list = out["cool_start_ts"].tolist()
    p_start_list = out["push_start_ts"].tolist()
    e_end_list = out["eff_end_ts"].tolist()
    wk_assigned = out["wk_id_clean"].fillna(out["washing_kettle_id"].fillna("")).astype(str).str.upper().tolist()

    # Sort valid ready_to_push timestamps to compute inter-arrival spacing
    valid_ready_sorted = sorted(
        [(ts, idx) for idx, ts in enumerate(r_ready_list) if pd.notna(ts)],
        key=lambda x: x[0],
    )
    prev_ready_gap = [np.nan] * len(out)
    next_ready_gap = [np.nan] * len(out)
    for pos, (ts, idx) in enumerate(valid_ready_sorted):
        if pos > 0:
            prev_ready_gap[idx] = (ts - valid_ready_sorted[pos - 1][0]).total_seconds() / 60.0
        if pos + 1 < len(valid_ready_sorted):
            next_ready_gap[idx] = (valid_ready_sorted[pos + 1][0] - ts).total_seconds() / 60.0

    n_other_cool_hold = []
    n_other_pushing = []
    n_other_holding = []
    n_wk_occupied = []
    assigned_wk_busy = []
    assigned_wk_remaining_min = []

    n_all = len(out)
    for i in range(n_all):
        t = r_ready_list[i]
        if pd.isna(t):
            n_other_cool_hold.append(np.nan)
            n_other_pushing.append(np.nan)
            n_other_holding.append(np.nan)
            n_wk_occupied.append(np.nan)
            assigned_wk_busy.append(np.nan)
            assigned_wk_remaining_min.append(np.nan)
            continue

        c_cnt = 0
        h_cnt = 0
        p_cnt = 0
        for j in range(n_all):
            if i == j or r_nos[i] == r_nos[j]:
                continue
            cs, rr, ps, ee = c_start_list[j], r_ready_list[j], p_start_list[j], e_end_list[j]
            if pd.notna(cs) and pd.notna(ps) and cs <= t <= ps:
                c_cnt += 1
            if pd.notna(rr) and pd.notna(ps) and rr <= t <= ps:
                h_cnt += 1
            if pd.notna(ps) and pd.notna(ee) and ps <= t <= ee:
                p_cnt += 1

        occ_kettles: set[str] = set()
        my_wk = wk_assigned[i]
        my_busy = 0
        rem_min = 0.0
        for bno_w, wkid, w_s, w_e in wk_intervals:
            if bno_w == b_nos[i]:
                continue
            if w_s <= t <= w_e:
                occ_kettles.add(wkid or bno_w)
                if my_wk and wkid == my_wk:
                    my_busy = 1
                    rem_min = max(rem_min, (w_e - t).total_seconds() / 60.0)

        n_other_cool_hold.append(c_cnt)
        n_other_holding.append(h_cnt)
        n_other_pushing.append(p_cnt)
        n_wk_occupied.append(min(len(occ_kettles), 2))
        assigned_wk_busy.append(my_busy)
        assigned_wk_remaining_min.append(rem_min)

    out["prev_ready_gap_min"] = prev_ready_gap
    out["next_ready_gap_min"] = next_ready_gap
    out["n_other_rx_cooling_or_holding"] = n_other_cool_hold
    out["n_other_rx_holding"] = n_other_holding
    out["n_other_rx_pushing"] = n_other_pushing
    out["n_wk_occupied"] = n_wk_occupied
    out["assigned_wk_busy"] = assigned_wk_busy
    out["assigned_wk_remaining_min"] = assigned_wk_remaining_min
    out["ready_hour"] = out["ready_to_push_ts"].dt.hour
    out["is_holding_outlier_70m"] = (out["stage_batch_holding_min"] > 70.0).astype(int)

    # Human-readable stagger bucket
    out["stagger_bucket"] = pd.cut(
        out["prev_ready_gap_min"],
        bins=[-1, 60, 120, 240, 100000],
        labels=["<60m (Collision)", "60-120m (Tight)", "120-240m (Moderate)", ">240m (Well-Staggered)"],
    ).astype(str)
    out.loc[out["prev_ready_gap_min"].isna(), "stagger_bucket"] = "Unknown"

    return out


# ---------------------------------------------------------------------------
# Charts & Excel Helpers
# ---------------------------------------------------------------------------

def plot_overlap_and_stagger(df: pd.DataFrame, out_path: Path) -> None:
    sub = df.dropna(subset=["stage_batch_holding_min"]).copy()
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))

    # 1. Holding time by Washing Kettle occupancy (0, 1, 2)
    d1 = sub.dropna(subset=["n_wk_occupied"]).copy()
    d1["wk_occ_label"] = d1["n_wk_occupied"].astype(int).astype(str) + " WK Busy"
    order1 = ["0 WK Busy", "1 WK Busy", "2 WK Busy"]
    order1 = [o for o in order1 if o in d1["wk_occ_label"].unique()]
    sns.boxplot(data=d1, x="wk_occ_label", y="stage_batch_holding_min", order=order1, showfliers=False, palette="YlOrRd", ax=axes[0], hue="wk_occ_label", legend=False)
    # Annotate medians & outlier rates
    for idx, grp_lbl in enumerate(order1):
        vals = d1.loc[d1["wk_occ_label"] == grp_lbl, "stage_batch_holding_min"]
        pct70 = (vals > 70).mean() * 100
        axes[0].text(idx, vals.quantile(0.75) + 6, f"n={len(vals)}\nmed={vals.median():.0f}m\n>70m: {pct70:.0f}%", ha="center", fontsize=8, fontweight="bold")
    axes[0].set_title("Holding Time vs Washing Kettle Occupancy")
    axes[0].set_xlabel("Washing Kettles Occupied at Ready-to-Push")
    axes[0].set_ylabel("Batch Holding Time (min)")

    # 2. Holding time by Reactor Stagger Bucket (inter-arrival spacing)
    order2 = ["<60m (Collision)", "60-120m (Tight)", "120-240m (Moderate)", ">240m (Well-Staggered)"]
    d2 = sub[sub["stagger_bucket"].isin(order2)]
    sns.boxplot(data=d2, x="stagger_bucket", y="stage_batch_holding_min", order=order2, showfliers=False, palette="coolwarm_r", ax=axes[1], hue="stagger_bucket", legend=False)
    for idx, grp_lbl in enumerate(order2):
        vals = d2.loc[d2["stagger_bucket"] == grp_lbl, "stage_batch_holding_min"]
        if len(vals):
            pct70 = (vals > 70).mean() * 100
            axes[1].text(idx, vals.quantile(0.75) + 6, f"n={len(vals)}\nmed={vals.median():.0f}m\n>70m: {pct70:.0f}%", ha="center", fontsize=7.5, fontweight="bold")
    axes[1].set_title("Holding Time vs Reactor Finish Spacing")
    axes[1].set_xlabel("Minutes Since Previous Reactor Ready-to-Push")
    axes[1].set_ylabel("")
    axes[1].tick_params(axis="x", rotation=15)

    # 3. Assigned WK Busy vs Free × Cooling Mode
    d3 = sub.dropna(subset=["assigned_wk_busy", "final_cooling_mode"]).copy()
    d3["wk_state"] = np.where(d3["assigned_wk_busy"] == 1, "Target WK Busy", "Target WK Free")
    piv = d3.groupby(["final_cooling_mode", "wk_state"])["stage_batch_holding_min"].agg(["mean", "median", "count"]).reset_index()
    sns.barplot(data=piv, x="final_cooling_mode", y="mean", hue="wk_state", palette=["#2B6CB0", "#C53030"], ax=axes[2])
    axes[2].set_title("Mean Holding Time: Cooling Mode × Target WK State")
    axes[2].set_xlabel("Final Cooling Mode")
    axes[2].set_ylabel("Mean Holding Time (min)")
    axes[2].legend(title="Target WK State", fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_root_cause_pareto(cat_df: pd.DataFrame, out_path: Path) -> None:
    df_p = cat_df.sort_values("total_holding_hours", ascending=True)
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))

    y = np.arange(len(df_p))
    colors = ["#C53030" if c != "No_Comment" else "#718096" for c in df_p["category"]]
    bars = axes[0].barh(y, df_p["total_holding_hours"], color=colors, alpha=0.88)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(df_p["category"], fontsize=9)
    axes[0].set_xlabel("Total Holding Hours Lost")
    axes[0].set_title("Holding Hours Lost by Categorized Delay Reason")
    for bar, h, n in zip(bars, df_p["total_holding_hours"], df_p["n_batches"]):
        axes[0].text(h + 1.5, bar.get_y() + bar.get_height() / 2, f"{h:.0f}h (n={int(n)})", va="center", fontsize=8.5)
    axes[0].set_xlim(0, max(df_p["total_holding_hours"].max() * 1.25, 10))

    bars2 = axes[1].barh(y, df_p["median_holding_min"], color="#2B6CB0", alpha=0.85)
    axes[1].set_yticks(y)
    axes[1].set_yticklabels(df_p["category"], fontsize=9)
    axes[1].set_xlabel("Median Holding Time (min)")
    axes[1].set_title("Severity: Median Holding Time per Category")
    for bar, m in zip(bars2, df_p["median_holding_min"]):
        axes[1].text(m + 2.0, bar.get_y() + bar.get_height() / 2, f"{m:.0f}m", va="center", fontsize=8.5)
    axes[1].set_xlim(0, max(df_p["median_holding_min"].max() * 1.2, 20))

    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_congestion_timeline(df: pd.DataFrame, out_path: Path) -> None:
    sub = df.dropna(subset=["batch_start_time", "stage_batch_holding_min"]).sort_values("batch_start_time").copy()
    sub["week"] = sub["batch_start_time"].dt.to_period("W").dt.start_time

    wk_agg = (
        sub.groupby("week")
        .agg(
            n_batches=("batch_no", "count"),
            mean_holding=("stage_batch_holding_min", "mean"),
            pct_outlier=("is_holding_outlier_70m", lambda s: s.mean() * 100.0),
            pct_normal_push=("final_cooling_mode", lambda s: (s == "Normal Pushing").mean() * 100.0),
            pct_wk_busy=("assigned_wk_busy", lambda s: s.mean() * 100.0),
        )
        .reset_index()
    )

    fig, axes = plt.subplots(2, 1, figsize=(13, 7.2), sharex=True)
    axes[0].bar(wk_agg["week"], wk_agg["mean_holding"], width=4.5, color="#DD6B20", alpha=0.8, label="Weekly Mean Holding (min)")
    ax0r = axes[0].twinx()
    ax0r.plot(wk_agg["week"], wk_agg["pct_outlier"], color="#C53030", marker="o", lw=2.0, label="% Batches > 70m Holding")
    axes[0].set_ylabel("Mean Holding Time (min)")
    ax0r.set_ylabel("% High-Outlier Batches (>70 min)")
    axes[0].set_title("Weekly Holding Time Burden & High-Outlier Rate")
    lines1, labels1 = axes[0].get_legend_handles_labels()
    lines2, labels2 = ax0r.get_legend_handles_labels()
    axes[0].legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=8.5)

    axes[1].plot(wk_agg["week"], wk_agg["pct_normal_push"], marker="s", lw=2.0, color="#2B6CB0", label="% Normal Pushing (No Slurry Cooler)")
    axes[1].plot(wk_agg["week"], wk_agg["pct_wk_busy"], marker="^", lw=2.0, color="#805AD5", label="% Target Washing Kettle Busy at Ready-to-Push")
    axes[1].set_ylabel("Share of Batches (%)")
    axes[1].set_xlabel("Week Starting")
    axes[1].set_title("Weekly Congestion Drivers: Normal Pushing Rate vs Washing Kettle Overlap")
    axes[1].legend(loc="upper right", fontsize=8.5)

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
            elif isinstance(val, (int, np.integer)):
                ws.write_number(r_idx, c_idx, int(val))
            elif isinstance(val, (float, np.floating)):
                ws.write_number(r_idx, c_idx, round(float(val), 3))
            else:
                ws.write_string(r_idx, c_idx, str(val))
    for c_idx, col in enumerate(df.columns):
        width = max(len(str(col)), *(len(str(x)) for x in df[col].head(40))) if len(df) else len(str(col))
        ws.set_column(c_idx, c_idx, min(width + 3, 40))


# ---------------------------------------------------------------------------
# Main Phase 6 Pipeline
# ---------------------------------------------------------------------------

def run_holding_deepdive() -> None:
    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    master_pl = pl.read_parquet(MASTER_PATH)
    comments_pl = extract_fms_comments(cfg)

    merged_pl = master_pl.join(comments_pl, on=["batch_no", "reactor_no"], how="left")
    pdf = merged_pl.to_pandas().sort_values("batch_start_time").reset_index(drop=True)

    wk_df, wk_meta = extract_wk_intervals(cfg)
    enriched = compute_overlap_features(pdf, wk_df)

    # Save enriched Parquet for live marimo exploration
    OVERLAP_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    pl.from_pandas(enriched).write_parquet(OVERLAP_PARQUET)

    valid = enriched.dropna(subset=["stage_batch_holding_min"]).copy()
    total_holding_hrs = float(valid["stage_batch_holding_min"].sum() / 60.0)
    n_outliers = int((valid["stage_batch_holding_min"] > 70.0).sum())
    outlier_hrs = float(valid.loc[valid["stage_batch_holding_min"] > 70.0, "stage_batch_holding_min"].sum() / 60.0)

    def _agg_table(group_col: str) -> pd.DataFrame:
        sub = valid.dropna(subset=[group_col])
        agg = (
            sub.groupby(group_col)
            .agg(
                n_batches=("batch_no", "count"),
                mean_holding_min=("stage_batch_holding_min", "mean"),
                median_holding_min=("stage_batch_holding_min", "median"),
                p90_holding_min=("stage_batch_holding_min", lambda s: float(np.percentile(s, 90))),
                total_holding_hours=("stage_batch_holding_min", lambda s: float(s.sum() / 60.0)),
                pct_gt_70m=("is_holding_outlier_70m", lambda s: float(s.mean() * 100.0)),
            )
            .reset_index()
        )
        agg["share_of_total_holding_pct"] = (agg["total_holding_hours"] / max(total_holding_hrs, 1e-6)) * 100.0
        return agg

    by_wk_occ = _agg_table("n_wk_occupied")
    by_wk_busy = _agg_table("assigned_wk_busy")
    by_stagger = _agg_table("stagger_bucket")
    by_rx_overlap = _agg_table("n_other_rx_cooling_or_holding")
    by_cooling = _agg_table("final_cooling_mode")
    by_reactor = _agg_table("reactor_no")
    by_shift = _agg_table("shift")
    by_wk_id = _agg_table("wk_id_clean")

    # Root-cause comment Pareto (holding_comment_cat)
    cat_df = _agg_table("holding_comment_cat").rename(columns={"holding_comment_cat": "category"})
    cat_df = cat_df.sort_values("total_holding_hours", ascending=False).reset_index(drop=True)
    end_cat_df = _agg_table("endstage_comment_cat").rename(columns={"endstage_comment_cat": "category"})
    end_cat_df = end_cat_df.sort_values("total_holding_hours", ascending=False).reset_index(drop=True)

    # Statistical significance tests
    tests = {}
    g_free = valid.loc[valid["assigned_wk_busy"] == 0, "stage_batch_holding_min"]
    g_busy = valid.loc[valid["assigned_wk_busy"] == 1, "stage_batch_holding_min"]
    if len(g_free) >= 5 and len(g_busy) >= 5:
        tests["target_wk_busy_vs_free_mw_p"] = round(float(stats.mannwhitneyu(g_free, g_busy).pvalue), 6)

    g_slurry = valid.loc[valid["final_cooling_mode"] == "Slurry Cooler", "stage_batch_holding_min"]
    g_norm = valid.loc[valid["final_cooling_mode"] == "Normal Pushing", "stage_batch_holding_min"]
    if len(g_slurry) >= 5 and len(g_norm) >= 5:
        tests["cooling_mode_mw_p"] = round(float(stats.mannwhitneyu(g_slurry, g_norm).pvalue), 6)

    v_gap = valid[["prev_ready_gap_min", "stage_batch_holding_min"]].dropna()
    if len(v_gap) >= 20:
        r_gap, p_gap = stats.spearmanr(v_gap["prev_ready_gap_min"], v_gap["stage_batch_holding_min"])
        tests["stagger_gap_spearman_r"] = round(float(r_gap), 4)
        tests["stagger_gap_spearman_p"] = round(float(p_gap), 6)

    v_rem = valid.loc[valid["assigned_wk_busy"] == 1, ["assigned_wk_remaining_min", "stage_batch_holding_min"]].dropna()
    if len(v_rem) >= 10:
        r_rem, p_rem = stats.spearmanr(v_rem["assigned_wk_remaining_min"], v_rem["stage_batch_holding_min"])
        tests["wk_remaining_time_spearman_r"] = round(float(r_rem), 4)
        tests["wk_remaining_time_spearman_p"] = round(float(p_rem), 6)

    # Counterfactual capacity recovery estimate (83-day span -> annualized/monthly rate)
    span_days = max(
        (valid["batch_start_time"].max() - valid["batch_start_time"].min()).total_seconds() / 86400.0, 1.0
    )
    months_observed = span_days / 30.0
    med_slurry_hold = float(g_slurry.median()) if len(g_slurry) else 5.0
    mean_slurry_hold = float(g_slurry.mean()) if len(g_slurry) else 24.5
    mean_norm_hold = float(g_norm.mean()) if len(g_norm) else 149.4

    # 1. Recoverable holding hours if Normal Pushing batches shifted to Slurry Cooler holding rate
    rec_hrs_cooling_hold = float(len(g_norm) * max(mean_norm_hold - mean_slurry_hold, 0.0) / 60.0)
    # 2. Recoverable cooling hours too (~123m/batch) from shifting Normal Pushing -> Slurry Cooler
    norm_cool_vals = valid.loc[valid["final_cooling_mode"] == "Normal Pushing", "stage_final_cooling_min"].dropna()
    slur_cool_vals = valid.loc[valid["final_cooling_mode"] == "Slurry Cooler", "stage_final_cooling_min"].dropna()
    rec_hrs_cooling_stage = float(len(norm_cool_vals) * max(norm_cool_vals.mean() - slur_cool_vals.mean(), 0.0) / 60.0)
    # 3. Recoverable holding hours on Slurry Cooler batches if WK busy/collision excess (>15m) is eliminated
    slur_excess_hrs = float(np.maximum(g_slurry - 15.0, 0.0).sum() / 60.0)

    avg_cycle_hrs = float(valid["actual_cycle_min"].dropna().median() / 60.0)
    impact_df = pd.DataFrame(
        [
            {
                "Lever": "Shift Normal Pushing -> Slurry Cooler (Holding Savings)",
                "Hours_Saved_Observed_Period": rec_hrs_cooling_hold,
                "Hours_Saved_Per_Month": rec_hrs_cooling_hold / months_observed,
                "Equiv_Extra_Batches_Per_Month": (rec_hrs_cooling_hold / months_observed) / avg_cycle_hrs,
            },
            {
                "Lever": "Shift Normal Pushing -> Slurry Cooler (Cooling Stage Savings)",
                "Hours_Saved_Observed_Period": rec_hrs_cooling_stage,
                "Hours_Saved_Per_Month": rec_hrs_cooling_stage / months_observed,
                "Equiv_Extra_Batches_Per_Month": (rec_hrs_cooling_stage / months_observed) / avg_cycle_hrs,
            },
            {
                "Lever": "Eliminate Excess Holding (>15m) on Slurry Cooler Batches (WK Staggering)",
                "Hours_Saved_Observed_Period": slur_excess_hrs,
                "Hours_Saved_Per_Month": slur_excess_hrs / months_observed,
                "Equiv_Extra_Batches_Per_Month": (slur_excess_hrs / months_observed) / avg_cycle_hrs,
            },
        ]
    )

    # Generate static charts
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    plot_overlap_and_stagger(enriched, CHARTS_DIR / "07_holding_by_overlap_and_stagger.png")
    plot_root_cause_pareto(cat_df, CHARTS_DIR / "08_holding_root_cause_pareto.png")
    plot_congestion_timeline(enriched, CHARTS_DIR / "09_reactor_wk_congestion_timeline.png")

    # Export Excel report
    REPORT_XLSX.parent.mkdir(parents=True, exist_ok=True)
    wb = xlsxwriter.Workbook(str(REPORT_XLSX))
    hdr_fmt = wb.add_format({"bold": True, "bg_color": "#1F4E78", "font_color": "#FFFFFF", "border": 1})
    _write_df(wb, "Capacity_Recovery_Impact", impact_df, hdr_fmt)
    _write_df(wb, "By_WK_Occupancy", by_wk_occ, hdr_fmt)
    _write_df(wb, "By_Target_WK_Busy", by_wk_busy, hdr_fmt)
    _write_df(wb, "By_Reactor_Stagger", by_stagger, hdr_fmt)
    _write_df(wb, "By_Concurrent_Reactors", by_rx_overlap, hdr_fmt)
    _write_df(wb, "By_Cooling_Mode", by_cooling, hdr_fmt)
    _write_df(wb, "By_Reactor_and_WK", pd.concat([by_reactor.rename(columns={"reactor_no": "group"}), by_wk_id.rename(columns={"wk_id_clean": "group"})], ignore_index=True), hdr_fmt)
    _write_df(wb, "Holding_Comment_Pareto", cat_df, hdr_fmt)
    _write_df(wb, "All_EndStage_Comments", end_cat_df, hdr_fmt)
    _write_df(wb, "By_Shift", by_shift, hdr_fmt)
    wb.close()

    # Safe aggregate JSON summary (NO raw rows or raw comment strings)
    summary = {
        "overview": {
            "n_batches_with_holding": int(len(valid)),
            "span_days": round(span_days, 1),
            "total_holding_hours_lost": round(total_holding_hrs, 1),
            "n_outliers_gt_70m": n_outliers,
            "outlier_share_of_holding_hours_pct": round(outlier_hrs / max(total_holding_hrs, 1e-6) * 100.0, 1),
            "wk_interval_audit": wk_meta,
        },
        "statistical_tests": tests,
        "by_wk_occupancy": by_wk_occ.round(2).to_dict(orient="records"),
        "by_target_wk_busy": by_wk_busy.round(2).to_dict(orient="records"),
        "by_reactor_stagger": by_stagger.round(2).to_dict(orient="records"),
        "by_cooling_mode": by_cooling.round(2).to_dict(orient="records"),
        "by_wk_id": by_wk_id.round(2).to_dict(orient="records"),
        "holding_comment_categories": cat_df.round(2).to_dict(orient="records"),
        "capacity_recovery_impact": impact_df.round(2).to_dict(orient="records"),
    }
    SUMMARY_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(f"Phase 6 complete -> {OVERLAP_PARQUET} ({len(enriched)} rows x {enriched.shape[1]} cols)")
    print(f"Total holding time lost: {total_holding_hrs:.1f} hrs across {len(valid)} batches ({n_outliers} >70m outliers = {outlier_hrs/max(total_holding_hrs,1e-6)*100:.1f}% of all holding hrs)")
    print(f"WK intervals parsed: {wk_meta['valid_wk_intervals']}/{wk_meta['total_wk_rows']} valid (kettles={wk_meta['unique_kettles']}, median clean residence={wk_meta['median_clean_wk_residence_min']}m)")
    print(f"Statistical tests: {tests}")
    print(f"Reports written: {REPORT_XLSX}, {SUMMARY_JSON}, and 3 charts in {CHARTS_DIR}/")


if __name__ == "__main__":
    run_holding_deepdive()
