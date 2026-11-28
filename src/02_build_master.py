"""Build the cleaned batch-level master dataset from raw EPS Excel workbooks.

Reads raw sheets defined in config/process_config.yaml, standardizes batch/reactor keys,
converts all Excel durations/times/day-fractions into float64 decimal minutes, joins
process + stage durations + QC + utility time-window context, and emits:
  - data/processed/master_batches.parquet
  - data/quality_summary.json         (safe metadata only, no raw rows)
  - outputs/reports/data_quality.xlsx (formatted executive audit workbook)
"""

from __future__ import annotations

import datetime as dt
import json
import math
import re
from pathlib import Path
from typing import Any

import openpyxl
import polars as pl
import xlsxwriter
import yaml

CONFIG_PATH = Path("config/process_config.yaml")
RAW_DIR = Path("data/raw")
PROCESSED_OUT = Path("data/processed/master_batches.parquet")
QUALITY_JSON_OUT = Path("data/quality_summary.json")
QUALITY_XLSX_OUT = Path("outputs/reports/data_quality.xlsx")

HMS_RE = re.compile(r"^\s*([+-])?\s*(\d{1,4}):(\d{1,2})(?::(\d{1,2}(?:\.\d+)?))?\s*$")
NUM_EXTRACT_RE = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)")
REACTOR_RE = re.compile(r"(?:rx|r)?\s*[-_ ]*0*(\d+)", re.IGNORECASE)
BATCH_DIGITS_RE = re.compile(r"^\s*0*(\d+)(?:\.0+)?\s*$")


# ---------------------------------------------------------------------------
# Normalization & Parsing Helpers
# ---------------------------------------------------------------------------

def _clean_str(val: Any) -> str | None:
    if val is None:
        return None
    s = re.sub(r"\s+", " ", str(val)).strip()
    if not s or s.lower() in {"none", "nan", "nat", "null", "n/a", "na", "-", "--"}:
        return None
    return s


def normalize_batch_no(val: Any) -> str | None:
    """Canonicalize Batch No across float/int/string representations (e.g. 2370.0 -> '2370')."""
    if val is None:
        return None
    if isinstance(val, bool):
        return None
    if isinstance(val, int):
        return str(val) if val > 0 else None
    if isinstance(val, float):
        if math.isnan(val) or math.isinf(val) or val <= 0:
            return None
        if abs(val - round(val)) < 1e-6:
            return str(int(round(val)))
        return str(val)
    s = _clean_str(val)
    if s is None:
        return None
    m = BATCH_DIGITS_RE.match(s)
    if m:
        num = int(m.group(1))
        return str(num) if num > 0 else None
    # Keep alphanumeric batch IDs uppercase without extra whitespace
    return s.upper()


def normalize_reactor_no(val: Any) -> str | None:
    """Canonicalize reactor identifiers (e.g. 'R-01', 'R1', 'r 1', '1' -> 'R1')."""
    s = _clean_str(val)
    if s is None:
        return None
    m = REACTOR_RE.fullmatch(s)
    if m:
        return f"R{int(m.group(1))}"
    # Try prefix match like 'R-02 (old)'
    m2 = re.match(r"^(?:rx|r)\s*[-_ ]*0*(\d+)\b", s, re.IGNORECASE)
    if m2:
        return f"R{int(m2.group(1))}"
    return s.upper()


def parse_float(val: Any) -> float | None:
    """Parse numeric value cleanly; handles stray units/whitespace safely."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        f = float(val)
        return None if (math.isnan(f) or math.isinf(f)) else f
    s = _clean_str(val)
    if s is None:
        return None
    s_clean = s.replace(",", "")
    try:
        f = float(s_clean)
        return None if (math.isnan(f) or math.isinf(f)) else f
    except ValueError:
        m = NUM_EXTRACT_RE.search(s_clean)
        if m:
            f = float(m.group(0))
            return None if (math.isnan(f) or math.isinf(f)) else f
        return None


def parse_duration_to_minutes(val: Any) -> float | None:
    """Convert Excel timedelta, time, day-fraction float, or HH:MM:SS string into decimal minutes."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, dt.timedelta):
        return val.total_seconds() / 60.0
    if isinstance(val, dt.time):
        return (val.hour * 3600 + val.minute * 60 + val.second + val.microsecond / 1e6) / 60.0
    if isinstance(val, dt.datetime):
        # Excel sometimes stores durations >24h as 1899-12-31 / 1900-01-01 datetimes
        if val.year in (1899, 1900):
            base = dt.datetime(1899, 12, 30)
            return (val - base).total_seconds() / 60.0
        return (val.hour * 3600 + val.minute * 60 + val.second) / 60.0
    if isinstance(val, (int, float)):
        f = float(val)
        if math.isnan(f) or math.isinf(f):
            return None
        # Excel serial day fractions (typical duration 0..3 days = 0..4320 min)
        if abs(f) <= 3.5:
            return f * 1440.0
        # Larger values are likely already minutes
        return f
    s = _clean_str(val)
    if s is None:
        return None
    m = HMS_RE.match(s)
    if m:
        sign = -1.0 if m.group(1) == "-" else 1.0
        h = int(m.group(2))
        mins = int(m.group(3))
        sec = float(m.group(4)) if m.group(4) else 0.0
        return sign * (h * 60.0 + mins + sec / 60.0)
    # Handle strings like "1 day, 2:15:00"
    day_m = re.match(r"^\s*([+-]?\d+)\s+days?,\s*(\d+):(\d+):(\d+(?:\.\d+)?)\s*$", s)
    if day_m:
        days = int(day_m.group(1))
        h, mins, sec = int(day_m.group(2)), int(day_m.group(3)), float(day_m.group(4))
        total_sec = days * 86400 + (h * 3600 + mins * 60 + sec)
        return total_sec / 60.0
    return None


def parse_datetime(val: Any) -> dt.datetime | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, dt.datetime):
        return val.replace(tzinfo=None)
    if isinstance(val, dt.date):
        return dt.datetime(val.year, val.month, val.day)
    if isinstance(val, (int, float)):
        f = float(val)
        if not math.isnan(f) and 20000 < f < 70000:
            return dt.datetime(1899, 12, 30) + dt.timedelta(days=f)
        return None
    s = _clean_str(val)
    if s is None:
        return None
    for fmt in (
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M:%S.%f",
        "%Y-%m-%d %H:%M",
        "%Y-%m-%d",
        "%d/%m/%Y %H:%M:%S",
        "%d/%m/%Y %H:%M",
        "%d/%m/%Y",
        "%m/%d/%Y %H:%M:%S",
        "%m/%d/%Y %H:%M",
        "%m/%d/%Y",
        "%d-%m-%Y %H:%M:%S",
        "%d-%m-%Y %H:%M",
        "%d-%m-%Y",
    ):
        try:
            return dt.datetime.strptime(s, fmt)
        except ValueError:
            continue
    return None


def combine_date_and_time(date_val: Any, time_val: Any) -> dt.datetime | None:
    d = parse_datetime(date_val)
    if d is None:
        return None
    if time_val is None:
        return d
    if isinstance(time_val, dt.datetime):
        return dt.datetime(d.year, d.month, d.day, time_val.hour, time_val.minute, time_val.second)
    if isinstance(time_val, dt.time):
        return dt.datetime(d.year, d.month, d.day, time_val.hour, time_val.minute, time_val.second)
    if isinstance(time_val, dt.timedelta):
        return dt.datetime(d.year, d.month, d.day) + time_val
    if isinstance(time_val, (int, float)) and 0.0 <= float(time_val) < 1.0:
        return dt.datetime(d.year, d.month, d.day) + dt.timedelta(days=float(time_val))
    s = _clean_str(time_val)
    if s:
        m = HMS_RE.match(s)
        if m:
            h, mins = int(m.group(2)), int(m.group(3))
            sec = int(float(m.group(4))) if m.group(4) else 0
            if 0 <= h < 24 and 0 <= mins < 60:
                return dt.datetime(d.year, d.month, d.day, h, mins, min(sec, 59))
    return d


# ---------------------------------------------------------------------------
# Excel Loading (fastexcel first, openpyxl fallback, preserving exact headers)
# ---------------------------------------------------------------------------

def load_sheet_records(
    workbook_name: str, sheet_name: str, header_row: int = 0
) -> tuple[list[str], list[dict[str, Any]], str]:
    """Load an Excel sheet into clean column names and Python row dicts."""
    path = RAW_DIR / workbook_name
    try:
        df = pl.read_excel(
            path,
            sheet_name=sheet_name,
            engine="calamine",
            read_options={"header_row": header_row},
        )
        headers = [re.sub(r"\s+", " ", c).strip() for c in df.columns]
        if headers != list(df.columns):
            # Deduplicate after whitespace normalization
            seen: dict[str, int] = {}
            deduped = []
            for h in headers:
                cnt = seen.get(h, 0)
                seen[h] = cnt + 1
                deduped.append(h if cnt == 0 else f"{h}_{cnt}")
            df = df.rename(dict(zip(df.columns, deduped)))
            headers = deduped
        return headers, df.to_dicts(), "fastexcel"
    except Exception:
        wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
        try:
            ws = wb[sheet_name]
            rows = list(ws.iter_rows(min_row=header_row + 1, values_only=True))
        finally:
            wb.close()
        if not rows:
            return [], [], "openpyxl"
        raw_headers = rows[0]
        seen = {}
        headers = []
        for idx, h in enumerate(raw_headers):
            base = re.sub(r"\s+", " ", str(h)).strip() if h is not None and str(h).strip() else f"__UNNAMED__{idx}"
            cnt = seen.get(base, 0)
            seen[base] = cnt + 1
            headers.append(base if cnt == 0 else f"{base}_{cnt}")
        records = []
        n_cols = len(headers)
        for r in rows[1:]:
            rec = {headers[i]: (r[i] if i < len(r) else None) for i in range(n_cols)}
            records.append(rec)
        return headers, records, "openpyxl"


def _get_col(rec: dict[str, Any], *candidates: str) -> Any:
    for c in candidates:
        if c in rec and rec[c] is not None:
            return rec[c]
    return None


# ---------------------------------------------------------------------------
# Sheet Extractors
# ---------------------------------------------------------------------------

def extract_fms(cfg: dict[str, Any]) -> tuple[pl.DataFrame, dict[str, Any]]:
    s = cfg["workbooks"]["sheets"]["fms"]
    _, records, engine = load_sheet_records(s["workbook"], s["sheet"], s["header_row"])

    rows = []
    skipped_empty = 0
    for rec in records:
        batch_no = normalize_batch_no(_get_col(rec, "Batch No"))
        if batch_no is None:
            skipped_empty += 1
            continue
        reactor_no = normalize_reactor_no(_get_col(rec, "Reactor"))
        start_dt = parse_datetime(_get_col(rec, "Start Time")) or parse_datetime(_get_col(rec, "Date"))
        end_dt = parse_datetime(_get_col(rec, "End Time"))
        actual_min = parse_duration_to_minutes(_get_col(rec, "Actual Time"))
        std_min = parse_duration_to_minutes(_get_col(rec, "Standard Time"))
        diff_min = parse_duration_to_minutes(_get_col(rec, "Difference"))

        rows.append(
            {
                "batch_no": batch_no,
                "reactor_no": reactor_no,
                "batch_start_time": start_dt,
                "batch_end_time": end_dt,
                "batch_date": parse_datetime(_get_col(rec, "Date")),
                "shift": _clean_str(_get_col(rec, "Shift")),
                "beads_type": _clean_str(_get_col(rec, "Beads Type")),
                "batch_type": _clean_str(_get_col(rec, "Batch Type")),
                "operator_start": _clean_str(_get_col(rec, "Operator Name")),
                "shift_incharge_start": _clean_str(_get_col(rec, "Shift Incharge Name")),
                "washing_kettle_id": _clean_str(_get_col(rec, "Washing kettle")),
                "final_cooling_mode": _clean_str(_get_col(rec, "Final Cooling By")),
                # Pre-batch controllable recipe chemicals
                "chem_dm_water_fix": parse_float(_get_col(rec, "DM Water (Fix)")),
                "chem_4a_1st_fix": parse_float(_get_col(rec, "4A-1st(sodium dodecyl benzeneslfonate) (Fix)")),
                "chem_5h_fix": parse_float(_get_col(rec, "5H(Sodium Sulphate) (Fix)")),
                "chem_5t_1st_var": parse_float(_get_col(rec, "5T-1st(Try Calcium Phosphate) Variable")),
                "chem_sm_monomer": parse_float(_get_col(rec, "SM(Styrene Monomor)")),
                "chem_6a_bpo75": parse_float(_get_col(rec, "6A(Benzoyl peroxide-75)")),
                "chem_6b_tbpb": parse_float(_get_col(rec, "6B(Tert-Butyl Peroxy Benzoate)")),
                "chem_8d_polywax": parse_float(_get_col(rec, "8D(Polywax-1000)")),
                "chem_8d_sasol_wax": parse_float(_get_col(rec, "8D Sasol wax instrad of polywax")),
                "chem_8d1_viscowax": parse_float(_get_col(rec, "8D-1(Viscowax)")),
                "chem_3d_triglyceride": parse_float(_get_col(rec, "3D(Triglyceride)")),
                "chem_10d_perkadox": parse_float(_get_col(rec, "10D(Perkadox BC-FF)")),
                "chem_5g_sodium_bisulfite": parse_float(_get_col(rec, "5G(Sodium bisulfite)")),
                "chem_10h_brominated_sp": parse_float(_get_col(rec, "10H(Brominated styrene polymer)")),
                "chem_5p": parse_float(_get_col(rec, "5P")),
                "chem_amsd": parse_float(_get_col(rec, "AMSD")),
                "chem_5g_90c_add": parse_float(_get_col(rec, "5G")),
                "chem_4a_2nd_kg": parse_float(_get_col(rec, "4A-2nd(sodium dodecyl benzeneslfonate) (KG)")),
                "chem_5t_2nd_kg": parse_float(_get_col(rec, "5T-2nd(Try Calcium Phosphate) (KG)")),
                "chem_9b_pentane_kg": parse_float(_get_col(rec, "9B(Pentane) (KG)")),
                # Mid-batch corrective / intervention columns
                "interv_cc3": parse_float(_get_col(rec, "CC3")),
                "interv_5t_1st_solid": parse_float(_get_col(rec, "5T-1st(Try Calcium Phosphate) { Solid }")),
                "interv_5t_1st_liquid": parse_float(_get_col(rec, "5T-1st(Try Calcium Phosphate) {liquid}")),
                "pushing_temp_slurry_c": parse_float(_get_col(rec, "pushing Tmp")),
                "pushing_temp_normal_c": parse_float(_get_col(rec, "pushing Tmp_1")),
                "fms_temp_60_to_90_c": parse_float(_get_col(rec, "Tmp.")),
                "fms_temp_5g_add_c": parse_float(_get_col(rec, "TMP")),
                # Stage steam pressure readings from FMS
                "fms_steam_dcs_60_90": parse_float(_get_col(rec, "STEAM PRESSURE DCS IN KG")),
                "fms_steam_prv_60_90": parse_float(_get_col(rec, "Steam Pressure Before Prv")),
                "fms_steam_dcs_90_60m": parse_float(_get_col(rec, "STEAM PRESSURE DCS IN KG_1")),
                "fms_steam_dcs_90_120m": parse_float(_get_col(rec, "STEAM PRESSURE DCS IN KG_2")),
                "fms_steam_dcs_90_180m": parse_float(_get_col(rec, "STEAM PRESSURE DCS IN KG_3")),
                "fms_steam_dcs_bead_growth": parse_float(_get_col(rec, "STEAM PRESSURE DCS IN KG_4")),
                "fms_steam_dcs_2nd_heat": parse_float(_get_col(rec, "STEAM PRESSURE DCS IN KG_5")),
                "fms_steam_dcs_3rd_heat": parse_float(_get_col(rec, "STEAM PRESSURE DCS IN KG_6")),
                "fms_steam_dcs_maint_121": parse_float(_get_col(rec, "STEAM PRESSURE DCS IN KG_7")),
                "fms_steam_dcs_cool_slurry": parse_float(_get_col(rec, "STEAM PRESSURE DCS IN KG_8")),
                "fms_steam_dcs_cool_normal": parse_float(_get_col(rec, "STEAM PRESSURE DCS IN KG_9")),
                # Changeover & total cycle durations (decimal minutes)
                "batch_changeover_min": parse_duration_to_minutes(_get_col(rec, "Batch Change Over Time")),
                "rx_changeover_min": parse_duration_to_minutes(_get_col(rec, "RX Change Over Time")),
                "standard_cycle_min": std_min,
                "actual_cycle_min": actual_min,
                "cycle_diff_min": diff_min,
            }
        )

    df = pl.DataFrame(rows, infer_schema_length=None)
    n_before = df.height
    dup_key = int(df.height - df.select(["batch_no", "reactor_no"]).n_unique())
    dup_batch_only = int(df.height - df.select(["batch_no"]).n_unique())
    df = df.sort("batch_start_time", nulls_last=True).unique(
        subset=["batch_no", "reactor_no"], keep="last", maintain_order=True
    )

    # Calendar context features derived strictly from batch_start_time
    df = df.with_columns(
        [
            pl.col("batch_start_time").dt.hour().alias("batch_start_hour"),
            pl.col("batch_start_time").dt.weekday().alias("batch_start_dow"),
            pl.col("batch_start_time").dt.month().alias("batch_start_month"),
        ]
    )

    meta = {
        "engine": engine,
        "raw_rows": len(records),
        "skipped_blank_rows": skipped_empty,
        "parsed_rows": n_before,
        "duplicate_batch_reactor_keys": dup_key,
        "duplicate_batch_only_keys": dup_batch_only,
        "final_rows": df.height,
    }
    return df, meta


def extract_log_wk(cfg: dict[str, Any]) -> tuple[pl.DataFrame, dict[str, Any]]:
    s = cfg["workbooks"]["sheets"]["log_wk"]
    _, records, engine = load_sheet_records(s["workbook"], s["sheet"], s["header_row"])

    stage_map = {
        "stage_dm_water_charge_min": "Dm Water Charging",
        "stage_dm_chem_charge_min": "Dm water chemical charging",
        "stage_agitator_ph_min": "Reactor Agitator Start And Stop For Sample Collection And Ph Checking",
        "stage_sm_charge_min": "SM Charging",
        "stage_sm_chem_charge_min": "Sm chemical charging",
        "stage_heat_60_to_90_min": "60 °C to 90 °C",
        "stage_hold_90_60m_min": "90 °C (After 60 mins)",
        "stage_add_5g_min": "Add {5G BP(850GM)} Chemical",
        "stage_bead_growth_120m_min": "Maintaining 90 °C at Beard Growth (After 120 mins)",
        "stage_bead_growth_180m_min": "Maintaining 90 °C at Beard Growth (After 180 mins)",
        "stage_bead_growth_hardening_min": "90 °C (After full Bead Growth Formation) & Harding",
        "stage_manhole_boxup_min": "Reactor Manhole Box up Complete Time",
        "stage_pentane_charge_min": "Charge PENTANE from V-3002",
        "stage_heat_90_to_108_min": "2nd Heating 90°C to 108°C Total Time",
        "stage_heat_108_to_121_min": "3rd Heating 108°C to 121.5°C",
        "stage_maintain_121_min": "Maintain 121.5°C",
        "stage_cool_slurry_min": "Final Cooling 121,5°C to 70°C (By Slurry Cooler)",
        "stage_cool_normal_min": "Final Cooling 121.5°C to 47°C (By Normal Pushing)",
        "stage_batch_holding_min": "Batch Holding Time",
        "stage_push_to_wk_min": "Reactor batch pushing to washing kettle thure Slurry Cooler",
    }

    rows = []
    for rec in records:
        batch_no = normalize_batch_no(_get_col(rec, "Batch No"))
        if batch_no is None:
            continue
        out: dict[str, Any] = {
            "batch_no": batch_no,
            "log_wk_time": parse_datetime(_get_col(rec, "Time")),
            "log_wk_status": _clean_str(_get_col(rec, "Current Status")),
        }
        stage_vals = []
        for dst, src in stage_map.items():
            val = parse_duration_to_minutes(_get_col(rec, src))
            out[dst] = val
            if val is not None and val >= 0:
                stage_vals.append(val)
        out["sum_stage_min"] = sum(stage_vals) if stage_vals else None
        rows.append(out)

    df = pl.DataFrame(rows, infer_schema_length=None)
    dup = int(df.height - df.select(["batch_no"]).n_unique())
    df = df.sort("log_wk_time", nulls_last=True).unique(subset=["batch_no"], keep="last", maintain_order=True)
    return df, {"engine": engine, "parsed_rows": len(rows), "duplicate_keys": dup, "final_rows": df.height}


def extract_reactor_qc(cfg: dict[str, Any]) -> tuple[pl.DataFrame, dict[str, Any]]:
    s = cfg["workbooks"]["sheets"]["reactor_qc"]
    _, records, engine = load_sheet_records(s["workbook"], s["sheet"], s["header_row"])

    rows = []
    for rec in records:
        batch_no = normalize_batch_no(_get_col(rec, "Reactor Batch No"))
        if batch_no is None:
            continue
        rows.append(
            {
                "batch_no": batch_no,
                "reactor_no": normalize_reactor_no(_get_col(rec, "Reactor No")),
                "qc_timestamp": parse_datetime(_get_col(rec, "Timestamp")),
                "qc_eps_bead_type": _clean_str(_get_col(rec, "EPS Bead Type")),
                "qc_pentane_pct": parse_float(_get_col(rec, "Pentane %")),
                "qc_size_gt_1_7": parse_float(_get_col(rec, "Size > 1.7")),
                "qc_size_gt_1_25": parse_float(_get_col(rec, "Size > 1.25")),
                "qc_size_gt_1_00": parse_float(_get_col(rec, "Size > 1.00")),
                "qc_size_gt_0_85": parse_float(_get_col(rec, "Size > 0.85")),
                "qc_size_gt_0_71": parse_float(_get_col(rec, "Size > 0.71")),
                "qc_size_gt_0_60": parse_float(_get_col(rec, "Size > 0.600")),
                "qc_size_gt_0_50": parse_float(_get_col(rec, "Size > 0.50")),
                "qc_size_gt_0_425": parse_float(_get_col(rec, "Size > 0.425")),
                "qc_size_gt_0_21": parse_float(_get_col(rec, "Size > 0.21")),
                "qc_size_lt_0_21": parse_float(_get_col(rec, "Size < 0.21")),
                "qc_powder": parse_float(_get_col(rec, "Powder")),
                "qc_odd_shapes": parse_float(_get_col(rec, "Odd Shapes")),
                "qc_mbs": parse_float(_get_col(rec, "MBS")),
                "qc_density": parse_float(_get_col(rec, "Density")),
                "qc_molecular_wt": parse_float(_get_col(rec, "Molecular Wt.")),
                "qc_rmtv": parse_float(_get_col(rec, "RMTV")),
                "qc_yield_221": parse_float(_get_col(rec, "221 (1.25 - 2.0 mm)")),
                "qc_yield_321": parse_float(_get_col(rec, "321 (1.00 - 1.18 mm)")),
                "qc_yield_422": parse_float(_get_col(rec, "422 (0.71 - 1.00 mm)")),
                "qc_yield_522": parse_float(_get_col(rec, "522 (0.42 - 0.71 mm)")),
                "qc_yield_624": parse_float(_get_col(rec, "624 (0.30 - 0.60 mm)")),
            }
        )

    df = pl.DataFrame(rows, infer_schema_length=None)
    dup = int(df.height - df.select(["batch_no", "reactor_no"]).n_unique())
    df = df.sort("qc_timestamp", nulls_last=True).unique(
        subset=["batch_no", "reactor_no"], keep="last", maintain_order=True
    )
    return df, {"engine": engine, "parsed_rows": len(rows), "duplicate_keys": dup, "final_rows": df.height}


def extract_before_boxup(cfg: dict[str, Any]) -> tuple[pl.DataFrame, dict[str, Any]]:
    s = cfg["workbooks"]["sheets"]["before_boxup"]
    _, records, engine = load_sheet_records(s["workbook"], s["sheet"], s["header_row"])

    rows = []
    for rec in records:
        batch_no = normalize_batch_no(_get_col(rec, "Reactor Batch No"))
        if batch_no is None:
            continue
        rows.append(
            {
                "batch_no": batch_no,
                "reactor_no": normalize_reactor_no(_get_col(rec, "Reactor No")),
                "boxup_timestamp": parse_datetime(_get_col(rec, "Timestamp")),
                "boxup_mbs": parse_float(_get_col(rec, "MBS")),
                "boxup_powder": parse_float(_get_col(rec, "Powder")),
                "boxup_odd_shapes": parse_float(_get_col(rec, "Odd Shapes")),
                "boxup_size_gt_1_25": parse_float(_get_col(rec, "Size > 1.25")),
                "boxup_size_gt_1_00": parse_float(_get_col(rec, "Size > 1.00")),
                "boxup_size_gt_0_85": parse_float(_get_col(rec, "Size > 0.85")),
                "boxup_size_gt_0_71": parse_float(_get_col(rec, "Size > 0.71")),
                "boxup_size_gt_0_60": parse_float(_get_col(rec, "Size > 0.600")),
            }
        )

    df = pl.DataFrame(rows, infer_schema_length=None)
    dup = int(df.height - df.select(["batch_no", "reactor_no"]).n_unique())
    df = df.sort("boxup_timestamp", nulls_last=True).unique(
        subset=["batch_no", "reactor_no"], keep="last", maintain_order=True
    )
    return df, {"engine": engine, "parsed_rows": len(rows), "duplicate_keys": dup, "final_rows": df.height}


def extract_pentane_reactor(cfg: dict[str, Any]) -> tuple[pl.DataFrame, dict[str, Any]]:
    s = cfg["workbooks"]["sheets"]["pentane_reactor"]
    _, records, engine = load_sheet_records(s["workbook"], s["sheet"], s["header_row"])

    rows = []
    for rec in records:
        batch_no = normalize_batch_no(_get_col(rec, "Batch No"))
        if batch_no is None:
            continue
        rows.append(
            {
                "batch_no": batch_no,
                "reactor_no": normalize_reactor_no(_get_col(rec, "Reactor No")),
                "pentane_form_ts": parse_datetime(_get_col(rec, "Timestamp")) or parse_datetime(_get_col(rec, "Date")),
                "rx_pentane_content_pct": parse_float(_get_col(rec, "Pentane Content (%)")),
                "rx_pentane_actual_val": parse_float(_get_col(rec, "Actual Value")),
            }
        )

    df = pl.DataFrame(rows, infer_schema_length=None)
    dup = int(df.height - df.select(["batch_no", "reactor_no"]).n_unique())
    df = df.sort("pentane_form_ts", nulls_last=True).unique(
        subset=["batch_no", "reactor_no"], keep="last", maintain_order=True
    )
    return df, {"engine": engine, "parsed_rows": len(rows), "duplicate_keys": dup, "final_rows": df.height}


def extract_after_lotting(cfg: dict[str, Any]) -> tuple[pl.DataFrame, dict[str, Any]]:
    s = cfg["workbooks"]["sheets"]["after_lotting"]
    _, records, engine = load_sheet_records(s["workbook"], s["sheet"], s["header_row"])

    rows = []
    for rec in records:
        batch_no = normalize_batch_no(_get_col(rec, "Reactor B.No"))
        if batch_no is None:
            continue
        rows.append(
            {
                "batch_no": batch_no,
                "reactor_no": normalize_reactor_no(_get_col(rec, "Reactor No")),
                "lot_pentane_pct": parse_float(_get_col(rec, "Pentane %")),
                "lot_density_gpl": parse_float(_get_col(rec, "Density(gpl)")),
                "lot_molecular_wt": parse_float(_get_col(rec, "Molecular Wt.")),
                "lot_rmtv_ppm": parse_float(_get_col(rec, "RMTV(ppm)")),
                "lot_ph": parse_float(_get_col(rec, "PH")),
            }
        )

    raw_df = pl.DataFrame(rows, infer_schema_length=None)
    agg_df = raw_df.group_by(["batch_no", "reactor_no"]).agg(
        [
            pl.len().alias("lot_test_count"),
            pl.col("lot_pentane_pct").mean().alias("lot_pentane_pct_mean"),
            pl.col("lot_pentane_pct").min().alias("lot_pentane_pct_min"),
            pl.col("lot_pentane_pct").max().alias("lot_pentane_pct_max"),
            pl.col("lot_density_gpl").mean().alias("lot_density_gpl_mean"),
            pl.col("lot_molecular_wt").mean().alias("lot_molecular_wt_mean"),
            pl.col("lot_rmtv_ppm").mean().alias("lot_rmtv_ppm_mean"),
            pl.col("lot_rmtv_ppm").max().alias("lot_rmtv_ppm_max"),
            pl.col("lot_ph").mean().alias("lot_ph_mean"),
        ]
    )
    return agg_df, {
        "engine": engine,
        "parsed_rows": len(rows),
        "aggregated_batches": agg_df.height,
    }


def extract_washing_kettle(cfg: dict[str, Any]) -> tuple[pl.DataFrame, dict[str, Any]]:
    s = cfg["workbooks"]["sheets"]["washing_kettle"]
    _, records, engine = load_sheet_records(s["workbook"], s["sheet"], s["header_row"])

    rows = []
    for rec in records:
        batch_no = normalize_batch_no(_get_col(rec, "BATCH NO"))
        if batch_no is None:
            continue
        dt_start = parse_datetime(_get_col(rec, "Date & Time"))
        dt_empty = parse_datetime(_get_col(rec, "WASHING KETTLE EMPTY OUT DATE&TIME"))
        res_min = None
        if dt_start is not None and dt_empty is not None:
            res_min = (dt_empty - dt_start).total_seconds() / 60.0
        rows.append(
            {
                "batch_no": batch_no,
                "wk_start_dt": dt_start,
                "wk_initial_level": parse_float(_get_col(rec, "WASHING KETTLE INITIAL LEVEL")),
                "wk_final_level": parse_float(_get_col(rec, "WASHING KETTLE FINAL LEVEL")),
                "wk_residence_min": res_min,
            }
        )

    df = pl.DataFrame(rows, infer_schema_length=None)
    dup = int(df.height - df.select(["batch_no"]).n_unique())
    df = df.sort("wk_start_dt", nulls_last=True).unique(subset=["batch_no"], keep="last", maintain_order=True)
    return df, {"engine": engine, "parsed_rows": len(rows), "duplicate_keys": dup, "final_rows": df.height}


def attach_utility_context(master: pl.DataFrame, cfg: dict[str, Any]) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Aggregate cooling water & steam pressure readings over pre-batch 2h and in-batch windows."""
    # 1. Cooling Water
    cw_cfg = cfg["workbooks"]["sheets"]["cooling_water"]
    _, cw_records, cw_eng = load_sheet_records(cw_cfg["workbook"], cw_cfg["sheet"], cw_cfg["header_row"])
    cw_points: list[tuple[dt.datetime, float | None, float | None]] = []
    for rec in cw_records:
        ts = parse_datetime(_get_col(rec, "Time Punching"))
        if ts is None:
            ts = combine_date_and_time(_get_col(rec, "Date"), _get_col(rec, "Time"))
        if ts is None:
            continue
        inlet = parse_float(_get_col(rec, "inlet temp", "Inlet Temp(°C)"))
        outlet = parse_float(_get_col(rec, "outlet Temp(°C)", "Outlet Temp (°C)"))
        if inlet is not None or outlet is not None:
            cw_points.append((ts, inlet, outlet))
    cw_points.sort(key=lambda x: x[0])

    # 2. Steam Pressure
    st_cfg = cfg["workbooks"]["sheets"]["steam_pressure"]
    _, st_records, st_eng = load_sheet_records(st_cfg["workbook"], st_cfg["sheet"], st_cfg["header_row"])
    st_points: list[tuple[dt.datetime, float]] = []
    for rec in st_records:
        ts = parse_datetime(_get_col(rec, "Timestamp"))
        sp = parse_float(_get_col(rec, "STEAM PRESSURE"))
        if ts is not None and sp is not None and 0.0 <= sp <= 30.0:
            st_points.append((ts, sp))
    st_points.sort(key=lambda x: x[0])

    # Match to each batch window using binary search
    from bisect import bisect_left, bisect_right

    cw_ts = [p[0] for p in cw_points]
    st_ts = [p[0] for p in st_points]

    cw_pre_in, cw_pre_out, cw_pre8_in, cw_pre8_out, cw_bat_in, cw_bat_out, cw_bat_dt = [], [], [], [], [], [], []
    st_pre_mean, st_pre_min, st_pre8_mean, st_pre8_min, st_bat_mean, st_bat_min = [], [], [], [], [], []

    starts = master["batch_start_time"].to_list()
    ends = master["batch_end_time"].to_list()
    actuals = master["actual_cycle_min"].to_list()

    for s_dt, e_dt, act_m in zip(starts, ends, actuals):
        if s_dt is None:
            for lst in (
                cw_pre_in, cw_pre_out, cw_pre8_in, cw_pre8_out, cw_bat_in, cw_bat_out, cw_bat_dt,
                st_pre_mean, st_pre_min, st_pre8_mean, st_pre8_min, st_bat_mean, st_bat_min,
            ):
                lst.append(None)
            continue

        pre_start = s_dt - dt.timedelta(hours=2)
        pre8_start = s_dt - dt.timedelta(hours=8)
        if e_dt is not None and e_dt > s_dt and (e_dt - s_dt).total_seconds() < 48 * 3600:
            b_end = e_dt
        elif act_m is not None and 60 <= act_m <= 2880:
            b_end = s_dt + dt.timedelta(minutes=act_m)
        else:
            b_end = s_dt + dt.timedelta(hours=14)

        # Cooling water pre-2h & pre-8h (last shift)
        i0, i1 = bisect_left(cw_ts, pre_start), bisect_right(cw_ts, s_dt)
        ins = [cw_points[i][1] for i in range(i0, i1) if cw_points[i][1] is not None]
        outs = [cw_points[i][2] for i in range(i0, i1) if cw_points[i][2] is not None]
        cw_pre_in.append(sum(ins) / len(ins) if ins else None)
        cw_pre_out.append(sum(outs) / len(outs) if outs else None)

        i8_0 = bisect_left(cw_ts, pre8_start)
        ins8 = [cw_points[i][1] for i in range(i8_0, i1) if cw_points[i][1] is not None]
        outs8 = [cw_points[i][2] for i in range(i8_0, i1) if cw_points[i][2] is not None]
        cw_pre8_in.append(sum(ins8) / len(ins8) if ins8 else None)
        cw_pre8_out.append(sum(outs8) / len(outs8) if outs8 else None)

        # Cooling water during batch
        j0, j1 = bisect_left(cw_ts, s_dt), bisect_right(cw_ts, b_end)
        bins = [cw_points[i][1] for i in range(j0, j1) if cw_points[i][1] is not None]
        bouts = [cw_points[i][2] for i in range(j0, j1) if cw_points[i][2] is not None]
        bdts = [
            cw_points[i][2] - cw_points[i][1]
            for i in range(j0, j1)
            if cw_points[i][1] is not None and cw_points[i][2] is not None
        ]
        cw_bat_in.append(sum(bins) / len(bins) if bins else None)
        cw_bat_out.append(sum(bouts) / len(bouts) if bouts else None)
        cw_bat_dt.append(sum(bdts) / len(bdts) if bdts else None)

        # Steam pressure pre-2h & pre-8h
        k0, k1 = bisect_left(st_ts, pre_start), bisect_right(st_ts, s_dt)
        sps_pre = [st_points[i][1] for i in range(k0, k1)]
        st_pre_mean.append(sum(sps_pre) / len(sps_pre) if sps_pre else None)
        st_pre_min.append(min(sps_pre) if sps_pre else None)

        k8_0 = bisect_left(st_ts, pre8_start)
        sps_pre8 = [st_points[i][1] for i in range(k8_0, k1)]
        st_pre8_mean.append(sum(sps_pre8) / len(sps_pre8) if sps_pre8 else None)
        st_pre8_min.append(min(sps_pre8) if sps_pre8 else None)

        # Steam pressure during batch
        m0, m1 = bisect_left(st_ts, s_dt), bisect_right(st_ts, b_end)
        sps_bat = [st_points[i][1] for i in range(m0, m1)]
        st_bat_mean.append(sum(sps_bat) / len(sps_bat) if sps_bat else None)
        st_bat_min.append(min(sps_bat) if sps_bat else None)

    master = master.with_columns(
        [
            pl.Series("cw_pre2h_inlet_temp_c", cw_pre_in, dtype=pl.Float64),
            pl.Series("cw_pre2h_outlet_temp_c", cw_pre_out, dtype=pl.Float64),
            pl.Series("cw_pre8h_inlet_temp_c", cw_pre8_in, dtype=pl.Float64),
            pl.Series("cw_pre8h_outlet_temp_c", cw_pre8_out, dtype=pl.Float64),
            pl.Series("cw_batch_inlet_temp_mean_c", cw_bat_in, dtype=pl.Float64),
            pl.Series("cw_batch_outlet_temp_mean_c", cw_bat_out, dtype=pl.Float64),
            pl.Series("cw_batch_delta_t_mean_c", cw_bat_dt, dtype=pl.Float64),
            pl.Series("steam_pre2h_pressure_mean", st_pre_mean, dtype=pl.Float64),
            pl.Series("steam_pre2h_pressure_min", st_pre_min, dtype=pl.Float64),
            pl.Series("steam_pre8h_pressure_mean", st_pre8_mean, dtype=pl.Float64),
            pl.Series("steam_pre8h_pressure_min", st_pre8_min, dtype=pl.Float64),
            pl.Series("steam_batch_pressure_mean", st_bat_mean, dtype=pl.Float64),
            pl.Series("steam_batch_pressure_min", st_bat_min, dtype=pl.Float64),
        ]
    )

    n = max(master.height, 1)
    util_meta = {
        "cooling_water": {
            "engine": cw_eng,
            "parsed_readings": len(cw_points),
            "pre2h_coverage_pct": round(sum(x is not None for x in cw_pre_in) / n * 100, 1),
            "pre8h_coverage_pct": round(sum(x is not None for x in cw_pre8_in) / n * 100, 1),
            "in_batch_coverage_pct": round(sum(x is not None for x in cw_bat_in) / n * 100, 1),
        },
        "steam_pressure": {
            "engine": st_eng,
            "parsed_readings": len(st_points),
            "pre2h_coverage_pct": round(sum(x is not None for x in st_pre_mean) / n * 100, 1),
            "pre8h_coverage_pct": round(sum(x is not None for x in st_pre8_mean) / n * 100, 1),
            "in_batch_coverage_pct": round(sum(x is not None for x in st_bat_mean) / n * 100, 1),
        },
    }
    return master, util_meta


# ---------------------------------------------------------------------------
# Join Coverage Helper & Quality Report Export
# ---------------------------------------------------------------------------

def left_join_with_audit(
    master: pl.DataFrame,
    right: pl.DataFrame,
    on: list[str],
    name: str,
    indicator_col: str,
    check_batch_fallback: bool = True,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    right_tagged = right.with_columns(pl.lit(True).alias("_matched"))
    joined = master.join(right_tagged, on=on, how="left")
    matched_n = int(joined["_matched"].fill_null(False).sum())
    unmatched_n = int(master.height - matched_n)
    joined = joined.drop("_matched")

    # How many unmatched master batches WOULD match on batch_no alone?
    fallback_extra = 0
    if check_batch_fallback and on == ["batch_no", "reactor_no"] and "batch_no" in right.columns:
        matched_pairs = set(
            master.select(["batch_no", "reactor_no"]).join(
                right.select(["batch_no", "reactor_no"]), on=["batch_no", "reactor_no"], how="inner"
            ).iter_rows()
        )
        right_batches = set(right["batch_no"].drop_nulls().to_list())
        for b, r in master.select(["batch_no", "reactor_no"]).iter_rows():
            if (b, r) not in matched_pairs and b in right_batches:
                fallback_extra += 1

    # Also check non-null count of primary signal column after join
    non_null_ind = int(joined[indicator_col].is_not_null().sum()) if indicator_col in joined.columns else matched_n

    audit = {
        "table": name,
        "join_keys": on,
        "right_unique_rows": right.height,
        "matched_batches": matched_n,
        "unmatched_batches": unmatched_n,
        "match_coverage_pct": round(matched_n / max(master.height, 1) * 100, 1),
        "indicator_col": indicator_col,
        "indicator_non_null": non_null_ind,
        "indicator_coverage_pct": round(non_null_ind / max(master.height, 1) * 100, 1),
        "extra_if_joined_on_batch_no_only": fallback_extra,
    }
    return joined, audit


def export_quality_xlsx(summary: dict[str, Any], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    wb = xlsxwriter.Workbook(str(out_path))
    hdr_fmt = wb.add_format({"bold": True, "bg_color": "#1F4E78", "font_color": "#FFFFFF", "border": 1})
    pct_fmt = wb.add_format({"num_format": "0.0%"})
    int_fmt = wb.add_format({"num_format": "#,##0"})
    flt_fmt = wb.add_format({"num_format": "0.0"})

    # 1. Overview
    ws = wb.add_worksheet("Overview")
    ws.write_row(0, 0, ["Metric", "Value"], hdr_fmt)
    ov = summary["overview"]
    rows_ov = [
        ("Master Batches", ov["master_batches"]),
        ("Total Columns", ov["master_columns"]),
        ("Earliest Batch Start", ov["date_min"]),
        ("Latest Batch Start", ov["date_max"]),
        ("Reactors Observed", ", ".join(f"{k}: {v}" for k, v in ov["reactor_counts"].items())),
        ("Beads Types Observed", ", ".join(f"{k}: {v}" for k, v in ov["beads_type_counts"].items())),
    ]
    for i, (k, v) in enumerate(rows_ov, start=1):
        ws.write(i, 0, k)
        ws.write(i, 1, v)
    ws.set_column(0, 0, 28)
    ws.set_column(1, 1, 55)

    # 2. Join Coverage
    ws2 = wb.add_worksheet("Join_Coverage")
    headers2 = [
        "Source Table",
        "Join Keys",
        "Source Unique Rows",
        "Matched Batches",
        "Unmatched Batches",
        "Match Coverage",
        "Key Signal Coverage",
        "Extra Matches (Batch No Only)",
    ]
    ws2.write_row(0, 0, headers2, hdr_fmt)
    for i, item in enumerate(summary["join_coverage"], start=1):
        ws2.write(i, 0, item["table"])
        ws2.write(i, 1, ", ".join(item["join_keys"]))
        ws2.write_number(i, 2, item["right_unique_rows"], int_fmt)
        ws2.write_number(i, 3, item["matched_batches"], int_fmt)
        ws2.write_number(i, 4, item["unmatched_batches"], int_fmt)
        ws2.write_number(i, 5, item["match_coverage_pct"] / 100.0, pct_fmt)
        ws2.write_number(i, 6, item["indicator_coverage_pct"] / 100.0, pct_fmt)
        ws2.write_number(i, 7, item["extra_if_joined_on_batch_no_only"], int_fmt)
    ws2.set_column(0, 1, 26)
    ws2.set_column(2, 7, 22)

    # 3. Duration Audit
    ws3 = wb.add_worksheet("Duration_Audit")
    headers3 = ["Duration Column", "Non-Null", "Negative Count", "Zero Count", "Extreme (>2880m)", "Null %"]
    ws3.write_row(0, 0, headers3, hdr_fmt)
    for i, item in enumerate(summary["duration_audit"], start=1):
        ws3.write(i, 0, item["column"])
        ws3.write_number(i, 1, item["non_null"], int_fmt)
        ws3.write_number(i, 2, item["negative_count"], int_fmt)
        ws3.write_number(i, 3, item["zero_count"], int_fmt)
        ws3.write_number(i, 4, item["extreme_count"], int_fmt)
        ws3.write_number(i, 5, item["null_pct"] / 100.0, pct_fmt)
    ws3.set_column(0, 0, 34)
    ws3.set_column(1, 5, 16)

    # 4. Column Missingness
    ws4 = wb.add_worksheet("Column_Missingness")
    ws4.write_row(0, 0, ["Column", "Dtype", "Null %", "Non-Null Count", "Unique Count"], hdr_fmt)
    for i, item in enumerate(summary["columns"], start=1):
        ws4.write(i, 0, item["name"])
        ws4.write(i, 1, item["dtype"])
        ws4.write_number(i, 2, item["null_pct"] / 100.0, pct_fmt)
        ws4.write_number(i, 3, item["non_null"], int_fmt)
        ws4.write_number(i, 4, item["n_unique"], int_fmt)
    ws4.set_column(0, 0, 34)
    ws4.set_column(1, 4, 18)

    wb.close()


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------

def build_master() -> None:
    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))

    fms_df, fms_meta = extract_fms(cfg)
    log_wk_df, log_wk_meta = extract_log_wk(cfg)
    reactor_qc_df, reactor_qc_meta = extract_reactor_qc(cfg)
    boxup_df, boxup_meta = extract_before_boxup(cfg)
    pentane_df, pentane_meta = extract_pentane_reactor(cfg)
    lotting_df, lotting_meta = extract_after_lotting(cfg)
    wk_df, wk_meta = extract_washing_kettle(cfg)

    master = fms_df
    join_audits: list[dict[str, Any]] = []

    master, a = left_join_with_audit(
        master, log_wk_df, on=["batch_no"], name="LOG W.K", indicator_col="sum_stage_min", check_batch_fallback=False
    )
    join_audits.append(a)

    master, a = left_join_with_audit(
        master, reactor_qc_df, on=["batch_no", "reactor_no"], name="Reactor Data", indicator_col="qc_mbs"
    )
    join_audits.append(a)

    master, a = left_join_with_audit(
        master, boxup_df, on=["batch_no", "reactor_no"], name="Before Boxup Reactor", indicator_col="boxup_mbs"
    )
    join_audits.append(a)

    master, a = left_join_with_audit(
        master, pentane_df, on=["batch_no", "reactor_no"], name="Pentane Form (reactor)", indicator_col="rx_pentane_content_pct"
    )
    join_audits.append(a)

    master, a = left_join_with_audit(
        master, lotting_df, on=["batch_no", "reactor_no"], name="After loting Testings", indicator_col="lot_pentane_pct_mean"
    )
    join_audits.append(a)

    master, a = left_join_with_audit(
        master, wk_df, on=["batch_no"], name="WASHING KETTLE DATA", indicator_col="wk_initial_level", check_batch_fallback=False
    )
    join_audits.append(a)

    # Coalesce reactor pentane % and create unified active final cooling duration
    master = master.with_columns(
        [
            pl.coalesce(["qc_pentane_pct", "rx_pentane_content_pct", "rx_pentane_actual_val"]).alias("qc_pentane_pct"),
            pl.when(pl.col("stage_cool_slurry_min") > 0)
            .then(pl.col("stage_cool_slurry_min"))
            .when(pl.col("stage_cool_normal_min") > 0)
            .then(pl.col("stage_cool_normal_min"))
            .otherwise(pl.coalesce(["stage_cool_slurry_min", "stage_cool_normal_min"]))
            .alias("stage_final_cooling_min"),
        ]
    )

    # Attach pre-batch & in-batch utility context (cooling water + steam pressure)
    master, util_meta = attach_utility_context(master, cfg)

    # Sort chronologically by batch_start_time
    master = master.sort(["batch_start_time", "batch_no"], nulls_last=True)

    # Audit duration columns only (exclude *_pct_min and *_pressure_min minimum-stat columns)
    duration_cols = [
        c for c in master.columns if c.endswith("_min") and not c.endswith(("_pct_min", "_pressure_min"))
    ]
    duration_audit = []
    for col in duration_cols:
        s = master[col]
        non_null = int(s.is_not_null().sum())
        neg_cnt = int((s < 0).sum()) if non_null > 0 else 0
        zero_cnt = int((s == 0).sum()) if non_null > 0 else 0
        limit = 4320.0 if col in ("actual_cycle_min", "standard_cycle_min", "sum_stage_min") else 2880.0
        ext_cnt = int((s > limit).sum()) if non_null > 0 else 0
        duration_audit.append(
            {
                "column": col,
                "non_null": non_null,
                "negative_count": neg_cnt,
                "zero_count": zero_cnt,
                "extreme_count": ext_cnt,
                "null_pct": round((master.height - non_null) / max(master.height, 1) * 100, 1),
            }
        )

    # Save cleaned Parquet
    PROCESSED_OUT.parent.mkdir(parents=True, exist_ok=True)
    master.write_parquet(PROCESSED_OUT)

    # Safe aggregate counts (no raw batch rows)
    dt_non_null = master["batch_start_time"].drop_nulls()
    date_min = str(dt_non_null.min()) if dt_non_null.len() > 0 else "N/A"
    date_max = str(dt_non_null.max()) if dt_non_null.len() > 0 else "N/A"

    reactor_counts = {
        (k if k is not None else "NULL"): int(v)
        for k, v in master.group_by("reactor_no").len().sort("reactor_no").iter_rows()
    }
    beads_counts = {
        (k if k is not None else "NULL"): int(v)
        for k, v in master.group_by("beads_type").len().sort("beads_type").iter_rows()
    }

    col_summary = []
    for col in master.columns:
        s = master[col]
        nn = int(s.is_not_null().sum())
        col_summary.append(
            {
                "name": col,
                "dtype": str(s.dtype),
                "non_null": nn,
                "null_pct": round((master.height - nn) / max(master.height, 1) * 100, 1),
                "n_unique": int(s.n_unique()),
            }
        )

    summary = {
        "overview": {
            "master_batches": master.height,
            "master_columns": master.width,
            "date_min": date_min,
            "date_max": date_max,
            "reactor_counts": reactor_counts,
            "beads_type_counts": beads_counts,
        },
        "source_extraction": {
            "FMS": fms_meta,
            "LOG W.K": log_wk_meta,
            "Reactor Data": reactor_qc_meta,
            "Before Boxup Reactor": boxup_meta,
            "Pentane Form (reactor)": pentane_meta,
            "After loting Testings": lotting_meta,
            "WASHING KETTLE DATA": wk_meta,
        },
        "join_coverage": join_audits,
        "utility_context": util_meta,
        "duration_audit": duration_audit,
        "columns": col_summary,
    }

    QUALITY_JSON_OUT.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    export_quality_xlsx(summary, QUALITY_XLSX_OUT)

    print(f"Master table written: {PROCESSED_OUT} ({master.height} batches x {master.width} cols)")
    print(f"Date range: {date_min} -> {date_max}")
    print(f"Reactors: {reactor_counts} | Beads Types: {beads_counts}")
    print("\nJoin Coverage:")
    for item in join_audits:
        extra = f" (+{item['extra_if_joined_on_batch_no_only']} if batch_no-only)" if item["extra_if_joined_on_batch_no_only"] else ""
        print(
            f"  - {item['table']:24s}: {item['matched_batches']:4d}/{master.height} "
            f"({item['match_coverage_pct']:5.1f}%) | signal {item['indicator_col']}={item['indicator_coverage_pct']:5.1f}%{extra}"
        )
    print(
        f"\nUtility Context: Cooling Water pre2h={util_meta['cooling_water']['pre2h_coverage_pct']}% / "
        f"pre8h={util_meta['cooling_water']['pre8h_coverage_pct']}% / "
        f"in-batch={util_meta['cooling_water']['in_batch_coverage_pct']}% | "
        f"Steam pre2h={util_meta['steam_pressure']['pre2h_coverage_pct']}% / "
        f"pre8h={util_meta['steam_pressure']['pre8h_coverage_pct']}% / "
        f"in-batch={util_meta['steam_pressure']['in_batch_coverage_pct']}%"
    )
    bad_durs = [d for d in duration_audit if d["negative_count"] > 0 or d["extreme_count"] > 0]
    if bad_durs:
        print("\nDuration Anomalies Detected:")
        for d in bad_durs:
            print(f"  - {d['column']}: negative={d['negative_count']}, extreme={d['extreme_count']}")
    print(f"\nAudit reports written: {QUALITY_JSON_OUT}, {QUALITY_XLSX_OUT}")


if __name__ == "__main__":
    build_master()
