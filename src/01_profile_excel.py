"""Profile local Excel workbooks in data/raw/ and emit safe metadata to data/schema.json.

Supports .xlsx, .xlsm, .xls, and .xlsb via fastexcel (calamine), falling back to openpyxl
for irregular .xlsx/.xlsm sheets. Emits only structural metadata (sheet names, detected
header row, column names, dtypes, null percentages, and unique counts)—never raw batch rows.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import fastexcel
import openpyxl
import polars as pl

RAW_DIR = Path("data/raw")
SCHEMA_OUT = Path("data/schema.json")
SUPPORTED_SUFFIXES = {".xlsx", ".xlsm", ".xls", ".xlsb"}
HEADER_SCAN_ROWS = 15
MAX_COL_NAME_LEN = 80

UNIT_TOKENS = {
    "%",
    "c",
    "°c",
    "degc",
    "f",
    "k",
    "g",
    "kg",
    "mg",
    "mt",
    "t",
    "ton",
    "l",
    "ml",
    "m3",
    "g/l",
    "kg/m3",
    "kg/m³",
    "g/cm3",
    "min",
    "mins",
    "minute",
    "minutes",
    "hr",
    "hrs",
    "h",
    "s",
    "sec",
    "secs",
    "bar",
    "barg",
    "bara",
    "mbar",
    "kpa",
    "mpa",
    "psi",
    "rpm",
    "mm",
    "cm",
    "m",
    "um",
    "µm",
    "ph",
    "phr",
    "ppm",
    "wt%",
    "vol%",
    "kw",
    "kwh",
    "a",
    "v",
    "hz",
    "n/a",
    "-",
}
NUMERIC_RE = re.compile(r"^[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?$")
UNIT_WRAPPER_RE = re.compile(r"^[\(\[][^\(\)\[\]]{1,16}[\)\]]$")


def _clean_text(val: Any) -> str:
    if val is None:
        return ""
    return re.sub(r"\s+", " ", str(val)).strip()


def _is_text_header_cell(val: Any) -> bool:
    if val is None or isinstance(val, (int, float, bool)):
        return False
    text = _clean_text(val)
    if not text or NUMERIC_RE.match(text):
        return False
    return True


def _is_unit_like(val: Any) -> bool:
    text = _clean_text(val)
    if not text or len(text) > 20:
        return False
    lower = text.lower().strip("()[]")
    return lower in UNIT_TOKENS or bool(UNIT_WRAPPER_RE.match(text))


def _sanitize_col_name(name: str) -> str:
    cleaned = _clean_text(name)
    if len(cleaned) > MAX_COL_NAME_LEN:
        return cleaned[: MAX_COL_NAME_LEN - 3] + "..."
    return cleaned


def _list_sheets(path: Path) -> list[str]:
    try:
        return list(fastexcel.read_excel(path).sheet_names)
    except Exception:
        if path.suffix.lower() in {".xlsx", ".xlsm"}:
            wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
            try:
                return list(wb.sheetnames)
            finally:
                wb.close()
        raise


def _read_preview_rows(path: Path, sheet: str, max_rows: int = HEADER_SCAN_ROWS) -> list[list[Any]]:
    try:
        df_raw = pl.read_excel(
            path,
            sheet_name=sheet,
            engine="calamine",
            has_header=False,
            read_options={"n_rows": max_rows},
        )
        return [list(row) for row in df_raw.iter_rows()]
    except Exception:
        if path.suffix.lower() in {".xlsx", ".xlsm"}:
            wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
            try:
                ws = wb[sheet]
                return [
                    list(row)
                    for row in ws.iter_rows(min_row=1, max_row=max_rows, values_only=True)
                ]
            finally:
                wb.close()
        return []


def _detect_header_and_units(preview_rows: list[list[Any]]) -> tuple[int, bool]:
    if not preview_rows:
        return 0, False

    best_idx = 0
    best_score = -1.0

    for idx, row in enumerate(preview_rows):
        non_null = [v for v in row if v is not None and _clean_text(v) != ""]
        if not non_null:
            continue
        text_cells = [_clean_text(v) for v in non_null if _is_text_header_cell(v)]
        unique_text = len(set(text_cells))
        # Favor rows with many distinct text labels and high text ratio (headers vs banners/data)
        text_ratio = len(text_cells) / len(non_null)
        score = unique_text * (0.5 + 0.5 * text_ratio)
        if unique_text >= 2 and score > best_score:
            best_score = score
            best_idx = idx

    suspected_units_row = False
    if best_idx + 1 < len(preview_rows):
        next_row = preview_rows[best_idx + 1]
        non_null_next = [v for v in next_row if v is not None and _clean_text(v) != ""]
        if non_null_next:
            unit_hits = sum(1 for v in non_null_next if _is_unit_like(v))
            if unit_hits >= 2 and (unit_hits / len(non_null_next)) >= 0.4:
                suspected_units_row = True

    return best_idx, suspected_units_row


def _read_sheet(path: Path, sheet: str, header_row: int) -> tuple[pl.DataFrame, str]:
    try:
        df = pl.read_excel(
            path,
            sheet_name=sheet,
            engine="calamine",
            read_options={"header_row": header_row},
        )
        return df, "fastexcel"
    except Exception:
        if path.suffix.lower() not in {".xlsx", ".xlsm"}:
            raise
        # Fallback to openpyxl when calamine cannot parse irregular sheets
        wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
        try:
            ws = wb[sheet]
            rows = list(ws.iter_rows(min_row=header_row + 1, values_only=True))
        finally:
            wb.close()
        if not rows:
            return pl.DataFrame(), "openpyxl"
        raw_headers = rows[0]
        seen: dict[str, int] = {}
        headers: list[str] = []
        for idx, h in enumerate(raw_headers):
            base = _clean_text(h) or f"__UNNAMED__{idx}"
            count = seen.get(base, 0)
            seen[base] = count + 1
            headers.append(base if count == 0 else f"{base}_{count}")
        data_rows = rows[1:]
        cols_dict = {
            headers[i]: [r[i] if i < len(r) else None for r in data_rows]
            for i in range(len(headers))
        }
        return pl.DataFrame(cols_dict, strict=False), "openpyxl"


def _safe_series_stats(series: pl.Series, height: int) -> dict[str, Any]:
    """Compute null_pct and n_unique safely, including for Polars Object (mixed-type) columns."""
    dtype_str = str(series.dtype)
    if series.dtype == pl.Object:
        values = series.to_list()
        null_count = sum(1 for v in values if v is None)
        non_null_unique = {f"{type(v).__name__}:{v!r}" for v in values if v is not None}
        n_unique = len(non_null_unique) + (1 if null_count > 0 else 0)
        py_types = sorted({type(v).__name__ for v in values if v is not None})
        dtype_str = f"Object({','.join(py_types)})" if py_types else "Object(empty)"
    else:
        null_count = int(series.null_count())
        try:
            n_unique = int(series.n_unique())
        except Exception:
            values = series.to_list()
            non_null_unique = {repr(v) for v in values if v is not None}
            n_unique = len(non_null_unique) + (1 if null_count > 0 else 0)

    return {
        "dtype": dtype_str,
        "null_pct": round(null_count / max(height, 1) * 100, 1),
        "n_unique": n_unique,
    }


def profile_workbooks(raw_dir: Path = RAW_DIR, schema_out: Path = SCHEMA_OUT) -> dict[str, Any]:
    workbooks = sorted(
        p
        for p in raw_dir.iterdir()
        if p.is_file()
        and p.suffix.lower() in SUPPORTED_SUFFIXES
        and not p.name.startswith("~$")
    )

    profile: dict[str, Any] = {}
    warnings: list[str] = []

    if not workbooks:
        schema_out.parent.mkdir(parents=True, exist_ok=True)
        schema_out.write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")
        print(f"No Excel workbooks found in {raw_dir}/.")
        print("Place .xlsx/.xlsm/.xls/.xlsb files in data/raw/ and re-run this script.")
        print(f"Wrote empty schema placeholder to {schema_out}.")
        return profile

    for wb_path in workbooks:
        sheet_names = _list_sheets(wb_path)
        profile[wb_path.name] = {}

        for sheet in sheet_names:
            preview = _read_preview_rows(wb_path, sheet)
            header_row, suspected_units = _detect_header_and_units(preview)
            df, engine_used = _read_sheet(wb_path, sheet, header_row)

            cols = []
            unnamed_count = 0
            mixed_object_count = 0
            for col in df.columns:
                clean_name = _sanitize_col_name(col)
                if clean_name.startswith("__UNNAMED__") or re.fullmatch(r"column_\d+", clean_name):
                    unnamed_count += 1
                series = df[col]
                if series.dtype == pl.Object:
                    mixed_object_count += 1
                stats = _safe_series_stats(series, df.height)
                cols.append({"name": clean_name, **stats})

            profile[wb_path.name][sheet] = {
                "engine": engine_used,
                "detected_header_row": header_row,
                "suspected_units_row": suspected_units,
                "has_unnamed_cols": unnamed_count > 0,
                "rows": df.height,
                "cols": df.width,
                "columns": cols,
            }

            if header_row > 0:
                warnings.append(
                    f"  - {wb_path.name} [{sheet}]: detected header at 0-indexed row {header_row} "
                    "(verify banner rows didn't leak into column names)."
                )
            if suspected_units:
                warnings.append(
                    f"  - {wb_path.name} [{sheet}]: suspected units row right below header "
                    "(set skip_rows_after_header: 1 in config/process_config.yaml if confirmed)."
                )
            if unnamed_count > 0:
                warnings.append(
                    f"  - {wb_path.name} [{sheet}]: {unnamed_count} unnamed column(s) found."
                )
            if mixed_object_count > 0:
                warnings.append(
                    f"  - {wb_path.name} [{sheet}]: {mixed_object_count} mixed-type Object column(s) "
                    "(check Excel duration/date/text mixing before Stage 2)."
                )

    schema_out.parent.mkdir(parents=True, exist_ok=True)
    schema_out.write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")

    total_sheets = sum(len(sheets) for sheets in profile.values())
    print(f"Profiled {len(workbooks)} workbook(s) across {total_sheets} sheet(s) -> {schema_out}")
    if warnings:
        print("\nReview notes before updating config/process_config.yaml:")
        print("\n".join(warnings))
    return profile


if __name__ == "__main__":
    profile_workbooks()
