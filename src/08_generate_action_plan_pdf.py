"""Phase 8: Generate Concise Executive Management PDF Action Plan (8–12 Pages A4).

Reads privacy-safe aggregate summaries (`data/cross_audit_reconciliation_summary.json`,
`data/november_analysis_summary.json`, `data/holding_summary.json`) and embeds
Charts 13–16 into a tightly paginated 10-page A4 management report rendered via
headless Google Chrome.

Output:
  - outputs/reports/eps_process_optimization_action_plan.pdf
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

RECON_JSON = Path("data/cross_audit_reconciliation_summary.json")
NOV_JSON = Path("data/november_analysis_summary.json")
HOLDING_JSON = Path("data/holding_summary.json")

CHARTS_DIR = Path("outputs/charts")
CHART_13 = CHARTS_DIR / "13_cross_audit_reality_check.png"
CHART_14 = CHARTS_DIR / "14_reactor_thermal_fouling_and_wk_wall.png"
CHART_15 = CHARTS_DIR / "15_recalibrated_des_roadmap_tonnage.png"
CHART_16 = CHARTS_DIR / "16_quality_guardrails_and_stage_waterfall.png"

DEFAULT_OUTPUT_PDF = Path("outputs/reports/eps_process_optimization_action_plan.pdf")


def _fmt(val: Any, digits: int = 1, signed: bool = False, suffix: str = "", comma: bool = False) -> str:
    if val is None:
        return "—"
    try:
        f = float(val)
    except (TypeError, ValueError):
        return html.escape(str(val))
    if math.isnan(f) or math.isinf(f):
        return "—"
    sign = "+" if signed else ""
    sep = "," if comma else ""
    return f"{f:{sign}{sep}.{digits}f}{suffix}"


def _img_uri(path: Path) -> str:
    raw = path.read_bytes()
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _verdict_badge(verdict: str) -> str:
    v = str(verdict).upper()
    if "CONTRADICT" in v:
        cls = "badge-red"
    elif "RECALIB" in v:
        cls = "badge-amber"
    else:
        cls = "badge-green"
    return f'<span class="badge {cls}">{html.escape(v)}</span>'


def _risk_badge(text: str) -> str:
    t = str(text).upper()
    if any(k in t for k in ("HIGH", "BLOCK", "STRAND", "CRITICAL", "WARN")):
        cls = "badge-red"
    elif any(k in t for k in ("MED", "GATE", "PILOT", "TIGHT")):
        cls = "badge-amber"
    else:
        cls = "badge-green"
    return f'<span class="badge {cls}">{html.escape(text)}</span>'


def render_pdf_via_chrome(html_path: Path, pdf_path: Path) -> None:
    chrome_bin = (
        shutil.which("google-chrome")
        or shutil.which("chromium")
        or shutil.which("chromium-browser")
    )
    if not chrome_bin:
        raise RuntimeError("No Chrome/Chromium binary found for headless PDF rendering.")
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    abs_html = html_path.resolve()
    abs_pdf = pdf_path.resolve()
    for flag in ("--headless=new", "--headless"):
        cmd = [
            chrome_bin,
            flag,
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


def build_html(
    author: str,
    recon: dict[str, Any],
    nov: dict[str, Any],
    holding: dict[str, Any],
) -> str:
    author_esc = html.escape(author)
    meta = recon["metadata"]
    mod_a = recon["module_a_reactor_thermal"]
    mod_b = recon["module_b_downstream"]
    mod_c = recon["module_c_wax_grades"]
    mod_d = recon["module_d_interventions"]
    audit = recon["audit_matrix"]
    des = recon["module_e_des_scenarios"]
    nov_comp = recon["commercial_spec_compliance_nov"]

    des_map = {d["phase_tag"]: d for d in des}
    d_base = des_map["Baseline"]
    d_nov = des_map["Nov Base"]
    d_p0 = des_map["Phase 0"]
    d_diag = des_map["Diag (WK Wall)"]
    d_p1 = des_map["Phase 1"]
    d_p2a = des_map["Phase 2A (Warn)"]
    d_p2b = des_map["Phase 2B"]
    d_p3 = des_map["Phase 3"]

    wk_full = mod_b["wk_full_log_all_rows"]
    s5 = mod_b["finishing_line_sheet5"]
    cw_aud = mod_a["seasonal_cw_audit"]
    plc_aud = mod_b["hardcoded_plc_timer_audit"]

    # Embed charts
    img_13 = _img_uri(CHART_13)
    img_14 = _img_uri(CHART_14)
    img_15 = _img_uri(CHART_15)
    img_16 = _img_uri(CHART_16)

    # --- Page 2: Audit Matrix rows ---
    audit_rows_html = []
    for row in audit:
        audit_rows_html.append(
            "<tr>"
            f"<td><strong>{html.escape(row['dimension'])}</strong></td>"
            f"<td>{html.escape(row['pdf_assumption'])}</td>"
            f"<td>{html.escape(row['plant_reality'])}</td>"
            f"<td class='center'>{_verdict_badge(row['verdict'])}</td>"
            f"<td>{html.escape(row['implication'])}</td>"
            "</tr>"
        )

    # --- Page 3: Per-Reactor Thermal Table ---
    rx_rows_html = []
    for r in mod_a["per_reactor_overall"]:
        rx_rows_html.append(
            "<tr>"
            f"<td><strong>{html.escape(r['reactor'])}</strong></td>"
            f"<td class='num'>{r['n_batches']}</td>"
            f"<td class='num'>{_fmt(r['slurry_cooler_share_pct'], 1, suffix='%')}</td>"
            f"<td class='num'><strong>{_fmt(r['heat_60_90_median'], 1)}m</strong></td>"
            f"<td class='num'>{_fmt(r['heat_108_121_median'], 1)}m</td>"
            f"<td class='num'>{_fmt(r['cool_slurry_median'], 1)}m</td>"
            f"<td class='num'>{_fmt(r['cool_norm_34c_median'], 1)}m</td>"
            f"<td class='num'><strong>{_fmt(r['ua_logged_cw_median_kw_k'], 2)}</strong></td>"
            f"<td class='num'>{_fmt(r['pct_below_22_kw_k'], 1, suffix='%')}</td>"
            "</tr>"
        )

    # --- Page 3: WK & Finishing Table ---
    bp_rt = next(x for x in mod_b["wk_routing_by_grade"] if x["beads_type"] == "BP")
    fr_rt = next(x for x in mod_b["wk_routing_by_grade"] if x["beads_type"] == "FR")

    # --- Page 4: Wax & Grade Tables ---
    wax_keep = {
        "qc_yield_422", "qc_mbs", "lot_pentane_pct_mean",
        "lot_density_gpl_mean", "lot_rmtv_ppm_mean", "actual_cycle_min",
        "stage_bead_growth_hardening_min", "stage_final_cooling_min",
    }
    wax_rows_html = []
    for w in mod_c["bp_polywax_vs_sasol"]:
        if w["col"] not in wax_keep:
            continue
        dig = 3 if w["col"] == "qc_mbs" else (2 if "pentane" in w["col"] or "density" in w["col"] else 1)
        spec_str = "—"
        if w["polywax_in_spec_pct"] is not None:
            spec_str = f"{w['polywax_in_spec_pct']:.1f}% → <strong>{w['sasol_in_spec_pct']:.1f}%</strong>"
        wax_rows_html.append(
            "<tr>"
            f"<td><strong>{html.escape(w['label'])}</strong></td>"
            f"<td class='num'>{_fmt(w['polywax']['median'], dig)}</td>"
            f"<td class='num'><strong>{_fmt(w['sasol']['median'], dig)}</strong></td>"
            f"<td class='num'>{_fmt(w['delta_sasol_minus_poly_median'], dig, signed=True)}</td>"
            f"<td class='num'>{_fmt(w['mw_p_value'], 4)}</td>"
            f"<td class='center'>{spec_str}</td>"
            "</tr>"
        )

    grade_keep = {
        "chem_6a_bpo75", "chem_6b_tbpb", "chem_amsd", "chem_10d_perkadox",
        "chem_10h_brominated_sp", "stage_bead_growth_hardening_min",
        "lot_molecular_wt_mean", "lot_rmtv_ppm_mean",
    }
    grade_rows_html = []
    for g in mod_c["bp_vs_fr"]:
        if g["col"] not in grade_keep:
            continue
        dig = 0 if "molecular" in g["col"] else 1
        grade_rows_html.append(
            "<tr>"
            f"<td><strong>{html.escape(g['label'])}</strong></td>"
            f"<td class='num'>{_fmt(g['bp']['median'], dig, comma=(dig == 0))}</td>"
            f"<td class='num'><strong>{_fmt(g['fr']['median'], dig, comma=(dig == 0))}</strong></td>"
            f"<td class='num'>{_fmt(g['mw_p_value'], 4)}</td>"
            "</tr>"
        )

    # --- Page 5: DES Scenarios Table ---
    des_rows_html = []
    for d in des:
        is_warn = "Warn" in d["phase_tag"] or "Diag" in d["phase_tag"]
        row_cls = " class='row-warn'" if is_warn else (" class='row-hi'" if d["phase_tag"] in ("Phase 0", "Phase 1", "Phase 2B", "Phase 3") else "")
        des_rows_html.append(
            f"<tr{row_cls}>"
            f"<td><strong>{html.escape(d['scenario'])}</strong></td>"
            f"<td class='num'>{_fmt(d['active_reactor_cycle_min'], 0)}m</td>"
            f"<td class='num'><strong>{_fmt(d['pre_push_blocking_min'], 1)}m</strong></td>"
            f"<td class='num'>{_fmt(d['effective_cycle_min'], 0)}m</td>"
            f"<td class='num'>{_fmt(d['wk_utilization_pct'], 1, suffix='%')}</td>"
            f"<td class='num'>{_fmt(d['finishing_utilization_pct'], 1, suffix='%')}</td>"
            f"<td class='num'>{_fmt(d['batches_per_30d'], 1)}</td>"
            f"<td class='num'><strong>{_fmt(d['saleable_eps_mt_per_year'], 0, comma=True)}</strong></td>"
            f"<td class='num'>{_fmt(d['prime_422_mt_per_year'], 0, comma=True)}</td>"
            f"<td class='num'><strong>{_fmt(d['uplift_vs_baseline_pct'], 1, signed=True, suffix='%')}</strong></td>"
            "</tr>"
        )

    # --- Page 6: Commercial Spec Table ---
    spec_rows_def = [
        ("Post-Lotting RMTV", "lot_rmtv_ppm_mean", "≤ 2,400 ppm", 0, "Tightest chemical ceiling (P90 = 2,412 ppm); blocks unmodified Stage 2 or TBPB cuts."),
        ("Grade 422 Sieve Yield", "qc_yield_422", "≥ 65.0%", 1, "30.7% below spec; any hot-water/wax/TCP shift requires pilot RPM/SDBS re-centering."),
        ("Mean Bead Size (MBS)", "qc_mbs", "0.80–1.00 mm", 2, "Improved 74.3% → 84.9% in-spec after switching BP to Sasol Wax."),
        ("Post-Lotting Pentane", "lot_pentane_pct_mean", "6.4–7.2%", 2, "96.2% in-spec (median 7.0%); mandates ≤45–50°C Slurry Cooler outlet into atmospheric WKs."),
        ("Post-Lotting Density", "lot_density_gpl_mean", "11.4–13.0 g/L", 2, "94.3% in-spec (median 11.6 g/L); closely coupled to 7.0% pentane & expansion."),
    ]
    spec_rows_html = []
    for lbl, key, spec_txt, dig, note in spec_rows_def:
        c = nov_comp[key]
        status = "TIGHT / MONITOR" if c["in_spec_pct"] < 90 else "HEALTHY"
        spec_rows_html.append(
            "<tr>"
            f"<td><strong>{html.escape(lbl)}</strong></td>"
            f"<td>{html.escape(spec_txt)}</td>"
            f"<td class='num'>{_fmt(c['median'], dig)}</td>"
            f"<td class='num'>{_fmt(c['p10'], dig)} – {_fmt(c['p90'], dig)}</td>"
            f"<td class='num'><strong>{_fmt(c['in_spec_pct'], 1, suffix='%')}</strong></td>"
            f"<td class='center'>{_risk_badge(status)}</td>"
            f"<td>{html.escape(note)}</td>"
            "</tr>"
        )

    today_str = dt.date.today().strftime("%d %b %Y")
    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>EPS Process Optimization Action Plan — {author_esc}</title>
<style>
  @page {{
    size: A4 portrait;
    margin: 9.5mm 10mm 12.5mm 10mm;
    @bottom-left {{
      content: "EPS Manufacturing Time-Reduction & Output Action Plan — Prepared by {author_esc}";
      font-family: 'DejaVu Sans', Arial, sans-serif;
      font-size: 7pt;
      color: #4A5568;
    }}
    @bottom-right {{
      content: "Page " counter(page) " of " counter(pages);
      font-family: 'DejaVu Sans', Arial, sans-serif;
      font-size: 7pt;
      color: #4A5568;
    }}
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: 'DejaVu Sans', 'Liberation Sans', Arial, sans-serif;
    font-size: 7.7pt;
    line-height: 1.29;
    color: #1A202C;
    margin: 0;
    padding: 0;
  }}
  .page-break {{ page-break-before: always; }}
  .hero {{
    background: linear-gradient(135deg, #1A365D 0%, #2B6CB0 100%);
    color: #FFFFFF;
    padding: 14px 16px;
    border-radius: 7px;
    margin-bottom: 10px;
  }}
  .hero h1 {{ margin: 0 0 4px 0; font-size: 14.8pt; letter-spacing: -0.2px; }}
  .hero .subtitle {{ font-size: 8.6pt; color: #E2E8F0; margin: 0 0 8px 0; }}
  .hero-meta {{
    display: flex; justify-content: space-between; flex-wrap: wrap; gap: 6px;
    font-size: 7.6pt; border-top: 1px solid rgba(255,255,255,0.25); padding-top: 6px;
  }}
  .author-pill {{
    background: #ECC94B; color: #1A202C; font-weight: 700;
    padding: 1px 8px; border-radius: 10px;
  }}
  h2 {{
    font-size: 11pt; color: #1A365D; border-bottom: 2px solid #2B6CB0;
    padding-bottom: 3px; margin: 0 0 7px 0;
  }}
  h3 {{ font-size: 9pt; color: #2B6CB0; margin: 8px 0 4px 0; }}
  p {{ margin: 0 0 6px 0; }}
  ul {{ margin: 3px 0 6px 0; padding-left: 16px; }}
  li {{ margin-bottom: 2.5px; }}
  .kpi-grid {{
    display: grid; grid-template-columns: repeat(4, 1fr); gap: 7px; margin-bottom: 9px;
  }}
  .kpi-card {{
    background: #F7FAFC; border: 1px solid #CBD5E0; border-top: 3px solid #2B6CB0;
    border-radius: 5px; padding: 7px 8px;
  }}
  .kpi-card.green {{ border-top-color: #2F855A; }}
  .kpi-card.amber {{ border-top-color: #DD6B20; }}
  .kpi-card.navy {{ border-top-color: #1A365D; }}
  .kpi-label {{ font-size: 6.7pt; text-transform: uppercase; color: #4A5568; font-weight: 700; }}
  .kpi-val {{ font-size: 12pt; font-weight: 700; color: #1A365D; margin: 2px 0; }}
  .kpi-sub {{ font-size: 6.9pt; color: #4A5568; }}
  .callout {{
    background: #EBF8FF; border-left: 4px solid #2B6CB0; padding: 7px 10px;
    border-radius: 3px; margin: 6px 0 8px 0;
  }}
  .callout.warn {{ background: #FFF5F5; border-left-color: #C53030; }}
  .callout.ok {{ background: #F0FFF4; border-left-color: #2F855A; }}
  .callout.amber {{ background: #FFFAF0; border-left-color: #DD6B20; }}
  .two-col {{ display: grid; grid-template-columns: 1fr 1fr; gap: 9px; margin-bottom: 7px; }}
  table {{
    width: 100%; border-collapse: collapse; margin: 4px 0 6px 0; font-size: 7.0pt;
  }}
  th {{
    background: #1A365D; color: #FFFFFF; text-align: left;
    padding: 3.5px 4.5px; font-weight: 700; border: 1px solid #1A365D;
  }}
  td {{
    padding: 3px 4.5px; border: 1px solid #CBD5E0; vertical-align: top;
  }}
  tbody tr:nth-child(even) {{ background: #F7FAFC; }}
  tr.row-warn {{ background: #FFF5F5 !important; }}
  tr.row-hi {{ background: #F0FFF4 !important; }}
  td.num, th.num {{ text-align: right; white-space: nowrap; }}
  td.center, th.center {{ text-align: center; }}
  .badge {{
    display: inline-block; padding: 1px 5px; border-radius: 8px;
    font-size: 6.4pt; font-weight: 700; white-space: nowrap;
  }}
  .badge-green {{ background: #C6F6D5; color: #22543D; }}
  .badge-amber {{ background: #FEEBC8; color: #744210; }}
  .badge-red {{ background: #FED7D7; color: #822727; }}
  .chart-wrap {{
    text-align: center; margin: 5px 0 4px 0; border: 1px solid #E2E8F0;
    border-radius: 4px; padding: 4px; background: #FFFFFF;
  }}
  .chart-wrap img {{ width: 100%; max-height: 68mm; object-fit: contain; display: block; margin: 0 auto; }}
  .chart-wrap.compact img {{ max-height: 60mm; }}
  .chart-wrap.tall img {{ max-height: 92mm; }}
  table.compact {{ font-size: 6.6pt; line-height: 1.22; }}
  table.compact th, table.compact td {{ padding: 2.3px 4px; }}
  .chart-cap {{ font-size: 6.8pt; color: #4A5568; margin-top: 3px; text-align: left; }}
  .small-note {{ font-size: 7pt; color: #4A5568; }}
</style>
</head>
<body>

<!-- ============================= PAGE 1: EXECUTIVE SUMMARY ============================= -->
<div class="hero">
  <h1>EPS Manufacturing: Time-Reduction &amp; Output Expansion Action Plan</h1>
  <div class="subtitle">Empirical Cross-Audit of Kinetic/Patent Research Report vs. 452-Batch Plant Data (R1–R4, WK-1/WK-2 &amp; Finishing Line)</div>
  <div class="hero-meta">
    <span><span class="author-pill">Prepared by: {author_esc}</span> &nbsp;|&nbsp; Date: {today_str}</span>
    <span>Data Scope: {meta['master_batches']} Batches (Sept 6 – Nov 29, 2026) · 330 Op. Days/yr Basis</span>
    <span>Spec Mandate: BP RMTV ≤2,400 ppm · Grade 422 ≥65% · Pentane 6.4–7.2%</span>
  </div>
</div>

<div class="kpi-grid">
  <div class="kpi-card">
    <div class="kpi-label">Empirical Baseline (452b)</div>
    <div class="kpi-val">{_fmt(meta['empirical_annualized_mt_330d'], 0, comma=True)} MT/yr</div>
    <div class="kpi-sub">DES Calib: {_fmt(d_base['saleable_eps_mt_per_year'], 0, comma=True)} MT/yr · {_fmt(meta['empirical_effective_cycle_min'], 0)}m eff. cycle</div>
  </div>
  <div class="kpi-card amber">
    <div class="kpi-label">Phase 0 (Zero CapEx · M0–2)</div>
    <div class="kpi-val">{_fmt(d_p0['saleable_eps_mt_per_year'], 0, comma=True)} MT/yr</div>
    <div class="kpi-sub">{_fmt(d_p0['uplift_vs_baseline_pct'], 1, signed=True, suffix='%')} ops only (100% SC + SMED); WK wall caps TBEC</div>
  </div>
  <div class="kpi-card green">
    <div class="kpi-label">Phase 1 (Low CapEx · M2–5)</div>
    <div class="kpi-val">{_fmt(d_p1['saleable_eps_mt_per_year'], 0, comma=True)} MT/yr</div>
    <div class="kpi-sub">{_fmt(d_p1['uplift_vs_baseline_pct'], 1, signed=True, suffix='%')} (+{_fmt(d_p1['delta_mt_vs_baseline'], 0, comma=True)} MT) · {_fmt(d_p1['effective_cycle_min'], 0)}m cycle</div>
  </div>
  <div class="kpi-card navy">
    <div class="kpi-label">Phase 2B → 3 (M5–18)</div>
    <div class="kpi-val">57.3k → 67.0k MT/yr</div>
    <div class="kpi-sub">+53.5% to +79.6% · Downstream-First + Gated TBEC/CiD</div>
  </div>
</div>

<div class="callout warn">
  <strong>Governing Strategic Rule — Debottleneck Slurry Cooler &amp; WK/Finishing BEFORE Paying for Faster Chemistry:</strong>
  Cross-auditing the 36-page kinetic/patent research report against our actual 452-batch logs confirms its core chemical physics (41.3% zero-variance PLC timers invisible to SHAP, RMTV scavenging cliff, BP/FR Mw split) but exposes a decisive plant-floor contradiction: <strong>our actual Washing Kettle (WK-1/WK-2) occupancy median is {_fmt(wk_full['total_wk_occupancy_min']['median'], 1)} min (~8.8 hr across 709 clean logs), not 240–360 min</strong>, and WK-1/WK-2 are already 50/50 pooled on a 91.8% BP mix (100% BP in Nov). Our re-calibrated discrete-event simulation proves that deploying 26–30 kg TBEC in Phase 0 <em>before</em> compressing WK turnaround strands <strong>83% of the 88-min Stage 2 saving</strong> in pre-push reactor blocking (+73m hold, only +564 MT/yr net gain).
</div>

<div class="two-col">
  <div class="callout ok" style="margin:0;">
    <strong>What the Research Report Got Right (Adopt Immediately):</strong>
    <ul>
      <li><strong>SHAP Blind Spot Confirmed:</strong> 415 min (41.3% of Nov cycle) sits in zero-variance PLC holds (0% SHAP attribution).</li>
      <li><strong>100% Slurry Cooler Dispatch:</strong> Normal Pushing (24.5% of Nov batches) costs ~272 min/event (cooling + holding).</li>
      <li><strong>RMTV Scavenging Cliff:</strong> Nov RMTV averages 2,133 ppm (P90 2,412 ppm); block Optuna Tier 2 TBPB cuts (12→8.2 kg) and never trim Stage 2 without recalibrated TBEC (26–30 kg).</li>
      <li><strong>Grade &amp; Safety Guardrails:</strong> Protect BP (~173k Mw) vs. FR (~252k Mw, keep 65 kg Perkadox, ≤125°C) and enforce ≤45–50°C Slurry Cooler outlet for 7.0% pentane beads.</li>
    </ul>
  </div>
  <div class="callout amber" style="margin:0;">
    <strong>What Plant Data Corrects (Re-Sequence Roadmap):</strong>
    <ul>
      <li><strong>No Phantom BP/FR Pooling Gain:</strong> WK-1 &amp; WK-2 already run 49.6%/50.4% (BP) and 48.6%/51.4% (FR); FR ran as an October campaign.</li>
      <li><strong>WK/Finishing Wall Is Tighter:</strong> 526m median WK occupancy + 5.95–6.00 t/h Sheet '5' finishing rate caps Phase 0 until WK wash/drain is audited and cut.</li>
      <li><strong>Sasol Wax &amp; Zero Upsets Already Live:</strong> Nov ran 85.4% Sasol Wax (cutting BP RMTV 2,408→2,138 ppm) and 0.0% CC3/5T dumps (down from 47.8% in Sept).</li>
      <li><strong>Modest CW Drop, Real Fouling:</strong> CW inlet fell only 1.79°C (not 6–8°C), yet 98.2% of batches sit below 22 kW/K UA and R1/R2 lag R3/R4 by 13–15m on heating.</li>
    </ul>
  </div>
</div>

<h3>Phased Executive Roadmap at a Glance (330 Operating Days/yr · 21.8 MT Saleable EPS/Batch)</h3>
<table>
  <thead>
    <tr>
      <th>Phase &amp; Horizon</th><th>CapEx Tier</th><th>Primary Bottleneck Removed</th>
      <th class="num">Eff. Cycle</th><th class="num">Saleable MT/yr</th><th class="num">Prime 422 MT/yr</th><th class="num">Uplift</th>
    </tr>
  </thead>
  <tbody>
    <tr><td><strong>Baseline (Sept–Nov DES)</strong></td><td>—</td><td>27.9% Normal Pushing, 526m WK, fouled jackets</td><td class="num">{_fmt(d_base['effective_cycle_min'],0)}m</td><td class="num">{_fmt(d_base['saleable_eps_mt_per_year'],0,comma=True)}</td><td class="num">{_fmt(d_base['prime_422_mt_per_year'],0,comma=True)}</td><td class="num">Base</td></tr>
    <tr class="row-hi"><td><strong>Phase 0 (Months 0–2)</strong></td><td>Zero CapEx</td><td>Normal Pushing, SMED changeover, freeze TBPB cut, WK audit</td><td class="num">{_fmt(d_p0['effective_cycle_min'],0)}m</td><td class="num"><strong>{_fmt(d_p0['saleable_eps_mt_per_year'],0,comma=True)}</strong></td><td class="num">{_fmt(d_p0['prime_422_mt_per_year'],0,comma=True)}</td><td class="num"><strong>+{_fmt(d_p0['uplift_vs_baseline_pct'],1)}%</strong></td></tr>
    <tr class="row-hi"><td><strong>Phase 1 (Months 2–5)</strong></td><td>Low CapEx</td><td>R1–R4 descaling (UA≥25), Hot DM/Pre-dissolve, WK SOP (≤330m)</td><td class="num">{_fmt(d_p1['effective_cycle_min'],0)}m</td><td class="num"><strong>{_fmt(d_p1['saleable_eps_mt_per_year'],0,comma=True)}</strong></td><td class="num">{_fmt(d_p1['prime_422_mt_per_year'],0,comma=True)}</td><td class="num"><strong>+{_fmt(d_p1['uplift_vs_baseline_pct'],1)}%</strong></td></tr>
    <tr class="row-hi"><td><strong>Phase 2B (Months 5–10)</strong></td><td>Med CapEx</td><td>Gate 1: WK≤210m &amp; Fin≥10.5 t/h → Gate 2: 26–30kg TBEC &amp; Split Stage 1</td><td class="num">{_fmt(d_p2b['effective_cycle_min'],0)}m</td><td class="num"><strong>{_fmt(d_p2b['saleable_eps_mt_per_year'],0,comma=True)}</strong></td><td class="num">{_fmt(d_p2b['prime_422_mt_per_year'],0,comma=True)}</td><td class="num"><strong>+{_fmt(d_p2b['uplift_vs_baseline_pct'],1)}%</strong></td></tr>
    <tr class="row-hi"><td><strong>Phase 3 (Months 10–18)</strong></td><td>Major CapEx</td><td>WK-3, 2nd Slurry Cooler, ≥12.8 t/h Finishing, 108°C CiD + SIS</td><td class="num">{_fmt(d_p3['effective_cycle_min'],0)}m</td><td class="num"><strong>{_fmt(d_p3['saleable_eps_mt_per_year'],0,comma=True)}</strong></td><td class="num">{_fmt(d_p3['prime_422_mt_per_year'],0,comma=True)}</td><td class="num"><strong>+{_fmt(d_p3['uplift_vs_baseline_pct'],1)}%</strong></td></tr>
  </tbody>
</table>

<!-- ============================= PAGE 2: CROSS-AUDIT FACT-CHECK MATRIX ============================= -->
<div class="page-break"></div>
<h2>1. Cross-Audit Fact-Check Matrix: Research Report vs. 452-Batch Plant Reality</h2>
<p>Every major claim in the 36-page Cross-Audit Research Report was tested directly against the 452-batch master dataset, raw Washing Kettle logs (709 valid intervals), Sheet '5' hourly finishing logs (1,432 hours), and cooling-water telemetry.</p>

<table class="compact">
  <thead>
    <tr>
      <th style="width:17%;">Audit Dimension</th>
      <th style="width:23%;">Research Report Assumption</th>
      <th style="width:26%;">Empirical 452-Batch Plant Reality</th>
      <th class="center" style="width:10%;">Verdict</th>
      <th style="width:24%;">Actionable Plant Implication</th>
    </tr>
  </thead>
  <tbody>
    {"".join(audit_rows_html)}
  </tbody>
</table>

<div class="chart-wrap compact">
  <img src="{img_13}" alt="Cross-Audit Reality Check" />
  <div class="chart-cap"><strong>Figure 1 (Chart 13):</strong> Direct comparison of the Research Report's core assumptions against empirical 452-batch plant measurements. The two highest-impact divergences are Washing Kettle occupancy (526m actual vs. 300m assumed) and seasonal cooling-water shift (1.79°C actual vs. 6–8°C assumed).</div>
</div>

<!-- ============================= PAGE 3: MISSING PARAMETERS PART 1 ============================= -->
<div class="page-break"></div>
<h2>2. Missing Parameters Resolved (Part 1): R1–R4 Thermal Fouling &amp; The WK/Finishing Wall</h2>
<p>The Research Report flagged four missing plant-specific parameters required to lock down decision gates. Parameters (a) and (b)—reactor-level jacket conductance (UA) and true downstream Washing Kettle / continuous finishing capacity—are extracted below directly from plant logs.</p>

<h3>2A. Individual Reactor Thermal Heterogeneity &amp; Effective Jacket UA Proxy (R1–R4)</h3>
<table>
  <thead>
    <tr>
      <th>Reactor</th><th class="num">Batches</th><th class="num">Slurry Cooler %</th>
      <th class="num">Heat 60→90°C</th><th class="num">Heat 108→121.5°C</th>
      <th class="num">Cool Slurry</th><th class="num">Cool @34°C Norm</th>
      <th class="num">Eff. UA (kW/K)</th><th class="num">% Below 22 kW/K</th>
    </tr>
  </thead>
  <tbody>
    {"".join(rx_rows_html)}
  </tbody>
</table>
<p class="small-note"><strong>Key Finding:</strong> Across 228 Slurry Cooler batches with logged CW inlet temp, fleet median jacket conductance is <strong>{_fmt(mod_a['fleet_ua_summary']['median'], 2)} kW/K</strong> (matching the report's ~0.3 mm polymer-crust model of 16.9 kW/K) with <strong>{_fmt(mod_a['fleet_pct_below_22_kw_k'], 1)}% of batches below the 22 kW/K descaling trigger</strong> and only {_fmt(mod_a['fleet_pct_ge_25_kw_k'], 1)}% meeting the 25 kW/K Phase 2/3 gate. Meanwhile, logged CW inlet dropped only <strong>{_fmt(abs(cw_aud['delta_nov_minus_sept_oct_c']), 2)}°C</strong> (Sept–Oct {_fmt(cw_aud['sept_oct_mean_c'], 2)}°C → Nov {_fmt(cw_aud['nov_mean_c'], 2)}°C), yet 60→90°C heating slowed by +14.5m in Nov despite +0.35 bar higher steam, with <strong>R1 (98m Nov) &amp; R2 (100m Nov) lagging R3/R4 (85–87m) by 13–15 min</strong> (Kruskal-Wallis p &lt; 0.0001). R4 also suffered the highest Normal Pushing fallback (38.4% vs. 23–27% on R1–R3).</p>

<h3>2B. Washing Kettle Turnaround (709 Logs), Dual-WK Contention &amp; Sheet '5' Finishing Throughput</h3>
<div class="two-col">
  <table>
    <thead><tr><th>Downstream WK Metric</th><th class="num">Empirical Value</th></tr></thead>
    <tbody>
      <tr><td>Clean WK Total Occupancy (n=709)</td><td class="num"><strong>{_fmt(wk_full['total_wk_occupancy_min']['median'], 1)}m</strong> (Mean {_fmt(wk_full['total_wk_occupancy_min']['mean'], 0)}m)</td></tr>
      <tr><td>Decomposed: Fill/Push vs. Post-Fill</td><td class="num">{_fmt(wk_full['fill_min']['median'], 1)}m fill · <strong>{_fmt(wk_full['post_fill_wash_and_drain_min']['median'], 1)}m</strong> post-fill</td></tr>
      <tr><td>Dual-WK Simultaneous Post-Fill Overlap</td><td class="num"><strong>{_fmt(wk_full['pct_post_fill_time_both_wks_occupied'], 1)}%</strong> of active drain time</td></tr>
      <tr><td>Cross-Kettle Inter-Empty Gap Median</td><td class="num">{_fmt(wk_full['cross_kettle_inter_empty_gap_min']['median'], 1)}m ({_fmt(wk_full['pct_cross_empty_gaps_le_60m'], 1)}% ≤60m)</td></tr>
      <tr><td>BP / FR Kettle Split (WK-1 vs WK-2)</td><td class="num">BP {bp_rt['wk1_pct']}%/{bp_rt['wk2_pct']}% · FR {fr_rt['wk1_pct']}%/{fr_rt['wk2_pct']}%</td></tr>
    </tbody>
  </table>
  <table>
    <thead><tr><th>Sheet '5' Finishing Line Metric</th><th class="num">Empirical Value</th></tr></thead>
    <tbody>
      <tr><td>Valid Hourly Logs Audited</td><td class="num"><strong>{s5['n_valid_hourly_slots']} hrs</strong> ({s5['n_calendar_days_logged']} calendar days)</td></tr>
      <tr><td>Active Hourly Production (MT/hr)</td><td class="num"><strong>{_fmt(s5['hourly_production_mt_active']['mean'], 2)} t/h</strong> (Med {_fmt(s5['hourly_production_mt_active']['median'], 2)}, P90 {_fmt(s5['hourly_production_mt_active']['p90'], 2)})</td></tr>
      <tr><td>Effective Throughput (Incl. Idle/DT)</td><td class="num"><strong>{_fmt(s5['effective_avg_finishing_tph_incl_idle'], 2)} t/h</strong> ({_fmt(s5['active_hour_utilization_pct'], 1)}% active hrs)</td></tr>
      <tr><td>Daily Total Finishing Output</td><td class="num">Med <strong>{_fmt(s5['daily_total_finishing_mt']['median'], 1)} MT/d</strong> (Mean {_fmt(s5['daily_total_finishing_mt']['mean'], 1)})</td></tr>
      <tr><td>Logged Downtime Incidence</td><td class="num">{s5['downtime_flagged_hours']} hrs ({_fmt(s5['downtime_flagged_pct'], 1)}% — centrifuge/dryer/screen #1 named)</td></tr>
    </tbody>
  </table>
</div>

<div class="chart-wrap">
  <img src="{img_14}" alt="Reactor Thermal and Finishing Wall" />
  <div class="chart-cap"><strong>Figure 2 (Chart 14):</strong> Left: Per-reactor heating lag (R1/R2 slowest) and effective jacket UA proxy showing all four vessels below the 22 kW/K descaling threshold. Right: Empirical Sheet '5' finishing throughput (5.69–6.00 t/h) versus downstream demand across Phases 0–3—proving the current finishing line runs near capacity and cannot absorb Phase 2B (9.3+ t/h) or Phase 3 (11.2+ t/h) without expansion.</div>
</div>

<!-- ============================= PAGE 4: MISSING PARAMETERS PART 2 ============================= -->
<div class="page-break"></div>
<h2>3. Missing Parameters Resolved (Part 2): Sasol Wax, Grade 422 &amp; CC3/5T Forensics</h2>
<p>Parameters (c) and (d) resolve the Polywax-1000 vs. Sasol Wax consolidation decision, the BP vs. FR kinetic boundary, and the historical mid-batch CC3/5T upset trend.</p>

<h3>3A. Polywax-1000 vs. Sasol Wax Comparison (Restricted to BP Grade Only — Removing FR Confounding)</h3>
<p>In November, the plant already transitioned <strong>85.4% of batches (129/151)</strong> onto Sasol Wax (up from 0% in Sept–Oct). Within BP grades, Sasol Wax delivered unambiguous quality and cycle-time wins with <strong>zero statistically significant loss in Grade 422 yield</strong>:</p>
<table>
  <thead>
    <tr>
      <th>BP Performance Metric</th><th class="num">Polywax-1000 Med</th><th class="num">Sasol Wax Med</th>
      <th class="num">Delta (Sasol − Poly)</th><th class="num">MW p-value</th><th class="center">Commercial Spec Pass (Poly → Sasol)</th>
    </tr>
  </thead>
  <tbody>
    {"".join(wax_rows_html)}
  </tbody>
</table>
<div class="callout ok">
  <strong>Verdict on Wax Consolidation:</strong> Standardize <strong>100% of BP production on Sasol Wax immediately</strong>. It reduced BP RMTV by <strong>−270 ppm median (−480 ppm mean)</strong>, lifting ≤2,400 ppm RMTV compliance from <strong>47.8% to 93.3%</strong> (p &lt; 0.0001), lifted MBS spec compliance from 74.3% to 84.9%, tightened Grade 422 standard deviation (11.3% → 8.6% while holding median ~69.7%), and shaved −34 min off actual cycle time. Keep Polywax-1000 validation strictly scoped to FR campaigns until fire-test certified on Sasol Wax.
</div>

<div class="two-col">
  <div>
    <h3>3B. Empirical BP vs. FR Recipe &amp; Kinetic Split</h3>
    <table>
      <thead><tr><th>Parameter</th><th class="num">BP (n=415)</th><th class="num">FR (n=37)</th><th class="num">p-val</th></tr></thead>
      <tbody>
        {"".join(grade_rows_html)}
      </tbody>
    </table>
    <p class="small-note">FR runs 100% as dedicated campaigns (all 37 batches in Oct; 0 in Sept/Nov), using lower BPO (65 kg), higher TBPB (14.2 kg), 65 kg Perkadox synergist, 160 kg brominated FR, and 0 AMSD—explaining both its +85m longer bead growth and its much lower RMTV (1,173 ppm median) &amp; higher Mw (~252k vs ~173k).</p>
  </div>
  <div>
    <h3>3C. Mid-Batch CC3 / 5T Intervention Forensics</h3>
    <table>
      <thead><tr><th>Slice</th><th class="num">Batches</th><th class="num">Any Interv.</th><th class="num">Rate %</th><th class="num">CC3 / 5T-S / 5T-L</th></tr></thead>
      <tbody>
        <tr><td><strong>September</strong></td><td class="num">134</td><td class="num">64</td><td class="num"><strong>47.8%</strong></td><td class="num">47 / 20 / 3</td></tr>
        <tr><td><strong>October</strong></td><td class="num">167</td><td class="num">0</td><td class="num"><strong>0.0%</strong></td><td class="num">0 / 0 / 0</td></tr>
        <tr><td><strong>November</strong></td><td class="num">151</td><td class="num">0</td><td class="num"><strong>0.0%</strong></td><td class="num">0 / 0 / 0</td></tr>
        <tr><td>Polywax-1000 (All)</td><td class="num">322</td><td class="num">64</td><td class="num">19.9%</td><td class="num">47 / 20 / 3</td></tr>
        <tr><td>Sasol Wax (All)</td><td class="num">129</td><td class="num">0</td><td class="num"><strong>0.0%</strong></td><td class="num">0 / 0 / 0</td></tr>
      </tbody>
    </table>
    <div class="callout amber" style="margin-top:5px;">
      <strong>Forensic Takeaway:</strong> 100% of historical CC3/5T dumps (64 batches) occurred in September on BP/Polywax-1000, correlating with higher Normal Pushing fallback (34.4% vs 27.6%) and +55.5m longer mean cooling (222.7m vs 167.2m, p=0.0018). Eliminating them in Oct–Nov proved the Pickering window is controllable—<strong>lock in Oct–Nov stabilizer prep SOP and add sub-micron TCP + pH 6.5–7.2 check</strong> before accelerating Stage 1 kinetics in Phase 2.
    </div>
  </div>
</div>

<!-- ============================= PAGE 5: RE-CALIBRATED DES CAPACITY ROADMAP ============================= -->
<div class="page-break"></div>
<h2>4. Re-Calibrated 4-Reactor Flowshop Simulation: Where Capacity Unlocks vs. Strands</h2>
<p>We built an event-driven discrete-event simulation (DES) across 330 operating days/yr (20 Monte Carlo seeds, ±8% stochastic stage jitter) modeling <strong>4 Reactors → Shared Slurry Cooler(s) → Washing Kettles → Shared Continuous Finishing Train (anchored to Sheet '5' ~5.95 t/h &amp; ~526m WK occupancy)</strong>. Simulated baseline ({_fmt(d_base['saleable_eps_mt_per_year'],0,comma=True)} MT/yr; Nov {_fmt(d_nov['saleable_eps_mt_per_year'],0,comma=True)} MT/yr) calibrates within 2–4% of empirical plant output ({_fmt(meta['empirical_annualized_mt_330d'],0,comma=True)} MT/yr).</p>

<table>
  <thead>
    <tr>
      <th>Simulated Plant Scenario</th>
      <th class="num">Active</th><th class="num">Block</th><th class="num">Eff. Cycle</th>
      <th class="num">WK Util</th><th class="num">Fin Util</th><th class="num">Bat/30d</th>
      <th class="num">Saleable MT/yr</th><th class="num">Prime 422 MT/yr</th><th class="num">Uplift</th>
    </tr>
  </thead>
  <tbody>
    {"".join(des_rows_html)}
  </tbody>
</table>

<div class="chart-wrap tall">
  <img src="{img_15}" alt="Re-Calibrated DES Capacity Roadmap" />
  <div class="chart-cap"><strong>Figure 3 (Chart 15):</strong> Top: Realized 4-reactor annual output (re-calibrated DES bars) versus the Research Report's optimistic dashed curve (which assumed 240–300m WK turnaround). Bottom: Effective cycle time decomposed into active reactor/push time, changeover, and downstream pre-push blocking delay (red).</div>
</div>

<div class="callout warn">
  <strong>Two Capital-Sequencing Traps Proven by DES:</strong>
  (1) <strong>Phase 0 Premature TBEC Trap (Row 4):</strong> Spending on 26–30 kg TBEC (-88m Stage 2) while WK occupancy remains ~526m causes pre-push blocking to spike from <strong>80.0m → 153.3m</strong> (WK util 99.9%), stranding 83% of the saving and yielding only +564 MT/yr over Ops-Only Phase 0—10,000 MT/yr below the Research Report's 49.7k MT/yr claim.
  (2) <strong>Phase 2A Downstream Saturation (Row 6A):</strong> Speeding Stage 1+2 before upgrading WK/finishing pushes WK utilization to 91.0% and finishing utilization to 94.3%—leaving zero surge buffer for upsets. Executing <strong>Gate 1 (WK ≤210m + Finishing ≥10.5 t/h) first</strong> unlocks 57.3k MT/yr cleanly with just 5.2m average blocking.
</div>

<!-- ============================= PAGE 6: QUALITY & CHEMISTRY GUARDRAILS ============================= -->
<div class="page-break"></div>
<h2>5. Quality &amp; Chemistry Guardrails Under Current Commercial Specifications</h2>
<p>Per plant commercial objectives, we strictly maintain current commercial specifications (BP RMTV ≤2,400 ppm, Grade 422 ≥65.0%, Pentane 6.4–7.2%, MBS 0.80–1.00 mm, Density 11.4–13.0 g/L) and deploy chemical upgrades <strong>only where required to safely unlock cycle-time compression without breaching spec</strong>.</p>

<table>
  <thead>
    <tr>
      <th>Commercial Quality KPI (Nov BP)</th><th>Approved Spec</th><th class="num">Nov Med</th>
      <th class="num">Nov P10–P90</th><th class="num">In-Spec %</th><th class="center">Margin</th><th>Engineering Guardrail</th>
    </tr>
  </thead>
  <tbody>
    {"".join(spec_rows_html)}
  </tbody>
</table>

<div class="chart-wrap">
  <img src="{img_16}" alt="Cycle Waterfall and Spec Margins" />
  <div class="chart-cap"><strong>Figure 4 (Chart 16):</strong> Left: Phased effective cycle compression from 1,111m baseline down to 619m, showing why operational fixes alone hit a floor until the 415m hardcoded PLC timer block is addressed via gated chemistry in Phases 2B–3. Right: Current November commercial spec pass rates highlighting tight margins on RMTV (P90 = 2,412 ppm) and Grade 422 yield (69.3% in-spec).</div>
</div>

<div class="two-col">
  <div class="callout warn" style="margin:0;">
    <strong>1. Block Optuna Tier 2 TBPB Cuts &amp; Unmodified Stage 2 Trims</strong>
    <ul>
      <li>Current BP uses 12 kg TBPB (0.0585 phr), leaving Nov RMTV at 2,133 ppm mean / 2,412 ppm P90 (11.7% &gt;2,400 ppm).</li>
      <li>Our prior Optuna Tier 2 suggested cutting TBPB 12→8.2 kg; combined with any Stage 2 timer trim, this drives RMTV into the 3,400–5,700+ ppm rejection zone. <strong>Freeze TBPB at ≥12 kg</strong> during Phases 0–1.</li>
      <li><strong>When TBEC Is Justified:</strong> Deploy recalibrated <strong>26–30 kg TBEC</strong> strictly in Phase 2B (after WK turnaround is cut) as the cycle-compression enabler that cuts Stage 2 by −88 min while simultaneously lowering RMTV to ~1,000–1,500 ppm (eliminating the 11.7% spec breach rate).</li>
    </ul>
  </div>
  <div class="callout" style="margin:0;">
    <strong>2. Pentane Safety Interlock &amp; Strict BP/FR Formulation Split</strong>
    <ul>
      <li><strong>7.0% Pentane Cooler Interlock:</strong> With Nov retained pentane at 7.0% median, Slurry Cooler discharge into atmospheric WK-1/WK-2 must stay hard-interlocked at <strong>≤45–50°C</strong> to prevent vapor flashing (-49°C flash point) and surface de-pentaning.</li>
      <li><strong>BP Grade Guardrail (Mw ~173k):</strong> Retain 6–8 kg AMSD chain-transfer agent in Phases 2–3 so bifunctional/CiD upgrades do not push BP Mw above 190k (which hurts customer fast-cycle fusion).</li>
      <li><strong>FR Grade Guardrail (Mw ~252k):</strong> Zero AMSD, <strong>never remove Perkadox/DCP synergist</strong> (65 kg in current FR recipe), cap finishing temperature strictly ≤121–125°C, and pass UL-94 HF-1 / DIN 4102 on every FR trial.</li>
    </ul>
  </div>
</div>

<!-- ============================= PAGE 7: PHASE 0 & PHASE 1 ACTION PLAN ============================= -->
<div class="page-break"></div>
<h2>6. Sequenced Action Plan — Phases 0 &amp; 1 (Months 0–5: Zero &amp; Low CapEx)</h2>
<p>Phases 0 and 1 focus exclusively on high-ROI operational, maintenance, downstream SOP, and low-CapEx thermal upgrades that deliver <strong>+9,893 MT/yr (+26.5%, +41 batches/30d)</strong> before committing major chemical or expansion CapEx.</p>

<h3>Phase 0: Zero-CapEx Stabilization, Slurry Cooler Discipline &amp; WK Audit (Months 0–2 → ~39.2k MT/yr, +5.0%)</h3>
<table>
  <thead>
    <tr>
      <th style="width:7%;">ID</th><th style="width:36%;">Concrete Action Step on Our End</th>
      <th style="width:15%;">Target Area</th><th style="width:18%;">Expected Impact</th>
      <th style="width:11%;">CapEx/OpEx</th><th style="width:13%;">Owner</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>P0-1</strong></td>
      <td><strong>Enforce 100% Slurry Cooler Dispatch &amp; PM:</strong> Eliminate the 24.5% Nov Normal Pushing fallback via scheduled plate-cooler flush/PM (priority on R4 at 38.4% fallback) &amp; enforce ≤45–50°C outlet interlock.</td>
      <td>Slurry Cooler &amp; R1–R4</td>
      <td>Recovers ~57–67m/batch in-reactor cooling + holding (~272m/event).</td>
      <td>Zero CapEx</td>
      <td>Prod. Mgr &amp; Maint.</td>
    </tr>
    <tr>
      <td><strong>P0-2</strong></td>
      <td><strong>Week-1 Physical WK Sub-Step &amp; Finishing Audit:</strong> Time-motion study on WK-1/WK-2 to decompose the 526m occupancy into push (~40m) vs. acid wash/rinse vs. idle wait vs. centrifuge/dryer drain (6.0 t/h Sheet '5').</td>
      <td>WK-1/WK-2 &amp; Finishing</td>
      <td>Pinpoints exact 200+ min of reducible WK wait/wash waste for Phase 1.</td>
      <td>Zero CapEx</td>
      <td>Process Eng. &amp; Shift IC</td>
    </tr>
    <tr>
      <td><strong>P0-3</strong></td>
      <td><strong>Lock Commercial Recipe Floor &amp; Sasol Wax SOP:</strong> Freeze Optuna Tier 2 TBPB cuts (keep ≥12 kg TBPB), standardize 100% BP on Sasol Wax (proven 93.3% RMTV in-spec), and codify Oct–Nov 0%-intervention prep SOP.</td>
      <td>BP Recipe &amp; Lab QC</td>
      <td>Prevents RMTV &gt;2,400 ppm rejections &amp; locks in 0% CC3/5T upsets.</td>
      <td>Zero CapEx</td>
      <td>Process Eng. &amp; QA</td>
    </tr>
    <tr>
      <td><strong>P0-4</strong></td>
      <td><strong>SMED Changeover &amp; Reactor-to-WK Stagger Board:</strong> Pre-weigh chemicals &amp; stage DM water before push ends to cut batch changeover from 41–54m → ≤28m; maintain ≥120m reactor finish stagger.</td>
      <td>R1–R4 Turnaround</td>
      <td>Saves ~13–25m/batch turnaround; prevents &lt;60m clash spikes (+232m hold).</td>
      <td>Zero CapEx</td>
      <td>Shift Incharges</td>
    </tr>
    <tr>
      <td><strong>P0-5</strong></td>
      <td><strong>In-Envelope Tier 1 Trial + Safe Prep for Phase 2:</strong> Run observed-grid <code>5T 1st Var</code> 19→20 kg on R1–R3 (+3–4m safe gain); verify peroxide cold-room (≤20°C) &amp; GC RMTV speciation readiness for future TBEC pilot.</td>
      <td>R1–R3 &amp; QA Lab</td>
      <td>Low-risk validation; removes procurement lead time for Phase 1/2 trials.</td>
      <td>Zero CapEx</td>
      <td>QA &amp; Supply Chain</td>
    </tr>
  </tbody>
</table>

<h3>Phase 1: Low-CapEx Thermal Parity, Hot-Water Hardware &amp; WK SOP Compression (Months 2–5 → ~47.2k MT/yr, +26.5%)</h3>
<table>
  <thead>
    <tr>
      <th style="width:7%;">ID</th><th style="width:36%;">Concrete Action Step on Our End</th>
      <th style="width:15%;">Target Area</th><th style="width:18%;">Expected Impact</th>
      <th style="width:11%;">CapEx/OpEx</th><th style="width:13%;">Owner</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>P1-1</strong></td>
      <td><strong>R1–R4 Wall &amp; Jacket Descaling (Priority R1/R2):</strong> Perform solvent-emulsion / high-pressure hydro-jet descaling + cooling-tower audit to lift effective UA from ~16.6 kW/K to verified <strong>≥25 kW/K</strong> on all 4 reactors.</td>
      <td>R1–R4 Jackets &amp; CT</td>
      <td>Eliminates 13–15m R1/R2 heating lag; cuts Slurry Cooling ~124→106m; restores safety margin.</td>
      <td>Low CapEx</td>
      <td>Plant Maint.</td>
    </tr>
    <tr>
      <td><strong>P1-2</strong></td>
      <td><strong>WK Acid-Wash/Rinse SOP &amp; Finishing Debottleneck (Quick Wins):</strong> Trim WK idle hold &amp; standardize HCl wash/water rinse + eliminate the 4.4% finishing idle/downtime hours to bring T_WK from 526m → <strong>≤330m</strong> &amp; finishing to ~7.5 t/h.</td>
      <td>WK-1/WK-2 &amp; Dryer</td>
      <td><strong>Unlocks the Phase 0 WK wall:</strong> drops pre-push blocking from 80m → 9.5m (WK util 76%).</td>
      <td>Low CapEx</td>
      <td>Downstream Supv.</td>
    </tr>
    <tr>
      <td><strong>P1-3</strong></td>
      <td><strong>Hot DM Water Tank (75–80°C), 55–60°C Pre-Dissolve Tank &amp; Closed Samplers:</strong> Recover cooling waste heat to preheat DM water; pre-dissolve wax/fines externally (NEVER add BPO hot!); add closed side-arm samplers &amp; N2 charge pots.</td>
      <td>Utilities &amp; Charging</td>
      <td>Cuts charging/heating/boxup by ~85m/batch + ~2.6 MT steam saved/batch.</td>
      <td>Low CapEx</td>
      <td>Projects &amp; Utilities</td>
    </tr>
    <tr>
      <td><strong>P1-4</strong></td>
      <td><strong>Pilot Bead-Size Re-Centering &amp; Sub-Micron TCP + pH 6.5–7.2 Buffer:</strong> Re-tune agitator RPM &amp; 1st SDBS/TCP ratio in pilot whenever feed temp rises; upgrade to sub-micron TCP (d50 ≈ 0.6 µm) before any Stage 1 kinetic speedup.</td>
      <td>Stabilizer &amp; Pilot</td>
      <td>Protects Grade 422 yield ≥65% (prevents ±0.2 mm MBS drift) &amp; prevents sticky-stage dumps.</td>
      <td>Low OpEx</td>
      <td>R&amp;D / Process Eng.</td>
    </tr>
    <tr>
      <td><strong>P1-5</strong></td>
      <td><strong>Single-Reactor TBEC Validation Trial (Cleanest Vessel Only):</strong> Once WK util &lt;85% and UA ≥25 kW/K, run 3–5 controlled BP batches at 26–30 kg TBEC (190m Stage 2 @ 121°C) with speciated GC RMTV check.</td>
      <td>Highest-UA Reactor</td>
      <td>Proves −88m Stage 2 cut &amp; RMTV ≤1,500 ppm prior to Phase 2B fleet rollout.</td>
      <td>Low OpEx</td>
      <td>Process Eng. &amp; QA</td>
    </tr>
  </tbody>
</table>

<!-- ============================= PAGE 8: PHASE 2 & PHASE 3 ACTION PLAN ============================= -->
<div class="page-break"></div>
<h2>7. Sequenced Action Plan — Phases 2 &amp; 3 (Months 5–18: Gated Medium &amp; Major CapEx)</h2>
<p>Phases 2 and 3 break through the 415-minute hardcoded PLC timer barrier to lift realized 4-reactor capacity from <strong>47.2k → 57.3k → 67.0k+ MT/yr (+53.5% to +79.6%)</strong> without purchasing a 5th reactor—strictly enforcing a <strong>Downstream-First Gate</strong> before chemistry rollout.</p>

<h3>Phase 2B: Downstream-First WK/Finishing Upgrade + Gated Chemistry (Months 5–10 → ~57.3k MT/yr, +53.5%)</h3>
<table>
  <thead>
    <tr>
      <th style="width:9%;">Gate / ID</th><th style="width:36%;">Concrete Action Step on Our End</th>
      <th style="width:15%;">Target Area</th><th style="width:17%;">Expected Impact</th>
      <th style="width:10%;">CapEx</th><th style="width:13%;">Owner</th>
    </tr>
  </thead>
  <tbody>
    <tr class="row-hi">
      <td><strong>GATE 1<br/>P2-1</strong></td>
      <td><strong>Automated HCl/pH Acidification Loop &amp; Pressurized Blowdown Buffer Tank:</strong> Automate 30% HCl dosing to pH 1.5–2.0 (20m TCP dissolve) &amp; install an agitated 3–5 barg blowdown buffer ahead of WK-1/WK-2 to decouple reactor push from washing.</td>
      <td>WK-1 / WK-2</td>
      <td>Compresses WK occupancy to <strong>≤210–225m</strong> (keeps WK util at 62% &amp; blocking at 5.2m).</td>
      <td>Medium CapEx</td>
      <td>Projects &amp; Inst.</td>
    </tr>
    <tr class="row-hi">
      <td><strong>GATE 1<br/>P2-2</strong></td>
      <td><strong>Continuous Finishing Line Debottleneck (6.0 → ≥10.5 t/h):</strong> Upgrade centrifuge dewatering, fluidized-bed dryer air/heat duty, screening deck throughput, and pentane exhaust ventilation to sustain ~8–10 batches/day cleanly.</td>
      <td>Centrifuge, Dryer, Sieve</td>
      <td>Prevents finishing line saturation (cuts Phase 2A 94% util trap down to 69% util).</td>
      <td>Medium CapEx</td>
      <td>Projects &amp; Prod.</td>
    </tr>
    <tr>
      <td><strong>GATE 2<br/>P2-3</strong></td>
      <td><strong>Fleet Rollout of Recalibrated 26–30 kg TBEC (or Delayed 26–32 kg TAEC):</strong> Replace 12 kg TBPB across all verified UA ≥25 kW/K reactors only <em>after</em> Gate 1 passes; compress Stage 2 finishing hold from 278m → 190m (121°C).</td>
      <td>R1–R4 Stage 2 (BP &amp; FR)</td>
      <td>Saves <strong>−88m/batch</strong> while dropping BP RMTV from ~2,133 to ~1,000–1,500 ppm (benzene-free).</td>
      <td>Modest OpEx</td>
      <td>Process Eng. &amp; QA</td>
    </tr>
    <tr>
      <td><strong>GATE 2<br/>P2-4</strong></td>
      <td><strong>RC1 Calorimetry &amp; Grade-Split Stage 1 Acceleration:</strong> Commission external RC1 thermal safety study, then deploy bifunctional Stage 1 (Trigonox 29-C75/BPO) + earlier pentane (~65% conv) with <strong>strict BP (6–8 kg AMSD) vs. FR (0 AMSD, keep Perkadox, ≤125°C)</strong> split.</td>
      <td>R1–R4 Stage 1</td>
      <td>Saves additional <strong>−55m/batch</strong> in Stage 1; lifts plant to <strong>57,283 MT/yr (239 b/30d)</strong>.</td>
      <td>Low–Med CapEx</td>
      <td>R&amp;D &amp; Safety</td>
    </tr>
  </tbody>
</table>

<h3>Phase 3: Full Plant Intensification Without a 5th Reactor (Months 10–18 → ~67.0k+ MT/yr, +79.6%)</h3>
<table>
  <thead>
    <tr>
      <th style="width:9%;">ID</th><th style="width:36%;">Concrete Action Step on Our End</th>
      <th style="width:15%;">Target Area</th><th style="width:17%;">Expected Impact</th>
      <th style="width:10%;">CapEx</th><th style="width:13%;">Owner</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>P3-1</strong></td>
      <td><strong>Commission 3rd Washing Kettle (WK-3) &amp; 2nd Parallel Slurry Cooler:</strong> Eliminates single-cooler push contention at 9–12 batches/day and cuts WK utilization to 44% (pre-push blocking drops to 0.4 min/batch).</td>
      <td>Downstream Expansion</td>
      <td>Removes all remaining inter-vessel queuing; enables &gt;275 batches/30d.</td>
      <td>Major CapEx</td>
      <td>Capital Projects</td>
    </tr>
    <tr>
      <td><strong>P3-2</strong></td>
      <td><strong>Finishing Train Expansion to ≥12.5–13.0 t/h:</strong> Parallel screening/dryer capacity + pentane VOC recovery matched to 10–12+ batches/day (220–270 MT/day finished beads).</td>
      <td>Finishing &amp; Packing</td>
      <td>Keeps finishing line utilization ≤66% with headroom for maintenance.</td>
      <td>Major CapEx</td>
      <td>Capital Projects</td>
    </tr>
    <tr>
      <td><strong>P3-3</strong></td>
      <td><strong>Cooling-Constrained Continuous Initiator Dosing (CiD @ 108°C) + SIS:</strong> Install agitated Perkadox L-W40 dosing skids with live jacket-calorimetry 80%-duty override and hardwired SIL-rated SIS trip (dT/dt ≥ 1.5–2.0°C/min).</td>
      <td>R1–R4 &amp; Safety (SIS)</td>
      <td>Cuts another ~90m+ from Stage 1/2 → <strong>67.0k MT/yr</strong> conservative (up to 80–88k at full 467m cycle).</td>
      <td>Major CapEx</td>
      <td>Engineering &amp; HSE</td>
    </tr>
    <tr>
      <td><strong>P3-4</strong></td>
      <td><strong>Deploy Hybrid Physics-ML Process Monitoring (SGML / DRTO):</strong> Replace black-box Optuna with mechanistic Arrhenius/UA/Mw core + ML residual tracking for live fouling alerts and batch-to-batch drift control.</td>
      <td>DCS / Analytics</td>
      <td>Eliminates phantom optima; sustains thermal &amp; QC parity year-round.</td>
      <td>Low CapEx</td>
      <td>Data &amp; Automation</td>
    </tr>
  </tbody>
</table>

<div class="callout">
  <strong>Note on Phase 3 Tonnage Upside (67.0k Conservative vs. 88.7k Research Ceiling):</strong> Our re-calibrated DES conservatively projects <strong>66,999 MT/yr (+79.6%, 619m eff. cycle)</strong> assuming measured Phase 1–3 stage reductions relative to our actual 978m Nov process cycle. If full CiD + 125°C BP finishing achieves the Research Report's aggressive 467m cycle after WK-3, 2nd Slurry Cooler, and ≥12.5 t/h finishing are installed, the same 4-reactor hardware supports up to <strong>~80–88k MT/yr</strong> without adding a 5th autoclave.
</div>

<!-- ============================= PAGE 9: NON-NEGOTIABLE GO/NO-GO GATES ============================= -->
<div class="page-break"></div>
<h2>8. Non-Negotiable Quality, Safety &amp; Capacity Go/No-Go Control Gates</h2>
<p>Every process or formulation step moving from <strong>5–50 L pilot autoclave → single highest-UA reactor trial → fleet-wide R1–R4 rollout</strong> must pass all eight quantitative gates below, calibrated specifically to our plant's commercial specifications.</p>

<table>
  <thead>
    <tr>
      <th style="width:16%;">Control Gate</th>
      <th style="width:17%;">Verification Method</th>
      <th style="width:33%;">Non-Negotiable Go/No-Go Acceptance Window</th>
      <th style="width:34%;">Immediate Corrective Trigger / Stop Rule</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>1. RMTV &amp; Free Monomer</strong></td>
      <td>Post-lotting QC + Headspace GC (speciated SM + benzene)</td>
      <td><strong>Commercial Ceiling: ≤2,400 ppm</strong> (≥95% lot pass). <strong>Stage-2 Trim Gate:</strong> RMTV must verify <strong>≤1,800 ppm</strong> on TBEC/TAEC trial before any hold reduction (benzene non-detect).</td>
      <td>Immediately halt any Stage 2 timer trim if lot RMTV &gt;1,800 ppm during trials or &gt;2,200 ppm in routine ops; step TBEC/TAEC up inside 26–32 kg band.</td>
    </tr>
    <tr>
      <td><strong>2. Grade 422 Sieve Yield</strong></td>
      <td>ASTM D1921 Sieve Analysis (0.71–1.00 mm)</td>
      <td><strong>Commercial Spec: ≥65.0%</strong>; maintain or beat baseline median (~69.5–70.0%) within <strong>±1.5 percentage points</strong>; zero oversize agglomerates.</td>
      <td>Re-center agitator RPM &amp; 1st-stage SDBS/TCP ratio in 5–50 L pilot whenever hot DM water, pre-dissolve temp, wax, or TCP grade changes.</td>
    </tr>
    <tr>
      <td><strong>3. Pentane &amp; Cooler Safety</strong></td>
      <td>Headspace GC + Slurry Cooler outlet RTD interlock</td>
      <td><strong>BP: 6.4–7.2 wt%</strong> (FR: 6.0–7.0 wt%) retained in packaged beads; Slurry Cooler outlet entering atmospheric WK-1/WK-2 strictly <strong>≤45–50°C</strong>.</td>
      <td>Auto-lockout push valve if cooler outlet &gt;50°C; require 3–5 barg pressurized blowdown buffer before testing &gt;70°C reactor dump.</td>
    </tr>
    <tr>
      <td><strong>4. MBS &amp; Bulk Density</strong></td>
      <td>Before-Boxup &amp; Post-Lotting Lab QC</td>
      <td><strong>MBS: 0.80–1.00 mm</strong> (boxup target 0.85–0.92 mm); <strong>Density: 11.4–13.0 g/L</strong> (≥92% in-spec).</td>
      <td>Hold Stage 1 advancement if before-boxup MBS drifts outside 0.84–0.94 mm; audit pentane charge &amp; 5G addition if density drops &lt;11.4 g/L.</td>
    </tr>
    <tr>
      <td><strong>5. Grade-Specific Mol. Wt (Mw)</strong></td>
      <td>SEC / GPC &amp; DIN 53726 K-Value</td>
      <td><strong>BP Grades: 165k–190k g/mol</strong> (K ~55–58, fast fusion). <strong>FR Grades: 220k–270k g/mol</strong> (K ~63–66, anti-drip elasticity).</td>
      <td>Tune BP AMSD (6–8 kg) if BP Mw exceeds 190k; keep 0 kg AMSD on FR and never approve a Phase 2/3 FR recipe with Mw &lt;220k.</td>
    </tr>
    <tr>
      <td><strong>6. Mid-Batch CC3 / 5T Upsets</strong></td>
      <td>FMS Intervention Log + pH &amp; Agitator Amps</td>
      <td>Maintain <strong>0.0% mid-batch intervention rate</strong> (locking in Oct–Nov performance); target &lt;0.5% under accelerated Phase 2 kinetics.</td>
      <td>Halt Stage 1 acceleration immediately if sticky-stage agitator torque spikes or aqueous pH drops &lt;6.5; verify sub-micron TCP dispersion &amp; styrene TBC ppm.</td>
    </tr>
    <tr>
      <td><strong>7. FR Fire Compliance</strong></td>
      <td>DIN 4102 B1/B2 &amp; UL-94 HF-1 Fire Testing</td>
      <td><strong>100% pass</strong> (self-extinguishing ≤2s, zero flaming drips) on every FR formulation change; FR Stage 2 strictly <strong>≤121–125°C</strong>.</td>
      <td><strong>Never remove Perkadox/DCP synergist</strong> from FR recipes and never run FR finishing ≥128°C (HBr release &amp; thermal scission risk).</td>
    </tr>
    <tr>
      <td><strong>8. Thermal Margin &amp; WK Ceiling</strong></td>
      <td>Live Jacket Calorimetry (UA) &amp; WK/Finishing Logs</td>
      <td>Every active vessel verified <strong>UA ≥25 kW/K</strong> before Phase 2/3 chemistry (exotherm ≤80% jacket duty; SIS trip dT/dt ≥1.5–2.0°C/min). Sustained <strong>WK util ≤85%</strong> &amp; pre-push hold ≤15m.</td>
      <td>Pull any reactor dropping below <strong>UA = 22 kW/K</strong> for immediate wall/jacket descaling; strictly block Phase 2B chemistry rollout until Gate 1 achieves T_WK ≤210m &amp; finishing ≥9.5–10.5 t/h.</td>
    </tr>
  </tbody>
</table>

<div class="callout ok">
  <strong>Capital Protection Summary:</strong> Treating Gate 8 (<code>UA ≥25 kW/K</code> and <code>WK util ≤85%</code>) as hard engineering prerequisites ensures two things simultaneously: (a) zero risk of localized Trommsdorff runaway on a fouled vessel when kinetics speed up, and (b) zero wasted chemical OpEx stranded behind an un-upgraded Washing Kettle or finishing dryer.
</div>

<!-- ============================= PAGE 10: 30-DAY CHECKLIST & DATA UPGRADES ============================= -->
<div class="page-break"></div>
<h2>9. Immediate 30-Day Shop-Floor Checklist &amp; Top-5 Instrumentation Upgrades</h2>
<p>Execute these concrete floor actions over the next four weeks to capture immediate zero-CapEx hours and close the exact physical measurement gaps needed to lock in Phase 1–2 engineering specs.</p>

<h3>9A. Week-by-Week 30-Day Execution Checklist</h3>
<table>
  <thead>
    <tr>
      <th style="width:11%;">Window</th><th style="width:39%;">Concrete Action Deliverable</th>
      <th style="width:18%;">Owner Role</th><th style="width:32%;">Success Metric / Sign-Off</th>
    </tr>
  </thead>
  <tbody>
    <tr class="row-hi">
      <td><strong>Week 1</strong></td>
      <td><strong>Physical WK-1/WK-2 Sub-Step &amp; Finishing Time-Motion Audit:</strong> Log exact timestamps across 15 consecutive batches for (1) slurry push-in, (2) HCl acid wash, (3) water rinse, (4) idle wait for dryer/centrifuge, and (5) active drain time into Sheet '5' line.</td>
      <td>Process Eng. + Downstream Supv.</td>
      <td>Complete waterfall decomposing the 526m WK median into wash vs. wait vs. drain; exact CapEx vs. SOP split defined.</td>
    </tr>
    <tr>
      <td><strong>Week 1</strong></td>
      <td><strong>Freeze Tier 2 TBPB Cuts &amp; Issue Slurry Cooler Mandate:</strong> Lock BP TBPB ≥12 kg; standardize 100% BP on Sasol Wax; inspect Slurry Cooler plate fouling &amp; R4 routing valve (R4 currently at 38.4% Normal Pushing).</td>
      <td>Production Mgr + Maint. Lead</td>
      <td>Written SOP issued; Slurry Cooler availability target &gt;95% with ≤45–50°C outlet interlock verified.</td>
    </tr>
    <tr>
      <td><strong>Week 2</strong></td>
      <td><strong>R1–R4 Thermal Inspection &amp; Descaling Schedule:</strong> Inspect steam traps, jacket CW flow distribution, and internal wall crust thickness on R1 &amp; R2 first (slowest heating: 98–100m vs. R3/R4 85–87m); schedule Phase 1 descaling window.</td>
      <td>Maintenance &amp; Utilities Eng.</td>
      <td>Baseline wall-crust &amp; steam-trap report signed off; R1/R2 descaling booked to lift UA from ~16.6 → ≥25 kW/K.</td>
    </tr>
    <tr>
      <td><strong>Week 3</strong></td>
      <td><strong>Launch SMED Changeover &amp; Stagger Board:</strong> Pre-stage chemicals &amp; DM water prior to push completion; deploy visual 4-reactor finish-time stagger board (minimum 120m finish spacing) across Shifts A, B, and C.</td>
      <td>Shift Incharges (A/B/C)</td>
      <td>Mean batch changeover cut from 41–54m → ≤28m; &lt;60m reactor finish collisions reduced to zero.</td>
    </tr>
    <tr>
      <td><strong>Week 4</strong></td>
      <td><strong>Prep Phase 1 Hardware RFQs &amp; TBEC Pilot Readiness:</strong> Finalize vendor quotes for 75–80°C hot DM water tank, 55–60°C pre-dissolve tank, and closed samplers; verify ≤20°C peroxide cold storage &amp; lab headspace GC RMTV speciation.</td>
      <td>Projects, QA &amp; Procurement</td>
      <td>Approved Phase 1 Low-CapEx business case (+9,893 MT/yr, rapid payback) &amp; TBEC pilot safety sign-off.</td>
    </tr>
  </tbody>
</table>

<h3>9B. Top-5 Low-Cost PLC &amp; Instrumentation Upgrades (Required Before Phase 2–3 Scale-Up)</h3>
<p>Closing these five logging gaps removes observational confounding, fixes the 225 invalid WK timestamp typos observed in historical sheets, and prepares the plant for live thermal safety monitoring:</p>
<table>
  <thead>
    <tr>
      <th style="width:6%;">#</th><th style="width:26%;">Instrumentation / Logging Upgrade</th>
      <th style="width:38%;">What to Log / Install</th><th style="width:30%;">Operational &amp; Safety Payoff</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>1</strong></td>
      <td><strong>PLC Active vs. Wait Sub-Timestamps</strong></td>
      <td>Split logged holding, cooling, and pushing into <em>active processing</em> vs. <em>downstream wait</em> (WK busy, Slurry Cooler busy, lab-sample wait).</td>
      <td>Stops analytics from conflating reactor chemistry with downstream queuing; quantifies true blocking loss daily.</td>
    </tr>
    <tr>
      <td><strong>2</strong></td>
      <td><strong>Per-Reactor Live Jacket Calorimetry (UA<sub>i</sub>)</strong></td>
      <td>Continuous CW flowmeters + matched inlet/outlet RTDs on R1, R2, R3, and R4 + cooling-tower supply/wet-bulb log.</td>
      <td>Computes real-time UA<sub>i</sub> per vessel, triggers objective descaling at &lt;22 kW/K, and supports CiD safety overrides.</td>
    </tr>
    <tr>
      <td><strong>3</strong></td>
      <td><strong>Automated WK Sub-Step &amp; Finishing Link</strong></td>
      <td>Auto-timestamp WK push-start, push-end, HCl-start, rinse-end, drain-start, and empty-out directly from DCS level switches (replacing manual Excel).</td>
      <td>Eliminates 225+ manual timestamp typos and tracks live WK utilization against the 85% ceiling.</td>
    </tr>
    <tr>
      <td><strong>4</strong></td>
      <td><strong>End-to-End Batch-to-Lot ID Traceability</strong></td>
      <td>Enforce strict <code>Batch No + Reactor</code> linkage from FMS through WK-1/WK-2 to Screening, Pentane Form, and After-Lotting QC.</td>
      <td>Closes the 15–17% unmatched QC gap and the 0% Pentane Form join rate so yield/RMTV shifts tie to exact recipes.</td>
    </tr>
    <tr>
      <td><strong>5</strong></td>
      <td><strong>Headspace GC Speciation of RMTV</strong></td>
      <td>Resolve total RMTV (~2,133 ppm) into residual styrene monomer vs. benzene, ethylbenzene, toluene, and benzaldehyde prior to TBEC trials.</td>
      <td>Verifies monomer scavenging vs. benzene elimination independently during Phase 1/2 TBEC &amp; TAEC trials.</td>
    </tr>
  </tbody>
</table>

<div class="callout" style="margin-top:6px;">
  <strong>Bottom Line for Management:</strong> Do <em>not</em> treat this as an either/or choice between operational optimization and kinetic chemistry. Sequence them cleanly: <strong>Months 0–5</strong> capture +26.5% output (+9,893 MT/yr) via 100% Slurry Cooler dispatch, WK/finishing SOP compression, R1–R4 descaling, and hot-water/pre-dissolve hardware at low risk and zero commercial spec compromise. <strong>Months 5–18</strong> then unlock +53.5% to +79.6% (+20k to +30k+ MT/yr) by upgrading WK/finishing hardware <em>first</em> and deploying recalibrated TBEC/grade-split chemistry strictly behind verified thermal (UA ≥25 kW/K) and RMTV (≤2,400 ppm) gates.
</div>

</body>
</html>
"""
    return html_doc


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate concise 8–12 page management PDF action plan.")
    parser.add_argument("--author", type=str, default="Varun Arya", help="Author displayed on report")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PDF, help="Output PDF file path")
    args = parser.parse_args()

    recon = json.loads(RECON_JSON.read_text(encoding="utf-8"))
    nov = json.loads(NOV_JSON.read_text(encoding="utf-8"))
    holding = json.loads(HOLDING_JSON.read_text(encoding="utf-8"))

    html_str = build_html(args.author, recon, nov, holding)
    tmp_html = args.output.parent / ".tmp_action_plan.html"
    tmp_html.parent.mkdir(parents=True, exist_ok=True)
    try:
        tmp_html.write_text(html_str, encoding="utf-8")
        render_pdf_via_chrome(tmp_html, args.output)
    finally:
        if tmp_html.exists():
            tmp_html.unlink()

    pages = get_pdf_page_count(args.output)
    size_kb = args.output.stat().st_size / 1024.0
    print(f"Management PDF Action Plan -> {args.output}")
    print(f"Author                     -> {args.author}")
    print(f"PDF metadata               -> pages={pages if pages is not None else 'unknown'}, size={size_kb:.1f} KB")


if __name__ == "__main__":
    main()
