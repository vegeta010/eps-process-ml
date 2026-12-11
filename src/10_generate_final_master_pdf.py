"""Phase 10: Generate One Final Unified Master Report PDF (12–15 Pages A4).

Supersedes prior intermediate reports by synthesizing:
  - 452-batch empirical plant & ML pipeline findings,
  - Confirmed physical architecture (`after wk it goes into dryer` — direct WK->Dryer, no slurry buffer),
  - Reconciled kinetic, process-safety, and Theory-of-Constraints audits (Reports #1 and #2),
  - Dedicated Missing Information & Mandatory Verification Gates register for all unverified site items.

Output:
  - outputs/reports/eps_final_master_optimization_report.pdf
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

SYNTH_JSON = Path("data/final_master_synthesis_summary.json")
CHARTS_DIR = Path("outputs/charts")
CHART_17 = CHARTS_DIR / "17_master_audit_reconciliation.png"
CHART_18 = CHARTS_DIR / "18_toc_herbie_wk_buffer_decoupling.png"
CHART_19 = CHARTS_DIR / "19_fr_dual_perkadox_and_rmtv_kinetics.png"
CHART_20 = CHARTS_DIR / "20_reactor_thermal_shift_and_bsd_yield.png"
CHART_21 = CHARTS_DIR / "21_synchronized_bundle_roadmap_and_prime422.png"

DEFAULT_OUTPUT_PDF = Path("outputs/reports/eps_final_master_optimization_report.pdf")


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
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def _badge(text: str) -> str:
    t = str(text).upper()
    if any(k in t for k in ("CONTRADICT", "TRAP", "FAIL", "HIGH", "STOP", "BLOCK", "UNVERIFIED")):
        cls = "badge-red"
    elif any(k in t for k in ("CORRECT", "RECALIB", "PARTIAL", "GATE", "WARN", "MED", "TIGHT")):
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
        raise RuntimeError("No Chrome/Chromium binary found.")
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    abs_html = html_path.resolve()
    abs_pdf = pdf_path.resolve()
    for flag in ("--headless=new", "--headless"):
        cmd = [
            chrome_bin, flag, "--disable-gpu", "--no-sandbox",
            "--disable-dev-shm-usage", "--no-pdf-header-footer",
            f"--print-to-pdf={abs_pdf}", f"file://{abs_html}",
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


def build_html(author: str, s: dict[str, Any]) -> str:
    author_esc = html.escape(author)
    today_str = dt.date.today().strftime("%d %b %Y")

    meta = s["metadata"]
    m1 = s["module_1_mass_balance"]
    m2 = s["module_2_ml_autocorr"]
    m3 = s["module_3_chemistry_rmtv"]
    m4 = s["module_4_shift_and_bsd"]
    des = s["module_5_toc_des"]
    miss = s["module_6_missing_info_register"]
    refs = s["prior_reconciliation_refs"]

    des_map = {d["tag"]: d for d in des}
    d_base = des_map["Baseline"]
    d_ta = des_map["Trap A (Ph1 Rxn)"]
    d_tb = des_map["Trap B (CiD Only)"]
    d_b1a = des_map["Bundle 1A (Cons)"]
    d_b1b = des_map["Bundle 1B (92% OEE)"]
    d_b2 = des_map["Bundle 2 (8 t/h+Buf)"]
    d_b3 = des_map["Bundle 3 (10.5 t/h)"]
    d_b4 = des_map["Bundle 4 (Full CiD)"]

    img_17 = _img_uri(CHART_17)
    img_18 = _img_uri(CHART_18)
    img_19 = _img_uri(CHART_19)
    img_20 = _img_uri(CHART_20)
    img_21 = _img_uri(CHART_21)

    # --- Page 2: 3-Way Cross-Audit Matrix ---
    cross_rows = [
        ("1. Active Plant Constraint ('Herbie')", "Reports #1/#2: WK wall & Sheet '5' 6.0 t/h ceiling cap reactor speedups.", "CONFIRMED BY FLOOR: WK-1 & WK-2 discharge directly into the dryer (no slurry buffer tank), driving 526.4m WK occupancy & 74.5% overlap.", "CONFIRMED BY FLOOR", "Break 6.0 t/h Herbie + add 2-Batch Slurry Buffer Tank BEFORE major reactor chemistry CapEx."),
        ("2. Sheet '5' OEE & 12.4% Mass Gap", "Report #2 assumed 1,432h across 84 days = 82% OEE / 12.4% mass gap -> +13.8% Bundle 1 gain.", "CORRECTED BY DATA: Sheet '5' logged 58 days (Oct 1–Nov 29) at 95.6% active hrs (144 MT/d med); 26 Sept days were unlogged.", "CORRECTED BY DATA", "Report both Bundle 1A (+6.6% Cons.) & 1B (+13.0% OEE Upside) until Gate 0B weigh-scale closure."),
        ("3. 709 WK Logs & 452 vs 448 Batches", "Report #2 flagged 709 WK logs (possible re-wash) & 4 missing reactor batches (possible dumps).", "RESOLVED: 709 WK logs span May 6–Nov 27 (204.7d, 708 unique batches); all 452 FMS rows have valid cycles (4 simply lack changeover entry).", "RESOLVED IN DATA", "Zero hidden aborted dumps or split-batch re-washes; align date windows cleanly in master KPI joins."),
        ("4. ML Leakage & Autocorrelation", "Report #2 warned of random K-fold leakage + serial autocorrelation N_eff shrinkage.", "PARTIALLY CORRECTED: Pipeline already used strict chronological 80/20 + 5-fold TimeSeriesSplit. Empirical rho_1=0.31–0.70 shrinks N_eff to 43–238!", "RECALIBRATED", "Keep TimeSeriesSplit; apply N_eff-adjusted CIs & controlled trials instead of observational causal claims."),
        ("5. FR '65 kg Perkadox' Identity", "Report #2 asked whether 65 kg Perkadox is BPO-75 (Identity A) or DCP synergist (Identity B).", "BOTH CONFIRMED IN FMS: FR charges 65.0 kg 6A (BPO-75) AND 65.0 kg 10D (Perkadox BC-FF, 99% DCP) + 160 kg brominated FR!", "CONFIRMED IN DATA", "Hard-cap FR Stage 2 <=121C (68.8% DCP survival) & mandate DIERS Hybrid PSV sizing (methane gas)."),
        ("6. Step 17 RMTV (n=3 vs n=141)", "Report #2 audited n=3 RMTV points near ~115m Step 17 (+/-745 ppm CI).", "SMOKING GUN (n=141): 115m Step 17 (n=24) averaged 2,975 ppm (75% >2,400 fail!); 135m Nov SOP (n=113) averaged 2,119 +/- 43 ppm (10.6% fail).", "CONFIRMED & PROVEN", "Live plant proof that trimming Step 17 under 12 kg TBPB fails spec; require 26–30 kg TBEC + RMTV DOE in Bundle 3."),
        ("7. Sasol Wax vs. Polywax-1000", "Report #2 warned sequential cutover confounds wax effect with cooling water & fouling.", "CONFIRMED: RMTV drop (-480 ppm) drops to p=0.096 after N_eff penalty (confounded with 115->135m Step 17!), though Pentane (+0.29%) & Cycle (-32m) survive.", "RECALIBRATED", "Keep 100% BP on Sasol Wax (proven safe, 85% live in Nov, 0% upsets); run optional 13-pair ABBA only if reconsidering Polywax."),
        ("8. R4 Lag & Shift B +35m Drag", "Report #2 modeled R4 heavy fouling (UA 12.6) & Shift B +35m operational drag.", "CORRECTED BY DATA: R4 had 38.4% Normal Pushing fallback (not worst UA; all 4 vessels <22 kW/K, R1/R2 slowest heating!). Shift A/B/C KW p=0.58 (outlier tail only).", "CORRECTED BY DATA", "Descale ALL 4 reactors (R1/R2 first for heat lag, R4 for SC routing); standardize SMED/handover across all 3 shifts."),
        ("9. Grade 422 Yield (69.3% -> 76–80%)", "Report #2 asked if internal cut is 0.71–1.00 mm & attributed loss to BSD CV + 6.0 t/h screen.", "PROVEN (n=381): Cut is strictly 0.71–1.00 mm (0.0% err); upstream reactor CV=0.192 & mean=0.887 mm (+0.032 mm coarse) already loses 17.5% oversize!", "CONFIRMED & PROVEN", "Fix BOTH upstream BSD centering/sub-micron TCP (re-center to 0.855 mm, CV<=0.16) AND ultrasonic tumbler screen."),
        ("10. Safety, Cold-Chain & 6 t/h Choke", "Report #2 required DIERS PSV, NFPA 69 LEL, NFPA 77 Type C/D FIBC, <=20C store, & 48h Sheet '5' audit.", "UNVERIFIED ON SITE: User confirmed physical choke, weigh-scale closure, PSV/LEL/FIBC, <=20C room, and GC speciation are not yet available.", "UNVERIFIED — GATED", "Codified in Section 10 Missing Info Register (Gates 0A–0B, E1, S1–S3, L1–L2) as mandatory Go/No-Go stops."),
    ]
    cross_html = "".join(
        "<tr>"
        f"<td><strong>{html.escape(a)}</strong></td>"
        f"<td>{html.escape(b)}</td>"
        f"<td>{html.escape(c)}</td>"
        f"<td class='center'>{_badge(d)}</td>"
        f"<td>{html.escape(e)}</td>"
        "</tr>"
        for a, b, c, d, e in cross_rows
    )

    # --- Page 3: Autocorrelation table ---
    ac_html = "".join(
        "<tr>"
        f"<td><strong>{html.escape(r['label'])}</strong></td>"
        f"<td class='num'>{r['n_nominal']}</td>"
        f"<td class='num'>{_fmt(r['rho1_fleet'], 3)}</td>"
        f"<td class='num'>{_fmt(r['rho1_within_reactor'], 3)}</td>"
        f"<td class='num'>{_fmt(r['tau_int'], 2)}</td>"
        f"<td class='num'><strong>{_fmt(r['n_eff'], 1)}</strong></td>"
        f"<td class='num'>{_fmt(r['se_inflation_factor'], 2)}x</td>"
        "</tr>"
        for r in m2["autocorrelation_table"]
    )
    wax_neff_html = "".join(
        "<tr>"
        f"<td><strong>{html.escape(r['label'])}</strong></td>"
        f"<td class='num'>{r['poly_n']} ({_fmt(r['poly_n_eff'],1)})</td>"
        f"<td class='num'>{r['sasol_n']} ({_fmt(r['sasol_n_eff'],1)})</td>"
        f"<td class='num'>{_fmt(r['mean_delta_sasol_minus_poly'], 2, signed=True)}</td>"
        f"<td class='num'>{_fmt(r['naive_mw_p'], 4)}</td>"
        f"<td class='num'><strong>{_fmt(r['neff_adjusted_p'], 4)}</strong></td>"
        f"<td class='center'>{_badge('YES' if r['survives_neff_alpha_05'] else 'CONFOUNDED')}</td>"
        "</tr>"
        for r in m2["wax_neff_adjusted_tests"]
    )

    # --- Page 6: Step 17 RMTV buckets ---
    s17_html = ""
    for b in m3["rmtv_sample_size_audit"]["bp_step17_buckets"]:
        if b["n_batches"] == 0:
            continue
        s17_html += (
            "<tr>"
            f"<td><strong>{html.escape(b['bucket'])}</strong></td>"
            f"<td class='num'>{b['n_batches']}</td>"
            f"<td class='num'>{_fmt(b['step17_median_min'], 0)}m</td>"
            f"<td class='num'><strong>{_fmt(b['rmtv_mean_ppm'], 0, comma=True)}</strong></td>"
            f"<td class='num'>{_fmt(b['rmtv_median_ppm'], 0, comma=True)}</td>"
            f"<td class='num'>{_fmt(b['rmtv_p90_ppm'], 0, comma=True)}</td>"
            f"<td class='num'>±{_fmt(b['ci95_halfwidth_ppm'], 0)}</td>"
            f"<td class='num'><strong>{_fmt(b['pct_above_2400'], 1, suffix='%')}</strong></td>"
            "</tr>"
        )

    # --- Page 7: Reactor Thermal, Shift, and BSD tables ---
    rx_html = "".join(
        "<tr>"
        f"<td><strong>{r['reactor']}</strong></td>"
        f"<td class='num'>{_fmt(r['heat_60_90_median'],1)}m</td>"
        f"<td class='num'>{_fmt(r['cool_slurry_median'],1)}m</td>"
        f"<td class='num'>{_fmt(r['ua_logged_cw_median_kw_k'],2)}</td>"
        f"<td class='num'><strong>{_fmt(100.0 - r['slurry_cooler_share_pct'],1,suffix='%')}</strong></td>"
        f"<td class='num'>{_fmt(b['mu_mm_median'],3)}</td>"
        f"<td class='num'>{_fmt(b['cv_median'],3)}</td>"
        f"<td class='num'>{_fmt(b['oversize_gt100_median_pct'],1,suffix='%')}</td>"
        f"<td class='num'><strong>{_fmt(b['grade_422_median_pct'],1,suffix='%')}</strong></td>"
        "</tr>"
        for r, b in zip(refs["per_reactor_overall"], m4["reactor_bsd_audit"]["by_reactor"])
    )
    sh_html = "".join(
        "<tr>"
        f"<td><strong>Shift {r['shift']}</strong></td>"
        f"<td class='num'>{r['n_batches']}</td>"
        f"<td class='num'>{_fmt(r['actual_cycle_median'],1)}m</td>"
        f"<td class='num'>{_fmt(r['actual_cycle_mean'],1)}m</td>"
        f"<td class='num'>{_fmt(r['holding_mean'],1)}m</td>"
        f"<td class='num'>{_fmt(r['changeover_mean'],1)}m</td>"
        f"<td class='num'>{_fmt(r['normal_pushing_pct'],1,suffix='%')}</td>"
        "</tr>"
        for r in m4["shift_audit_all_452"]["rows"]
    )

    # --- Page 8: DES Scenarios Table ---
    des_html = ""
    for d in des:
        cls = " class='row-warn'" if "Trap" in d["tag"] else (" class='row-hi'" if "Bundle" in d["tag"] else "")
        des_html += (
            f"<tr{cls}>"
            f"<td><strong>{html.escape(d['scenario'])}</strong></td>"
            f"<td class='num'>{_fmt(d['active_reactor_min'],0)}m</td>"
            f"<td class='num'><strong>{_fmt(d['pre_push_blocking_min'],1)}m</strong></td>"
            f"<td class='num'>{_fmt(d['mean_wk_occupancy_min'],0)}m</td>"
            f"<td class='num'>{_fmt(d['finishing_utilization_pct'],1,suffix='%')}</td>"
            f"<td class='num'>{_fmt(d['batches_per_30d'],1)}</td>"
            f"<td class='num'><strong>{_fmt(d['saleable_eps_mt_per_year'],0,comma=True)}</strong></td>"
            f"<td class='num'>{_fmt(d['prime_422_mt_per_year'],0,comma=True)}</td>"
            f"<td class='num'><strong>{_fmt(d['uplift_vs_baseline_pct'],1,signed=True,suffix='%')}</strong></td>"
            "</tr>"
        )

    # --- Page 13: Missing Information Register ---
    miss_html = "".join(
        "<tr>"
        f"<td><strong>{html.escape(r['gate_id'])}</strong><br/><span class='small-note'>{html.escape(r['category'])}</span></td>"
        f"<td>{html.escape(r['missing_info'])}</td>"
        f"<td>{html.escape(r['why_decisive'])}</td>"
        f"<td>{html.escape(r['verification_step'])}</td>"
        f"<td><strong>{html.escape(r['decision_branch'])}</strong></td>"
        "</tr>"
        for r in miss
    )

    s5_mb = m1["sheet5_58d_vs_84d"]
    wk_mb = m1["wk_709_horizon"]
    fines_mb = m1["off_spec_fines_audit"]
    fr_c = m3["fr_dual_perkadox_confirmation"]
    bsd = m4["reactor_bsd_audit"]

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>EPS Manufacturing Final Master Optimization Report — {author_esc}</title>
<style>
  @page {{
    size: A4 portrait;
    margin: 9mm 9.5mm 12mm 9.5mm;
    @bottom-left {{
      content: "EPS Manufacturing Final Master Optimization Report (Unified Audit & Action Plan) — {author_esc}";
      font-family: 'DejaVu Sans', Arial, sans-serif;
      font-size: 6.8pt;
      color: #4A5568;
    }}
    @bottom-right {{
      content: "Page " counter(page) " of " counter(pages);
      font-family: 'DejaVu Sans', Arial, sans-serif;
      font-size: 6.8pt;
      color: #4A5568;
    }}
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: 'DejaVu Sans', 'Liberation Sans', Arial, sans-serif;
    font-size: 7.55pt;
    line-height: 1.28;
    color: #1A202C;
    margin: 0;
    padding: 0;
  }}
  .page-break {{ page-break-before: always; }}
  .hero {{
    background: linear-gradient(135deg, #0F294A 0%, #1E4E8C 60%, #2B6CB0 100%);
    color: #FFFFFF;
    padding: 13px 15px;
    border-radius: 7px;
    margin-bottom: 9px;
  }}
  .hero h1 {{ margin: 0 0 4px 0; font-size: 14.2pt; letter-spacing: -0.2px; }}
  .hero .subtitle {{ font-size: 8.3pt; color: #E2E8F0; margin: 0 0 7px 0; }}
  .hero-meta {{
    display: flex; justify-content: space-between; flex-wrap: wrap; gap: 6px;
    font-size: 7.4pt; border-top: 1px solid rgba(255,255,255,0.25); padding-top: 5px;
  }}
  .author-pill {{
    background: #ECC94B; color: #1A202C; font-weight: 700;
    padding: 1px 8px; border-radius: 10px;
  }}
  h2 {{
    font-size: 10.6pt; color: #1A365D; border-bottom: 2px solid #2B6CB0;
    padding-bottom: 2.5px; margin: 0 0 6px 0;
  }}
  h3 {{ font-size: 8.6pt; color: #2B6CB0; margin: 7px 0 3.5px 0; }}
  p {{ margin: 0 0 5px 0; }}
  ul {{ margin: 2.5px 0 5px 0; padding-left: 15px; }}
  li {{ margin-bottom: 2px; }}
  .kpi-grid {{
    display: grid; grid-template-columns: repeat(4, 1fr); gap: 6px; margin-bottom: 8px;
  }}
  .kpi-card {{
    background: #F7FAFC; border: 1px solid #CBD5E0; border-top: 3px solid #2B6CB0;
    border-radius: 5px; padding: 6px 8px;
  }}
  .kpi-card.green {{ border-top-color: #2F855A; }}
  .kpi-card.amber {{ border-top-color: #DD6B20; }}
  .kpi-card.navy {{ border-top-color: #1A365D; }}
  .kpi-label {{ font-size: 6.5pt; text-transform: uppercase; color: #4A5568; font-weight: 700; }}
  .kpi-val {{ font-size: 11.4pt; font-weight: 700; color: #1A365D; margin: 1.5px 0; }}
  .kpi-sub {{ font-size: 6.7pt; color: #4A5568; }}
  .callout {{
    background: #EBF8FF; border-left: 4px solid #2B6CB0; padding: 6px 9px;
    border-radius: 3px; margin: 5px 0 7px 0;
  }}
  .callout.warn {{ background: #FFF5F5; border-left-color: #C53030; }}
  .callout.ok {{ background: #F0FFF4; border-left-color: #2F855A; }}
  .callout.amber {{ background: #FFFAF0; border-left-color: #DD6B20; }}
  .two-col {{ display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-bottom: 6px; }}
  table {{
    width: 100%; border-collapse: collapse; margin: 3.5px 0 6px 0; font-size: 6.9pt;
  }}
  table.compact {{ font-size: 6.45pt; line-height: 1.19; }}
  table.compact th, table.compact td {{ padding: 2.1px 3.8px; }}
  th {{
    background: #1A365D; color: #FFFFFF; text-align: left;
    padding: 3.3px 4.5px; font-weight: 700; border: 1px solid #1A365D;
  }}
  td {{
    padding: 2.8px 4.5px; border: 1px solid #CBD5E0; vertical-align: top;
  }}
  tbody tr:nth-child(even) {{ background: #F7FAFC; }}
  tr.row-warn {{ background: #FFF5F5 !important; }}
  tr.row-hi {{ background: #F0FFF4 !important; }}
  td.num, th.num {{ text-align: right; white-space: nowrap; }}
  td.center, th.center {{ text-align: center; }}
  .badge {{
    display: inline-block; padding: 1px 4.5px; border-radius: 7px;
    font-size: 6.1pt; font-weight: 700; white-space: nowrap;
  }}
  .badge-green {{ background: #C6F6D5; color: #22543D; }}
  .badge-amber {{ background: #FEEBC8; color: #744210; }}
  .badge-red {{ background: #FED7D7; color: #822727; }}
  .chart-wrap {{
    text-align: center; margin: 4px 0 4px 0; border: 1px solid #E2E8F0;
    border-radius: 4px; padding: 3.5px; background: #FFFFFF;
  }}
  .chart-wrap img {{ width: 100%; max-height: 67mm; object-fit: contain; display: block; margin: 0 auto; }}
  .chart-wrap.compact img {{ max-height: 57mm; }}
  .chart-wrap.med img {{ max-height: 75mm; }}
  .chart-cap {{ font-size: 6.6pt; color: #4A5568; margin-top: 2.5px; text-align: left; }}
  .small-note {{ font-size: 6.7pt; color: #4A5568; }}
</style>
</head>
<body>

<!-- ============================= PAGE 1: EXECUTIVE SUMMARY ============================= -->
<div class="hero">
  <h1>EPS Manufacturing: Final Master Process Optimization &amp; Debottlenecking Report</h1>
  <div class="subtitle">Definitive 3-Way Cross-Analysis of 452-Batch Empirical ML Pipeline, Kinetic/Patent Literature &amp; Theory-of-Constraints Engineering Audit</div>
  <div class="hero-meta">
    <span><span class="author-pill">Prepared by: {author_esc}</span> &nbsp;|&nbsp; Final Consolidated Edition: {today_str}</span>
    <span>Dataset: 452 Batches · 709 WK Logs · 1,432h Sheet '5' · 381 Sieve BSDs · 141 RMTVs</span>
    <span>Commercial Spec Policy: BP RMTV ≤2,400 ppm · Grade 422 ≥65% · Pentane 6.4–7.2%</span>
  </div>
</div>

<div class="kpi-grid">
  <div class="kpi-card">
    <div class="kpi-label">Calibrated Plant Baseline</div>
    <div class="kpi-val">{_fmt(d_base['saleable_eps_mt_per_year'], 0, comma=True)} MT/yr</div>
    <div class="kpi-sub">Emp. 38,871 MT/yr · 1,089m cycle · 504m direct WK→Dryer</div>
  </div>
  <div class="kpi-card amber">
    <div class="kpi-label">Bundle 1 (Zero CapEx · M0–3)</div>
    <div class="kpi-val">40.6k–43.0k MT/yr</div>
    <div class="kpi-sub">+6.6% (1A Cons.) to +13.0% (1B 92% OEE) · Ops + SC + Audit</div>
  </div>
  <div class="kpi-card green">
    <div class="kpi-label">Bundle 2 (Break Herbie · M3–7)</div>
    <div class="kpi-val">{_fmt(d_b2['saleable_eps_mt_per_year'], 0, comma=True)} MT/yr</div>
    <div class="kpi-sub">+{_fmt(d_b2['uplift_vs_baseline_pct'], 1)}% · 2-Batch Buffer + 8 t/h + Tumbler (41.1k Prime 422)</div>
  </div>
  <div class="kpi-card navy">
    <div class="kpi-label">Bundles 3 → 4 (M7–18)</div>
    <div class="kpi-val">66.6k → 81.0k MT/yr</div>
    <div class="kpi-sub">+75.0% → +113.1% · 10.5–12.5 t/h + TBEC/Split S1 + CiD</div>
  </div>
</div>

<div class="callout warn">
  <strong>Confirmed Physical Plant Diagnosis ("Herbie" Is Downstream, Not R1–R4):</strong>
  Direct plant-floor confirmation establishes that <strong>Washing Kettles WK-1 and WK-2 discharge directly into the Sheet '5' centrifuge/dryer train with NO intermediate slurry buffer tank</strong>. This direct coupling physically explains both the <strong>526.4-minute empirical WK occupancy</strong> and <strong>74.5% dual-WK simultaneous overlap</strong>: each 21.8 MT batch locks a Washing Kettle for ~219 min of trickle-draining at 6.0 t/h plus ~163 min of queue wait for the other kettle. Our 330-day discrete-event simulation proves that investing to speed up R1–R4 reactors alone to 685 min (<strong>Trap A</strong>) or 465 min CiD (<strong>Trap B</strong>) without breaking the 6.0 t/h Sheet '5' ceiling strands <strong>34.9% to 55.3% (20,903–48,265 MT/yr)</strong> of upstream potential and increases finished output by only <strong>+2.5% (+933–938 MT/yr)</strong> while pushing pre-push reactor blocking to <strong>371–588 min/batch</strong>.
</div>

<div class="two-col">
  <div class="callout ok" style="margin:0;">
    <strong>Five Decisive Questions Resolved Directly by Plant Data:</strong>
    <ul>
      <li><strong>Dual-Perkadox FR Confirmed:</strong> FMS proves FR charges <strong>65 kg BPO-75 (6A) AND 65 kg Perkadox BC-FF / DCP (10D)</strong>—explaining 214m bead growth (215.3m predicted) &amp; mandating <strong>≤121°C cap + DIERS Hybrid PSV</strong>.</li>
      <li><strong>Step 17 RMTV Smoking Gun (n=141):</strong> Live plant data proves 115m Step 17 (n=24) averaged <strong>2,975 ppm (75% &gt;2,400 fail!)</strong> vs. 135m Nov SOP (n=113) at <strong>2,119 ± 43 ppm</strong>—forbidding Step 17 trims without 26–30 kg TBEC.</li>
      <li><strong>Grade 422 Cut &amp; BSD Geometry (n=381):</strong> Confirmed strictly <strong>0.71–1.00 mm</strong> (0.0% error); reactor CV=0.192 &amp; μ=0.887 mm (+0.032 mm coarse) already generates 17.5% oversize before Sheet '5' screening.</li>
      <li><strong>Sheet '5' Horizon Resolved:</strong> 1,432h spans <strong>58 Oct–Nov days at 95.6% active hrs (144 MT/d median)</strong>; 26 Sept days were unlogged—bounding Bundle 1 transparently at 40.6k–43.0k MT/yr.</li>
      <li><strong>R4 &amp; Shift B Clarified:</strong> R4 lag is 38.4% Normal Pushing fallback (not worst UA; all 4 reactors sit &lt;22 kW/K, R1/R2 slowest heating); Shift A/B/C medians show no significant difference (KW p=0.58).</li>
    </ul>
  </div>
  <div class="callout amber" style="margin:0;">
    <strong>Missing Site Data Flagged as Hard Go/No-Go Gates (Section 10):</strong>
    <ul>
      <li><strong>Gate 0A (Sheet '5' 6.0 t/h Choke):</strong> Exact mechanical/interlock choke unknown → run <strong>48-hr step-rate audit</strong> before Bundle 2 CapEx.</li>
      <li><strong>Gate 0B (26 Unlogged Sheet '5' Days):</strong> Reconcile 84-day styrene receipts vs. weigh-scale packed EPS to lock Bundle 1 OEE upside.</li>
      <li><strong>Gate S1 (DIERS Hybrid PSV):</strong> Unverified on site → mandatory VSP2/ARSST + PSV verification before FR/TBEC/CiD scale-up.</li>
      <li><strong>Gates S2–S3 (NFPA 69 LEL &amp; NFPA 77 FIBC):</strong> Unverified → mandatory &lt;25% LEL interlocks, ≤305 mm floor pickups, and grounded Type C/D FIBCs before exceeding 6.0 t/h.</li>
      <li><strong>Gates L1–L2 (≤20°C Cold Room &amp; GC Speciation):</strong> Unverified → keep 12 kg TBPB (≤2,400 ppm) in Bundles 1–2 until cold storage &amp; GC speciation clear Bundle 3 TBEC rollout.</li>
    </ul>
  </div>
</div>

<h3>Master Synchronized Plant Roadmap at a Glance (330 Op. Days/yr · 21.8 MT Saleable EPS/Batch)</h3>
<table>
  <thead>
    <tr>
      <th>Investment Bundle &amp; Horizon</th><th>CapEx Tier</th><th>Synchronized Downstream + Upstream Scope</th>
      <th class="num">WK Occ.</th><th class="num">Block</th><th class="num">Saleable MT/yr</th><th class="num">Prime 422 MT/yr</th><th class="num">Uplift</th>
    </tr>
  </thead>
  <tbody>
    <tr><td><strong>Baseline (Direct WK→Dryer)</strong></td><td>—</td><td>6.0 t/h @ 82% cal-OEE, 28% Normal Push, 12kg TBPB, 69.5% 422</td><td class="num">504m</td><td class="num">45.6m</td><td class="num">38,039</td><td class="num">26,437</td><td class="num">Base</td></tr>
    <tr class="row-warn"><td><strong>Trap A / B (Reactor-Only!)</strong></td><td>Wasted</td><td>Ph1 (685m) or CiD (465m) reactors under unchanged 6.0 t/h direct</td><td class="num">532m</td><td class="num"><strong>371–588m</strong></td><td class="num">38,975</td><td class="num">27,087</td><td class="num"><strong>+2.5%</strong></td></tr>
    <tr class="row-hi"><td><strong>Bundle 1A / 1B (Months 0–3)</strong></td><td>Zero CapEx</td><td>100% SC, SMED, 48h Sheet '5' audit, OEE 86→92%, lock Sasol &amp; 12kg TBPB</td><td class="num">448–487m</td><td class="num">31–44m</td><td class="num"><strong>40.6k–43.0k</strong></td><td class="num">28.2k–30.5k</td><td class="num"><strong>+6.6–13.0%</strong></td></tr>
    <tr class="row-hi"><td><strong>Bundle 2 (Months 3–7)</strong></td><td>Low–Med</td><td><strong>2-Batch Slurry Buffer + 8.0 t/h</strong> + R1–R4 descale + Hot DM + Tumbler (76% 422)</td><td class="num"><strong>153m</strong></td><td class="num"><strong>3.7m</strong></td><td class="num"><strong>54,111</strong></td><td class="num"><strong>41,124</strong></td><td class="num"><strong>+42.3%</strong></td></tr>
    <tr class="row-hi"><td><strong>Bundle 3 (Months 7–12)</strong></td><td>Medium</td><td><strong>10.5 t/h</strong> + Auto HCl + <strong>26–30kg TBEC/TAEC</strong> (&lt;1,200 RMTV) + Split S1 (78% 422)</td><td class="num"><strong>122m</strong></td><td class="num"><strong>3.3m</strong></td><td class="num"><strong>66,566</strong></td><td class="num"><strong>51,922</strong></td><td class="num"><strong>+75.0%</strong></td></tr>
    <tr class="row-hi"><td><strong>Bundle 4 (Months 12–18)</strong></td><td>Major</td><td><strong>12.5 t/h Dual</strong> + WK-3 + 2nd SC + <strong>108°C CiD (L-W40) + SIS</strong> + Hybrid DRTO</td><td class="num"><strong>112m</strong></td><td class="num"><strong>0.2m</strong></td><td class="num"><strong>81,045</strong></td><td class="num"><strong>63,215</strong></td><td class="num"><strong>+113.1%</strong></td></tr>
  </tbody>
</table>

<!-- ============================= PAGE 2: 3-WAY MASTER CROSS-AUDIT MATRIX ============================= -->
<div class="page-break"></div>
<h2>1. Master 3-Way Cross-Audit Matrix (452-Batch ML Data vs. Research Reports #1 &amp; #2)</h2>
<p>This consolidated audit arbitrates every discrepancy across our 452-batch ML analytics, the initial 36-page Cross-Audit Report, and the 37-page Theory-of-Constraints/Kinetic/Safety Audit—establishing one single source of truth for management execution.</p>

<table class="compact">
  <thead>
    <tr>
      <th style="width:16%;">Audit Dimension</th>
      <th style="width:22%;">Prior Research Audit Claim</th>
      <th style="width:28%;">Verified Plant &amp; Empirical Reality</th>
      <th class="center" style="width:11%;">Verdict</th>
      <th style="width:23%;">Decisive Engineering Action</th>
    </tr>
  </thead>
  <tbody>
    {cross_html}
  </tbody>
</table>

<div class="chart-wrap compact">
  <img src="{img_17}" alt="Cross-Dataset Horizon and Autocorrelation Audit" />
  <div class="chart-cap"><strong>Figure 1 (Chart 17):</strong> Left: Calendar horizon reconciliation proving 709 WK logs span 205 days (May–Nov) while Sheet '5' covers 58 Oct–Nov days at 95.6% active hours (missing 26 Sept days). Right: Empirical serial autocorrelation (ρ₁) shrinks effective independent sample size (N_eff) by 1.6×–5.6× across sequential batch KPIs.</div>
</div>

<!-- ============================= PAGE 3: MASS BALANCE & ML STATISTICAL AUDIT ============================= -->
<div class="page-break"></div>
<h2>2. Cross-Dataset Mass Balance Closure &amp; ML Statistical Rigor Audit</h2>
<h3>2A. Reconciling All Four Plant Datasets &amp; Off-Spec / Fines Ledger</h3>
<table>
  <thead>
    <tr>
      <th>Plant Dataset</th><th>Date Window &amp; Volume</th><th>Empirical Run Rate / Metric</th><th>Reconciliation Resolution</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>Reactor Master (`FMS`)</strong></td>
      <td>{m1['reactor_452_vs_448']['rx_min_date']} → {m1['reactor_452_vs_448']['rx_max_date']}<br/><strong>452 batches</strong> (83.65d)</td>
      <td>5.403 b/d · 1,066m eff. cycle · <strong>38,871 MT/yr</strong> (330d × 21.8 MT)</td>
      <td>All 452 rows have valid cycle durations (451 end timestamps; 448 changeover entries). The 4-row delta (452 vs 448) is blank changeover fields—<strong>zero hidden aborted dumps</strong>.</td>
    </tr>
    <tr>
      <td><strong>Washing Kettle Logs</strong></td>
      <td>{wk_mb['wk_min_date']} → {wk_mb['wk_max_date']}<br/><strong>{wk_mb['n_valid_wk_intervals']} valid logs</strong> ({wk_mb['wk_span_days']}d)</td>
      <td>Med <strong>526.4m</strong> occupancy · 74.5% dual-WK overlap · 708 unique batches</td>
      <td>Spans 205 calendar days (pre-Sept history included); only <strong>1 batch</strong> had &gt;1 WK entry—proving 709 logs are a wider date horizon, not split re-washes.</td>
    </tr>
    <tr>
      <td><strong>Sheet '5' Finishing</strong></td>
      <td>{s5_mb['s5_min_date']} → {s5_mb['s5_max_date']}<br/><strong>1,432 hrs across 58 logged days</strong></td>
      <td><strong>5.95–6.00 t/h active</strong> (95.6% active hrs; med <strong>144.0 MT/d</strong>; 8,143 MT total)</td>
      <td>Missing 26 days are Sept 6–30 (before Sheet '5' logging began Oct 1). On overlapping Oct–Nov dates, Sheet '5' logged 8,143 MT vs 6,867 MT nominal reactor output (118.6%—reflecting nominal 6 t/h entry or WIP drain). <strong>Verify via Gate 0B weigh-scale closure.</strong></td>
    </tr>
    <tr>
      <td><strong>Daily Off-Spec / Fines</strong></td>
      <td>15 logged dates (45 shift rows)</td>
      <td>Off-spec gen: <strong>0.0 MT</strong> (recycled 278 kg/shift); BP Fines: <strong>3.5 MT gen / 7.2 MT recycled</strong></td>
      <td>Logged fines/off-spec are actively recycled back into batches (not explaining a 12.4% loss); confirms the 12.4% raw-total delta is the unlogged Sept calendar gap.</td>
    </tr>
  </tbody>
</table>

<h3>2B. ML Pipeline Audit: Leak-Free Validation Confirmed, Serial Autocorrelation Quantified</h3>
<p>{html.escape(m2['cv_methodology_verification'])} However, sequential autocorrelation driven by reactor fouling, multi-day campaigns, and cooling-water drift still shrinks effective independent sample size (<i>N</i><sub>eff</sub> = <i>N</i> / τ<sub>int</sub>), inflating naive observational p-values:</p>

<div class="two-col">
  <table class="compact">
    <thead>
      <tr><th>Process / Quality KPI</th><th class="num">N</th><th class="num">ρ₁ Fleet</th><th class="num">ρ₁ In-Rx</th><th class="num">τ_int</th><th class="num">N_eff</th><th class="num">SE×</th></tr>
    </thead>
    <tbody>
      {ac_html}
    </tbody>
  </table>
  <div>
    <table class="compact">
      <thead>
        <tr><th>BP Wax Shift (Sasol − Poly)</th><th class="num">Poly N (eff)</th><th class="num">Sasol N (eff)</th><th class="num">Delta</th><th class="num">Naive p</th><th class="num">N_eff p</th><th class="center">Causal?</th></tr>
      </thead>
      <tbody>
        {wax_neff_html}
      </tbody>
    </table>
    <div class="callout amber" style="margin-top:4px;">
      <strong>Critical Statistical Discovery:</strong> Naive Mann-Whitney gave p&lt;0.0001 for Sasol Wax cutting BP RMTV by −480 ppm. Once penalized for autocorrelation (Polywax <i>N</i><sub>eff</sub> = 10.7), the adjusted p-value rises to <strong>p=0.096</strong>—because early Polywax batches ran a <strong>115m Step 17</strong> while November Sasol batches ran <strong>135m Step 17</strong>! Pentane (+0.29%, p&lt;0.0001) and Process Cycle (−31.7m, p=0.023) survive <i>N</i><sub>eff</sub> adjustment, confirming Sasol Wax is operationally safe while warranting controlled trials before claiming wax alone fixes RMTV.
    </div>
  </div>
</div>

<!-- ============================= PAGE 4: THEORY OF CONSTRAINTS ("HERBIE") ============================= -->
<div class="page-break"></div>
<h2>3. Theory of Constraints ("Herbie"): Direct WK→Dryer Choke &amp; Slurry Buffer Decoupling</h2>
<p>Applying Goldratt's Theory of Constraints and Little's Law (<i>L</i> = λ<i>W</i>) to our <strong>confirmed plant architecture (WK-1 and WK-2 discharge directly into the Sheet '5' centrifuge/dryer without an intermediate slurry tank)</strong> proves that the continuous finishing line—not R1–R4—governs plant output:</p>

<div class="two-col">
  <table>
    <thead>
      <tr><th>Washing Kettle Sub-Operation</th><th class="num">Duration</th><th class="num">Share</th><th>Confirmed Physical Mechanism</th></tr>
    </thead>
    <tbody>
      <tr><td><strong>1. Reactor Push-In (Step 21)</strong></td><td class="num">40.0m</td><td class="num">7.6%</td><td>Slurry transfer from R1–R4 via Slurry Cooler (≤45–50°C outlet).</td></tr>
      <tr><td><strong>2. Acid Wash, Rinse &amp; Decant</strong></td><td class="num">105.0m</td><td class="num">19.9%</td><td>30% HCl acidification (pH 1.5–2.0) to dissolve TCP, rinse to pH &gt;6, decant.</td></tr>
      <tr class="row-warn"><td><strong>3. Direct Dryer Drain (@ 6.0 t/h)</strong></td><td class="num"><strong>218.9m</strong></td><td class="num"><strong>41.6%</strong></td><td>Directly metering 21.8 MT out of WK into 6.0 t/h dryer (3.65 hr lock!).</td></tr>
      <tr class="row-warn"><td><strong>4. Downstream Queue Wait</strong></td><td class="num"><strong>162.5m</strong></td><td class="num"><strong>30.9%</strong></td><td>Washed kettle sits idle waiting for the other WK to finish draining or screen cleans.</td></tr>
      <tr><td><strong>Total Empirical WK Occupancy</strong></td><td class="num"><strong>526.4m</strong></td><td class="num"><strong>100%</strong></td><td><strong>72.5% (381m) of WK occupancy is pure Sheet '5' draining &amp; blocking!</strong></td></tr>
    </tbody>
  </table>
  <div class="callout ok" style="margin:0;">
    <strong>Architectural Fix — Dedicated 2-Batch (~100–120 m³) Agitated Intermediate Slurry Buffer Tank (Bundle 2):</strong>
    <ul>
      <li>Mirrors Versalis Extir® licensed suspension plants by physically decoupling batch washing from continuous dewatering/drying.</li>
      <li>WK-1 &amp; WK-2 complete push (33m) + HCl wash/rinse (65–95m) and execute a <strong>25-minute high-capacity slurry pump dump</strong> into the agitated buffer tank, immediately freeing the kettle!</li>
      <li><strong>Modeled Impact:</strong> Collapses WK occupancy from <strong>504–526 min → 153 min</strong> (Bundle 2) and <strong>122 min</strong> (Bundle 3), drops WK utilization from 92–99% → 40%, and cuts pre-push reactor blocking from 45.6m → <strong>3.7 min/batch</strong>—tripling two-kettle capacity without buying WK-3 until Bundle 4!</li>
    </ul>
  </div>
</div>

<div class="chart-wrap med">
  <img src="{img_18}" alt="ToC Herbie WK Buffer Decoupling and Stranded Traps" />
  <div class="chart-cap"><strong>Figure 2 (Chart 18):</strong> Left: Decomposing confirmed 526.4m direct WK→Dryer occupancy vs. 153m / 122m after installing the 2-batch Intermediate Slurry Buffer Tank. Right: 330-day DES proving Reactor-Only upgrades (Trap A &amp; Trap B) strand 35%–55% of upstream capacity behind the 6.0 t/h Sheet '5' wall, whereas Synchronized Bundles 1–4 lift realized output to 81.0k MT/yr.</div>
</div>

<!-- ============================= PAGE 5: DIAGNOSING THE 6.00 T/H SHEET '5' CEILING ============================= -->
<div class="page-break"></div>
<h2>4. Engineering Diagnosis of the 5.95–6.00 t/h Sheet '5' Finishing Ceiling</h2>
<p>Across 1,432 logged hours (58 Oct–Nov days), active Sheet '5' hourly output is flat-clamped at <strong>5.95–6.00 t/h (P25=6.0, P50=6.0, P75=6.0, P90=6.0)</strong>. Because the exact physical choke is currently unverified (<strong>Gate 0A</strong>), plant engineering must run a <strong>48-hour step-rate diagnostic audit</strong> across all five sequential Sheet '5' sub-units before locking Bundle 2 CapEx:</p>

<table class="compact">
  <thead>
    <tr>
      <th style="width:17%;">Candidate Sheet '5' Sub-Unit</th>
      <th style="width:26%;">Mechanical / Process Physics Limit</th>
      <th style="width:24%;">Diagnostic Signature During 48-hr Step-Rate Test (&gt;6.0 t/h)</th>
      <th style="width:33%;">Targeted Debottlenecking Upgrade (to 8.0 → 10.5 → 12.5 t/h)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>1. Dewatering Centrifuge</strong><br/>(Pusher / Decanter)</td>
      <td>Slurry solids overload basket drainage or scroll torque; wet cake moisture climbs &gt;2% entering dryer.</td>
      <td>Centrifuge motor amps ≥85–90% FLA, rising vibration, or cake moisture spikes &gt;2.0–2.5% above 6.0 t/h.</td>
      <td>Install static <strong>wedge-wire / DSM pre-dewatering screen</strong> upstream to reject free water (low CapEx), or upgrade to multi-stage pusher/sliding centrifuge (&lt;0.5% cake moisture).</td>
    </tr>
    <tr>
      <td><strong>2. Low-Temp Flash / Fluid-Bed Dryer</strong></td>
      <td>Air mass ratio (1.3–1.9 kg air/kg EPS = 6.6–9.6k m³/h @ 6 t/h vs 11–16k @ 10 t/h); inlet air must stay ≤30–40°C to avoid pentane loss.</td>
      <td>Dryer exhaust nears saturation; exit bead moisture climbs <strong>&gt;0.4–0.5%</strong>, triggering screen caking &amp; flow faults.</td>
      <td>Increase ambient-to-30°C blower airflow (never overheat beads!) and add a <strong>vertical countercurrent shaft post-dryer/conditioner</strong> (cuts moisture 0.1–0.25% while equilibrating pentane).</td>
    </tr>
    <tr>
      <td><strong>3. Pentane LEL Ventilation Interlock</strong></td>
      <td>Dryer pentane emissions average 2.77 g/kg EPS (2× peaks = 5.54 g/kg); NFPA 69 mandates &lt;25% LEL (3,750 ppm) &amp; workplace ≤20% LEL.</td>
      <td>Exhaust LEL analyzer approaches 15–20% LEL alarm/trip at 6.0 t/h, clamping PLC slurry feed pump.</td>
      <td>Scale dilution airflow proportionally (<strong>4,008 → 5,009 → 6,011 m³/h</strong> peak min @ 8–12 t/h) with floor pickups ≤305 mm routed to boiler/thermal oxidizer + NFPA 68/69 isolation.</td>
    </tr>
    <tr>
      <td><strong>4. Vibrating Screening Deck</strong></td>
      <td>VSMA bed depth must stay &lt;2.5–4× aperture (1.8–4.0 mm on 0.71–1.00 mm Grade 422); near-mesh beads peg square wire cloth.</td>
      <td>Pushing &gt;6.0 t/h floods deck bed, causing fines carryover into oversize and immediate Grade 422 yield drop.</td>
      <td>Upgrade to <strong>2,400–2,600 mm Allgaier/Minox multi-deck ultrasonic tumbler screen</strong> (3.6–5.3 m²/deck, 90–99% efficiency, anti-blinding ultrasonics/air-knives).</td>
    </tr>
    <tr>
      <td><strong>5. Coating / Conveying / FIBC Bagger</strong></td>
      <td>A single 1,000 kg FIBC/octabin filling station averaging 6 bags/hr = <strong>exact 6.00 t/h clamp</strong>; high conveying velocity raises static risk.</td>
      <td>Centrifuge/dryer/screens sit &lt;75% load while surge hopper above bagger hits high-high trip at 6.0 t/h.</td>
      <td>Install <strong>dual-head semi-automated Type C/D grounded FIBC/octabin filler</strong> (12–15 t/h — lowest-CapEx unlock!) + verify GMS/GTS/ZnSt₂ antistatic coating.</td>
    </tr>
  </tbody>
</table>

<h3>Quantitative Coupling: Sheet '5' Finishing Ceiling vs. Maximum Absorbable R1–R4 Reactor Cadence</h3>
<table>
  <thead>
    <tr>
      <th>Sheet '5' Peak Rate &amp; Effective OEE</th><th class="num">Effective Net Rate</th><th class="num">Max Annual Capacity (330d)</th>
      <th class="num">Max Cadence Absorbed</th><th class="num">Min R1–R4 Cycle Absorbed</th><th>Synchronized Bundle Role</th>
    </tr>
  </thead>
  <tbody>
    <tr><td><strong>6.0 t/h @ 82% Cal-OEE</strong> (Calibrated Base)</td><td class="num">4.92 t/h</td><td class="num">38,966 MT/yr</td><td class="num">5.42 b/d</td><td class="num">1,063 min</td><td>Active ceiling today; any reactor cut &lt;1,060m strands.</td></tr>
    <tr><td><strong>6.0 t/h @ 86% Cal-OEE</strong> (Bundle 1A Cons.)</td><td class="num">5.16 t/h</td><td class="num">40,867 MT/yr</td><td class="num">5.68 b/d</td><td class="num">1,014 min</td><td>Conservative Zero-CapEx cap if Sept days were unlogged.</td></tr>
    <tr><td><strong>6.0 t/h @ 92% Cal-OEE</strong> (Bundle 1B Upside)</td><td class="num">5.52 t/h</td><td class="num">43,718 MT/yr</td><td class="num">6.08 b/d</td><td class="num">948 min</td><td>Hard ceiling of Zero-CapEx exploitation; absorbs 944m SOP.</td></tr>
    <tr class="row-hi"><td><strong>8.0 t/h @ 90% OEE + 2-Batch Buffer</strong></td><td class="num">7.20 t/h</td><td class="num"><strong>57,024 MT/yr</strong></td><td class="num">7.93 b/d</td><td class="num">726 min</td><td><strong>Bundle 2:</strong> Breaks Herbie; absorbs thermal + hot-DM reactors.</td></tr>
    <tr class="row-hi"><td><strong>10.5 t/h @ 90% OEE + 2-Batch Buffer</strong></td><td class="num">9.45 t/h</td><td class="num"><strong>74,844 MT/yr</strong></td><td class="num">10.41 b/d</td><td class="num">554 min</td><td><strong>Bundle 3:</strong> Absorbs 26–30 kg TBEC/TAEC + Split Stage 1.</td></tr>
    <tr class="row-hi"><td><strong>12.5 t/h @ 92% OEE (Dual Train + WK-3)</strong></td><td class="num">11.50 t/h</td><td class="num"><strong>91,080 MT/yr</strong></td><td class="num">12.66 b/d</td><td class="num">455 min</td><td><strong>Bundle 4:</strong> Absorbs full 108°C CiD intensification cleanly.</td></tr>
  </tbody>
</table>

<!-- ============================= PAGE 6: POLYMERIZATION CHEMISTRY ARBITRATED ============================= -->
<div class="page-break"></div>
<h2>5. Polymerization Chemistry Audit: Dual-Perkadox FR, n=141 RMTV Proof &amp; Wax Verdict</h2>

<h3>5A. Empirical Proof of the Step 17 RMTV Scavenging Cliff (n=141 Post-Lotting Batches)</h3>
<p>While <code>Reactor Data</code> only logged 4 RMTV samples, <code>After loting Testings</code> provides <strong>n=141 batches (137 BP + 4 FR)</strong>—delivering live plant proof of why unmodified Stage 2 trimming destroys commercial compliance:</p>
<table>
  <thead>
    <tr>
      <th>BP Step 17 Duration Regime (12 kg TBPB @ 121.5°C)</th><th class="num">n</th><th class="num">Step 17 Med</th>
      <th class="num">Mean RMTV</th><th class="num">Med RMTV</th><th class="num">P90 RMTV</th><th class="num">95% CI (±)</th><th class="num">&gt;2,400 Spec Fail</th>
    </tr>
  </thead>
  <tbody>
    {s17_html}
    <tr class="row-hi">
      <td><strong>FR Grade (Dual-Perkadox: 14.2kg TBPB + 65kg DCP)</strong></td><td class="num">4</td><td class="num">135m</td>
      <td class="num"><strong>1,187</strong></td><td class="num">1,173</td><td class="num">1,328</td><td class="num">±238</td><td class="num"><strong>0.0%</strong></td>
    </tr>
  </tbody>
</table>
<p class="small-note"><strong>Decisive Commercial Ruling:</strong> Running 12 kg TBPB at 115 min (n=24, Sept–Oct) pushed mean RMTV to <strong>2,975 ppm (75.0% breaching the 2,400 ppm ceiling!)</strong>. Locking Step 17 at 135 min (n=113, Nov) brought RMTV down to <strong>2,119 ± 43 ppm (10.6% breach)</strong>—leaving zero margin for empirical hold trims or Optuna Tier 2 TBPB cuts (12→8.2 kg). <strong>Action:</strong> Keep ≥12 kg TBPB @ 135m through Bundles 1–2 (holding ≤2,400 ppm commercial spec while Sheet '5' is expanded), run the <strong>Multi-Point Speciated RMTV DOE</strong> in parallel, and deploy <strong>26–30 kg TBEC (or 28 kg delayed TAEC)</strong> in Bundle 3 to cut Stage 2 by −68 to −88 min while driving RMTV to ~918–1,224 ppm (residual styrene &lt;1,000 ppm, benzene-free).</p>

<h3>5B. Confirmed Dual-Identity "65 kg Perkadox" in FR Formulations (n=37 Batches)</h3>
<p>Direct inspection of <code>FMS</code> recipe headers confirms <strong>BOTH chemical identities appear simultaneously</strong> on every FR batch: <code>6A(Benzoyl peroxide-75)</code> = <strong>65.0 kg</strong> (0.2378 phr active BPO, down from 93.0 kg in BP) <strong>AND</strong> <code>10D(Perkadox BC-FF)</code> = <strong>65.0 kg</strong> (99% Dicumyl Peroxide, 0.317 phr, up from 1.0 kg in BP), paired with <strong>160.0 kg brominated FR (10H)</strong>, <strong>14.2 kg TBPB (6B)</strong>, and <strong>0 kg AMSD</strong>. Square-root radical scaling (√(93/65)) predicts <strong>215.3 min</strong> FR bead growth (matching empirical <strong>214.0 min</strong> within 0.6%) and <strong>252.8k Mw</strong> (matching empirical <strong>252.2k Mw</strong> within 0.2%). Because 65 kg DCP acts as both fire synergist and gas generator: <strong>(1) hard-cap FR Stage 2 strictly at ≤121°C</strong> (preserving 68.8% DCP vs. 57.1% warning at 125°C and 39.1% fire-test failure at 130°C), <strong>(2) never accelerate FR Stage 1 with extra monofunctional BPO-75</strong> (use bifunctional/CiD in Bundles 3–4), and <strong>(3) audit FR reactors as DIERS Hybrid Systems</strong> (non-condensable methane gas venting).</p>

<div class="chart-wrap">
  <img src="{img_19}" alt="RMTV n=141 and Dual Perkadox FR DCP Survival" />
  <div class="chart-cap"><strong>Figure 3 (Chart 19):</strong> Left: Empirical post-lotting RMTV (n=141) showing 135m Sasol BP sitting right under the 2,400 ppm ceiling, why trimming Step 17 with 12 kg TBPB fails catastrophically, and how 28 kg TBEC solves speed &amp; RMTV together. Right: Confirmed 65 kg DCP survival curve proving why FR finishing must remain strictly capped at ≤121°C.</div>
</div>

<!-- ============================= PAGE 7: THERMAL, SHIFT & BSD DIAGNOSTICS ============================= -->
<div class="page-break"></div>
<h2>6. Reactor Thermal Parity (R1–R4), Shift Audit &amp; Upstream Grade 422 BSD (n=381)</h2>
<p>Empirical cross-checking resolves three plant-floor anomalies highlighted in the research audit—separating true mechanical fouling from operational routing and proving why Grade 422 yield sits near 69.5%:</p>

<div class="two-col">
  <div>
    <h3>6A. R1–R4 Thermal, Routing &amp; Reactor BSD Table</h3>
    <table class="compact">
      <thead>
        <tr><th>Rx</th><th class="num">Heat 60–90</th><th class="num">Cool SC</th><th class="num">UA kW/K</th><th class="num">NP %</th><th class="num">BSD μ</th><th class="num">CV</th><th class="num">&gt;1.0mm</th><th class="num">422 %</th></tr>
      </thead>
      <tbody>
        {rx_html}
      </tbody>
    </table>
    <p class="small-note"><strong>R4 vs. R1/R2 Paradox Resolved:</strong> R4 looks slow overall due to <strong>38.4% Normal Pushing fallback</strong> (vs 23–27% on R1–R3), yet on Slurry Cooler runs R4 has the highest UA (17.07 kW/K) and fastest heating (74.5m). Conversely, <strong>R1 (98m Nov) &amp; R2 (100m Nov)</strong> have the steepest heating lag, and <strong>98.2% of all fleet batches sit below the 22 kW/K descaling trigger</strong> (median 16.64 kW/K; CW inlet fell only 1.79°C). <strong>Action:</strong> Descale ALL 4 reactors to UA ≥25 kW/K (R1/R2 first for heating; fix R4 Slurry Cooler routing/strainers).</p>
  </div>
  <div>
    <h3>6B. Shift A / B / C Cycle &amp; Outlier Audit (n=452)</h3>
    <table class="compact">
      <thead>
        <tr><th>Shift</th><th class="num">n</th><th class="num">Med Cyc</th><th class="num">Mean Cyc</th><th class="num">Hold Mean</th><th class="num">Chg Mean</th><th class="num">NP %</th></tr>
      </thead>
      <tbody>
        {sh_html}
      </tbody>
    </table>
    <p class="small-note"><strong>Shift B Reality Check:</strong> Kruskal-Wallis tests show <strong>no significant difference across shifts</strong> (actual cycle p=0.58; process cycle p=0.22; Nov p=0.65). Shift B's median (996m; Nov 968m) matches or beats Shifts A/C—its higher mean (+24m) is driven solely by sporadic holding (73.2m mean) and changeover (48.5m mean) tail outliers. Standardize 5-min digital handover checklists &amp; SMED pre-staging across <strong>all three shifts</strong>.</p>
  </div>
</div>

<h3>6C. Grade 422 Yield Loss Root Cause: Empirical Reactor Sieve Geometry (n=381) + Screen Saturation</h3>
<p>Direct sieve integration across 381 <code>Reactor Data</code> profiles confirms our internal Grade 422 cut is strictly the narrow <strong>0.71–1.00 mm window</strong> (0.00% median discrepancy vs. <code>&gt;0.85 + &gt;0.71 mm</code>). Empirical fleet BSD averages <strong>μ = 0.887 mm (+0.032 mm coarse of the 0.855 mm midpoint)</strong> with <strong>CV = 0.192</strong> (broader than the 0.16–0.18 commercial benchmark), yielding <strong>17.5% oversize (&gt;1.00 mm)</strong>, <strong>68.1% mean / 70.2% median Grade 422</strong>, and <strong>14.4% undersize (&lt;0.71 mm)</strong> right at the reactor outlet (uniform across R1–R4, KW p=0.76). Lifting Grade 422 yield from <strong>69.5% → 76%–80%</strong> requires fixing <strong>both</strong> upstream dispersion (re-center μ → 0.855 mm, adopt sub-micron TCP + pH 6.5–7.2 buffer + R1–R4 agitator parity to tighten CV → 0.15–0.16) <strong>and</strong> downstream screening (de-loaded ultrasonic tumbler screen at ≤0.3–0.4% moisture + GMS/GTS/ZnSt₂ antistatic coat)—adding <strong>+2,500 to +5,900 MT/yr of prime Grade 422 without buying extra styrene</strong>.</p>

<div class="chart-wrap">
  <img src="{img_20}" alt="R1-R4 Thermal, Shift Audit and Empirical BSD CV" />
  <div class="chart-cap"><strong>Figure 4 (Chart 20):</strong> Left: R1/R2 heating lag vs. R4's 38.4% Normal Pushing anomaly. Center: Shift A/B/C medians are statistically identical (KW p=0.58), with Shift B mean elevated only by holding/changeover tails. Right: Upstream reactor BSD across 381 sieve logs showing uniform CV (~0.19) and R4's coarsest drift (69.0% Grade 422).</div>
</div>

<!-- ============================= PAGE 8: SYNCHRONIZED BUNDLES & 330-DAY DES ============================= -->
<div class="page-break"></div>
<h2>7. Synchronized Plant-Wide Investment Bundles (330-Day DES Results)</h2>
<p>Our 330-day discrete-event flowshop model (20 Monte Carlo seeds, ±8% stochastic stage jitter, 21.8 MT saleable EPS/batch) explicitly models confirmed direct WK→Dryer coupling (Baseline, Traps A/B, Bundle 1) versus 2-batch Intermediate Slurry Buffer decoupling (Bundles 2–4):</p>

<table class="compact">
  <thead>
    <tr>
      <th>Simulated Scenario (330 Op. Days/yr)</th>
      <th class="num">Active</th><th class="num">Block</th><th class="num">WK Occ.</th><th class="num">Fin Util</th>
      <th class="num">Bat/30d</th><th class="num">Saleable MT/yr</th><th class="num">Prime 422 MT/yr</th><th class="num">Uplift</th>
    </tr>
  </thead>
  <tbody>
    {des_html}
  </tbody>
</table>

<div class="chart-wrap med">
  <img src="{img_21}" alt="Synchronized Bundle Roadmap and Prime 422 Margin" />
  <div class="chart-cap"><strong>Figure 5 (Chart 21):</strong> Synchronized output expansion from Baseline (38.0k MT/yr; 26.4k prime Grade 422) across Bundles 1A/1B–4 (up to 81.0k MT/yr; 63.2k prime Grade 422 at 78% yield) while collapsing average reactor pre-push blocking from 45.6 min down to 0.2 min/batch.</div>
</div>

<div class="callout ok">
  <strong>Capital &amp; Margin Synthesis:</strong> Bundle 2 (Months 3–7, Low–Med CapEx) is the single highest-leverage inflection point in the entire 18-month plan: pairing the <strong>2-Batch Intermediate Slurry Buffer Tank + 8.0 t/h Sheet '5' unlock + R1–R4 descaling/hot DM water + ultrasonic tumbler screen</strong> delivers <strong>+16,072 MT/yr total EPS (+42.3%)</strong> and <strong>+14,687 MT/yr of Prime Grade 422 (+55.6% prime volume!)</strong> while collapsing WK occupancy from 504m → 153m and reactor blocking from 45.6m → 3.7m—all while keeping current 12 kg TBPB safely within ≤2,400 ppm commercial spec until Bundle 3 deploys TBEC/TAEC.
</div>

<!-- ============================= PAGE 9: EXECUTION PLAN BUNDLES 1 & 2 ============================= -->
<div class="page-break"></div>
<h2>8. Actionable Execution Roadmap — Bundles 1 &amp; 2 (Months 0–7: Zero to Low–Med CapEx)</h2>

<h3>Bundle 1: Exploit the Constraint, Stabilize Quality &amp; Close Data Gates (Months 0–3 · Zero CapEx → 40.6k–43.0k MT/yr)</h3>
<table>
  <thead>
    <tr>
      <th style="width:7%;">ID</th><th style="width:37%;">Concrete Action Step on Our End</th>
      <th style="width:15%;">Target Unit</th><th style="width:18%;">Expected Impact</th>
      <th style="width:10%;">Cost Tier</th><th style="width:13%;">Owner</th>
    </tr>
  </thead>
  <tbody>
    <tr class="row-hi">
      <td><strong>B1-1</strong></td>
      <td><strong>48-Hr Sheet '5' Step-Rate Choke Audit &amp; 84-Day Weigh-Scale Closure (Gates 0A/0B):</strong> Step Sheet '5' feed 5.75→7.0 t/h (gated LEL &lt;15%, moisture &lt;0.45%) to isolate exact 6.0 t/h clamp; close 84-day styrene vs. packed-EPS mass balance.</td>
      <td>Sheet '5' Finishing</td>
      <td>Pinpoints exact Bundle 2 CapEx &amp; confirms +6.6% vs +13.0% OEE headroom.</td>
      <td>Zero CapEx</td>
      <td>Process Eng. &amp; Prod.</td>
    </tr>
    <tr>
      <td><strong>B1-2</strong></td>
      <td><strong>Exploit Sheet '5' Uptime &amp; Enforce 100% Slurry Cooler Dispatch:</strong> Eliminate micro-stops/bagger waits on Sheet '5'; fix R4 Slurry Cooler routing/PM (38.4% NP fallback) with hard ≤45–50°C outlet interlock.</td>
      <td>Sheet '5' &amp; R1–R4 SC</td>
      <td>Recovers +2,519 to +4,934 MT/yr (+6.6–13.0%) &amp; saves ~272m/Normal-Push event.</td>
      <td>Zero CapEx</td>
      <td>Prod. Mgr &amp; Maint.</td>
    </tr>
    <tr>
      <td><strong>B1-3</strong></td>
      <td><strong>Lock Commercial Quality Floor &amp; Standardize BP Sasol Wax:</strong> Freeze Optuna Tier 2 TBPB cuts (keep ≥12 kg TBPB @ 135m Step 17); lock 100% BP on Sasol Wax &amp; Oct–Nov 0%-intervention prep SOP; enforce Type C/D FIBC grounding (Gate S3).</td>
      <td>BP Recipe &amp; Packing</td>
      <td>Eliminates 115m-type RMTV breaches (2,975 ppm); maintains 0% CC3/5T dumps &amp; static safety.</td>
      <td>Zero CapEx</td>
      <td>QA &amp; HSE</td>
    </tr>
    <tr>
      <td><strong>B1-4</strong></td>
      <td><strong>SMED Changeover, 5-Min Digital Handover &amp; Quarter-Cycle Stagger:</strong> Pre-weigh chemicals/hoses across Shifts A/B/C to cut changeover 41→26–28m; enforce Δt = T_R/4 (~235m) reactor start stagger &amp; campaign WK pooling.</td>
      <td>Shifts A/B/C &amp; DCS</td>
      <td>Cuts changeover &amp; holding tail outliers; eliminates &lt;60m reactor finish collisions.</td>
      <td>Zero CapEx</td>
      <td>Shift Incharges</td>
    </tr>
    <tr>
      <td><strong>B1-5</strong></td>
      <td><strong>Launch Parallel Safety Audits &amp; RMTV Kinetic DOE Prep:</strong> Audit DIERS PSVs for 65 kg DCP FR (Gate S1), NFPA 69 LEL airflow (Gate S2), ≤20°C peroxide store (Gate L1), &amp; GC speciation (Gate L2) to clear Bundles 2–3.</td>
      <td>Safety, Lab &amp; Cold Room</td>
      <td>De-risks Bundle 2 (&gt;6 t/h) &amp; Bundle 3 (TBEC/Split S1) with zero schedule slip.</td>
      <td>Zero–Low</td>
      <td>HSE, QA &amp; Eng.</td>
    </tr>
  </tbody>
</table>

<h3>Bundle 2: Break the 6.0 t/h "Herbie" + Thermal Parity + Grade 422 Yield Lift (Months 3–7 · Low–Med CapEx → 54.1k MT/yr)</h3>
<table>
  <thead>
    <tr>
      <th style="width:7%;">ID</th><th style="width:37%;">Concrete Action Step on Our End</th>
      <th style="width:15%;">Target Unit</th><th style="width:18%;">Expected Impact</th>
      <th style="width:10%;">Cost Tier</th><th style="width:13%;">Owner</th>
    </tr>
  </thead>
  <tbody>
    <tr class="row-hi">
      <td><strong>B2-1</strong></td>
      <td><strong>Install 2-Batch (~100–120 m³) Agitated Intermediate Slurry Buffer Tank + High-Capacity Dump Pump:</strong> Decouple WK-1 &amp; WK-2 from direct dryer feeding via rapid 25-min wash-and-dump transfer.</td>
      <td>Between WK &amp; Dryer</td>
      <td><strong>Collapses WK occupancy 504→153m</strong> &amp; blocking 45.6→3.7m; triples 2-WK capacity.</td>
      <td>Low–Med CapEx</td>
      <td>Capital Projects</td>
    </tr>
    <tr class="row-hi">
      <td><strong>B2-2</strong></td>
      <td><strong>Debottleneck Sheet '5' to 8.0 t/h @ 90% OEE + NFPA 69 LEL Upgrade:</strong> Fix Gate 0A choke (pre-dewatering wedge-wire screen, dual Type C/D FIBC filler, scaled ≥4,008 m³/h LEL dilution + floor pickups ≤305 mm).</td>
      <td>Sheet '5' Finishing</td>
      <td>Breaks 6.0 t/h Herbie; unlocks <strong>54,111 MT/yr (+42.3%)</strong> with 0.5% stranded capacity.</td>
      <td>Low–Med CapEx</td>
      <td>Projects &amp; HSE</td>
    </tr>
    <tr>
      <td><strong>B2-3</strong></td>
      <td><strong>Descale ALL 4 Reactors (Priority R1/R2) &amp; Audit CW Hydraulics:</strong> Chemical solvent-emulsion wash (65–80°C) + hydrojetting + jacket CW balancing to lift fleet UA from 16.6 → <strong>≥25 kW/K</strong> (with live RTD/flow logging).</td>
      <td>R1–R4 &amp; CW Header</td>
      <td>Cuts R1/R2 heating lag (−15m), cuts Slurry Cool (124→95m), eliminates summer runaway risk.</td>
      <td>Low CapEx</td>
      <td>Plant Maint.</td>
    </tr>
    <tr>
      <td><strong>B2-4</strong></td>
      <td><strong>Hot DM Water Recovery (75–80°C), 55–60°C Pre-Dissolve Tank &amp; Closed Samplers:</strong> Recover cooling waste heat; pre-dissolve wax/fines externally (NEVER add BPO hot!); add closed side-arm samplers &amp; N₂ charge pots.</td>
      <td>Utilities &amp; Charging</td>
      <td>Saves ~75–85m/batch charging/heating/boxup + ~2.6 MT steam/batch.</td>
      <td>Low–Med CapEx</td>
      <td>Utilities &amp; Eng.</td>
    </tr>
    <tr>
      <td><strong>B2-5</strong></td>
      <td><strong>Grade 422 Yield Program (69.5% → 76.0%):</strong> Re-center upstream BSD μ (0.887→0.855 mm) via sub-micron TCP + pH 6.5–7.2 + R1–R4 agitator parity + install 2,400–2,600 mm ultrasonic tumbler screen (≤0.4% moisture).</td>
      <td>Reactors &amp; Screener</td>
      <td>Adds <strong>+14,687 MT/yr Prime Grade 422</strong> (41,124 MT/yr total prime) with zero extra styrene.</td>
      <td>Low–Med CapEx</td>
      <td>Process Eng. &amp; R&amp;D</td>
    </tr>
  </tbody>
</table>

<!-- ============================= PAGE 10: EXECUTION PLAN BUNDLES 3 & 4 ============================= -->
<div class="page-break"></div>
<h2>9. Actionable Execution Roadmap — Bundles 3 &amp; 4 (Months 7–18: Chemistry &amp; Full Scale)</h2>

<h3>Bundle 3: Finishing Step-Up to 10.5 t/h + Gated TBEC/TAEC &amp; Split Stage 1 (Months 7–12 · Med CapEx → 66.6k MT/yr)</h3>
<table>
  <thead>
    <tr>
      <th style="width:9%;">Gate / ID</th><th style="width:36%;">Concrete Action Step on Our End</th>
      <th style="width:15%;">Target Unit</th><th style="width:17%;">Expected Impact</th>
      <th style="width:10%;">Cost Tier</th><th style="width:13%;">Owner</th>
    </tr>
  </thead>
  <tbody>
    <tr class="row-hi">
      <td><strong>GATE 1<br/>B3-1</strong></td>
      <td><strong>Upgrade Sheet '5' to 10.5 t/h @ 90% OEE + Automated HCl/pH Wash Loop:</strong> Multi-stage pusher/sliding centrifuge, two-stage low-temp shaft dryer (11–16k m³/h airflow), ≥5,009 m³/h LEL dilution, and automated inline 30% HCl wash (cuts WK wash 95→65m).</td>
      <td>Sheet '5' &amp; WK-1/2</td>
      <td>Lifts finishing ceiling to 74.8k MT/yr; cuts WK occupancy to <strong>122m</strong> (3.3m block).</td>
      <td>Medium CapEx</td>
      <td>Capital Projects</td>
    </tr>
    <tr>
      <td><strong>GATE 2<br/>B3-2</strong></td>
      <td><strong>Fleet Rollout of Recalibrated 26–30 kg TBEC (or 28 kg Delayed TAEC):</strong> Deploy ONLY after Gate 1, Gate L1 (≤20°C store), Gate L2 (RMTV DOE), and Gate S1 (DIERS PSV) pass; cut Stage 2 hold from 135m → 80–90m.</td>
      <td>R1–R4 Stage 2</td>
      <td>Saves <strong>−68 to −88m/batch</strong>; drives BP RMTV from 2,119 → <strong>918–1,224 ppm</strong> (SM &lt;1,000, benzene-free).</td>
      <td>Modest OpEx</td>
      <td>Process Eng. &amp; QA</td>
    </tr>
    <tr>
      <td><strong>GATE 2<br/>B3-3</strong></td>
      <td><strong>Grade-Split Bifunctional Stage 1 (Trigonox 29-C75 / BPO) + Early Pentane:</strong> Compress BP Stage 1 &amp; FR 214m bead growth by 60–90m after VSP2/ARSST calorimetry. <strong>BP:</strong> retain 6–8 kg AMSD (Mw ≤190k). <strong>FR:</strong> 0 AMSD, keep 65 kg DCP, <strong>strict ≤121°C cap</strong>.</td>
      <td>R1–R4 Stage 1</td>
      <td>Unlocks <strong>66,566 MT/yr (+75.0%)</strong> &amp; <strong>51,922 MT/yr Prime 422</strong> (78% yield).</td>
      <td>Low–Med CapEx</td>
      <td>R&amp;D &amp; Safety</td>
    </tr>
  </tbody>
</table>

<h3>Bundle 4: Dual Finishing Trains, WK-3, 2nd Slurry Cooler &amp; 108°C CiD (Months 12–18 · Major CapEx → 81.0k MT/yr)</h3>
<table>
  <thead>
    <tr>
      <th style="width:9%;">ID</th><th style="width:36%;">Concrete Action Step on Our End</th>
      <th style="width:15%;">Target Unit</th><th style="width:17%;">Expected Impact</th>
      <th style="width:10%;">Cost Tier</th><th style="width:13%;">Owner</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>B4-1</strong></td>
      <td><strong>Dual Finishing Trains (12.5 t/h @ 92% OEE) + WK-3 + 2nd Parallel Slurry Cooler:</strong> Adds parallel drying/screening/VOC abatement (≥6,011 m³/h LEL dilution routed to oxidizer/boiler), 3rd kettle, and 2nd Slurry Cooler.</td>
      <td>Downstream Plant</td>
      <td>Eliminates all inter-unit queuing (<strong>0.2m blocking</strong>, 29% WK util) up to 91k MT/yr ceiling.</td>
      <td>Major CapEx</td>
      <td>Capital Projects</td>
    </tr>
    <tr>
      <td><strong>B4-2</strong></td>
      <td><strong>108°C Cooling-Constrained Continuous Initiator Dosing (Perkadox L-W40) + Hardwired SIS:</strong> Install agitated CiD dosing skids across all 4 vessels (verified UA ≥25 kW/K) with 80% jacket-duty override &amp; SIL-rated SIS trip (dT/dt ≥1.5–2.0°C/min).</td>
      <td>R1–R4 &amp; SIS</td>
      <td>Compresses effective cycle to <strong>511m</strong> → <strong>81,045 MT/yr (+113.1%)</strong> without a 5th reactor.</td>
      <td>Major CapEx</td>
      <td>Engineering &amp; HSE</td>
    </tr>
    <tr>
      <td><strong>B4-3</strong></td>
      <td><strong>Deploy Hybrid Physics-ML DRTO &amp; Walk-Forward Drift Monitoring:</strong> Embed Arrhenius/UA/Mayo Mw physics core with ML residual tracking for live fouling alerts, replacing pure black-box surrogates.</td>
      <td>DCS / Analytics</td>
      <td>Prevents phantom optima &amp; maintains year-round thermal, Mw, and Grade 422 parity.</td>
      <td>Low CapEx</td>
      <td>Data &amp; Automation</td>
    </tr>
  </tbody>
</table>

<div class="callout">
  <strong>Three Mandatory Plant-Wide Scheduling Rules (Formalize in DCS Dispatch Immediately):</strong>
  <ol style="margin:3px 0 2px 0; padding-left:16px;">
    <li><strong>Thermally Aware Reactor-to-Grade Assignment:</strong> Until all four vessels are descaled to UA ≥25 kW/K, route high-exotherm BP batches (1,506 kW gel peak) and long FR campaigns preferentially to the highest-UA vessels (verified live post-descaling).</li>
    <li><strong>Quarter-Cycle Staggered Charging (Δt = T_R / 4):</strong> Enforce ~235 min finish stagger in Bundle 1 (~185 min in Bundle 2) across R1–R4 to eliminate Slurry Cooler push clashes and clustered WK arrivals.</li>
    <li><strong>Preserve Campaign-Synchronized WK Pooling:</strong> Continue running dedicated multi-day BP and FR campaigns utilizing <em>both</em> WK-1 and WK-2 (~50/50) with clean water-flush changeovers; never permanently segregate WK-1=BP / WK-2=FR during mixed runs.</li>
  </ol>
</div>

<!-- ============================= PAGE 11: PROCESS SAFETY & GO/NO-GO GATES ============================= -->
<div class="page-break"></div>
<h2>10. Non-Negotiable Process Safety Standards &amp; Quantitative Go/No-Go Control Gates</h2>
<p>Scaling finishing throughput above 6.0 t/h and modifying peroxide chemistry crosses four regulated process-safety boundaries that require formal HSE sign-off prior to plant trials:</p>

<div class="two-col">
  <div class="callout warn" style="margin:0;">
    <strong>1. DIERS Two-Phase &amp; Hybrid PSV Sizing (R1–R4)</strong>
    <ul>
      <li>Confirmed <strong>65 kg Perkadox BC-FF (DCP)</strong> in FR generates non-condensable methane gas on decomposition → FR reactors are <strong>DIERS Hybrid Systems</strong> requiring larger two-phase vent areas than vapor-only PSVs.</li>
      <li>Mandate VSP2/ARSST adiabatic calorimetry before Bundle 3/4 chemistry, confirm PSV inlet ΔP ≤3% set pressure, and pull any vessel &lt;22 kW/K UA before accelerated runs.</li>
    </ul>
    <strong>2. Pentane LEL Dilution Above 6.0 t/h (NFPA 69)</strong>
    <ul>
      <li>Pentane LEL = 1.5% v/v (vapor density 2.5× air). Expanding 6→8–12 t/h raises peak dryer vapor 33→44–67 kg/h, requiring <strong>4,008–6,011 m³/h</strong> mandatory 25% LEL peak dilution + floor pickups ≤305 mm + continuous LEL feed trip at 25% LEL + NFPA 68/69 duct isolation.</li>
    </ul>
  </div>
  <div class="callout amber" style="margin:0;">
    <strong>3. Electrostatic Ignition &amp; Type C/D FIBCs (NFPA 77)</strong>
    <ul>
      <li>Pentane MIE = <strong>0.22 mJ</strong> (13× more sensitive than dusts). Zone 1/2 areas prohibit Type A/B bags under NFPA 77:2024 &amp; IEC 61340-4-4.</li>
      <li>Mandate continuously monitored grounded <strong>Type C (&lt;10⁸ Ω)</strong> or qualified <strong>Type D</strong> FIBCs, ambient RH ≥40%, equipotential screen/cyclone bonding, and restricted pneumatic conveying velocity.</li>
    </ul>
    <strong>4. Peroxide Cold Chain &amp; Cooler Interlock</strong>
    <ul>
      <li>Maintain chilled peroxide storage strictly <strong>≤20°C</strong> for TBEC/TAEC and <strong>≤25°C</strong> for Trigonox 29-C75 during peak summer.</li>
      <li>Enforce hard <strong>≤45–50°C Slurry Cooler outlet interlock</strong> entering atmospheric WKs for 7.0% pentane beads; pressurized buffer required for any &gt;70°C dump.</li>
    </ul>
  </div>
</div>

<h3>Eight Non-Negotiable Quantitative Go/No-Go Control Gates (Pilot → Single Clean Reactor → Fleet)</h3>
<table class="compact">
  <thead>
    <tr>
      <th style="width:16%;">Control Gate</th><th style="width:17%;">Verification Method</th>
      <th style="width:33%;">Acceptance Window</th><th style="width:34%;">Immediate Stop / Corrective Trigger</th>
    </tr>
  </thead>
  <tbody>
    <tr><td><strong>1. RMTV &amp; Residual SM</strong></td><td>After-Lotting QC + Headspace GC (ASTM D4526)</td><td><strong>Bundles 1–2:</strong> ≤2,400 ppm commercial spec (135m Step 17). <strong>Bundle 3 (TBEC):</strong> RMTV ≤1,500 ppm (SM &lt;1,000 ppm, benzene non-detect).</td><td>Halt any Step 17 trim if RMTV &gt;1,800 ppm during trials; never drop TBPB below 12 kg; step TBEC up inside 26–30 kg band.</td></tr>
    <tr><td><strong>2. Grade 422 Yield &amp; BSD</strong></td><td>ASTM D1921 Sieve (0.71–1.00 mm)</td><td><strong>Commercial Floor: ≥65.0%</strong>; target <strong>76%–80%</strong> (μ=0.855 ±0.02 mm, CV ≤0.16); zero agglomerates.</td><td>Re-tune agitator RPM &amp; 1st SDBS/TCP ratio in pilot whenever hot DM water, wax, or TCP grade changes.</td></tr>
    <tr><td><strong>3. Pentane &amp; Cooler Exit</strong></td><td>Headspace GC + Slurry Cooler Outlet RTD</td><td><strong>BP: 6.4–7.2 wt%</strong> (FR: 6.0–7.0 wt%); Slurry Cooler discharge into atmospheric WK strictly <strong>≤45–50°C</strong>.</td><td>Auto-interlock push valve above 50°C; audit cooler fouling &amp; pressure-hold before adjusting pentane charge.</td></tr>
    <tr><td><strong>4. MBS &amp; Bulk Density</strong></td><td>Before-Boxup &amp; Post-Lotting QC</td><td><strong>MBS: 0.80–1.00 mm</strong> (boxup target 0.84–0.90 mm); <strong>Density: 11.4–13.0 g/L</strong> (≥92% pass).</td><td>Hold Stage 1 advancement if boxup MBS drifts &gt;0.92 mm; check pentane &amp; 5G dose if density &lt;11.4 g/L.</td></tr>
    <tr><td><strong>5. Grade-Specific Mw</strong></td><td>SEC / GPC &amp; DIN 53726 K-Value</td><td><strong>BP: 165k–190k g/mol</strong> (fast fusion). <strong>FR: 220k–270k g/mol</strong> (anti-drip melt elasticity).</td><td>Keep 6–8 kg AMSD on BP; keep 0 kg AMSD on FR and never approve FR chemistry with Mw &lt;220k.</td></tr>
    <tr><td><strong>6. FR DCP &amp; Fire Test</strong></td><td>DIN 4102 B1/B2 &amp; UL-94 HF-1</td><td><strong>100% pass</strong> (self-extinguish ≤2s, zero flaming drips); undecomposed DCP <strong>60–80%</strong>; FR Stage 2 strictly <strong>≤121°C</strong>.</td><td>Never remove 65 kg Perkadox BC-FF (DCP) or exceed 121°C on FR (unless re-qualified on Perkadox 30).</td></tr>
    <tr><td><strong>7. Thermal &amp; DIERS Gate</strong></td><td>Live Jacket Calorimetry (UA) &amp; VSP2/ARSST</td><td>Every active vessel verified <strong>UA ≥25 kW/K</strong> before Bundle 3/4 chemistry; peak exotherm ≤80% duty; SIS trip ≥1.5–2.0°C/min.</td><td>Pull any reactor dropping below <strong>UA = 22 kW/K</strong> for immediate descaling; zero accelerated runs without DIERS PSV sign-off.</td></tr>
    <tr><td><strong>8. Downstream &amp; LEL Gate</strong></td><td>Sheet '5' LEL, Dryer Moisture &amp; WK Logs</td><td>Exhaust LEL <strong>&lt;20–25%</strong>; dryer exit moisture <strong>≤0.3–0.4%</strong>; sustained WK util ≤85% &amp; pre-push hold ≤15m.</td><td>Auto-trip Sheet '5' feed at 25% LEL; block Bundle 3 chemistry until Bundle 2 Buffer + 10.5 t/h finishing passes commissioning.</td></tr>
  </tbody>
</table>

<!-- ============================= PAGE 12: TRIAL PROTOCOLS & PLC UPGRADES ============================= -->
<div class="page-break"></div>
<h2>11. Statistically Powered Plant-Trial Protocols &amp; Top-5 DCS/PLC Logging Upgrades</h2>
<p>Execute these four structured, statistically powered protocols across Months 0–3 to eliminate observational confounding and lock engineering parameters before spending Bundle 2–3 capital:</p>

<table class="compact">
  <thead>
    <tr>
      <th style="width:19%;">Trial / Diagnostic Protocol</th><th style="width:43%;">Experimental Design &amp; Sample Size</th><th style="width:38%;">Measurements &amp; Decision Output</th>
    </tr>
  </thead>
  <tbody>
    <tr class="row-hi">
      <td><strong>1. 48-Hr Sheet '5' Step-Rate Choke Audit</strong><br/><em>(Weeks 1–2 · Zero CapEx)</em></td>
      <td>During a continuous BP campaign, step Sheet '5' slurry feed across <strong>5.75 → 6.00 → 6.25 → 6.50 → 7.00 t/h</strong> (strictly gated on live exhaust LEL &lt;15% and dryer exit moisture &lt;0.45%).</td>
      <td>Log centrifuge amps &amp; cake moisture, dryer air ΔT/RH, exhaust LEL %, screen bed depth &amp; Grade 422 carryover %, and FIBC bagger cycle time. <strong>Isolates exact 6.0 t/h choke in 48 hrs.</strong></td>
    </tr>
    <tr>
      <td><strong>2. Pre/Post-Descaling R1–R4 Live UA &amp; Hydraulic Audit</strong><br/><em>(Months 1–2 · Low CapEx)</em></td>
      <td>Install/calibrate matched CW inlet/outlet RTDs &amp; clamp-on ultrasonic flowmeters on R1–R4. Log batchwise <i>UA</i> = <i>Q</i> / Δ<i>T</i><sub>lm</sub> across <strong>10 consecutive batches before and after descaling</strong>.</td>
      <td>Simultaneously log steam pressure, agitator amperage, and Grade 422 BSD per reactor—separating wall polymer crust, CW header hydraulic starvation, and mechanical impeller wear.</td>
    </tr>
    <tr>
      <td><strong>3. Multi-Point Speciated RMTV Kinetic DOE</strong><br/><em>(Months 2–4 · Clears Bundle 3)</em></td>
      <td>Balanced 3-level Step 17 trial on cleanest high-UA vessel (BP Grade 422): <strong>12 kg TBPB (115m, 135m) vs. 28 kg TBEC (80m, 90m, 105m) @ 121°C</strong> with <strong>n = 7–10 replicate batches/level</strong> (21–30 total batches → ≥80% power for 400–500 ppm shift; narrows 95% CI to ±140–190 ppm).</td>
      <td>Headspace GC speciation into residual styrene monomer, benzene, ethylbenzene/toluene + Grade 422, Mw, pentane %. <strong>Certifies Bundle 3 Stage 2 cut (−68 to −88m) &amp; SM &lt;1,000 ppm.</strong></td>
    </tr>
    <tr>
      <td><strong>4. Optional Matched-Pair ABBA Wax Crossover</strong><br/><em>(Only if Polywax Reconsidered or FR Trialed)</em></td>
      <td>Consecutive alternating pairs (<strong>A–B–B–A</strong>: A = 25 kg Sasol Wax, B = 40 kg Polywax-1000) on identical reactors within the same campaign. Power analysis: <strong>13 matched pairs (26 batches)</strong> give 80.7% power for ≥3.0 pp Grade 422 shift; <strong>15 pairs (30 batches)</strong> give 82.1% power for ≥20m cycle shift.</td>
      <td>Log Grade 422 sieve yield, BSD CV, cell microscopy, 10% compressive strength, expansion shrinkage, and speciated RMTV—eliminating seasonal CW and Step-17 confounding.</td>
    </tr>
  </tbody>
</table>

<h3>Top-5 Low-Cost DCS / PLC Instrumentation &amp; Data-Logging Upgrades (Before Bundle 3 Scale-Up)</h3>
<table class="compact">
  <thead>
    <tr><th style="width:5%;">#</th><th style="width:25%;">Upgrade</th><th style="width:40%;">Exact Data / Sensor Implementation</th><th style="width:30%;">Engineering &amp; Analytics Payoff</th></tr>
  </thead>
  <tbody>
    <tr><td><strong>1</strong></td><td><strong>Active vs. Wait Sub-Timestamps</strong></td><td>Split PLC holding, cooling, and push stages into active processing vs. downstream blocking wait (WK busy, SC busy, lab wait).</td><td>Stops ML models from conflating chemical kinetics with queuing delays; tracks daily blocking loss.</td></tr>
    <tr><td><strong>2</strong></td><td><strong>Per-Reactor Live Calorimetry (UA<sub>i</sub>)</strong></td><td>Continuous CW flowmeters + matched inlet/outlet RTDs on R1–R4 + cooling-tower wet-bulb/supply log.</td><td>Live batchwise UA<sub>i</sub> triggers objective descaling (&lt;22 kW/K) and enables CiD jacket-duty override.</td></tr>
    <tr><td><strong>3</strong></td><td><strong>Automated WK &amp; Sheet '5' DCS Sync</strong></td><td>Auto-timestamp WK push-in, HCl wash, rinse, buffer-dump/empty, and continuous Sheet '5' t/h + downtime directly from DCS (replacing manual Excel).</td><td>Eliminates 225+ manual WK timestamp typos and the 26-day unlogged Sheet '5' gap permanently.</td></tr>
    <tr><td><strong>4</strong></td><td><strong>Unified Batch-to-Lot ID Master Key</strong></td><td>Enforce mandatory <code>Batch No + Reactor</code> linkage from FMS through WK/Buffer to Screening, Pentane Form, and After-Lotting QC.</td><td>Closes the 15–17% unmatched QC gap &amp; 0% Pentane Form join rate for true batch-to-bag traceability.</td></tr>
    <tr><td><strong>5</strong></td><td><strong>Walk-Forward Drift &amp; Hybrid Physics ML</strong></td><td>Maintain strict chronological walk-forward validation + leave-one-campaign-out testing; embed Arrhenius/UA/Mw equations in discrepancy models.</td><td>Prevents autocorrelation overfitting &amp; black-box phantom optima across regime shifts.</td></tr>
  </tbody>
</table>

<!-- ============================= PAGE 13: MISSING PLANT INFO REGISTER ============================= -->
<div class="page-break"></div>
<h2>12. Register of Missing Plant Information &amp; Mandatory Pre-Decision Verification Gates</h2>
<p>The following eight site-specific engineering, safety, and lab items are <strong>not available in our current Excel logs or confirmed on site yet</strong>. To keep our recommendations 100% decisive and safe, capital commitment or trial execution on each corresponding bundle is explicitly gated on verifying the item below:</p>

<table class="compact">
  <thead>
    <tr>
      <th style="width:12%;">Gate ID &amp; Domain</th>
      <th style="width:24%;">Information Still Missing / Unverified</th>
      <th style="width:21%;">Why Required for a Decisive Call</th>
      <th style="width:21%;">How to Verify on Site</th>
      <th style="width:22%;">If / Then Decision Branch</th>
    </tr>
  </thead>
  <tbody>
    {miss_html}
  </tbody>
</table>

<div class="callout warn" style="margin-top:5px;">
  <strong>Management Governance Rule on Unverified Items:</strong> Zero-CapEx operational actions in <strong>Bundle 1</strong> (100% Slurry Cooler dispatch, SMED changeover, quarter-cycle stagger, locking ≥12 kg TBPB @ 135m &amp; BP Sasol Wax, and executing the 48-hr Sheet '5' audit) can begin <strong>tomorrow morning</strong> with zero unresolved risk. By contrast, <strong>no equipment purchase order for Bundle 2 (&gt;6.0 t/h)</strong> should be signed until <strong>Gates 0A, 0B, E1, S2, and S3</strong> are closed, and <strong>no TBEC/TAEC/CiD plant trial (Bundles 3–4)</strong> should start until <strong>Gates S1, L1, and L2</strong> are formally signed off.
</div>

<!-- ============================= PAGE 14: MASTER PRIORITIZATION & 30-DAY CHECKLIST ============================= -->
<div class="page-break"></div>
<h2>13. Final Ranked Master Prioritization Matrix &amp; Immediate 30-Day Checklist</h2>

<h3>13A. Ranked 9-Item Master Prioritization Matrix (Ordered by Theory-of-Constraints ROI)</h3>
<table class="compact">
  <thead>
    <tr>
      <th class="center" style="width:5%;">Rank</th><th style="width:28%;">Action / Investment Item</th>
      <th style="width:18%;">Validated Net Gain</th><th style="width:18%;">Cycle / Quality Effect</th>
      <th style="width:12%;">Cost &amp; Window</th><th style="width:19%;">Prerequisite / Hard Gate</th>
    </tr>
  </thead>
  <tbody>
    <tr class="row-hi"><td><strong>1</strong></td><td><strong>48-Hr Sheet '5' Step-Rate Audit + Weigh-Scale Closure + OEE Exploitation</strong></td><td>+2,519 to +4,934 MT/yr (Bundle 1: 40.6k–43.0k)</td><td>Exposes 6.0 t/h choke; removes micro-stops</td><td>Zero CapEx · Wks 1–4</td><td>Gates 0A, 0B, S2 (&lt;25% LEL), S3 (Type C/D FIBC).</td></tr>
    <tr class="row-hi"><td><strong>2</strong></td><td><strong>2-Batch Intermediate Slurry Buffer Tank + Debottleneck Sheet '5' to 8.0 t/h</strong></td><td><strong>Unlocks +16,072 MT/yr</strong> (Bundle 2: 54.1k, +42.3%)</td><td>WK occ. 504→153m; blocking 45.6→3.7m</td><td>Low–Med · Mos 3–7</td><td>Gate 0A choke ID, Gate E1 volume, Gate S2 airflow.</td></tr>
    <tr class="row-hi"><td><strong>3</strong></td><td><strong>Grade 422 Yield Program (Sub-Micron TCP + BSD Re-Center + Ultrasonic Tumbler)</strong></td><td><strong>+2,500 to +5,900 MT/yr</strong> Prime 422 (zero extra SM!)</td><td>Lifts Grade 422 69.5% → 76%–80% (CV ≤0.16)</td><td>Low–Med · Mos 2–6</td><td>Dryer moisture ≤0.4% &amp; GMS/GTS/ZnSt₂ coat.</td></tr>
    <tr><td><strong>4</strong></td><td><strong>100% Slurry Cooler Dispatch (Fix R4 38.4% Fallback) + SMED + Quarter-Stagger</strong></td><td>Captures full Bundle 1; saves ~272m/NP event</td><td>Cuts changeover 41→26m &amp; holding tails</td><td>Zero CapEx · Wks 1–6</td><td>Hard ≤45–50°C Slurry Cooler outlet interlock.</td></tr>
    <tr><td><strong>5</strong></td><td><strong>Descale ALL 4 Reactors (R1/R2 First) + CW Hydraulic Balance + Live UA</strong></td><td>Realizes Bundle 2 thermal parity; clears runaway risk</td><td>Lifts UA 16.6 → ≥25 kW/K; −15m R1/R2 heat</td><td>Low CapEx · Mos 1–3</td><td>Gate E1 CW flow/RTDs; pull any vessel &lt;22 kW/K.</td></tr>
    <tr><td><strong>6</strong></td><td><strong>Hot DM Water Recovery (75–80°C) + 55–60°C Pre-Dissolve + Closed Samplers</strong></td><td>Realizes full 54.1k MT/yr Bundle 2 + steam savings</td><td>Saves ~75–85m/batch + ~2.6 MT steam/batch</td><td>Low–Med · Mos 3–7</td><td>Never charge BPO hot; pilot re-center Grade 422 RPM.</td></tr>
    <tr><td><strong>7</strong></td><td><strong>Multi-Point Speciated RMTV DOE + Recalibrated 26–30 kg TBEC (Bundle 3)</strong></td><td>Enables 66.6k MT/yr (+75%) once 10.5 t/h live</td><td>Cuts Stage 2 −68–88m; RMTV 2,119→&lt;1,224 ppm</td><td>Modest OpEx · Mos 4–10</td><td>Gates L1 (≤20°C store), L2 (GC), S1 (FR ≤121°C!).</td></tr>
    <tr><td><strong>8</strong></td><td><strong>Sheet '5' to 10.5 t/h + Auto HCl Loop + Grade-Split Bifunctional Stage 1</strong></td><td>Realizes <strong>66,566 MT/yr</strong> (51.9k Prime 422)</td><td>Cuts FR 214m &amp; BP S1 by 60–90m; preserves Mw</td><td>Med CapEx · Mos 7–12</td><td>Gate S1 DIERS Hybrid PSV (65 kg DCP); FR ≤121°C.</td></tr>
    <tr><td><strong>9</strong></td><td><strong>Dual Finishing Trains (12.5 t/h) + WK-3 + 2nd SC + 108°C CiD + Hybrid DRTO</strong></td><td>Realizes <strong>81,045 MT/yr (+113.1%)</strong> (63.2k Prime)</td><td>Eff. cycle 511m; blocking 0.2m; no 5th reactor</td><td>Major CapEx · Mos 12–18</td><td>UA ≥25 kW/K, SIL SIS trip, NFPA 69/68 compliance.</td></tr>
  </tbody>
</table>

<h3>13B. Immediate Week 1–4 Shop-Floor Execution Checklist</h3>
<table class="compact">
  <thead>
    <tr><th style="width:10%;">Week</th><th style="width:42%;">Concrete Shop-Floor Deliverable</th><th style="width:18%;">Responsible Owner</th><th style="width:30%;">Sign-Off Criterion</th></tr>
  </thead>
  <tbody>
    <tr class="row-hi"><td><strong>Week 1</strong></td><td><strong>Freeze Tier 2 TBPB Cuts &amp; Issue Slurry Cooler + FIBC Mandate:</strong> Lock BP ≥12 kg TBPB @ 135m, 100% BP Sasol Wax, FR ≤121°C hard cap; inspect R4 Slurry Cooler valve/plate fouling &amp; verify Type C/D FIBC bag grounding.</td><td>Production Mgr, QA &amp; HSE</td><td>Written SOP signed; Slurry Cooler ≤45–50°C interlock &amp; Type C/D ground &lt;10⁸ Ω verified.</td></tr>
    <tr class="row-hi"><td><strong>Week 1–2</strong></td><td><strong>Execute 48-Hr Sheet '5' Step-Rate Choke Audit (Gate 0A) &amp; 84-Day Mass Closure (Gate 0B):</strong> Step feed 5.75→7.0 t/h under LEL/moisture guard; reconcile 452 batches vs. weigh-scale packed EPS &amp; 26 unlogged Sept days.</td><td>Process Eng. &amp; Finishing Supv.</td><td>Exact 6.0 t/h bottleneck isolated (centrifuge/dryer/LEL/screen/bagger) + true OEE locked.</td></tr>
    <tr><td><strong>Week 2–3</strong></td><td><strong>Pull R1–R4 / WK P&amp;IDs, Schedule Descaling &amp; Start Safety Audits:</strong> Collect vessel m³/MAWP (Gate E1); schedule R1/R2 chemical/hydrojet descaling first; initiate DIERS Hybrid PSV (Gate S1) &amp; NFPA 69 airflow survey (Gate S2).</td><td>Maintenance, Eng. &amp; HSE</td><td>Descaling calendar locked; DIERS PSV &amp; NFPA 69 gap reports commissioned.</td></tr>
    <tr><td><strong>Week 3–4</strong></td><td><strong>Deploy SMED, 5-Min Digital Handover &amp; Quarter-Cycle Stagger + Bundle 2 RFQs:</strong> Roll out pre-staging &amp; ~235m finish stagger across Shifts A/B/C; issue vendor RFQs for 2-batch Slurry Buffer Tank, Gate 0A fix, and ultrasonic tumbler screen.</td><td>Shift ICs &amp; Capital Projects</td><td>Changeover ≤28m; zero &lt;60m finish collisions; Bundle 2 business case (+16.1k MT/yr) ready for approval.</td></tr>
  </tbody>
</table>

</body>
</html>
"""
    return html_doc


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Final Unified Master Report PDF (12–15 pages A4).")
    parser.add_argument("--author", type=str, default="Varun Arya", help="Author displayed on report")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PDF, help="Output PDF path")
    args = parser.parse_args()

    synth = json.loads(SYNTH_JSON.read_text(encoding="utf-8"))
    html_str = build_html(args.author, synth)

    tmp_html = args.output.parent / ".tmp_final_master.html"
    tmp_html.parent.mkdir(parents=True, exist_ok=True)
    try:
        tmp_html.write_text(html_str, encoding="utf-8")
        render_pdf_via_chrome(tmp_html, args.output)
    finally:
        if tmp_html.exists():
            tmp_html.unlink()

    pages = get_pdf_page_count(args.output)
    size_kb = args.output.stat().st_size / 1024.0
    print(f"Final Master Report PDF -> {args.output}")
    print(f"Author                  -> {args.author}")
    print(f"PDF metadata            -> pages={pages if pages is not None else 'unknown'}, size={size_kb:.1f} KB")


if __name__ == "__main__":
    main()
