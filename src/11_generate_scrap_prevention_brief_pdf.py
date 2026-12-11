"""Generate the Modified, Print-Ready EPS Scrap Prevention Executive Brief PDF (5 Pages A4).

Preserves the plain-language Executive Brief structure, visual aesthetic, and 3 embedded
executive panels of the user's reference report while incorporating all empirical corrections
and plant-safety/ToC additions verified against our 490-batch dataset (Sept–Dec 9, 2026).

Output:
  - outputs/reports/eps_scrap_prevention_executive_brief.pdf
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

DEFAULT_OUTPUT_PDF = Path("outputs/reports/eps_scrap_prevention_executive_brief.pdf")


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
    last_err = ""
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
        last_err = res.stderr.strip()
    raise RuntimeError(f"Headless Chrome PDF export failed: {last_err}")


def get_pdf_page_count(pdf_path: Path) -> int | None:
    pdfinfo_bin = shutil.which("pdfinfo")
    if not pdfinfo_bin:
        return None
    res = subprocess.run([pdfinfo_bin, str(pdf_path)], capture_output=True, text=True)
    if res.returncode != 0:
        return None
    m = re.search(r"^Pages:\s+(\d+)", res.stdout, flags=re.MULTILINE)
    return int(m.group(1)) if m else None


def svg_bead_size_comparison() -> str:
    """Visual Panel 1 grouped horizontal bar chart: Normal Run (Batch 2840) vs Problem Run (Batch 2845)."""
    # Plot area: x from 140 to 600 (width 460 represents 0% to 90% -> ~5.111 px per 1%)
    # Grid lines at 0%, 20%, 40%, 60%, 80%
    x0 = 140.0
    scale = 460.0 / 90.0
    categories = [
        ("Good Core Beads", 78.5, 46.9),
        ("Coarse & Oversize", 11.0, 44.2),
        ("Small & Fine Beads", 10.5, 8.9),
    ]
    grid_lines = []
    grid_labels = []
    for pct in (0, 20, 40, 60, 80):
        gx = x0 + pct * scale
        grid_lines.append(
            f'<line x1="{gx:.1f}" y1="30" x2="{gx:.1f}" y2="176" '
            f'stroke="#E5E7EB" stroke-width="1"/>'
        )
        grid_labels.append(
            f'<text x="{gx:.1f}" y="191" text-anchor="middle" '
            f'font-size="9.5" fill="#6B7280">{pct}%</text>'
        )

    bars = []
    y_starts = [42, 90, 138]
    for (label, norm_v, prob_v), y in zip(categories, y_starts):
        w_norm = norm_v * scale
        w_prob = prob_v * scale
        bars.append(
            f'<text x="{x0 - 10:.1f}" y="{y + 18:.1f}" text-anchor="end" '
            f'font-size="10.5" font-weight="500" fill="#374151">{label}</text>'
        )
        # Normal Run bar (blue)
        bars.append(
            f'<rect x="{x0:.1f}" y="{y:.1f}" width="{w_norm:.1f}" height="15" '
            f'rx="2.5" fill="#2563EB"/>'
        )
        bars.append(
            f'<text x="{x0 + w_norm + 6:.1f}" y="{y + 11.5:.1f}" '
            f'font-size="10" font-weight="700" fill="#1E3A8A">{norm_v:.1f}%</text>'
        )
        # Problem Run bar (red)
        bars.append(
            f'<rect x="{x0:.1f}" y="{y + 19:.1f}" width="{w_prob:.1f}" height="15" '
            f'rx="2.5" fill="#DC2626"/>'
        )
        bars.append(
            f'<text x="{x0 + w_prob + 6:.1f}" y="{y + 30.5:.1f}" '
            f'font-size="10" font-weight="700" fill="#991B1B">{prob_v:.1f}%</text>'
        )

    return f"""
<svg viewBox="0 0 660 200" width="100%" xmlns="http://www.w3.org/2000/svg" style="display:block;">
  <!-- Legend -->
  <rect x="348" y="6" width="10" height="10" rx="2" fill="#2563EB"/>
  <text x="363" y="14.5" font-size="10" fill="#374151">Normal Run (Batch 2840)</text>
  <rect x="498" y="6" width="10" height="10" rx="2" fill="#DC2626"/>
  <text x="513" y="14.5" font-size="10" fill="#374151">Problem Run (Batch 2845)</text>
  <!-- Grid & Axis -->
  {"".join(grid_lines)}
  <line x1="{x0:.1f}" y1="30" x2="{x0:.1f}" y2="176" stroke="#D1D5DB" stroke-width="1.2"/>
  {"".join(bars)}
  {"".join(grid_labels)}
</svg>
"""


def svg_silo_aging_chart() -> str:
    """Visual Panel 2 horizontal bar chart: Equivalent Silo Aging Time (Hours)."""
    # Plot area: x from 158 to 606 (width 448 represents 0h to 78h -> ~5.7436 px per hr)
    x0 = 158.0
    scale = 448.0 / 78.0
    rows = [
        ("Fines 624 (0.30 mm)", 1.5, "#06B6D4"),
        ("Grade 522 (0.57 mm)", 5.2, "#06B6D4"),
        ("Core 422 (0.86 mm)", 12.0, "#2563EB"),
        ("Coarse 321 (1.09 mm)", 19.5, "#F59E0B"),
        ("Oversize 221 Mid (1.63 mm)", 43.3, "#DC2626"),
        ("Oversize 221 Max (2.00 mm)", 65.7, "#DC2626"),
    ]
    grid_lines = []
    grid_labels = []
    for hr in (0, 12, 24, 36, 48, 60, 72):
        gx = x0 + hr * scale
        grid_lines.append(
            f'<line x1="{gx:.1f}" y1="26" x2="{gx:.1f}" y2="188" '
            f'stroke="#E5E7EB" stroke-width="1"/>'
        )
        grid_labels.append(
            f'<text x="{gx:.1f}" y="202" text-anchor="middle" '
            f'font-size="9.5" fill="#6B7280">{hr}h</text>'
        )

    target_x = x0 + 12.0 * scale
    bars = []
    for idx, (label, hrs, color) in enumerate(rows):
        y = 33 + idx * 25.5
        w = max(hrs * scale, 4.0)
        fw = "700" if "Core 422" in label else "500"
        bars.append(
            f'<text x="{x0 - 10:.1f}" y="{y + 12.5:.1f}" text-anchor="end" '
            f'font-size="10" font-weight="{fw}" fill="#374151">{label}</text>'
        )
        bars.append(
            f'<rect x="{x0:.1f}" y="{y:.1f}" width="{w:.1f}" height="17" '
            f'rx="3" fill="{color}"/>'
        )
        bars.append(
            f'<text x="{x0 + w + 6:.1f}" y="{y + 12.5:.1f}" '
            f'font-size="10" font-weight="700" fill="#1F2937">{hrs:.1f} hrs</text>'
        )

    return f"""
<svg viewBox="0 0 660 220" width="100%" xmlns="http://www.w3.org/2000/svg" style="display:block;">
  {"".join(grid_lines)}
  <line x1="{x0:.1f}" y1="26" x2="{x0:.1f}" y2="188" stroke="#D1D5DB" stroke-width="1.2"/>
  {"".join(bars)}
  <!-- 12h Silo Target Dashed Reference Line -->
  <line x1="{target_x:.1f}" y1="22" x2="{target_x:.1f}" y2="188"
        stroke="#2563EB" stroke-width="1.4" stroke-dasharray="4,3"/>
  <text x="{target_x + 4:.1f}" y="16" font-size="9.5" font-weight="700" fill="#2563EB">
    12h Silo Target (Grade 422)
  </text>
  {"".join(grid_labels)}
  <text x="{x0 + 224:.1f}" y="216" text-anchor="middle" font-size="9.5" fill="#6B7280">
    Equivalent Silo Aging Time (Hours)
  </text>
</svg>
"""


def svg_benchmark_drops_chart() -> str:
    """Visual Panel 3 horizontal bar chart: Proven Scrap Reductions in EPS Plants (% Drop)."""
    # Plot area: x from 166 to 606 (width 440 represents 0% to 100% -> 4.4 px per 1%)
    x0 = 166.0
    scale = 440.0 / 100.0
    rows = [
        ("PLC Steam (Soft Foam)", 88.0, "#2563EB"),
        ("21-Day Aging + Regrind", 63.4, "#16A34A"),
        ("Cutting Poka-Yoke + SMED", 56.9, "#16A34A"),
        ("TPM + IoT Interlocks", 53.8, "#16A34A"),
        ("Dosing & Silo Control", 52.2, "#16A34A"),
        ("PLC Steam (Total Rejects)", 43.3, "#0EA5E9"),
    ]
    grid_lines = []
    grid_labels = []
    for pct in (0, 20, 40, 60, 80, 100):
        gx = x0 + pct * scale
        grid_lines.append(
            f'<line x1="{gx:.1f}" y1="8" x2="{gx:.1f}" y2="174" '
            f'stroke="#E5E7EB" stroke-width="1"/>'
        )
        if pct <= 80:
            grid_labels.append(
                f'<text x="{gx:.1f}" y="189" text-anchor="middle" '
                f'font-size="9.5" fill="#6B7280">{pct}%</text>'
            )

    bars = []
    for idx, (label, pct, color) in enumerate(rows):
        y = 14 + idx * 26.5
        w = pct * scale
        bars.append(
            f'<text x="{x0 - 10:.1f}" y="{y + 13:.1f}" text-anchor="end" '
            f'font-size="10" font-weight="500" fill="#374151">{label}</text>'
        )
        bars.append(
            f'<rect x="{x0:.1f}" y="{y:.1f}" width="{w:.1f}" height="17.5" '
            f'rx="3" fill="{color}"/>'
        )
        bars.append(
            f'<text x="{x0 + w + 6:.1f}" y="{y + 13:.1f}" '
            f'font-size="10" font-weight="700" fill="#1F2937">&minus;{pct:.1f}%</text>'
        )

    return f"""
<svg viewBox="0 0 660 198" width="100%" xmlns="http://www.w3.org/2000/svg" style="display:block;">
  {"".join(grid_lines)}
  <line x1="{x0:.1f}" y1="8" x2="{x0:.1f}" y2="174" stroke="#D1D5DB" stroke-width="1.2"/>
  {"".join(bars)}
  {"".join(grid_labels)}
</svg>
"""


def build_html() -> str:
    chart_bead_size = svg_bead_size_comparison()
    chart_silo_aging = svg_silo_aging_chart()
    chart_benchmarks = svg_benchmark_drops_chart()

    # Compact inline SVG icons matching the executive brief aesthetic
    ic_drop = (
        '<svg class="ic" viewBox="0 0 16 16" fill="none" stroke="#DC2626" stroke-width="1.6">'
        '<path d="M8 2.2C8 2.2 3.6 7.1 3.6 10.1a4.4 4.4 0 1 0 8.8 0C12.4 7.1 8 2.2 8 2.2Z"/>'
        "</svg>"
    )
    ic_steam = (
        '<svg class="ic" viewBox="0 0 16 16" fill="none" stroke="#DC2626" stroke-width="1.6">'
        '<path d="M8 2.5v7.5M5.3 7.4L8 10.1l2.7-2.7M3 13h10"/>'
        "</svg>"
    )
    ic_therm = (
        '<svg class="ic" viewBox="0 0 16 16" fill="none" stroke="#DC2626" stroke-width="1.6">'
        '<path d="M8 2.5v7.2a2.2 2.2 0 1 0 2 0V2.5a1 1 0 0 0-2 0Z"/>'
        '<path d="M11.5 5h2M11.5 7.5h1.5"/>'
        "</svg>"
    )
    ic_bypass = (
        '<svg class="ic" viewBox="0 0 16 16" fill="none" stroke="#DC2626" stroke-width="1.6">'
        '<path d="M3 4.5h3.5l3 7H13M3 11.5h3.5l3-7H13"/>'
        "</svg>"
    )
    ic_clock = (
        '<svg class="ic" viewBox="0 0 16 16" fill="none" stroke="#DC2626" stroke-width="1.6">'
        '<circle cx="8" cy="8.5" r="5.2"/><path d="M8 5.5v3.2l2.2 1.3M6.2 2h3.6"/>'
        "</svg>"
    )
    ic_bolt = (
        '<svg class="ic" viewBox="0 0 16 16" fill="none" stroke="#DC2626" stroke-width="1.6">'
        '<path d="M9.2 1.8L4 8.8h4l-1.2 5.4L12 7.2H8l1.2-5.4Z"/>'
        "</svg>"
    )
    ic_fines = (
        '<svg class="ic-lg" viewBox="0 0 16 16" fill="#06B6D4">'
        '<circle cx="5" cy="5.5" r="1.4"/><circle cx="10.5" cy="5" r="1.2"/>'
        '<circle cx="7.8" cy="9.5" r="1.3"/><circle cx="4.5" cy="11.5" r="1.1"/>'
        '<circle cx="11.5" cy="11" r="1.4"/>'
        "</svg>"
    )
    ic_check = (
        '<svg class="ic-lg" viewBox="0 0 16 16" fill="none" stroke="#2563EB" stroke-width="1.7">'
        '<circle cx="8" cy="8" r="6"/><path d="M5.4 8.2l1.8 1.8 3.5-3.8"/>'
        "</svg>"
    )
    ic_warn = (
        '<svg class="ic-lg" viewBox="0 0 16 16" fill="none" stroke="#DC2626" stroke-width="1.6">'
        '<path d="M8 2.2L14 13.2H2L8 2.2Z"/><path d="M8 6.4v3.4"/><circle cx="8" cy="11.4" r="0.6" fill="#DC2626"/>'
        "</svg>"
    )
    ic_p1 = (
        '<svg class="ic-phase" viewBox="0 0 16 16" fill="none" stroke="#2563EB" stroke-width="1.8">'
        '<path d="M9.2 1.8L4 8.8h4l-1.2 5.4L12 7.2H8l1.2-5.4Z"/>'
        "</svg>"
    )
    ic_p2 = (
        '<svg class="ic-phase" viewBox="0 0 16 16" fill="none" stroke="#0284C7" stroke-width="1.7">'
        '<path d="M10.5 2.6a3.4 3.4 0 0 0-4.3 4.3L2.6 10.5a1.4 1.4 0 0 0 2 2l3.6-3.6a3.4 3.4 0 0 0 4.3-4.3l-1.9 1.9-1.9-1.9 1.8-2Z"/>'
        "</svg>"
    )
    ic_p3 = (
        '<svg class="ic-phase" viewBox="0 0 16 16" fill="none" stroke="#16A34A" stroke-width="1.7">'
        '<path d="M5.2 4.6L8 2l2.8 2.6M11.6 9.8l1.9 2.9-3.4.3M4.4 9.8L2.5 12.7l3.4.3"/>'
        '<path d="M8 2.5v4M12.8 12.2l-3.2-2M3.2 12.2l3.2-2"/>'
        "</svg>"
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Executive Brief: Why EPS Scrap Happens &amp; How to Prevent It</title>
<style>
  @page {{
    size: A4 portrait;
    margin: 13mm 15mm 14mm 15mm;
  }}
  * {{
    box-sizing: border-box;
  }}
  body {{
    font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    color: #111827;
    background: #FFFFFF;
    margin: 0;
    padding: 0;
    font-size: 9.6pt;
    line-height: 1.44;
    -webkit-print-color-adjust: exact;
    print-color-adjust: exact;
  }}

  /* Page flow control */
  .page-break {{
    page-break-before: always;
    break-before: page;
  }}
  .avoid-break {{
    page-break-inside: avoid;
    break-inside: avoid;
  }}

  /* Header (Page 1) */
  .doc-title {{
    font-size: 20pt;
    font-weight: 800;
    line-height: 1.18;
    color: #0F172A;
    margin: 0 0 5px 0;
    letter-spacing: -0.02em;
  }}
  .doc-byline {{
    font-size: 9.8pt;
    font-style: italic;
    color: #374151;
    margin: 0 0 4px 0;
  }}
  .doc-meta {{
    font-size: 8.3pt;
    color: #6B7280;
    padding-bottom: 9px;
    margin-bottom: 12px;
    border-bottom: 1.5px solid #E5E7EB;
  }}

  /* Section & Subsection Headings */
  h2.part-title {{
    font-size: 13.2pt;
    font-weight: 800;
    color: #111827;
    margin: 0 0 7px 0;
    letter-spacing: -0.01em;
  }}
  h3.sub-title {{
    font-size: 10.6pt;
    font-weight: 700;
    color: #0F172A;
    margin: 11px 0 5px 0;
  }}
  h3.sub-title.first {{
    margin-top: 2px;
  }}
  .sub-tag {{
    font-weight: 500;
    font-style: italic;
    color: #4B5563;
    font-size: 9.4pt;
  }}
  p.intro {{
    margin: 0 0 9px 0;
    color: #1F2937;
  }}

  /* Bullets */
  ul.brief-list {{
    margin: 0 0 6px 0;
    padding-left: 17px;
  }}
  ul.brief-list li {{
    margin-bottom: 6.5px;
    color: #1F2937;
  }}
  ul.brief-list.tight li {{
    margin-bottom: 5.2px;
    font-size: 9.2pt;
    line-height: 1.38;
  }}
  ul.brief-list.p4 li {{
    margin-bottom: 5.0px;
    font-size: 9.15pt;
    line-height: 1.37;
  }}
  li strong {{
    color: #0F172A;
  }}

  /* Visual Panel Typography */
  .eyebrow {{
    font-size: 7.8pt;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #6B7280;
    margin: 0 0 4px 0;
  }}
  .panel-title {{
    font-size: 15.2pt;
    font-weight: 800;
    line-height: 1.22;
    color: #0F172A;
    margin: 0 0 10px 0;
    letter-spacing: -0.015em;
  }}
  .chart-header {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    margin-bottom: 4px;
  }}
  .chart-label {{
    font-size: 9.6pt;
    font-weight: 700;
    color: #1F2937;
  }}
  .chart-meta {{
    font-size: 8.5pt;
    color: #6B7280;
  }}

  /* Red-Flag KPI Grid (Page 2) */
  .grid-title {{
    font-size: 9.8pt;
    font-weight: 700;
    color: #111827;
    margin: 12px 0 8px 0;
  }}
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 10px;
    margin-bottom: 12px;
  }}
  .kpi-card {{
    background: #FFFFFF;
    border: 1px solid #E5E7EB;
    border-top: 2.8px solid #DC2626;
    border-radius: 7px;
    padding: 9px 10px 8px 10px;
  }}
  .kpi-head {{
    display: flex;
    align-items: center;
    gap: 5px;
    font-size: 8.2pt;
    font-weight: 600;
    color: #4B5563;
    margin-bottom: 4px;
  }}
  .ic {{
    width: 13px;
    height: 13px;
    flex-shrink: 0;
  }}
  .kpi-val {{
    font-size: 12.2pt;
    font-weight: 800;
    color: #0F172A;
    line-height: 1.18;
    margin-bottom: 4px;
  }}
  .kpi-val.sm {{
    font-size: 10.6pt;
  }}
  .kpi-target {{
    font-size: 7.8pt;
    color: #6B7280;
    line-height: 1.3;
  }}
  .kpi-flag {{
    font-size: 7.8pt;
    font-weight: 600;
    color: #DC2626;
    line-height: 1.3;
    margin-top: 2px;
  }}

  /* Caption Notes */
  .caption-note {{
    font-size: 8.3pt;
    line-height: 1.42;
    color: #4B5563;
    margin: 6px 0 0 0;
    padding-top: 7px;
    border-top: 1px solid #F3F4F6;
  }}
  .caption-note strong {{
    color: #1F2937;
  }}

  /* Downstream Molding Callout Pills (Page 3) */
  .pill-row {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 10px;
    margin: 6px 0 10px 0;
  }}
  .pill {{
    display: flex;
    align-items: center;
    gap: 8px;
    border: 1px solid #E5E7EB;
    background: #F9FAFB;
    border-radius: 8px;
    padding: 7px 10px;
  }}
  .ic-lg {{
    width: 16px;
    height: 16px;
    flex-shrink: 0;
  }}
  .pill-title {{
    font-size: 8.6pt;
    font-weight: 700;
    color: #111827;
    line-height: 1.2;
  }}
  .pill-sub {{
    font-size: 7.6pt;
    color: #6B7280;
    line-height: 1.25;
  }}
  .section-divider {{
    border: 0;
    border-top: 1.2px solid #E5E7EB;
    margin: 13px 0 11px 0;
  }}

  /* Roadmap Cards (Page 5) */
  .roadmap-stack {{
    display: flex;
    flex-direction: column;
    gap: 9px;
    margin-bottom: 14px;
  }}
  .phase-row {{
    display: flex;
    align-items: flex-start;
    gap: 10px;
  }}
  .phase-num {{
    width: 22px;
    height: 22px;
    border-radius: 50%;
    color: #FFFFFF;
    font-size: 9pt;
    font-weight: 800;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
    margin-top: 10px;
  }}
  .p1-bg {{ background: #2563EB; }}
  .p2-bg {{ background: #0284C7; }}
  .p3-bg {{ background: #16A34A; }}

  .phase-card {{
    flex: 1;
    border: 1px solid #D1D5DB;
    border-radius: 9px;
    padding: 9px 12px 9px 12px;
    background: #FFFFFF;
  }}
  .phase-head {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 6px;
  }}
  .phase-head-left {{
    display: flex;
    align-items: center;
    gap: 6px;
    font-size: 9.8pt;
    font-weight: 700;
    color: #0F172A;
  }}
  .ic-phase {{
    width: 14px;
    height: 14px;
    flex-shrink: 0;
  }}
  .cost-badge {{
    font-size: 7.6pt;
    font-weight: 700;
    padding: 2.5px 8px;
    border-radius: 999px;
  }}
  .cb-blue {{ background: #EFF6FF; color: #1D4ED8; }}
  .cb-teal {{ background: #F0F9FF; color: #0369A1; }}
  .cb-green {{ background: #F0FDF4; color: #15803D; }}

  .phase-cols {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 3px 16px;
    font-size: 8.3pt;
    line-height: 1.38;
    color: #374151;
  }}
  .phase-item {{
    padding-left: 10px;
    position: relative;
  }}
  .phase-item::before {{
    content: "•";
    position: absolute;
    left: 0;
    color: #6B7280;
    font-weight: 700;
  }}
  .phase-goal {{
    color: #0F172A;
    font-weight: 700;
  }}
  .phase-goal::before {{
    color: #0F172A;
  }}
</style>
</head>
<body>

<!-- ==================== PAGE 1 ==================== -->
<div class="page-1">
  <h1 class="doc-title">Executive Brief: Why EPS Scrap Happens &amp; How to Prevent It</h1>
  <div class="doc-byline">Report Prepared by: Varun Arya</div>
  <div class="doc-meta">
    Verified Against 490 Plant Batches (Sept&ndash;Dec 9, 2026) &amp; Batches 2840&ndash;2850 Audit Snapshot
  </div>

  <h2 class="part-title">Part 1: Main Findings (Why Scrap Is Happening)</h2>
  <p class="intro">
    Scrap in Expanded Polystyrene (EPS) rarely comes from a single mistake. In our audit of recent plant reactor and utility logs (Batches 2840&ndash;2850, cross-checked against 490 batches from Sept&ndash;Dec 2026), seven connected problems are creating off-spec beads upstream, which then trigger further waste during foam molding and cutting:
  </p>

  <ul class="brief-list">
    <li>
      <strong>Rushed heating, short hardening, and systematic coarse drift ruined bead size:</strong>
      In Batch 2845, the reactor heated up too fast (<strong>78 minutes</strong> instead of 92), ran 1 &deg;C hotter (91 &deg;C instead of 90 &deg;C on batch logs), and cut the hardening step short (<strong>15 minutes</strong> instead of 40). That caused droplets to clump together&mdash;dropping good core beads (Grade 422) from <strong>78.5% down to 46.9%</strong> (a loss of nearly <strong>7 metric tons</strong> in one batch) while oversized beads jumped more than 7-fold. Across all 371 BP batches, faster 60&rarr;90 &deg;C heating (&le;80 min) correlates with lower Grade 422 (<strong>68.3%</strong> vs. <strong>73.1%</strong> at &gt;95 min, strongest on R3). Even on routine runs, fleet reactor-outlet mean bead size (<strong>0.887 mm</strong>) sits +0.032 mm coarse of the 0.855 mm Grade 422 midpoint, steadily leaking <strong>17.5% oversize (&gt;1.00 mm)</strong> while <strong>385 MT (7.5%)</strong> sits on <em>Hold</em> (versus only 0.11% true <em>Reject</em>).
    </li>
    <li>
      <strong>Water pH was too high on every shift:</strong>
      The demineralized (DM) water fed into the reactors was out of spec across all three logged shifts (<strong>pH 7.23&ndash;7.51</strong> instead of the 6.8&ndash;7.2 target), corroborated by post-lotting QC logs showing <strong>17.7% of tested lots drifting above pH 7.2</strong> (up to 7.8). Alkaline water weakens both the reaction initiators and the suspending chemicals that keep beads from sticking together.
    </li>
    <li>
      <strong>Steam pressure collapses across the PRV and header (not just Stage-1 overlap):</strong>
      Steam pressure drops by up to <strong>4.5&ndash;4.6 bar</strong> between the boiler and reactors (falling as low as <strong>2.8 barg</strong>&mdash;verified across 3,496 boiler-vs-DCS logs and 334 <em>Before PRV &rarr; DCS</em> readings averaging a <strong>2.7 bar</strong> drop). Full 490-batch logs prove reactors already stagger starts at a <strong>242-minute median</strong> with <strong>0% simultaneous Stage-1 (60&rarr;90 &deg;C) overlap</strong>&mdash;pointing directly to <strong>PRV sizing/malfunction, header piping restriction, leaking steam traps, and Stage-2 (108&ndash;121.5 &deg;C) steam overlap</strong>.
    </li>
    <li>
      <strong>Washing kettle jams force cooler bypasses and capacity-draining hot holds:</strong>
      Over half of recent batches (<strong>6 out of 11</strong>) bypassed the slurry cooler because washing kettles backed up, adding <strong>100+ extra minutes</strong> per batch, while Batch 2845 waited <strong>92 minutes at 70 &deg;C</strong>. In early December, finishing feed rate dipped from our historical <strong>15.0 m&sup3;/hr</strong> (144 MT/day) median down to <strong>12.0 m&sup3;/hr</strong> (5.0 MT/hr; min 8.0)&mdash;compounded structurally by having <strong>no intermediate slurry buffer tank</strong> between WK-1/WK-2 and the dryer (526-min median WK occupancy). Across 374 BP batches, <em>pressurized</em> reactor holding at 70 &deg;C with Slurry Cooler transfer causes <strong>zero pentane loss</strong> (6.80% vs. 6.80% Normal Pushing, <em>p</em> = 0.90); pentane leaks only if beads sit <strong>unpressurized above 55 &deg;C</strong> (in WKs/silos) or if Slurry Cooler exit exceeds 55 &deg;C. The immediate cost of 92-minute pressurized holds is severe reactor capacity loss.
    </li>
    <li>
      <strong>The cooling tower is overheating across all shifts&mdash;compounded by reactor fouling:</strong>
      Return water hit <strong>60.5 &deg;C</strong> and cold supply climbed to <strong>37&ndash;40 &deg;C</strong>. Across 2,879 utility readings, this overload spans <strong>all three shifts</strong> (Shifts A, B, and C all average 34.4&ndash;35.3 &deg;C supply and 45.0&ndash;45.7 &deg;C return; p90 return 52 &deg;C, peak 64.3 &deg;C), aggravated by <strong>reactor jacket fouling</strong> (98.2% of batches sit below 22 kW/K heat-transfer coefficient, worst on R1/R2).
    </li>
    <li>
      <strong>Frequent power cuts risk losing entire 22-ton batches:</strong>
      Nearly <strong>10 hours of DGVCL power outages</strong> in November 2026 (9 cuts, including a 5-hour blackout) put active batches at high risk. If stirring and cooling stop mid-reaction, beads settle and fuse into a solid lump&mdash;or trigger a runaway heat spike, with heightened gas-evolution risk on <strong>FR batches</strong> (which charge both BPO-75 and Perkadox BC-FF DCP).
    </li>
    <li>
      <strong>Missing test records, inverted headers, and blank corrective actions hide root causes:</strong>
      Six of 11 recent batches lacked sieve data (historical coverage is ~83&ndash;85%, so recent gaps reflect QC entry lag), while <em>Comment Analysis</em> corrective-action fields are <strong>94.3% blank across all 490 batches</strong> (100% blank in 2840&ndash;2850) and <em>Cooling Water Analysis Sheet</em> summary headers (Inlet/Outlet) are inverted.
    </li>
  </ul>
</div>

<!-- ==================== PAGE 2 ==================== -->
<div class="page-break">
  <div class="avoid-break">
    <div class="eyebrow">PLANT AUDIT SNAPSHOT (BATCHES 2840&ndash;2850 &amp; 490-BATCH VERIFICATION)</div>
    <h2 class="panel-title">Rushed Heating Cut Good Core Beads by Nearly 7 Tons in One Batch</h2>

    <div class="chart-header">
      <div class="chart-label">Bead Size Share: Normal Run vs. Problem Run (%)</div>
      <div class="chart-meta">22.05 MT per batch</div>
    </div>
    {chart_bead_size}

    <div class="grid-title">Six Plant Red Flags Driving Scrap</div>
    <div class="kpi-grid">
      <div class="kpi-card">
        <div class="kpi-head">{ic_drop}<span>DM Water pH</span></div>
        <div class="kpi-val">7.23 &ndash; 7.51</div>
        <div class="kpi-target">Target: 6.8 &ndash; 7.2</div>
        <div class="kpi-flag">All 3 shifts out of spec; 17.7% post-lot &gt;7.2</div>
      </div>

      <div class="kpi-card">
        <div class="kpi-head">{ic_steam}<span>Steam Pressure Dip</span></div>
        <div class="kpi-val">2.8 barg min</div>
        <div class="kpi-target">Target: 5.0 barg</div>
        <div class="kpi-flag">Up to 4.6 bar PRV/header drop (3,496 logs)</div>
      </div>

      <div class="kpi-card">
        <div class="kpi-head">{ic_therm}<span>Cooling Water Return</span></div>
        <div class="kpi-val">60.5 &deg;C peak</div>
        <div class="kpi-target">Target: Max 45 &deg;C</div>
        <div class="kpi-flag">All-shift tower overload (p90 52 &deg;C)</div>
      </div>

      <div class="kpi-card">
        <div class="kpi-head">{ic_bypass}<span>Cooler Bypasses</span></div>
        <div class="kpi-val">54.5% of runs</div>
        <div class="kpi-target">Target: Under 10%</div>
        <div class="kpi-flag">Dec feed dip 15&rarr;12 m&sup3;/hr; no WK buffer</div>
      </div>

      <div class="kpi-card">
        <div class="kpi-head">{ic_clock}<span>Hot Hold &amp; Coarse Drift</span></div>
        <div class="kpi-val sm">92m hold | 17.5% &gt;1mm</div>
        <div class="kpi-target">Target: &le;15m hold / 0.855 mm</div>
        <div class="kpi-flag">Pressurized capacity loss; open &gt;55 &deg;C leaks gas</div>
      </div>

      <div class="kpi-card">
        <div class="kpi-head">{ic_bolt}<span>DGVCL Power Cuts</span></div>
        <div class="kpi-val">9h 55m (Nov)</div>
        <div class="kpi-target">9 cuts (5h max)</div>
        <div class="kpi-flag">Batch lump &amp; BP/FR runaway risk</div>
      </div>
    </div>

    <p class="caption-note">
      <strong>What happened:</strong> In Batch 2845, heating up too fast (78 min instead of 92 min at 91 &deg;C) and cutting hardening short (15 min instead of 40 min) dropped core Grade 422 beads (0.71&ndash;1.00 mm) from 78.5% to 46.9% (&minus;6.97 MT) while coarse and oversize beads above 1.0 mm quadrupled to 44.2%. Cross-checking 490 batches confirms PRV/header steam losses (0% Stage-1 heating overlap), all-shift cooling tower overload, 385 MT sitting on <em>Hold</em> (vs. 0.11% true <em>Reject</em>), and structural WK-to-dryer coupling with no buffer tank. Source: Plant Batch &amp; Utility Logs (Sept&ndash;Dec 9, 2026) and Nov 2026 Outage Log.
    </p>
  </div>

  <hr class="section-divider"/>

  <ul class="brief-list" style="margin-top: 8px;">
    <li>
      <strong>Mixed bead sizes cause downstream molding scrap:</strong>
      Small beads and large beads do not age at the same speed. When a molder ages beads for 12 hours, tiny fines (0.30 mm) finish in <strong>1.5 hours</strong> and go flat (causing crumbly, poorly fused blocks), while oversized beads (2.00 mm) need <strong>65.7 hours</strong> and stay under-aged (causing blocks to shrink, collapse, or warp).
    </li>
  </ul>
</div>

<!-- ==================== PAGE 3 ==================== -->
<div class="page-break">
  <div class="avoid-break">
    <div class="eyebrow">UPSTREAM-TO-DOWNSTREAM LINK</div>
    <h2 class="panel-title">Oversize Beads Need 44 Times Longer to Age Than Tiny Fines</h2>

    <div class="pill-row">
      <div class="pill">
        {ic_fines}
        <div>
          <div class="pill-title">Too Small (Fines)</div>
          <div class="pill-sub">Go flat early; crumbly blocks</div>
        </div>
      </div>
      <div class="pill">
        {ic_check}
        <div>
          <div class="pill-title">Core Grade 422</div>
          <div class="pill-sub">Balanced at 12-hour target</div>
        </div>
      </div>
      <div class="pill">
        {ic_warn}
        <div>
          <div class="pill-title">Too Large (Oversize)</div>
          <div class="pill-sub">Stay green; shrink &amp; collapse</div>
        </div>
      </div>
    </div>

    {chart_silo_aging}

    <p class="caption-note">
      <strong>Why bead size screening prevents molding waste:</strong> Gas aging time grows with the square of bead diameter (<em>t</em> &prop; <em>d</em>&sup2;). When a molding plant sets silos to 12 hours for Core Grade 422 (0.855 mm), tiny Grade 624 fines (0.30 mm) finish in just 1.5 hours and lose too much blowing gas&mdash;causing weak, crumbly foam&mdash;while oversize Grade 221 beads (2.00 mm) need 65.7 hours and remain under-aged, causing finished foam blocks to shrink, warp, or collapse. Our 381-batch sieve audit shows fleet reactor-outlet mean bead size sits at <strong>&mu; = 0.887 mm</strong> (+0.032 mm coarse of the 0.855 mm midpoint), steadily generating <strong>17.5% oversize (&gt;1.00 mm)</strong> before screening. Source: Fickian diffusion scaling &amp; 381-batch plant sieve profile.
    </p>
  </div>

  <hr class="section-divider"/>

  <h2 class="part-title" style="margin-bottom: 4px;">Part 2: What We Can Do to Prevent Scrap</h2>
  <h3 class="sub-title first">1. Immediate Low-Cost Fixes (First 30 Days)</h3>

  <ul class="brief-list tight">
    <li>
      <strong>Fix DM water pH immediately:</strong>
      Check the water-treatment plant's regeneration rinse cycle for chemical carryover, install an inline pH alarm/interlock on the reactor fill line, and verify water sits strictly between <strong>pH 6.8 and 7.1</strong> before starting a batch.
    </li>
    <li>
      <strong>Lock down the reactor recipe, re-center bead size &amp; hold safety/RMTV guardrails:</strong>
      Hold first-stage heating strictly at <strong>88&ndash;92 minutes</strong> (never rush &lt;85 min, especially on R3/R1) and <strong>90 &deg;C</strong>; require a bead-hardness check (<strong>&ge;25&ndash;30 min hardening</strong>) before boxup; test incoming styrene inhibitor (<strong>TBC &lt;5 ppm</strong>). Tune 5T/TCP and agitation to re-center fleet MBS (<strong>0.887 &rarr; 0.855 mm</strong>) and audit the <strong>385 MT on Hold</strong>. Keep <strong>FR Stage 2 strictly &le;121 &deg;C</strong> (DCP safety margin) and <strong>BP Step 17 locked at 135 min</strong> (&le;2,400 ppm RMTV guardrail until a speciated GC DOE clears any cycle trim).
    </li>
    <li>
      <strong>Fix steam header pressure drop (PRV, traps &amp; Stage-2 overlap):</strong>
      Because reactor starts are already staggered near a 242-min median (0% Stage-1 overlap), prioritize auditing and resizing the <strong>PRV</strong> (2.7&ndash;4.6 bar drop), repairing leaking steam traps and header restrictions, and staggering Stage-2 (108&ndash;121.5 &deg;C) heating ramps.
    </li>
    <li>
      <strong>Keep 100% Slurry Cooler dispatch &amp; protect unpressurized beads (&le;55 &deg;C):</strong>
      Maintain <strong>100% Slurry Cooler dispatch</strong> (do <em>not</em> revert to 47 &deg;C Normal Pushing, which forfeits ~240 min/batch with zero pentane gain). Keep slurry pressurized whenever above 55 &deg;C, confirm Slurry Cooler <em>outlet</em> entering the atmospheric WK stays <strong>&le;50&ndash;55 &deg;C</strong>, and never hold <strong>unpressurized</strong> beads above 55 &deg;C for more than 15 minutes.
    </li>
    <li>
      <strong>Test, log &amp; close 100% of anomalies + run 48-hr Sheet '5' Audit:</strong>
      Enforce 100% sieve logging without entry lag, fix inverted <em>Cooling Water Analysis Sheet</em> summary headers and broken formulas, log ambient wet-bulb temperature, close <em>Comment Analysis</em> corrective actions within 48 hours (94.3% blank today), and run a <strong>48-hr Sheet '5' Step-Rate Audit</strong> to pinpoint what clamps finishing at 6.0 t/h (and drove December's 5.0 t/h dip).
    </li>
  </ul>
</div>

<!-- ==================== PAGE 4 ==================== -->
<div class="page-break">
  <h3 class="sub-title first">2. Equipment &amp; Safety Fixes (Days 31&ndash;90)</h3>
  <ul class="brief-list p4">
    <li>
      <strong>Recover finishing feed rate (15+ m&sup3;/hr / 6.0 t/h), verify WK acid wash &amp; prepare buffer decoupling:</strong>
      Clean and inspect centrifuge/dryer screens to recover from December's 12 m&sup3;/hr (5.0 t/h) dip back to our <strong>15 m&sup3;/hr (144 MT/day)</strong> baseline, and review manual feed cuts on lower-side batches. Verify proper acid washing (<strong>pH 1.5&ndash;2.0</strong>) followed by clean water rinsing (<strong>pH 6.5&ndash;7.0</strong>) so residual mineral coating never blocks bead fusion. Initiate engineering for a <strong>2-Batch Intermediate Slurry Buffer Tank + &gt;8.0 t/h finishing upgrade</strong> (tumbler screen, centrifuge, and bagger)&mdash;restoring 10&ndash;12 m&sup3;/hr alone will not permanently break direct WK&rarr;Dryer jams (526-min WK occupancy).
    </li>
    <li>
      <strong>Restore the cooling tower &amp; descale reactor jackets:</strong>
      Clean fouled fill media and spray nozzles, rebalance fan airflow, check water treatment, and evaluate extra cooling capacity (or a trim chiller for final slurry cooling) before summer arrives&mdash;targeting <strong>&le;31 &deg;C</strong> cold supply and <strong>&le;45 &deg;C</strong> return across all three shifts. Pair this with <strong>chemical/mechanical descaling of R1&ndash;R4 reactor jackets</strong> (98.2% of fleet batches operate below 22 kW/K, with R1/R2 showing the worst lag).
    </li>
    <li>
      <strong>Protect batches from power outages &amp; certify DIERS PSVs:</strong>
      Install <strong>nitrogen-pressurized emergency "shortstop" tanks</strong> on all four reactors using oxygen-independent reaction killers (<strong>DEHA or 4-hydroxy-TEMPO</strong>&mdash;do <em>not</em> rely on TBC alone, which fails when hot reactors run out of oxygen). Verify <strong>15-second DG/UPS switchover</strong> for agitators and cooling pumps, and certify <strong>DIERS Two-Phase / Hybrid System PSV sizing</strong> (critical for methane-evolving DCP in FR batches).
    </li>
  </ul>

  <h3 class="sub-title">
    3. Downstream Molding &amp; Cutting Controls
    <span class="sub-tag">(For Captive Lines or Customer Technical Service)</span>
  </h3>
  <ul class="brief-list p4">
    <li>
      <strong>Automate steam timing:</strong>
      Replace manual steam timing with PLC-controlled cycles and keep molding steam in the <strong>100&ndash;115 &deg;C</strong> sweet spot (never above 120 &deg;C, where foam scorches and collapses). Keep pre-expanded bead moisture <strong>below 0.5%</strong> using fluidized-bed drying.
    </li>
    <li>
      <strong>Enforce waiting times strictly:</strong>
      Use First-In, First-Out (FIFO) tracking on aging silos (typically <strong>12&ndash;24 hours</strong>) so under-aged and over-aged beads never mix. Let finished foam blocks cure for <strong>21 days</strong> before hot-wire cutting (or use <strong>60 &deg;C warm-room conditioning</strong> if warehouse space is tight) so cut sheets do not bow or warp.
    </li>
    <li>
      <strong>Use quick shop-floor checks:</strong>
      Snap a piece of foam by hand&mdash;good foam tears <em>through</em> the beads; weak foam breaks cleanly <em>around</em> intact beads. For hot-wire cutting, slow the cutting feed whenever foam density increases (density is the #1 factor in wire drag and ragged edges) and keep wires tightly tensioned.
    </li>
  </ul>

  <h3 class="sub-title">4. Longer-Term Upgrades &amp; Safe Scrap Handling (Days 91&ndash;180+)</h3>
  <ul class="brief-list p4">
    <li>
      <strong>Smooth out steam, buffer slurry &amp; automate recipes:</strong>
      Install a <strong>Ruths steam accumulator</strong> (pressurized hot-water buffer) to absorb steam spikes, commission the <strong>2-Batch Intermediate Slurry Buffer Tank + &gt;8.0 t/h finishing debottlenecking</strong> (unlocking <strong>38k &rarr; 54k+ MT/yr</strong>), and upgrade reactor DCS controls to the <strong>ISA-88</strong> batch standard so every shift executes the identical automated recipe.
    </li>
    <li>
      <strong>Handle off-spec beads &amp; fines safely <em>(Avoid 3&ndash;10% Pentane-Bead Dissolution)</em>:</strong>
      <strong>Do NOT dissolve 3&ndash;10% pentane-bearing or FR off-spec beads directly into fresh styrene monomer</strong>&mdash;elevated monomer viscosity shifts droplets coarser (creating <em>more</em> oversize scrap), pentane vapor poses a severe 0.22 mJ flash/explosion hazard, and FR additives cross-contaminate BP runs. Instead: audit existing fines recycling and the <strong>385 MT Hold inventory</strong> first; lift Grade 422 yield via tumbler screening and MBS centering; and if dissolution is ever piloted, limit strictly to <strong>devolatilized (pentane-free), uncoated BP fines at &le;2&ndash;3% max</strong> with re-tuned TCP/shear.
    </li>
    <li>
      <strong>Reuse clean molding trim carefully <em>(Captive / Customer Molders)</em>:</strong>
      Grind and dedust clean cutting trim, match its density to virgin beads, and meter it back at a fixed ratio (typically <strong>5&ndash;15%</strong>, up to ~20% max in standard steam presses, or <strong>5% max</strong> for strict structural geofoam).
    </li>
    <li>
      <strong>Stay ahead of explosion, static, peroxide cold-chain &amp; Gujarat 2025 OHS rules:</strong>
      Maintain work-zone pentane strictly <strong>below 25% LEL</strong> with <strong>NFPA 69 continuous dryer/screen exhaust LEL interlocks and &le;305 mm floor-level pentane pickups</strong> (pentane is 2.5&times; heavier than air), equipment grounding <strong>under 10 ohms</strong>, and <strong>NFPA 77 / IEC 61340-4-4 Type C/D grounded FIBCs</strong>. Enforce dedicated <strong>&le;20 &deg;C chilled cold-room storage for organic peroxides</strong> (TBEC/TAEC, BPO), while storing bulk finished EPS bags in shaded, ventilated <strong>&lt;25&ndash;30 &deg;C</strong> FIFO warehouses (&lt;1&ndash;3 months), and prepare for mandatory Gujarat 2025 OHS audits on all equipment upgrades.
    </li>
  </ul>
</div>

<!-- ==================== PAGE 5 ==================== -->
<div class="page-break">
  <div class="avoid-break">
    <div class="eyebrow">ACTION ROADMAP &amp; BENCHMARKS</div>
    <h2 class="panel-title">3-Phase Plan to Cut Scrap &mdash; Backed by 43% to 88% Real-Plant Drops</h2>

    <div class="grid-title" style="margin-top: 6px;">Prioritized Rollout Sequence</div>
    <div class="roadmap-stack">
      <!-- Phase 1 -->
      <div class="phase-row">
        <div class="phase-num p1-bg">1</div>
        <div class="phase-card">
          <div class="phase-head">
            <div class="phase-head-left">{ic_p1}<span>Days 1&ndash;30: Immediate Low-Cost Fixes</span></div>
            <span class="cost-badge cb-blue">Zero / Low Cost</span>
          </div>
          <div class="phase-cols">
            <div class="phase-item">Lock DM water pH at 6.8&ndash;7.1 (inline alarm)</div>
            <div class="phase-item">Hold 1st heat 88&ndash;92 min at 90 &deg;C; harden &ge;25&ndash;30 min</div>
            <div class="phase-item">Audit PRV &amp; steam traps (2.7&ndash;4.6 bar drop)</div>
            <div class="phase-item">Keep 100% Slurry Cooler; &le;55 &deg;C WK inlet &amp; open hold</div>
            <div class="phase-item">Test 100% batches + fix logs + 48-hr Sheet '5' audit</div>
            <div class="phase-item">Re-center MBS (0.887&rarr;0.855 mm); FR &le;121 &deg;C &amp; Step 17 = 135m</div>
            <div class="phase-item phase-goal" style="grid-column: span 2;">Goal: Core 422 at 75%+ &amp; zero PRV starvation</div>
          </div>
        </div>
      </div>

      <!-- Phase 2 -->
      <div class="phase-row">
        <div class="phase-num p2-bg">2</div>
        <div class="phase-card">
          <div class="phase-head">
            <div class="phase-head-left">{ic_p2}<span>Days 31&ndash;90: Equipment &amp; Safety Hardening</span></div>
            <span class="cost-badge cb-teal">Moderate Cost</span>
          </div>
          <div class="phase-cols">
            <div class="phase-item">Recover 15+ m&sup3;/hr (6 t/h) + verify WK acid wash</div>
            <div class="phase-item">Restore cooling tower (&le;45 &deg;C ret) + descale R1&ndash;R4 jackets</div>
            <div class="phase-item">Add passive N<sub>2</sub> shortstop (DEHA/4-HT) + 15s UPS/DG</div>
            <div class="phase-item">Certify DIERS Hybrid PSVs + NFPA 69 floor LEL + Type C/D FIBCs</div>
            <div class="phase-item">Customer/Captive molding: PLC steam &amp; 21-day aging</div>
            <div class="phase-item phase-goal">Goal: Bypasses &lt;10% &amp; zero blackout / safety scrap</div>
          </div>
        </div>
      </div>

      <!-- Phase 3 -->
      <div class="phase-row">
        <div class="phase-num p3-bg">3</div>
        <div class="phase-card">
          <div class="phase-head">
            <div class="phase-head-left">{ic_p3}<span>Days 91&ndash;180+: Automation, Buffer &amp; Safe Rework</span></div>
            <span class="cost-badge cb-green">Capital Upgrade</span>
          </div>
          <div class="phase-cols">
            <div class="phase-item">Install 2-Batch WK Slurry Buffer + &gt;8.0 t/h finishing</div>
            <div class="phase-item">Add Ruths steam buffer + ISA-88 reactor DCS</div>
            <div class="phase-item">Audit 385 MT Hold; pilot &le;2&ndash;3% pentane-free BP fines only</div>
            <div class="phase-item">Peroxide &le;20 &deg;C cold-room + Headspace GC RMTV DOE</div>
            <div class="phase-item">Customer/Captive: 5&ndash;15% dedusted trim regrind</div>
            <div class="phase-item phase-goal">Goal: 54k+ MT/yr output &amp; &ge;76% Core Grade 422</div>
          </div>
        </div>
      </div>
    </div>

    <div class="chart-header" style="margin-top: 8px;">
      <div class="chart-label">Proven Scrap Reductions in EPS Plants (% Drop)</div>
      <div class="chart-meta">Published EPS plant trials (2023&ndash;2026)</div>
    </div>
    {chart_benchmarks}

    <p class="caption-note" style="margin-top: 8px;">
      <strong>Expected payoff:</strong> Starting with zero-cost discipline in DM water pH, heating/hardening ramps, PRV steam-loss recovery, and MBS centering lifts upstream Grade 422 yield immediately, while equipment hardening and the 2-Batch Slurry Buffer + &gt;8.0 t/h finishing unlock synchronized capacity from <strong>38k &rarr; 54k+ MT/yr</strong> (&ge;76% Core 422). Real-world EPS plant trials (2023&ndash;2026) cut monthly rejects by 40.5% to 63.4% and soft-foam defects by 88.0%, while saving roughly 15% virgin resin through standardized trim reuse. Source: 490-Batch Plant Roadmap &amp; Empirical EPS Studies (Jatunitanon 2023; Sulluchuco 2024; Due&ntilde;as 2025; Bouby 2026).
    </p>
  </div>
</div>

</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Modified EPS Scrap Prevention Executive Brief PDF.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PDF, help="Output PDF path.")
    args = parser.parse_args()

    html_doc = build_html()
    with tempfile.TemporaryDirectory(prefix="eps_scrap_brief_") as tmpdir:
        tmp_html = Path(tmpdir) / "scrap_prevention_brief.html"
        tmp_html.write_text(html_doc, encoding="utf-8")
        render_pdf_via_chrome(tmp_html, args.output)

    pages = get_pdf_page_count(args.output)
    size_kb = args.output.stat().st_size / 1024.0
    print(f"Executive Brief PDF -> {args.output}")
    print(f"PDF metadata        -> pages={pages}, size={size_kb:.1f} KB")


if __name__ == "__main__":
    main()
