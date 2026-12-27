"""Standalone Data Engineering architecture SVG -> PNG diagram generator."""

from __future__ import annotations

import html
import subprocess
from pathlib import Path
from typing import Any, Dict, Tuple

from tx_ppp_pipeline.config import repo_root
from tx_ppp_pipeline.utils import log_msg


def _esc(x: Any) -> str:
    return html.escape(str(x), quote=False)


def _fmt_num(x: float, digits: int = 0) -> str:
    return f"{x:,.{digits}f}"


def _fmt_b(x: float) -> str:
    return f"${x / 1e9:.2f}B"


def _svg_txt(
    x: float,
    y: float,
    txt: str,
    size: float = 12,
    weight: str = "400",
    fill: str = "#1E293B",
    anchor: str = "start",
    family: str = "Inter, DejaVu Sans, sans-serif",
) -> str:
    return (
        f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-family="{family}" '
        f'font-size="{size}" font-weight="{weight}" fill="{fill}">{_esc(txt)}</text>'
    )


def _svg_box(
    x: float,
    y: float,
    w: float,
    h: float,
    fill: str,
    stroke: str,
    title: str,
    line1: str,
    line2: str = "",
    rx: int = 9,
    title_color: str = "#0F172A",
) -> str:
    parts = [
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" '
        f'fill="{fill}" stroke="{stroke}" stroke-width="1.5"/>',
        _svg_txt(x + 12, y + 20, title, size=11.6, weight="700", fill=title_color),
        _svg_txt(x + 12, y + 37, line1, size=9.8, fill="#334155"),
    ]
    if line2:
        parts.append(_svg_txt(x + 12, y + 52, line2, size=9.4, fill="#475569"))
    return "".join(parts)


def _svg_arrow(x1: float, y1: float, x2: float, y2: float, color: str = "#64748B") -> str:
    return (
        f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" '
        f'stroke="{color}" stroke-width="1.6" marker-end="url(#arrow)"/>'
    )


def render_pipeline_architecture_diagram(
    manifest: Dict[str, Any],
    n_mob_workplaces_counties: int,
    out_dir: Path | None = None,
) -> Tuple[Path, Path]:
    """Generate docs/figures/data_pipeline_architecture.{svg,png} from live manifest stats."""
    target_dir = out_dir or (repo_root() / "docs" / "figures")
    target_dir.mkdir(parents=True, exist_ok=True)
    sa = manifest["sba_audit"]
    fa = manifest["fdic_audit"]
    pa = manifest["prf_audit"]
    qa = manifest["qa_stats"]
    n_tables = len(manifest["tables"])
    n_tiers_mo = manifest["tables"]["panel_tiers_monthly"]["rows"]

    col1_y = [108, 177, 246, 315, 384, 453, 522, 591, 660, 729]
    bh = 61

    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1480 860" width="1480" height="860">',
        '<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">',
        '<path d="M 0 1 L 10 5 L 0 9 z" fill="#64748B"/></marker></defs>',
        '<rect width="1480" height="860" fill="#F8FAFC"/>',
        '<rect x="0" y="0" width="1480" height="80" fill="#0F172A"/>',
        _svg_txt(36, 36, "How the Novel Texas & DFW Health Care Dataset Was Built", size=23.0, weight="700", fill="#FFFFFF"),
        _svg_txt(36, 61, "Standalone Python Data Pipeline (DuckDB + Polars + Parquet)  •  10 Official Public Sources  •  254 TX Counties  •  2017–2022  •  Zero Personal Data", size=12.1, fill="#CBD5E1"),
        _svg_txt(36, 98, "1. TEN OFFICIAL PUBLIC DATA SOURCES", size=10.5, weight="700", fill="#475569"),
        _svg_txt(388, 98, "2. INGESTION, CLEANING & SAFEGUARDS", size=10.5, weight="700", fill="#475569"),
        _svg_txt(772, 98, "3. VALIDATED PANEL ASSEMBLY (POLARS)", size=10.5, weight="700", fill="#475569"),
        _svg_txt(1122, 98, "4. PUBLISHED DATA CONTRACT (PARQUET)", size=10.5, weight="700", fill="#475569"),
        # Column 1
        _svg_box(36, col1_y[0], 314, bh, "#FFFFFF", "#2563EB", "SBA PPP Loan Records (2020–2021)", f"{_fmt_num(sa['total_national_rows'] / 1e6, 2)}M U.S. loans summarized to Texas", "Retained health care & comparison sectors", title_color="#1E40AF"),
        _svg_box(36, col1_y[1], 314, bh, "#FFFFFF", "#0284C7", "BLS Employment & Wages (QCEW)", "24 quarters & 72 months of Texas jobs", "Payrolls & firms across 19 industries", title_color="#075985"),
        _svg_box(36, col1_y[2], 314, bh, "#FFFFFF", "#4F46E5", "Census 2019 County Business Patterns", "Establishment counts by workplace size", "Separates <500-staff clinics vs. hospitals", title_color="#3730A3"),
        _svg_box(36, col1_y[3], 314, bh, "#FFFFFF", "#BE123C", "FDIC Summary of Deposits (June 2019)", f"{_fmt_num(fa['n_branches'])} Texas bank branches & deposits", "Local community banks vs. national banks", title_color="#9F1239"),
        _svg_box(36, col1_y[4], 314, bh, "#FFFFFF", "#C2410C", "HHS Provider Relief Fund Payments", f"{_fmt_num(pa['n_tx_attestations'])} Texas relief grants ({_fmt_b(qa['tx_prf_total_dollars'])})", "Federal hospital aid paid outside PPP", title_color="#9A3412"),
        _svg_box(36, col1_y[5], 314, bh, "#FFFFFF", "#0D9488", "U.S. Census ACS 5-Year (2015–2019)", "Pre-pandemic demographics & payer mix", "Population, income, age 65+ & insurance", title_color="#115E59"),
        _svg_box(36, col1_y[6], 314, bh, "#FFFFFF", "#0D9488", "Census Geographic Crosswalks", "Official county codes, ZIPs & places", "Consistent links across 254 TX counties", title_color="#115E59"),
        _svg_box(36, col1_y[7], 314, bh, "#FFFFFF", "#059669", "USDA Rural–Urban Codes & Maps", "Metro vs. rural county classification", "Official 11-county DFW Metroplex bounds", title_color="#065F46"),
        _svg_box(36, col1_y[8], 314, bh, "#FFFFFF", "#D97706", "NYT County COVID-19 Tracker", "Daily pandemic cases & deaths (2020–22)", "Aggregated to quarterly county rates", title_color="#92400E"),
        _svg_box(36, col1_y[9], 314, bh, "#FFFFFF", "#7C3AED", "Google COVID-19 Mobility Reports", "Workplace visit trends (2020–2022)", "Tracks local shutdowns & reopening", title_color="#5B21B6"),
        # Column 2
        _svg_box(388, col1_y[0], 344, bh, "#EFF6FF", "#3B82F6", "DuckDB Streaming & De-Identification", "Deduplicated raw files; matched by county/ZIP", f"{_fmt_num(sa['state_hc_loans_2020'])} 2020 medical loans • Hosp. districts flagged", title_color="#1E3A8A"),
        _svg_box(388, col1_y[1], 344, bh, "#F0F9FF", "#0EA5E9", "Clean Monthly & Quarterly Payrolls", "Kept BLS privacy masks as blank (never zero)", "Separated private clinics from public hospitals", title_color="#0C4A6E"),
        _svg_box(388, col1_y[2], 344, bh, "#EEF2FF", "#6366F1", "Estimate Small-Clinic Eligibility", "Calculated <500-worker share per county & tier", "100% in dental/physician clinics vs. 15% in hospitals", title_color="#312E81"),
        _svg_box(388, col1_y[3], 344, bh, "#FFF1F2", "#F43F5E", "Map Pre-COVID Bank Relationships", "Measured 2019 local community-bank share", f"Matched {fa['direct_match_dep_pct']:.1f}% of TX deposits to Round 1 speed", title_color="#881337"),
        _svg_box(388, col1_y[4], 344, bh, "#FFF7ED", "#F97316", "Link Hospital Grants Safely", "Stripped all provider names immediately (0 PII)", f"Matched 100% of {_fmt_b(qa['tx_prf_total_dollars'])} TX grants to counties", title_color="#7C2D12"),
        _svg_box(388, col1_y[5], 344, 130, "#F0FDFA", "#14B8A6", "Standardize Demographics & Geography", "Cleaned missing Census values & TX spellings", "Preserved DeWitt, McLennan & Jeff Davis names", title_color="#134E4A"),
        _svg_box(388, col1_y[7], 344, bh, "#ECFDF5", "#10B981", "Tag Rural Counties & DFW Spotlight", "Flagged rural counties & 11-county DFW Metroplex", "Built 254-county GeoJSON boundary file", title_color="#064E3B"),
        _svg_box(388, col1_y[8], 344, bh, "#FFFBEB", "#F59E0B", "Smooth Pandemic Severity Series", "Dropped unassigned rows & fixed revision dips", "Calculated per-capita quarterly COVID rates", title_color="#78350F"),
        _svg_box(388, col1_y[9], 344, bh, "#F5F3FF", "#8B5CF6", "Clean Local Mobility Series", "Averaged workplace visits cleanly by quarter", f"{n_mob_workplaces_counties}/254 counties reported; gaps kept blank", title_color="#4C1D95"),
        # Arrows Col 1 -> Col 2
        *[_svg_arrow(350, y + 30, 388, y + 30) for y in col1_y],
        # Column 3: Hero Box
        '<rect x="772" y="200" width="308" height="438" rx="12" fill="#FFFFFF" stroke="#0F172A" stroke-width="2.0"/>',
        '<rect x="772" y="200" width="308" height="58" rx="12" fill="#0F172A"/>',
        '<rect x="772" y="242" width="308" height="16" fill="#0F172A"/>',
        _svg_txt(788, 224, "Unified Texas & DFW Research Panel", size=13.0, weight="700", fill="#FFFFFF"),
        _svg_txt(788, 243, "All 10 sources merged by county × time × sector", size=9.6, fill="#CBD5E1"),
        _svg_txt(788, 255, "Primary-key & bounds checks • Zero personal data", size=8.9, fill="#94A3B8"),
        '<rect x="788" y="274" width="276" height="58" rx="7" fill="#F1F5F9" stroke="#CBD5E1"/>',
        _svg_txt(800, 296, "Quarterly County Panel (2017–2022)", size=11.0, weight="700", fill="#1E293B"),
        _svg_txt(800, 315, f"254 counties × 24 qtrs = {_fmt_num(qa['n_panel_full_rows'])} rows", size=9.6, fill="#475569"),
        _svg_txt(800, 327, f"{qa['n_analytic_counties']} analytic (+{qa['n_recovered_by_naics62']} rural via NAICS 62)", size=9.2, fill="#64748B"),
        '<rect x="788" y="344" width="276" height="58" rx="7" fill="#F1F5F9" stroke="#CBD5E1"/>',
        _svg_txt(800, 366, "72-Month High-Frequency Panel", size=11.0, weight="700", fill="#1E293B"),
        _svg_txt(800, 385, f"254 counties × 72 months = {_fmt_num(qa['n_panel_monthly_rows'])} rows", size=9.6, fill="#475569"),
        _svg_txt(800, 397, "Captures April 2020 cliff & rebound", size=9.2, fill="#64748B"),
        '<rect x="788" y="414" width="276" height="58" rx="7" fill="#F1F5F9" stroke="#CBD5E1"/>',
        _svg_txt(800, 436, "17-Industry Comparison Stack", size=11.0, weight="700", fill="#1E293B"),
        _svg_txt(800, 455, f"{_fmt_num(n_tiers_mo)} monthly sector-county rows", size=9.6, fill="#475569"),
        _svg_txt(800, 467, "Clinics, hospitals & social work vs. benchmarks", size=9.1, fill="#64748B"),
        '<rect x="788" y="484" width="276" height="58" rx="7" fill="#F1F5F9" stroke="#CBD5E1"/>',
        _svg_txt(800, 506, "Aligned Funding & Banking Measures", size=11.0, weight="700", fill="#1E293B"),
        _svg_txt(800, 525, "PPP $/worker, <500 payroll weeks,", size=9.6, fill="#475569"),
        _svg_txt(800, 537, "Round 1 speed, HHS grants & bank shares", size=9.2, fill="#64748B"),
        '<rect x="788" y="554" width="276" height="62" rx="7" fill="#FEF2F2" stroke="#FECACA"/>',
        _svg_txt(800, 577, "DFW Metroplex Spotlight (11 Counties)", size=11.0, weight="700", fill="#991B1B"),
        _svg_txt(800, 595, f"{qa['dfw_emp_2019_share_pct']:.1f}% of TX health care jobs", size=9.6, fill="#7F1D1D"),
        _svg_txt(800, 608, f"{qa['dfw_ppp_2020_share_pct']:.1f}% of 2020 medical PPP ({_fmt_b(qa['dfw_ppp_2020_total'])})", size=9.4, fill="#7F1D1D"),
        # Arrows Col 2 -> Col 3
        _svg_arrow(732, col1_y[0] + 30, 772, 250),
        _svg_arrow(732, col1_y[1] + 30, 772, 300),
        _svg_arrow(732, col1_y[2] + 30, 772, 345),
        _svg_arrow(732, col1_y[3] + 30, 772, 390),
        _svg_arrow(732, col1_y[4] + 30, 772, 435),
        _svg_arrow(732, col1_y[5] + 65, 772, 480),
        _svg_arrow(732, col1_y[7] + 30, 772, 525),
        _svg_arrow(732, col1_y[8] + 30, 772, 565),
        _svg_arrow(732, col1_y[9] + 30, 772, 600),
        # Column 4: Published Data Contract
        _svg_box(1122, 138, 322, 98, "#EFF6FF", "#2563EB", "Versioned Parquet Tables", f"{n_tables} ZSTD-compressed analytical tables", "data/published/tables/*.parquet", title_color="#1E40AF"),
        _svg_box(1122, 260, 322, 98, "#ECFDF5", "#059669", "Schema, Manifest & Dictionary", "manifest.json + schema.json + DATA_DICTIONARY.md", f"Contract v{manifest['schema_version']} • Explicit reference levels", title_color="#065F46"),
        _svg_box(1122, 382, 322, 98, "#F0FDFA", "#0D9488", "Texas County Map Boundaries", "254 counties (GeoJSON, NAD83 / EPSG:4269)", "data/published/geo/tx_counties_2020_20m.geojson", title_color="#115E59"),
        _svg_box(1122, 504, 322, 98, "#FFFBEB", "#D97706", "Automated Quality & Privacy Gates", "Row counts, primary keys, bounds & zero PII", "Verified numerically against reference R build", title_color="#92400E"),
        _svg_box(1122, 626, 322, 92, "#FEF2F2", "#DC2626", "Downstream Econometric Repo (R)", "texas-ppp-health-jobs consumes Parquet contract", "Difference-in-differences, event study & paper", title_color="#991B1B"),
        _svg_arrow(1080, 295, 1122, 187),
        _svg_arrow(1080, 365, 1122, 309),
        _svg_arrow(1080, 430, 1122, 431),
        _svg_arrow(1080, 495, 1122, 553),
        _svg_arrow(1080, 565, 1122, 672),
        # Footer
        '<rect x="36" y="810" width="1408" height="34" rx="7" fill="#EFF6FF" stroke="#BFDBFE"/>',
        _svg_txt(740, 831, "Clean separation of data engineering and econometric modeling — raw bulk downloads stay local while the validated Parquet contract powers downstream research.", size=10.5, fill="#1E40AF", anchor="middle"),
        "</svg>",
    ]

    svg_path = target_dir / "data_pipeline_architecture.svg"
    png_path = target_dir / "data_pipeline_architecture.png"
    svg_path.write_text("".join(parts), encoding="utf-8")
    subprocess.run(
        ["rsvg-convert", "-w", "2400", "-o", str(png_path), str(svg_path)],
        check=True,
    )
    log_msg(f"Rendered data engineering architecture diagram: {png_path}")
    return svg_path, png_path
