"""CLI entrypoint for the standalone Texas & DFW PPP Python data engineering pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

import polars as pl

from tx_ppp_pipeline.config import DEFAULT_CONFIG, StudyConfig
from tx_ppp_pipeline.docs.diagram import render_pipeline_architecture_diagram
from tx_ppp_pipeline.docs.publish import publish_contract
from tx_ppp_pipeline.ingest.bls_qcew import run_bls_qcew_pipeline
from tx_ppp_pipeline.ingest.institutional import load_cbp_2019, load_fdic_sod_2019, load_hhs_prf
from tx_ppp_pipeline.ingest.pandemic import run_google_mobility_pipeline, run_nyt_covid_pipeline
from tx_ppp_pipeline.ingest.reference import (
    load_acs_2019,
    load_rucc_2013,
    load_state_fips,
    load_tx_geo_and_places,
    load_zip_crosswalk,
)
from tx_ppp_pipeline.ingest.sba_ppp import run_sba_ppp_pipeline
from tx_ppp_pipeline.quality.parity import run_parity_check
from tx_ppp_pipeline.quality.validators import validate_published_dir, validate_tables
from tx_ppp_pipeline.transform.build_panels import build_analysis_panels
from tx_ppp_pipeline.utils import log_msg


def _build_config(raw_dir: Optional[str] = None, published_dir: Optional[str] = None) -> StudyConfig:
    kwargs = {}
    if raw_dir:
        kwargs["raw_dir"] = Path(raw_dir).resolve()
    if published_dir:
        kwargs["published_dir"] = Path(published_dir).resolve()
    return StudyConfig(**kwargs) if kwargs else DEFAULT_CONFIG


def cmd_run(args: argparse.Namespace) -> None:
    cfg = _build_config(args.raw_dir, args.published_dir)
    log_msg(f"Starting tx-ppp-pipeline v{cfg.schema_version} (raw={cfg.raw_dir}, out={cfg.published_dir})")

    # Stage 1: Reference & Geography
    state_fips_tbl = load_state_fips(cfg)
    zip_crosswalk = load_zip_crosswalk(cfg)
    rucc_2013 = load_rucc_2013(cfg)
    acs_2019 = load_acs_2019(cfg)
    geojson, place_lookup = load_tx_geo_and_places(cfg)

    # Stage 2: SBA PPP, BLS QCEW, Institutional & Pandemic Sources
    sba_res = run_sba_ppp_pipeline(state_fips_tbl, zip_crosswalk, cfg)
    qcew_res = run_bls_qcew_pipeline(state_fips_tbl, cfg)
    cbp_2019 = load_cbp_2019(state_fips_tbl, cfg)
    fdic_res = load_fdic_sod_2019(state_fips_tbl, acs_2019, sba_res["non_tx_bank_speed"], cfg)
    prf_res = load_hhs_prf(state_fips_tbl, sba_res["tx_city_county_lookup"], place_lookup, cfg)
    nyt_res = run_nyt_covid_pipeline(cfg)
    mob_qtr = run_google_mobility_pipeline(cfg)

    # Stage 3: Centralized Panel Assembly
    panels = build_analysis_panels(
        state_fips_tbl=state_fips_tbl,
        sba_res=sba_res,
        qcew_res=qcew_res,
        acs_2019=acs_2019,
        rucc_2013=rucc_2013,
        nyt_res=nyt_res,
        mob_qtr=mob_qtr,
        cbp_2019=cbp_2019,
        fdic_res=fdic_res,
        prf_res=prf_res,
        cfg=cfg,
    )

    # Stage 4: Collect, Validate & Publish Data Contract
    tables = {
        "county_table": panels["county_table"],
        "dfw_county_table": panels["dfw_county_table"],
        "dfw_vs_tx_summary": panels["dfw_vs_tx_summary"],
        "exclusion_summary": panels["exclusion_summary"],
        "tercile_cutoffs": panels["tercile_cutoffs"],
        "panel_full": panels["panel_full"],
        "panel_2019_2020": panels["panel_2019_2020"],
        "panel_event_24q": panels["panel_event_24q"],
        "panel_event_16q": panels["panel_event_16q"],
        "panel_subsector": panels["panel_subsector"],
        "panel_monthly_hc": panels["panel_monthly_hc"],
        "panel_tiers_qtr": panels["panel_tiers_qtr"],
        "panel_tiers_monthly": panels["panel_tiers_monthly"],
        "tier_county_meta": panels["tier_county_meta"],
        "sba_national_naics2_shares": sba_res["national_naics2_shares"],
        "fdic_bank_summary": fdic_res["bank_summary"],
        "fdic_top_bank_shares": fdic_res["top_bank_shares"],
        "nyt_county_qtr": nyt_res[0],
        "mob_qtr": mob_qtr,
    }
    valid_fips = set(state_fips_tbl["fips"].to_list())
    validate_tables(tables, valid_fips, prf_res["audit"], cfg=cfg)
    manifest = publish_contract(
        tables=tables,
        geojson=geojson,
        sba_audit=sba_res["audit_stats"],
        fdic_audit=fdic_res["audit"],
        prf_audit=prf_res["audit"],
        nyt_audit=nyt_res[1],
        qa_stats=panels["qa_stats"],
        cfg=cfg,
    )

    n_mob_work = int(mob_qtr.filter(pl.col("mob_workplaces_pct").is_not_null())["fips"].n_unique())
    render_pipeline_architecture_diagram(manifest, n_mob_workplaces_counties=n_mob_work)
    log_msg("Pipeline completed successfully.")


def cmd_validate(args: argparse.Namespace) -> None:
    cfg = _build_config(published_dir=args.published_dir)
    manifest = validate_published_dir(cfg.published_dir, cfg=cfg)
    log_msg(
        f"Contract VALID: v{manifest['schema_version']}, {len(manifest['tables'])} Parquet tables, "
        f"{manifest['geo']['features']} GeoJSON features, 0 PII."
    )


def cmd_parity(args: argparse.Namespace) -> None:
    cfg = _build_config(published_dir=args.published_dir)
    rep = run_parity_check(cfg.published_dir, Path(args.r_repo).resolve(), tol=args.tol)
    log_msg(f"PARITY PASSED across all {rep['n_tables']} tables and audit metrics!")


def cmd_diagram(args: argparse.Namespace) -> None:
    cfg = _build_config(published_dir=args.published_dir)
    manifest = json.loads((cfg.published_dir / "manifest.json").read_text(encoding="utf-8"))
    mob = pl.read_parquet(cfg.published_dir / "tables" / "mob_qtr.parquet")
    n_mob_work = int(mob.filter(pl.col("mob_workplaces_pct").is_not_null())["fips"].n_unique())
    render_pipeline_architecture_diagram(manifest, n_mob_workplaces_counties=n_mob_work)


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="tx-ppp-pipeline",
        description="Texas & DFW Health Care PPP standalone Python data engineering pipeline.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Ingest sources, assemble panels, validate, and publish Parquet.")
    p_run.add_argument("--raw-dir", default=None, help="Path to cached raw data directory.")
    p_run.add_argument("--published-dir", default=None, help="Output directory for Parquet contract.")
    p_run.set_defaults(func=cmd_run)

    p_val = sub.add_parser("validate", help="Validate published Parquet contract against manifest.json.")
    p_val.add_argument("--published-dir", default=None)
    p_val.set_defaults(func=cmd_validate)

    p_par = sub.add_parser("parity-check", help="Compare published Parquet contract numerically vs R repo.")
    p_par.add_argument("--published-dir", default=None)
    p_par.add_argument("--r-repo", required=True, help="Path to read-only reference R repo (ppp-project-v1).")
    p_par.add_argument("--tol", type=float, default=1e-8)
    p_par.set_defaults(func=cmd_parity)

    p_dia = sub.add_parser("diagram", help="Regenerate docs/figures/data_pipeline_architecture.{svg,png}.")
    p_dia.add_argument("--published-dir", default=None)
    p_dia.set_defaults(func=cmd_diagram)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
