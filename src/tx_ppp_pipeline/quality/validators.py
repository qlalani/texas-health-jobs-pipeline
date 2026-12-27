"""Contract validators ensuring row counts, key uniqueness, FIPS integrity, rate bounds, and zero PII."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List

import polars as pl

from tx_ppp_pipeline.config import DEFAULT_CONFIG, StudyConfig
from tx_ppp_pipeline.utils import assert_no_pii

PRIMARY_KEYS: Dict[str, List[str]] = {
    "county_table": ["fips"],
    "dfw_county_table": ["fips"],
    "panel_full": ["fips", "year", "qtr"],
    "panel_2019_2020": ["fips", "year", "qtr"],
    "panel_event_24q": ["fips", "year", "qtr"],
    "panel_event_16q": ["fips", "year", "qtr"],
    "panel_monthly_hc": ["fips", "year", "month"],
    "panel_subsector": ["fips", "naics3", "year", "qtr"],
    "panel_tiers_qtr": ["fips", "year", "qtr", "sector_code"],
    "panel_tiers_monthly": ["fips", "year", "month", "sector_code"],
    "tier_county_meta": ["fips", "sector_code"],
    "fdic_bank_summary": ["cert", "bank_label", "asset_tier", "direct_sba_match"],
    "fdic_top_bank_shares": ["fips"],
    "nyt_county_qtr": ["fips", "year", "qtr"],
    "mob_qtr": ["fips", "year", "qtr"],
}

EXPECTED_ROWS: Dict[str, int] = {
    "county_table": 254,
    "dfw_county_table": 11,
    "dfw_vs_tx_summary": 3,
    "tercile_cutoffs": 3,
    "panel_full": 6096,
    "panel_monthly_hc": 18288,
    "tier_county_meta": 4318,
}


def validate_tables(
    tables: Dict[str, pl.DataFrame],
    valid_fips: set[str],
    prf_audit: Dict[str, Any],
    cfg: StudyConfig = DEFAULT_CONFIG,
) -> List[str]:
    """Validate all tables before writing Parquet. Raises ValueError on any critical failure."""
    errors: List[str] = []

    for name, df in tables.items():
        # 1. Privacy / PII check
        try:
            assert_no_pii(df, name)
        except ValueError as exc:
            errors.append(str(exc))

        # 2. Expected row counts
        if name in EXPECTED_ROWS and df.height != EXPECTED_ROWS[name]:
            errors.append(f"{name}: expected {EXPECTED_ROWS[name]} rows, got {df.height}")

        # 3. Primary key uniqueness
        if name in PRIMARY_KEYS:
            pk = PRIMARY_KEYS[name]
            n_uniq = df.unique(subset=pk).height
            if n_uniq != df.height:
                errors.append(f"{name}: duplicate primary keys on {pk} ({df.height} rows, {n_uniq} unique)")

        # 4. FIPS integrity (5-char string belonging to target state; allow raw NYT sentinel 48999)
        if "fips" in df.columns:
            allowed_fips = list(valid_fips | set(cfg.state_fips_excl)) if name == "nyt_county_qtr" else list(valid_fips)
            bad = df.filter(
                pl.col("fips").is_null()
                | (pl.col("fips").str.len_chars() != 5)
                | (~pl.col("fips").is_in(allowed_fips))
            ).height
            if bad > 0:
                errors.append(f"{name}: {bad} invalid/non-{cfg.state_abbr} FIPS code(s)")

        # 5. Reject IEEE NaN / Inf in floating-point columns (must be explicit null)
        for col, dtype in df.schema.items():
            if dtype in (pl.Float32, pl.Float64):
                n_nan = int(df[col].is_nan().sum() or 0)
                n_inf = int(df[col].is_infinite().sum() or 0)
                if n_nan > 0 or n_inf > 0:
                    errors.append(f"{name}.{col}: contains {n_nan} NaN and {n_inf} Inf values")

    # 6. Rate bounds on county_table & tier_county_meta
    if "county_table" in tables:
        ct = tables["county_table"]
        for col in ("poverty_rate_2019", "bachelor_rate_2019", "elderly_rate_2019", "insured_rate_2019"):
            oob = ct.filter(
                pl.col(col).is_not_null() & ((pl.col(col) < 0.0) | (pl.col(col) > 1.0))
            ).height
            if oob > 0:
                errors.append(f"county_table.{col}: {oob} out-of-bounds value(s) outside [0, 1]")

    if "tier_county_meta" in tables:
        tcm = tables["tier_county_meta"]
        oob = tcm.filter(
            pl.col("cbp_emp_lt500_share").is_not_null()
            & ((pl.col("cbp_emp_lt500_share") < 0.05) | (pl.col("cbp_emp_lt500_share") > 1.0))
        ).height
        if oob > 0:
            errors.append(f"tier_county_meta.cbp_emp_lt500_share: {oob} values outside [0.05, 1.0]")

    # 7. HHS PRF match quality threshold
    if float(prf_audit.get("match_pct", 0.0)) <= 90.0:
        errors.append(f"HHS PRF match_pct too low: {prf_audit.get('match_pct')}")

    if errors:
        raise ValueError("Data contract validation failed:\n  - " + "\n  - ".join(errors))
    return []


def validate_published_dir(published_dir: Path, cfg: StudyConfig = DEFAULT_CONFIG) -> Dict[str, Any]:
    """Validate an already-published Parquet directory against manifest.json."""
    manifest_fp = published_dir / "manifest.json"
    if not manifest_fp.exists():
        raise FileNotFoundError(f"Missing manifest.json in {published_dir}")
    manifest = json.loads(manifest_fp.read_text(encoding="utf-8"))
    tables: Dict[str, pl.DataFrame] = {}
    for name, info in manifest["tables"].items():
        pq_path = published_dir / info["path"]
        if not pq_path.exists():
            raise FileNotFoundError(f"Missing published table: {pq_path}")
        df = pl.read_parquet(pq_path)
        if df.height != info["rows"] or df.width != info["cols"]:
            raise ValueError(
                f"{name}: manifest expects ({info['rows']}, {info['cols']}), found ({df.height}, {df.width})"
            )
        tables[name] = df

    valid_fips = set(tables["county_table"]["fips"].to_list())
    validate_tables(tables, valid_fips, manifest["prf_audit"], cfg=cfg)

    geo_fp = published_dir / manifest["geo"]["path"]
    if not geo_fp.exists():
        raise FileNotFoundError(f"Missing published GeoJSON: {geo_fp}")
    geo = json.loads(geo_fp.read_text(encoding="utf-8"))
    if len(geo.get("features", [])) != cfg.expected_n_counties:
        raise ValueError(f"GeoJSON expected {cfg.expected_n_counties} features, got {len(geo.get('features', []))}")

    # Verify NaN check didn't miss float rounding edge cases
    assert math.isfinite(float(manifest["sba_audit"]["state_hc_dollars_2020"]))
    return manifest
