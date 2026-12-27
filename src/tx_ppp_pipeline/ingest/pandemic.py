"""Pandemic control ingestion: NYT County COVID-19 (2020-2022) & Google Community Mobility (2020-2022)."""

from __future__ import annotations

import zipfile
from pathlib import Path
from typing import Any, Dict, Tuple

import duckdb
import polars as pl

from tx_ppp_pipeline.config import DEFAULT_CONFIG, StudyConfig
from tx_ppp_pipeline.utils import download_atomic, log_msg, pad_fips5, safe_mean

NYT_COVID_URLS: Dict[str, str] = {
    "2020": "https://raw.githubusercontent.com/nytimes/covid-19-data/master/us-counties-2020.csv",
    "2021": "https://raw.githubusercontent.com/nytimes/covid-19-data/master/us-counties-2021.csv",
    "2022": "https://raw.githubusercontent.com/nytimes/covid-19-data/master/us-counties-2022.csv",
}

GOOGLE_MOBILITY_ZIP_URL = (
    "https://www.gstatic.com/covid19/mobility/Region_Mobility_Report_CSVs.zip"
)
MOBILITY_FILES = (
    "2020_US_Region_Mobility_Report.csv",
    "2021_US_Region_Mobility_Report.csv",
    "2022_US_Region_Mobility_Report.csv",
)


# --- 1. NYT County COVID-19 (Quarter-End Snapshot + Clamped First Differences) -


def ensure_nyt_covid_raw(raw_nyt_dir: Path) -> list[Path]:
    dests: list[Path] = []
    for yr, url in NYT_COVID_URLS.items():
        dest = raw_nyt_dir / f"us-counties-{yr}.csv"
        if not dest.exists() or dest.stat().st_size < 1_000_000:
            download_atomic(url, dest, min_bytes=1_000_000, timeout_sec=300.0)
        else:
            log_msg(f"Using cached NYT COVID file: {dest.name}")
        dests.append(dest)
    return dests


def process_nyt_covid_df(
    raw_df: pl.DataFrame, state_name: str = DEFAULT_CONFIG.state_name
) -> Tuple[pl.DataFrame, Dict[str, int]]:
    """Mirror R/04_nyt_covid.R: drop Unknown, sample quarter-end cumulative, clamp negative diffs."""
    st = raw_df.filter(pl.col("state") == state_name)
    rows = []
    n_unknown = 0
    for r in st.iter_rows(named=True):
        fips = pad_fips5(r["fips"])
        county_str = str(r["county"] or "").strip().lower()
        if fips is None or county_str == "unknown":
            n_unknown += 1
            continue
        dt_str = str(r["date"])
        yr = int(dt_str[:4])
        mo = int(dt_str[5:7])
        qtr = ((mo - 1) // 3) + 1
        rows.append(
            {
                "fips": fips,
                "date": dt_str,
                "year": yr,
                "qtr": qtr,
                "cum_cases": float(r["cases"]) if r["cases"] is not None else None,
                "cum_deaths": float(r["deaths"]) if r["deaths"] is not None else None,
            }
        )

    if not rows:
        empty = pl.DataFrame(
            schema={
                "fips": pl.Utf8,
                "year": pl.Int64,
                "qtr": pl.Int64,
                "cum_cases": pl.Float64,
                "cum_deaths": pl.Float64,
                "new_cases": pl.Float64,
                "new_deaths": pl.Float64,
                "cases_clamped": pl.Boolean,
                "deaths_clamped": pl.Boolean,
                "in_nyt_raw": pl.Boolean,
            }
        )
        return empty, {"n_unknown_dropped": n_unknown, "n_clamped_cases": 0, "n_clamped_deaths": 0}

    qtr_end = (
        pl.DataFrame(rows)
        .sort(["fips", "year", "qtr", "date"], descending=[False, False, False, True])
        .unique(subset=["fips", "year", "qtr"], keep="first", maintain_order=True)
        .sort(["fips", "year", "qtr"])
    )

    out_rows = []
    prev_fips = None
    prev_c = 0.0
    prev_d = 0.0
    n_clamped_c = 0
    n_clamped_d = 0
    for r in qtr_end.iter_rows(named=True):
        if r["fips"] != prev_fips:
            prev_fips = r["fips"]
            prev_c = 0.0
            prev_d = 0.0
        cc = r["cum_cases"]
        cd = r["cum_deaths"]
        raw_nc = None if cc is None else (cc - prev_c)
        raw_nd = None if cd is None else (cd - prev_d)
        c_clamp = (raw_nc < 0) if raw_nc is not None else None
        d_clamp = (raw_nd < 0) if raw_nd is not None else None
        if c_clamp:
            n_clamped_c += 1
        if d_clamp:
            n_clamped_d += 1
        nc = None if raw_nc is None else max(raw_nc, 0.0)
        nd = None if raw_nd is None else max(raw_nd, 0.0)
        prev_c = cc if cc is not None else prev_c
        prev_d = cd if cd is not None else prev_d
        out_rows.append(
            {
                "fips": r["fips"],
                "year": int(r["year"]),
                "qtr": int(r["qtr"]),
                "cum_cases": cc,
                "cum_deaths": cd,
                "new_cases": nc,
                "new_deaths": nd,
                "cases_clamped": c_clamp,
                "deaths_clamped": d_clamp,
                "in_nyt_raw": True,
            }
        )

    log_msg(
        f"Processed NYT COVID ({state_name}): dropped {n_unknown} Unknown rows; "
        f"clamped {n_clamped_c} negative case & {n_clamped_d} negative death revisions."
    )
    return pl.DataFrame(out_rows, infer_schema_length=None), {
        "n_unknown_dropped": n_unknown,
        "n_clamped_cases": n_clamped_c,
        "n_clamped_deaths": n_clamped_d,
    }


def run_nyt_covid_pipeline(cfg: StudyConfig = DEFAULT_CONFIG) -> Tuple[pl.DataFrame, Dict[str, int]]:
    files = ensure_nyt_covid_raw(cfg.sub_raw("nyt_covid"))
    files_sql = ", ".join("'" + str(f).replace("'", "''") + "'" for f in files)
    st_sql = cfg.state_name.replace("'", "''")
    con = duckdb.connect()
    arrow_tbl = con.sql(
        f"""
        SELECT
            CAST(date AS VARCHAR) AS date,
            CAST(county AS VARCHAR) AS county,
            CAST(state AS VARCHAR) AS state,
            CAST(fips AS VARCHAR) AS fips,
            TRY_CAST(cases AS DOUBLE) AS cases,
            TRY_CAST(deaths AS DOUBLE) AS deaths
        FROM read_csv([{files_sql}], header=true, union_by_name=true, all_varchar=true)
        WHERE state = '{st_sql}'
        """
    ).to_arrow_table()
    con.close()
    raw_df = pl.from_arrow(arrow_tbl)
    return process_nyt_covid_df(raw_df, state_name=cfg.state_name)


# --- 2. Google COVID-19 Community Mobility (2020-2022) ------------------------


def ensure_google_mobility_raw(raw_mob_dir: Path) -> list[Path]:
    needed = [raw_mob_dir / fn for fn in MOBILITY_FILES]
    if all(p.exists() and p.stat().st_size > 1_000_000 for p in needed):
        log_msg("Using cached Google Mobility 2020, 2021 & 2022 US CSVs.")
        return needed

    zip_dest = raw_mob_dir / "Region_Mobility_Report_CSVs.zip"
    if not zip_dest.exists() or zip_dest.stat().st_size < 10_000_000:
        download_atomic(
            GOOGLE_MOBILITY_ZIP_URL,
            zip_dest,
            min_bytes=10_000_000,
            timeout_sec=600.0,
            expect_binary=True,
        )
    missing = [p.name for p in needed if not p.exists() or p.stat().st_size <= 1_000_000]
    log_msg(f"Extracting Google Mobility CSVs from archive: {', '.join(missing)}")
    with zipfile.ZipFile(zip_dest) as zf:
        for name in missing:
            zf.extract(name, path=raw_mob_dir)
    zip_dest.unlink(missing_ok=True)
    return needed


def process_google_mobility_df(
    raw_df: pl.DataFrame, state_name: str = DEFAULT_CONFIG.state_name
) -> pl.DataFrame:
    """Aggregate Google Mobility by county-quarter using safe_mean (never NaN, never zero-filled)."""
    buckets: Dict[Tuple[str, int, int], Dict[str, list[Any]]] = {}
    metric_map = {
        "mob_workplaces_pct": "workplaces_percent_change_from_baseline",
        "mob_retail_rec_pct": "retail_and_recreation_percent_change_from_baseline",
        "mob_grocery_pharm_pct": "grocery_and_pharmacy_percent_change_from_baseline",
        "mob_transit_pct": "transit_stations_percent_change_from_baseline",
        "mob_residential_pct": "residential_percent_change_from_baseline",
        "mob_parks_pct": "parks_percent_change_from_baseline",
    }
    for r in raw_df.iter_rows(named=True):
        if r["sub_region_1"] != state_name:
            continue
        fips = pad_fips5(r["census_fips_code"])
        if fips is None:
            continue
        dt_str = str(r["date"])
        yr = int(dt_str[:4])
        mo = int(dt_str[5:7])
        qtr = ((mo - 1) // 3) + 1
        key = (fips, yr, qtr)
        slot = buckets.setdefault(key, {k: [] for k in metric_map})
        for out_col, in_col in metric_map.items():
            val = r[in_col]
            if val is not None:
                slot[out_col].append(float(val))

    out_rows = []
    for (fips, yr, qtr), slot in sorted(buckets.items()):
        row: Dict[str, Any] = {"fips": fips, "year": yr, "qtr": qtr}
        for out_col in metric_map:
            row[out_col] = safe_mean(slot[out_col])
        row["mob_workplaces_days"] = len(
            [v for v in slot["mob_workplaces_pct"] if v is not None]
        )
        out_rows.append(row)

    if not out_rows:
        return pl.DataFrame(
            schema={
                "fips": pl.Utf8,
                "year": pl.Int64,
                "qtr": pl.Int64,
                **{k: pl.Float64 for k in metric_map},
                "mob_workplaces_days": pl.Int64,
            }
        )
    df = pl.DataFrame(out_rows, infer_schema_length=None)
    n_cty = df["fips"].n_unique()
    n_work = df.filter(pl.col("mob_workplaces_pct").is_not_null())["fips"].n_unique()
    log_msg(
        f"Processed Google Mobility ({state_name}): {df.height} county-quarters "
        f"covering {n_cty} unique counties (workplaces reported in {n_work} counties)."
    )
    return df


def run_google_mobility_pipeline(cfg: StudyConfig = DEFAULT_CONFIG) -> pl.DataFrame:
    files = ensure_google_mobility_raw(cfg.sub_raw("google_mobility"))
    files_sql = ", ".join("'" + str(f).replace("'", "''") + "'" for f in files)
    st_sql = cfg.state_name.replace("'", "''")
    con = duckdb.connect()
    arrow_tbl = con.sql(
        f"""
        SELECT
            CAST(sub_region_1 AS VARCHAR) AS sub_region_1,
            CAST(sub_region_2 AS VARCHAR) AS sub_region_2,
            CAST(census_fips_code AS VARCHAR) AS census_fips_code,
            CAST(date AS VARCHAR) AS date,
            TRY_CAST(retail_and_recreation_percent_change_from_baseline AS DOUBLE) AS retail_and_recreation_percent_change_from_baseline,
            TRY_CAST(grocery_and_pharmacy_percent_change_from_baseline AS DOUBLE) AS grocery_and_pharmacy_percent_change_from_baseline,
            TRY_CAST(parks_percent_change_from_baseline AS DOUBLE) AS parks_percent_change_from_baseline,
            TRY_CAST(transit_stations_percent_change_from_baseline AS DOUBLE) AS transit_stations_percent_change_from_baseline,
            TRY_CAST(workplaces_percent_change_from_baseline AS DOUBLE) AS workplaces_percent_change_from_baseline,
            TRY_CAST(residential_percent_change_from_baseline AS DOUBLE) AS residential_percent_change_from_baseline
        FROM read_csv([{files_sql}], header=true, all_varchar=true)
        WHERE sub_region_1 = '{st_sql}' AND census_fips_code IS NOT NULL AND trim(census_fips_code) <> ''
        """
    ).to_arrow_table()
    con.close()
    return process_google_mobility_df(pl.from_arrow(arrow_tbl), state_name=cfg.state_name)
