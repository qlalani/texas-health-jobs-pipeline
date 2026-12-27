# Texas Health Care Jobs Pipeline

A Python pipeline that turns **10 public data sources** and **11.47 million loan records** into one tested dataset on Texas health care jobs.

| | |
| :--- | :--- |
| **Coverage** | All 254 Texas counties, 72 months (2017–2022), 17 industries |
| **Output** | 19 documented tables, with a schema, data dictionary and checksums |
| **Privacy** | Borrower and provider names and addresses are removed on the way in |
| **Tools** | Python, DuckDB, Polars, Parquet, pytest |

No single public file tracks small-business loans next to clinic jobs, hospital aid, local banks and COVID-19 conditions. This project builds one. The analysis lives in its own project, [texas-ppp-health-jobs](https://github.com/qlalani/texas-ppp-health-jobs), which reads only the finished tables.

The first version was written in R as part of the analysis. I rewrote it in Python as a separate, tested project. The rewrite exposed a bug that had left average wages blank in 3,032 rows.

![How the dataset was built](docs/figures/data_pipeline_architecture.png)

## The 10 sources

1. **SBA PPP Loan Records (2020–2021)** — `11.47M` U.S. loans deduplicated, stripped of borrower names/addresses, summarized to Texas ZIP codes and counties, and filtered to health care and comparison sectors (plus non-Texas lender Round 1 speed for banking-channel analysis).
2. **BLS QCEW Employment & Wages (2017–2022)** — `24` quarters and `72` monthly payrolls across `19` industry codes, preserving confidentiality masks cleanly and recovering `23` suppressed rural Texas counties via 2-digit `NAICS 62`.
3. **U.S. Census 2019 County Business Patterns** — `<500`-worker establishment and payroll shares by county and sector (separating large hospitals from small clinics and dental practices).
4. **FDIC Summary of Deposits (June 2019)** — `6,160` Texas bank branches across `250` banked counties, measuring local community-bank share and pre-pandemic lender-network exposure.
5. **HHS Provider Relief Fund** — `32,500` Texas relief grant records (`$9.65B`), with provider names dropped immediately and cities mapped to counties.
6. **U.S. Census ACS 5-Year (2015–2019)** — County population, median income, age 65+, poverty, and health insurance coverage.
7. **Census Geographic Crosswalks & Boundaries (2020)** — Texas county FIPS codes, ZCTA-to-county links, Census Places, and GeoJSON county boundaries.
8. **USDA Rural–Urban Continuum Codes (2013)** — Metro vs. non-metro classification.
9. **NYT County COVID-19 Data (2020–2022)** — Quarter-end cases and deaths per 1,000 residents, with negative administrative revisions clamped cleanly.
10. **Google COVID-19 Community Mobility Reports (2020–2022)** — Quarterly workplace and community visit shifts (`202/254` counties reported; gaps left blank rather than zero-filled).

## Quickstart

```bash
# Install dependencies into an isolated environment
uv sync

# Run full pipeline (checks data/raw/ first; downloads missing public files automatically)
uv run tx-ppp-pipeline run

# Reuse an existing local raw cache without re-downloading ~5.7 GB
uv run tx-ppp-pipeline run --raw-dir /path/to/data/raw

# Validate published Parquet contract, keys, bounds, and zero-PII checks
uv run tx-ppp-pipeline validate

# Run automated tests and lint checks
uv run pytest -v
uv run ruff check src tests
```

## Published Data Contract (`data/published/`)

- `tables/*.parquet` — 19 ZSTD-compressed Parquet tables (including `panel_full` `[6,096 × 171]`, `panel_monthly_hc` `[18,288 × 30]`, `panel_tiers_qtr` `[90,552 × 67]`, `panel_tiers_monthly` `[271,656 × 30]`, `county_table` `[254 × 111]`, and `tier_county_meta` `[4,318 × 48]`).
- `geo/tx_counties_2020_20m.geojson` — 254 Texas county boundaries (NAD83 / EPSG:4269).
- `manifest.json` — Contract version (`2.0.0`), row/column counts, file checksums, factor reference levels, and audit metrics.
- `schema.json` & [`docs/DATA_DICTIONARY.md`](docs/DATA_DICTIONARY.md) — Machine- and human-readable column reference.

## Documentation

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — Pipeline layers, join keys, and privacy/quality gates.
- [`docs/DATA_SOURCES.md`](docs/DATA_SOURCES.md) — All 10 official public endpoints and handling rules.
- [`docs/DATA_DICTIONARY.md`](docs/DATA_DICTIONARY.md) — Auto-generated schema for every published table.
