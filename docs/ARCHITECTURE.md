# Pipeline Architecture

`texas-health-jobs-pipeline` separates **data engineering** from downstream statistical modeling so the reusable analytical panel can be validated, versioned, and consumed independently.

## Data Flow

1. **Raw Ingestion (`src/tx_ppp_pipeline/ingest/`)**
   - Checks `data/raw/<source>/` (or `PPP_RAW_DATA_DIR`) first; downloads missing public files atomically via `.part` temp files.
   - **DuckDB** streams the 13 national SBA PPP CSVs (`11.47M` loans) and reads all 456 BLS QCEW quarterly files (`2017–2022`, `19` industry codes) with low memory footprint.
   - Deduplicates raw download files by content so accidental copies never inflate totals.
   - Strips borrower names, addresses, loan numbers, and HHS provider names immediately upon ingestion.
2. **Harmonization & Panel Assembly (`src/tx_ppp_pipeline/transform/build_panels.py`)**
   - Standardizes county spellings (`DeWitt`, `McLennan`, `Jeff Davis`), 5-character FIPS codes, and city-to-county links across all 10 sources.
   - Preserves BLS confidentiality masks (`"N"`) as explicit nulls rather than zeros, and recovers `23` suppressed rural Texas counties via 2-digit `NAICS 62`.
   - Computes `<500`-worker eligible payroll shares (Census CBP 2019), pre-pandemic community-bank deposit shares & leave-Texas-out Round 1 lender speed (FDIC June 2019), and `1% / 99%` winsorized payroll-week doses.
   - Assembles balanced quarterly (`254 × 24 = 6,096`), monthly (`254 × 72 = 18,288`), and 17-industry comparison panels (`271,656` monthly rows).
3. **Quality & Privacy Gates (`src/tx_ppp_pipeline/quality/`)**
   - Verifies exact row counts, primary key uniqueness, valid 5-character Texas FIPS codes, absence of IEEE `NaN`/`Inf` values, `[0, 1]` demographic rate bounds, `>= 90%` HHS grant county match rate, and zero forbidden identifier columns.
   - `parity-check` cross-checks every published table and audit metric against the reference R pipeline (`max_abs_diff < 1e-8`). During cross-validation, this check caught a real column-shadowing bug in legacy R `dplyr::summarise()` that had turned `avg_wkly_wage` into `NA` on 3,032 county-quarter rows whenever a subsector was suppressed — Python preserves the mathematically correct `(total_qtrly_wages / qtrly_emp) / 13`.
4. **Published Data Contract (`data/published/`)**
   - Writes 19 ZSTD-compressed Parquet tables, a 254-county NAD83 GeoJSON file, `manifest.json` (with version, checksums, and explicit factor reference levels), `schema.json`, and `docs/DATA_DICTIONARY.md`.
