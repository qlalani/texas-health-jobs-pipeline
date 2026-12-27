# Raw Data Directory

Large raw public source files stay out of version control and out of cloud-synced folders.
When you run `tx-ppp-pipeline run`, the pipeline checks this folder first and automatically
downloads any missing file from its official public endpoint (no API keys required):

- `sba_ppp/` — SBA PPP loan-level CSVs (13 files, ~5.0 GB total)
- `bls_qcew/` — BLS QCEW quarterly CSVs (2017–2022, 19 industry codes = 456 files)
- `cbp/` — U.S. Census 2019 County Business Patterns (`cbp19co.zip`)
- `fdic/` — FDIC Summary of Deposits June 2019 (`fdic_sod_2019_tx.json`)
- `hhs_prf/` — HHS Provider Relief Fund (`HHS_Provider_Relief_Fund.csv` or TX JSON fallback)
- `acs/` — U.S. Census ACS 5-Year 2019 county JSON files
- `census/` — Texas FIPS list, Census 2020 ZCTA-to-county crosswalk, and 2020 TX Places shapefile
- `tigris/` — Census 2020 20m county boundary shapefile (`cb_2020_us_county_20m.zip`)
- `rucc/` — USDA ERS 2013 Rural-Urban Continuum Codes
- `nyt_covid/` — NYT County COVID-19 daily CSVs (2020–2022)
- `google_mobility/` — Google COVID-19 Community Mobility US CSVs (2020–2022)
- `hud/` — Optional local HUD `ZIP_COUNTY_062020.xlsx` crosswalk (falls back to Census 2020 ZCTA if absent)

## Reusing an Existing Local Cache

To avoid downloading ~5.7 GB twice, pass `--raw-dir` or set `PPP_RAW_DATA_DIR`:

```bash
PPP_RAW_DATA_DIR=/path/to/existing/data/raw uv run tx-ppp-pipeline run
```
