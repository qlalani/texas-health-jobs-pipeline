# Data Sources & Handling Rules

All raw datasets are excluded from version control and downloaded automatically into `data/raw/` when missing. No API keys are required.

| # | Source | Local Cache Path | Official Public Endpoint | Scope | Key Handling Rules |
|---|---|---|---|---|---|
| 1 | **SBA PPP Loan Records** | `data/raw/sba_ppp/` | `https://data.sba.gov/dataset/ppp-foia` | 13 national CSVs (~5.0 GB) | Deduplicates raw files; summarizes Texas loans by ZIP code and retains Sector `62` + comparison sectors (`54`, `72`, `44_45`, `23`), Phase-1 speed (`<= Apr 16, 2020`), Hospital District/Authority & 1099 flags, city-to-county weights, and leave-TX-out bank lender speed; strips all personal identifiers |
| 2 | **BLS QCEW** | `data/raw/bls_qcew/` | `https://data.bls.gov/cew/data/api/{year}/{qtr}/industry/{code}.csv` | 2017–2022 (24 qtrs / 72 mos), 19 codes | Retail Trade fetched as `"44_45"`; confidentiality `"N"` preserved as null; retains private (`5`), local govt (`3`), and state govt (`2`) ownership |
| 3 | **Census 2019 CBP** | `data/raw/cbp/` | `https://www2.census.gov/programs-surveys/cbp/datasets/2019/cbp19co.zip` | 2019 pre-pandemic establishment counts | Feasible statewide sector prior allocation of suppressed size bins to estimate `<500`-worker shares per county × sector |
| 4 | **FDIC SOD June 2019** | `data/raw/fdic/` | `https://api.fdic.gov/banks/sod` | 6,160 TX branches, 250 banked counties | Community-bank share (`< $10B`) + leave-TX-out Bartik bank Phase-1 speed shift-share |
| 5 | **HHS Provider Relief Fund** | `data/raw/hhs_prf/` | `https://taggs.hhs.gov/Content/Data/HHS_Provider_Relief_Fund.csv` | 32,500 TX payments (`$9.65B`) | Drops provider names immediately; maps cities to counties using empirical SBA city-county weights + Census 2020 Place fallback |
| 6 | **Census ACS 5-Year** | `data/raw/acs/` | `https://data.census.gov/api/access/data/table` | 2015–2019, 254 TX counties | 12-cell 65+ share, 4-band insured rate, `$10k`-scaled median income, negative missingness sentinels scrubbed to null |
| 7 | **Census FIPS, ZCTA & Places** | `data/raw/census/` & `tigris/` | `www2.census.gov` (`st48_tx_cou.txt`, ZCTA 2020, TIGER 2020 shapefiles) | 254 TX counties | Standardizes multi-word/compound TX names and emits 254-county GeoJSON (EPSG:4269) |
| 8 | **USDA ERS RUCC** | `data/raw/rucc/` | `https://www.ers.usda.gov/data-products/rural-urban-continuum-codes` | 2013 vintage, 254 TX counties | Metro (`1–3`) vs. non-metro/rural (`4–9`) indicator |
| 9 | **NYT County COVID-19** | `data/raw/nyt_covid/` | `https://raw.githubusercontent.com/nytimes/covid-19-data/master/` | 2020–2022 daily cumulative, Texas | Drops `Unknown` rows; quarter-end snapshots; negative revisions clamped to zero |
| 10 | **Google Community Mobility** | `data/raw/google_mobility/` | `https://www.gstatic.com/covid19/mobility/Region_Mobility_Report_CSVs.zip` | 2020–2022 US CSVs, Texas | Quarterly averages with explicit nulls for unreported rural counties (`202/254` reported) |

*Google Mobility attribution:* Google LLC, *Google COVID-19 Community Mobility Reports*, `https://www.google.com/covid19/mobility/`.
