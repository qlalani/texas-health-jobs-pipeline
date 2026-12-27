"""Offline fixture tests for SBA, BLS QCEW, CBP, HHS PRF, ACS, NYT, and Google Mobility."""

from pathlib import Path

import polars as pl

from tx_ppp_pipeline.ingest.bls_qcew import process_bls_qcew
from tx_ppp_pipeline.ingest.institutional import aggregate_hhs_prf_rows, parse_cbp_2019_rows
from tx_ppp_pipeline.ingest.pandemic import process_google_mobility_df, process_nyt_covid_df
from tx_ppp_pipeline.ingest.reference import parse_acs_2019_rows
from tx_ppp_pipeline.ingest.sba_ppp import dedup_sba_input_files, process_sba_ppp_files
from tx_ppp_pipeline.utils import assert_no_pii


def test_sba_dedup_drops_identical_copy(tmp_path: Path) -> None:
    f1 = tmp_path / "public_150k_plus_240930.csv"
    f2 = tmp_path / "public_150k_plus_240930 copy.csv"
    content = "CurrentApprovalAmount,ProjectState,NAICSCode\n200000,TX,621111\n"
    f1.write_text(content, encoding="utf-8")
    f2.write_text(content, encoding="utf-8")
    unique_files, _ = dedup_sba_input_files(tmp_path)
    assert [p.name for p in unique_files] == ["public_150k_plus_240930.csv"]


def test_sba_stream_latin1_zip_fallback_ic_ha_and_pii_strip(tmp_path: Path) -> None:
    fp = tmp_path / "synthetic.csv"
    payload = (
        b"CurrentApprovalAmount,DateApproved,ProjectState,ProjectCountyName,ProjectZip,NAICSCode,BusinessType,BorrowerName\n"
        b"100000,04/15/2020,TX,DE WITT,77954,621111,Sole Proprietorship,Clinic \xbf One\n"
        b"250000,05/01/2020,TX,,75235,622110,Non-Profit Organization,Dallas County Hospital District\n"
        b"150000,06/01/2020,TX,MC LENNAN,76701,622110,Non-Profit Organization,Hospital Authority of Waco\n"
        b"50000,04/20/2020,GA,FULTON,30303,236115,Corporation,Builder Co\n"
        b"80000,02/01/2021,TX,JEFF DAVIS,79734,623110,Independent Contractors,IC Care\n"
    )
    fp.write_bytes(payload)
    tx_fips = pl.DataFrame(
        {
            "fips": ["48123", "48113", "48309", "48243"],
            "county_name": ["DeWitt", "Dallas", "McLennan", "Jeff Davis"],
            "county_name_upper": ["DEWITT", "DALLAS", "MCLENNAN", "JEFF DAVIS"],
        }
    )
    zcta = pl.DataFrame(
        {"zip5": ["77954", "75235", "76701", "79734"], "fips": ["48123", "48113", "48309", "48243"]}
    )
    res = process_sba_ppp_files([fp], tx_fips, zcta)
    assert assert_no_pii(res["county_summary"])
    assert assert_no_pii(res["tier_county_summary"])
    sa = res["audit_stats"]
    assert sa["total_national_rows"] == 5.0
    assert sa["state_hc_loans_2020"] == 3
    assert sa["state_hc_dollars_2020"] == 500000.0
    assert sa["n_zip_fallback"] == 1
    assert sa["ha_loans_naics622"] == 2


def test_bls_qcew_suppression_semantics(tmp_path: Path) -> None:
    fp = tmp_path / "test_qcew.csv"
    fp.write_text(
        "\n".join(
            [
                "area_fips,own_code,industry_code,agglvl_code,year,qtr,disclosure_code,month1_emplvl,month2_emplvl,month3_emplvl,total_qtrly_wages,avg_wkly_wage,qtrly_estabs",
                "48113,5,621,75,2019,1,,10,12,14,120000,769,3",
                "48113,5,622,75,2019,1,N,0,0,0,0,0,1",
                "48113,5,621,75,2019,2,,10,10,10,100000,769,3",
                "48113,5,622,75,2019,2,,-,0,-,0,0,0",
                "48113,5,621,75,2019,4,N,0,0,0,0,0,1",
                "48113,5,623,75,2019,4,,-,0,-,0,0,0",
                "48113,3,622,75,2019,1,,50,50,50,500000,769,1",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    res = process_bls_qcew([fp])
    hc = res["county_qtr_hc"]
    q1 = hc.filter((pl.col("fips") == "48113") & (pl.col("year") == 2019) & (pl.col("qtr") == 1)).to_dicts()[0]
    q2 = hc.filter((pl.col("fips") == "48113") & (pl.col("year") == 2019) & (pl.col("qtr") == 2)).to_dicts()[0]
    q4 = hc.filter((pl.col("fips") == "48113") & (pl.col("year") == 2019) & (pl.col("qtr") == 4)).to_dicts()[0]
    assert q1["qtrly_emp"] == 12.0
    assert q1["local_govt_naics622_present"] is True
    assert q2["n_subsectors_suppressed"] == 0
    assert q4["qtrly_emp"] is None
    assert q1["flipper_2019_2020"] is True
    assert res["county_month_tiers"].height >= 3


def test_cbp_2019_suppressed_bins_under_500() -> None:
    rows = [
        {
            "fipstate": "48",
            "fipscty": "113",
            "naics": "6212//",
            "emp": "65",
            "est": "10",
            "n<5": "5",
            "n5_9": "3",
            "n10_19": "N",
            "n20_49": "N",
            "n50_99": "0",
            "n100_249": "0",
            "n250_499": "0",
            "n500_999": "0",
            "n1000": "0",
        }
    ]
    out = parse_cbp_2019_rows(rows)
    assert out.height == 1
    assert out["cbp_emp_lt500_share"][0] > 0.99


def test_hhs_prf_strips_provider_name_and_weights_cities() -> None:
    prf = [
        {"Provider Name": "Dr A", "State": "TX", "City": "Dallas", "Payment": "$1,000"},
        {"Provider Name": "Clinic B", "State": "TX", "City": "Smallville", "Payment": "$500"},
    ]
    tx_fips = pl.DataFrame({"fips": ["48113", "48439", "48085"]})
    sba_city = pl.DataFrame(
        {"city_clean": ["DALLAS", "DALLAS"], "fips": ["48113", "48085"], "city_county_weight": [0.8, 0.2]}
    )
    pl_lkp = pl.DataFrame({"city_clean": ["SMALLVILLE"], "fips_place": ["48439"]})
    res = aggregate_hhs_prf_rows(prf, tx_fips, sba_city, pl_lkp)
    cp = res["county_prf"]
    assert assert_no_pii(cp)
    assert cp.filter(pl.col("fips") == "48113")["prf_total_dollars"][0] == 800.0
    assert cp.filter(pl.col("fips") == "48085")["prf_total_dollars"][0] == 200.0
    assert cp.filter(pl.col("fips") == "48439")["prf_total_dollars"][0] == 500.0
    assert res["audit"]["match_pct"] == 100.0


def test_acs_nyt_and_google_mobility_fixtures() -> None:
    acs_rows = [
        {
            "state": "48", "county": "113",
            "B01003_001E": "1000", "B19013_001E": "50000", "B19083_001E": "0.45",
            "B17001_001E": "1000", "B17001_002E": "150",
            "B15003_001E": "500", "B15003_022E": "50", "B15003_023E": "30", "B15003_024E": "10", "B15003_025E": "10",
            "B01001_001E": "1000", "B01001_020E": "10", "B01001_021E": "10", "B01001_022E": "10",
            "B01001_023E": "10", "B01001_024E": "10", "B01001_025E": "20", "B01001_044E": "10",
            "B01001_045E": "10", "B01001_046E": "10", "B01001_047E": "10", "B01001_048E": "10", "B01001_049E": "30",
            "B27010_001E": "1000", "B27010_017E": "25", "B27010_033E": "50", "B27010_050E": "50", "B27010_066E": "15",
        },
        {
            "state": "48", "county": "301",
            "B01003_001E": "100", "B19013_001E": "-666666666", "B19083_001E": "-666666666",
            "B17001_001E": "100", "B17001_002E": "10",
            "B15003_001E": "50", "B15003_022E": "5", "B15003_023E": "3", "B15003_024E": "1", "B15003_025E": "1",
            "B01001_001E": "100", "B01001_020E": "1", "B01001_021E": "1", "B01001_022E": "1",
            "B01001_023E": "1", "B01001_024E": "1", "B01001_025E": "2", "B01001_044E": "1",
            "B01001_045E": "1", "B01001_046E": "1", "B01001_047E": "1", "B01001_048E": "1", "B01001_049E": "3",
            "B27010_001E": "100", "B27010_017E": "2", "B27010_033E": "5", "B27010_050E": "5", "B27010_066E": "1",
        },
    ]
    acs = parse_acs_2019_rows(acs_rows)
    assert abs(acs.filter(pl.col("fips") == "48113")["elderly_rate_2019"][0] - 0.15) < 1e-12
    assert abs(acs.filter(pl.col("fips") == "48113")["insured_rate_2019"][0] - 0.86) < 1e-12
    assert acs.filter(pl.col("fips") == "48301")["median_income_2019"][0] is None

    nyt_raw = pl.DataFrame(
        {
            "date": ["2020-03-15", "2020-03-31", "2020-06-30", "2020-06-30"],
            "county": ["Dallas", "Dallas", "Dallas", "Unknown"],
            "state": ["Texas", "Texas", "Texas", "Texas"],
            "fips": ["48113", "48113", "48113", None],
            "cases": [10.0, 50.0, 48.0, 99.0],
            "deaths": [0.0, 2.0, 5.0, 1.0],
        }
    )
    nyt_out, nyt_aud = process_nyt_covid_df(nyt_raw)
    assert nyt_aud["n_unknown_dropped"] == 1
    assert nyt_out.filter(pl.col("qtr") == 2)["new_cases"][0] == 0.0

    mob_raw = pl.DataFrame(
        {
            "sub_region_1": ["Texas"],
            "sub_region_2": ["Loving County"],
            "census_fips_code": ["48301"],
            "date": ["2020-04-15"],
            "retail_and_recreation_percent_change_from_baseline": [None],
            "grocery_and_pharmacy_percent_change_from_baseline": [None],
            "parks_percent_change_from_baseline": [None],
            "transit_stations_percent_change_from_baseline": [None],
            "workplaces_percent_change_from_baseline": [None],
            "residential_percent_change_from_baseline": [None],
        },
        schema_overrides={
            "retail_and_recreation_percent_change_from_baseline": pl.Float64,
            "grocery_and_pharmacy_percent_change_from_baseline": pl.Float64,
            "parks_percent_change_from_baseline": pl.Float64,
            "transit_stations_percent_change_from_baseline": pl.Float64,
            "workplaces_percent_change_from_baseline": pl.Float64,
            "residential_percent_change_from_baseline": pl.Float64,
        },
    )
    mob_out = process_google_mobility_df(mob_raw)
    assert mob_out["mob_workplaces_pct"][0] is None
