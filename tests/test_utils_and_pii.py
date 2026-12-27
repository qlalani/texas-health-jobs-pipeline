"""Offline unit tests for config, normalization, math helpers, and PII guards."""

import math

import polars as pl
import pytest

from tx_ppp_pipeline.config import DEFAULT_CONFIG
from tx_ppp_pipeline.utils import (
    assert_no_pii,
    dplyr_ntile,
    normalize_bank_name,
    normalize_city_name,
    normalize_county_name,
    pad_fips5,
    safe_mean,
    winsorize_r_type7,
)


def test_safe_mean_avoids_nan() -> None:
    assert safe_mean([None, math.nan]) is None
    assert safe_mean([10.0, None, 20.0]) == 15.0


def test_text_normalizations_match_texas_rules() -> None:
    assert normalize_county_name("De Witt County") == "DEWITT"
    assert normalize_county_name("Mc Lennan County") == "MCLENNAN"
    assert normalize_county_name("Jeff Davis County") == "JEFF DAVIS"
    assert normalize_city_name("Ft. Worth") == "FORT WORTH"
    assert normalize_bank_name("JPMorgan Chase Bank, National Association") == "JPMORGAN CHASE"
    assert normalize_bank_name("Frost Bank") == "FROST"
    assert pad_fips5("48113.0") == "48113"
    assert pad_fips5("001") == "00001"
    assert pad_fips5("bad") is None


def test_dplyr_ntile_and_winsorize_r_type7() -> None:
    assert dplyr_ntile([10, 10, 20, 30, 40, 50], 3) == [1, 1, 2, 2, 3, 3]
    assert dplyr_ntile([10, None, 20, 30], 2) == [1, None, 1, 2]
    w = winsorize_r_type7([0.0, 10.0, 20.0, 30.0, 100.0], probs=(0.25, 0.75))
    assert w[0] == 10.0
    assert w[-1] == 30.0


def test_study_config_phase2_invariants() -> None:
    assert DEFAULT_CONFIG.state_abbr == "TX"
    assert DEFAULT_CONFIG.state_fips == "48"
    assert DEFAULT_CONFIG.expected_n_counties == 254
    assert DEFAULT_CONFIG.expected_n_panel_full == 6096
    assert DEFAULT_CONFIG.expected_n_panel_monthly == 18288
    assert len(DEFAULT_CONFIG.dfw_fips) == 11
    assert "44_45" in DEFAULT_CONFIG.qcew_fetch_codes


def test_assert_no_pii_blocks_forbidden_columns() -> None:
    with pytest.raises(ValueError, match="PII guard triggered"):
        assert_no_pii(pl.DataFrame({"fips": ["48113"], "borrower_name": ["Acme"]}), "test")
    with pytest.raises(ValueError, match="PII guard triggered"):
        assert_no_pii(pl.DataFrame({"fips": ["48113"], "provider_name": ["Dr. X"]}), "test")
    assert assert_no_pii(pl.DataFrame({"fips": ["48113"], "ppp_total_2020": [50000.0]}), "test")
