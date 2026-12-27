"""Centralized geographic, temporal, and NAICS configuration for the Texas & DFW pipeline.

Single source of truth mirroring the study scope (2017Q1-2022Q4, 24 quarters / 72 months),
3-tier Health Care & Social Assistance taxonomy, non-health-care comparison sectors,
public-hospital naming rules, and the OMB 2020 Dallas-Fort Worth-Arlington CBSA (19100).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Tuple

from pydantic import BaseModel, ConfigDict, Field


def repo_root() -> Path:
    """Resolve the repository root relative to this source file (or current working dir)."""
    candidate = Path(__file__).resolve().parents[2]
    if (candidate / "pyproject.toml").exists():
        return candidate
    return Path.cwd()


class StudyConfig(BaseModel):
    """Immutable configuration controlling state scope, calendar grid, and file paths."""

    model_config = ConfigDict(frozen=True)

    # Target state identity
    state_abbr: str = "TX"
    state_name: str = "Texas"
    state_fips: str = "48"
    state_fips_excl: Tuple[str, ...] = ("48000", "48999")
    expected_n_counties: int = 254

    # Expanded pre/post study window (2017Q1-2022Q4 / Jan 2017-Dec 2022)
    years_full: Tuple[int, ...] = (2017, 2018, 2019, 2020, 2021, 2022)
    n_quarters: int = 24
    expected_n_panel_full: int = 254 * 24
    n_months: int = 72
    expected_n_panel_monthly: int = 254 * 72

    # BLS QCEW fetch codes (Retail Trade is published as "44_45", not "44-45")
    qcew_fetch_codes: Tuple[str, ...] = (
        "10",
        "62",
        "621",
        "622",
        "623",
        "624",
        "6211",
        "6212",
        "6213",
        "6214",
        "6216",
        "6241",
        "6242",
        "6243",
        "6244",
        "54",
        "72",
        "44_45",
        "23",
    )

    # Harmonized 17-sector codes carried across SBA, QCEW, CBP, and DDD panels
    all_sector_codes: Tuple[str, ...] = (
        "HC_621_623",
        "62",
        "621",
        "622",
        "623",
        "624",
        "6211",
        "6212",
        "6213",
        "6214",
        "6216",
        "SOCWORK_6241_6243",
        "6244",
        "54",
        "72",
        "44_45",
        "23",
    )

    hc_tier_codes: Tuple[str, ...] = (
        "HC_621_623",
        "62",
        "621",
        "622",
        "623",
        "624",
        "6211",
        "6212",
        "6213",
        "6214",
        "6216",
        "SOCWORK_6241_6243",
        "6244",
    )

    non_hc_ddd_codes: Tuple[str, ...] = ("54", "72", "44_45", "23")
    non_hc_nolock_codes: Tuple[str, ...] = ("54", "44_45", "23")

    sector_labels: Dict[str, str] = Field(
        default_factory=lambda: {
            "HC_621_623": "Core Medical (621-623)",
            "62": "All Health & Social (NAICS 62)",
            "621": "Ambulatory Care (621)",
            "622": "Hospitals (622)",
            "623": "Nursing & Residential (623)",
            "624": "Social Assistance (624)",
            "6211": "Physicians (6211)",
            "6212": "Dentists (6212)",
            "6213": "Mental & Other Pract. (6213)",
            "6214": "Outpatient / FQHCs (6214)",
            "6216": "Home Health (6216)",
            "SOCWORK_6241_6243": "Social Work & Relief (6241-43)",
            "6244": "Child Day Care (6244)",
            "54": "Prof. & Tech. Services (54)",
            "72": "Accommodation & Food (72)",
            "44_45": "Retail Trade (44-45)",
            "23": "Construction (23)",
        }
    )

    # Official reference endpoints & filenames
    fips_url: str = "https://www2.census.gov/geo/docs/reference/codes/files/st48_tx_cou.txt"
    fips_filename: str = "st48_tx_cou.txt"
    sentinel_counties: Tuple[str, ...] = ("Dallas", "Tarrant", "DeWitt", "Jeff Davis")
    acs_geo: str = "040XX00US48$0500000"
    acs_prefix: str = "tx"
    county_shp_zip: str = "cb_2020_us_county_20m.zip"
    county_shp_url: str = (
        "https://www2.census.gov/geo/tiger/GENZ2020/shp/cb_2020_us_county_20m.zip"
    )
    place_shp_zip: str = "cb_2020_48_place_500k.zip"
    place_shp_url: str = (
        "https://www2.census.gov/geo/tiger/GENZ2020/shp/cb_2020_48_place_500k.zip"
    )

    # Public hospital charter matching rule (applied before dropping BorrowerName)
    public_hosp_regex: str = r"hospital district|hospital authority"

    # Dallas-Fort Worth Metroplex spotlight (OMB 2020 CBSA 19100 - 11 counties)
    dfw_cbsa_code: str = "19100"
    dfw_label: str = "Dallas-Fort Worth Metroplex"
    dfw_short: str = "DFW Metroplex"
    dfw_fips: Tuple[str, ...] = (
        "48085",  # Collin
        "48113",  # Dallas
        "48121",  # Denton
        "48139",  # Ellis
        "48231",  # Hunt
        "48251",  # Johnson
        "48257",  # Kaufman
        "48367",  # Parker
        "48397",  # Rockwall
        "48439",  # Tarrant
        "48497",  # Wise
    )
    dfw_key_labels: Tuple[str, ...] = ("Dallas", "Tarrant", "Collin", "Denton")

    # Configurable I/O directories
    raw_dir: Path = Field(
        default_factory=lambda: Path(os.environ.get("PPP_RAW_DATA_DIR", repo_root() / "data" / "raw"))
    )
    published_dir: Path = Field(
        default_factory=lambda: Path(
            os.environ.get("PPP_PUBLISHED_DIR", repo_root() / "data" / "published")
        )
    )
    schema_version: str = "2.0.0"

    def sub_raw(self, name: str) -> Path:
        p = self.raw_dir / name
        p.mkdir(parents=True, exist_ok=True)
        return p


DEFAULT_CONFIG = StudyConfig()
