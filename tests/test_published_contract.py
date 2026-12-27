"""Integration tests validating the published Parquet data contract and architecture diagram."""

import pytest

from tx_ppp_pipeline.config import repo_root
from tx_ppp_pipeline.quality.validators import validate_published_dir


@pytest.mark.integration
def test_published_parquet_contract_valid() -> None:
    pub_dir = repo_root() / "data" / "published"
    if not (pub_dir / "manifest.json").exists():
        pytest.skip("data/published/manifest.json not yet built")
    manifest = validate_published_dir(pub_dir)
    assert manifest["schema_version"] == "2.0.0"
    assert len(manifest["tables"]) == 19
    assert manifest["tables"]["panel_full"]["rows"] == 6096
    assert manifest["tables"]["panel_monthly_hc"]["rows"] == 18288
    assert manifest["tables"]["county_table"]["rows"] == 254
    assert manifest["tables"]["dfw_county_table"]["rows"] == 11
    assert manifest["sba_audit"]["state_hc_loans_2020"] == 38820
    assert manifest["fdic_audit"]["n_branches"] > 5000
    assert manifest["prf_audit"]["match_pct"] > 90.0


@pytest.mark.integration
def test_architecture_diagram_and_dictionary_exist() -> None:
    root = repo_root()
    png = root / "docs" / "figures" / "data_pipeline_architecture.png"
    dd = root / "docs" / "DATA_DICTIONARY.md"
    if not png.exists():
        pytest.skip("Architecture diagram not yet built")
    assert png.stat().st_size > 100_000
    assert dd.exists()
    assert dd.stat().st_size > 1000
