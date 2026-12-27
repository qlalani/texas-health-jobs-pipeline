"""Publish versioned Parquet tables, GeoJSON boundaries, manifest.json, schema.json, and DATA_DICTIONARY.md."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Dict

import polars as pl

from tx_ppp_pipeline.config import StudyConfig, repo_root
from tx_ppp_pipeline.quality.validators import PRIMARY_KEYS
from tx_ppp_pipeline.utils import log_msg, sha256_file

FACTOR_LEVELS_SPEC: Dict[str, list[str]] = {
    "ppp_tercile": ["Mid", "Low", "High"],
    "elig_tercile": ["Mid", "Low", "High"],
    "ppp_tercile_ex_ic": ["Mid", "Low", "High"],
    "ppp_tercile_ex_ha": ["Mid", "Low", "High"],
    "sub_tercile": ["Mid", "Low", "High"],
    "ppp_tercile_ordered": ["Low", "Mid", "High"],
    "elig_tercile_ordered": ["Low", "Mid", "High"],
}


def publish_contract(
    tables: Dict[str, pl.DataFrame],
    geojson: Dict[str, Any],
    sba_audit: Dict[str, Any],
    fdic_audit: Dict[str, Any],
    prf_audit: Dict[str, Any],
    nyt_audit: Dict[str, int],
    qa_stats: Dict[str, Any],
    cfg: StudyConfig,
) -> Dict[str, Any]:
    """Write all 18 ZSTD Parquet tables, GeoJSON, manifest, schema, and Markdown data dictionary."""
    pub = cfg.published_dir
    tbl_dir = pub / "tables"
    geo_dir = pub / "geo"
    tbl_dir.mkdir(parents=True, exist_ok=True)
    geo_dir.mkdir(parents=True, exist_ok=True)

    table_meta: Dict[str, Any] = {}
    schema_obj: Dict[str, Any] = {}

    for name in sorted(tables.keys()):
        df = tables[name]
        rel = f"tables/{name}.parquet"
        fp = pub / rel
        df.write_parquet(fp, compression="zstd", compression_level=6)
        cols_info = [{"name": c, "dtype": str(dt)} for c, dt in df.schema.items()]
        table_meta[name] = {
            "path": rel,
            "rows": int(df.height),
            "cols": int(df.width),
            "bytes": int(fp.stat().st_size),
            "checksum": sha256_file(fp),
            "primary_key": PRIMARY_KEYS.get(name, []),
        }
        schema_obj[name] = {
            "rows": int(df.height),
            "cols": int(df.width),
            "primary_key": PRIMARY_KEYS.get(name, []),
            "columns": cols_info,
        }

    geo_rel = "geo/tx_counties_2020_20m.geojson"
    geo_fp = pub / geo_rel
    geo_fp.write_text(json.dumps(geojson), encoding="utf-8")

    # Strip nested row lists before embedding compact audit metadata where helpful
    manifest: Dict[str, Any] = {
        "schema_version": cfg.schema_version,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "state_abbr": cfg.state_abbr,
        "state_name": cfg.state_name,
        "state_fips": cfg.state_fips,
        "dfw_cbsa_code": cfg.dfw_cbsa_code,
        "dfw_fips": list(cfg.dfw_fips),
        "years_full": list(cfg.years_full),
        "all_sector_codes": list(cfg.all_sector_codes),
        "factor_levels": FACTOR_LEVELS_SPEC,
        "geo": {
            "path": geo_rel,
            "features": len(geojson["features"]),
            "crs": "EPSG:4269",
            "bytes": int(geo_fp.stat().st_size),
            "checksum": sha256_file(geo_fp),
        },
        "tables": table_meta,
        "sba_audit": sba_audit,
        "fdic_audit": fdic_audit,
        "prf_audit": prf_audit,
        "nyt_audit": nyt_audit,
        "qa_stats": qa_stats,
    }

    (pub / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (pub / "schema.json").write_text(json.dumps(schema_obj, indent=2), encoding="utf-8")

    # Auto-generate human-readable docs/DATA_DICTIONARY.md
    dict_path = repo_root() / "docs" / "DATA_DICTIONARY.md"
    dict_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Published Data Dictionary",
        "",
        f"*Contract version `{cfg.schema_version}` · Generated `{manifest['generated_utc']}` · {len(table_meta)} Parquet tables + Texas 2020 county GeoJSON · Zero personal data.*",
        "",
        "## Table Inventory",
        "",
        "| Table | Rows | Cols | Primary Key | Size (KB) |",
        "|---|---:|---:|---|---:|",
    ]
    for name, info in table_meta.items():
        pk = ", ".join(f"`{k}`" for k in info["primary_key"]) if info["primary_key"] else "—"
        lines.append(
            f"| `{name}` | {info['rows']:,} | {info['cols']} | {pk} | {info['bytes'] / 1024:.1f} |"
        )
    lines.extend(["", "## Reference Levels for Categorical Columns", ""])
    lines.append("Downstream modeling scripts restore these exact factor orderings (reference level first):")
    lines.append("")
    for col, lvls in FACTOR_LEVELS_SPEC.items():
        lines.append(f"- `{col}`: `[{', '.join(repr(x) for x in lvls)}]`")

    for name, info in schema_obj.items():
        lines.extend(["", f"## `{name}` ({info['rows']:,} × {info['cols']})", ""])
        lines.append("| Column | Arrow / Polars Type |")
        lines.append("|---|---|")
        for c in info["columns"]:
            lines.append(f"| `{c['name']}` | `{c['dtype']}` |")

    dict_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    total_mb = sum(v["bytes"] for v in table_meta.values()) / 1e6
    log_msg(f"Published {len(table_meta)} Parquet tables ({total_mb:.2f} MB) + GeoJSON + manifest to {pub}")
    return manifest
