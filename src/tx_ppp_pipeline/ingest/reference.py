"""Reference & demographic ingestion: TX FIPS, ZCTA/HUD crosswalk, USDA RUCC 2013, ACS 2019, and TIGER 2020 shapes."""

from __future__ import annotations

import csv
import json
import os
import re
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx
import polars as pl
import shapefile
from bs4 import BeautifulSoup
from shapely.geometry import mapping, shape
from shapely.strtree import STRtree

from tx_ppp_pipeline.config import DEFAULT_CONFIG, StudyConfig
from tx_ppp_pipeline.utils import (
    download_atomic,
    log_msg,
    normalize_city_name,
    normalize_county_name,
    pad_fips5,
)

CENSUS_ZCTA_URL = "https://www2.census.gov/geo/docs/maps-data/data/rel2020/zcta520/tab20_zcta520_county20_natl.txt"
USDA_RUCC_PAGE = "https://www.ers.usda.gov/data-products/rural-urban-continuum-codes"
USDA_RUCC_2013_FALLBACK = (
    "https://www.ers.usda.gov/media/5769/2013-rural-urban-continuum-codes.xls"
)
ACS_2019_API_BASE = "https://api.census.gov/data/2019/acs/acs5"
ACS_TABLE_API_BASE = "https://data.census.gov/api/access/data/table"

ACS_2019_VARS: Tuple[str, ...] = (
    "NAME",
    "B01003_001E",
    "B19013_001E",
    "B19083_001E",
    "B17001_001E",
    "B17001_002E",
    "B15003_001E",
    "B15003_022E",
    "B15003_023E",
    "B15003_024E",
    "B15003_025E",
    "B01001_001E",
    "B01001_020E",
    "B01001_021E",
    "B01001_022E",
    "B01001_023E",
    "B01001_024E",
    "B01001_025E",
    "B01001_044E",
    "B01001_045E",
    "B01001_046E",
    "B01001_047E",
    "B01001_048E",
    "B01001_049E",
    "B27010_001E",
    "B27010_017E",
    "B27010_033E",
    "B27010_050E",
    "B27010_066E",
)


# --- 1. State County FIPS (254 Texas Counties) --------------------------------


def ensure_state_fips_raw(raw_census_dir: Path, cfg: StudyConfig = DEFAULT_CONFIG) -> Path:
    dest = raw_census_dir / cfg.fips_filename
    if not dest.exists() or dest.stat().st_size < 1000:
        download_atomic(cfg.fips_url, dest, min_bytes=1000)
    else:
        log_msg(f"Using cached FIPS file: {dest.name}")
    return dest


def load_state_fips(cfg: StudyConfig = DEFAULT_CONFIG) -> pl.DataFrame:
    fp = ensure_state_fips_raw(cfg.sub_raw("census"), cfg=cfg)
    rows: List[Dict[str, str]] = []
    with fp.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.reader(fh)
        for rec in reader:
            if len(rec) < 4:
                continue
            state_fp, county_fp, county_name_raw = rec[1], rec[2], rec[3]
            fips = f"{int(state_fp):02d}{int(county_fp):03d}"
            cname = re.sub(r"\s+County\s*$", "", county_name_raw).strip()
            rows.append(
                {
                    "fips": fips,
                    "county_name": cname,
                    "county_name_upper": normalize_county_name(county_name_raw) or "",
                }
            )
    df = pl.DataFrame(rows).sort("fips")
    if df.height != cfg.expected_n_counties:
        raise ValueError(f"Expected {cfg.expected_n_counties} counties, got {df.height}")
    names_set = set(df["county_name"].to_list())
    missing_sentinels = [s for s in cfg.sentinel_counties if s not in names_set]
    if missing_sentinels:
        raise ValueError(f"Missing sentinel counties: {missing_sentinels}")
    return df


# --- 2. ZIP-to-County Crosswalk (Local HUD Optional, Else Census 2020 ZCTA) ---


def ensure_zip_crosswalk_raw(
    raw_hud_dir: Path, raw_census_dir: Path
) -> Tuple[str, Path]:
    hud_file = raw_hud_dir / "ZIP_COUNTY_062020.xlsx"
    if hud_file.exists() and hud_file.stat().st_size > 10000:
        log_msg("Using local HUD ZIP_COUNTY_062020.xlsx crosswalk.")
        return "hud", hud_file
    zcta_file = raw_census_dir / "tab20_zcta520_county20_natl.txt"
    if not zcta_file.exists() or zcta_file.stat().st_size < 1_000_000:
        download_atomic(CENSUS_ZCTA_URL, zcta_file, min_bytes=1_000_000, timeout_sec=300.0)
    else:
        log_msg("Using cached Census 2020 ZCTA-to-County crosswalk.")
    return "census_zcta2020", zcta_file


def load_zip_crosswalk(cfg: StudyConfig = DEFAULT_CONFIG) -> pl.DataFrame:
    src, path = ensure_zip_crosswalk_raw(cfg.sub_raw("hud"), cfg.sub_raw("census"))
    best: Dict[str, Tuple[float, str]] = {}
    if src == "hud":
        import openpyxl

        wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
        ws = wb.active
        rows_iter = ws.iter_rows(values_only=True)
        hdr = [str(c or "").strip().upper() for c in next(rows_iter)]
        idx_zip = hdr.index("ZIP")
        idx_cty = hdr.index("COUNTY")
        idx_res = hdr.index("RES_RATIO")
        for r in rows_iter:
            fips = pad_fips5(r[idx_cty])
            if not fips or not fips.startswith(cfg.state_fips):
                continue
            z_raw = str(r[idx_zip] or "").strip()
            if not z_raw:
                continue
            try:
                z5 = f"{int(float(z_raw)):05d}"
            except ValueError:
                continue
            try:
                wt = float(r[idx_res]) if r[idx_res] is not None else -1.0
            except (ValueError, TypeError):
                wt = -1.0
            if z5 not in best or wt > best[z5][0]:
                best[z5] = (wt, fips)
        wb.close()
    else:
        with path.open("r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh, delimiter="|")
            reader.fieldnames = [
                (fn or "").lstrip("\ufeff").strip().upper() for fn in (reader.fieldnames or [])
            ]
            for r in reader:
                fips = pad_fips5(r.get("GEOID_COUNTY_20"))
                z5 = (r.get("GEOID_ZCTA5_20") or "").strip()
                if not z5 or not fips or not fips.startswith(cfg.state_fips):
                    continue
                area_raw = (r.get("AREALAND_PART") or "").strip()
                try:
                    area = float(area_raw) if area_raw else -1.0
                except ValueError:
                    area = -1.0
                if z5 not in best or area > best[z5][0]:
                    best[z5] = (area, fips)

    out = pl.DataFrame(
        [{"zip5": z, "fips": fips} for z, (_, fips) in sorted(best.items())]
    )
    log_msg(f"Loaded ZIP-to-{cfg.state_abbr}-County crosswalk ({src}): {out.height} unique ZIPs/ZCTAs.")
    return out


# --- 3. USDA ERS RUCC 2013 ----------------------------------------------------


def _discover_rucc_2013_url() -> str:
    try:
        with httpx.Client(follow_redirects=True, timeout=30.0) as client:
            resp = client.get(USDA_RUCC_PAGE)
            if resp.status_code == 200:
                soup = BeautifulSoup(resp.text, "html.parser")
                for a in soup.find_all("a", href=True):
                    href = a["href"]
                    if re.search(r"2013.*rural.*urban.*continuum.*\.xlsx?$", href, re.I):
                        return str(httpx.URL(USDA_RUCC_PAGE).join(href))
    except Exception:
        pass
    return USDA_RUCC_2013_FALLBACK


def ensure_rucc_raw(raw_rucc_dir: Path) -> Path:
    raw_rucc_dir.mkdir(parents=True, exist_ok=True)
    candidates = sorted(
        p
        for p in raw_rucc_dir.iterdir()
        if p.is_file()
        and re.search(r"2013.*\.(xls|xlsx|csv)$", p.name, re.I)
        and p.stat().st_size > 1000
    )
    if candidates:
        log_msg(f"Using cached USDA RUCC 2013 file: {candidates[0].name}")
        return candidates[0]
    url = _discover_rucc_2013_url()
    ext = ".xlsx" if url.lower().endswith(".xlsx") else ".xls"
    dest = raw_rucc_dir / f"2013-rural-urban-continuum-codes{ext}"
    return download_atomic(url, dest, min_bytes=10000, expect_binary=True)


def load_rucc_2013(cfg: StudyConfig = DEFAULT_CONFIG) -> pl.DataFrame:
    fp = ensure_rucc_raw(cfg.sub_raw("rucc"))
    records: List[Dict[str, str]] = []
    suffix = fp.suffix.lower()
    if suffix == ".csv":
        with fp.open("r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            reader.fieldnames = [(n or "").lstrip("\ufeff").strip() for n in (reader.fieldnames or [])]
            for r in reader:
                records.append({k: str(v or "") for k, v in r.items()})
    elif suffix == ".xls":
        import xlrd

        wb = xlrd.open_workbook(str(fp))
        sh = wb.sheet_by_index(0)
        hdr = [str(sh.cell_value(0, c)).lstrip("\ufeff").strip() for c in range(sh.ncols)]
        for ri in range(1, sh.nrows):
            rec: Dict[str, str] = {}
            for ci, col in enumerate(hdr):
                val = sh.cell_value(ri, ci)
                if isinstance(val, float) and val.is_integer():
                    rec[col] = str(int(val))
                else:
                    rec[col] = str(val)
            records.append(rec)
    else:
        import openpyxl

        wb = openpyxl.load_workbook(fp, read_only=True, data_only=True)
        ws = wb.active
        it = ws.iter_rows(values_only=True)
        hdr = [str(c or "").lstrip("\ufeff").strip() for c in next(it)]
        for r in it:
            records.append({col: "" if v is None else str(v) for col, v in zip(hdr, r)})
        wb.close()

    rows: List[Dict[str, Any]] = []
    for r in records:
        if r.get("State", "").strip().upper() != cfg.state_abbr:
            continue
        fips = pad_fips5(r.get("FIPS"))
        rucc_val = int(float(r.get("RUCC_2013", "")))
        rows.append(
            {
                "fips": fips,
                "rucc_2013": rucc_val,
                "rucc_desc": r.get("Description", "").strip(),
                "rural_flag": int(rucc_val >= 4),
            }
        )
    out = pl.DataFrame(rows).sort("fips")
    if out.height != cfg.expected_n_counties:
        raise ValueError(f"Expected {cfg.expected_n_counties} RUCC rows, got {out.height}")
    return out


# --- 4. U.S. Census ACS 5-Year 2019 -------------------------------------------


def _fetch_acs_table_json(table_id: str, raw_acs_dir: Path, cfg: StudyConfig) -> List[List[str]]:
    dest = raw_acs_dir / f"acs2019_{cfg.acs_prefix}_{table_id}.json"
    if not dest.exists() or dest.stat().st_size < 100:
        url = f"{ACS_TABLE_API_BASE}?id=ACSDT5Y2019.{table_id}&g={cfg.acs_geo}"
        download_atomic(url, dest, min_bytes=100, reject_html=True)
    else:
        log_msg(f"Using cached ACS 2019 table JSON: {dest.name}")
    parsed = json.loads(dest.read_text(encoding="utf-8"))
    mat = parsed.get("response", {}).get("data") if isinstance(parsed, dict) else parsed
    if mat is None and isinstance(parsed, dict):
        mat = parsed.get("data")
    if not mat or len(mat) < cfg.expected_n_counties + 1:
        raise ValueError(f"Unexpected data.census.gov format for table {table_id}")
    return mat


def ensure_acs_2019_raw(raw_acs_dir: Path, cfg: StudyConfig = DEFAULT_CONFIG) -> Path:
    combined = raw_acs_dir / f"acs2019_5yr_{cfg.acs_prefix}_counties.json"
    if combined.exists() and combined.stat().st_size > 5000:
        log_msg(f"Using cached ACS 2019 5-Year {cfg.state_abbr} county JSON: {combined.name}")
        return combined

    api_key = os.environ.get("CENSUS_API_KEY", "").strip()
    if api_key:
        url = (
            f"{ACS_2019_API_BASE}?get={','.join(ACS_2019_VARS)}"
            f"&for=county:*&in=state:{cfg.state_fips}&key={api_key}"
        )
        try:
            download_atomic(url, combined, min_bytes=5000, reject_html=True)
            return combined
        except Exception:
            pass

    tables = ("B01003", "B19013", "B19083", "B17001", "B15003", "B01001", "B27010")
    merged_by_geo: Dict[str, Dict[str, str]] = {}
    for tb in tables:
        mat = _fetch_acs_table_json(tb, raw_acs_dir, cfg)
        hdr = [str(c) for c in mat[0]]
        geo_idx = hdr.index("GEO_ID")
        for row in mat[1:]:
            gid = str(row[geo_idx])
            slot = merged_by_geo.setdefault(gid, {})
            for col, val in zip(hdr, row):
                if col not in slot:
                    slot[col] = "" if val is None else str(val)

    keep_cols = [c for c in ACS_2019_VARS if c in next(iter(merged_by_geo.values()))]
    out_mat: List[List[str]] = [keep_cols + ["state", "county"]]
    for gid, slot in sorted(merged_by_geo.items()):
        suffix = gid.split("US")[-1]
        st_fp, ct_fp = suffix[:2], suffix[2:5]
        out_mat.append([slot.get(c, "") for c in keep_cols] + [st_fp, ct_fp])
    combined.write_text(json.dumps(out_mat), encoding="utf-8")
    return combined


def parse_acs_2019_rows(records: List[Dict[str, Any]]) -> pl.DataFrame:
    """Parse ACS 2019 rows, scrubbing negative suppression sentinels to None."""
    import math

    def num(rec: Dict[str, Any], col: str) -> Optional[float]:
        raw = rec.get(col)
        if raw is None or str(raw).strip() == "":
            return None
        try:
            v = float(raw)
        except (ValueError, TypeError):
            return None
        return None if (not math.isfinite(v) or v < 0) else v

    def safe_div(a: Optional[float], b: Optional[float]) -> Optional[float]:
        if a is None or b is None or b == 0:
            return None
        return a / b

    def safe_add(vals: List[Optional[float]]) -> Optional[float]:
        if any(v is None for v in vals):
            return None
        return sum(v for v in vals if v is not None)

    out_rows: List[Dict[str, Any]] = []
    for rec in records:
        st_fp = f"{int(float(rec['state'])):02d}"
        ct_fp = f"{int(float(rec['county'])):03d}"
        pop = num(rec, "B01003_001E")
        inc = num(rec, "B19013_001E")
        gini = num(rec, "B19083_001E")
        pov = safe_div(num(rec, "B17001_002E"), num(rec, "B17001_001E"))
        bach_num = safe_add(
            [num(rec, f"B15003_0{k}E") for k in (22, 23, 24, 25)]
        )
        bach = safe_div(bach_num, num(rec, "B15003_001E"))
        elderly_num = safe_add(
            [num(rec, f"B01001_0{k}E") for k in (20, 21, 22, 23, 24, 25, 44, 45, 46, 47, 48, 49)]
        )
        elderly = safe_div(elderly_num, num(rec, "B01001_001E"))
        unins_num = safe_add(
            [num(rec, f"B27010_0{k}E") for k in (17, 33, 50, 66)]
        )
        unins_ratio = safe_div(unins_num, num(rec, "B27010_001E"))
        insured = None if unins_ratio is None else (1.0 - unins_ratio)
        out_rows.append(
            {
                "fips": f"{st_fp}{ct_fp}",
                "total_pop_2019": pop,
                "log_total_pop_2019": math.log(pop) if (pop is not None and pop > 0) else None,
                "median_income_2019": inc,
                "median_income_10k_2019": (inc / 10000.0) if inc is not None else None,
                "gini_2019": gini,
                "poverty_rate_2019": pov,
                "bachelor_rate_2019": bach,
                "elderly_rate_2019": elderly,
                "insured_rate_2019": insured,
            }
        )
    return pl.DataFrame(out_rows).sort("fips")


def load_acs_2019(cfg: StudyConfig = DEFAULT_CONFIG) -> pl.DataFrame:
    fp = ensure_acs_2019_raw(cfg.sub_raw("acs"), cfg=cfg)
    mat = json.loads(fp.read_text(encoding="utf-8"))
    hdr = [str(c) for c in mat[0]]
    records = [dict(zip(hdr, row)) for row in mat[1:]]
    out = parse_acs_2019_rows(records)
    if out.height != cfg.expected_n_counties:
        raise ValueError(f"Expected {cfg.expected_n_counties} ACS rows, got {out.height}")
    log_msg(
        f"Loaded ACS 2019 ({out.height} {cfg.state_abbr} counties): "
        f"median insured={100 * out['insured_rate_2019'].median():.2f}%, "
        f"median 65+={100 * out['elderly_rate_2019'].median():.2f}%."
    )
    return out


# --- 5. Census 2020 County Polygons (GeoJSON) & Place-to-County Lookup --------


def _ensure_zip_file(url: str, dest: Path, min_bytes: int = 50_000) -> Path:
    if dest.exists() and dest.stat().st_size >= min_bytes:
        log_msg(f"Using cached shapefile archive: {dest.name}")
        return dest
    from tx_ppp_pipeline.config import repo_root

    local_cache = repo_root() / "data" / "raw" / dest.parent.name / dest.name
    if local_cache.exists() and local_cache.stat().st_size >= min_bytes:
        log_msg(f"Using repo-local shapefile archive: {local_cache.name}")
        return local_cache
    local_cache.parent.mkdir(parents=True, exist_ok=True)
    return download_atomic(url, local_cache, min_bytes=min_bytes, timeout_sec=300.0, expect_binary=True)


def _read_shapefile_from_zip(zip_path: Path) -> Tuple[List[Dict[str, Any]], List[Any]]:
    with zipfile.ZipFile(zip_path) as zf:
        shp_name = next(n for n in zf.namelist() if n.lower().endswith(".shp"))
        stem = shp_name[:-4]
        shp_bytes = zf.read(f"{stem}.shp")
        dbf_bytes = zf.read(f"{stem}.dbf")
        shx_bytes = zf.read(f"{stem}.shx")
    import io

    sf = shapefile.Reader(
        shp=io.BytesIO(shp_bytes),
        dbf=io.BytesIO(dbf_bytes),
        shx=io.BytesIO(shx_bytes),
        encoding="latin-1",
    )
    fields = [f[0] for f in sf.fields[1:]]
    attrs: List[Dict[str, Any]] = []
    geoms: List[Any] = []
    for sr in sf.iterShapeRecords():
        attrs.append(dict(zip(fields, sr.record)))
        geoms.append(shape(sr.shape.__geo_interface__))
    return attrs, geoms


def load_tx_geo_and_places(cfg: StudyConfig = DEFAULT_CONFIG) -> Tuple[Dict[str, Any], pl.DataFrame]:
    """Download/read Census 2020 county & place shapefiles, emitting GeoJSON + Place->County lookup."""
    cty_zip = _ensure_zip_file(cfg.county_shp_url, cfg.sub_raw("tigris") / cfg.county_shp_zip)
    cty_attrs, cty_geoms = _read_shapefile_from_zip(cty_zip)

    features: List[Dict[str, Any]] = []
    tx_geoms: List[Any] = []
    tx_fips: List[str] = []
    for attr, geom in zip(cty_attrs, cty_geoms):
        geoid = pad_fips5(attr.get("GEOID"))
        if not geoid or not geoid.startswith(cfg.state_fips):
            continue
        features.append(
            {
                "type": "Feature",
                "properties": {
                    "fips": geoid,
                    "county_name_sf": str(attr.get("NAME", "")).strip(),
                },
                "geometry": mapping(geom),
            }
        )
        tx_geoms.append(geom)
        tx_fips.append(geoid)

    features.sort(key=lambda f: f["properties"]["fips"])
    if len(features) != cfg.expected_n_counties:
        raise ValueError(f"Expected {cfg.expected_n_counties} county polygons, got {len(features)}")

    geojson: Dict[str, Any] = {
        "type": "FeatureCollection",
        "name": "tx_counties_2020_20m",
        "crs": {"type": "name", "properties": {"name": "urn:ogc:def:crs:EPSG::4269"}},
        "features": features,
    }

    # Place-to-county fallback lookup (representative point inside county polygon)
    pl_zip = _ensure_zip_file(cfg.place_shp_url, cfg.sub_raw("census") / cfg.place_shp_zip)
    pl_attrs, pl_geoms = _read_shapefile_from_zip(pl_zip)
    tree = STRtree(tx_geoms)

    seen_cities: Dict[str, str] = {}
    for attr, geom in zip(pl_attrs, pl_geoms):
        city_clean = normalize_city_name(str(attr.get("NAME", "")))
        if not city_clean or city_clean in seen_cities:
            continue
        pt = geom.representative_point()
        hits = tree.query(pt, predicate="within")
        if len(hits) > 0:
            seen_cities[city_clean] = tx_fips[int(hits[0])]

    place_lookup = pl.DataFrame(
        [{"city_clean": k, "fips_place": v} for k, v in sorted(seen_cities.items())]
    )
    log_msg(
        f"Loaded TIGER 2020 TX geography: {len(features)} county polygons, "
        f"{place_lookup.height} place-to-county fallbacks."
    )
    return geojson, place_lookup
