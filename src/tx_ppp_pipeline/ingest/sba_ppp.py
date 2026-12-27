"""Full national SBA PPP loan ingestion powered by DuckDB streaming (13 CSVs, ~5.0 GB).

In a single streaming pass over deduplicated CSV files, produces:
  1. National 2-digit NAICS loan dollar totals (2020 and all years).
  2. Leave-Texas-out (non-TX) 2020 bank lender Phase-1 approval speed (Apr 3-16, 2020).
  3. Texas empirical city -> county dollar & loan weight lookup (for HHS PRF geocoding).
  4. Texas Sector 62 loans across all 3 tiers (county, subsector, and 17-sector tables).
  5. Texas non-health-care benchmark sectors (54, 72, 44_45, 23).

All borrower and lender personal identifiers are stripped before any summary leaves this module.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import duckdb
import httpx
import polars as pl
from bs4 import BeautifulSoup

from tx_ppp_pipeline.config import DEFAULT_CONFIG, StudyConfig
from tx_ppp_pipeline.utils import (
    assert_no_pii,
    download_atomic,
    log_msg,
    normalize_bank_name,
    normalize_city_name,
    normalize_county_name,
    pad_fips5,
    sha256_file,
)

SBA_DATASET_URL = "https://data.sba.gov/dataset/ppp-foia"

NAICS2_LABELS: Dict[str, str] = {
    "11": "Agriculture, Forestry, Fishing and Hunting",
    "21": "Mining, Quarrying, and Oil and Gas Extraction",
    "22": "Utilities",
    "23": "Construction",
    "31": "Manufacturing",
    "32": "Manufacturing",
    "33": "Manufacturing",
    "42": "Wholesale Trade",
    "44": "Retail Trade",
    "45": "Retail Trade",
    "48": "Transportation and Warehousing",
    "49": "Transportation and Warehousing",
    "51": "Information",
    "52": "Finance and Insurance",
    "53": "Real Estate and Rental and Leasing",
    "54": "Professional, Scientific, Technical Services",
    "55": "Management of Companies and Enterprises",
    "56": "Administrative and Support Services",
    "61": "Educational Services",
    "62": "Health Care and Social Assistance",
    "71": "Arts, Entertainment, and Recreation",
    "72": "Accommodation and Food Services",
    "81": "Other Services",
    "92": "Public Administration",
}

_RE_PHASE1 = re.compile(
    r"^(0?4/(0?[1-9]|1[0-6])/2020|2020-04-(0[1-9]|1[0-6])|0?3/[0-9]{1,2}/2020|2020-03-[0-9]{2})"
)
_RE_DATE_MDY = re.compile(r"^(\d{1,2})/(\d{1,2})/(\d{4})$")
_RE_DATE_YMD = re.compile(r"^(\d{4})-(\d{1,2})-(\d{1,2})")
_IC_TYPES = frozenset(
    {
        "Sole Proprietorship",
        "Independent Contractors",
        "Self-Employed Individuals",
    }
)


def is_phase1_str(date_chr: Optional[str]) -> bool:
    if not date_chr:
        return False
    return bool(_RE_PHASE1.match(date_chr.strip()))


def parse_sba_date_parts(date_chr: Optional[str]) -> Tuple[Optional[int], Optional[int], Optional[int]]:
    """Return (year, qtr, month) from MM/DD/YYYY or YYYY-MM-DD."""
    if not date_chr:
        return None, None, None
    s = date_chr.strip()
    m = _RE_DATE_MDY.match(s)
    if m:
        mo, _dy, yr = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1 <= mo <= 12:
            return yr, ((mo - 1) // 3) + 1, mo
    m = _RE_DATE_YMD.match(s)
    if m:
        yr, mo = int(m.group(1)), int(m.group(2))
        if 1 <= mo <= 12:
            return yr, ((mo - 1) // 3) + 1, mo
    return None, None, None


# --- 1. Live URL Discovery & Check-Local-Else-Download ------------------------


def discover_sba_ppp_urls(dataset_url: str = SBA_DATASET_URL) -> List[str]:
    log_msg(f"Discovering SBA PPP loan CSV URLs from {dataset_url}")
    with httpx.Client(follow_redirects=True, timeout=60.0) as client:
        resp = client.get(dataset_url)
        resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")
    matched: List[str] = []
    seen = set()
    for a in soup.find_all("a", href=True):
        href = a["href"]
        if re.search(r"public_(150k_plus|up_to_150k).*\.csv$", href, re.I):
            abs_u = str(httpx.URL(dataset_url).join(href))
            if abs_u not in seen:
                seen.add(abs_u)
                matched.append(abs_u)
    if not matched:
        raise RuntimeError(f"Could not discover SBA PPP CSV links on {dataset_url}")

    def sort_key(u: str) -> Tuple[int, int, str]:
        name = Path(u).name
        is_small = 0 if "150k_plus" in name.lower() else 1
        m = re.search(r"up_to_150k_(\d+)", name, re.I)
        idx = int(m.group(1)) if m else 0
        return (is_small, idx, name)

    matched.sort(key=sort_key)
    return matched


def ensure_sba_ppp_raw(raw_sba_dir: Path, expected_n: int = 13) -> List[Path]:
    raw_sba_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(
        p
        for p in raw_sba_dir.iterdir()
        if p.is_file()
        and re.match(r"^public_(150k_plus|up_to_150k).*\.csv$", p.name, re.I)
        and p.stat().st_size > 1_000_000
    )
    canonical = [p for p in existing if not re.search(r"\bcopy\b", p.name, re.I)]
    if len(canonical) >= expected_n:
        log_msg(f"Found {len(existing)} cached SBA PPP CSV files in {raw_sba_dir} — skipping download.")
        return existing

    urls = discover_sba_ppp_urls()
    for u in urls:
        dest = raw_sba_dir / Path(u).name
        if not dest.exists() or dest.stat().st_size < 1_000_000:
            download_atomic(u, dest, max_tries=4, timeout_sec=1800.0, min_bytes=1_000_000)

    return sorted(
        p
        for p in raw_sba_dir.iterdir()
        if p.is_file() and re.match(r"^public_(150k_plus|up_to_150k).*\.csv$", p.name, re.I)
    )


# --- 2. Content-Based File Deduplication --------------------------------------


def dedup_sba_input_files(
    paths_or_dir: Path | List[Path], hash_all: bool = True
) -> Tuple[List[Path], pl.DataFrame]:
    if isinstance(paths_or_dir, Path) and paths_or_dir.is_dir():
        files = sorted(p for p in paths_or_dir.iterdir() if p.is_file() and p.suffix.lower() == ".csv")
    else:
        files = sorted(Path(p) for p in paths_or_dir if Path(p).exists())
    if not files:
        raise FileNotFoundError("No CSV files found for SBA deduplication.")

    sizes = [p.stat().st_size for p in files]
    size_counts: Dict[int, int] = {}
    for s in sizes:
        size_counts[s] = size_counts.get(s, 0) + 1

    meta_rows = []
    for p, sz in zip(files, sizes):
        digest = sha256_file(p) if (hash_all or size_counts[sz] > 1) else None
        is_copy = bool(re.search(r"\bcopy\b|\(\d+\)", p.name, re.I))
        meta_rows.append(
            {
                "file_path": str(p),
                "file_name": p.name,
                "size_bytes": float(sz),
                "content_hash": digest,
                "is_copy_name": is_copy,
            }
        )

    meta_rows.sort(key=lambda r: (r["is_copy_name"], r["file_name"]))
    seen_keys = set()
    kept_paths: List[Path] = []
    log_rows = []
    n_dropped = 0
    for r in meta_rows:
        dkey = r["content_hash"] or f"size_{int(r['size_bytes'])}"
        kept = dkey not in seen_keys
        if kept:
            seen_keys.add(dkey)
            kept_paths.append(Path(r["file_path"]))
            reason = None
        else:
            n_dropped += 1
            reason = "Duplicate file content"
        log_rows.append(
            {
                "file_name": r["file_name"],
                "size_bytes": r["size_bytes"],
                "content_hash": r["content_hash"],
                "kept": kept,
                "drop_reason": reason,
            }
        )

    if n_dropped > 0:
        log_msg(f"Deduplication removed {n_dropped} duplicate SBA file(s).")
    else:
        log_msg(f"Deduplication verified {len(kept_paths)} unique SBA CSV file(s); 0 duplicates.")

    return sorted(kept_paths), pl.DataFrame(log_rows)


# --- 3. Single-Pass DuckDB Streaming Aggregation ------------------------------


def _clean_col_key(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]", "", name).lower()


def _extract_zip5(raw_zip: Optional[str]) -> Optional[str]:
    if not raw_zip:
        return None
    digits = re.sub(r"[^0-9]", "", str(raw_zip))
    return digits[:5] if len(digits) >= 5 else None


def _build_share_tbl(totals_by_sector: Dict[str, float]) -> pl.DataFrame:
    if not totals_by_sector:
        return pl.DataFrame(
            schema={
                "sector": pl.Utf8,
                "total_dollars": pl.Float64,
                "share": pl.Float64,
                "pct": pl.Float64,
            }
        )
    items = sorted(totals_by_sector.items(), key=lambda kv: (-kv[1], kv[0]))
    top6 = [(k, v) for k, v in items if k != "Others"][:6]
    top6_keys = {k for k, _ in top6}
    others_sum = sum(v for k, v in items if k not in top6_keys)
    rows = [("Others", others_sum)] + top6
    grand = sum(v for _, v in rows)
    return pl.DataFrame(
        [
            {
                "sector": k,
                "total_dollars": float(v),
                "share": (v / grand) if grand > 0 else 0.0,
                "pct": (100.0 * v / grand) if grand > 0 else 0.0,
            }
            for k, v in rows
        ]
    )


def _detect_csv_columns(fp: Path) -> Dict[str, str]:
    with fp.open("r", encoding="latin-1", newline="") as fh:
        first_line = fh.readline().rstrip("\r\n")
    import csv

    hdr = next(csv.reader([first_line]))
    return {_clean_col_key(h): h for h in hdr}


def _sql_ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def process_sba_ppp_files(
    file_paths: List[Path],
    state_fips_tbl: pl.DataFrame,
    zip_crosswalk: pl.DataFrame,
    dedup_log: Optional[pl.DataFrame] = None,
    cfg: StudyConfig = DEFAULT_CONFIG,
) -> Dict[str, Any]:
    """Process one or more SBA PPP CSV files in DuckDB, returning PII-free summaries & audit dict."""
    state_abbr = cfg.state_abbr
    pub_hosp_re = re.compile(cfg.public_hosp_regex, re.I)

    # Lookup dicts for exact county-name / ZIP fallback resolution
    fips_lookup: Dict[str, str] = {}
    for r in state_fips_tbl.iter_rows(named=True):
        ck = normalize_county_name(r["county_name"])
        fp5 = pad_fips5(r["fips"])
        if ck and fp5 and ck not in fips_lookup:
            fips_lookup[ck] = fp5

    zip_lookup: Dict[str, str] = {}
    for r in zip_crosswalk.iter_rows(named=True):
        try:
            z5 = f"{int(r['zip5']):05d}"
        except (ValueError, TypeError):
            continue
        fp5 = pad_fips5(r["fips"])
        if fp5 and z5 not in zip_lookup:
            zip_lookup[z5] = fp5

    def resolve_fips(county_clean: Optional[str], zip5: Optional[str]) -> Tuple[Optional[str], str]:
        fc = fips_lookup.get(county_clean) if county_clean else None
        if fc:
            return fc, "county_name"
        fz = zip_lookup.get(zip5) if zip5 else None
        if fz:
            return fz, "zip_fallback"
        return None, "unmatched"

    con = duckdb.connect()
    con.execute("PRAGMA threads=4")

    total_natl_rows = 0
    total_natl_dollars = 0.0
    naics2_all: Dict[str, float] = {}
    naics2_2020: Dict[str, float] = {}
    lender_raw_agg: Dict[str, List[float]] = {}  # raw originatinglender -> [loans, p1_loans, dollars, p1_dollars]
    city_raw_agg: Dict[Tuple[str, str, str], List[float]] = {}  # (city_clean, county_clean, zip5) -> [loans, dollars]
    sec62_loans_list: List[Dict[str, Any]] = []
    nonhc_raw_agg: Dict[Tuple[str, int, str, str], List[float]] = {}  # [dollars, loans, ex_ic, p1_dollars, p1_loans, jobs]
    file_audit_rows: List[Dict[str, Any]] = []

    for fi, fp in enumerate(file_paths, start=1):
        log_msg(f"Streaming SBA file {fi}/{len(file_paths)}: {fp.name}")
        col_map = _detect_csv_columns(fp)
        for req in ("currentapprovalamount", "projectstate", "naicscode"):
            if req not in col_map:
                raise ValueError(f"Required SBA column missing ({req}) in {fp.name}")

        def opt_expr(key: str) -> str:
            return _sql_ident(col_map[key]) if key in col_map else "CAST(NULL AS VARCHAR)"

        amt_cur = f"TRY_CAST(NULLIF(trim({opt_expr('currentapprovalamount')}), '') AS DOUBLE)"
        amt_init = (
            f"TRY_CAST(NULLIF(trim({opt_expr('initialapprovalamount')}), '') AS DOUBLE)"
            if "initialapprovalamount" in col_map
            else "CAST(NULL AS DOUBLE)"
        )
        amt_expr = f"CASE WHEN COALESCE({amt_cur}, {amt_init}, 0.0) <= 0.0 THEN 0.0 ELSE COALESCE({amt_cur}, {amt_init}, 0.0) END"
        date_expr = opt_expr("dateapproved")
        st_expr = f"upper(trim(COALESCE({opt_expr('projectstate')}, '')))"
        naics_expr = f"trim(COALESCE({opt_expr('naicscode')}, ''))"
        lender_expr = opt_expr("originatinglender")
        is_m20_expr = f"(strpos(COALESCE({date_expr}, ''), '2020') > 0)"
        is_p1_expr = (
            f"regexp_matches(trim(COALESCE({date_expr}, '')), "
            f"'^(0?4/(0?[1-9]|1[0-6])/2020|2020-04-(0[1-9]|1[0-6])|0?3/[0-9]{{1,2}}/2020|2020-03-[0-9]{{2}})')"
        )

        # Register single CSV as a temp view using DuckDB Latin-1 reader
        fp_lit = str(fp).replace("'", "''")
        con.execute(
            f"""
            CREATE OR REPLACE TEMP VIEW sba_cur AS
            SELECT * FROM read_csv(
                '{fp_lit}',
                encoding='latin-1',
                header=true,
                all_varchar=true,
                quote='"',
                escape='"',
                strict_mode=false
            )
            """
        )

        # 1) File row count, national dollar sum, and NAICS-2 totals (all-years & 2020)
        n_rows, n_dollars = con.execute(
            f"SELECT COUNT(*), COALESCE(SUM({amt_expr}), 0.0) FROM sba_cur"
        ).fetchone()
        total_natl_rows += int(n_rows)
        total_natl_dollars += float(n_dollars)

        naics_rows = con.execute(
            f"""
            SELECT
                substr({naics_expr}, 1, 2) AS n2,
                COALESCE(SUM({amt_expr}), 0.0) AS d_all,
                COALESCE(SUM(CASE WHEN {is_m20_expr} THEN {amt_expr} ELSE 0.0 END), 0.0) AS d_2020
            FROM sba_cur
            GROUP BY 1
            """
        ).fetchall()
        for n2, d_all, d_20 in naics_rows:
            lbl = NAICS2_LABELS.get(n2 or "", "Others")
            naics2_all[lbl] = naics2_all.get(lbl, 0.0) + float(d_all)
            if d_20:
                naics2_2020[lbl] = naics2_2020.get(lbl, 0.0) + float(d_20)

        # 2) Leave-Texas-out 2020 bank lender Phase-1 approval speed
        if "originatinglender" in col_map and "dateapproved" in col_map:
            l_rows = con.execute(
                f"""
                SELECT
                    {lender_expr} AS lender,
                    COUNT(*) AS loans,
                    SUM(CASE WHEN {is_p1_expr} THEN 1 ELSE 0 END) AS p1_loans,
                    SUM({amt_expr}) AS dollars,
                    SUM(CASE WHEN {is_p1_expr} THEN {amt_expr} ELSE 0.0 END) AS p1_dollars
                FROM sba_cur
                WHERE {is_m20_expr} AND {st_expr} NOT IN ('', 'NA', '{state_abbr}') AND {amt_expr} > 0.0
                  AND {lender_expr} IS NOT NULL AND trim({lender_expr}) <> ''
                GROUP BY 1
                """
            ).fetchall()
            for lnd, lc, p1c, dol, p1d in l_rows:
                slot = lender_raw_agg.get(lnd)
                if slot is None:
                    lender_raw_agg[lnd] = [float(lc), float(p1c), float(dol), float(p1d)]
                else:
                    slot[0] += float(lc)
                    slot[1] += float(p1c)
                    slot[2] += float(dol)
                    slot[3] += float(p1d)

        # 3) Target-state empirical City -> County/ZIP weight lookup (all sectors)
        if "projectcity" in col_map:
            c_rows = con.execute(
                f"""
                SELECT
                    {opt_expr('projectcity')} AS city,
                    {opt_expr('projectcountyname')} AS cnty,
                    {opt_expr('projectzip')} AS zip_raw,
                    COUNT(*) AS loans,
                    SUM({amt_expr}) AS dollars
                FROM sba_cur
                WHERE {st_expr} = '{state_abbr}' AND {amt_expr} > 0.0
                GROUP BY 1, 2, 3
                """
            ).fetchall()
            for city, cnty, zip_raw, lc, dol in c_rows:
                cc = normalize_city_name(city)
                cn = normalize_county_name(cnty) if cnty and str(cnty).strip() else None
                z5 = _extract_zip5(zip_raw)
                if cc and (cn or z5):
                    ck = (cc, cn or "", z5 or "")
                    slot = city_raw_agg.get(ck)
                    if slot is None:
                        city_raw_agg[ck] = [float(lc), float(dol)]
                    else:
                        slot[0] += float(lc)
                        slot[1] += float(dol)

        # 4) Target-state Sector 62 loans (strip BorrowerName immediately after is_ha flag)
        s62_rows = con.execute(
            f"""
            SELECT
                {naics_expr} AS naics_str,
                {date_expr} AS dt_str,
                {amt_expr} AS amount,
                TRY_CAST(NULLIF(trim({opt_expr('payrollproceed')}), '') AS DOUBLE) AS payroll_proceed,
                TRY_CAST(NULLIF(trim({opt_expr('jobsreported')}), '') AS DOUBLE) AS jobs_reported,
                {opt_expr('businesstype')} AS btype,
                {opt_expr('borrowername')} AS bname,
                {opt_expr('projectcountyname')} AS cnty,
                {opt_expr('projectzip')} AS zip_raw
            FROM sba_cur
            WHERE {st_expr} = '{state_abbr}' AND {amt_expr} > 0.0 AND substr({naics_expr}, 1, 2) = '62'
            """
        ).fetchall()
        f_hc = 0
        for nstr, dt_str, amt, pproc, jobs, btype, bname, cnty, zip_raw in s62_rows:
            n3 = nstr[:3]
            n4 = nstr[:4]
            yr, qt, mo = parse_sba_date_parts(dt_str)
            p1 = is_phase1_str(dt_str)
            bt_clean = (btype or "").strip() if btype else None
            is_ic = bt_clean in _IC_TYPES if bt_clean else False
            is_ha = bool(pub_hosp_re.search((bname or "").strip().lower()))
            jv = 0.0 if (jobs is None or jobs < 0) else float(jobs)
            pv = None if (pproc is None or pproc < 0) else float(pproc)
            cn = normalize_county_name(cnty) if cnty and str(cnty).strip() else None
            z5 = _extract_zip5(zip_raw)
            fips, msrc = resolve_fips(cn, z5)
            sec62_loans_list.append(
                {
                    "naics3": n3,
                    "naics4": n4,
                    "year": yr,
                    "qtr": qt,
                    "month": mo,
                    "is_phase1": p1,
                    "amount": float(amt),
                    "payroll_proceed": pv,
                    "jobs_reported": jv,
                    "county_clean": cn,
                    "zip5": z5,
                    "is_ic_1099": is_ic,
                    "is_ha": is_ha,
                    "fips": fips,
                    "match_source": msrc,
                }
            )
            if n3 in ("621", "622", "623"):
                f_hc += 1

        # 5) Target-state non-HC DDD benchmark sectors (54, 72, 44_45, 23)
        nhc_rows = con.execute(
            f"""
            SELECT
                CASE WHEN substr({naics_expr}, 1, 2) IN ('44', '45') THEN '44_45' ELSE substr({naics_expr}, 1, 2) END AS sec_code,
                CASE
                    WHEN strpos(COALESCE({date_expr}, ''), '2020') > 0 THEN 2020
                    WHEN strpos(COALESCE({date_expr}, ''), '2021') > 0 THEN 2021
                    ELSE NULL
                END AS yr,
                {opt_expr('projectcountyname')} AS cnty,
                {opt_expr('projectzip')} AS zip_raw,
                {amt_expr} AS amount,
                {opt_expr('businesstype')} AS btype,
                {is_p1_expr} AS is_p1,
                TRY_CAST(NULLIF(trim({opt_expr('jobsreported')}), '') AS DOUBLE) AS jobs
            FROM sba_cur
            WHERE {st_expr} = '{state_abbr}' AND {amt_expr} > 0.0
              AND substr({naics_expr}, 1, 2) IN ('54', '72', '44', '45', '23')
            """
        ).fetchall()
        for sec_code, yr, cnty, zip_raw, amt, btype, is_p1, jobs in nhc_rows:
            if yr is None:
                continue
            cn = normalize_county_name(cnty) if cnty and str(cnty).strip() else None
            z5 = _extract_zip5(zip_raw)
            bt_clean = (btype or "").strip() if btype else None
            is_ic = bt_clean in _IC_TYPES if bt_clean else False
            jv = 0.0 if (jobs is None or jobs < 0) else float(jobs)
            k = (sec_code, int(yr), cn or "", z5 or "")
            slot = nonhc_raw_agg.get(k)
            if slot is None:
                nonhc_raw_agg[k] = [
                    float(amt),
                    1.0,
                    0.0 if is_ic else float(amt),
                    float(amt) if is_p1 else 0.0,
                    1.0 if is_p1 else 0.0,
                    jv,
                ]
            else:
                slot[0] += float(amt)
                slot[1] += 1.0
                if not is_ic:
                    slot[2] += float(amt)
                if is_p1:
                    slot[3] += float(amt)
                    slot[4] += 1.0
                slot[5] += jv

        file_audit_rows.append(
            {"file_name": fp.name, "rows_read": int(n_rows), "state_hc_rows": int(f_hc)}
        )
        log_msg(f"  -> Read {n_rows:,} rows; kept {f_hc:,} {state_abbr} NAICS 621-623 loans")

    con.close()

    # --- Collapse National NAICS-2 Share Tables --------------------------------
    national_naics2_shares_all = _build_share_tbl(naics2_all)
    national_naics2_shares_2020 = _build_share_tbl(naics2_2020)
    national_naics2_shares = (
        national_naics2_shares_2020
        if national_naics2_shares_2020.height > 0
        else national_naics2_shares_all
    )

    # --- Collapse Leave-TX-Out Bank Phase-1 Speed Table -----------------------
    bank_buckets: Dict[str, List[float]] = {}
    for raw_lender, vals in lender_raw_agg.items():
        bk = normalize_bank_name(raw_lender)
        if not bk:
            continue
        slot = bank_buckets.get(bk)
        if slot is None:
            bank_buckets[bk] = list(vals)
        else:
            for i in range(4):
                slot[i] += vals[i]

    bank_rows = []
    for bk, (loans, p1_loans, dollars, p1_dollars) in sorted(bank_buckets.items()):
        bank_rows.append(
            {
                "bank_key": bk,
                "non_tx_loans_2020": loans,
                "non_tx_p1_loans_2020": p1_loans,
                "non_tx_dollars_2020": dollars,
                "non_tx_p1_dollars_2020": p1_dollars,
                "non_tx_p1_share_loans": (p1_loans / loans) if loans > 0 else None,
                "non_tx_p1_share_dollars": (p1_dollars / dollars) if dollars > 0 else None,
            }
        )
    non_tx_bank_speed = (
        pl.DataFrame(bank_rows)
        if bank_rows
        else pl.DataFrame(
            schema={
                "bank_key": pl.Utf8,
                "non_tx_loans_2020": pl.Float64,
                "non_tx_p1_loans_2020": pl.Float64,
                "non_tx_dollars_2020": pl.Float64,
                "non_tx_p1_dollars_2020": pl.Float64,
                "non_tx_p1_share_loans": pl.Float64,
                "non_tx_p1_share_dollars": pl.Float64,
            }
        )
    )

    # --- Collapse TX City -> County Lookup (for HHS PRF Geocoding) ------------
    city_fips_buckets: Dict[Tuple[str, str], List[float]] = {}
    for (city_clean, cn, z5), (lc, dol) in city_raw_agg.items():
        fips, _ = resolve_fips(cn or None, z5 or None)
        if not fips:
            continue
        k = (city_clean, fips)
        slot = city_fips_buckets.get(k)
        if slot is None:
            city_fips_buckets[k] = [lc, dol]
        else:
            slot[0] += lc
            slot[1] += dol

    city_tot_loans: Dict[str, float] = {}
    city_tot_dollars: Dict[str, float] = {}
    for (cc, _fips), (lc, dol) in city_fips_buckets.items():
        city_tot_loans[cc] = city_tot_loans.get(cc, 0.0) + lc
        city_tot_dollars[cc] = city_tot_dollars.get(cc, 0.0) + dol

    city_rows = [
        {
            "city_clean": cc,
            "fips": fips,
            "city_loans": lc,
            "city_dollars": dol,
            "city_county_weight": (dol / city_tot_dollars[cc]) if city_tot_dollars[cc] > 0 else None,
            "city_loan_weight": (lc / city_tot_loans[cc]) if city_tot_loans[cc] > 0 else None,
        }
        for (cc, fips), (lc, dol) in sorted(city_fips_buckets.items())
    ]
    tx_city_county_lookup = (
        pl.DataFrame(city_rows)
        if city_rows
        else pl.DataFrame(
            schema={
                "city_clean": pl.Utf8,
                "fips": pl.Utf8,
                "city_loans": pl.Float64,
                "city_dollars": pl.Float64,
                "city_county_weight": pl.Float64,
                "city_loan_weight": pl.Float64,
            }
        )
    )

    # --- County-Level Core Medical & Subsector Summaries ----------------------
    all_fips = sorted(set(state_fips_tbl["fips"].to_list()))
    core_loans = [r for r in sec62_loans_list if r["naics3"] in ("621", "622", "623")]
    n_county_name = sum(1 for r in core_loans if r["match_source"] == "county_name")
    n_zip_fallback = sum(1 for r in core_loans if r["match_source"] == "zip_fallback")
    unmatched_core = [r for r in core_loans if r["match_source"] == "unmatched"]
    n_unmatched = len(unmatched_core)
    dollars_unmatched = sum(r["amount"] for r in unmatched_core)

    log_msg(
        f"{state_abbr} NAICS 621-623 loans ({len(core_loans):,} rows; Sector 62 total "
        f"{len(sec62_loans_list):,}): {n_county_name:,} county-name matches, "
        f"{n_zip_fallback:,} ZIP fallbacks, {n_unmatched:,} unmatched (${dollars_unmatched:,.2f})."
    )

    core_matched = [r for r in core_loans if r["fips"] is not None]
    sec62_matched = [r for r in sec62_loans_list if r["fips"] is not None]

    # county_summary (254 x 27)
    cty_map: Dict[str, Dict[str, float]] = {
        f: {
            "ppp_total_2020": 0.0,
            "ppp_loans_2020": 0,
            "ppp_total_2020_ex_ic": 0.0,
            "ppp_loans_2020_ex_ic": 0,
            "ic_loans_2020": 0,
            "ppp_total_2020_ex_ha": 0.0,
            "ha_loans_2020": 0,
            "ha_dollars_2020": 0.0,
            "ppp_2020_q2": 0.0,
            "ppp_2020_q3": 0.0,
            "ppp_phase1_dollars_2020": 0.0,
            "ppp_phase1_loans_2020": 0,
            "ppp_jobs_reported_2020": 0.0,
            "ppp_payroll_proceed_2020": 0.0,
            "ppp_total_2021": 0.0,
            "ppp_loans_2021": 0,
            "ic_loans_2021": 0,
            "ha_loans_2021": 0,
            "ppp_naics62_total_2020": 0.0,
            "ppp_naics62_loans_2020": 0,
            "ppp_socwork_2020": 0.0,
            "ppp_daycare_2020": 0.0,
        }
        for f in all_fips
    }

    for r in core_matched:
        s = cty_map.get(r["fips"])
        if s is None:
            continue
        if r["year"] == 2020:
            s["ppp_total_2020"] += r["amount"]
            s["ppp_loans_2020"] += 1
            if not r["is_ic_1099"]:
                s["ppp_total_2020_ex_ic"] += r["amount"]
                s["ppp_loans_2020_ex_ic"] += 1
            else:
                s["ic_loans_2020"] += 1
            if not r["is_ha"]:
                s["ppp_total_2020_ex_ha"] += r["amount"]
            else:
                s["ha_loans_2020"] += 1
                s["ha_dollars_2020"] += r["amount"]
            if r["qtr"] == 2:
                s["ppp_2020_q2"] += r["amount"]
            elif r["qtr"] == 3:
                s["ppp_2020_q3"] += r["amount"]
            if r["is_phase1"]:
                s["ppp_phase1_dollars_2020"] += r["amount"]
                s["ppp_phase1_loans_2020"] += 1
            s["ppp_jobs_reported_2020"] += r["jobs_reported"]
            if r["payroll_proceed"] is not None:
                s["ppp_payroll_proceed_2020"] += r["payroll_proceed"]
        elif r["year"] == 2021:
            s["ppp_total_2021"] += r["amount"]
            s["ppp_loans_2021"] += 1
            if r["is_ic_1099"]:
                s["ic_loans_2021"] += 1
            if r["is_ha"]:
                s["ha_loans_2021"] += 1

    for r in sec62_matched:
        if r["year"] != 2020:
            continue
        s = cty_map.get(r["fips"])
        if s is None:
            continue
        s["ppp_naics62_total_2020"] += r["amount"]
        s["ppp_naics62_loans_2020"] += 1
        if r["naics4"] in ("6241", "6242", "6243"):
            s["ppp_socwork_2020"] += r["amount"]
        elif r["naics4"] == "6244":
            s["ppp_daycare_2020"] += r["amount"]

    cty_rows = []
    for f in all_fips:
        s = cty_map[f]
        cty_rows.append(
            {
                "fips": f,
                **s,
                "ic_loan_share_2020": (s["ic_loans_2020"] / s["ppp_loans_2020"])
                if s["ppp_loans_2020"] > 0
                else None,
                "ppp_phase1_share_2020": (s["ppp_phase1_dollars_2020"] / s["ppp_total_2020"])
                if s["ppp_total_2020"] > 0
                else None,
                "ppp_phase1_loan_share_2020": (s["ppp_phase1_loans_2020"] / s["ppp_loans_2020"])
                if s["ppp_loans_2020"] > 0
                else None,
                "has_ha_borrower_2020": s["ha_loans_2020"] > 0,
            }
        )
    county_summary = pl.DataFrame(cty_rows)

    # subsector_summary (762 x 9)
    sub_map: Dict[Tuple[str, str], Dict[str, float]] = {
        (f, n3): {
            "ppp_total_2020": 0.0,
            "ppp_loans_2020": 0,
            "ppp_total_2020_ex_ic": 0.0,
            "ppp_total_2020_ex_ha": 0.0,
            "ppp_phase1_dollars_2020": 0.0,
            "ppp_jobs_reported_2020": 0.0,
        }
        for f in all_fips
        for n3 in ("621", "622", "623")
    }
    for r in core_matched:
        if r["year"] != 2020:
            continue
        k = (r["fips"], r["naics3"])
        s = sub_map.get(k)
        if s is None:
            continue
        s["ppp_total_2020"] += r["amount"]
        s["ppp_loans_2020"] += 1
        if not r["is_ic_1099"]:
            s["ppp_total_2020_ex_ic"] += r["amount"]
        if not r["is_ha"]:
            s["ppp_total_2020_ex_ha"] += r["amount"]
        if r["is_phase1"]:
            s["ppp_phase1_dollars_2020"] += r["amount"]
        s["ppp_jobs_reported_2020"] += r["jobs_reported"]

    subsector_summary = pl.DataFrame(
        [
            {
                "fips": f,
                "naics3": n3,
                **s,
                "ppp_phase1_share_2020": (s["ppp_phase1_dollars_2020"] / s["ppp_total_2020"])
                if s["ppp_total_2020"] > 0
                else None,
            }
            for (f, n3), s in sorted(sub_map.items())
        ]
    )

    # tier_county_summary (254 x 17 = 4,318 x 12)
    tier_map: Dict[Tuple[str, str], Dict[str, float]] = {
        (f, sc): {
            "ppp_total_2020": 0.0,
            "ppp_loans_2020": 0,
            "ppp_ex_ic_2020": 0.0,
            "ppp_ex_ha_2020": 0.0,
            "ppp_p1_dollars_2020": 0.0,
            "ppp_p1_loans_2020": 0,
            "ppp_jobs_2020": 0.0,
            "ppp_total_2021": 0.0,
            "ppp_loans_2021": 0,
        }
        for f in all_fips
        for sc in cfg.all_sector_codes
    }

    def add_sec62(sc: str, r: Dict[str, Any]) -> None:
        s = tier_map.get((r["fips"], sc))
        if s is None:
            return
        if r["year"] == 2020:
            s["ppp_total_2020"] += r["amount"]
            s["ppp_loans_2020"] += 1
            if not r["is_ic_1099"]:
                s["ppp_ex_ic_2020"] += r["amount"]
            if not r["is_ha"]:
                s["ppp_ex_ha_2020"] += r["amount"]
            if r["is_phase1"]:
                s["ppp_p1_dollars_2020"] += r["amount"]
                s["ppp_p1_loans_2020"] += 1
            s["ppp_jobs_2020"] += r["jobs_reported"]
        elif r["year"] == 2021:
            s["ppp_total_2021"] += r["amount"]
            s["ppp_loans_2021"] += 1

    for r in sec62_matched:
        add_sec62("62", r)
        n3, n4 = r["naics3"], r["naics4"]
        if n3 in ("621", "622", "623"):
            add_sec62("HC_621_623", r)
            add_sec62(n3, r)
        elif n3 == "624":
            add_sec62("624", r)
        if n4 in ("6211", "6212", "6213", "6214", "6216", "6244"):
            add_sec62(n4, r)
        elif n4 in ("6241", "6242", "6243"):
            add_sec62("SOCWORK_6241_6243", r)

    for (sec_code, yr, cn, z5), vals in nonhc_raw_agg.items():
        fips, _ = resolve_fips(cn or None, z5 or None)
        if not fips:
            continue
        s = tier_map.get((fips, sec_code))
        if s is None:
            continue
        if yr == 2020:
            s["ppp_total_2020"] += vals[0]
            s["ppp_loans_2020"] += int(vals[1])
            s["ppp_ex_ic_2020"] += vals[2]
            s["ppp_ex_ha_2020"] += vals[0]
            s["ppp_p1_dollars_2020"] += vals[3]
            s["ppp_p1_loans_2020"] += int(vals[4])
            s["ppp_jobs_2020"] += vals[5]
        elif yr == 2021:
            s["ppp_total_2021"] += vals[0]
            s["ppp_loans_2021"] += int(vals[1])

    tier_county_summary = pl.DataFrame(
        [
            {
                "fips": f,
                "sector_code": sc,
                **s,
                "ppp_p1_share_2020": (s["ppp_p1_dollars_2020"] / s["ppp_total_2020"])
                if s["ppp_total_2020"] > 0
                else None,
            }
            for (f, sc), s in sorted(tier_map.items())
        ]
    )

    for name, df in (
        ("county_summary", county_summary),
        ("subsector_summary", subsector_summary),
        ("tier_county_summary", tier_county_summary),
        ("non_tx_bank_speed", non_tx_bank_speed),
        ("tx_city_county_lookup", tx_city_county_lookup),
    ):
        assert_no_pii(df, f"sba_res.{name}")

    state_hc_2020_dol = sum(r["amount"] for r in core_loans if r["year"] == 2020)
    state_hc_2020_p1 = sum(r["amount"] for r in core_loans if r["year"] == 2020 and r["is_phase1"])
    audit_stats: Dict[str, Any] = {
        "state_abbr": state_abbr,
        "public_hosp_regex": cfg.public_hosp_regex,
        "n_files_processed": len(file_paths),
        "dedup_log": dedup_log.to_dicts() if dedup_log is not None else [],
        "file_audit": file_audit_rows,
        "total_national_rows": float(total_natl_rows),
        "total_national_dollars": float(total_natl_dollars),
        "state_hc_loans_all_years": len(core_loans),
        "state_hc_loans_2020": sum(1 for r in core_loans if r["year"] == 2020),
        "state_hc_dollars_2020": float(state_hc_2020_dol),
        "state_hc_loans_2021": sum(1 for r in core_loans if r["year"] == 2021),
        "state_sec62_loans_2020": sum(1 for r in sec62_loans_list if r["year"] == 2020),
        "state_sec62_dollars_2020": float(sum(r["amount"] for r in sec62_loans_list if r["year"] == 2020)),
        "state_socwork_dollars_2020": float(
            sum(
                r["amount"]
                for r in sec62_loans_list
                if r["year"] == 2020 and r["naics4"] in ("6241", "6242", "6243")
            )
        ),
        "state_daycare_dollars_2020": float(
            sum(r["amount"] for r in sec62_loans_list if r["year"] == 2020 and r["naics4"] == "6244")
        ),
        "state_phase1_share_2020": float(state_hc_2020_p1 / max(state_hc_2020_dol, 1.0)),
        "n_non_tx_banks": int(non_tx_bank_speed.height),
        "n_tx_cities_mapped": int(tx_city_county_lookup["city_clean"].n_unique())
        if tx_city_county_lookup.height > 0
        else 0,
        "ic_share_all_years": float(
            sum(1 for r in core_loans if r["is_ic_1099"]) / len(core_loans)
        )
        if core_loans
        else 0.0,
        "ic_share_2020": float(
            sum(1 for r in core_loans if r["year"] == 2020 and r["is_ic_1099"])
            / max(sum(1 for r in core_loans if r["year"] == 2020), 1)
        ),
        "ha_loans_all_years": sum(1 for r in core_loans if r["is_ha"]),
        "ha_loans_2020": sum(1 for r in core_loans if r["year"] == 2020 and r["is_ha"]),
        "ha_loans_naics622": sum(1 for r in core_loans if r["naics3"] == "622" and r["is_ha"]),
        "ha_counties_2020": sum(1 for r in cty_rows if r["has_ha_borrower_2020"]),
        "n_zip_fallback": int(n_zip_fallback),
        "n_unmatched": int(n_unmatched),
        "dollars_unmatched": float(dollars_unmatched),
        "unmatched_sample": [
            {
                "naics3": r["naics3"],
                "year": r["year"],
                "qtr": r["qtr"],
                "amount": r["amount"],
                "county_clean": r["county_clean"],
                "zip5": r["zip5"],
            }
            for r in unmatched_core
        ],
    }

    return {
        "county_summary": county_summary,
        "subsector_summary": subsector_summary,
        "tier_county_summary": tier_county_summary,
        "non_tx_bank_speed": non_tx_bank_speed,
        "tx_city_county_lookup": tx_city_county_lookup,
        "national_naics2_shares": national_naics2_shares,
        "national_naics2_shares_2020": national_naics2_shares_2020,
        "national_naics2_shares_all": national_naics2_shares_all,
        "audit_stats": audit_stats,
    }


def run_sba_ppp_pipeline(
    state_fips_tbl: pl.DataFrame,
    zip_crosswalk: pl.DataFrame,
    cfg: StudyConfig = DEFAULT_CONFIG,
) -> Dict[str, Any]:
    raw_files = ensure_sba_ppp_raw(cfg.sub_raw("sba_ppp"))
    unique_files, dedup_log = dedup_sba_input_files(raw_files, hash_all=True)
    return process_sba_ppp_files(
        file_paths=unique_files,
        state_fips_tbl=state_fips_tbl,
        zip_crosswalk=zip_crosswalk,
        dedup_log=dedup_log,
        cfg=cfg,
    )
