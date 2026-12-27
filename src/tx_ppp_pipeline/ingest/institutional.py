"""Institutional datasets: Census CBP 2019 (<500-emp shares), FDIC SOD June 2019, and HHS PRF."""

from __future__ import annotations

import csv
import io
import json
import math
import re
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import polars as pl

from tx_ppp_pipeline.config import DEFAULT_CONFIG, StudyConfig
from tx_ppp_pipeline.utils import (
    assert_no_pii,
    download_atomic,
    log_msg,
    normalize_bank_name,
    normalize_city_name,
    pad_fips5,
    safe_mean,
)

CBP_2019_URL = "https://www2.census.gov/programs-surveys/cbp/datasets/2019/cbp19co.zip"
FDIC_SOD_2019_TX_URL = (
    "https://api.fdic.gov/banks/sod?"
    "filters=YEAR%3A2019%20AND%20STALPBR%3ATX"
    "&fields=YEAR,CERT,NAMEFULL,STALPBR,STCNTYBR,CNTYNAMB,DEPSUMBR,ASSET,BKCLASS,SPECGRPN"
    "&limit=10000&format=json"
)
HHS_PRF_CSV_URL = "https://taggs.hhs.gov/Content/Data/HHS_Provider_Relief_Fund.csv"
HHS_PRF_SOCRATA_TX_URL = (
    "https://data.cdc.gov/resource/kh8y-3es6.json?%24where=state%3D%27TX%27&%24limit=50000"
)

_CBP_BIN_COLS = (
    "n<5",
    "n5_9",
    "n10_19",
    "n20_49",
    "n50_99",
    "n100_249",
    "n250_499",
    "n500_999",
    "n1000",
)
_CBP_MIDPOINTS = np.array([2.5, 7.0, 14.5, 34.5, 74.5, 174.5, 374.5, 749.5, 2000.0], dtype=np.float64)
_CBP_DEFAULT_PRIOR = np.array(
    [0.45, 0.22, 0.14, 0.10, 0.045, 0.025, 0.012, 0.005, 0.003], dtype=np.float64
)


# ==============================================================================
# 1. Census 2019 County Business Patterns (<500-Employee Eligibility Shares)
# ==============================================================================


def ensure_cbp_2019_raw(raw_cbp_dir: Path) -> Path:
    dest = raw_cbp_dir / "cbp19co.zip"
    if not dest.exists() or dest.stat().st_size < 1_000_000:
        download_atomic(CBP_2019_URL, dest, min_bytes=1_000_000, timeout_sec=300.0, expect_binary=True)
    else:
        log_msg(f"Using cached Census CBP 2019 zip: {dest.name}")
    return dest


def _map_cbp_sector(naics_clean: str) -> Optional[str]:
    if naics_clean in ("62", "621", "622", "623", "624", "6211", "6212", "6213", "6214", "6216", "6244", "54", "72", "23"):
        return naics_clean
    if naics_clean in ("6241", "6242", "6243"):
        return "SOCWORK_6241_6243"
    if naics_clean in ("44", "45"):
        return "44_45"
    return None


def _parse_cbp_bin(val: Any) -> float:
    if val is None:
        return math.nan
    s = str(val).strip()
    if s in ("", "N", "-"):
        return math.nan
    try:
        return float(s)
    except ValueError:
        return math.nan


def parse_cbp_2019_rows(
    records: List[Dict[str, Any]], state_fips: str = DEFAULT_CONFIG.state_fips
) -> pl.DataFrame:
    """Exact port of parse_cbp_2019_df() with feasible statewide priors & <500 mathematical bound."""
    tx_rows: List[Dict[str, Any]] = []
    for raw in records:
        r = {k.strip().lower(): v for k, v in raw.items()}
        fp_st = f"{int(float(r['fipstate'])):02d}"
        fp_ct = f"{int(float(r['fipscty'])):03d}"
        if fp_st != state_fips or fp_ct == "999":
            continue
        naics_clean = re.sub(r"[-/]+$", "", str(r.get("naics", "")).strip())
        est_raw = r.get("est")
        try:
            est_tot = float(est_raw) if est_raw not in (None, "") else math.nan
        except ValueError:
            est_tot = math.nan
        emp_raw = r.get("emp")
        try:
            emp_tot = float(emp_raw) if emp_raw not in (None, "") else math.nan
        except ValueError:
            emp_tot = math.nan
        tx_rows.append(
            {
                "fips": f"{fp_st}{fp_ct}",
                "naics_clean": naics_clean,
                "sector_map": _map_cbp_sector(naics_clean),
                "est_tot": est_tot,
                "emp_tot": emp_tot,
                "bins": np.array([_parse_cbp_bin(r.get(bc)) for bc in _CBP_BIN_COLS], dtype=np.float64),
            }
        )

    # Statewide disclosed establishment priors by sector
    prior_sums: Dict[str, np.ndarray] = {}
    for row in tx_rows:
        sc = row["sector_map"]
        if sc is None:
            continue
        arr = prior_sums.setdefault(sc, np.zeros(9, dtype=np.float64))
        finite = np.isfinite(row["bins"])
        arr[finite] += row["bins"][finite]

    def get_prior(sc: str) -> np.ndarray:
        if sc == "HC_621_623":
            v = sum(
                (prior_sums.get(k, np.zeros(9, dtype=np.float64)) for k in ("621", "622", "623")),
                np.zeros(9, dtype=np.float64),
            )
        else:
            v = prior_sums.get(sc, np.zeros(9, dtype=np.float64))
        tot = float(np.sum(v))
        if not math.isfinite(tot) or tot <= 0.0:
            return _CBP_DEFAULT_PRIOR.copy()
        return (v + 0.001 * tot * _CBP_DEFAULT_PRIOR) / (tot * 1.001)

    def compute_shares(subset: List[Dict[str, Any]], override_sector: Optional[str] = None) -> List[Dict[str, Any]]:
        grp: Dict[Tuple[str, str], List[float]] = {}  # [est, estab_lt500, est_all, emp_lt500, emp_all]
        for row in subset:
            sc = override_sector if override_sector is not None else row["sector_map"]
            if sc is None:
                continue
            mat = row["bins"].copy()
            est_tot = 0.0 if (math.isnan(row["est_tot"]) or row["est_tot"] < 0) else row["est_tot"]
            emp_tot = math.nan if (math.isnan(row["emp_tot"]) or row["emp_tot"] < 0) else row["emp_tot"]
            disclosed_est = float(np.nansum(mat))
            mat_zero = np.where(np.isnan(mat), 0.0, mat)
            disclosed_emp = float(mat_zero @ _CBP_MIDPOINTS)
            resid_est = max(est_tot - disclosed_est, 0.0)
            resid_emp = max(emp_tot - disclosed_emp, 0.0) if not math.isnan(emp_tot) else math.nan

            na_idx = np.where(np.isnan(mat))[0]
            if len(na_idx) > 0:
                if resid_est <= 0.0:
                    mat[na_idx] = 0.0
                else:
                    w = get_prior(sc)[na_idx].copy()
                    if not math.isnan(emp_tot) and emp_tot < 500.0:
                        w[na_idx >= 7] = 0.0  # R bins 8,9 -> 0-based indices 7,8
                    elif not math.isnan(resid_emp):
                        w[_CBP_MIDPOINTS[na_idx] > max(resid_emp * 1.5, 50.0)] = 0.0
                    if float(np.sum(w)) <= 0.0:
                        w = np.zeros(len(na_idx), dtype=np.float64)
                        w[0] = 1.0
                    mat[na_idx] = resid_est * (w / float(np.sum(w)))

            est_lt500 = float(np.nansum(mat[:7]))
            est_all = float(np.nansum(mat))
            emp_lt500_imp = float(mat[:7] @ _CBP_MIDPOINTS[:7])
            emp_all_imp = float(mat @ _CBP_MIDPOINTS)

            if not math.isnan(emp_tot) and 0.0 < emp_tot < 500.0:
                emp_lt500_imp = emp_tot
                emp_all_imp = emp_tot
                est_lt500 = est_tot
                est_all = est_tot

            slot = grp.setdefault((row["fips"], sc), [0.0, 0.0, 0.0, 0.0, 0.0])
            slot[0] += est_tot
            slot[1] += est_lt500
            slot[2] += est_all
            slot[3] += emp_lt500_imp
            slot[4] += emp_all_imp

        out_list: List[Dict[str, Any]] = []
        for (fips, sc), (est_s, est_lt, est_al, emp_lt, emp_al) in sorted(grp.items()):
            out_list.append(
                {
                    "fips": fips,
                    "sector_code": sc,
                    "cbp_est": est_s,
                    "cbp_estab_lt500": est_lt,
                    "cbp_estab_lt500_share": min(max(est_lt / est_al, 0.05), 1.0) if est_al > 0 else None,
                    "cbp_emp_lt500_share": min(max(emp_lt / emp_al, 0.05), 1.0) if emp_al > 0 else None,
                }
            )
        return out_list

    mapped_rows = compute_shares([r for r in tx_rows if r["sector_map"] is not None])
    hc_rows = compute_shares([r for r in tx_rows if r["naics_clean"] in ("621", "622", "623")], override_sector="HC_621_623")
    dedup_map = {(r["fips"], r["sector_code"]): r for r in mapped_rows + hc_rows}
    if not dedup_map:
        return pl.DataFrame(
            schema={
                "fips": pl.Utf8,
                "sector_code": pl.Utf8,
                "cbp_est": pl.Float64,
                "cbp_estab_lt500": pl.Float64,
                "cbp_estab_lt500_share": pl.Float64,
                "cbp_emp_lt500_share": pl.Float64,
            }
        )
    return pl.DataFrame(list(dedup_map.values()), infer_schema_length=None).sort(["fips", "sector_code"])


def load_cbp_2019(state_fips_tbl: pl.DataFrame, cfg: StudyConfig = DEFAULT_CONFIG) -> pl.DataFrame:
    zip_fp = ensure_cbp_2019_raw(cfg.sub_raw("cbp"))
    records: List[Dict[str, Any]] = []
    with zipfile.ZipFile(zip_fp) as zf:
        with zf.open("cbp19co.txt") as raw_fh:
            text_fh = io.TextIOWrapper(raw_fh, encoding="latin-1", newline="")
            reader = csv.DictReader(text_fh)
            for row in reader:
                if row.get("fipstate", "").strip().zfill(2) == cfg.state_fips:
                    records.append(row)
    parsed = parse_cbp_2019_rows(records, state_fips=cfg.state_fips)

    all_fips = sorted(set(state_fips_tbl["fips"].to_list()))
    skel = pl.DataFrame(
        [{"fips": f, "sector_code": sc} for f in all_fips for sc in cfg.all_sector_codes]
    )
    out = skel.join(parsed, on=["fips", "sector_code"], how="left").sort(["fips", "sector_code"])
    assert_no_pii(out, "cbp_2019")
    hc_med = out.filter(pl.col("sector_code") == "HC_621_623")["cbp_emp_lt500_share"].median()
    h_med = out.filter(pl.col("sector_code") == "622")["cbp_emp_lt500_share"].median()
    d_med = out.filter(pl.col("sector_code") == "6212")["cbp_emp_lt500_share"].median()
    log_msg(
        f"Loaded Census CBP 2019 (TX): {out.height:,} rows; median HC 621-623 <500-emp share = "
        f"{100 * hc_med:.1f}% (Hospital 622 median = {100 * h_med:.1f}%, Dental 6212 = {100 * d_med:.1f}%)."
    )
    return out


# ==============================================================================
# 2. FDIC Summary of Deposits June 2019 (Community-Bank & Bartik Speed IVs)
# ==============================================================================


def ensure_fdic_sod_raw(raw_fdic_dir: Path) -> Path:
    dest = raw_fdic_dir / "fdic_sod_2019_tx.json"
    if not dest.exists() or dest.stat().st_size < 100_000:
        download_atomic(FDIC_SOD_2019_TX_URL, dest, min_bytes=100_000, timeout_sec=180.0, reject_html=True)
    else:
        log_msg(f"Using cached FDIC SOD 2019 TX JSON: {dest.name}")
    return dest


def parse_fdic_sod_rows(
    branches: List[Dict[str, Any]],
    state_fips_tbl: pl.DataFrame,
    acs_2019: pl.DataFrame,
    non_tx_bank_speed: pl.DataFrame,
) -> Dict[str, Any]:
    valid_fips = sorted(set(state_fips_tbl["fips"].to_list()))
    valid_set = set(valid_fips)
    pop_map = {
        r["fips"]: r["total_pop_2019"] for r in acs_2019.iter_rows(named=True)
    }

    speed_clean: Dict[str, float] = {}
    for r in non_tx_bank_speed.iter_rows(named=True):
        bk = r["bank_key"]
        if bk and (r["non_tx_loans_2020"] or 0) >= 25 and bk not in speed_clean:
            val = r["non_tx_p1_share_loans"]
            if val is not None:
                speed_clean[bk] = float(val)

    br_list: List[Dict[str, Any]] = []
    for raw in branches:
        fips = pad_fips5(raw.get("STCNTYBR"))
        if not fips or fips not in valid_set:
            continue
        try:
            dep = float(raw.get("DEPSUMBR"))
        except (TypeError, ValueError):
            continue
        if not math.isfinite(dep) or dep <= 0:
            continue
        asset_raw = raw.get("ASSET")
        try:
            asset_k = float(asset_raw) if asset_raw is not None else math.nan
        except (TypeError, ValueError):
            asset_k = math.nan
        if math.isfinite(asset_k) and asset_k >= 50_000_000:
            tier = "Large/Mega (>=$50B)"
        elif math.isfinite(asset_k) and asset_k >= 10_000_000:
            tier = "Regional ($10B-$50B)"
        else:
            tier = "Community (<$10B)"
        bkey = normalize_bank_name(raw.get("NAMEFULL"))
        matched_speed = speed_clean.get(bkey) if bkey else None
        br_list.append(
            {
                "fips": fips,
                "cert": str(raw.get("CERT")),
                "bank_label": str(raw.get("NAMEFULL", "")).strip(),
                "bank_key": bkey,
                "dep": dep,
                "asset_tier": tier,
                "is_comm_bank": tier == "Community (<$10B)",
                "is_mega_bank": tier == "Large/Mega (>=$50B)",
                "is_top4_tier": math.isfinite(asset_k) and asset_k >= 250_000_000,
                "direct_sba_match": matched_speed is not None,
                "non_tx_p1_share_loans": matched_speed,
            }
        )

    # Deposit-weighted asset-tier fallback means for TX-only local charters
    tier_num: Dict[str, float] = {}
    tier_den: Dict[str, float] = {}
    glob_num = 0.0
    glob_den = 0.0
    for b in br_list:
        if b["direct_sba_match"]:
            sp = b["non_tx_p1_share_loans"]
            dp = b["dep"]
            tier_num[b["asset_tier"]] = tier_num.get(b["asset_tier"], 0.0) + sp * dp
            tier_den[b["asset_tier"]] = tier_den.get(b["asset_tier"], 0.0) + dp
            glob_num += sp * dp
            glob_den += dp
    tier_means = {t: (tier_num[t] / tier_den[t]) for t in tier_den if tier_den[t] > 0}
    glob_mean = (glob_num / glob_den) if glob_den > 0 else None

    for b in br_list:
        if b["direct_sba_match"]:
            b["bank_speed_ltx"] = b["non_tx_p1_share_loans"]
        else:
            b["bank_speed_ltx"] = tier_means.get(b["asset_tier"], glob_mean)

    # County x bank charter aggregation
    cb_grp: Dict[Tuple[str, str, str, Optional[str], str, bool, bool, bool, bool], Dict[str, Any]] = {}
    cty_tot_dep: Dict[str, float] = {}
    for b in br_list:
        k = (
            b["fips"],
            b["cert"],
            b["bank_label"],
            b["bank_key"],
            b["asset_tier"],
            b["is_comm_bank"],
            b["is_mega_bank"],
            b["is_top4_tier"],
            b["direct_sba_match"],
        )
        slot = cb_grp.get(k)
        if slot is None:
            cb_grp[k] = {"dep": b["dep"], "branches": 1, "speeds": [b["bank_speed_ltx"]]}
        else:
            slot["dep"] += b["dep"]
            slot["branches"] += 1
            slot["speeds"].append(b["bank_speed_ltx"])
        cty_tot_dep[b["fips"]] = cty_tot_dep.get(b["fips"], 0.0) + b["dep"]

    cty_bank_rows = []
    for k, s in cb_grp.items():
        fips = k[0]
        cty_bank_rows.append(
            {
                "fips": fips,
                "cert": k[1],
                "bank_label": k[2],
                "bank_key": k[3],
                "asset_tier": k[4],
                "is_comm_bank": k[5],
                "is_mega_bank": k[6],
                "is_top4_tier": k[7],
                "direct_sba_match": k[8],
                "bank_dep": s["dep"],
                "bank_branches": s["branches"],
                "bank_speed_ltx": safe_mean(s["speeds"]),
                "dep_share": s["dep"] / cty_tot_dep[fips],
            }
        )

    # County-level FDIC table (254 x 11)
    by_fips: Dict[str, List[Dict[str, Any]]] = {}
    for r in cty_bank_rows:
        by_fips.setdefault(r["fips"], []).append(r)

    county_rows = []
    for fips in valid_fips:
        grp = by_fips.get(fips)
        pop = pop_map.get(fips)
        if not grp:
            county_rows.append(
                {
                    "fips": fips,
                    "fdic_total_dep_2019": None,
                    "fdic_n_branches_2019": None,
                    "fdic_n_banks_2019": None,
                    "fdic_comm_dep_share_2019": None,
                    "fdic_mega_dep_share_2019": None,
                    "fdic_top4_dep_share_2019": None,
                    "fdic_bartik_speed_iv": None,
                    "fdic_direct_match_dep_share": None,
                    "fdic_hhi_2019": None,
                    "fdic_branches_per_10k_2019": None,
                }
            )
            continue
        n_br = sum(r["bank_branches"] for r in grp)
        county_rows.append(
            {
                "fips": fips,
                "fdic_total_dep_2019": float(sum(r["bank_dep"] for r in grp)),
                "fdic_n_branches_2019": int(n_br),
                "fdic_n_banks_2019": len(grp),
                "fdic_comm_dep_share_2019": float(sum(r["dep_share"] for r in grp if r["is_comm_bank"])),
                "fdic_mega_dep_share_2019": float(sum(r["dep_share"] for r in grp if r["is_mega_bank"])),
                "fdic_top4_dep_share_2019": float(sum(r["dep_share"] for r in grp if r["is_top4_tier"])),
                "fdic_bartik_speed_iv": float(
                    sum(r["dep_share"] * r["bank_speed_ltx"] for r in grp if r["bank_speed_ltx"] is not None)
                ),
                "fdic_direct_match_dep_share": float(
                    sum(r["dep_share"] for r in grp if r["direct_sba_match"])
                ),
                "fdic_hhi_2019": float(sum(r["dep_share"] ** 2 for r in grp)),
                "fdic_branches_per_10k_2019": (10000.0 * n_br / pop) if (pop and pop > 0) else None,
            }
        )
    county_fdic = pl.DataFrame(county_rows, infer_schema_length=None)

    # Bank summary (504 x 10)
    n_banked = len(by_fips)
    bk_grp: Dict[Tuple[str, str, str, bool], List[Dict[str, Any]]] = {}
    for r in cty_bank_rows:
        bk_grp.setdefault((r["cert"], r["bank_label"], r["asset_tier"], r["direct_sba_match"]), []).append(r)
    tot_tx_dep = sum(r["bank_dep"] for r in cty_bank_rows)
    bank_summary_rows = []
    for (cert, lbl, tier, dmatch), grp in bk_grp.items():
        b_dep = sum(r["bank_dep"] for r in grp)
        bank_summary_rows.append(
            {
                "cert": cert,
                "bank_label": lbl,
                "asset_tier": tier,
                "direct_sba_match": dmatch,
                "tx_total_dep_2019": float(b_dep),
                "tx_n_counties": len({r["fips"] for r in grp}),
                "tx_n_branches": int(sum(r["bank_branches"] for r in grp)),
                "mean_county_share": float(sum(r["dep_share"] for r in grp) / n_banked) if n_banked > 0 else None,
                "bank_speed_ltx": safe_mean([r["bank_speed_ltx"] for r in grp]),
                "tx_dep_share": float(b_dep / tot_tx_dep) if tot_tx_dep > 0 else None,
            }
        )
    bank_summary_rows.sort(key=lambda x: (-x["tx_total_dep_2019"], x["cert"]))
    bank_summary = pl.DataFrame(bank_summary_rows, infer_schema_length=None)

    # Top 25 bank shares wide matrix (147 x 26)
    top_certs = [r["cert"] for r in bank_summary_rows[:25]]
    top_cert_set = set(top_certs)
    wide_map: Dict[str, Dict[str, float]] = {}
    for r in cty_bank_rows:
        if r["cert"] in top_cert_set:
            slot = wide_map.setdefault(r["fips"], {})
            slot[f"s_{r['cert']}"] = r["dep_share"]
    top_bank_rows = []
    for fips in sorted(wide_map.keys()):
        row = {"fips": fips}
        for cert in top_certs:
            row[f"s_{cert}"] = float(wide_map[fips].get(f"s_{cert}", 0.0))
        top_bank_rows.append(row)
    top_bank_shares = pl.DataFrame(top_bank_rows)

    match_pct = (
        100.0 * sum(b["dep"] for b in br_list if b["direct_sba_match"]) / sum(b["dep"] for b in br_list)
        if br_list
        else 0.0
    )
    audit = {
        "n_branches": len(br_list),
        "n_banked_counties": n_banked,
        "n_unique_certs": len({b["cert"] for b in br_list}),
        "direct_match_dep_pct": float(match_pct),
    }
    assert_no_pii(county_fdic, "fdic_res.county_fdic")
    log_msg(
        f"Loaded FDIC SOD 2019 (TX): {audit['n_branches']:,} branches across {n_banked} counties; "
        f"{match_pct:.1f}% of TX bank deposits matched directly to multi-state SBA lenders."
    )
    return {
        "county_fdic": county_fdic,
        "bank_summary": bank_summary,
        "top_bank_shares": top_bank_shares,
        "audit": audit,
    }


def load_fdic_sod_2019(
    state_fips_tbl: pl.DataFrame,
    acs_2019: pl.DataFrame,
    non_tx_bank_speed: pl.DataFrame,
    cfg: StudyConfig = DEFAULT_CONFIG,
) -> Dict[str, Any]:
    fp = ensure_fdic_sod_raw(cfg.sub_raw("fdic"))
    parsed = json.loads(fp.read_text(encoding="utf-8"))
    raw_items = parsed.get("data", [])
    branches = [item["data"] if isinstance(item, dict) and "data" in item else item for item in raw_items]
    if len(branches) < 1000:
        raise ValueError("Unexpected FDIC SOD 2019 response structure.")
    return parse_fdic_sod_rows(branches, state_fips_tbl, acs_2019, non_tx_bank_speed)


# ==============================================================================
# 3. HHS Provider Relief Fund (Immediate Provider Name Removal)
# ==============================================================================


def ensure_hhs_prf_raw(raw_prf_dir: Path) -> Tuple[str, Path]:
    csv_dest = raw_prf_dir / "HHS_Provider_Relief_Fund.csv"
    json_dest = raw_prf_dir / "hhs_prf_tx_socrata.json"
    if csv_dest.exists() and csv_dest.stat().st_size > 5_000_000:
        log_msg(f"Using cached HHS PRF TAGGS CSV: {csv_dest.name}")
        return "csv", csv_dest
    if json_dest.exists() and json_dest.stat().st_size > 100_000:
        log_msg(f"Using cached HHS PRF TX Socrata JSON: {json_dest.name}")
        return "json", json_dest
    try:
        download_atomic(HHS_PRF_CSV_URL, csv_dest, max_tries=3, timeout_sec=240.0, min_bytes=5_000_000, reject_html=True)
        return "csv", csv_dest
    except Exception as exc:
        log_msg(f"TAGGS PRF CSV download failed, falling back to CDC Socrata TX API: {exc}")
    download_atomic(HHS_PRF_SOCRATA_TX_URL, json_dest, max_tries=4, timeout_sec=240.0, min_bytes=100_000, reject_html=True)
    return "json", json_dest


def aggregate_hhs_prf_rows(
    records: List[Dict[str, Any]],
    state_fips_tbl: pl.DataFrame,
    tx_city_county_lookup: pl.DataFrame,
    place_county_lookup: pl.DataFrame,
    state_abbr: str = DEFAULT_CONFIG.state_abbr,
) -> Dict[str, Any]:
    """Strip provider names immediately and allocate TX grant payments to counties."""
    city_totals: Dict[str, Tuple[float, int]] = {}
    n_tx = 0
    total_tx_dol = 0.0

    for raw in records:
        r = {re.sub(r"[^a-zA-Z0-9]", "", k).lower(): v for k, v in raw.items()}
        if str(r.get("state", "")).strip().upper() != state_abbr:
            continue
        pay_str = re.sub(r"[^0-9.]", "", str(r.get("payment", "")))
        if not pay_str:
            continue
        try:
            pay = float(pay_str)
        except ValueError:
            continue
        if not math.isfinite(pay) or pay <= 0:
            continue
        cc = normalize_city_name(str(r.get("city", ""))) or ""
        prev_d, prev_c = city_totals.get(cc, (0.0, 0))
        city_totals[cc] = (prev_d + pay, prev_c + 1)
        n_tx += 1
        total_tx_dol += pay

    sba_city_wt: Dict[str, List[Tuple[str, float]]] = {}
    for row in tx_city_county_lookup.iter_rows(named=True):
        sba_city_wt.setdefault(row["city_clean"], []).append(
            (pad_fips5(row["fips"]) or "", float(row["city_county_weight"]))
        )

    place_map = {
        row["city_clean"]: pad_fips5(row["fips_place"])
        for row in place_county_lookup.iter_rows(named=True)
    }

    county_dol: Dict[str, float] = {}
    county_cnt: Dict[str, float] = {}
    sba_matched_fips = set()
    n_place_fb = 0
    matched_dol = 0.0

    for cc, (dol, cnt) in city_totals.items():
        weights = sba_city_wt.get(cc)
        if weights:
            for fips, wt in weights:
                d_part = dol * wt
                c_part = cnt * wt
                county_dol[fips] = county_dol.get(fips, 0.0) + d_part
                county_cnt[fips] = county_cnt.get(fips, 0.0) + c_part
                matched_dol += d_part
                sba_matched_fips.add(fips)
        else:
            fp = place_map.get(cc)
            if fp:
                county_dol[fp] = county_dol.get(fp, 0.0) + dol
                county_cnt[fp] = county_cnt.get(fp, 0.0) + float(cnt)
                matched_dol += dol
                n_place_fb += 1

    all_fips = sorted(set(state_fips_tbl["fips"].to_list()))
    county_prf = pl.DataFrame(
        [
            {
                "fips": f,
                "prf_total_dollars": float(county_dol.get(f, 0.0)),
                "prf_provider_equiv": float(county_cnt.get(f, 0.0)),
            }
            for f in all_fips
        ]
    )
    assert_no_pii(county_prf, "prf_res.county_prf")
    match_pct = (100.0 * matched_dol / total_tx_dol) if total_tx_dol > 0 else 0.0
    log_msg(
        f"Aggregated HHS PRF (TX): {n_tx:,} provider attestations (${total_tx_dol / 1e9:.2f}B); "
        f"matched {match_pct:.2f}% of dollars to TX counties ({n_place_fb} via Census Place fallback)."
    )
    return {
        "county_prf": county_prf,
        "audit": {
            "n_tx_attestations": n_tx,
            "total_tx_prf_dollars": float(total_tx_dol),
            "matched_tx_prf_dollars": float(matched_dol),
            "match_pct": float(match_pct),
            "n_sba_city_matches": len(sba_matched_fips),
            "n_place_fallback_cities": n_place_fb,
        },
    }


def load_hhs_prf(
    state_fips_tbl: pl.DataFrame,
    tx_city_county_lookup: pl.DataFrame,
    place_county_lookup: pl.DataFrame,
    cfg: StudyConfig = DEFAULT_CONFIG,
) -> Dict[str, Any]:
    fmt, path = ensure_hhs_prf_raw(cfg.sub_raw("hhs_prf"))
    if fmt == "csv":
        with path.open("r", encoding="utf-8-sig", newline="") as fh:
            records = list(csv.DictReader(fh))
    else:
        records = json.loads(path.read_text(encoding="utf-8"))
    return aggregate_hhs_prf_rows(
        records, state_fips_tbl, tx_city_county_lookup, place_county_lookup, state_abbr=cfg.state_abbr
    )
