"""BLS QCEW quarterly & 72-month employment ingestion (2017-2022, 19 NAICS codes) via DuckDB & Polars.

Enforces exact BLS confidentiality suppression semantics:
  - disclosure_code == 'N' -> explicit None (confidential, never zero)
  - '-' / blank with non-'N' disclosure -> genuine 0.0
Retains private (own_code=5), local-govt (3), and state-govt (2) series.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import duckdb
import polars as pl

from tx_ppp_pipeline.config import DEFAULT_CONFIG, StudyConfig
from tx_ppp_pipeline.utils import download_atomic, log_msg, pad_fips5, safe_sum

BLS_QCEW_API_BASE = "https://data.bls.gov/cew/data/api"


def ensure_bls_qcew_raw(
    raw_qcew_dir: Path,
    cfg: StudyConfig = DEFAULT_CONFIG,
    max_workers: int = 8,
) -> List[Path]:
    raw_qcew_dir.mkdir(parents=True, exist_ok=True)
    expected: List[Tuple[str, Path]] = []
    for yr in cfg.years_full:
        for qtr in (1, 2, 3, 4):
            for naics in cfg.qcew_fetch_codes:
                dest = raw_qcew_dir / f"{yr}_q{qtr}_naics_{naics}.csv"
                url = f"{BLS_QCEW_API_BASE}/{yr}/{qtr}/industry/{naics}.csv"
                expected.append((url, dest))

    missing = [(u, d) for u, d in expected if not d.exists() or d.stat().st_size < 200]
    if not missing:
        log_msg(f"Found all {len(expected)} cached BLS QCEW quarterly CSVs — skipping download.")
        return sorted(d for _, d in expected)

    log_msg(f"Downloading {len(missing)} missing BLS QCEW CSVs (2017-2022) in parallel ...")
    done = 0
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {
            pool.submit(
                download_atomic, u, d, max_tries=4, timeout_sec=120.0, min_bytes=200, reject_html=True
            ): d
            for u, d in missing
        }
        for fut in as_completed(futs):
            fut.result()
            done += 1
            if done % 60 == 0 or done == len(missing):
                log_msg(f"  -> BLS QCEW download progress: {done}/{len(missing)}")

    return sorted(d for _, d in expected)


def _parse_qcew_num(x: Optional[str]) -> Optional[float]:
    if x is None:
        return 0.0
    s = str(x).strip()
    if s in ("", "-", "."):
        return 0.0
    try:
        return float(s)
    except ValueError:
        return None


def _sum_guarded(vals: List[Optional[float]], supps: List[bool]) -> Optional[float]:
    """Return None when all sub-industries are suppressed OR observed sum == 0 with any suppressed row."""
    obs = [v for v, sp in zip(vals, supps) if not sp]
    if not obs:
        return None
    s = sum(v for v in obs if v is not None)
    if s == 0.0 and any(supps):
        return None
    return float(s)


def _agg_group_qtr(rows: List[Dict[str, Any]], group_label: str) -> List[Dict[str, Any]]:
    grouped: Dict[Tuple[str, int, int], List[Dict[str, Any]]] = {}
    for r in rows:
        grouped.setdefault((r["fips"], r["year"], r["qtr"]), []).append(r)

    out: List[Dict[str, Any]] = []
    for (fips, yr, qtr), grp in sorted(grouped.items()):
        supps = [bool(x["is_suppressed"]) for x in grp]
        q_emp = _sum_guarded([x["qtrly_emp"] for x in grp], supps)
        ok_w = [
            x
            for x in grp
            if not x["is_suppressed"]
            and x["qtrly_emp"] is not None
            and x["qtrly_emp"] > 0
            and x["total_qtrly_wages"] is not None
        ]
        if ok_w:
            avg_w = (sum(x["total_qtrly_wages"] for x in ok_w) / sum(x["qtrly_emp"] for x in ok_w)) / 13.0
        else:
            avg_w = None
        any_supp = any(supps)
        out.append(
            {
                "fips": fips,
                "year": yr,
                "qtr": qtr,
                "sector_code": group_label,
                "is_suppressed": (q_emp is None) and any_supp,
                "n_subsectors_reported": len(grp),
                "n_subsectors_suppressed": sum(supps),
                "n_subsectors_observed": sum(1 for sp in supps if not sp),
                "any_subsector_suppressed": any_supp,
                "m1_emp": _sum_guarded([x["m1_emp"] for x in grp], supps),
                "m2_emp": _sum_guarded([x["m2_emp"] for x in grp], supps),
                "m3_emp": _sum_guarded([x["m3_emp"] for x in grp], supps),
                "qtrly_emp": q_emp,
                "total_qtrly_wages": _sum_guarded([x["total_qtrly_wages"] for x in grp], supps),
                "avg_wkly_wage": avg_w,
                "qtrly_estabs": float(sum(x["qtrly_estabs"] for x in grp if x["qtrly_estabs"] is not None)),
            }
        )
    return out


def process_bls_qcew(
    files: List[Path],
    state_fips_tbl: Optional[pl.DataFrame] = None,
    cfg: StudyConfig = DEFAULT_CONFIG,
) -> Dict[str, pl.DataFrame]:
    """Read raw QCEW CSVs with DuckDB, enforce confidentiality rules, and emit quarterly + monthly tables."""
    con = duckdb.connect()
    con.execute("PRAGMA threads=4")
    file_list = [str(f) for f in files]
    raw_rows = con.execute(
        """
        SELECT
            CAST(area_fips AS VARCHAR) AS area_fips,
            CAST(year AS VARCHAR) AS year,
            CAST(qtr AS VARCHAR) AS qtr,
            CASE
                WHEN CAST(industry_code AS VARCHAR) IN ('44-45', '44_45') THEN '44_45'
                ELSE CAST(industry_code AS VARCHAR)
            END AS ind_code,
            CAST(own_code AS VARCHAR) AS own_code,
            CAST(agglvl_code AS VARCHAR) AS agglvl_code,
            CAST(disclosure_code AS VARCHAR) AS disclosure_code,
            CAST(month1_emplvl AS VARCHAR) AS month1_emplvl,
            CAST(month2_emplvl AS VARCHAR) AS month2_emplvl,
            CAST(month3_emplvl AS VARCHAR) AS month3_emplvl,
            CAST(total_qtrly_wages AS VARCHAR) AS total_qtrly_wages,
            CAST(avg_wkly_wage AS VARCHAR) AS avg_wkly_wage,
            CAST(qtrly_estabs AS VARCHAR) AS qtrly_estabs
        FROM read_csv(?, header=true, all_varchar=true, union_by_name=true)
        WHERE substr(CAST(area_fips AS VARCHAR), 1, 2) = ?
          AND (
              (CAST(industry_code AS VARCHAR) = '10' AND CAST(agglvl_code AS VARCHAR) = '71' AND CAST(own_code AS VARCHAR) IN ('2', '3', '5'))
              OR (CAST(industry_code AS VARCHAR) IN ('62', '54', '72', '44-45', '44_45', '23') AND CAST(agglvl_code AS VARCHAR) = '74' AND CAST(own_code AS VARCHAR) IN ('2', '3', '5'))
              OR (CAST(industry_code AS VARCHAR) IN ('621', '622', '623', '624') AND CAST(agglvl_code AS VARCHAR) = '75' AND CAST(own_code AS VARCHAR) IN ('2', '3', '5'))
              OR (CAST(industry_code AS VARCHAR) IN ('6211', '6212', '6213', '6214', '6216', '6241', '6242', '6243', '6244') AND CAST(agglvl_code AS VARCHAR) = '76' AND CAST(own_code AS VARCHAR) = '5')
          )
        """,
        [file_list, cfg.state_fips],
    ).fetchall()
    con.close()

    valid_fips = (
        set(pad_fips5(f) for f in state_fips_tbl["fips"].to_list())
        if state_fips_tbl is not None
        else None
    )
    excl = set(cfg.state_fips_excl)

    dedup: Dict[Tuple[str, int, int, str, int], Dict[str, Any]] = {}
    for (
        area_fips,
        yr_s,
        qtr_s,
        ind_code,
        own_s,
        _agg_code,
        disc_s,
        m1_s,
        m2_s,
        m3_s,
        w_s,
        aw_s,
        est_s,
    ) in raw_rows:
        fips = pad_fips5(area_fips)
        if not fips or fips in excl:
            continue
        if valid_fips is not None and fips not in valid_fips:
            continue
        yr = int(float(yr_s))
        qtr = int(float(qtr_s))
        own = int(float(own_s))
        key = (fips, yr, qtr, ind_code, own)
        if key in dedup:
            continue
        disc_norm = "" if disc_s is None else str(disc_s).strip().upper()
        disc = disc_norm if disc_norm != "" else None
        is_supp = disc_norm == "N"
        m1 = _parse_qcew_num(m1_s)
        m2 = _parse_qcew_num(m2_s)
        m3 = _parse_qcew_num(m3_s)
        wages_raw = _parse_qcew_num(w_s)
        aw_raw = _parse_qcew_num(aw_s)
        est_raw = _parse_qcew_num(est_s)
        non_null_m = [v for v in (m1, m2, m3) if v is not None]
        q_emp = None if is_supp else (sum(non_null_m) / len(non_null_m) if non_null_m else None)
        dedup[key] = {
            "fips": fips,
            "year": yr,
            "qtr": qtr,
            "ind_code": ind_code,
            "own_code": own,
            "disclosure_code": disc,
            "m1": m1,
            "m2": m2,
            "m3": m3,
            "wages_raw": wages_raw,
            "avg_wkly_wage_raw": aw_raw,
            "estabs_raw": est_raw,
            "is_suppressed": is_supp,
            "m1_emp": None if is_supp else m1,
            "m2_emp": None if is_supp else m2,
            "m3_emp": None if is_supp else m3,
            "qtrly_emp": q_emp,
            "total_qtrly_wages": None if is_supp else wages_raw,
            "avg_wkly_wage": None if (is_supp or aw_raw is None or aw_raw <= 0) else aw_raw,
            "qtrly_estabs": est_raw,
        }

    qcew_clean = list(dedup.values())

    priv_621_623 = [r for r in qcew_clean if r["own_code"] == 5 and r["ind_code"] in ("621", "622", "623")]
    local_621_623 = [r for r in qcew_clean if r["own_code"] == 3 and r["ind_code"] in ("621", "622", "623")]
    state_621_623 = [r for r in qcew_clean if r["own_code"] == 2 and r["ind_code"] in ("621", "622", "623")]

    hc_agg_rows = _agg_group_qtr(priv_621_623, "HC_621_623")
    hc_map = {(r["fips"], r["year"], r["qtr"]): r for r in hc_agg_rows}

    local_map: Dict[Tuple[str, int, int], Dict[str, Any]] = {}
    local_grp: Dict[Tuple[str, int, int], List[Dict[str, Any]]] = {}
    for r in local_621_623:
        local_grp.setdefault((r["fips"], r["year"], r["qtr"]), []).append(r)
    for k, grp in local_grp.items():
        local_map[k] = {
            "local_govt_hc_emp": safe_sum([x["qtrly_emp"] for x in grp]),
            "local_govt_hc_estabs": float(sum(x["qtrly_estabs"] for x in grp if x["qtrly_estabs"] is not None)),
            "local_govt_hc_present": any((x["qtrly_estabs"] or 0) > 0 for x in grp),
            "local_govt_naics622_present": any(
                x["ind_code"] == "622" and (x["qtrly_estabs"] or 0) > 0 for x in grp
            ),
        }

    state_map: Dict[Tuple[str, int, int], Dict[str, Any]] = {}
    state_grp: Dict[Tuple[str, int, int], List[Dict[str, Any]]] = {}
    for r in state_621_623:
        state_grp.setdefault((r["fips"], r["year"], r["qtr"]), []).append(r)
    for k, grp in state_grp.items():
        state_map[k] = {
            "state_govt_hc_emp": safe_sum([x["qtrly_emp"] for x in grp]),
            "state_govt_naics622_present": any(
                x["ind_code"] == "622" and (x["qtrly_estabs"] or 0) > 0 for x in grp
            ),
        }

    priv_all_map = {
        (r["fips"], r["year"], r["qtr"]): (r["qtrly_emp"], r["total_qtrly_wages"])
        for r in qcew_clean
        if r["own_code"] == 5 and r["ind_code"] == "10"
    }
    priv_62_map = {
        (r["fips"], r["year"], r["qtr"]): (r["qtrly_emp"], r["total_qtrly_wages"], r["is_suppressed"])
        for r in qcew_clean
        if r["own_code"] == 5 and r["ind_code"] == "62"
    }

    # full_join(hc_agg, local_govt_qtr) then left_join state_govt, priv_all, priv_62
    all_keys = sorted(set(hc_map.keys()) | set(local_map.keys()))
    hc_joined_rows: List[Dict[str, Any]] = []
    for k in all_keys:
        fips, yr, qtr = k
        h = hc_map.get(k, {})
        lg = local_map.get(k, {})
        sg = state_map.get(k, {})
        pa = priv_all_map.get(k, (None, None))
        p62 = priv_62_map.get(k, (None, None, False))
        q_emp = h.get("qtrly_emp")
        hc_sub = p62[0] if p62[0] is not None else q_emp
        if pa[0] is not None and hc_sub is not None:
            priv_non_hc = max(pa[0] - hc_sub, 1.0)
        else:
            priv_non_hc = None
        hc_joined_rows.append(
            {
                "fips": fips,
                "year": yr,
                "qtr": qtr,
                "n_subsectors_reported": h.get("n_subsectors_reported"),
                "n_subsectors_suppressed": int(h.get("n_subsectors_suppressed", 0)),
                "n_subsectors_observed": h.get("n_subsectors_observed"),
                "any_subsector_suppressed": bool(h.get("any_subsector_suppressed", False)),
                "qtrly_emp": q_emp,
                "total_qtrly_wages": h.get("total_qtrly_wages"),
                "qtrly_estabs": h.get("qtrly_estabs"),
                "avg_wkly_wage": h.get("avg_wkly_wage"),
                "m1_emp": h.get("m1_emp"),
                "m2_emp": h.get("m2_emp"),
                "m3_emp": h.get("m3_emp"),
                "local_govt_hc_emp": lg.get("local_govt_hc_emp"),
                "local_govt_hc_estabs": float(lg.get("local_govt_hc_estabs", 0.0)),
                "local_govt_hc_present": bool(lg.get("local_govt_hc_present", False)),
                "local_govt_naics622_present": bool(lg.get("local_govt_naics622_present", False)),
                "state_govt_hc_emp": sg.get("state_govt_hc_emp"),
                "state_govt_naics622_present": bool(sg.get("state_govt_naics622_present", False)),
                "priv_all_emp": pa[0],
                "priv_all_wages": pa[1],
                "priv_naics62_emp": p62[0],
                "priv_naics62_wages": p62[1],
                "priv_naics62_suppressed": bool(p62[2]),
                "priv_non_hc_emp": priv_non_hc,
            }
        )

    # Flipper & public-hospital flags
    supp_19_20: Dict[str, set[int]] = {}
    supp_full: Dict[str, set[int]] = {}
    loc_622_flag: Dict[str, bool] = {}
    st_622_flag: Dict[str, bool] = {}
    for r in hc_joined_rows:
        f = r["fips"]
        supp_full.setdefault(f, set()).add(r["n_subsectors_suppressed"])
        loc_622_flag[f] = loc_622_flag.get(f, False) or r["local_govt_naics622_present"]
        st_622_flag[f] = st_622_flag.get(f, False) or r["state_govt_naics622_present"]
        if r["year"] in (2019, 2020):
            supp_19_20.setdefault(f, set()).add(r["n_subsectors_suppressed"])

    flags_rows = []
    flag_lookup: Dict[str, Dict[str, bool]] = {}
    for f in sorted(supp_full.keys()):
        fl = {
            "flipper_full_panel": len(supp_full[f]) > 1,
            "has_local_govt_hosp_qcew": loc_622_flag.get(f, False),
            "has_state_govt_hosp_qcew": st_622_flag.get(f, False),
            "flipper_2019_2020": len(supp_19_20.get(f, set())) > 1,
        }
        flag_lookup[f] = fl
        flags_rows.append({"fips": f, **fl})

    for r in hc_joined_rows:
        fl = flag_lookup[r["fips"]]
        r["flipper_2019_2020"] = fl["flipper_2019_2020"]
        r["flipper_full_panel"] = fl["flipper_full_panel"]
        r["has_local_govt_hosp_qcew"] = fl["has_local_govt_hosp_qcew"]
        r["has_state_govt_hosp_qcew"] = fl["has_state_govt_hosp_qcew"]

    county_qtr_hc = pl.DataFrame(hc_joined_rows, infer_schema_length=None)
    county_flags = pl.DataFrame(flags_rows, infer_schema_length=None)

    # Subsector (621, 622, 623) table
    sub_rows = [
        {
            "fips": r["fips"],
            "year": r["year"],
            "qtr": r["qtr"],
            "naics3": r["ind_code"],
            "disclosure_code": r["disclosure_code"],
            "m1": r["m1"],
            "m2": r["m2"],
            "m3": r["m3"],
            "wages_raw": r["wages_raw"],
            "avg_wkly_wage_raw": r["avg_wkly_wage_raw"],
            "estabs_raw": r["estabs_raw"],
            "is_suppressed": r["is_suppressed"],
            "m1_emp": r["m1_emp"],
            "m2_emp": r["m2_emp"],
            "m3_emp": r["m3_emp"],
            "qtrly_emp": r["qtrly_emp"],
            "total_qtrly_wages": r["total_qtrly_wages"],
            "avg_wkly_wage": r["avg_wkly_wage"],
            "qtrly_estabs": r["qtrly_estabs"],
        }
        for r in priv_621_623
    ]
    county_qtr_subsector = pl.DataFrame(sub_rows, infer_schema_length=None).sort(["fips", "year", "qtr", "naics3"])

    # Harmonized 17-sector quarterly + 72-month tables
    priv_socwork = [r for r in qcew_clean if r["own_code"] == 5 and r["ind_code"] in ("6241", "6242", "6243")]
    socwork_agg_rows = _agg_group_qtr(priv_socwork, "SOCWORK_6241_6243")
    single_codes = set(cfg.all_sector_codes) - {"HC_621_623", "SOCWORK_6241_6243"}

    tier_full_map: Dict[Tuple[str, int, int, str], Dict[str, Any]] = {}
    for r in hc_agg_rows + socwork_agg_rows:
        k = (r["fips"], r["year"], r["qtr"], r["sector_code"])
        tier_full_map.setdefault(k, r)
    for r in qcew_clean:
        if r["own_code"] == 5 and r["ind_code"] in single_codes:
            k = (r["fips"], r["year"], r["qtr"], r["ind_code"])
            tier_full_map.setdefault(
                k,
                {
                    "fips": r["fips"],
                    "year": r["year"],
                    "qtr": r["qtr"],
                    "sector_code": r["ind_code"],
                    "is_suppressed": r["is_suppressed"],
                    "m1_emp": r["m1_emp"],
                    "m2_emp": r["m2_emp"],
                    "m3_emp": r["m3_emp"],
                    "qtrly_emp": r["qtrly_emp"],
                    "total_qtrly_wages": r["total_qtrly_wages"],
                    "avg_wkly_wage": r["avg_wkly_wage"],
                    "qtrly_estabs": r["qtrly_estabs"],
                },
            )

    tier_qtr_rows = []
    tier_mo_rows = []
    for (_, _, _, _), r in sorted(tier_full_map.items()):
        tier_qtr_rows.append(
            {
                "fips": r["fips"],
                "year": r["year"],
                "qtr": r["qtr"],
                "sector_code": r["sector_code"],
                "is_suppressed": r["is_suppressed"],
                "qtrly_emp": r["qtrly_emp"],
                "total_qtrly_wages": r["total_qtrly_wages"],
                "avg_wkly_wage": r["avg_wkly_wage"],
                "qtrly_estabs": r["qtrly_estabs"],
            }
        )
        for m_offset, m_col in ((1, "m1_emp"), (2, "m2_emp"), (3, "m3_emp")):
            tier_mo_rows.append(
                {
                    "fips": r["fips"],
                    "year": r["year"],
                    "qtr": r["qtr"],
                    "month": (r["qtr"] - 1) * 3 + m_offset,
                    "sector_code": r["sector_code"],
                    "is_suppressed": r["is_suppressed"],
                    "emp_monthly": r[m_col],
                }
            )

    county_qtr_tiers = pl.DataFrame(tier_qtr_rows, infer_schema_length=None)
    county_month_tiers = pl.DataFrame(tier_mo_rows, infer_schema_length=None).sort(["sector_code", "fips", "year", "month"])

    log_msg(
        f"Processed BLS QCEW (state {cfg.state_fips}): {county_qtr_hc.height:,} HC qtr rows, "
        f"{county_qtr_tiers.height:,} tier qtr rows, {county_month_tiers.height:,} monthly rows, "
        f"{sum(1 for f in flag_lookup.values() if f['flipper_2019_2020'])} flippers (2019-20), "
        f"{sum(1 for f in flag_lookup.values() if f['has_local_govt_hosp_qcew'])} local-govt & "
        f"{sum(1 for f in flag_lookup.values() if f['has_state_govt_hosp_qcew'])} state-govt NAICS 622."
    )

    return {
        "county_qtr_hc": county_qtr_hc,
        "county_qtr_subsector": county_qtr_subsector,
        "county_qtr_tiers": county_qtr_tiers,
        "county_month_tiers": county_month_tiers,
        "county_flags": county_flags,
    }


def run_bls_qcew_pipeline(
    state_fips_tbl: pl.DataFrame, cfg: StudyConfig = DEFAULT_CONFIG
) -> Dict[str, pl.DataFrame]:
    files = ensure_bls_qcew_raw(cfg.sub_raw("bls_qcew"), cfg=cfg)
    return process_bls_qcew(files, state_fips_tbl=state_fips_tbl, cfg=cfg)
