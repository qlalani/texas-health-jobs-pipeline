"""Centralized analytical panel assembly (2017-2022, 24Q / 72M / 17-sector DDD).

Mirrors R/05_build_panel.R with exact mathematical parity, explicit join cardinality checks,
type-7 winsorization, dplyr::ntile() tie semantics, and zero-PII enforcement.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import polars as pl

from tx_ppp_pipeline.config import DEFAULT_CONFIG, StudyConfig
from tx_ppp_pipeline.utils import (
    assert_no_pii,
    dplyr_ntile,
    log_msg,
    safe_mean,
    winsorize_r_type7,
)


def _log_pos(val: Optional[float]) -> Optional[float]:
    if val is None or not math.isfinite(val) or val <= 0.0:
        return None
    return math.log(val)


def _asinh_opt(val: Optional[float]) -> Optional[float]:
    if val is None or not math.isfinite(val):
        return None
    return math.asinh(val)


def _coalesce_f(a: Optional[float], b: float) -> float:
    return b if (a is None or not math.isfinite(a)) else a


def _safe_median(vals: List[Optional[float]]) -> Optional[float]:
    ok = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    if not ok:
        return None
    return float(np.median(np.asarray(ok, dtype=np.float64)))


def _assert_unique_keys(df: pl.DataFrame, keys: List[str], label: str) -> None:
    if df.height != df.unique(subset=keys).height:
        raise ValueError(f"Duplicate keys {keys} detected in {label}")


def build_analysis_panels(
    state_fips_tbl: pl.DataFrame,
    sba_res: Dict[str, Any],
    qcew_res: Dict[str, pl.DataFrame],
    acs_2019: pl.DataFrame,
    rucc_2013: pl.DataFrame,
    nyt_res: tuple[pl.DataFrame, Dict[str, int]],
    mob_qtr: pl.DataFrame,
    cbp_2019: pl.DataFrame,
    fdic_res: Dict[str, Any],
    prf_res: Dict[str, Any],
    cfg: StudyConfig = DEFAULT_CONFIG,
) -> Dict[str, Any]:
    """Assemble all 14 analytical tables and qa_stats dict."""
    nyt_qtr = nyt_res[0]
    all_fips = sorted(set(state_fips_tbl["fips"].to_list()))
    dfw_set = set(cfg.dfw_fips)
    hc_set = set(cfg.hc_tier_codes)
    nolock_set = set(cfg.non_hc_nolock_codes)
    rest_label = f"Rest of {cfg.state_name}"

    # 1. Balanced 254 x 24 Quarterly County Skeleton (6,096 rows)
    skeleton = pl.DataFrame(
        [
            {"fips": f, "year": yr, "qtr": qtr}
            for f in all_fips
            for yr in cfg.years_full
            for qtr in (1, 2, 3, 4)
        ]
    )
    if skeleton.height != cfg.expected_n_panel_full:
        raise ValueError(f"Skeleton mismatch: {skeleton.height} != {cfg.expected_n_panel_full}")

    cbp_hc = cbp_2019.filter(pl.col("sector_code") == "HC_621_623").select(
        ["fips", "cbp_est", "cbp_estab_lt500", "cbp_estab_lt500_share", "cbp_emp_lt500_share"]
    )
    _assert_unique_keys(qcew_res["county_qtr_hc"], ["fips", "year", "qtr"], "qcew.county_qtr_hc")
    _assert_unique_keys(sba_res["county_summary"], ["fips"], "sba.county_summary")
    _assert_unique_keys(acs_2019, ["fips"], "acs_2019")
    _assert_unique_keys(rucc_2013, ["fips"], "rucc_2013")
    _assert_unique_keys(cbp_hc, ["fips"], "cbp_hc")
    _assert_unique_keys(fdic_res["county_fdic"], ["fips"], "fdic.county_fdic")
    _assert_unique_keys(prf_res["county_prf"], ["fips"], "prf.county_prf")
    _assert_unique_keys(nyt_qtr, ["fips", "year", "qtr"], "nyt_qtr")
    _assert_unique_keys(mob_qtr, ["fips", "year", "qtr"], "mob_qtr")

    base_panel = (
        skeleton.join(state_fips_tbl.select(["fips", "county_name"]), on="fips", how="left")
        .join(qcew_res["county_qtr_hc"], on=["fips", "year", "qtr"], how="left")
        .join(sba_res["county_summary"], on="fips", how="left")
        .join(acs_2019, on="fips", how="left")
        .join(rucc_2013, on="fips", how="left")
        .join(cbp_hc, on="fips", how="left")
        .join(fdic_res["county_fdic"], on="fips", how="left")
        .join(prf_res["county_prf"], on="fips", how="left")
        .join(nyt_qtr, on=["fips", "year", "qtr"], how="left")
        .join(mob_qtr, on=["fips", "year", "qtr"], how="left")
        .sort(["fips", "year", "qtr"])
    )
    if base_panel.height != cfg.expected_n_panel_full:
        raise ValueError(f"Joined panel row count exploded: {base_panel.height}")
    assert_no_pii(base_panel, "build_analysis_panels (joined)")

    # 2. Time indices, statutory regimes, missingness semantics & lags
    base_rows: List[Dict[str, Any]] = []
    prev_fips = None
    prev_cr: Optional[float] = 0.0
    prev_dr: Optional[float] = 0.0
    prev_adr: Optional[float] = 0.0

    for r in base_panel.iter_rows(named=True):
        fips = r["fips"]
        yr = int(r["year"])
        qtr = int(r["qtr"])
        if fips != prev_fips:
            prev_fips = fips
            prev_cr, prev_dr, prev_adr = 0.0, 0.0, 0.0
            lag_cr, lag_dr, lag_adr = 0.0, 0.0, 0.0
        else:
            lag_cr, lag_dr, lag_adr = prev_cr, prev_dr, prev_adr

        in_nyt = r["in_nyt_raw"]
        covid_missing = (yr >= 2020 and not (yr == 2020 and qtr == 1)) and (in_nyt is None)

        def fill_covid(val: Optional[float]) -> Optional[float]:
            if yr <= 2019:
                return 0.0
            if yr == 2020 and qtr == 1 and val is None:
                return 0.0
            return val

        nc = fill_covid(r["new_cases"])
        nd = fill_covid(r["new_deaths"])
        cc = fill_covid(r["cum_cases"])
        cd = fill_covid(r["cum_deaths"])
        pop = r["total_pop_2019"]
        cr = (1000.0 * nc / pop) if (nc is not None and pop is not None and pop > 0) else None
        dr = (1000.0 * nd / pop) if (nd is not None and pop is not None and pop > 0) else None
        acr = _asinh_opt(cr)
        adr = _asinh_opt(dr)

        mob_w = r["mob_workplaces_pct"]
        mob_miss = (yr >= 2020) and (mob_w is None)
        mob_panel = 0.0 if yr <= 2019 else mob_w

        row = dict(r)
        row.update(
            {
                "time_id": f"{yr}Q{qtr}",
                "time_num": (yr - 2017) * 4 + qtr,
                "event_qtr_19q4": (yr - 2019) * 4 + (qtr - 4),
                "event_qtr_20q1": (yr - 2020) * 4 + (qtr - 1),
                "event_qtr": (yr - 2020) * 4 + (qtr - 1),
                "trans_2020q1": int(yr == 2020 and qtr == 1),
                "reg1_lockin": int(yr == 2020 and qtr in (2, 3)),
                "reg2_expiry": int(yr == 2020 and qtr == 4),
                "reg3_recovery": int(yr >= 2021),
                "post_2020": int(yr == 2020 and qtr >= 2),
                "post_any": int(yr > 2020 or (yr == 2020 and qtr >= 2)),
                "covid_missing": covid_missing,
                "new_cases": nc,
                "new_deaths": nd,
                "cum_cases": cc,
                "cum_deaths": cd,
                "covid_case_rate": cr,
                "covid_death_rate": dr,
                "asinh_covid_case_rate": acr,
                "asinh_covid_death_rate": adr,
                "mob_workplaces_missing": mob_miss,
                "mob_workplaces_panel": mob_panel,
                "flipper_2019_2020": bool(r["flipper_2019_2020"]) if r["flipper_2019_2020"] is not None else False,
                "flipper_full_panel": bool(r["flipper_full_panel"]) if r["flipper_full_panel"] is not None else False,
                "has_local_govt_hosp_qcew": bool(r["has_local_govt_hosp_qcew"]) if r["has_local_govt_hosp_qcew"] is not None else False,
                "has_state_govt_hosp_qcew": bool(r["has_state_govt_hosp_qcew"]) if r["has_state_govt_hosp_qcew"] is not None else False,
                "priv_naics62_suppressed": bool(r["priv_naics62_suppressed"]) if r["priv_naics62_suppressed"] is not None else False,
                "log_priv_non_hc_emp": _log_pos(r["priv_non_hc_emp"]),
                "covid_case_rate_lag1": lag_cr,
                "covid_death_rate_lag1": lag_dr,
                "asinh_covid_death_rate_lag1": lag_adr,
            }
        )
        base_rows.append(row)
        prev_cr, prev_dr, prev_adr = cr, dr, adr

    panel_stage1 = pl.DataFrame(base_rows, infer_schema_length=None)

    # 3. County-unique baselines (2019, 2020, COVID 2020Q2-Q4)
    by_fips_rows: Dict[str, List[Dict[str, Any]]] = {f: [] for f in all_fips}
    for r in base_rows:
        by_fips_rows[r["fips"]].append(r)

    emp19_rows, emp20_rows, cov20_rows = [], [], []
    for f in all_fips:
        grp = by_fips_rows[f]
        g19 = [x for x in grp if x["year"] == 2019]
        g20 = [x for x in grp if x["year"] == 2020]
        g20p = [x for x in grp if x["year"] == 2020 and x["qtr"] >= 2]
        mw = safe_mean([x["total_qtrly_wages"] for x in g19])
        emp19_rows.append(
            {
                "fips": f,
                "emp_2019_avg": safe_mean([x["qtrly_emp"] for x in g19]),
                "payroll_2019_annual": (4.0 * mw) if (mw is not None and mw > 0) else None,
                "estabs_2019_avg": safe_mean([x["qtrly_estabs"] for x in g19]),
                "emp_naics62_2019_avg": safe_mean([x["priv_naics62_emp"] for x in g19]),
                "emp_2019_quarters_obs": sum(
                    1 for x in g19 if x["qtrly_emp"] is not None and x["qtrly_emp"] > 0
                ),
                "emp_2019_any_suppressed": any(bool(x["any_subsector_suppressed"]) for x in g19),
            }
        )
        emp20_rows.append(
            {
                "fips": f,
                "emp_2020_avg": safe_mean([x["qtrly_emp"] for x in g20]),
                "emp_2020_quarters_obs": sum(
                    1 for x in g20 if x["qtrly_emp"] is not None and x["qtrly_emp"] > 0
                ),
            }
        )
        cov20_rows.append(
            {
                "fips": f,
                "covid_case_rate_2020_mean": safe_mean([x["covid_case_rate"] for x in g20p]),
                "covid_death_rate_2020_mean": safe_mean([x["covid_death_rate"] for x in g20p]),
                "mob_workplaces_2020_mean": safe_mean([x["mob_workplaces_pct"] for x in g20p]),
            }
        )

    cty_joined = (
        state_fips_tbl.select(["fips", "county_name"])
        .join(pl.DataFrame(emp19_rows, infer_schema_length=None), on="fips", how="left")
        .join(pl.DataFrame(emp20_rows, infer_schema_length=None), on="fips", how="left")
        .join(sba_res["county_summary"], on="fips", how="left")
        .join(acs_2019, on="fips", how="left")
        .join(rucc_2013, on="fips", how="left")
        .join(qcew_res["county_flags"], on="fips", how="left")
        .join(cbp_hc, on="fips", how="left")
        .join(fdic_res["county_fdic"], on="fips", how="left")
        .join(prf_res["county_prf"], on="fips", how="left")
        .join(pl.DataFrame(cov20_rows, infer_schema_length=None), on="fips", how="left")
        .sort("fips")
    )

    cty_list: List[Dict[str, Any]] = []
    for r in cty_joined.iter_rows(named=True):
        row = dict(r)
        is_dfw = row["fips"] in dfw_set
        f1920 = bool(row["flipper_2019_2020"]) if row["flipper_2019_2020"] is not None else False
        ffull = bool(row["flipper_full_panel"]) if row["flipper_full_panel"] is not None else False
        has_loc = bool(row["has_local_govt_hosp_qcew"]) if row["has_local_govt_hosp_qcew"] is not None else False
        has_st = bool(row["has_state_govt_hosp_qcew"]) if row["has_state_govt_hosp_qcew"] is not None else False
        has_ha = bool(row["has_ha_borrower_2020"])

        emp19 = row["emp_2019_avg"]
        est19 = row["estabs_2019_avg"]
        pay19 = row["payroll_2019_annual"]
        e62 = row["emp_naics62_2019_avg"]
        ppp20 = row["ppp_total_2020"]
        ppp_ic = row["ppp_total_2020_ex_ic"]
        ppp_ha = row["ppp_total_2020_ex_ha"]
        prf_tot = 0.0 if row["prf_total_dollars"] is None else float(row["prf_total_dollars"])

        if emp19 is None and bool(row["emp_2019_any_suppressed"]):
            excl_reason = "QCEW suppressed in 2019"
        elif emp19 is None or emp19 <= 0:
            excl_reason = "Zero/missing 2019 private HC emp"
        elif ppp20 is None or ppp20 <= 0:
            excl_reason = "Zero 2020 HC PPP loans"
        else:
            excl_reason = None
        in_samp = excl_reason is None

        p_int = (ppp20 / emp19) if in_samp else None
        p_int_ic = (ppp_ic / emp19) if (in_samp and ppp_ic is not None and ppp_ic > 0) else None
        p_int_ha = (ppp_ha / emp19) if (in_samp and ppp_ha is not None and ppp_ha > 0) else None
        p_sh = (ppp20 / pay19) if (in_samp and pay19 is not None and pay19 > 0) else None
        p_wks = (52.0 * p_sh) if p_sh is not None else None
        cbp_sh = _coalesce_f(row["cbp_emp_lt500_share"], 0.75)
        elig_pay = (pay19 * cbp_sh) if (pay19 is not None and pay19 > 0) else None
        e_sh = (ppp20 / elig_pay) if (in_samp and elig_pay is not None and elig_pay > 0) else None
        e_wks = (52.0 * e_sh) if e_sh is not None else None
        cbp_est_lt = row["cbp_estab_lt500"]
        est_pen = (
            min(row["ppp_loans_2020_ex_ic"] / cbp_est_lt, 2.0)
            if (in_samp and cbp_est_lt is not None and cbp_est_lt > 0)
            else None
        )
        prf_wkr = (prf_tot / emp19) if (emp19 is not None and emp19 > 0) else None
        prf_sh = (prf_tot / pay19) if (pay19 is not None and pay19 > 0) else None

        row.update(
            {
                "is_dfw": is_dfw,
                "region_group": cfg.dfw_short if is_dfw else rest_label,
                "flipper_2019_2020": f1920,
                "flipper_full_panel": ffull,
                "has_local_govt_hosp_qcew": has_loc,
                "has_state_govt_hosp_qcew": has_st,
                "has_any_ha_flag": has_ha or has_loc,
                "recovered_by_naics62": (emp19 is None or emp19 <= 0) and (e62 is not None and e62 > 0),
                "avg_estab_size_2019": (emp19 / est19) if (emp19 is not None and est19 is not None and est19 > 0) else None,
                "exclusion_reason": excl_reason,
                "in_analytic_sample": in_samp,
                "ppp_intensity": p_int,
                "ppp_intensity_ex_ic": p_int_ic,
                "ppp_intensity_ex_ha": p_int_ha,
                "log_emp_2019_avg": _log_pos(emp19) if in_samp else None,
                "log_ppp_intensity": _log_pos(p_int) if in_samp else None,
                "log_ppp_intensity_ex_ic": _log_pos(p_int_ic),
                "log_ppp_intensity_ex_ha": _log_pos(p_int_ha),
                "ppp_payroll_share_2020": p_sh,
                "ppp_payroll_weeks_2020": p_wks,
                "elig_payroll_2019": elig_pay,
                "ppp_elig_payroll_share_2020": e_sh,
                "ppp_elig_weeks_2020": e_wks,
                "ppp_estab_penetration_2020": est_pen,
                "prf_total_dollars": prf_tot,
                "prf_per_worker_2019": prf_wkr,
                "prf_payroll_share_2019": prf_sh,
                "asinh_prf_per_worker": _asinh_opt(prf_wkr),
            }
        )
        cty_list.append(row)

    # Winsorize continuous dose metrics strictly on analytic counties (FIPS-sorted!)
    ai = [i for i, r in enumerate(cty_list) if r["in_analytic_sample"]]
    w_int = winsorize_r_type7([cty_list[i]["ppp_intensity"] for i in ai])
    w_pwks = winsorize_r_type7([cty_list[i]["ppp_payroll_weeks_2020"] for i in ai])
    w_ewks = winsorize_r_type7([cty_list[i]["ppp_elig_weeks_2020"] for i in ai])
    for r in cty_list:
        r["ppp_intensity_win"] = None
        r["ppp_payroll_weeks_win"] = None
        r["ppp_elig_weeks_win"] = None
    for pos, idx in enumerate(ai):
        cty_list[idx]["ppp_intensity_win"] = w_int[pos]
        cty_list[idx]["ppp_payroll_weeks_win"] = w_pwks[pos]
        cty_list[idx]["ppp_elig_weeks_win"] = w_ewks[pos]

    for r in cty_list:
        r["log_ppp_intensity_win"] = _log_pos(r["ppp_intensity_win"])
        r["ppp_payroll_10wks"] = (r["ppp_payroll_weeks_win"] / 10.0) if r["ppp_payroll_weeks_win"] is not None else None
        r["ppp_elig_10wks"] = (r["ppp_elig_weeks_win"] / 10.0) if r["ppp_elig_weeks_win"] is not None else None

    # Terciles (exact dplyr::ntile() with stable FIPS order)
    labels_t = {1: "Low", 2: "Mid", 3: "High"}

    def assign_tercile(idx_list: List[int], src_col: str, out_col: str) -> None:
        for r in cty_list:
            r[out_col] = None
        ranks = dplyr_ntile([cty_list[i][src_col] for i in idx_list], 3)
        for pos, idx in enumerate(idx_list):
            if ranks[pos] is not None:
                cty_list[idx][out_col] = labels_t[ranks[pos]]

    assign_tercile(ai, "ppp_intensity", "ppp_tercile_chr")
    assign_tercile([i for i in ai if cty_list[i]["ppp_elig_weeks_win"] is not None], "ppp_elig_weeks_win", "elig_tercile_chr")
    assign_tercile([i for i in ai if cty_list[i]["ppp_intensity_ex_ic"] is not None], "ppp_intensity_ex_ic", "ppp_tercile_ex_ic")
    assign_tercile([i for i in ai if cty_list[i]["ppp_intensity_ex_ha"] is not None], "ppp_intensity_ex_ha", "ppp_tercile_ex_ha")

    # Z-scores (sample SD, ddof=1)
    log_emps = np.array([cty_list[i]["log_emp_2019_avg"] for i in ai if cty_list[i]["log_emp_2019_avg"] is not None], dtype=np.float64)
    log_ints = np.array([cty_list[i]["log_ppp_intensity"] for i in ai if cty_list[i]["log_ppp_intensity"] is not None], dtype=np.float64)
    mu_e, sd_e = float(np.mean(log_emps)), float(np.std(log_emps, ddof=1))
    mu_p, sd_p = float(np.mean(log_ints)), float(np.std(log_ints, ddof=1))

    for r in cty_list:
        r["ppp_tercile"] = r["ppp_tercile_chr"]
        r["ppp_tercile_ordered"] = r["ppp_tercile_chr"]
        r["elig_tercile"] = r["elig_tercile_chr"]
        r["elig_tercile_ordered"] = r["elig_tercile_chr"]
        r["balanced_no_flip_19_20"] = (
            bool(r["in_analytic_sample"])
            and r["emp_2019_quarters_obs"] == 4
            and r["emp_2020_quarters_obs"] == 4
            and not bool(r["flipper_2019_2020"])
        )
        r["z_log_emp_2019"] = ((r["log_emp_2019_avg"] - mu_e) / sd_e) if (r["in_analytic_sample"] and r["log_emp_2019_avg"] is not None) else None
        r["z_log_ppp_intensity"] = ((r["log_ppp_intensity"] - mu_p) / sd_p) if (r["in_analytic_sample"] and r["log_ppp_intensity"] is not None) else None

    county_table = pl.DataFrame(cty_list, infer_schema_length=None)

    # DFW spotlight & regional summary
    dfw_cols = [
        "fips", "county_name", "in_analytic_sample", "ppp_tercile_ordered", "elig_tercile_ordered",
        "rural_flag", "emp_2019_avg", "emp_2020_avg", "ppp_total_2020", "ppp_loans_2020",
        "ppp_intensity", "ppp_payroll_weeks_2020", "ppp_elig_weeks_2020", "ppp_phase1_share_2020",
        "cbp_emp_lt500_share", "fdic_comm_dep_share_2019", "fdic_bartik_speed_iv",
        "prf_total_dollars", "prf_per_worker_2019", "z_log_emp_2019", "z_log_ppp_intensity",
        "total_pop_2019", "median_income_10k_2019", "insured_rate_2019", "elderly_rate_2019",
        "covid_death_rate_2020_mean", "mob_workplaces_2020_mean", "has_any_ha_flag", "flipper_2019_2020",
    ]
    dfw_county_table = (
        county_table.filter(pl.col("is_dfw"))
        .sort(["ppp_intensity", "county_name"], descending=[True, False], nulls_last=True)
        .select(dfw_cols)
    )
    if dfw_county_table.height != len(cfg.dfw_fips):
        raise ValueError(f"Expected {len(cfg.dfw_fips)} DFW rows, got {dfw_county_table.height}")

    tx_emp19_tot = sum(r["emp_2019_avg"] for r in cty_list if r["emp_2019_avg"] is not None)
    tx_ppp20_tot = sum(r["ppp_total_2020"] for r in cty_list if r["ppp_total_2020"] is not None)
    tx_loans20_tot = sum(r["ppp_loans_2020"] for r in cty_list if r["ppp_loans_2020"] is not None)
    tx_pop19_tot = sum(r["total_pop_2019"] for r in cty_list if r["total_pop_2019"] is not None)
    tx_prf_tot = sum(r["prf_total_dollars"] for r in cty_list if r["prf_total_dollars"] is not None)

    def summarize_region(sub: List[Dict[str, Any]], label: str) -> Dict[str, Any]:
        suba = [x for x in sub if x["in_analytic_sample"]]
        emp_sub = sum(x["emp_2019_avg"] for x in sub if x["emp_2019_avg"] is not None)
        ppp_sub = sum(x["ppp_total_2020"] for x in sub if x["ppp_total_2020"] is not None)
        lns_sub = sum(x["ppp_loans_2020"] for x in sub if x["ppp_loans_2020"] is not None)
        pop_sub = sum(x["total_pop_2019"] for x in sub if x["total_pop_2019"] is not None)
        prf_sub = sum(x["prf_total_dollars"] for x in sub if x["prf_total_dollars"] is not None)
        empa = sum(x["emp_2019_avg"] for x in suba if x["emp_2019_avg"] is not None)
        pppa = sum(x["ppp_total_2020"] for x in suba if x["ppp_total_2020"] is not None)
        p1_m = safe_mean([x["ppp_phase1_share_2020"] for x in suba])
        cb_m = safe_mean([x["fdic_comm_dep_share_2019"] for x in suba])
        return {
            "region": label,
            "n_counties": len(sub),
            "n_analytic": len(suba),
            "n_balanced_no_flip": sum(1 for x in sub if x["balanced_no_flip_19_20"]),
            "pop_2019_total": float(pop_sub),
            "pop_share_tx_pct": 100.0 * pop_sub / tx_pop19_tot,
            "emp_2019_total": float(emp_sub),
            "emp_2019_share_tx_pct": 100.0 * emp_sub / tx_emp19_tot,
            "mean_emp_2019_analytic": safe_mean([x["emp_2019_avg"] for x in suba]),
            "ppp_2020_total": float(ppp_sub),
            "ppp_2020_share_tx_pct": 100.0 * ppp_sub / tx_ppp20_tot,
            "ppp_loans_2020": float(lns_sub),
            "loans_share_tx_pct": 100.0 * lns_sub / tx_loans20_tot,
            "prf_total_dollars": float(prf_sub),
            "prf_share_tx_pct": 100.0 * prf_sub / max(tx_prf_tot, 1.0),
            "mean_ppp_intensity": safe_mean([x["ppp_intensity"] for x in suba]),
            "median_ppp_intensity": _safe_median([x["ppp_intensity"] for x in suba]),
            "weighted_ppp_intensity": (pppa / empa) if empa > 0 else None,
            "mean_elig_weeks": safe_mean([x["ppp_elig_weeks_2020"] for x in suba]),
            "mean_phase1_pct": (100.0 * p1_m) if p1_m is not None else None,
            "mean_comm_bank_pct": (100.0 * cb_m) if cb_m is not None else None,
            "mean_covid_death_2020": safe_mean([x["covid_death_rate_2020_mean"] for x in suba]),
            "mean_mob_work_2020": safe_mean([x["mob_workplaces_2020_mean"] for x in suba]),
            "pct_ha_flag": 100.0 * (sum(1 for x in suba if x["has_any_ha_flag"]) / len(suba)) if suba else None,
        }

    dfw_vs_tx_summary = pl.DataFrame(
        [
            summarize_region([r for r in cty_list if r["is_dfw"]], cfg.dfw_short),
            summarize_region([r for r in cty_list if not r["is_dfw"]], rest_label),
            summarize_region(cty_list, f"All {cfg.state_name}"),
        ]
    )

    # 4. Join unique county attributes back onto full 254 x 24 panel
    county_join_cols = [
        "fips", "is_dfw", "region_group", "emp_2019_avg", "emp_2020_avg",
        "payroll_2019_annual", "estabs_2019_avg", "avg_estab_size_2019",
        "emp_naics62_2019_avg", "recovered_by_naics62",
        "in_analytic_sample", "exclusion_reason", "has_any_ha_flag",
        "ppp_intensity", "ppp_intensity_ex_ic", "ppp_intensity_ex_ha", "ppp_intensity_win",
        "log_emp_2019_avg", "log_ppp_intensity", "log_ppp_intensity_ex_ic",
        "log_ppp_intensity_ex_ha", "log_ppp_intensity_win",
        "ppp_payroll_share_2020", "ppp_payroll_weeks_2020", "ppp_payroll_weeks_win", "ppp_payroll_10wks",
        "elig_payroll_2019", "ppp_elig_payroll_share_2020", "ppp_elig_weeks_2020", "ppp_elig_weeks_win", "ppp_elig_10wks",
        "ppp_estab_penetration_2020",
        "prf_per_worker_2019", "prf_payroll_share_2019", "asinh_prf_per_worker",
        "ppp_tercile_chr", "ppp_tercile", "ppp_tercile_ordered",
        "elig_tercile_chr", "elig_tercile", "elig_tercile_ordered",
        "ppp_tercile_ex_ic", "ppp_tercile_ex_ha",
        "z_log_emp_2019", "z_log_ppp_intensity", "balanced_no_flip_19_20",
    ]
    panel_full = (
        panel_stage1.join(county_table.select(county_join_cols), on="fips", how="left")
        .with_columns(
            [
                pl.when(pl.col("qtrly_emp").is_not_null() & (pl.col("qtrly_emp") > 0))
                .then(pl.col("qtrly_emp").log())
                .otherwise(None)
                .alias("log_qtrly_emp"),
                pl.when(pl.col("total_qtrly_wages").is_not_null() & (pl.col("total_qtrly_wages") > 0))
                .then(pl.col("total_qtrly_wages").log())
                .otherwise(None)
                .alias("log_total_wages"),
                pl.when(pl.col("avg_wkly_wage").is_not_null() & (pl.col("avg_wkly_wage") > 0))
                .then(pl.col("avg_wkly_wage").log())
                .otherwise(None)
                .alias("log_avg_wkly_wage"),
                pl.when(pl.col("qtrly_estabs").is_not_null() & (pl.col("qtrly_estabs") > 0))
                .then(pl.col("qtrly_estabs").log())
                .otherwise(None)
                .alias("log_estabs"),
                pl.when(pl.col("priv_naics62_emp").is_not_null() & (pl.col("priv_naics62_emp") > 0))
                .then(pl.col("priv_naics62_emp").log())
                .otherwise(None)
                .alias("log_naics62_emp"),
            ]
        )
        .sort(["fips", "year", "qtr"])
    )

    panel_2019_2020 = panel_full.filter(
        pl.col("in_analytic_sample") & pl.col("year").is_in([2019, 2020]) & pl.col("log_qtrly_emp").is_not_null()
    )
    panel_event_24q = panel_full.filter(
        pl.col("in_analytic_sample") & pl.col("log_qtrly_emp").is_not_null()
    )
    panel_event_16q = panel_event_24q.filter(pl.col("year").is_in([2018, 2019, 2020, 2021]))

    # 5. County x 17-Sector Meta, Quarterly & 72-Month Tier Panels
    tier_emp19_map: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for r in qcew_res["county_qtr_tiers"].filter(pl.col("year") == 2019).iter_rows(named=True):
        tier_emp19_map.setdefault((r["fips"], r["sector_code"]), []).append(r)

    t_emp19_rows = []
    for (f, sc), grp in sorted(tier_emp19_map.items()):
        mw = safe_mean([x["total_qtrly_wages"] for x in grp])
        t_emp19_rows.append(
            {
                "fips": f,
                "sector_code": sc,
                "sec_emp_2019": safe_mean([x["qtrly_emp"] for x in grp]),
                "sec_payroll_2019": (4.0 * mw) if (mw is not None and mw > 0) else None,
                "sec_estabs_2019": safe_mean([x["qtrly_estabs"] for x in grp]),
            }
        )

    tier_skel = pl.DataFrame(
        [{"fips": f, "sector_code": sc} for f in all_fips for sc in cfg.all_sector_codes]
    )
    meta_cty_cols = [
        "fips", "is_dfw", "rural_flag", "log_total_pop_2019", "median_income_10k_2019",
        "gini_2019", "insured_rate_2019", "elderly_rate_2019", "fdic_comm_dep_share_2019",
        "fdic_mega_dep_share_2019", "fdic_bartik_speed_iv", "fdic_branches_per_10k_2019",
        "prf_total_dollars", "prf_per_worker_2019", "asinh_prf_per_worker", "has_any_ha_flag",
        "has_state_govt_hosp_qcew",
    ]
    tmeta_joined = (
        tier_skel.join(pl.DataFrame(t_emp19_rows, infer_schema_length=None), on=["fips", "sector_code"], how="left")
        .join(sba_res["tier_county_summary"], on=["fips", "sector_code"], how="left")
        .join(cbp_2019, on=["fips", "sector_code"], how="left")
        .join(county_table.select(meta_cty_cols), on="fips", how="left")
        .sort(["sector_code", "fips"])
    )

    tmeta_rows: List[Dict[str, Any]] = []
    by_sec_idx: Dict[str, List[int]] = {}
    for idx, r in enumerate(tmeta_joined.iter_rows(named=True)):
        row = dict(r)
        sc = row["sector_code"]
        se = row["sec_emp_2019"]
        sp = row["sec_payroll_2019"]
        sest = row["sec_estabs_2019"]
        p20 = row["ppp_total_2020"]
        in_s = (se is not None and se > 0) and (sp is not None and sp > 0) and (p20 is not None and p20 > 0)
        s_int = (p20 / se) if in_s else None
        s_pwks = (52.0 * (p20 / sp)) if in_s else None
        cbp_sh = _coalesce_f(row["cbp_emp_lt500_share"], 0.85)
        s_epay = (sp * cbp_sh) if (sp is not None and sp > 0) else None
        s_ewks = (52.0 * (p20 / s_epay)) if (in_s and s_epay is not None and s_epay > 0) else None
        row.update(
            {
                "sector_is_hc": sc in hc_set,
                "sector_is_nolock": sc in nolock_set,
                "sec_avg_estab_size_2019": (se / sest) if (se is not None and sest is not None and sest > 0) else None,
                "sec_in_sample": in_s,
                "sec_ppp_intensity": s_int,
                "sec_log_ppp_intensity": _log_pos(s_int) if in_s else None,
                "sec_payroll_weeks": s_pwks,
                "sec_elig_payroll_2019": s_epay,
                "sec_elig_weeks": s_ewks,
            }
        )
        tmeta_rows.append(row)
        by_sec_idx.setdefault(sc, []).append(idx)

    # Winsorize per sector_code (exact type=7 linear quantiles)
    for sc, idxs in by_sec_idx.items():
        wp = winsorize_r_type7([tmeta_rows[i]["sec_payroll_weeks"] for i in idxs])
        we = winsorize_r_type7([tmeta_rows[i]["sec_elig_weeks"] for i in idxs])
        for pos, i in enumerate(idxs):
            tmeta_rows[i]["sec_payroll_weeks_win"] = wp[pos]
            tmeta_rows[i]["sec_elig_weeks_win"] = we[pos]
            tmeta_rows[i]["sec_payroll_10wks"] = (wp[pos] / 10.0) if wp[pos] is not None else None
            tmeta_rows[i]["sec_elig_10wks"] = (we[pos] / 10.0) if we[pos] is not None else None

    tier_county_meta = pl.DataFrame(tmeta_rows, infer_schema_length=None).sort(["fips", "sector_code"])

    # Subsector panel (621, 622, 623) — 18,288 x 44
    sub_skel = pl.DataFrame(
        [
            {"fips": f, "naics3": n3, "year": yr, "qtr": qtr}
            for f in all_fips
            for n3 in ("621", "622", "623")
            for yr in cfg.years_full
            for qtr in (1, 2, 3, 4)
        ]
    )
    sub_meta = tier_county_meta.filter(pl.col("sector_code").is_in(["621", "622", "623"])).select(
        [
            pl.col("fips"),
            pl.col("sector_code").alias("naics3"),
            pl.col("sec_emp_2019").alias("sub_emp_2019_avg"),
            pl.col("sec_elig_10wks").alias("sub_elig_10wks"),
        ]
    )
    psub = (
        sub_skel.join(qcew_res["county_qtr_subsector"], on=["fips", "naics3", "year", "qtr"], how="left")
        .join(sba_res["subsector_summary"], on=["fips", "naics3"], how="left")
        .join(sub_meta, on=["fips", "naics3"], how="left")
        .join(
            acs_2019.select(["fips", "log_total_pop_2019", "gini_2019", "median_income_10k_2019", "total_pop_2019"]),
            on="fips",
            how="left",
        )
        .join(
            panel_full.select(
                ["fips", "year", "qtr", "is_dfw", "post_2020", "reg1_lockin", "reg2_expiry", "reg3_recovery", "trans_2020q1", "covid_death_rate", "mob_workplaces_panel"]
            ),
            on=["fips", "year", "qtr"],
            how="left",
        )
        .with_columns(
            [
                pl.when(
                    pl.col("sub_emp_2019_avg").is_not_null()
                    & (pl.col("sub_emp_2019_avg") > 0)
                    & pl.col("ppp_total_2020").is_not_null()
                    & (pl.col("ppp_total_2020") > 0)
                )
                .then(pl.col("ppp_total_2020") / pl.col("sub_emp_2019_avg"))
                .otherwise(None)
                .alias("sub_ppp_intensity"),
                pl.when(pl.col("qtrly_emp").is_not_null() & (pl.col("qtrly_emp") > 0))
                .then(pl.col("qtrly_emp").log())
                .otherwise(None)
                .alias("log_qtrly_emp"),
            ]
        )
        .with_columns(
            pl.when(pl.col("sub_ppp_intensity").is_not_null())
            .then(pl.col("sub_ppp_intensity").log())
            .otherwise(None)
            .alias("log_sub_ppp_intensity")
        )
    )
    sub_dist = (
        psub.select(["fips", "naics3", "sub_ppp_intensity"])
        .unique()
        .filter(pl.col("sub_ppp_intensity").is_not_null())
        .sort(["naics3", "fips"])
    )
    sterc_rows = []
    for n3 in ("621", "622", "623"):
        sd = sub_dist.filter(pl.col("naics3") == n3)
        ranks = dplyr_ntile(sd["sub_ppp_intensity"].to_list(), 3)
        for f, rk in zip(sd["fips"].to_list(), ranks):
            sterc_rows.append({"fips": f, "naics3": n3, "sub_tercile": labels_t[rk] if rk else None})
    panel_subsector = psub.join(pl.DataFrame(sterc_rows), on=["fips", "naics3"], how="left").sort(
        ["fips", "naics3", "year", "qtr"]
    )

    # Harmonized 17-sector quarterly panel (90,552 x 67)
    panel_tiers_qtr = (
        qcew_res["county_qtr_tiers"]
        .filter(pl.col("year").is_in(list(cfg.years_full)))
        .join(tier_county_meta, on=["fips", "sector_code"], how="left")
        .join(
            panel_full.select(
                [
                    "fips", "year", "qtr", "time_id", "event_qtr_19q4", "trans_2020q1",
                    "reg1_lockin", "reg2_expiry", "reg3_recovery", "log_priv_non_hc_emp",
                    "asinh_covid_death_rate_lag1", "mob_workplaces_panel",
                ]
            ),
            on=["fips", "year", "qtr"],
            how="left",
        )
        .with_columns(
            [
                pl.when(pl.col("qtrly_emp").is_not_null() & (pl.col("qtrly_emp") > 0))
                .then(pl.col("qtrly_emp").log())
                .otherwise(None)
                .alias("log_emp"),
                pl.when(pl.col("total_qtrly_wages").is_not_null() & (pl.col("total_qtrly_wages") > 0))
                .then(pl.col("total_qtrly_wages").log())
                .otherwise(None)
                .alias("log_wages"),
                (pl.col("fips") + pl.lit("_") + pl.col("sector_code")).alias("county_sector_id"),
            ]
        )
        .sort(["fips", "sector_code", "year", "qtr"])
    )

    # Harmonized 17-sector 72-month panel (271,656 x 30)
    tm_mo_cols = [
        "fips", "sector_code", "sector_is_hc", "sector_is_nolock", "sec_in_sample",
        "sec_emp_2019", "sec_elig_10wks", "sec_payroll_10wks", "sec_log_ppp_intensity",
        "ppp_p1_share_2020", "cbp_emp_lt500_share", "fdic_comm_dep_share_2019",
        "fdic_bartik_speed_iv", "asinh_prf_per_worker", "is_dfw", "rural_flag",
        "log_total_pop_2019", "median_income_10k_2019", "gini_2019", "insured_rate_2019",
        "elderly_rate_2019",
    ]
    panel_tiers_monthly = (
        qcew_res["county_month_tiers"]
        .filter(pl.col("year").is_in(list(cfg.years_full)))
        .join(tier_county_meta.select(tm_mo_cols), on=["fips", "sector_code"], how="left")
        .with_columns(
            [
                pl.format("{}-{}", pl.col("year"), pl.col("month").cast(pl.Utf8).str.zfill(2)).alias("ym_id"),
                ((pl.col("year") - 2019) * 12 + (pl.col("month") - 12)).alias("event_month"),
                pl.when(pl.col("emp_monthly").is_not_null() & (pl.col("emp_monthly") > 0))
                .then(pl.col("emp_monthly").log())
                .otherwise(None)
                .alias("log_emp"),
                (pl.col("fips") + pl.lit("_") + pl.col("sector_code")).alias("county_sector_id"),
            ]
        )
        .sort(["sector_code", "fips", "year", "month"])
    )

    # Balanced 254 x 72 Monthly Core Medical Slice (18,288 x 30)
    mo_skel = pl.DataFrame(
        [{"fips": f, "year": yr, "month": mo} for f in all_fips for yr in cfg.years_full for mo in range(1, 13)]
    )
    panel_monthly_hc = (
        mo_skel.join(
            panel_tiers_monthly.filter(pl.col("sector_code") == "HC_621_623"),
            on=["fips", "year", "month"],
            how="left",
        )
        .with_columns(
            [
                pl.lit("HC_621_623").alias("sector_code"),
                (((pl.col("month") - 1) // 3) + 1).alias("qtr"),
                pl.format("{}-{}", pl.col("year"), pl.col("month").cast(pl.Utf8).str.zfill(2)).alias("ym_id"),
                ((pl.col("year") - 2019) * 12 + (pl.col("month") - 12)).alias("event_month"),
            ]
        )
        .sort(["fips", "year", "month"])
    )
    # Match exact column order of R's panel_monthly_hc (with qtr before sector_code)
    pm_cols = [
        "fips", "year", "month", "qtr", "sector_code", "is_suppressed", "emp_monthly",
        "sector_is_hc", "sector_is_nolock", "sec_in_sample", "sec_emp_2019", "sec_elig_10wks",
        "sec_payroll_10wks", "sec_log_ppp_intensity", "ppp_p1_share_2020", "cbp_emp_lt500_share",
        "fdic_comm_dep_share_2019", "fdic_bartik_speed_iv", "asinh_prf_per_worker", "is_dfw",
        "rural_flag", "log_total_pop_2019", "median_income_10k_2019", "gini_2019",
        "insured_rate_2019", "elderly_rate_2019", "ym_id", "event_month", "log_emp", "county_sector_id",
    ]
    panel_monthly_hc = panel_monthly_hc.select(pm_cols)
    if panel_monthly_hc.height != cfg.expected_n_panel_monthly:
        raise ValueError(f"Monthly HC row mismatch: {panel_monthly_hc.height}")

    # Exclusion summary & tercile cutoffs
    exclusion_summary = (
        county_table.filter(~pl.col("in_analytic_sample"))
        .group_by("exclusion_reason")
        .len()
        .rename({"len": "n_counties"})
        .sort("exclusion_reason")
    )
    tc_rows = []
    for lbl in ("Low", "Mid", "High"):
        vals = [r["ppp_intensity"] for r in cty_list if r["in_analytic_sample"] and r["ppp_tercile_ordered"] == lbl]
        tc_rows.append(
            {
                "ppp_tercile_ordered": lbl,
                "n_counties": len(vals),
                "min_intensity": float(min(vals)),
                "max_intensity": float(max(vals)),
                "median_intensity": float(np.median(vals)),
            }
        )
    tercile_cutoffs = pl.DataFrame(tc_rows)

    dfw_row = dfw_vs_tx_summary.filter(pl.col("region") == cfg.dfw_short).to_dicts()[0]
    n_recov_62 = sum(1 for r in cty_list if r["recovered_by_naics62"])
    mob_analytic_cty = (
        panel_2019_2020.filter((pl.col("year") == 2020) & pl.col("mob_workplaces_pct").is_not_null())["fips"].n_unique()
    )

    qa_stats: Dict[str, Any] = {
        "n_total_counties": cfg.expected_n_counties,
        "n_analytic_counties": int(sum(1 for r in cty_list if r["in_analytic_sample"])),
        "n_excluded_counties": int(sum(1 for r in cty_list if not r["in_analytic_sample"])),
        "n_recovered_by_naics62": int(n_recov_62),
        "n_balanced_no_flip": int(sum(1 for r in cty_list if r["balanced_no_flip_19_20"])),
        "n_dfw_counties": len(cfg.dfw_fips),
        "n_dfw_analytic": int(dfw_row["n_analytic"]),
        "dfw_emp_2019_share_pct": float(dfw_row["emp_2019_share_tx_pct"]),
        "dfw_ppp_2020_share_pct": float(dfw_row["ppp_2020_share_tx_pct"]),
        "dfw_ppp_2020_total": float(dfw_row["ppp_2020_total"]),
        "dfw_ppp_loans_2020": int(dfw_row["ppp_loans_2020"]),
        "tx_prf_total_dollars": float(tx_prf_tot),
        "dfw_prf_total_dollars": float(dfw_row["prf_total_dollars"]),
        "dfw_prf_share_pct": float(dfw_row["prf_share_tx_pct"]),
        "n_covid_missing_post": int(panel_full["covid_missing"].sum()),
        "n_covid_zero_2020q1": int(
            panel_full.filter(
                (pl.col("year") == 2020) & (pl.col("qtr") == 1) & (pl.col("new_cases") == 0)
            ).height
        ),
        "n_mob_workplaces_analytic_counties": int(mob_analytic_cty),
        "n_panel_full_rows": int(panel_full.height),
        "n_panel_monthly_rows": int(panel_monthly_hc.height),
        "n_panel_19_20_obs": int(panel_2019_2020.height),
        "n_panel_24q_obs": int(panel_event_24q.height),
        "n_panel_16q_obs": int(panel_event_16q.height),
    }

    log_msg(
        f"Built TX panels (2017-2022): qtrly={panel_full.height:,} ({cfg.expected_n_counties}x24), "
        f"monthly HC={panel_monthly_hc.height:,} ({cfg.expected_n_counties}x72), "
        f"analytic={qa_stats['n_analytic_counties']} (+{n_recov_62} recovered by NAICS 62), "
        f"DFW={dfw_row['n_analytic']}/{dfw_row['n_counties']} ({dfw_row['ppp_2020_share_tx_pct']:.1f}% of TX PPP $)."
    )

    return {
        "panel_full": panel_full,
        "panel_2019_2020": panel_2019_2020,
        "panel_event_24q": panel_event_24q,
        "panel_event_16q": panel_event_16q,
        "panel_subsector": panel_subsector,
        "panel_monthly_hc": panel_monthly_hc,
        "panel_tiers_qtr": panel_tiers_qtr,
        "panel_tiers_monthly": panel_tiers_monthly,
        "tier_county_meta": tier_county_meta,
        "county_table": county_table,
        "dfw_county_table": dfw_county_table,
        "dfw_vs_tx_summary": dfw_vs_tx_summary,
        "exclusion_summary": exclusion_summary,
        "tercile_cutoffs": tercile_cutoffs,
        "qa_stats": qa_stats,
    }
