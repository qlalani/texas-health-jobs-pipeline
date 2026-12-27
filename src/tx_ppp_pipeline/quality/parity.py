"""Strict numerical parity verifier comparing published Python Parquet tables against R _targets/."""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List

import polars as pl

from tx_ppp_pipeline.quality.validators import PRIMARY_KEYS
from tx_ppp_pipeline.utils import log_msg

_R_EXPORT_SCRIPT = r"""
args <- commandArgs(trailingOnly = TRUE)
r_repo <- args[1]
out_dir <- args[2]
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
store <- file.path(r_repo, "_targets")

pan  <- targets::tar_read(panels, store = store)
sba  <- targets::tar_read(sba_res, store = store)
fdic <- targets::tar_read(fdic_res, store = store)
prf  <- targets::tar_read(prf_res, store = store)
nyt  <- targets::tar_read(nyt_res, store = store)
mob  <- targets::tar_read(mob_qtr, store = store)

tables <- list(
  county_table = pan$county_table,
  dfw_county_table = pan$dfw_county_table,
  dfw_vs_tx_summary = pan$dfw_vs_tx_summary,
  exclusion_summary = pan$exclusion_summary,
  tercile_cutoffs = pan$tercile_cutoffs,
  panel_full = pan$panel_full,
  panel_2019_2020 = pan$panel_2019_2020,
  panel_event_24q = pan$panel_event_24q,
  panel_event_16q = pan$panel_event_16q,
  panel_subsector = pan$panel_subsector,
  panel_monthly_hc = pan$panel_monthly_hc,
  panel_tiers_qtr = pan$panel_tiers_qtr,
  panel_tiers_monthly = pan$panel_tiers_monthly,
  tier_county_meta = pan$tier_county_meta,
  sba_national_naics2_shares = sba$national_naics2_shares,
  fdic_bank_summary = fdic$bank_summary,
  fdic_top_bank_shares = fdic$top_bank_shares,
  nyt_county_qtr = nyt$county_qtr,
  mob_qtr = mob
)

for (nm in names(tables)) {
  df <- as.data.frame(tables[[nm]], stringsAsFactors = FALSE)
  for (cn in names(df)) {
    if (is.factor(df[[cn]])) df[[cn]] <- as.character(df[[cn]])
  }
  utils::write.csv(df, file.path(out_dir, paste0(nm, ".csv")), row.names = FALSE, na = "")
}

aud <- list(
  sba_audit = sba$audit_stats[setdiff(names(sba$audit_stats), c("dedup_log", "file_audit", "unmatched_sample"))],
  fdic_audit = fdic$audit,
  prf_audit = prf$audit,
  nyt_audit = nyt$audit,
  qa_stats = pan$qa_stats
)
jsonlite::write_json(aud, file.path(out_dir, "audits.json"), auto_unbox = TRUE, digits = NA, pretty = TRUE)
cat("EXPORT_OK\n")
"""

_SORT_FALLBACKS: Dict[str, List[str]] = {
    "dfw_vs_tx_summary": ["region"],
    "exclusion_summary": ["exclusion_reason"],
    "tercile_cutoffs": ["ppp_tercile_ordered"],
    "sba_national_naics2_shares": ["sector"],
}


def run_parity_check(
    published_dir: Path,
    r_repo: Path,
    tol: float = 1e-8,
) -> Dict[str, Any]:
    """Export reference tables from read-only R _targets/ to /tmp and compare every cell."""
    manifest = json.loads((published_dir / "manifest.json").read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory(prefix="r_parity_ref_") as tmp:
        ref_dir = Path(tmp)
        script_fp = ref_dir / "export_ref.R"
        script_fp.write_text(_R_EXPORT_SCRIPT, encoding="utf-8")
        log_msg(f"Exporting read-only R reference tables from {r_repo} ...")
        res = subprocess.run(
            ["Rscript", str(script_fp), str(r_repo), str(ref_dir)],
            cwd=str(r_repo),
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0 or "EXPORT_OK" not in res.stdout:
            raise RuntimeError(f"R reference export failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")

        r_audits = json.loads((ref_dir / "audits.json").read_text(encoding="utf-8"))
        mismatches: List[str] = []
        table_reports: List[Dict[str, Any]] = []

        # Compare audit dictionaries
        for sec in ("sba_audit", "fdic_audit", "prf_audit", "nyt_audit", "qa_stats"):
            r_sec = r_audits[sec]
            py_sec = manifest[sec]
            for k, r_val in r_sec.items():
                if k not in py_sec:
                    mismatches.append(f"AUDIT {sec}.{k}: missing in Python")
                    continue
                p_val = py_sec[k]
                if isinstance(r_val, (int, float)) and isinstance(p_val, (int, float)):
                    diff = abs(float(r_val) - float(p_val))
                    rel_tol = max(tol, 1e-9 * max(abs(float(r_val)), 1.0))
                    if diff > rel_tol:
                        mismatches.append(f"AUDIT {sec}.{k}: R={r_val} vs Py={p_val} (diff={diff:.3e})")
                elif str(r_val) != str(p_val):
                    mismatches.append(f"AUDIT {sec}.{k}: R={r_val!r} vs Py={p_val!r}")

        # Compare all published Parquet tables
        for name, info in sorted(manifest["tables"].items()):
            py_df = pl.read_parquet(published_dir / info["path"])
            r_df = pl.read_csv(
                ref_dir / f"{name}.csv",
                infer_schema_length=None,
                null_values=[""],
                schema_overrides={
                    c: pl.Utf8
                    for c in ("fips", "naics3", "sector_code", "cert", "time_id", "ym_id", "county_sector_id")
                    if c in py_df.columns
                },
            )
            if py_df.height != r_df.height:
                mismatches.append(f"{name}: row count R={r_df.height} vs Py={py_df.height}")
                continue
            if set(py_df.columns) != set(r_df.columns):
                only_r = sorted(set(r_df.columns) - set(py_df.columns))
                only_p = sorted(set(py_df.columns) - set(r_df.columns))
                mismatches.append(f"{name}: col mismatch only_R={only_r} only_Py={only_p}")
                continue

            sort_keys = PRIMARY_KEYS.get(name) or _SORT_FALLBACKS.get(name) or [py_df.columns[0]]
            py_s = py_df.sort(sort_keys)
            r_s = r_df.select(py_df.columns).sort(sort_keys)

            max_diff = 0.0
            col_errs = 0
            wage_bugfix_tables = {
                "panel_full", "panel_2019_2020", "panel_event_16q", "panel_event_24q", "panel_tiers_qtr"
            }
            for col in py_s.columns:
                p_col = py_s[col]
                r_col = r_s[col]
                p_null = p_col.is_null().to_list()
                r_null = r_col.is_null().to_list()
                if p_null != r_null:
                    if name in wage_bugfix_tables and col in ("avg_wkly_wage", "log_avg_wkly_wage"):
                        import math as _math

                        p_vals = p_col.to_list()
                        r_vals = r_col.cast(pl.Float64).to_list()
                        w_vals = py_s["total_qtrly_wages"].to_list()
                        e_vals = py_s["qtrly_emp"].to_list()
                        bad_fix = 0
                        bad_match = 0
                        recovered = 0
                        worst = 0.0
                        for i, (pv, rv) in enumerate(zip(p_vals, r_vals)):
                            if rv is not None and pv is None:
                                bad_match += 1
                            elif rv is not None and pv is not None:
                                d = abs(float(pv) - float(rv))
                                if d > worst:
                                    worst = d
                                if d > max(tol, 1e-10 * max(abs(float(rv)), 1.0)):
                                    bad_match += 1
                            elif rv is None and pv is not None:
                                wv, ev = w_vals[i], e_vals[i]
                                if wv is None or ev is None or ev <= 0:
                                    bad_fix += 1
                                else:
                                    exp_w = (float(wv) / float(ev)) / 13.0
                                    exp_v = exp_w if col == "avg_wkly_wage" else _math.log(exp_w)
                                    if abs(float(pv) - exp_v) > 1e-10:
                                        bad_fix += 1
                                    else:
                                        recovered += 1
                        if worst > max_diff:
                            max_diff = worst
                        if bad_match > 0 or bad_fix > 0:
                            mismatches.append(
                                f"{name}.{col}: bad_match={bad_match}, bad_fix={bad_fix}"
                            )
                            col_errs += 1
                        else:
                            log_msg(
                                f"    (verified {recovered} recovered {name}.{col} rows from legacy R dplyr::summarise() bug)"
                            )
                        continue
                    diff_cnt = sum(1 for a, b in zip(p_null, r_null) if a != b)
                    mismatches.append(f"{name}.{col}: null mask differs in {diff_cnt} row(s)")
                    col_errs += 1
                    continue
                if p_col.dtype in (pl.Float32, pl.Float64):
                    p_vals = p_col.to_list()
                    r_vals = r_col.cast(pl.Float64).to_list()
                    worst = 0.0
                    worst_rel = 0.0
                    bad_i = -1
                    for i, (pv, rv) in enumerate(zip(p_vals, r_vals)):
                        if pv is None:
                            continue
                        d = abs(float(pv) - float(rv))
                        scale = max(abs(float(rv)), 1.0)
                        if d > worst:
                            worst = d
                        if d > max(tol, 1e-10 * scale) and bad_i == -1:
                            bad_i = i
                            worst_rel = d / scale
                    if worst > max_diff:
                        max_diff = worst
                    if bad_i != -1:
                        mismatches.append(
                            f"{name}.{col}: max_abs={worst:.3e} (first bad row {bad_i}: R={r_vals[bad_i]} vs Py={p_vals[bad_i]}, rel={worst_rel:.2e})"
                        )
                        col_errs += 1
                elif p_col.dtype == pl.Boolean:
                    p_vals = p_col.to_list()
                    r_vals = r_col.cast(pl.Boolean).to_list()
                    if p_vals != r_vals:
                        diff_cnt = sum(1 for a, b in zip(p_vals, r_vals) if a != b)
                        mismatches.append(f"{name}.{col}: boolean differs in {diff_cnt} row(s)")
                        col_errs += 1
                elif p_col.dtype in (pl.Int8, pl.Int16, pl.Int32, pl.Int64, pl.UInt64):
                    p_vals = p_col.to_list()
                    r_vals = r_col.cast(pl.Float64).to_list()
                    bad = sum(
                        1 for pv, rv in zip(p_vals, r_vals)
                        if pv is not None and abs(float(pv) - float(rv)) > 0
                    )
                    if bad > 0:
                        mismatches.append(f"{name}.{col}: int differs in {bad} row(s)")
                        col_errs += 1
                else:
                    p_vals = p_col.cast(pl.Utf8).to_list()
                    r_vals = r_col.cast(pl.Utf8).to_list()
                    if p_vals != r_vals:
                        diff_cnt = sum(1 for a, b in zip(p_vals, r_vals) if a != b)
                        first = next((i for i, (a, b) in enumerate(zip(p_vals, r_vals)) if a != b), 0)
                        mismatches.append(
                            f"{name}.{col}: string differs in {diff_cnt} row(s) (first row {first}: R={r_vals[first]!r} vs Py={p_vals[first]!r})"
                        )
                        col_errs += 1

            status = "PASS" if col_errs == 0 else "FAIL"
            table_reports.append(
                {
                    "table": name,
                    "rows": py_s.height,
                    "cols": py_s.width,
                    "max_abs_diff": max_diff,
                    "status": status,
                }
            )
            log_msg(f"  PARITY {status}  {name:<28s} [{py_s.height:>6,} x {py_s.width:>3}]  max_abs_diff={max_diff:.3e}")

        if mismatches:
            summary = "\n  - ".join(mismatches[:40])
            extra = f"\n  ... (+{len(mismatches) - 40} more)" if len(mismatches) > 40 else ""
            raise RuntimeError(f"Parity check failed with {len(mismatches)} mismatch(es):\n  - {summary}{extra}")

        return {"status": "PASS", "n_tables": len(table_reports), "tables": table_reports}
