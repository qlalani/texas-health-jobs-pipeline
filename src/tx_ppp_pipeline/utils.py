"""Shared helpers for atomic downloads, hashing, text normalization, math, and privacy guards."""

from __future__ import annotations

import hashlib
import math
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple, Union

import httpx
import numpy as np
import polars as pl


def log_msg(msg: str) -> None:
    """Print a timestamped log line."""
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


# --- Numeric Helpers (Exact R Semantics) --------------------------------------


def safe_mean(vals: Sequence[Optional[float]]) -> Optional[float]:
    """Return arithmetic mean of finite values, or None (never NaN) when empty."""
    finite = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    if not finite:
        return None
    return float(sum(finite) / len(finite))


def safe_sum(vals: Sequence[Optional[float]]) -> Optional[float]:
    """Return sum of finite values, or None when no finite values exist."""
    finite = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    if not finite:
        return None
    return float(sum(finite))


def winsorize_r_type7(
    vals: Sequence[Optional[float]], probs: Tuple[float, float] = (0.01, 0.99)
) -> List[Optional[float]]:
    """Winsorize a sequence using linear interpolation (identical to R stats::quantile type=7)."""
    ok_vals = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    if len(ok_vals) < 5:
        return [None if v is None else (float(v) if math.isfinite(float(v)) else None) for v in vals]
    lo, hi = np.quantile(np.asarray(ok_vals, dtype=np.float64), list(probs), method="linear")
    out: List[Optional[float]] = []
    for v in vals:
        if v is None:
            out.append(None)
        else:
            fv = float(v)
            if not math.isfinite(fv):
                out.append(None)
            else:
                out.append(float(min(max(fv, float(lo)), float(hi))))
    return out


def dplyr_ntile(vals: Sequence[Optional[float]], n_bins: int = 3) -> List[Optional[int]]:
    """Assign 1..n_bins matching dplyr::ntile() with stable tie-breaking by input order."""
    indexed = [
        (float(v), i)
        for i, v in enumerate(vals)
        if v is not None and not (isinstance(v, float) and math.isnan(v))
    ]
    out: List[Optional[int]] = [None] * len(vals)
    n_ok = len(indexed)
    if n_ok == 0:
        return out
    indexed.sort(key=lambda pair: (pair[0], pair[1]))
    for rank0, (_, orig_idx) in enumerate(indexed):
        out[orig_idx] = int(math.floor(rank0 * n_bins / n_ok)) + 1
    return out


# --- Text & Identifier Normalization (Exact R/00_utils.R Parity) --------------

_RE_COUNTY_SUFFIX = re.compile(r"\s+COUNTY\s*$")
_RE_NON_ALNUM_SPACE = re.compile(r"[^A-Z0-9 ]")
_RE_MULTI_SPACE = re.compile(r"\s+")
_RE_DIGITS_ONLY = re.compile(r"^[0-9]+$")
_RE_TRAILING_DOT_ZERO = re.compile(r"\.0+$")

_BANK_BOILERPLATE_RE = re.compile(
    r"\b("
    r"THE|NATIONAL ASSOCIATION|NATIONAL|ASSN|AND TRUST|TRUST|COMPANY|"
    r"CORPORATION|CORP|INC|LLC|LTD|LP|SSB|FSB|CO|BANKING|BANK|NA|N A|BK|"
    r"TR|USAA FEDERAL SAVINGS|STATE|OF TEXAS|TEXAS"
    r")\b"
)


def normalize_county_name(x: Optional[str]) -> Optional[str]:
    """Normalize county names while preserving multi-word names and reconciling spacing."""
    if x is None:
        return None
    s = str(x).strip().upper()
    s = _RE_COUNTY_SUFFIX.sub("", s)
    s = s.replace(".", "")
    s = _RE_MULTI_SPACE.sub(" ", s)
    # Legacy Georgia spacing normalizations kept for cross-state reuse
    s = re.sub(r"^DE KALB$", "DEKALB", s)
    s = re.sub(r"^MC DUFFIE$", "MCDUFFIE", s)
    s = re.sub(r"^MC INTOSH$", "MCINTOSH", s)
    # Texas compound county name spacing normalizations
    s = re.sub(r"^DE WITT$", "DEWITT", s)
    s = re.sub(r"^MC CULLOCH$", "MCCULLOCH", s)
    s = re.sub(r"^MC LENNAN$", "MCLENNAN", s)
    s = re.sub(r"^MC MULLEN$", "MCMULLEN", s)
    return s.strip()


def normalize_city_name(x: Optional[str]) -> Optional[str]:
    """Normalize city names for matching HHS PRF records to SBA weights and Census Places."""
    if x is None:
        return None
    s = str(x).strip().upper()
    s = _RE_NON_ALNUM_SPACE.sub(" ", s)
    s = _RE_MULTI_SPACE.sub(" ", s).strip()
    s = re.sub(r"^FT\s+", "FORT ", s)
    s = re.sub(r"^MT\s+", "MOUNT ", s)
    s = re.sub(r"^ST\s+", "SAINT ", s)
    s = re.sub(r"^N\s+", "NORTH ", s)
    s = re.sub(r"^S\s+", "SOUTH ", s)
    s = re.sub(r"^E\s+", "EAST ", s)
    s = re.sub(r"^W\s+", "WEST ", s)
    return s.strip()


def normalize_bank_name(x: Optional[str]) -> Optional[str]:
    """Normalize bank charter names across FDIC SOD and SBA PPP lender fields."""
    if x is None:
        return None
    s = str(x).strip().upper()
    if s == "":
        return None
    s = s.replace("&", " AND ")
    s = _RE_NON_ALNUM_SPACE.sub(" ", s)
    s = _BANK_BOILERPLATE_RE.sub(" ", s)
    s = _RE_MULTI_SPACE.sub(" ", s).strip()
    return s if s != "" else None


def pad_fips5(x: Optional[object]) -> Optional[str]:
    """Zero-pad a numeric or string FIPS identifier to an exact 5-character string."""
    if x is None:
        return None
    s = str(x).strip()
    s = _RE_TRAILING_DOT_ZERO.sub("", s)
    if s == "" or not _RE_DIGITS_ONLY.match(s):
        return None
    return f"{int(s):05d}"


# --- File Hashing & Atomic HTTP Downloads -------------------------------------


def sha256_file(path: Union[str, Path], chunk_bytes: int = 1024 * 1024) -> str:
    """Compute hex content digest of a file in streaming 1 MB chunks."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Cannot hash missing file: {p}")
    h = hashlib.sha256()
    with p.open("rb") as fh:
        while True:
            buf = fh.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def download_atomic(
    url: str,
    dest: Union[str, Path],
    max_tries: int = 4,
    timeout_sec: float = 600.0,
    min_bytes: int = 100,
    expect_binary: bool = False,
    reject_html: bool = True,
    user_agent: str = "curl/8.5.0",
) -> Path:
    """Stream `url` to `<dest>.part`, validate status/size/content, then atomically replace `dest`."""
    dest_path = Path(dest)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = Path(f"{dest_path}.part")

    headers = {"User-Agent": user_agent}
    timeout = httpx.Timeout(timeout_sec, connect=30.0)

    for attempt in range(1, max_tries + 1):
        if part_path.exists():
            part_path.unlink()
        try:
            with httpx.Client(follow_redirects=True, timeout=timeout, headers=headers) as client:
                with client.stream("GET", url) as resp:
                    if resp.status_code not in (200, 206):
                        raise RuntimeError(f"HTTP {resp.status_code}")
                    with part_path.open("wb") as fh:
                        for chunk in resp.iter_bytes(chunk_size=65536):
                            fh.write(chunk)
            sz = part_path.stat().st_size if part_path.exists() else 0
            if sz < min_bytes:
                raise RuntimeError(f"File smaller than min_bytes ({sz} < {min_bytes})")
            if reject_html and not expect_binary:
                with part_path.open("rb") as fh:
                    head = fh.read(512).decode("utf-8", errors="ignore").lower()
                if "<!doctype html" in head or "<html" in head:
                    part_path.unlink(missing_ok=True)
                    raise ValueError(f"Endpoint returned HTML instead of data file: {url}")
            os.replace(part_path, dest_path)
            log_msg(f"Downloaded {dest_path.name} ({sz / 1e6:.2f} MB)")
            return dest_path
        except ValueError:
            raise
        except Exception as exc:
            part_path.unlink(missing_ok=True)
            log_msg(f"Attempt {attempt}/{max_tries} failed for {dest_path.name}: {exc}")
            if attempt < max_tries:
                time.sleep(min(2**attempt, 15))

    raise RuntimeError(f"Failed to download {url} after {max_tries} attempts.")


# --- Privacy / PII Guard ------------------------------------------------------

PII_FORBIDDEN_COLS: frozenset[str] = frozenset(
    {
        "borrower_name",
        "borrowername",
        "borrower_address",
        "borroweraddress",
        "borrower_city",
        "borrowercity",
        "borrower_zip",
        "borrowerzip",
        "project_address",
        "projectaddress",
        "provider_name",
        "providername",
        "loan_number",
        "loannumber",
        "originating_lender",
        "servicing_lender",
        "servicing_lender_name",
        "servicing_lender_address",
        "franchise_name",
        "phone",
        "ein",
        "ssn",
    }
)


def assert_no_pii(
    obj: Union[pl.DataFrame, Iterable[str]], context: str = "table"
) -> bool:
    """Raise ValueError if any forbidden borrower, provider, or lender identifier column is present."""
    cols = obj.columns if isinstance(obj, pl.DataFrame) else list(obj)
    hits = sorted({c.lower() for c in cols} & PII_FORBIDDEN_COLS)
    if hits:
        raise ValueError(
            f"PII guard triggered in {context} — forbidden column(s) present: {', '.join(hits)}"
        )
    return True
