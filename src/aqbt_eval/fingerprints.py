"""Golden-output fingerprints for regression-safe quant refactoring."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional

import numpy as np
import pandas as pd


def fingerprint_series(
    values: Iterable[float],
    *,
    n_round: int = 8,
    tol: float = 0.0,
) -> Dict[str, Any]:
    """Stable fingerprint of a numeric series."""
    raw = np.asarray(list(values), dtype=float)
    raw = raw[np.isfinite(raw)]
    if len(raw) == 0:
        raise ValueError("cannot fingerprint an empty or all-NaN series")
    r = np.round(raw, int(n_round)).astype(np.float64)
    h = hashlib.sha256(np.ascontiguousarray(r).tobytes()).hexdigest()[:16]
    std = float(r.std()) if len(r) > 1 else 0.0
    return {
        "n": int(len(r)),
        "first": float(r[0]),
        "last": float(r[-1]),
        "mean": float(r.mean()),
        "std": std,
        "hash": h,
        "tol": float(tol),
        "n_round": int(n_round),
    }


def fingerprint_frame(
    df: pd.DataFrame,
    *,
    key_cols: Optional[Iterable[str]] = None,
    n_round: int = 8,
    tol: float = 0.0,
) -> Dict[str, Any]:
    """Fingerprint the numeric columns of a DataFrame, independent of column order."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")
    data = df.copy()
    if key_cols:
        keys = [k for k in key_cols if k in data.columns]
        if keys:
            data = data.sort_values(keys).reset_index(drop=True)
    data = data.reindex(sorted(data.columns), axis=1)
    numeric = data.select_dtypes(include=[np.number]).round(int(n_round))
    if numeric.empty:
        raise ValueError("DataFrame has no numeric columns to fingerprint")
    arr = numeric.to_numpy(dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    arr = np.where(np.isfinite(arr), arr, -9e9)
    h = hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()[:16]
    out: Dict[str, Any] = {
        "n": int(len(data)),
        "cols": list(data.columns),
        "numeric_cols": list(numeric.columns),
        "hash": h,
        "tol": float(tol),
        "n_round": int(n_round),
        "mean": float(finite.mean()) if len(finite) else 0.0,
        "std": float(finite.std()) if len(finite) > 1 else 0.0,
    }
    date_col = next((c for c in data.columns if str(c).lower() in ("date", "trade_date")), None)
    if date_col is not None and len(data):
        out["first"] = str(data[date_col].iloc[0])
        out["last"] = str(data[date_col].iloc[-1])
    return out


def _within_tol(a: float, b: float, rtol: float, atol: float) -> bool:
    return abs(float(a) - float(b)) <= float(atol) + float(rtol) * max(abs(float(a)), abs(float(b)), 1e-12)


def compare_fingerprints(
    current: Mapping[str, Any],
    baseline: Mapping[str, Any],
    *,
    rtol: Optional[float] = None,
    atol: float = 0.0,
) -> Dict[str, Any]:
    """Compare current fingerprint with a frozen baseline.

    Exact mode compares count + deterministic hash. If ``rtol`` (or the
    baseline's stored ``tol``) is non-zero, summary values are also compared
    with tolerance; this is useful when multi-threaded training produces tiny
    floating-point differences.
    """
    differences = []
    if int(current.get("n", -1)) != int(baseline.get("n", -2)):
        differences.append(f"n differs: {current.get('n')} vs {baseline.get('n')}")
    tolerance = float(baseline.get("tol", 0.0) if rtol is None else rtol)
    if tolerance <= 0 and atol <= 0:
        if current.get("hash") != baseline.get("hash"):
            differences.append(f"hash differs: {current.get('hash')} vs {baseline.get('hash')}")
    else:
        for key in ("first", "last", "mean", "std"):
            if key in baseline and key in current:
                try:
                    same = _within_tol(
                        float(current[key]), float(baseline[key]), tolerance, atol,
                    )
                except (TypeError, ValueError):
                    # Frame fingerprints store first/last dates as strings.
                    same = current[key] == baseline[key]
                if not same:
                    differences.append(f"{key} differs: {current[key]} vs {baseline[key]}")
    return {
        "passed": len(differences) == 0,
        "differences": differences,
        "mode": "exact" if tolerance <= 0 and atol <= 0 else "tolerant",
        "rtol": tolerance,
        "atol": float(atol),
    }


def save_fingerprint(fingerprint: Mapping[str, Any], path: str | Path) -> str:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(dict(fingerprint), f, ensure_ascii=False, indent=1, default=str)
    os.replace(tmp, p)
    return str(p)


def load_fingerprint(path: str | Path) -> Dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError("fingerprint file must contain a JSON object")
    return data
