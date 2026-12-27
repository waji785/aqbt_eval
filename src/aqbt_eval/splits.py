"""Walk-forward time splits with strict train/test separation."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, List, Optional, Sequence

import pandas as pd


@dataclass(frozen=True)
class WalkForwardSplit:
    split: int
    mode: str
    train_start: Any
    train_end: Any
    test_start: Any
    test_end: Any
    n_train: int
    n_test: int

    def to_dict(self) -> dict:
        data = asdict(self)
        for key in ("train_start", "train_end", "test_start", "test_end"):
            if hasattr(data[key], "isoformat"):
                data[key] = data[key].isoformat()[:10]
        return data


def walk_forward_splits(
    dates: Sequence[Any],
    train_size: int,
    test_size: int,
    *,
    step: Optional[int] = None,
    mode: str = "rolling",
    require_full_test: bool = True,
) -> List[WalkForwardSplit]:
    """Generate expanding or rolling walk-forward splits.

    Parameters
    ----------
    dates:
        Ordered dates (or unique trading dates). Sorted unique values are used
        as the canonical calendar.
    train_size:
        Number of observations in the initial training window.
    test_size:
        Number of observations in each test window.
    step:
        Advance between test windows; defaults to ``test_size`` (non-overlapping
        test windows).
    mode:
        ``rolling``: fixed-length training window ending before each test;
        ``expanding``: training starts at the first observation and grows.
    require_full_test:
        If true, only emit splits whose test window has exactly ``test_size``
        dates; otherwise the final test window may be shorter.

    Guarantees: ``train_end < test_start`` for every split (no temporal
    leakage between training and test). Test windows may overlap if a caller
    explicitly chooses ``step < test_size``.
    """
    if mode not in ("rolling", "expanding"):
        raise ValueError("mode must be 'rolling' or 'expanding'")
    if train_size <= 0 or test_size <= 0:
        raise ValueError("train_size and test_size must be positive")
    step = test_size if step is None else int(step)
    if step <= 0:
        raise ValueError("step must be positive")
    idx = pd.DatetimeIndex(pd.to_datetime(pd.Series(list(dates)), errors="coerce"))
    if idx.isna().any():
        raise ValueError("dates contains invalid values")
    idx = idx.drop_duplicates().sort_values()
    n = len(idx)
    if n < train_size + 1:
        return []
    splits: List[WalkForwardSplit] = []
    split_id = 0
    offset = 0
    while True:
        test_start_pos = offset + train_size
        test_end_pos = test_start_pos + test_size  # exclusive
        if test_end_pos > n:
            if not require_full_test and test_start_pos < n:
                test_end_pos = n
            else:
                break
        if mode == "rolling":
            train_start_pos = test_start_pos - train_size
        else:
            train_start_pos = 0
        splits.append(WalkForwardSplit(
            split=split_id,
            mode=mode,
            train_start=idx[train_start_pos],
            train_end=idx[test_start_pos - 1],
            test_start=idx[test_start_pos],
            test_end=idx[test_end_pos - 1],
            n_train=int(test_start_pos - train_start_pos),
            n_test=int(test_end_pos - test_start_pos),
        ))
        split_id += 1
        offset += step
    return splits


def splits_frame(splits: Sequence[WalkForwardSplit]) -> pd.DataFrame:
    """Convenience DataFrame view of walk-forward splits."""
    return pd.DataFrame([s.to_dict() for s in splits])
