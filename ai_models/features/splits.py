"""Chronological date splits with gap days (PROJECT_PLAN 3.3). train | gap | val | gap | test."""
from __future__ import annotations


def make_splits(dates: list[str], train_days: int, val_days: int, test_days: int, gap_days: int) -> dict[str, list[str]]:
    dates = sorted(dates)
    need = train_days + val_days + test_days + 2 * gap_days
    if len(dates) < need:
        raise ValueError(f"need {need} consecutive days for the split, have {len(dates)}")
    i = 0
    train = dates[i:i + train_days]; i += train_days + gap_days
    val = dates[i:i + val_days]; i += val_days + gap_days
    test = dates[i:i + test_days]
    return {"train": train, "val": val, "test": test}
