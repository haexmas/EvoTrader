from __future__ import annotations

import numpy as np

from evo_trader.data.loader import OHLCVDataset
from evo_trader.evaluation.walk_forward_models import WalkForwardSplit


def build_walk_forward_splits(
    n_bars: int,
    warmup_bars: int,
    train_bars: int,
    val_bars: int,
    test_bars: int,
    step_bars: int,
    purge_bars: int,
    episode_len: int,
) -> list[WalkForwardSplit]:
    eff_purge = max(2, int(purge_bars))
    if train_bars <= episode_len or val_bars <= episode_len:
        raise ValueError("train_bars und val_bars muessen groesser als episode_len sein.")
    if step_bars <= 0 or test_bars <= 0:
        raise ValueError("step_bars und test_bars muessen positiv sein.")
    if step_bars < test_bars:
        raise ValueError(
            "step_bars muss mindestens test_bars betragen, sonst zaehlen ueberlappende OOS-Kerzen mehrfach."
        )

    max_valid_end = n_bars - 2
    splits: list[WalkForwardSplit] = []
    fold_id = 0

    while True:
        train_start = warmup_bars + fold_id * step_bars
        train_end = train_start + train_bars
        val_start = train_end + eff_purge
        val_end = val_start + val_bars
        test_start = val_end + eff_purge
        test_end = test_start + test_bars

        if test_end > max_valid_end:
            break

        splits.append(
            WalkForwardSplit(
                fold_id=fold_id,
                train_start=train_start,
                train_end=train_end,
                val_start=val_start,
                val_end=val_end,
                test_start=test_start,
                test_end=test_end,
            )
        )
        fold_id += 1

    if not splits:
        raise ValueError(
            f"Datensatz ({n_bars} Kerzen) zu kurz fuer mindestens einen Walk-Forward-Fold."
        )
    return splits


def _resolve_aux_train_end(
    primary_ds: OHLCVDataset,
    aux_ds: OHLCVDataset,
    split: WalkForwardSplit,
) -> int:
    """Bestimmt kausal das zulaessige Trainingsende in einem Zusatz-Paar ohne Zeit-Leak."""
    max_train_end = aux_ds.n_bars - 2
    if primary_ds.has_utc_timestamps and aux_ds.has_utc_timestamps:
        cutoff_ts = int(primary_ds.timestamps[split.train_end - 1])
        return min(int(np.searchsorted(aux_ds.timestamps, cutoff_ts, side="right")), max_train_end)
    return min(split.train_end, max_train_end)
