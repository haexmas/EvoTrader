from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd

from evotrader_fx_s32.macro_common import HOLDOUT_CUTOFF_EXCLUSIVE


@dataclass(frozen=True)
class S32Fold:
    name: str
    train_start: int
    train_end: int
    val_start: int
    val_end: int
    test_start: int
    test_end: int


def build_annual_folds(
    dates: np.ndarray,
    first_test_year: int = 2014,
    last_full_year: int = 2024,
    include_2025h1: bool = True,
    train_years: int = 4,
    val_years: int = 1,
    purge_days: int = 5,
    min_train_days: int = 350,
) -> list[S32Fold]:
    """
    Erzeugt die chronologischen Jahres-Folds (`2014..2024` + `2025H1`, 5 Jahre Gesamt-Lookback:
    4 Jahre Training + 5 Tage Purge + 1 Jahr Inner-Validation + 5 Tage Purge -> Testjahr).
    """
    dt_index = pd.DatetimeIndex(pd.to_datetime(dates))
    windows: list[tuple[str, pd.Timestamp, pd.Timestamp]] = [
        (str(yr), pd.Timestamp(f"{yr}-01-01"), pd.Timestamp(f"{yr + 1}-01-01"))
        for yr in range(first_test_year, last_full_year + 1)
    ]
    if include_2025h1:
        windows.append(("2025H1", pd.Timestamp("2025-01-01"), HOLDOUT_CUTOFF_EXCLUSIVE))

    folds: list[S32Fold] = []
    for name, t_s_ts, t_e_ts in windows:
        te = int(dt_index.searchsorted(t_s_ts, side="left"))
        tx = int(dt_index.searchsorted(t_e_ts, side="left"))
        if tx - te < 20:
            continue

        v_start_ts = t_s_ts - pd.DateOffset(years=val_years)
        tr_start_ts = v_start_ts - pd.DateOffset(years=train_years)

        a = int(dt_index.searchsorted(tr_start_ts, side="left"))
        vs_raw = int(dt_index.searchsorted(v_start_ts, side="left"))
        b = max(a, vs_raw - purge_days)
        vs = vs_raw
        ve = max(vs, te - purge_days)

        if (b - a) >= min_train_days and (ve - vs) >= 40:
            folds.append(S32Fold(name, a, b, vs, ve, te, tx))

    if not folds:
        raise ValueError("Keine gueltigen Walk-Forward-Folds im Panel erzeugbar (pruefe Historienbeginn).")
    return folds
