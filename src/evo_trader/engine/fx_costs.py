from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from evo_trader._numba import njit
from evo_trader.config import ExecutionConfig
from evo_trader.data.loader import OHLCVDataset


@dataclass(frozen=True)
class FXExecutionSchedules:
    """Vorberechnete, strikt kausale Kosten-, Carry- und Wochenend-Zeitplaene pro Kerze."""

    base_order_cost: np.ndarray   # Halber Spread + Kommission je einfacher Order
    swap_long_bar: np.ndarray     # Overnight-Carry fuer gehaltene Long-Position auf dieser Kerze
    swap_short_bar: np.ndarray    # Overnight-Carry fuer gehaltene Short-Position auf dieser Kerze
    force_flat_mask: np.ndarray   # True => Zielposition wird vor Wochenend-Schluss auf 0 gezwungen


@njit(cache=True)
def _compute_schedules_kernel(
    timestamps: np.ndarray,
    has_utc_timestamps: bool,
    has_dataset_spread: bool,
    spread_varies_by_bar: bool,
    dataset_spread_cost: np.ndarray,
    fee_rate: float,
    commission_rate: float,
    rollover_start_hour: int,
    rollover_end_hour: int,
    rollover_spread_mult: float,
    swap_hour_utc: int,
    swap_long_daily: float,
    swap_short_daily: float,
    triple_swap_weekday: int,
    flatten_friday_hour_utc: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(timestamps)
    base_cost = np.empty(n, dtype=np.float64)
    swap_long = np.zeros(n, dtype=np.float64)
    swap_short = np.zeros(n, dtype=np.float64)
    force_flat = np.zeros(n, dtype=np.bool_)

    prev_swap_day = -999_999_999

    for t in range(n):
        cost_t = (
            dataset_spread_cost[t] + commission_rate
            if has_dataset_spread
            else fee_rate
        )

        if has_utc_timestamps:
            ts = timestamps[t]
            days = ts // 86_400
            sec_in_day = ts % 86_400
            if sec_in_day < 0:
                sec_in_day += 86_400
                days -= 1
            hour = int(sec_in_day // 3_600)
            weekday = int((days + 3) % 7)  # Mo=0 .. So=6

            # 1. Rollover-Spread-Ausweitung (entfaellt nur bei echtem Spread je Kerze, der sie schon enthaelt)
            if not spread_varies_by_bar and rollover_start_hour >= 0 and rollover_end_hour >= 0:
                if rollover_start_hour <= rollover_end_hour:
                    in_roll = rollover_start_hour <= hour < rollover_end_hour
                else:
                    in_roll = (hour >= rollover_start_hour) or (hour < rollover_end_hour)
                if in_roll:
                    if has_dataset_spread:
                        cost_t = dataset_spread_cost[t] * rollover_spread_mult + commission_rate
                    else:
                        cost_t = cost_t * rollover_spread_mult

            # 2. Einmal pro Kalendertag zur Swap-Stunde Overnight-Carry buchen (inkl. M15/M30-Sicherheit)
            if swap_hour_utc >= 0 and hour >= swap_hour_utc and days != prev_swap_day:
                if weekday < 5:  # Montag bis Freitag
                    mult = 3.0 if (triple_swap_weekday == weekday) else 1.0
                    swap_long[t] = swap_long_daily * mult
                    swap_short[t] = swap_short_daily * mult
                    prev_swap_day = days

            # 3. Freitags vor Marktschluss glattstellen (Schutz vor Sonntags-Gaps)
            if flatten_friday_hour_utc >= 0:
                if (weekday == 4 and hour >= flatten_friday_hour_utc) or weekday == 5:
                    force_flat[t] = True

        base_cost[t] = cost_t

    return base_cost, swap_long, swap_short, force_flat


def build_fx_execution_schedules(
    dataset: OHLCVDataset,
    exec_cfg: ExecutionConfig,
) -> FXExecutionSchedules:
    """Erzeugt die kausalen Ausfuehrungs-Arrays fuer einen OHLCVDataset."""
    use_ds_spread = bool(exec_cfg.use_dataset_spread and dataset.spread_cost is not None)
    ds_spread = (
        dataset.spread_cost
        if use_ds_spread and dataset.spread_cost is not None
        else np.zeros(dataset.n_bars, dtype=np.float64)
    )

    base_cost, swap_l, swap_s, flat_mask = _compute_schedules_kernel(
        timestamps=dataset.timestamps,
        has_utc_timestamps=dataset.has_utc_timestamps,
        has_dataset_spread=use_ds_spread,
        spread_varies_by_bar=use_ds_spread and not dataset.spread_is_constant,
        dataset_spread_cost=ds_spread,
        fee_rate=exec_cfg.fee_rate,
        commission_rate=exec_cfg.commission_rate,
        rollover_start_hour=exec_cfg.rollover_start_hour_utc,
        rollover_end_hour=exec_cfg.rollover_end_hour_utc,
        rollover_spread_mult=exec_cfg.rollover_spread_mult,
        swap_hour_utc=exec_cfg.swap_hour_utc,
        swap_long_daily=exec_cfg.swap_long_daily,
        swap_short_daily=exec_cfg.swap_short_daily,
        triple_swap_weekday=exec_cfg.triple_swap_weekday,
        flatten_friday_hour_utc=exec_cfg.flatten_friday_hour_utc,
    )
    return FXExecutionSchedules(
        base_order_cost=base_cost,
        swap_long_bar=swap_l,
        swap_short_bar=swap_s,
        force_flat_mask=flat_mask,
    )
