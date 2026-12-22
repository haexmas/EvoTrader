from __future__ import annotations

import math
import numpy as np

from evotrader_fx20y._numba import njit


@njit
def label_hypothetical_trade(
    t: int,
    side: int,
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    h4_atr14: np.ndarray,
    h4_vol_ratio: np.ndarray,
    spread_side: np.ndarray,
    friday_exit_mask: np.ndarray,
    swap_mult_bar: np.ndarray,
    horizon_end: int,
    sl_mult: float = 1.25,
    tp_mult: float = 2.50,
    use_trailing: bool = True,
    trail_start_mult: float = 1.50,
    trail_dist_mult: float = 0.75,
    max_hold_bars: int = 96,
    commission_side: float = 0.00003,
    slippage_base: float = 0.00002,
    swap_long_daily: float = -0.00002,
    swap_short_daily: float = -0.00001,
) -> tuple[float, float, float, float]:
    """
    Berechnet fuer die Stufe-0-IC-Analyse und Ridge-Referenz das exakte hypothetische Ergebnis
    (gross_R, net_R, gross_bps, net_bps) eines Einstiegs zu `opens[t + 1]` unter H4-ATR-Barrieren.
    """
    fill = t + 1
    if fill >= horizon_end or h4_atr14[t] <= 0.0:
        return 0.0, 0.0, 0.0, 0.0

    entry = opens[fill]
    a = h4_atr14[t]
    rel_atr = a / max(entry, 1e-12)
    stop = entry * math.exp(-float(side) * sl_mult * rel_atr)
    target = entry * math.exp(float(side) * tp_mult * rel_atr)
    best = entry
    trail_on = False

    sp_open = spread_side[t] * (closes[t] / max(entry, 1e-12))
    cost = sp_open + commission_side + slippage_base * h4_vol_ratio[t]
    gross = 0.0
    swaps = 0.0
    closed = False
    exit_price = closes[fill]

    for step in range(max_hold_bars):
        i = fill + step
        if i >= horizon_end:
            break
        base = entry if step == 0 else closes[i - 1]
        if side == 1:
            if lows[i] <= stop:
                exit_price = opens[i] if opens[i] < stop else stop
                closed = True
            elif highs[i] >= target:
                exit_price = target
                closed = True
            elif use_trailing:
                if (not trail_on) and highs[i] >= entry * math.exp(trail_start_mult * rel_atr):
                    trail_on = True
                    best = highs[i]
                    stop = max(stop, best * math.exp(-trail_dist_mult * rel_atr))
                elif trail_on and highs[i] > best:
                    best = highs[i]
                    stop = max(stop, best * math.exp(-trail_dist_mult * rel_atr))
        else:
            if highs[i] >= stop:
                exit_price = opens[i] if opens[i] > stop else stop
                closed = True
            elif lows[i] <= target:
                exit_price = target
                closed = True
            elif use_trailing:
                if (not trail_on) and lows[i] <= entry * math.exp(-trail_start_mult * rel_atr):
                    trail_on = True
                    best = lows[i]
                    stop = min(stop, best * math.exp(trail_dist_mult * rel_atr))
                elif trail_on and lows[i] < best:
                    best = lows[i]
                    stop = min(stop, best * math.exp(trail_dist_mult * rel_atr))

        if (not closed) and friday_exit_mask[i]:
            exit_price = closes[i]
            closed = True
        if (not closed) and (step == max_hold_bars - 1 or i == horizon_end - 1):
            exit_price = closes[i]
            closed = True

        mark = exit_price if closed else closes[i]
        gross += float(side) * math.log(max(mark, 1e-12) / max(base, 1e-12))

        if (not closed) and swap_mult_bar[i] > 0.0:
            swaps += (swap_long_daily if side == 1 else swap_short_daily) * swap_mult_bar[i]

        if closed:
            known_i = max(t, i - 1)
            sp_exit = spread_side[known_i] * (closes[known_i] / max(exit_price, 1e-12))
            cost += sp_exit + commission_side + slippage_base * h4_vol_ratio[known_i]
            break

    net = gross - cost + swaps
    one_r_rel = max(1e-12, (sl_mult * a) / max(entry, 1e-12))
    return gross / one_r_rel, net / one_r_rel, gross * 10_000.0, net * 10_000.0
