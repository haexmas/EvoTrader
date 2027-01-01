from __future__ import annotations

import math
from typing import Callable
import numpy as np
from evo_trader._numba import njit


def select_diverse_top_k(
    candidates: np.ndarray,
    val_scores: np.ndarray,
    k: int = 5,
    min_rms_dist: float = 0.035,
) -> np.ndarray:
    """
    Waehlt bis zu k Kandidaten mit den hoechsten Validierungs-Scores aus,
    die paarweise mindestens `min_rms_dist` RMS-Gewichtsabstand besitzen.
    """
    if len(candidates) == 0:
        raise ValueError("Kandidatenliste fuer Ensemble-Selektion ist leer.")

    target_k = min(int(k), len(candidates))
    order = np.argsort(val_scores)[::-1]
    chosen: list[int] = []

    for idx in order:
        cand = candidates[idx]
        distinct = True
        for c_idx in chosen:
            rms_dist = float(np.linalg.norm(cand - candidates[c_idx]) / math.sqrt(cand.size))
            if rms_dist < min_rms_dist:
                distinct = False
                break
        if distinct:
            chosen.append(int(idx))
            if len(chosen) == target_k:
                break

    if len(chosen) < target_k:
        for idx in order:
            if int(idx) not in chosen:
                chosen.append(int(idx))
                if len(chosen) == target_k:
                    break

    return candidates[chosen]


def make_ensemble_evaluator(
    select_action_fn: Callable[[np.ndarray, np.ndarray, np.ndarray, int], int],
    n_market_features: int | None = 13,
    n_hidden: int = 12,
    relative_pnl: bool = False,
):
    """
    Kompilierter Mehrheits-Ensemble-Simulator mit identischer Open[t+1]-Execution,
    Session-/Broker-Spreads, Overnight-Swaps und Freitags-Glattstellung.
    """
    n_hid = max(1, int(n_hidden))

    @njit
    def evaluate_ensemble_segment(
        top_weights: np.ndarray,
        market_features: np.ndarray,
        open_prices: np.ndarray,
        close_prices: np.ndarray,
        atr14: np.ndarray,
        vol_ratio: np.ndarray,
        exec_log_ret: np.ndarray,
        base_order_cost: np.ndarray,
        swap_long_bar: np.ndarray,
        swap_short_bar: np.ndarray,
        force_flat_mask: np.ndarray,
        start_idx: int,
        length: int,
        slippage_rate: float,
        close_on_end: bool = True,
    ) -> tuple[np.ndarray, float, float, int]:
        n_members = top_weights.shape[0]
        majority = (n_members // 2) + 1
        n_mkt = market_features.shape[1] if n_market_features is None else n_market_features
        x_buf = np.empty(n_mkt + 3, dtype=np.float64)
        h_buf = np.empty(n_hid, dtype=np.float64)
        step_returns = np.zeros(length, dtype=np.float64)

        equity = 0.0
        peak = 0.0
        max_dd = 0.0
        prev_pos = 0
        hold_bars = 0
        entry_price = 0.0
        n_trades = 0

        for step in range(length):
            idx = start_idx + step
            fill_idx = min(idx + 1, len(base_order_cost) - 1)
            for f in range(n_mkt):
                x_buf[f] = market_features[idx, f]

            if prev_pos == 0:
                x_buf[n_mkt] = 0.0
                x_buf[n_mkt + 1] = 0.0
                x_buf[n_mkt + 2] = 0.0
            else:
                x_buf[n_mkt] = float(prev_pos)
                x_buf[n_mkt + 1] = math.tanh(float(hold_bars) / 24.0)
                unreal = float(prev_pos) * (close_prices[idx] - entry_price)
                scale = entry_price * 0.01 if relative_pnl else 2.0 * atr14[idx] + 1e-8
                x_buf[n_mkt + 2] = math.tanh(unreal / scale)

            if force_flat_mask[fill_idx]:
                pos = 0
            else:
                v_short = 0
                v_flat = 0
                v_long = 0
                for k in range(n_members):
                    act = select_action_fn(top_weights[k], x_buf, h_buf, prev_pos)
                    if act == -1:
                        v_short += 1
                    elif act == 0:
                        v_flat += 1
                    else:
                        v_long += 1

                pos = prev_pos
                if v_short >= majority:
                    pos = -1
                elif v_flat >= majority:
                    pos = 0
                elif v_long >= majority:
                    pos = 1

            delta_p = abs(pos - prev_pos)
            unit_cost = base_order_cost[fill_idx] + slippage_rate * vol_ratio[idx]

            if pos != prev_pos:
                if pos != 0:
                    n_trades += 1
                    entry_price = open_prices[idx + 1]
                    hold_bars = 1
                else:
                    entry_price = 0.0
                    hold_bars = 0
            elif pos != 0:
                hold_bars += 1

            carry = 0.0
            if pos == 1:
                carry = swap_long_bar[fill_idx]
            elif pos == -1:
                carry = swap_short_bar[fill_idx]

            net_ret = float(pos) * exec_log_ret[idx] + carry - unit_cost * float(delta_p)
            step_returns[step] = net_ret
            equity += net_ret
            if equity > peak:
                peak = equity
            dd = peak - equity
            if dd > max_dd:
                max_dd = dd
            prev_pos = pos

        if close_on_end and prev_pos != 0 and length > 0:
            last_idx = start_idx + length - 1
            fill_idx = min(last_idx + 2, len(base_order_cost) - 1)
            signal_idx = min(last_idx + 1, len(vol_ratio) - 1)
            exit_cost = (
                base_order_cost[fill_idx] + slippage_rate * vol_ratio[signal_idx]
            ) * float(abs(prev_pos))
            step_returns[length - 1] -= exit_cost
            equity -= exit_cost
            dd = peak - equity
            if dd > max_dd:
                max_dd = dd

        return step_returns, equity, max_dd, n_trades

    return evaluate_ensemble_segment
