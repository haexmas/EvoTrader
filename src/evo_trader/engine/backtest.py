from __future__ import annotations

import math
from typing import Callable
import numpy as np

from evo_trader._numba import njit, prange
from evo_trader.engine.fitness import compute_episode_fitness


@njit(cache=True)
def compute_open_to_open_returns(open_prices: np.ndarray) -> np.ndarray:
    """
    Fuer eine Entscheidung am Ende von Kerze t (Close[t]), die zu Open[t+1] gefillt
    und bis Open[t+2] gehalten wird: ln(Open[t+2] / Open[t+1]).
    """
    n = len(open_prices)
    exec_log_ret = np.zeros(n, dtype=np.float64)
    eps = 1e-12
    for t in range(n - 2):
        exec_log_ret[t] = math.log(max(open_prices[t + 2], eps) / max(open_prices[t + 1], eps))
    return exec_log_ret


def make_backtest_kernels(
    select_action_fn: Callable[[np.ndarray, np.ndarray, np.ndarray, int], int],
    n_market_features: int | None = 13,
    n_hidden: int = 12,
    relative_pnl: bool = False,
):
    """
    JIT-Factory: Kompiliert Episoden- und Populations-Kernels fuer jede beliebige Policy.
    Unterstuetzt Open[t+1]-Execution, dynamische ATR-Slippage, Session-/Broker-Spreads,
    Overnight-Swaps (Carry) und Freitags-Glattstellung (`force_flat_mask`).
    """
    n_hid = max(1, int(n_hidden))

    @njit
    def simulate_single_episode(
        w: np.ndarray,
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
        ep_len: int,
        slippage_rate: float,
        alpha_out: float,
        kappa_dd: float,
        eps0: float,
        d_tol: float,
        lambda_dd: float,
        tau_free: float,
        lambda_l1: float,
        lambda_turn: float,
        n_min: int,
        lambda_min: float,
        close_on_end: bool = False,
    ) -> tuple[float, float, float, float, float, float, float]:
        n_mkt = market_features.shape[1] if n_market_features is None else n_market_features
        x_buf = np.empty(n_mkt + 3, dtype=np.float64)
        h_buf = np.empty(n_hid, dtype=np.float64)

        equity = 0.0
        peak_equity = 0.0
        max_dd = 0.0
        downside_sq_sum = 0.0
        total_turnover = 0.0

        prev_pos = 0
        hold_bars = 0
        entry_price = 0.0
        n_trades = 0
        current_trade_pnl = 0.0
        max_trade_pnl = 0.0

        for step in range(ep_len):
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
                pos = select_action_fn(w, x_buf, h_buf, prev_pos)

            delta_p = abs(pos - prev_pos)
            total_turnover += float(delta_p)

            unit_cost = base_order_cost[fill_idx] + slippage_rate * vol_ratio[idx]

            if pos != prev_pos:
                if prev_pos != 0:
                    current_trade_pnl -= unit_cost
                    if current_trade_pnl > max_trade_pnl:
                        max_trade_pnl = current_trade_pnl
                    current_trade_pnl = 0.0
                if pos != 0:
                    n_trades += 1
                    current_trade_pnl = -unit_cost
                    entry_price = open_prices[idx + 1]
                    hold_bars = 1
                else:
                    entry_price = 0.0
                    hold_bars = 0
            else:
                if pos != 0:
                    hold_bars += 1

            carry = 0.0
            if pos == 1:
                carry = swap_long_bar[fill_idx]
            elif pos == -1:
                carry = swap_short_bar[fill_idx]

            gross_ret = float(pos) * exec_log_ret[idx] + carry
            net_ret = gross_ret - unit_cost * float(delta_p)
            if pos != 0:
                current_trade_pnl += gross_ret

            equity += net_ret
            if equity > peak_equity:
                peak_equity = equity
            dd = peak_equity - equity
            if dd > max_dd:
                max_dd = dd

            if net_ret < 0.0:
                downside_sq_sum += net_ret * net_ret

            prev_pos = pos

        if close_on_end and prev_pos != 0 and ep_len > 0:
            last_idx = start_idx + ep_len - 1
            fill_idx = min(last_idx + 2, len(base_order_cost) - 1)
            signal_idx = min(last_idx + 1, len(vol_ratio) - 1)
            exit_cost = (
                base_order_cost[fill_idx] + slippage_rate * vol_ratio[signal_idx]
            ) * float(abs(prev_pos))
            total_turnover += float(abs(prev_pos))
            equity -= exit_cost
            current_trade_pnl -= exit_cost
            dd = peak_equity - equity
            if dd > max_dd:
                max_dd = dd
            downside_sq_sum += exit_cost * exit_cost
            if current_trade_pnl > max_trade_pnl:
                max_trade_pnl = current_trade_pnl
            prev_pos = 0

        if prev_pos != 0 and current_trade_pnl > max_trade_pnl:
            max_trade_pnl = current_trade_pnl

        total_score, q_score, p_turn, p_min = compute_episode_fitness(
            equity,
            max_trade_pnl,
            downside_sq_sum,
            max_dd,
            total_turnover,
            n_trades,
            ep_len,
            alpha_out,
            kappa_dd,
            eps0,
            d_tol,
            lambda_dd,
            tau_free,
            lambda_l1,
            lambda_turn,
            n_min,
            lambda_min,
        )
        return total_score, q_score, p_turn, p_min, float(n_trades), equity, max_dd

    @njit(parallel=True)
    def evaluate_population_parallel(
        pop_weights: np.ndarray,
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
        ep_starts: np.ndarray,
        ep_len: int,
        slippage_rate: float,
        alpha_out: float,
        kappa_dd: float,
        eps0: float,
        d_tol: float,
        lambda_dd: float,
        tau_free: float,
        lambda_l1: float,
        lambda_turn: float,
        n_min: int,
        lambda_min: float,
    ) -> np.ndarray:
        pop_size = pop_weights.shape[0]
        n_eps = len(ep_starts)
        results = np.empty((pop_size, n_eps, 7), dtype=np.float64)

        for i in prange(pop_size):
            w = pop_weights[i]
            for m in range(n_eps):
                s, q, pt, pm, nt, eq, dd = simulate_single_episode(
                    w,
                    market_features,
                    open_prices,
                    close_prices,
                    atr14,
                    vol_ratio,
                    exec_log_ret,
                    base_order_cost,
                    swap_long_bar,
                    swap_short_bar,
                    force_flat_mask,
                    ep_starts[m],
                    ep_len,
                    slippage_rate,
                    alpha_out,
                    kappa_dd,
                    eps0,
                    d_tol,
                    lambda_dd,
                    tau_free,
                    lambda_l1,
                    lambda_turn,
                    n_min,
                    lambda_min,
                    False,
                )
                results[i, m, 0] = s
                results[i, m, 1] = q
                results[i, m, 2] = pt
                results[i, m, 3] = pm
                results[i, m, 4] = nt
                results[i, m, 5] = eq
                results[i, m, 6] = dd

        return results

    return simulate_single_episode, evaluate_population_parallel
