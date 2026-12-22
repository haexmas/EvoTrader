from __future__ import annotations

import math
import numpy as np

from evotrader_fx20y._numba import njit


@njit
def _clip(x: float, lo: float, hi: float) -> float:
    return min(hi, max(lo, x))


@njit
def simulate_eurusd_h4atr(
    features: np.ndarray,          # (N, 11): 0..7 Richtung, 8..10 Regime
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    h4_atr14: np.ndarray,
    h4_vol_ratio: np.ndarray,
    spread_side: np.ndarray,
    real: np.ndarray,
    tradable: np.ndarray,
    session_id: np.ndarray,
    friday_exit_mask: np.ndarray,
    swap_mult_bar: np.ndarray,
    allowed_session_mask: np.ndarray,  # bool Array der Laenge 5 fuer session_id 0..4
    w_exp: np.ndarray,                 # (8,) normierter Richtungsvektor fuer Expansion (Sessions 2, 3)
    w_rev: np.ndarray,                 # (8,) normierter Richtungsvektor fuer Reversion (Sessions 1, 4)
    theta_exp: float,
    theta_rev: float,
    gamma_vol: float,
    gamma_squeeze: float,
    gamma_adx_rev: float,              # Hebt in starken H4-Trends (u3 > 0) die Reversions-Huerde an
    start: int,
    end: int,
    sl_mult: float = 1.25,
    tp_mult: float = 2.50,
    use_trailing: bool = True,
    trail_start_mult: float = 1.50,
    trail_dist_mult: float = 0.75,
    max_hold_bars: int = 96,
    cost_mult: float = 1.0,
    commission_side: float = 0.00003,
    slippage_base: float = 0.00002,
    swap_long_daily: float = -0.00002,
    swap_short_daily: float = -0.00001,
    record: bool = True,
):
    """
    Kausaler 1.0x-EURUSD-Simulator mit H1-Taktung und H4-ATR-Barrieren:
    - Signal an Kerze `sig_t` nutzt ausschliesslich `h4_atr14[sig_t]` und `spread_side[sig_t]`.
    - Ausfuehrung zu `opens[sig_t + 1]`.
    - Bestehendes Stop/Target wird geprueft, BEVOR ein Trailing-Stop am Kerzenende fuer `t+1` nachgezogen wird.
    """
    n = max(0, end - start)
    bar_returns = np.zeros(n, dtype=np.float64)
    max_tr = n if record else 1
    net_bps = np.zeros(max_tr, dtype=np.float64)
    gross_bps = np.zeros(max_tr, dtype=np.float64)
    net_r = np.zeros(max_tr, dtype=np.float64)
    entry_ids = np.zeros(max_tr, dtype=np.int32)
    exit_ids = np.zeros(max_tr, dtype=np.int32)
    entry_sessions = np.zeros(max_tr, dtype=np.int8)

    nt = 0
    pos = 0
    pending = 0
    pending_sig_t = -1
    pending_sess = 0
    entry = 0.0
    atr_entry = 0.0
    stop = 0.0
    target = 0.0
    best = 0.0
    trail_on = False
    trade_gross = 0.0
    trade_cost = 0.0
    trade_swap = 0.0
    entry_i = -1
    active_sess = 0
    prev_close = 0.0

    for t in range(start, end):
        j = t - start
        opened = False
        open_cost = 0.0

        if pending != 0:
            sig_t = pending_sig_t
            if t == sig_t + 1 and real[t] and h4_atr14[sig_t] > 0.0:
                pos = pending
                opened = True
                entry = opens[t]
                atr_entry = h4_atr14[sig_t]
                rel_atr = atr_entry / max(entry, 1e-12)
                if pos == 1:
                    stop = entry * math.exp(-sl_mult * rel_atr)
                    target = entry * math.exp(tp_mult * rel_atr)
                else:
                    stop = entry * math.exp(sl_mult * rel_atr)
                    target = entry * math.exp(-tp_mult * rel_atr)
                best = entry
                trail_on = False
                trade_gross = 0.0
                trade_cost = 0.0
                trade_swap = 0.0
                entry_i = t
                active_sess = pending_sess

                sp_open = spread_side[sig_t] * (closes[sig_t] / max(entry, 1e-12))
                open_cost = (sp_open + commission_side + slippage_base * h4_vol_ratio[sig_t]) * cost_mult
                trade_cost += open_cost
            pending = 0
            pending_sig_t = -1
            pending_sess = 0

        if pos != 0:
            base = entry if (opened or t == start) else prev_close
            exit_price = 0.0
            do_exit = False

            if pos == 1:
                if lows[t] <= stop:
                    exit_price = opens[t] if opens[t] < stop else stop
                    do_exit = True
                elif highs[t] >= target:
                    exit_price = target
                    do_exit = True
                elif use_trailing:
                    if (not trail_on) and highs[t] >= entry * math.exp(trail_start_mult * rel_atr):
                        trail_on = True
                        best = highs[t]
                        stop = max(stop, best * math.exp(-trail_dist_mult * rel_atr))
                    elif trail_on and highs[t] > best:
                        best = highs[t]
                        stop = max(stop, best * math.exp(-trail_dist_mult * rel_atr))
            else:
                if highs[t] >= stop:
                    exit_price = opens[t] if opens[t] > stop else stop
                    do_exit = True
                elif lows[t] <= target:
                    exit_price = target
                    do_exit = True
                elif use_trailing:
                    if (not trail_on) and lows[t] <= entry * math.exp(-trail_start_mult * rel_atr):
                        trail_on = True
                        best = lows[t]
                        stop = min(stop, best * math.exp(trail_dist_mult * rel_atr))
                    elif trail_on and lows[t] < best:
                        best = lows[t]
                        stop = min(stop, best * math.exp(trail_dist_mult * rel_atr))

            if (not do_exit) and (t - entry_i >= max_hold_bars - 1):
                exit_price = closes[t]
                do_exit = True
            if (not do_exit) and friday_exit_mask[t]:
                exit_price = closes[t]
                do_exit = True
            if (not do_exit) and (t == end - 1):
                exit_price = closes[t]
                do_exit = True

            mark = exit_price if do_exit else closes[t]
            gross_step = float(pos) * math.log(max(mark, 1e-12) / max(base, 1e-12))
            trade_gross += gross_step

            step_cost = 0.0
            if do_exit:
                known_t = max(0, t - 1)
                sp_exit = spread_side[known_t] * (closes[known_t] / max(mark, 1e-12))
                step_cost = (sp_exit + commission_side + slippage_base * h4_vol_ratio[known_t]) * cost_mult
                trade_cost += step_cost

            swap_step = 0.0
            if (not do_exit) and swap_mult_bar[t] > 0.0:
                daily_sw = swap_long_daily if pos == 1 else swap_short_daily
                swap_step = daily_sw * swap_mult_bar[t] * cost_mult
                trade_swap += swap_step

            net_log_step = gross_step - step_cost - open_cost + swap_step
            bar_returns[j] = math.exp(net_log_step) - 1.0

            if do_exit:
                net_trade = trade_gross - trade_cost + trade_swap
                if record:
                    one_r_rel = max(1e-12, (sl_mult * atr_entry) / max(entry, 1e-12))
                    net_bps[nt] = net_trade * 10_000.0
                    gross_bps[nt] = trade_gross * 10_000.0
                    net_r[nt] = net_trade / one_r_rel
                    entry_ids[nt] = entry_i
                    exit_ids[nt] = t
                    entry_sessions[nt] = active_sess
                nt += 1
                pos = 0
                entry = 0.0
                prev_close = 0.0
            else:
                prev_close = closes[t]

        # Neue Signale nur nach Kerzenschluss, wenn flach und Ziel-Session freigegeben ist
        if pos == 0 and t < end - 1 and tradable[t]:
            sid = int(session_id[t])
            if allowed_session_mask[sid]:
                is_exp = (sid == 2) or (sid == 3)
                w_vec = w_exp if is_exp else w_rev
                score = 0.0
                for k in range(8):
                    score += w_vec[k] * features[t, k]

                u_vol = features[t, 8]
                u_sqz = features[t, 9]
                u_adx = features[t, 10]
                if is_exp:
                    th = theta_exp + gamma_vol * u_vol - gamma_squeeze * u_sqz
                else:
                    th = theta_rev + gamma_vol * u_vol + gamma_adx_rev * max(0.0, u_adx)
                eff_th = _clip(th, 0.15, 0.85)

                if score > eff_th:
                    pending = 1
                    pending_sig_t = t
                    pending_sess = sid
                elif score < -eff_th:
                    pending = -1
                    pending_sig_t = t
                    pending_sess = sid

    equity = 1.0
    peak = 1.0
    maxdd = 0.0
    for j in range(n):
        equity *= max(1e-12, 1.0 + bar_returns[j])
        if equity > peak:
            peak = equity
        dd = 1.0 - (equity / peak)
        if dd > maxdd:
            maxdd = dd

    if record:
        return (
            bar_returns,
            net_bps[:nt].copy(),
            gross_bps[:nt].copy(),
            net_r[:nt].copy(),
            entry_ids[:nt].copy(),
            exit_ids[:nt].copy(),
            entry_sessions[:nt].copy(),
            nt,
            math.log(equity),
            maxdd,
        )
    return (
        bar_returns,
        net_bps[:0],
        gross_bps[:0],
        net_r[:0],
        entry_ids[:0],
        exit_ids[:0],
        entry_sessions[:0],
        nt,
        math.log(equity),
        maxdd,
    )
