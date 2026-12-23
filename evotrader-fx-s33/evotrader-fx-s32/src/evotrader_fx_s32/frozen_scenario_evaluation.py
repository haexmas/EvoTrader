from __future__ import annotations

import math
import numpy as np
from scipy.stats import t as student_t

from evotrader_fx_s32.broker_cost_scenarios import (
    BrokerCostScenario,
    DAY_COUNT_BASIS,
    XCCY_BASIS_PCT_PA,
)
from evotrader_fx_s32.execution_microstructure import ExecutionMicrostructureArrays
from evotrader_fx_s32.panel_builder import Daily10NYPanel
from evotrader_fx_s32.simulator import evaluate_weight_path
from evotrader_fx_s32.walk_forward import (
    S32Fold,
    aggregate_to_iso_weeks,
    compute_weekly_dsr,
    moving_block_bootstrap_ci,
)


def evaluate_frozen_weights_under_scenario(
    weights: np.ndarray,                 # (N_steps, C) eingefrorene Zielgewichte fuer [start, end)
    panel: Daily10NYPanel,
    micro: ExecutionMicrostructureArrays,
    scenario: BrokerCostScenario,
    start: int,
    end: int,
    extra_annual_drag_bps: float = 0.0,
    extra_exec_cost_mult: float = 1.0,
    liquidate_at_end: bool = True,
    terminal_exit_half_spread_rel: np.ndarray | None = None,
    terminal_exit_range_rel: np.ndarray | None = None,
) -> dict[str, object]:
    """
    Rechnet einen exakt eingefrorenen Gewichtspfad (`weights`) unter `scenario` ab.
    Falls `scenario.reconcile_s32_baseline == True`, wird exakt `evaluate_weight_path` aus S-0032 aufgerufen.
    """
    if scenario.reconcile_s32_baseline and extra_annual_drag_bps == 0.0 and extra_exec_cost_mult == 1.0:
        nr, gr, sp_c, ca_c, tc, to_l1, g_exp, f_ret, f_dd = evaluate_weight_path(
            weights,
            panel.spot_simple_ret,
            panel.carry_simple_ret,
            panel.half_spread_rel,
            panel.delta_days,
            start,
            end,
            commission_per_side=scenario.commission_per_side,
            cost_mult=1.0,
            annual_carry_haircut=0.0,
            liquidate_at_end=liquidate_at_end,
            exit_half_spread_rel=terminal_exit_half_spread_rel,
        )
        return {
            "net_ret": nr,
            "gross_ret": gr,
            "spot_contrib": sp_c,
            "carry_contrib": ca_c,
            "cost_vec": tc,
            "turnover_l1": to_l1,
            "gross_exposure": g_exp,
            "total_return": float(f_ret),
            "maxdd": float(f_dd),
        }

    n_steps = max(0, end - start)
    n_ccy = weights.shape[1]
    net_ret = np.zeros(n_steps, dtype=np.float64)
    gross_ret = np.zeros(n_steps, dtype=np.float64)
    spot_contrib = np.zeros(n_steps, dtype=np.float64)
    carry_contrib = np.zeros(n_steps, dtype=np.float64)
    cost_vec = np.zeros(n_steps, dtype=np.float64)
    turnover_l1 = np.zeros(n_steps, dtype=np.float64)
    gross_exposure = np.zeros(n_steps, dtype=np.float64)

    floors_rel = np.array(
        [
            (scenario.pair_half_spread_floor_bps.get(ccy, 0.0) if scenario.pair_half_spread_floor_bps else 0.0) * 1e-4
            for ccy in panel.currencies
        ],
        dtype=np.float64,
    )
    ccy_day_basis = np.array([DAY_COUNT_BASIS.get(ccy, 365.0) for ccy in panel.currencies], dtype=np.float64)
    xccy_vec = np.array(
        [XCCY_BASIS_PCT_PA.get(ccy, 0.0) if scenario.apply_xccy_basis else 0.0 for ccy in panel.currencies],
        dtype=np.float64,
    )
    addon_rel = scenario.spread_addon_bps * 1e-4
    broker_swap_pa_rel = (scenario.broker_swap_spread_bps_pa + extra_annual_drag_bps) * 1e-4

    spot_mat = micro.delayed_11ny_spot_simple_ret if scenario.use_delayed_11ny_fill else panel.spot_simple_ret
    base_half_sp = micro.delayed_11ny_half_spread_rel if scenario.use_delayed_11ny_fill else micro.worst_10_11_half_spread_rel

    prev_w = np.zeros(n_ccy, dtype=np.float64)
    equity = 1.0
    peak = 1.0
    maxdd = 0.0

    for j in range(n_steps):
        t = start + j
        sp_step = 0.0
        ca_step = 0.0
        tc_step = 0.0
        to_step = 0.0
        exp_step = 0.0

        r_usd_t = micro.usd_rate_pct[t] / 100.0

        for c in range(n_ccy):
            w_c = float(weights[j, c])
            aw = abs(w_c)
            dw = abs(w_c - prev_w[c])
            to_step += dw
            exp_step += aw

            # 1. Ausfuehrungskosten auf Positionsaenderung |dw|
            eff_half_sp = max(scenario.spread_multiplier * base_half_sp[t, c] + addon_rel, floors_rel[c])
            slip_rel = scenario.intrabar_range_slippage_frac * micro.exec_10_11_range_rel[t, c]
            unit_exec_cost = (eff_half_sp + scenario.commission_per_side + slip_rel) * extra_exec_cost_mult
            tc_step += dw * unit_exec_cost

            # 2. Spot-Beitrag
            sp_step += w_c * spot_mat[t, c]

            # 3. Broker-realistische Uebernacht-Finanzierung (T+2 Mi 3x / T+1 USDCAD Do 3x + ACT/360 vs 365 + Asymmetrie)
            if aw > 1e-12:
                nights = micro.spot_rollover_nights[t, c]
                r_ccy_t = (micro.ccy_rate_pct[t, c] + xccy_vec[c]) / 100.0
                # Long Nicht-USD/USD erhaelt r_ccy (auf ccy_day_basis) und zahlt r_usd (ACT/360); Short umgekehrt
                sgn = 1.0 if w_c > 0.0 else -1.0
                raw_leg_rate_per_night = sgn * ((r_ccy_t / ccy_day_basis[c]) - (r_usd_t / 360.0))
                if raw_leg_rate_per_night >= 0.0:
                    adj_rate_per_night = raw_leg_rate_per_night * (1.0 - scenario.pos_carry_haircut_frac)
                else:
                    adj_rate_per_night = raw_leg_rate_per_night * (1.0 + scenario.neg_carry_surcharge_frac)

                net_swap_per_unit = nights * (adj_rate_per_night - (broker_swap_pa_rel / 365.0))
                ca_step += aw * net_swap_per_unit

            prev_w[c] = w_c

        if liquidate_at_end and (j == n_steps - 1):
            t_exit = min(base_half_sp.shape[0] - 1, t + 1)
            for c in range(n_ccy):
                aw = abs(prev_w[c])
                if aw > 0.0:
                    to_step += aw
                    exit_half_sp = (
                        terminal_exit_half_spread_rel[c]
                        if terminal_exit_half_spread_rel is not None
                        else base_half_sp[t_exit, c]
                    )
                    exit_range = (
                        terminal_exit_range_rel[c]
                        if terminal_exit_range_rel is not None
                        else micro.exec_10_11_range_rel[t_exit, c]
                    )
                    eff_half_sp = max(scenario.spread_multiplier * exit_half_sp + addon_rel, floors_rel[c])
                    slip_rel = scenario.intrabar_range_slippage_frac * exit_range
                    tc_step += aw * (eff_half_sp + scenario.commission_per_side + slip_rel) * extra_exec_cost_mult

        gr = sp_step + ca_step
        nr = gr - tc_step
        spot_contrib[j] = sp_step
        carry_contrib[j] = ca_step
        gross_ret[j] = gr
        cost_vec[j] = tc_step
        net_ret[j] = nr
        turnover_l1[j] = to_step
        gross_exposure[j] = exp_step

        equity *= max(1e-12, 1.0 + nr)
        if equity > peak:
            peak = equity
        dd = 1.0 - (equity / peak)
        if dd > maxdd:
            maxdd = dd

    return {
        "net_ret": net_ret,
        "gross_ret": gross_ret,
        "spot_contrib": spot_contrib,
        "carry_contrib": carry_contrib,
        "cost_vec": cost_vec,
        "turnover_l1": turnover_l1,
        "gross_exposure": gross_exposure,
        "total_return": float(equity - 1.0),
        "maxdd": float(maxdd),
    }


def summarize_fold_evaluations(
    panel: Daily10NYPanel,
    folds: list[S32Fold],
    fold_evals: list[dict[str, object]],
    k_project: int,
) -> dict[str, object]:
    dates_cat = np.concatenate([panel.dates[f.test_start : f.test_end] for f in folds])
    net_cat = np.concatenate([ev["net_ret"] for ev in fold_evals])
    gross_cat = np.concatenate([ev["gross_ret"] for ev in fold_evals])
    spot_cat = np.concatenate([ev["spot_contrib"] for ev in fold_evals])
    carry_cat = np.concatenate([ev["carry_contrib"] for ev in fold_evals])
    cost_cat = np.concatenate([ev["cost_vec"] for ev in fold_evals])
    to_cat = np.concatenate([ev["turnover_l1"] for ev in fold_evals])
    exp_cat = np.concatenate([ev["gross_exposure"] for ev in fold_evals])

    wk_net = aggregate_to_iso_weeks(dates_cat, net_cat).to_numpy()
    wk_gross = aggregate_to_iso_weeks(dates_cat, gross_cat).to_numpy()
    n_wks = len(wk_net)
    sd_wk = float(np.std(wk_net, ddof=1)) if n_wks > 1 else 0.0
    sr_wk = float((wk_net.mean() / sd_wk) * math.sqrt(52.0)) if sd_wk > 1e-12 else 0.0
    t_wk = float(wk_net.mean() / (sd_wk / math.sqrt(n_wks))) if sd_wk > 1e-12 else 0.0
    p_1s = float(1.0 - student_t.cdf(t_wk, df=max(1, n_wks - 1)))
    ci_lo, ci_hi = moving_block_bootstrap_ci(wk_net * 1e4)
    _, dsr_proj = compute_weekly_dsr(t_wk, k_project, wk_net)

    eq = np.cumprod(np.maximum(1e-12, 1.0 + net_cat))
    peaks = np.maximum.accumulate(np.r_[1.0, eq])[1:]
    maxdd = float(np.max(1.0 - eq / peaks)) if len(eq) else 0.0
    tot_ret = float(eq[-1] - 1.0) if len(eq) else 0.0

    fold_wk_bps = []
    for f, ev in zip(folds, fold_evals):
        fw = aggregate_to_iso_weeks(panel.dates[f.test_start : f.test_end], ev["net_ret"])
        fold_wk_bps.append(float(fw.mean() * 1e4) if len(fw) else 0.0)
    f_arr = np.asarray(fold_wk_bps, dtype=np.float64)

    return {
        "oos_days": int(len(net_cat)),
        "oos_weeks": int(n_wks),
        "mean_gross_exposure": float(np.mean(exp_cat)),
        "mean_daily_l1_turnover": float(np.mean(to_cat)),
        "spot_bps_week_sum_norm": float(spot_cat.sum() / max(1, n_wks) * 1e4),
        "carry_bps_week_sum_norm": float(carry_cat.sum() / max(1, n_wks) * 1e4),
        "exec_cost_bps_week_sum_norm": float(cost_cat.sum() / max(1, n_wks) * 1e4),
        "mean_gross_bps_week": float(wk_gross.mean() * 1e4),
        "mean_net_bps_week": float(wk_net.mean() * 1e4),
        "ci95_block_boot_bps_week": [ci_lo, ci_hi],
        "weekly_sharpe": sr_wk,
        "t_week_net": t_wk,
        "p_value_one_sided": p_1s,
        "dsr_project": dsr_proj,
        "profitable_folds": int(np.sum(f_arr > 0.0)),
        "total_folds": int(len(f_arr)),
        "median_fold_bps_week": float(np.median(f_arr)),
        "worst_fold_bps_week": float(np.min(f_arr)),
        "total_return_pct": float(tot_ret * 100.0),
        "max_drawdown_pct": float(maxdd * 100.0),
        "fold_bps_week_by_name": {f.name: float(v) for f, v in zip(folds, f_arr)},
    }
