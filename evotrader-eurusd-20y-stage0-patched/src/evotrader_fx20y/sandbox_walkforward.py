from __future__ import annotations

import numpy as np
import pandas as pd

from evotrader_fx20y.cma_models import (
    SimpleSepCMAES,
    allowed_mask_for_archetype,
    average_seed_committees,
    cma_candidate_fitness,
    decode_cma_genome,
    fit_ridge_session_baseline,
    weekly_cluster_stats,
)
from evotrader_fx20y.engine_h4atr import (
    E0_H4_TRAIL,
    H4BarrierProfile,
    label_hypothetical_trade,
    simulate_eurusd_h4atr,
)
from evotrader_fx20y.pipeline_20y import EURUSD20YStore
from evotrader_fx20y.sandbox_cutoff import SANDBOX_MAX_CUTOFF_UTC


def build_sandbox_folds(
    n_bars: int,
    warmup: int = 300,
    train_bars: int = 12_000,   # ~2 Jahre H1
    purge_bars: int = 120,      # > MaxHold = 96h
    val_bars: int = 2_500,      # ~5 Monate
    test_bars: int = 2_500,     # ~5 Monate
    step_bars: int = 2_500,
) -> list[tuple[int, int, int, int, int, int, int]]:
    out = []
    fid = 0
    while True:
        a = warmup + fid * step_bars
        b = a + train_bars
        vs = b + purge_bars
        ve = vs + val_bars
        te = ve + purge_bars
        tx = te + test_bars
        if tx > n_bars:
            break
        out.append((fid, a, b, vs, ve, te, tx))
        fid += 1
    return out


def paired_random_side_returns(
    store: EURUSD20YStore,
    profile: H4BarrierProfile,
    signal_ids: np.ndarray,
    end_bar: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Expected gross and net bps of a coin-flip side at each entry: the mean of long and short.

    Averaging both sides gives the exact expectation, so no draw noise blurs the comparison.
    """
    outcomes = np.empty((len(signal_ids), 2, 2), dtype=np.float64)
    for i, signal_id in enumerate(signal_ids):
        for k, side in enumerate((-1, 1)):
            _, _, gross_bps, net_bps = label_hypothetical_trade(
                int(signal_id), side, store.o, store.h, store.l, store.c,
                store.h4_atr14, store.h4_vol_ratio, store.spread_side,
                store.calendar.friday_exit_mask, store.calendar.swap_mult_bar,
                end_bar, sl_mult=profile.sl_h4_atr, tp_mult=profile.tp_h4_atr,
                use_trailing=profile.use_trailing,
                trail_start_mult=profile.trail_start_h4_atr,
                trail_dist_mult=profile.trail_dist_h4_atr,
                max_hold_bars=profile.max_hold_bars,
            )
            outcomes[i, k] = gross_bps, net_bps
    mean = outcomes.mean(axis=1)
    return mean[:, 0], mean[:, 1]


def run_sandbox_archetype_comparison(
    store: EURUSD20YStore,
    profile: H4BarrierProfile = E0_H4_TRAIL,
    pop_size: int = 32,
    n_generations: int = 18,
    n_seeds: int = 3,
    train_bars: int = 12_000,
    val_bars: int = 2_500,
    test_bars: int = 2_500,
) -> pd.DataFrame:
    """
    Vergleicht ausschliesslich innerhalb der Sandbox (`2007-2013`) die 3 Struktur-Archetypen
    (`LONDON_EXPANSION`, `POST_LONDON_REVERSION`, `TWO_REGIME_GATE`) jeweils als CMA-ES-Komitee
    und als geschlossene Ridge-Referenz.
    """
    ts_utc = pd.to_datetime(store.timestamps, unit="s", utc=True)
    if ts_utc.max() >= SANDBOX_MAX_CUTOFF_UTC:
        raise RuntimeError("Sicherheits-Abbruch: Daten >= 2014-01-01 sind in Stufe 0 gesperrt!")

    folds = build_sandbox_folds(
        len(store.c),
        train_bars=train_bars,
        val_bars=val_bars,
        test_bars=test_bars,
        step_bars=test_bars,
    )
    if not folds:
        raise ValueError("Sandbox-Zeitraum zu kurz fuer die gewaehlten Fold-Laengen.")

    archetypes = [
        ("LONDON_EXPANSION", False, 35),
        ("POST_LONDON_REVERSION", False, 25),
        ("TWO_REGIME_GATE", True, 55),
    ]

    summary_rows = []
    for arch_name, is_two_reg, min_tr_train in archetypes:
        allow_mask = allowed_mask_for_archetype(arch_name)
        dim = 21 if is_two_reg else 11

        for model_kind in ("RIDGE_REF", "SEP_CMA"):
            all_net_bps = []
            all_gross_bps = []
            all_exit_ids = []
            bar_chunks = []
            fold_returns_pct = []
            random_net_evs = []
            random_gross_evs = []
            pos_folds = 0

            for fid, a, b, vs, ve, te, tx in folds:
                if model_kind == "RIDGE_REF":
                    comm = fit_ridge_session_baseline(
                        store, allow_mask, a, b, vs, vs, ve, profile=profile
                    )
                else:
                    seed_best = []
                    for s_i in range(n_seeds):
                        seed = 18400 + fid * 307 + s_i * 53
                        opt = SimpleSepCMAES(dim=dim, pop_size=pop_size, sigma0=0.45, seed=seed)
                        best_ckpt = None
                        for gen in range(1, n_generations + 1):
                            pop = opt.ask()
                            fits = np.array([
                                cma_candidate_fitness(
                                    pop[i], store, allow_mask, is_two_reg, a, b,
                                    min_trades=min_tr_train, profile=profile,
                                )
                                for i in range(pop_size)
                            ], dtype=np.float64)
                            opt.tell(fits)
                            if gen in (5, 10, 14, n_generations):
                                cand = opt.mean.copy()
                                w_e, w_r, th_e, th_r, gv, gs, ga = decode_cma_genome(cand, is_two_reg)
                                v_out = simulate_eurusd_h4atr(
                                    store.features, store.o, store.h, store.l, store.c,
                                    store.h4_atr14, store.h4_vol_ratio, store.spread_side,
                                    store.real, store.tradable, store.calendar.session_id,
                                    store.calendar.friday_exit_mask, store.calendar.swap_mult_bar,
                                    allow_mask, w_e, w_r, th_e, th_r, gv, gs, ga, vs, ve,
                                    sl_mult=profile.sl_h4_atr, tp_mult=profile.tp_h4_atr,
                                    use_trailing=profile.use_trailing,
                                    trail_start_mult=profile.trail_start_h4_atr,
                                    trail_dist_mult=profile.trail_dist_h4_atr,
                                    max_hold_bars=profile.max_hold_bars, record=True,
                                )
                                _, v_tc, _, _ = weekly_cluster_stats(
                                    v_out[1], v_out[5], store.calendar.fx_week_id, vs, ve
                                )
                                v_score = v_tc if int(v_out[7]) >= 6 else v_tc - 5.0
                                if best_ckpt is None or v_score > best_ckpt[0]:
                                    best_ckpt = (v_score, cand)
                        assert best_ckpt is not None
                        seed_best.append(best_ckpt[1])
                    comm = average_seed_committees(seed_best, is_two_reg)

                t_out = simulate_eurusd_h4atr(
                    store.features, store.o, store.h, store.l, store.c,
                    store.h4_atr14, store.h4_vol_ratio, store.spread_side,
                    store.real, store.tradable, store.calendar.session_id,
                    store.calendar.friday_exit_mask, store.calendar.swap_mult_bar,
                    allow_mask, comm.w_exp, comm.w_rev, comm.theta_exp, comm.theta_rev,
                    comm.gamma_vol, comm.gamma_squeeze, comm.gamma_adx_rev, te, tx,
                    sl_mult=profile.sl_h4_atr, tp_mult=profile.tp_h4_atr,
                    use_trailing=profile.use_trailing,
                    trail_start_mult=profile.trail_start_h4_atr,
                    trail_dist_mult=profile.trail_dist_h4_atr,
                    max_hold_bars=profile.max_hold_bars, record=True,
                )
                bar_chunks.append(t_out[0])
                fold_returns_pct.append(float((np.prod(np.maximum(1e-12, 1.0 + t_out[0])) - 1.0) * 100.0))
                if t_out[7] > 0:
                    all_net_bps.append(t_out[1])
                    all_gross_bps.append(t_out[2])
                    all_exit_ids.append(t_out[5])
                    rand_gross, rand_net = paired_random_side_returns(
                        store, profile, np.asarray(t_out[4], dtype=np.int64) - 1, tx
                    )
                    random_gross_evs.extend(rand_gross)
                    random_net_evs.extend(rand_net)
                if float(t_out[8]) > 0.0:
                    pos_folds += 1

            chained_bars = np.concatenate(bar_chunks)
            eq = np.cumprod(np.maximum(1e-12, 1.0 + chained_bars))
            peaks = np.maximum.accumulate(np.r_[1.0, eq])[1:]
            maxdd_pct = float(np.max(1.0 - eq / peaks) * 100.0) if len(eq) else 0.0
            tot_ret_pct = float((eq[-1] - 1.0) * 100.0) if len(eq) else 0.0

            if all_net_bps:
                nb_cat = np.concatenate(all_net_bps)
                gb_cat = np.concatenate(all_gross_bps)
                ex_cat = np.concatenate(all_exit_ids)
                net_ev, t_cl, _, _ = weekly_cluster_stats(
                    nb_cat, ex_cat, store.calendar.fx_week_id, folds[0][5], folds[-1][6]
                )
                gross_ev = float(np.mean(gb_cat))
                n_tr = len(nb_cat)
            else:
                net_ev, gross_ev, t_cl, n_tr = 0.0, 0.0, 0.0, 0

            summary_rows.append({
                "barrier_profile": profile.name,
                "archetype": arch_name,
                "model": model_kind,
                "sandbox_folds": len(folds),
                "positive_folds": pos_folds,
                "trades": n_tr,
                "gross_ev_bps": gross_ev,
                "net_ev_bps": net_ev,
                "paired_random_gross_ev_bps": float(np.mean(random_gross_evs)) if random_gross_evs else 0.0,
                "paired_random_net_ev_bps": float(np.mean(random_net_evs)) if random_net_evs else 0.0,
                "excess_net_ev_bps": net_ev - (float(np.mean(random_net_evs)) if random_net_evs else 0.0),
                "t_cluster_sandbox": t_cl,
                "fold_returns_pct": fold_returns_pct,
                "total_return_pct": tot_ret_pct,
                "chained_maxdd_pct": maxdd_pct,
                "promote_to_T184_candidate": bool(net_ev >= 1.0 and t_cl >= 1.8 and n_tr >= len(folds) * 8),
            })

    return pd.DataFrame(summary_rows)
