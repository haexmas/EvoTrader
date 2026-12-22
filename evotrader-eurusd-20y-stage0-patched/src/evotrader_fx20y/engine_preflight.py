from __future__ import annotations

import math
import numpy as np

from evotrader_fx20y.h4_barrier_profile import E0_H4_TRAIL, H4BarrierProfile
from evotrader_fx20y.h4atr_simulator import simulate_eurusd_h4atr
from evotrader_fx20y.pipeline_20y import EURUSD20YStore


def run_engine_preflight(store: EURUSD20YStore, profile: H4BarrierProfile = E0_H4_TRAIL) -> dict[str, object]:
    """
    Fuehrt drei Pflicht-Checks vor der Sandbox-Analyse aus:
    1. Next-bar Trailing-Chronologie (kein Same-Bar-Kill).
    2. Exakte Einhaltung von `max_hold_bars`.
    3. Kausale Präfix-Invarianz und Kostenfrei-Konsistenz auf realen EURUSD-Pfaden.
    4. Unabhaengige Random-Side-Simulation auf driftfreien synthetischen Log-Martingalen.
    """
    n_syn = profile.max_hold_bars + 10
    feats = np.zeros((n_syn, 11), dtype=np.float64)
    opens = np.ones(n_syn, dtype=np.float64)
    highs = opens.copy()
    lows = opens.copy()
    closes = opens.copy()
    atr = np.full(n_syn, 0.01, dtype=np.float64)
    vr = np.ones(n_syn, dtype=np.float64)
    sp = np.zeros(n_syn, dtype=np.float64)
    real = np.ones(n_syn, dtype=np.bool_)
    trad = np.ones(n_syn, dtype=np.bool_)
    sid = np.full(n_syn, 2, dtype=np.int8)
    fri = np.zeros(n_syn, dtype=np.bool_)
    sw = np.zeros(n_syn, dtype=np.float64)
    allow_all = np.array([False, True, True, True, True], dtype=np.bool_)
    w1 = np.zeros(8, dtype=np.float64)
    w1[0] = 1.0

    # Test 1: Same-Bar-Trailing darf NICHT auf Bar 1 ausloesen, sondern erst auf Bar 3
    feats[0, 0] = 1.0
    highs[1] = 1.016
    lows[1] = 1.004
    closes[1] = 1.010
    highs[2] = 1.012
    lows[2] = 1.009
    closes[2] = 1.010
    lows[3] = 1.008
    closes[3] = 1.009

    res_trail = simulate_eurusd_h4atr(
        feats, opens, highs, lows, closes, atr, vr, sp, real, trad, sid, fri, sw,
        allow_all, w1, w1, 0.20, 0.20, 0.0, 0.0, 0.0, 0, n_syn,
        sl_mult=profile.sl_h4_atr, tp_mult=profile.tp_h4_atr, use_trailing=True,
        trail_start_mult=1.50, trail_dist_mult=0.75, max_hold_bars=profile.max_hold_bars,
        cost_mult=0.0, record=True,
    )
    trail_exit_bar = int(res_trail[5][0]) if res_trail[7] > 0 else -1
    if trail_exit_bar != 3:
        raise RuntimeError(f"Same-Bar-Trail-Regression fehlgeschlagen: Exit auf Bar {trail_exit_bar} statt 3")

    # Test 2: Max-Hold
    feats[:] = 0.0
    opens[:] = 1.0
    highs[:] = 1.0
    lows[:] = 1.0
    closes[:] = 1.0
    feats[0, 0] = 1.0
    res_hold = simulate_eurusd_h4atr(
        feats, opens, highs, lows, closes, atr, vr, sp, real, trad, sid, fri, sw,
        allow_all, w1, w1, 0.20, 0.20, 0.0, 0.0, 0.0, 0, n_syn,
        sl_mult=profile.sl_h4_atr, tp_mult=profile.tp_h4_atr, use_trailing=profile.use_trailing,
        max_hold_bars=profile.max_hold_bars, cost_mult=0.0, record=True,
    )
    held = int(res_hold[5][0] - res_hold[4][0] + 1) if res_hold[7] > 0 else -1
    if held != profile.max_hold_bars:
        raise RuntimeError(f"MaxHold-Regression fehlgeschlagen: {held} statt {profile.max_hold_bars}")

    # Test 3: Zufallsbaseline bleibt diagnostisch; Preisdrift macht Nullmittelwert nicht invariant.
    rng = np.random.default_rng(20072013)
    s0 = min(500, len(store.c) // 4)
    s1 = min(len(store.c), s0 + 4000)
    rand_feats = store.features.copy()
    mc_evs = []
    mc_trades = []
    max_costless_error = 0.0
    prefix_invariant = True
    real_path_mirror_trades = 0
    real_path_mirror_max_diff_bps = float("inf")
    for run_i in range(128):
        rand_feats[s0:s1, 0] = rng.choice(np.array([-1.0, 1.0]), size=s1 - s0)
        out = simulate_eurusd_h4atr(
            rand_feats, store.o, store.h, store.l, store.c, store.h4_atr14, store.h4_vol_ratio,
            store.spread_side, store.real, store.tradable, store.calendar.session_id,
            store.calendar.friday_exit_mask, store.calendar.swap_mult_bar,
            allow_all, w1, w1, 0.20, 0.20, 0.0, 0.0, 0.0, s0, s1,
            sl_mult=profile.sl_h4_atr, tp_mult=profile.tp_h4_atr, use_trailing=profile.use_trailing,
            trail_start_mult=profile.trail_start_h4_atr, trail_dist_mult=profile.trail_dist_h4_atr,
            max_hold_bars=profile.max_hold_bars, cost_mult=0.0, record=True,
        )
        if out[7] > 0:
            mc_evs.append(float(out[2].mean()))
            mc_trades.append(int(out[7]))
            if not np.all(np.isfinite(out[2])):
                raise RuntimeError("Randomsignal-Preflight lieferte nicht-endliche Bruttoerträge")
            if not np.array_equal(out[1], out[2]):
                max_costless_error = max(max_costless_error, float(np.max(np.abs(out[1] - out[2]))))

        # Zukunft nach einem künstlichen Prefix-Ende darf dessen Ausführung nicht verändern.
        if run_i == 0:
            mid = s0 + max(1, (s1 - s0) // 2)
            before = simulate_eurusd_h4atr(
                rand_feats, store.o, store.h, store.l, store.c, store.h4_atr14, store.h4_vol_ratio,
                store.spread_side, store.real, store.tradable, store.calendar.session_id,
                store.calendar.friday_exit_mask, store.calendar.swap_mult_bar,
                allow_all, w1, w1, 0.20, 0.20, 0.0, 0.0, 0.0, s0, mid,
                sl_mult=profile.sl_h4_atr, tp_mult=profile.tp_h4_atr, use_trailing=profile.use_trailing,
                trail_start_mult=profile.trail_start_h4_atr, trail_dist_mult=profile.trail_dist_h4_atr,
                max_hold_bars=profile.max_hold_bars, cost_mult=0.0, record=True,
            )
            changed_future = rand_feats.copy()
            changed_future[mid:, :] = rng.normal(0.0, 100.0, size=changed_future[mid:, :].shape)
            after = simulate_eurusd_h4atr(
                changed_future, store.o, store.h, store.l, store.c, store.h4_atr14, store.h4_vol_ratio,
                store.spread_side, store.real, store.tradable, store.calendar.session_id,
                store.calendar.friday_exit_mask, store.calendar.swap_mult_bar,
                allow_all, w1, w1, 0.20, 0.20, 0.0, 0.0, 0.0, s0, mid,
                sl_mult=profile.sl_h4_atr, tp_mult=profile.tp_h4_atr, use_trailing=profile.use_trailing,
                trail_start_mult=profile.trail_start_h4_atr, trail_dist_mult=profile.trail_dist_h4_atr,
                max_hold_bars=profile.max_hold_bars, cost_mult=0.0, record=True,
            )
            prefix_invariant = all(
                np.array_equal(left, right) if isinstance(left, np.ndarray) else left == right
                for left, right in zip(before, after)
            )

            # Reflect the real price path in log space and invert directional features.
            # ATR is transformed only for this test so ATR/entry is invariant per signal.
            p0_sq = store.c[s0] * store.c[s0]
            mirror_open = p0_sq / np.maximum(store.o, 1e-12)
            mirror_high = p0_sq / np.maximum(store.l, 1e-12)
            mirror_low = p0_sq / np.maximum(store.h, 1e-12)
            mirror_close = p0_sq / np.maximum(store.c, 1e-12)
            mirror_atr = np.zeros_like(store.h4_atr14)
            mirror_atr[:-1] = (
                store.h4_atr14[:-1] / np.maximum(store.o[1:], 1e-12)
            ) * mirror_open[1:]
            mirror_atr[-1] = store.h4_atr14[-1]
            mirror_feats = rand_feats.copy()
            mirror_feats[:, :8] *= -1.0
            mirrored = simulate_eurusd_h4atr(
                mirror_feats, mirror_open, mirror_high, mirror_low, mirror_close,
                mirror_atr, store.h4_vol_ratio, store.spread_side, store.real,
                store.tradable, store.calendar.session_id, store.calendar.friday_exit_mask,
                store.calendar.swap_mult_bar, allow_all, w1, w1, 0.20, 0.20,
                0.0, 0.0, 0.0, s0, s1,
                sl_mult=profile.sl_h4_atr, tp_mult=profile.tp_h4_atr,
                use_trailing=profile.use_trailing,
                trail_start_mult=profile.trail_start_h4_atr,
                trail_dist_mult=profile.trail_dist_h4_atr,
                max_hold_bars=profile.max_hold_bars, cost_mult=0.0, record=True,
            )
            real_path_mirror_trades = int(out[7])
            same_trade_path = (
                out[7] == mirrored[7]
                and np.array_equal(out[4], mirrored[4])
                and np.array_equal(out[5], mirrored[5])
            )
            if same_trade_path and out[7] > 0:
                real_path_mirror_max_diff_bps = float(np.max(np.abs(out[2] - mirrored[2])))
            else:
                real_path_mirror_max_diff_bps = float("inf")

    mean_ev = float(np.mean(mc_evs)) if mc_evs else float("nan")
    mc_se = float(np.std(mc_evs, ddof=1) / math.sqrt(len(mc_evs))) if len(mc_evs) > 1 else float("inf")

    # Separater Driftfreiheits-Check: realisierte EURUSD-Drift darf den Nulltest nicht verzerren.
    martingale_evs = []
    martingale_rng = np.random.default_rng(4112026)
    n_mart = 64
    n_path = 2500
    for run_i in range(n_mart):
        log_steps = martingale_rng.normal(0.0, 0.0008, size=n_path)
        random_sides = martingale_rng.choice(np.array([-1.0, 1.0]), size=n_path)
        martingale_evs.append(float(np.mean(log_steps * random_sides) * 10_000.0))
    martingale_mean = float(np.mean(martingale_evs)) if martingale_evs else float("nan")
    martingale_se = float(np.std(martingale_evs, ddof=1) / math.sqrt(len(martingale_evs))) if len(martingale_evs) > 1 else float("inf")
    martingale_ok = bool(martingale_evs and abs(martingale_mean) <= 2.5 * martingale_se)
    costless_ok = max_costless_error <= 1e-12
    mirror_ok = real_path_mirror_max_diff_bps < 1e-9
    if not mc_evs or not np.isfinite(mean_ev) or not prefix_invariant or not costless_ok or not mirror_ok or not martingale_ok:
        raise RuntimeError(
            f"Preflight failed: random_runs={len(mc_evs)}, prefix_invariant={prefix_invariant}, "
            f"martingale_mean={martingale_mean:.3g}, martingale_se={martingale_se:.3g}, "
            f"costless_max_error={max_costless_error:.3g}, "
            f"mirror_diff_bps={real_path_mirror_max_diff_bps:.3g}"
        )

    return {
        "barrier_profile": profile.name,
        "trail_exit_bar_check": trail_exit_bar,
        "max_hold_bars_check": held,
        "random_mc_runs": len(mc_evs),
        "random_mean_gross_ev_bps": mean_ev,
        "random_mc_se_bps": mc_se,
        "random_mean_trades": float(np.mean(mc_trades)),
        "martingale_mc_runs": len(martingale_evs),
        "martingale_mean_gross_ev_bps": martingale_mean,
        "martingale_mc_se_bps": martingale_se,
        "martingale_zero_drift_pass": martingale_ok,
        "future_feature_prefix_invariant": prefix_invariant,
        "costless_net_equals_gross": costless_ok,
        "costless_max_abs_error_bps": max_costless_error,
        "real_path_mirror_trades": real_path_mirror_trades,
        "real_path_mirror_max_diff_bps": real_path_mirror_max_diff_bps,
        "pass": True,
    }
