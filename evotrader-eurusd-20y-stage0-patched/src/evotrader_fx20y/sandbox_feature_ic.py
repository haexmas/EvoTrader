from __future__ import annotations

import math
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from evotrader_fx20y.engine_h4atr import (
    E0_H4_TRAIL,
    H4BarrierProfile,
    label_hypothetical_trade,
)
from evotrader_fx20y.pipeline_20y import DIR_FEATURE_NAMES, EURUSD20YStore
from evotrader_fx20y.sandbox_cutoff import SANDBOX_MAX_CUTOFF_UTC
from evotrader_fx20y.tz_sessions import SESSION_LABELS


def compute_feature_session_ic_matrix(
    store: EURUSD20YStore,
    profile: H4BarrierProfile = E0_H4_TRAIL,
    sample_stride: int = 3,
) -> pd.DataFrame:
    """
    Misst auf der Sandbox (`<= 2013-12-31`) fuer alle 8 Richtungs-Features getrennt nach den
    4 DST-exakten Lokalzeit-Sessions:
    - Rangkorrelation (Spearman IC) zur Brutto- und Netto-R-Differenz (`Long - Short`),
    - wochengeclusterte t-Statistik des linearen Feature-Payoffs,
    - Vorzeichen-Stabilitaet ueber die einzelnen Kalenderjahre (z. B. 6/7 Jahre gleiches Vorzeichen).
    """
    ts_utc = pd.to_datetime(store.timestamps, unit="s", utc=True)
    if ts_utc.max() >= SANDBOX_MAX_CUTOFF_UTC:
        raise RuntimeError("Sicherheits-Abbruch: Daten >= 2014-01-01 in der Stufe-0-Sandbox entdeckt!")

    years = ts_utc.year.to_numpy()
    n = len(store.c)
    lim = n - profile.max_hold_bars - 1

    rows = []
    for sid in (1, 2, 3, 4):
        idx_candidates = [
            t for t in range(250, max(250, lim))
            if store.tradable[t] and int(store.calendar.session_id[t]) == sid
        ][:: max(1, sample_stride)]

        if len(idx_candidates) < 40:
            continue

        idx_arr = np.asarray(idx_candidates, dtype=np.int64)
        gross_diff = np.empty(len(idx_arr), dtype=np.float64)
        net_diff = np.empty(len(idx_arr), dtype=np.float64)
        long_net_bps = np.empty(len(idx_arr), dtype=np.float64)
        short_net_bps = np.empty(len(idx_arr), dtype=np.float64)

        for k, t in enumerate(idx_arr):
            gr_l, nr_l, _, nb_l = label_hypothetical_trade(
                int(t), 1, store.o, store.h, store.l, store.c, store.h4_atr14, store.h4_vol_ratio,
                store.spread_side, store.calendar.friday_exit_mask, store.calendar.swap_mult_bar,
                n, sl_mult=profile.sl_h4_atr, tp_mult=profile.tp_h4_atr,
                use_trailing=profile.use_trailing, trail_start_mult=profile.trail_start_h4_atr,
                trail_dist_mult=profile.trail_dist_h4_atr, max_hold_bars=profile.max_hold_bars,
            )
            gr_s, nr_s, _, nb_s = label_hypothetical_trade(
                int(t), -1, store.o, store.h, store.l, store.c, store.h4_atr14, store.h4_vol_ratio,
                store.spread_side, store.calendar.friday_exit_mask, store.calendar.swap_mult_bar,
                n, sl_mult=profile.sl_h4_atr, tp_mult=profile.tp_h4_atr,
                use_trailing=profile.use_trailing, trail_start_mult=profile.trail_start_h4_atr,
                trail_dist_mult=profile.trail_dist_h4_atr, max_hold_bars=profile.max_hold_bars,
            )
            gross_diff[k] = gr_l - gr_s
            net_diff[k] = nr_l - nr_s
            long_net_bps[k] = nb_l
            short_net_bps[k] = nb_s

        wks = store.calendar.fx_week_id[idx_arr]
        uniq_wks = np.unique(wks)

        for f_idx, f_name in enumerate(DIR_FEATURE_NAMES):
            f_vals = store.features[idx_arr, f_idx]
            ic_gross = float(spearmanr(f_vals, gross_diff).statistic)
            ic_net = float(spearmanr(f_vals, net_diff).statistic)

            # Wenn wir dem Vorzeichen von `ic_gross` folgen (Top-Terzil |f_vals| >= 0.30):
            direction = 1.0 if ic_gross >= 0.0 else -1.0
            active_m = np.abs(f_vals) >= 0.25
            signed_sig = direction * f_vals[active_m]
            realized_bps = np.where(signed_sig >= 0.0, long_net_bps[active_m], short_net_bps[active_m])
            active_wks = wks[active_m]

            if len(realized_bps) >= 20 and len( np.unique(active_wks) ) > 2:
                # Wochengeclusterte t-Statistik
                wk_map = {int(w): i for i, w in enumerate(uniq_wks)}
                B = len(uniq_wks)
                G = np.zeros(B, dtype=np.float64)
                K = np.zeros(B, dtype=np.float64)
                for w_val, bps_val in zip(active_wks, realized_bps):
                    wi = wk_map[int(w_val)]
                    G[wi] += float(bps_val)
                    K[wi] += 1.0
                ntot = max(1.0, float(K.sum()))
                ev_net_bps = float(G.sum() / ntot)
                se = math.sqrt((B / (B - 1.0)) * float(np.sum((G - ev_net_bps * K) ** 2))) / ntot
                t_cl = ev_net_bps / se if se > 0.0 else 0.0
            else:
                ev_net_bps = 0.0
                t_cl = 0.0

            # Jahresweise Vorzeichen-Konsistenz des Brutto-IC
            yr_signs = []
            for yr in sorted(np.unique(years[idx_arr])):
                ym = years[idx_arr] == yr
                if ym.sum() >= 15 and np.std(f_vals[ym]) > 1e-9:
                    r_yr = float(spearmanr(f_vals[ym], gross_diff[ym]).statistic)
                    if np.isfinite(r_yr) and abs(r_yr) > 1e-9:
                        yr_signs.append(1 if r_yr > 0 else -1)

            dominant_sign = 1 if ic_gross >= 0 else -1
            same_sign_years = sum(1 for s in yr_signs if s == dominant_sign)

            rows.append({
                "barrier_profile": profile.name,
                "session_id": sid,
                "session_name": SESSION_LABELS[sid],
                "feature": f_name,
                "samples": len(idx_arr),
                "ic_gross_spearman": ic_gross,
                "ic_net_spearman": ic_net,
                "preferred_mode": "MOMENTUM (+)" if ic_gross >= 0 else "REVERSION (-)",
                "top_signal_trades": int(active_m.sum()),
                "top_signal_net_ev_bps": ev_net_bps,
                "top_signal_t_cluster": t_cl,
                "years_consistent": same_sign_years,
                "years_total": len(yr_signs),
            })

    return pd.DataFrame(rows)
