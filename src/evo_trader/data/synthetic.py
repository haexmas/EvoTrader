from __future__ import annotations

import math
import numpy as np

from evo_trader.data.loader import OHLCVDataset


def generate_synthetic_forex_ohlcv(
    n_bars: int = 18_000,
    seed: int = 42,
    start_price: float = 1.0850,
    bar_seconds: int = 3_600,
    symbol: str = "EURUSD_SYNTH",
) -> OHLCVDataset:
    """
    Erzeugt einen 24/5-Forex-Benchmark-Datensatz (Sonntag 22:00 UTC bis Freitag 21:00 UTC)
    mit realistischer FX-Volatilitaet (~8-18 Pips ATR auf H1), Session-Saisonalitaet
    (ruhige Asien-Range, London/NY-Impulse, Rollover-Spread-Ausweitung) und Sonntags-Gaps.
    """
    rng = np.random.default_rng(seed)

    timestamps = np.empty(n_bars, dtype=np.int64)
    open_p = np.empty(n_bars, dtype=np.float64)
    high = np.empty(n_bars, dtype=np.float64)
    low = np.empty(n_bars, dtype=np.float64)
    close = np.empty(n_bars, dtype=np.float64)
    volume = np.empty(n_bars, dtype=np.float64)
    spread_cost = np.empty(n_bars, dtype=np.float64)

    # Start: Montag, 2. Januar 2023, 00:00:00 UTC (Unix 1672617600)
    cur_ts = 1_672_617_600
    price = float(start_price)
    base_vol = 0.00095 * math.sqrt(bar_seconds / 3_600.0)
    vol = base_vol
    regime = 0
    session_anchor = price
    momentum = 0.0

    t = 0
    just_reopened = False
    while t < n_bars:
        days = cur_ts // 86_400
        weekday = (days + 3) % 7  # Mo=0 .. So=6
        hour = (cur_ts % 86_400) // 3_600

        # 24/5 Marktzeiten: geschlossen Fr >= 22:00 UTC, ganzer Samstag, So < 22:00 UTC
        is_closed = (weekday == 4 and hour >= 22) or (weekday == 5) or (weekday == 6 and hour < 22)
        if is_closed:
            cur_ts += bar_seconds
            just_reopened = True
            continue

        if t % 320 == 0:
            regime = int(rng.choice([0, 1, 2], p=[0.44, 0.28, 0.28]))
            session_anchor = price

        if hour == 0:
            session_anchor = price

        # Intraday-Session-Profil (UTC)
        if 7 <= hour <= 16:
            # London & London/NY Overlap: hohe Liquiditaet, engster Spread, staerkere Trends
            sess_vol_mult = 1.35 if (12 <= hour <= 16) else 1.15
            sess_spread_pips = 0.8
            tick_base = 7.4
        elif 21 <= hour <= 23:
            # NY-Close / Rollover: duenne Liquiditaet, ausgeweiteter Spread
            sess_vol_mult = 0.65
            sess_spread_pips = 2.4
            tick_base = 6.1
        else:
            # Asien-Session: ruhigere Spannen, haeufigere Mean-Reversion
            sess_vol_mult = 0.72
            sess_spread_pips = 1.1
            tick_base = 6.6

        shock = rng.standard_normal()
        vol = 0.93 * vol + 0.07 * base_vol * (0.7 + 0.6 * abs(shock))
        eff_vol = vol * sess_vol_mult

        if just_reopened:
            # Wochenend-Gap am Sonntagabend
            gap = rng.normal(0.0, 1.4 * base_vol)
            just_reopened = False
        else:
            gap = rng.normal(0.0, 0.05 * eff_vol) if t > 0 else 0.0

        bar_open = price * math.exp(gap)

        if 0 <= hour <= 6 and regime == 0:
            # Asien-Range tendiert staerker zur Rueckkehr zum Tagesanker
            drift = -0.035 * math.log(bar_open / session_anchor)
        elif regime == 1:
            drift = (0.00014 * sess_vol_mult) + 0.16 * momentum
        elif regime == 2:
            drift = (-0.00014 * sess_vol_mult) + 0.16 * momentum
        else:
            drift = -0.018 * math.log(bar_open / session_anchor)

        ret = drift + eff_vol * shock
        momentum = 0.68 * momentum + 0.32 * ret
        bar_close = bar_open * math.exp(ret)

        wick_up = abs(rng.normal(0.0, 0.60 * eff_vol)) * bar_close
        wick_dn = abs(rng.normal(0.0, 0.60 * eff_vol)) * bar_close

        timestamps[t] = cur_ts
        open_p[t] = bar_open
        close[t] = bar_close
        high[t] = max(bar_open, bar_close) + wick_up
        low[t] = max(1e-5, min(bar_open, bar_close) - wick_dn)

        rel_move = abs(ret) / (eff_vol + 1e-12)
        volume[t] = math.exp(tick_base + 0.50 * rel_move + rng.normal(0.0, 0.35))

        # Halber Spread als relativer Kostenfaktor je einfacher Order
        full_spread_price = max(0.3, sess_spread_pips + rng.normal(0.0, 0.15)) * 0.0001
        spread_cost[t] = 0.5 * full_spread_price / bar_close

        price = bar_close
        cur_ts += bar_seconds
        t += 1

    ds = OHLCVDataset(
        timestamps=timestamps,
        open=open_p,
        high=high,
        low=low,
        close=close,
        volume=volume,
        spread_cost=spread_cost,
        has_utc_timestamps=True,
        symbol=symbol,
    )
    ds.validate()
    return ds


def generate_synthetic_ohlcv(n_bars: int = 16_000, seed: int = 42) -> OHLCVDataset:
    """Generischer 24/7-Regime-Datensatz (z. B. fuer Krypto- oder allgemeine Engine-Tests)."""
    rng = np.random.default_rng(seed)
    timestamps = 1_672_531_200 + np.arange(n_bars, dtype=np.int64) * 3_600
    open_p = np.empty(n_bars, dtype=np.float64)
    high = np.empty(n_bars, dtype=np.float64)
    low = np.empty(n_bars, dtype=np.float64)
    close = np.empty(n_bars, dtype=np.float64)
    volume = np.empty(n_bars, dtype=np.float64)

    price = 100.0
    vol = 0.006
    regime = 0
    anchor = price
    momentum = 0.0

    for t in range(n_bars):
        if t % 350 == 0:
            regime = int(rng.choice([0, 1, 2], p=[0.40, 0.30, 0.30]))
            anchor = price

        shock = rng.standard_normal()
        vol = 0.94 * vol + 0.06 * (0.004 + 0.008 * abs(shock))
        gap = rng.normal(0.0, 0.12 * vol) if t > 0 else 0.0
        bar_open = price * math.exp(gap)

        if regime == 1:
            drift = 0.00065 + 0.18 * momentum
        elif regime == 2:
            drift = -0.00065 + 0.18 * momentum
        else:
            drift = -0.015 * math.log(bar_open / anchor)

        ret = drift + vol * shock
        momentum = 0.70 * momentum + 0.30 * ret
        bar_close = bar_open * math.exp(ret)

        wick_up = abs(rng.normal(0.0, 0.65 * vol)) * bar_close
        wick_dn = abs(rng.normal(0.0, 0.65 * vol)) * bar_close

        open_p[t] = bar_open
        close[t] = bar_close
        high[t] = max(bar_open, bar_close) + wick_up
        low[t] = max(1e-4, min(bar_open, bar_close) - wick_dn)

        rel_move = abs(ret) / (vol + 1e-8)
        volume[t] = math.exp(7.0 + 0.55 * rel_move + rng.normal(0.0, 0.45))
        price = bar_close

    ds = OHLCVDataset(
        timestamps=timestamps,
        open=open_p,
        high=high,
        low=low,
        close=close,
        volume=volume,
        spread_cost=None,
        has_utc_timestamps=True,
        symbol="GENERIC_SYNTH",
    )
    ds.validate()
    return ds
