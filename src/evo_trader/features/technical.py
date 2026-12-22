from __future__ import annotations

import math
import numpy as np
from evo_trader._numba import njit
from evo_trader.features.time_sessions import compute_cyclical_utc_time_features

N_BASE_MARKET_FEATURES = 11


@njit(cache=True)
def compute_stationary_market_features(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    volume: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Berechnet die 11 stationaeren Preis-/Vola-/Volumen-Features x_1..x_11 in [-1, 1],
    ATR_14 fuer das PnL-Zustandsfeature sowie vol_ratio = (ATR_14 + eps)/(ATR_100 + eps).
    Strikte Kausalitaet: Index t liest ausschliesslich Kerzen 0..t.
    """
    n = len(close)
    eps = 1e-8

    features_11 = np.zeros((n, N_BASE_MARKET_FEATURES), dtype=np.float64)
    atr14 = np.zeros(n, dtype=np.float64)
    atr100 = np.zeros(n, dtype=np.float64)
    vol_ratio = np.ones(n, dtype=np.float64)

    ema20 = np.zeros(n, dtype=np.float64)
    ema50 = np.zeros(n, dtype=np.float64)
    sigma = np.zeros(n, dtype=np.float64)
    log_p = np.zeros(n, dtype=np.float64)
    log_vol = np.zeros(n, dtype=np.float64)

    for t in range(n):
        log_p[t] = math.log(max(close[t], eps))
        log_vol[t] = math.log(max(volume[t], 0.0) + 1.0)

    tr0 = max(high[0] - low[0], 0.0)
    atr14[0] = tr0
    atr100[0] = tr0
    vol_ratio[0] = (atr14[0] + eps) / (atr100[0] + eps)
    ema20[0] = close[0]
    ema50[0] = close[0]

    alpha_vol = 2.0 / (50.0 + 1.0)
    alpha_20 = 2.0 / (20.0 + 1.0)
    alpha_50 = 2.0 / (50.0 + 1.0)
    ewm_mean = 0.0
    ewm_var = 1e-6
    sigma[0] = math.sqrt(ewm_var)

    for t in range(1, n):
        r1 = log_p[t] - log_p[t - 1]
        diff = r1 - ewm_mean
        ewm_mean += alpha_vol * diff
        ewm_var = (1.0 - alpha_vol) * (ewm_var + alpha_vol * diff * diff)
        sigma[t] = math.sqrt(max(ewm_var, 1e-16))

        hl = high[t] - low[t]
        hc = abs(high[t] - close[t - 1])
        lc = abs(low[t] - close[t - 1])
        tr = max(hl, max(hc, lc))

        atr14[t] = (13.0 / 14.0) * atr14[t - 1] + (1.0 / 14.0) * tr
        atr100[t] = (99.0 / 100.0) * atr100[t - 1] + (1.0 / 100.0) * tr

        raw_ratio = (atr14[t] + eps) / (atr100[t] + eps)
        if raw_ratio < 0.20:
            raw_ratio = 0.20
        elif raw_ratio > 6.0:
            raw_ratio = 6.0
        vol_ratio[t] = raw_ratio

        ema20[t] = (1.0 - alpha_20) * ema20[t - 1] + alpha_20 * close[t]
        ema50[t] = (1.0 - alpha_50) * ema50[t - 1] + alpha_50 * close[t]

    horizons = np.array([1, 4, 16, 64], dtype=np.int64)

    for t in range(64, n):
        for j in range(4):
            k = horizons[j]
            zk = (log_p[t] - log_p[t - k]) / (sigma[t] * math.sqrt(float(k)) + eps)
            features_11[t, j] = math.tanh(zk / 2.5)

        z5 = (close[t] - ema50[t]) / (atr14[t] + eps)
        features_11[t, 4] = math.tanh(z5 / 2.5)

        z6 = (ema20[t] - ema20[t - 5]) / (atr14[t] + eps)
        features_11[t, 5] = math.tanh(z6 / 2.5)

        z7 = 2.0 * math.log((atr14[t] + eps) / (atr100[t] + eps))
        features_11[t, 6] = math.tanh(z7 / 2.5)

        clv = (2.0 * close[t] - high[t] - low[t]) / (high[t] - low[t] + eps)
        if clv > 1.0:
            clv = 1.0
        elif clv < -1.0:
            clv = -1.0
        features_11[t, 7] = clv

        z9 = ((high[t] - low[t]) / (atr14[t] + eps)) - 1.0
        features_11[t, 8] = math.tanh(z9 / 2.5)

        w_start = t - 49 if t >= 49 else 0
        w_len = t - w_start + 1
        v_sum = 0.0
        for idx in range(w_start, t + 1):
            v_sum += log_vol[idx]
        v_mean = v_sum / float(w_len)

        v_var = 0.0
        for idx in range(w_start, t + 1):
            dv = log_vol[idx] - v_mean
            v_var += dv * dv
        v_std = math.sqrt(v_var / float(w_len))

        if v_std <= 1e-12:
            x10 = 0.0
        else:
            z10 = (log_vol[t] - v_mean) / (v_std + eps)
            x10 = math.tanh(z10 / 2.5)
        features_11[t, 9] = x10
        features_11[t, 10] = clv * x10

    return features_11, atr14, vol_ratio


def build_market_feature_matrix(
    timestamps: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    volume: np.ndarray,
    use_time_features: bool = True,
    has_utc_timestamps: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Baut die vollstaendige vorberechnete Markt-Feature-Matrix:
    - `use_time_features=False`: Shape (N, 11)
    - `use_time_features=True` : Shape (N, 13) inklusive (sin_hour_utc, cos_hour_utc)
    """
    feat_11, atr14, vol_ratio = compute_stationary_market_features(high, low, close, volume)
    if not use_time_features:
        return feat_11, atr14, vol_ratio

    time_2 = compute_cyclical_utc_time_features(timestamps, has_utc_timestamps=has_utc_timestamps)
    feat_13 = np.ascontiguousarray(np.hstack([feat_11, time_2]))
    return feat_13, atr14, vol_ratio
