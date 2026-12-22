from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd


# Konservative Session-Multiplikatoren relativ zu einem globalen P90-Spread,
# falls die CSV-Datei noch keine stundengenaue Spread-Spalte enthaelt.
# Globaler 24h-P90 wird stark von Rollover-/Asien-Randschwankungen dominiert:
# London/Overlap liegt typischerweise deutlich unter dem 24h-P90, Rollover darueber.
FALLBACK_SESSION_P90_SCALE: dict[int, float] = {
    0: 1.35,  # Rollover / Wochenende (ohnehin fuer Neueinstiege gesperrt)
    1: 0.85,  # Asien
    2: 0.62,  # London Morning
    3: 0.60,  # London / NY Overlap
    4: 0.72,  # Post-London NY
}


def extract_raw_spread_series(raw_df: pd.DataFrame, close_series: pd.Series) -> pd.Series | None:
    """
    Prueft, ob die eingelesene H1-CSV bereits stundengenaue Spread- oder Bid/Ask-Spalten
    (in Preiseinheiten) mitbringt.
    """
    cols_lower = {c.lower(): c for c in raw_df.columns}
    for cand in ("s", "spread", "spread_p90", "spread_p75", "spread_mean", "spread_price"):
        if cand in cols_lower:
            s = pd.to_numeric(raw_df[cols_lower[cand]], errors="coerce")
            # Heuristik: falls in Pips oder Points statt Preiseinheiten (z. B. 8.0 statt 0.00008 bei EURUSD ~1.1)
            med_val = float(s.dropna().median()) if s.notna().any() else 0.0
            med_c = float(close_series.dropna().median()) if close_series.notna().any() else 1.0
            if med_val > 0.05 * med_c:
                # 5-Digit Points (z. B. 10 Points = 0.00010 auf EURUSD)
                scale = 1e-5 if med_c < 20.0 else 1e-3
                s = s * scale
            return s.clip(lower=0.0)

    if "ask_c" in cols_lower and "bid_c" in cols_lower:
        ask = pd.to_numeric(raw_df[cols_lower["ask_c"]], errors="coerce")
        bid = pd.to_numeric(raw_df[cols_lower["bid_c"]], errors="coerce")
        return (ask - bid).clip(lower=0.0)

    return None


def build_causal_spread_side(
    aligned_close: pd.Series,
    raw_spread_on_grid: pd.Series | None,
    bar_ldn_hour: np.ndarray,
    session_id: np.ndarray,
    quality_json_path: Path,
    rolling_days: int = 250,
    quantile_q: float = 0.75,
    default_p90_price: float = 0.00008,
) -> tuple[np.ndarray, str]:
    """
    Berechnet die halben Spread-Kosten `spread_side[t]` (relativ zum Preis) strikt kausal:
    1. Liegt eine stundengenaue Spread-Spalte vor, wird je Londoner Handelsstunde (0..23)
       ein kausales rollierendes 250-Tage-Quantil (`quantile_q`, Standard P75 der jeweiligen Stunde)
       berechnet -> bildet 2008er Krisenspreads ebenso realistisch ab wie enge 2020er Spreads,
       ohne Lookahead aus spaeteren Jahren.
    2. Liegt nur `.quality.json` vor, wird auf Stunden-Keys geprueft bzw. ein transparenter
       Session-skalierter Fallback genutzt.
    """
    c_arr = np.maximum(aligned_close.to_numpy(dtype=np.float64), 1e-12)
    n = len(c_arr)

    if raw_spread_on_grid is not None and raw_spread_on_grid.notna().sum() >= 100:
        s_clean = raw_spread_on_grid.astype(np.float64).copy()
        smoothed = np.full(n, np.nan, dtype=np.float64)

        # Je lokaler Londoner Stunde separat kausal ueber die letzten 250 Handelstage glätten
        for hr in range(24):
            mask = bar_ldn_hour == hr
            if not np.any(mask):
                continue
            sub = s_clean.iloc[np.flatnonzero(mask)]
            roll_q = sub.rolling(rolling_days, min_periods=15).quantile(quantile_q)
            exp_q = sub.expanding(min_periods=1).quantile(quantile_q)
            filled_hr = roll_q.fillna(exp_q)
            smoothed[mask] = filled_hr.to_numpy(dtype=np.float64)

        # Verbleibende Anlauf-NaNs der ersten Tage streng kausal per ffill + erstem bekannten Wert fuellen
        s_series = pd.Series(smoothed, index=aligned_close.index).ffill()
        if s_series.isna().any():
            first_valid = float(s_clean.dropna().iloc[0])
            s_series = s_series.fillna(first_valid)

        spread_side = 0.5 * np.maximum(0.0, s_series.to_numpy(dtype=np.float64)) / c_arr
        return spread_side, f"causal_hourly_rolling_{rolling_days}d_p{int(quantile_q*100)}"

    # Fallback auf .quality.json
    p90_price = default_p90_price
    hourly_map: dict[int, float] | None = None
    if quality_json_path.is_file():
        meta = json.loads(quality_json_path.read_text(encoding="utf-8"))
        if "spread_by_london_hour" in meta and isinstance(meta["spread_by_london_hour"], dict):
            hourly_map = {int(k): float(v) for k, v in meta["spread_by_london_hour"].items()}
        elif "spread_p90" in meta:
            p90_price = float(meta["spread_p90"])

    if hourly_map is not None:
        full_sp = np.array([hourly_map.get(int(h), p90_price) for h in bar_ldn_hour], dtype=np.float64)
        return 0.5 * np.maximum(0.0, full_sp) / c_arr, "quality_json_hourly_profile"

    scales = np.array([FALLBACK_SESSION_P90_SCALE.get(int(sid), 1.0) for sid in session_id], dtype=np.float64)
    full_sp = p90_price * scales
    return 0.5 * full_sp / c_arr, "quality_json_session_scaled_p90_fallback"
