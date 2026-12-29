from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import math
import numpy as np
import pandas as pd

from evotrader_fx20y.spread_model import build_causal_spread_side, extract_raw_spread_series
from evotrader_fx20y.tz_sessions import FXCalendarArrays, aggregate_ny17_htf, build_fx_calendar

CURRENCIES = ("EUR", "USD", "GBP", "JPY", "CHF", "AUD", "CAD", "NZD")
SIGNAL_PAIRS = (
    "AUDCAD", "AUDCHF", "AUDJPY", "AUDNZD", "AUDUSD", "CADCHF", "CADJPY",
    "CHFJPY", "EURAUD", "EURCAD", "EURCHF", "EURGBP", "EURJPY", "EURNZD",
    "EURUSD", "GBPAUD", "GBPCAD", "GBPCHF", "GBPJPY", "GBPNZD", "GBPUSD",
    "NZDCAD", "NZDCHF", "NZDJPY", "NZDUSD", "USDCAD", "USDCHF", "USDJPY",
)

# 8 vorzeichenbehaftete Richtungs-Features + 3 vorzeichenlose Schwellen-/Regime-Kontext-Features
DIR_FEATURE_NAMES = (
    "d1_slope",
    "h4_regime",
    "cs_diff16",
    "cs_imp4",
    "h1_pullback_h4atr",
    "asia_box_breakout",
    "fx_day_ext_h4atr",
    "h1_clv_imp",
)
REG_FEATURE_NAMES = (
    "u1_h4_atr_reg",
    "u2_asia_box_squeeze",
    "u3_h4_adx_centered",
)
ALL_FEATURE_NAMES = DIR_FEATURE_NAMES + REG_FEATURE_NAMES


@dataclass(frozen=True)
class EURUSD20YStore:
    timestamps: np.ndarray        # UTC open_ts in Unix-Sekunden (N,)
    features: np.ndarray          # Shape (N, 11): Spalten 0..7 Richtung, 8..10 Regime-Kontext
    o: np.ndarray                 # EURUSD Open (N,)
    h: np.ndarray                 # EURUSD High (N,)
    l: np.ndarray                 # EURUSD Low (N,)
    c: np.ndarray                 # EURUSD Close (N,)
    h1_atr14: np.ndarray          # EURUSD H1 ATR_14 (N,)
    h4_atr14: np.ndarray          # Kausal gemappter EURUSD H4 ATR_14 fuer 1R-Barrieren (N,)
    h4_vol_ratio: np.ndarray      # ATR14_H4 / ATR100_H4 fuer Slippage-Skalierung (N,)
    spread_side: np.ndarray       # Kausale halbe Spread-Kosten relativ zum Preis (N,)
    real: np.ndarray              # Echte Kerze vorhanden (N,)
    tradable: np.ndarray          # Alle Kausalitaets-, Nachbar- & Session-Kriterien erfuellt (N,)
    calendar: FXCalendarArrays
    spread_source: str
    yearly_coverage: pd.DataFrame


def _psi(x: pd.Series | np.ndarray) -> np.ndarray:
    return np.tanh(np.asarray(x, dtype=np.float64) / 2.5)


def _atr(df: pd.DataFrame, period: int) -> pd.Series:
    prev = df["C"].shift(1)
    tr = pd.concat(
        [(df["H"] - df["L"]).abs(), (df["H"] - prev).abs(), (df["L"] - prev).abs()],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def _adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    up = df["H"].diff()
    down = -df["L"].diff()
    plus = up.where((up > down) & (up > 0), 0.0)
    minus = down.where((down > up) & (down > 0), 0.0)
    atr = _atr(df, period).replace(0.0, np.nan)
    pdi = 100.0 * plus.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean() / atr
    mdi = 100.0 * minus.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean() / atr
    dx = 100.0 * (pdi - mdi).abs() / (pdi + mdi).replace(0.0, np.nan)
    return dx.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def _asof_htf(
    index_utc: pd.DatetimeIndex,
    htf_bars: pd.DataFrame,
    column: str,
    max_age_hours: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Strikt kausaler MTF-Join: `htf.close_ts <= h1.close_ts` (`index_utc + 1h`)."""
    left = pd.DataFrame({"close_ts": index_utc + pd.Timedelta(hours=1)})
    # Eigener Spaltenname: ein Join `on="close_ts"` verwirft den HTF-Zeitstempel und das Alter waere immer 0.
    right = htf_bars[["close_ts", column]].rename(columns={"close_ts": "source_ts"}).sort_values("source_ts")
    joined = pd.merge_asof(left, right, left_on="close_ts", right_on="source_ts", direction="backward")
    vals = joined[column].to_numpy(dtype=np.float64).copy()
    age_h = ((left["close_ts"] - joined["source_ts"]).dt.total_seconds() / 3600.0).to_numpy(dtype=np.float64)
    vals[(age_h > max_age_hours) | ~np.isfinite(age_h)] = np.nan
    return vals, age_h


def _compute_causal_pre_london_box_and_day_open(
    o: np.ndarray,
    h: np.ndarray,
    l: np.ndarray,
    real: np.ndarray,
    fx_day_id: np.ndarray,
    bar_ldn_hour: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Berechnet in einem einzigen linearen Kausal-Pass (Index 0..N-1, kein Zukunftszugriff):
    1. `day_open[t]`: Open der ersten realen H1-Kerze des laufenden 17:00-NY-Handelstages (<= t).
    2. `box_high[t], box_low[t]`:
       - Waehrend Asien (`bar_ldn_hour < 8`): rollierendes 8-Stunden-Hoch/Tief ueber `[max(0, t-7)..t]`.
       - Sobald die Pre-London-Session (`00:00..07:59 London`) mindestens 4 reale Kerzen im aktuellen
         FX-Tag angesammelt hat und `bar_ldn_hour >= 7` erreicht ist, bleibt diese abgeschlossene
         Asien-Box fuer den Rest des europäischen/US-Handelstages eingefroren.
    """
    n = len(o)
    day_open = np.full(n, np.nan, dtype=np.float64)
    box_high = np.full(n, np.nan, dtype=np.float64)
    box_low = np.full(n, np.nan, dtype=np.float64)

    cur_day = -999_999_999
    cur_open = np.nan
    asia_h = -np.inf
    asia_l = np.inf
    asia_cnt = 0

    for t in range(n):
        d = fx_day_id[t]
        if d != cur_day:
            cur_day = d
            cur_open = o[t] if real[t] else np.nan
            asia_h = -np.inf
            asia_l = np.inf
            asia_cnt = 0
        elif np.isnan(cur_open) and real[t]:
            cur_open = o[t]

        day_open[t] = cur_open

        # Asien-Kerzen (00:00..07:59 London, d. h. Kerzen-Open 0..7 London) sammeln
        lhr = bar_ldn_hour[t]
        if 0 <= lhr <= 7 and real[t]:
            if h[t] > asia_h:
                asia_h = h[t]
            if l[t] < asia_l:
                asia_l = l[t]
            asia_cnt += 1

        # Wenn die Kerze 07:00..08:00 London abgeschlossen ist (lhr >= 7) und genug Asien-Daten vorliegen:
        if lhr >= 7 and asia_cnt >= 4 and np.isfinite(asia_h) and np.isfinite(asia_l):
            box_high[t] = asia_h
            box_low[t] = asia_l
        else:
            # Kausaler 8h-Rollfenster-Fallback
            w0 = max(0, t - 7)
            bh = -np.inf
            bl = np.inf
            for k in range(w0, t + 1):
                if h[k] > bh:
                    bh = h[k]
                if l[k] < bl:
                    bl = l[k]
            box_high[t] = bh
            box_low[t] = bl

    return day_open, box_high, box_low


def build_eurusd_20y_store(
    data_dir: Path,
    start_utc: str | None = None,
    end_exclusive_utc: str = "2025-07-01T00:00:00Z",
    shock_at: pd.Timestamp | None = None,
    shock_pair: str = "EURUSD",
    shock_mult: float = 1.08,
) -> EURUSD20YStore:
    """
    Baut den 20-Jahres-Feature-Store fuer EURUSD (mit 28-Paar-G10-Querschnitts-Staerke).
    Erzwingt die harte Zeitgrenze `end_exclusive_utc` bereits beim CSV-Import, sodass
    spaetere Zeitraeume (z. B. Dev-OOS ab 2014-01-01 in Stufe 0 oder Holdout ab 2025-07-01)
    gar nicht erst in den Speicher gelangen.
    """
    cutoff_ts = pd.Timestamp(end_exclusive_utc)
    if cutoff_ts.tz is None:
        cutoff_ts = cutoff_ts.tz_localize("UTC")
    start_ts = pd.Timestamp(start_utc) if start_utc else None
    if start_ts is not None and start_ts.tz is None:
        start_ts = start_ts.tz_localize("UTC")

    frames: dict[str, pd.DataFrame] = {}
    eurusd_raw_spread: pd.Series | None = None

    for pair in SIGNAL_PAIRS:
        path = data_dir / f"{pair}_HOUR_1.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Fehlende Paar-Datei im 28er-Signalgraphen: {path}")
        raw = pd.read_csv(path)
        ts = pd.to_datetime(raw["T"], utc=True)
        raw.index = pd.DatetimeIndex(ts)
        raw = raw.sort_index()
        raw = raw[~raw.index.duplicated(keep="last")]

        # Harte Kausal- & Holdout-Schranke beim Laden
        if start_ts is not None:
            raw = raw.loc[raw.index >= start_ts]
        # Jede H1-Kerze am Index `open_ts` endet um `open_ts + 1h` -> muss strikt <= cutoff_ts liegen!
        raw = raw.loc[(raw.index + pd.Timedelta(hours=1)) <= cutoff_ts]

        ohlcv = raw[["O", "H", "L", "C", "V"]].astype(np.float64).copy()
        if shock_at is not None and pair == shock_pair:
            affected = ohlcv.index >= shock_at
            ohlcv.loc[affected, ["O", "H", "L", "C"]] *= shock_mult

        if pair == "EURUSD":
            sp_s = extract_raw_spread_series(raw, ohlcv["C"])
            if sp_s is not None and shock_at is not None and shock_pair == "EURUSD":
                sp_s = sp_s.copy()
                sp_s.loc[sp_s.index >= shock_at] *= 5.0
            eurusd_raw_spread = sp_s

        frames[pair] = ohlcv

    idx = pd.DatetimeIndex(sorted(set().union(*(set(f.index) for f in frames.values()))))
    if len(idx) == 0:
        raise ValueError("Keine H1-Kerzen im angegebenen Zeitfenster gefunden.")

    cal = build_fx_calendar(idx)
    open_market_bar = ~np.isin((idx.tz_convert("America/New_York").tz_localize(None) - pd.Timedelta(hours=17)).dayofweek, [4, 5])
    # Auf reine 24/5-Marktstunden einschraenken (entfernt vereinzelte Samstags-Artefakte alter Feeds)
    if not np.all(open_market_bar):
        idx = idx[open_market_bar]
        cal = build_fx_calendar(idx)

    n = len(idx)
    aligned: dict[str, pd.DataFrame] = {}
    idx_ns = idx.as_unit("ns").asi8

    for pair, raw in frames.items():
        f = raw.reindex(idx)
        real = f["C"].notna()
        prev_real = pd.Series(np.where(real, idx_ns, np.nan), index=idx).ffill()
        age_h = (idx_ns - prev_real.to_numpy(dtype=np.float64)) / 3.6e12
        synth = (~real) & (age_h > 0.0) & (age_h <= 2.0)
        c_ff = f["C"].ffill()
        for col in ("O", "H", "L", "C"):
            f.loc[synth, col] = c_ff.loc[synth]
        f.loc[synth, "V"] = 0.0
        f["real"] = real.to_numpy(dtype=bool)
        f["C_calc"] = c_ff
        aligned[pair] = f

    # 1. Ausreisser-gesicherte 28-Paar-G10-Waehrungsstaerke (`3 * tanh(z / 3)` VOR Mittelung!)
    strengths: dict[tuple[str, int], pd.Series] = {}
    for pair, f in aligned.items():
        logc = np.log(f["C_calc"])
        ret1 = logc.diff()
        sig = ret1.ewm(span=50, adjust=False, min_periods=50).std().replace(0.0, np.nan)
        valid_base = f["real"]
        for k in (4, 16):
            z_raw = (logc - logc.shift(k)) / (sig * math.sqrt(float(k)) + 1e-8)
            # Kappe extreme Peg-Breaks (z. B. EURCHF 2015 >50 Sigma) auf +-3.0 vor der Nachbar-Mittelung
            z_cap = 3.0 * np.tanh(z_raw / 3.0)
            strengths[(pair, k)] = z_cap.where(valid_base & f["C_calc"].shift(k).notna())

    ccy_strength: dict[tuple[str, int], np.ndarray] = {}
    for ccy in ("EUR", "USD"):
        for k in (4, 16):
            terms = []
            for pair in SIGNAL_PAIRS:
                if ccy == pair[:3]:
                    terms.append(strengths[(pair, k)])
                elif ccy == pair[3:]:
                    terms.append(-strengths[(pair, k)])
            ccy_strength[(ccy, k)] = pd.concat(terms, axis=1).mean(axis=1, skipna=True).to_numpy(dtype=np.float64)

    all_real = pd.DataFrame({p: f["real"].astype(bool) for p, f in aligned.items()}, index=idx)
    neighbor_ok = np.ones(n, dtype=bool)
    for ccy in ("EUR", "USD"):
        neighbors = [p for p in SIGNAL_PAIRS if ccy in (p[:3], p[3:])]
        neighbor_ok &= all_real[neighbors].sum(axis=1).to_numpy() >= 5

    # 2. EURUSD Multi-Timeframe (DST-exakt 17:00 NY) & Session-Box-Features
    eu = aligned["EURUSD"].copy()
    for col in ("O", "H", "L", "C"):
        eu[col] = eu[col].ffill()

    eu["h1_atr14"] = _atr(eu, 14)
    eu["h1_ema20"] = eu["C"].ewm(span=20, adjust=False, min_periods=20).mean()

    h4 = aggregate_ny17_htf(eu[["O", "H", "L", "C", "real"]], cal.fx_h4_id, expected_bars=4)
    h4["ema50"] = h4["C"].ewm(span=50, adjust=False, min_periods=50).mean()
    h4["atr14"] = _atr(h4, 14)
    h4["atr100"] = _atr(h4, 100)
    h4["adx14"] = _adx(h4, 14)

    d1 = aggregate_ny17_htf(eu[["O", "H", "L", "C", "real"]], cal.fx_day_id, expected_bars=24)
    d1["ema20"] = d1["C"].ewm(span=20, adjust=False, min_periods=20).mean()
    d1["ema20_lag5"] = d1["ema20"].shift(5)
    d1["atr14"] = _atr(d1, 14)

    # Wegen Wochenenden (Freitag 17:00 NY bis Sonntag 17:00 NY = 48h Pause) ist max_age in Echtzeit
    # bis zu 4 + 48 = 52h fuer H4 bzw. 24 + 48 = 72h fuer D1 am Sonntagabend!
    h4_c, h4_age = _asof_htf(idx, h4, "C", max_age_hours=56.0)
    h4_ema50, _ = _asof_htf(idx, h4, "ema50", max_age_hours=56.0)
    h4_atr14, _ = _asof_htf(idx, h4, "atr14", max_age_hours=56.0)
    h4_atr100, _ = _asof_htf(idx, h4, "atr100", max_age_hours=56.0)
    h4_adx14, _ = _asof_htf(idx, h4, "adx14", max_age_hours=56.0)

    d1_ema20, d1_age = _asof_htf(idx, d1, "ema20", max_age_hours=80.0)
    d1_ema20_lag5, _ = _asof_htf(idx, d1, "ema20_lag5", max_age_hours=80.0)
    d1_atr14, _ = _asof_htf(idx, d1, "atr14", max_age_hours=80.0)

    o_arr = eu["O"].to_numpy(dtype=np.float64)
    h_arr = eu["H"].to_numpy(dtype=np.float64)
    l_arr = eu["L"].to_numpy(dtype=np.float64)
    c_arr = eu["C"].to_numpy(dtype=np.float64)
    real_arr = eu["real"].to_numpy(dtype=bool)
    h1_atr_arr = eu["h1_atr14"].to_numpy(dtype=np.float64)
    h1_ema20_arr = eu["h1_ema20"].to_numpy(dtype=np.float64)

    day_open, box_high, box_low = _compute_causal_pre_london_box_and_day_open(
        o_arr, h_arr, l_arr, real_arr, cal.fx_day_id, cal.bar_ldn_hour
    )
    box_mid = 0.5 * (box_high + box_low)
    box_span = np.maximum(0.0, box_high - box_low)

    clv = np.clip((2.0 * c_arr - h_arr - l_arr) / (h_arr - l_arr + 1e-8), -1.0, 1.0)
    rel_bar_size = np.tanh((h_arr - l_arr) / (h4_atr14 + 1e-8))

    x_mat = np.column_stack([
        _psi((d1_ema20 - d1_ema20_lag5) / (d1_atr14 + 1e-8)),
        _psi(((h4_c - h4_ema50) / (h4_atr14 + 1e-8)) * (h4_adx14 / 25.0)),
        _psi(ccy_strength[("EUR", 16)] - ccy_strength[("USD", 16)]),
        _psi(ccy_strength[("EUR", 4)] - ccy_strength[("USD", 4)]),
        _psi((c_arr - h1_ema20_arr) / (h4_atr14 + 1e-8)),
        _psi((c_arr - box_mid) / (0.5 * box_span + 0.25 * h4_atr14 + 1e-8)),
        _psi((c_arr - day_open) / (h4_atr14 + 1e-8)),
        np.clip(clv * rel_bar_size, -1.0, 1.0),
        _psi(2.0 * np.log((h4_atr14 + 1e-8) / (h4_atr100 + 1e-8))),
        _psi(1.1 - (box_span / (h4_atr14 + 1e-8))),
        _psi((h4_adx14 - 25.0) / 10.0),
    ])

    h4_vol_ratio = np.clip((h4_atr14 + 1e-8) / (h4_atr100 + 1e-8), 0.25, 4.0)
    h4_vol_ratio = np.where(np.isfinite(h4_vol_ratio), h4_vol_ratio, 1.0)

    raw_sp_aligned = eurusd_raw_spread.reindex(idx) if eurusd_raw_spread is not None else None
    spread_side, spread_src = build_causal_spread_side(
        aligned_close=eu["C"],
        raw_spread_on_grid=raw_sp_aligned,
        bar_ldn_hour=cal.bar_ldn_hour,
        session_id=cal.session_id,
        quality_json_path=data_dir / "EURUSD_HOUR_1.quality.json",
    )

    next_real = np.r_[real_arr[1:], False]
    fresh_htf = np.isfinite(h4_age) & np.isfinite(d1_age) & (h4_atr14 > 0.0)
    tradable = (
        real_arr
        & next_real
        & neighbor_ok
        & fresh_htf
        & cal.session_ok
        & np.isfinite(x_mat).all(axis=1)
    )

    # Jahresweiser Coverage- & Spread-Report
    years = idx.year.to_numpy()
    cov_rows = []
    for yr in sorted(np.unique(years)):
        m = years == yr
        tr_m = m & tradable
        pair_counts = np.asarray([int(aligned[p]["real"].to_numpy(dtype=bool)[m].sum()) for p in SIGNAL_PAIRS])
        year_bars = int(m.sum())
        pair_shares = pair_counts / max(1, year_bars)
        active_pairs = pair_shares >= 0.80
        cov_rows.append({
            "year": int(yr),
            "h1_bars": int(m.sum()),
            "eurusd_real_share": float(real_arr[m].mean()),
            "g10_neighbor_ok_share": float(neighbor_ok[m].mean()),
            "active_pairs_at_80pct": int(active_pairs.sum()),
            "min_pair_real_share": float(pair_shares.min()),
            "low_coverage_pairs": ",".join(p for p, active in zip(SIGNAL_PAIRS, active_pairs) if not active),
            "tradable_bars": int(tr_m.sum()),
            "mean_full_spread_bps": float(2.0 * spread_side[tr_m if tr_m.any() else m].mean() * 1e4),
            "mean_h4_atr14_bps": float(np.nanmean(h4_atr14[m] / np.maximum(c_arr[m], 1e-12)) * 1e4),
        })
    cov_df = pd.DataFrame(cov_rows)

    return EURUSD20YStore(
        timestamps=(idx.as_unit("ns").asi8 // 1_000_000_000).astype(np.int64),
        features=np.ascontiguousarray(x_mat, dtype=np.float64),
        o=np.ascontiguousarray(o_arr, dtype=np.float64),
        h=np.ascontiguousarray(h_arr, dtype=np.float64),
        l=np.ascontiguousarray(l_arr, dtype=np.float64),
        c=np.ascontiguousarray(c_arr, dtype=np.float64),
        h1_atr14=np.ascontiguousarray(h1_atr_arr, dtype=np.float64),
        h4_atr14=np.ascontiguousarray(np.nan_to_num(h4_atr14, nan=0.0), dtype=np.float64),
        h4_vol_ratio=np.ascontiguousarray(h4_vol_ratio, dtype=np.float64),
        spread_side=np.ascontiguousarray(spread_side, dtype=np.float64),
        real=np.ascontiguousarray(real_arr, dtype=np.bool_),
        tradable=np.ascontiguousarray(tradable, dtype=np.bool_),
        calendar=cal,
        spread_source=spread_src,
        yearly_coverage=cov_df,
    )


def run_20y_shock_tests(
    data_dir: Path,
    end_exclusive_utc: str = "2014-01-01T00:00:00Z",
) -> dict[str, object]:
    """
    Prueft zwei 20-Jahres-Invarianten vor jedem Modelllauf:
    1. EURUSD MTF-Schocktest mitten in einer laufenden H4/D1-Kerze -> 0 geaenderte Vergangenheitswerte.
    2. EURCHF +20 % Zentralbank-Peg-Break-Schock -> 0 geaenderte Vergangenheitswerte UND
       begrenzte Querschnitts-Auswirkung auf `cs_diff16` dank `3 * tanh(z / 3)`-Einzelpaar-Kappung.
    """
    base = build_eurusd_20y_store(data_dir, end_exclusive_utc=end_exclusive_utc)
    ts_utc = pd.to_datetime(base.timestamps, unit="s", utc=True)
    mid_idx = len(ts_utc) // 2
    shock_ts = ts_utc[mid_idx]

    eu_shock = build_eurusd_20y_store(
        data_dir, end_exclusive_utc=end_exclusive_utc, shock_at=shock_ts, shock_pair="EURUSD", shock_mult=1.08
    )
    chf_shock = build_eurusd_20y_store(
        data_dir, end_exclusive_utc=end_exclusive_utc, shock_at=shock_ts, shock_pair="EURCHF", shock_mult=1.20
    )

    before_mask = (ts_utc + pd.Timedelta(hours=1)) <= shock_ts
    changed_eu = int(
        np.count_nonzero(
            ~np.isclose(base.features[before_mask], eu_shock.features[before_mask], rtol=0.0, atol=0.0, equal_nan=True)
        )
    )
    changed_chf = int(
        np.count_nonzero(
            ~np.isclose(base.features[before_mask], chf_shock.features[before_mask], rtol=0.0, atol=0.0, equal_nan=True)
        )
    )
    # Auf der Schock-Kerze selbst darf ein +20 % EURCHF-Sprung `cs_imp4` auf EURUSD nur gedämpft verschieben (< 0.5)
    chf_jump_impact = float(np.nanmax(np.abs(chf_shock.features[mid_idx : mid_idx + 5, 3] - base.features[mid_idx : mid_idx + 5, 3])))

    passed = (changed_eu == 0) and (changed_chf == 0) and (chf_jump_impact < 0.50)
    return {
        "shock_timestamp_utc": shock_ts.isoformat(),
        "checked_bars_before_shock": int(before_mask.sum()),
        "changed_values_eurusd_shock": changed_eu,
        "changed_values_eurchf_peg_shock": changed_chf,
        "eurchf_20pct_shock_max_cs_imp4_delta": chf_jump_impact,
        "pass": bool(passed),
    }
