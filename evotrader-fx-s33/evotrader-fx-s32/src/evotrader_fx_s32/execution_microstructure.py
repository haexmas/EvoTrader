from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd

from evotrader_fx_s32.panel_builder import (
    Daily10NYPanel,
    EXEC_PAIRS,
    HOLDOUT_CUTOFF_EXCLUSIVE_UTC,
    NY_TZ,
    _read_cutoff_bounded_h1_csv,
    fill_missing_bars,
)


@dataclass(frozen=True)
class ExecutionMicrostructureArrays:
    """Erweiterte, strikt vor dem Holdout endende Ausfuehrungs- und Rollover-Arrays (ohne Signal-Aenderung)."""

    worst_10_11_half_spread_rel: np.ndarray   # (T, C) max(S_09_10_close, S_10_11_close) / (2 * exec_open)
    exec_10_11_range_rel: np.ndarray          # (T, C) (H - L) / O der 10:00..11:00 NY Ausfuehrungskerze
    delayed_11ny_spot_simple_ret: np.ndarray  # (T, C) Spot-Rendite bei verzoegerter Ausfuehrung um 11:00 NY
    delayed_11ny_half_spread_rel: np.ndarray  # (T, C) Halbspread um 11:00 NY
    ccy_rate_pct: np.ndarray                  # (T, C) kausaler BIS-Zins der Fremdwaehrung in % p.a.
    usd_rate_pct: np.ndarray                  # (T,) kausaler BIS-Zins des USD in % p.a.
    spot_rollover_nights: np.ndarray          # (T, C) exakte T+2 (Mi 3x) bzw. T+1 (USDCAD Do 3x) Swap-Naechte
    terminal_exit_half_spread_rel: np.ndarray  # (C,) spread on final panel exit day
    terminal_exit_delayed_half_spread_rel: np.ndarray  # (C,) 11:00 NY spread on final exit day
    terminal_exit_range_rel: np.ndarray        # (C,) range on final panel exit day


def _spot_value_date(trade_dates_d: np.ndarray, settle_bday_lag: int) -> np.ndarray:
    """Approximates FX spot value dates using weekdays; currency holidays are not modeled."""
    # Position gehalten ueber 17:00 NY an Tag `d` wechselt vom Spot-Handelstag `d` auf den naechsten Spot-Handelstag `d_next`.
    return np.busday_offset(trade_dates_d.astype("datetime64[D]"), int(settle_bday_lag), roll="forward")


def extract_execution_microstructure(
    dukascopy_dir: Path,
    bis_rates: dict[str, pd.DataFrame],
    panel: Daily10NYPanel,
    cutoff_utc: pd.Timestamp = HOLDOUT_CUTOFF_EXCLUSIVE_UTC,
) -> ExecutionMicrostructureArrays:
    """
    Liest fuer exakt dieselben Tage `panel.dates` (plus den finalen Exit-Tag) die 09:00..10:00-NY- und
    10:00..11:00-NY-Mikrostruktur sowie die exakten `T+2`/`T+1`-Valutatage aus.
    Veraendert `panel.features` NICHT.
    """
    T = len(panel.dates)
    n_ccy = len(panel.currencies)
    # Rekonstruiere das volle Datumsraster `grid` der Laenge T + 1 (letzter Exit-Tag = dates[-1] + delta_days[-1])
    last_exit_day = panel.dates[-1] + np.timedelta64(int(round(float(panel.delta_days[-1]))), "D")
    grid_days = np.r_[panel.dates, np.array([last_exit_day], dtype="datetime64[D]")]
    grid_idx = pd.DatetimeIndex(pd.to_datetime(grid_days))

    worst_half_sp = np.zeros((T + 1, n_ccy), dtype=np.float64)
    range_10_11 = np.zeros((T + 1, n_ccy), dtype=np.float64)
    close_10_11 = np.full((T + 1, n_ccy), np.nan, dtype=np.float64)
    sp_11ny = np.zeros((T + 1, n_ccy), dtype=np.float64)
    orientations = np.zeros(n_ccy, dtype=np.float64)

    spec_map = {ccy: (pair, orient) for pair, ccy, orient in EXEC_PAIRS}

    for j, ccy in enumerate(panel.currencies):
        pair, orient = spec_map[ccy]
        orientations[j] = float(orient)
        csv_p = dukascopy_dir / f"{pair}_HOUR_1.csv"
        df = _read_cutoff_bounded_h1_csv(csv_p, cutoff_utc)
        ny_loc = df["ts_utc"].dt.tz_convert(NY_TZ).dt.tz_localize(None)
        df["ny_day"] = ny_loc.dt.floor("D")
        df["ny_hour"] = ny_loc.dt.hour
        if "S" not in df.columns:
            df["S"] = 0.00010

        b09 = df.loc[(df["ny_hour"] == 9) & (ny_loc.dt.day_of_week < 5)].drop_duplicates("ny_day", keep="last").set_index("ny_day")
        b10 = df.loc[(df["ny_hour"] == 10) & (ny_loc.dt.day_of_week < 5)].drop_duplicates("ny_day", keep="last").set_index("ny_day")

        b09_al = b09.reindex(grid_idx)
        b10_al = b10.reindex(grid_idx)

        o10 = np.maximum(b10_al["O"].to_numpy(dtype=np.float64), 1e-12)
        h10 = b10_al["H"].to_numpy(dtype=np.float64)
        l10 = b10_al["L"].to_numpy(dtype=np.float64)
        c10 = b10_al["C"].to_numpy(dtype=np.float64)
        s09 = np.nan_to_num(b09_al["S"].to_numpy(dtype=np.float64), nan=0.0)
        s10 = np.nan_to_num(b10_al["S"].to_numpy(dtype=np.float64), nan=0.0)

        w_sp = 0.5 * np.maximum(0.0, np.maximum(s09, s10)) / np.where(np.isfinite(o10), o10, 1.0)
        rng_rel = np.maximum(0.0, (h10 - l10) / np.where(np.isfinite(o10), o10, 1.0))
        s11_half = 0.5 * np.maximum(0.0, s10) / np.where(np.isfinite(c10) & (c10 > 0), c10, 1.0)

        if not panel.registered_s32_conventions:
            # Ohne 10:00-NY-Kerze gilt wie im Panel die naechste vorhandene, sonst waere der Ausstieg kostenlos.
            has_bar = np.isfinite(b10_al["O"].to_numpy(dtype=np.float64))
            w_sp, rng_rel, s11_half, c10 = (
                fill_missing_bars(np.where(has_bar, values, np.nan)[:, None])[:, 0]
                for values in (w_sp, rng_rel, s11_half, c10)
            )

        worst_half_sp[:, j] = np.nan_to_num(w_sp, nan=0.0)
        range_10_11[:, j] = np.nan_to_num(rng_rel, nan=0.0)
        close_10_11[:, j] = pd.Series(c10).ffill().bfill().to_numpy(dtype=np.float64)
        sp_11ny[:, j] = np.nan_to_num(s11_half, nan=0.0)

    log_del_spot = orientations[None, :] * np.log(
        np.maximum(close_10_11[1:], 1e-12) / np.maximum(close_10_11[:-1], 1e-12)
    )
    delayed_spot_simple = np.where(panel.valid_mask, np.expm1(log_del_spot), 0.0)

    # Kausale BIS-Einzelzinsen zu jedem Entscheidungstag `panel.dates`
    left_df = pd.DataFrame({"decision_date": pd.to_datetime(panel.dates).astype("datetime64[ns]")})
    usd_df = bis_rates["USD"][["available_date", "annual_rate_pct"]].sort_values("available_date").copy()
    usd_df["available_date"] = usd_df["available_date"].astype("datetime64[ns]")
    usd_r = pd.merge_asof(
        left_df, usd_df, left_on="decision_date", right_on="available_date", direction="backward"
    )["annual_rate_pct"].to_numpy(dtype=np.float64)

    ccy_r_mat = np.zeros((T, n_ccy), dtype=np.float64)
    rollover_nights = np.zeros((T, n_ccy), dtype=np.float64)

    for j, ccy in enumerate(panel.currencies):
        r_df = bis_rates[ccy][["available_date", "annual_rate_pct"]].sort_values("available_date").copy()
        r_df["available_date"] = r_df["available_date"].astype("datetime64[ns]")
        ccy_r_mat[:, j] = pd.merge_asof(
            left_df, r_df, left_on="decision_date", right_on="available_date", direction="backward"
        )["annual_rate_pct"].to_numpy(dtype=np.float64)

        # Weekday-only settlement proxy: CAD T+1, other G10 currencies T+2.
        # Bank holidays can shift actual value dates and are not represented here.
        lag_b = 1 if ccy == "CAD" else 2
        val_dates = _spot_value_date(grid_days, settle_bday_lag=lag_b)
        nights = (val_dates[1:] - val_dates[:-1]).astype("timedelta64[D]").astype(np.float64)
        rollover_nights[:, j] = np.maximum(1.0, nights)

    return ExecutionMicrostructureArrays(
        worst_10_11_half_spread_rel=worst_half_sp[:-1],
        exec_10_11_range_rel=range_10_11[:-1],
        delayed_11ny_spot_simple_ret=delayed_spot_simple,
        delayed_11ny_half_spread_rel=sp_11ny[:-1],
        ccy_rate_pct=np.nan_to_num(ccy_r_mat, nan=0.0),
        usd_rate_pct=np.nan_to_num(usd_r, nan=0.0),
        spot_rollover_nights=rollover_nights,
        terminal_exit_half_spread_rel=worst_half_sp[-1],
        terminal_exit_delayed_half_spread_rel=sp_11ny[-1],
        terminal_exit_range_rel=range_10_11[-1],
    )
