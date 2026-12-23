from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from zoneinfo import ZoneInfo
import math
import numpy as np
import pandas as pd

NY_TZ = ZoneInfo("America/New_York")
HOLDOUT_CUTOFF_EXCLUSIVE_UTC = pd.Timestamp("2025-07-01T00:00:00Z")

# 7 liquide G10-Ausfuehrungspaare, alle einheitlich normiert auf `Nicht-USD / USD`
EXEC_PAIRS: tuple[tuple[str, str, int], ...] = (
    ("EURUSD", "EUR", +1),
    ("GBPUSD", "GBP", +1),
    ("AUDUSD", "AUD", +1),
    ("NZDUSD", "NZD", +1),
    ("USDCAD", "CAD", -1),
    ("USDCHF", "CHF", -1),
    ("USDJPY", "JPY", -1),
)

SAFE_HAVEN_STRESS_PAIRS: tuple[str, ...] = (
    "USDJPY", "EURJPY", "AUDJPY", "GBPJPY", "USDCHF", "EURCHF"
)

CURRENCY_FEATURE_NAMES: tuple[str, ...] = (
    "f0_carry_cs",
    "f1_rate_mom_60d",
    "f2_price_mom_20d",
    "f3_price_mom_60d",
    "f4_tff_inst_flow_4w",
    "f5_tff_lev_crowd_z",
)


@dataclass(frozen=True)
class Daily10NYPanel:
    dates: np.ndarray               # datetime64[D] Array der Handelstage (T,)
    exec_ts_utc: np.ndarray         # Unix-Sekunden der 10:00-NY-Ausfuehrungskerze (T,)
    currencies: tuple[str, ...]     # ('EUR', 'GBP', 'AUD', 'NZD', 'CAD', 'CHF', 'JPY')
    pair_names: tuple[str, ...]     # ('EURUSD', 'GBPUSD', ...)
    features: np.ndarray            # (T, C, 6) kausale Features vor 10:00 NY
    stress_gate: np.ndarray         # (T,) globaler Safe-Haven-Volatilitaetsstress vor 10:00 NY
    valid_mask: np.ndarray          # (T, C) bool: Paar an Tag t handelbar & alle Features endlich
    spot_simple_ret: np.ndarray     # (T, C) einfache Spot-Rendite `exp(orient * log(open_{t+1}/open_t)) - 1`
    carry_simple_ret: np.ndarray    # (T, C) `carry_diff_pct / 100 * delta_days / 365`
    half_spread_rel: np.ndarray     # (T, C) `0.5 * S_10ny / open_10ny` (einseitige Spread-Kosten)
    delta_days: np.ndarray          # (T,) Kalendertage bis zum naechsten Handelstag `t -> t+1`
    registered_s32_conventions: bool = False  # True: alte Maske, siehe `build_daily_10ny_panel`


def _psi(x: np.ndarray | pd.Series) -> np.ndarray:
    return np.tanh(np.asarray(x, dtype=np.float64) / 2.5)


def next_available_bars(bars: pd.DataFrame, grid: pd.DatetimeIndex, required: list[str]) -> pd.DataFrame:
    """Liefert je Rastertag die erste Kerze ab diesem Tag, auch wenn deren Tag selbst nicht im Raster liegt."""
    return bars.dropna(subset=required).reindex(grid, method="bfill")


def _read_cutoff_bounded_h1_csv(
    csv_path: Path,
    cutoff_utc: pd.Timestamp,
    chunksize: int = 200_000,
) -> pd.DataFrame:
    """Discard post-cutoff H1 rows while their price fields are still strings."""
    cutoff = pd.Timestamp(cutoff_utc)
    cutoff = cutoff.tz_localize("UTC") if cutoff.tzinfo is None else cutoff.tz_convert("UTC")
    max_open = cutoff - pd.Timedelta(hours=1)
    max_day = max_open.strftime("%Y-%m-%d")
    columns = ("T", "O", "H", "L", "C", "S")
    accepted: list[pd.DataFrame] = []

    for chunk in pd.read_csv(
        csv_path,
        usecols=lambda name: name in columns,
        dtype=str,
        chunksize=chunksize,
    ):
        if "T" not in chunk:
            raise ValueError(f"H1-Datei enthaelt keine T-Zeitspalte: {csv_path}")
        day = chunk["T"].str.slice(0, 10)
        before_day = day < max_day
        boundary_day = day == max_day
        keep = before_day.copy()
        if boundary_day.any():
            boundary_ts = pd.to_datetime(chunk.loc[boundary_day, "T"], utc=True, errors="raise")
            keep.loc[boundary_day] = boundary_ts <= max_open

        if not keep.any():
            continue

        bounded = chunk.loc[keep].copy()
        bounded["ts_utc"] = pd.to_datetime(bounded["T"], utc=True, errors="raise")
        bounded = bounded.loc[bounded["ts_utc"] + pd.Timedelta(hours=1) <= cutoff].copy()
        for column in ("O", "H", "L", "C", "S"):
            if column in bounded:
                bounded[column] = pd.to_numeric(bounded[column], errors="raise")
        accepted.append(bounded)

    if not accepted:
        return pd.DataFrame(
            {
                "T": pd.Series(dtype="object"),
                "O": pd.Series(dtype="float64"),
                "H": pd.Series(dtype="float64"),
                "L": pd.Series(dtype="float64"),
                "C": pd.Series(dtype="float64"),
                "ts_utc": pd.Series(dtype="datetime64[ns, UTC]"),
            }
        )

    return (
        pd.concat(accepted, ignore_index=True)
        .sort_values("ts_utc")
        .drop_duplicates("ts_utc", keep="last")
        .reset_index(drop=True)
    )


def _extract_10ny_daily_series(
    csv_path: Path,
    cutoff_utc: pd.Timestamp = HOLDOUT_CUTOFF_EXCLUSIVE_UTC,
    shock_after_utc: pd.Timestamp | None = None,
    shock_mult: float = 1.15,
    keep_bars_without_window: bool = False,
) -> pd.DataFrame:
    """
    Aggregiert H1-Dukascopy-Daten strikt kausal auf das `10:00 America/New_York`-Entscheidungsraster:
    - Fuer jeden Handelstag `d` umfasst das abgeschlossene Vor-Entscheidungsfenster `[10:00 NY Vortag, 10:00 NY Tag d)`,
      dessen letzte H1-Kerze (`09:00..10:00 NY`) exakt um `10:00:00 NY` schliesst (`pre10_close`, `pre10_high`, `pre10_low`).
    - Die Ausfuehrung erfolgt zu `exec_open = O` und `exec_spread = S` der Kerze `10:00..11:00 NY` an Tag `d`.
    Dadurch fliesst KEINE Information ab `10:00:00 NY` in die Features von Tag `d` ein!

    `keep_bars_without_window=True` behaelt echte Ausfuehrungskerzen auch dann, wenn ihr Vor-Entscheidungsfenster
    zu wenige Kerzen hat; die `pre10_*`-Spalten bleiben dort leer.
    """
    df = _read_cutoff_bounded_h1_csv(csv_path, cutoff_utc)

    if shock_after_utc is not None:
        m_sh = df["ts_utc"] >= shock_after_utc
        for col in ("O", "H", "L", "C"):
            df.loc[m_sh, col] = df.loc[m_sh, col].astype(np.float64) * shock_mult
        if "S" in df.columns:
            df.loc[m_sh, "S"] = df.loc[m_sh, "S"].astype(np.float64) * 4.0

    ny_local = df["ts_utc"].dt.tz_convert(NY_TZ).dt.tz_localize(None)
    df["ny_local"] = ny_local

    # Vor-10:00-NY-Fenster: `ny_local - 10h` verschiebt `[10:00 NY d-1 .. 09:00 NY d]` auf denselben Bucket,
    # dessen Abschluss-Tag `d = (ny_local - 10h).floor('D') + 1 Tag` ist!
    pre10_day = (ny_local - pd.Timedelta(hours=10)).dt.floor("D") + pd.Timedelta(days=1)
    df["decision_date"] = pre10_day

    pre_grp = df.groupby("decision_date", sort=True).agg(
        pre10_high=("H", "max"),
        pre10_low=("L", "min"),
        pre10_close=("C", "last"),
        pre10_bars=("C", "size"),
    )
    # Entferne flache Wochenend-/Platzhalter-Fenster
    pre_grp = pre_grp.loc[(pre_grp["pre10_bars"] >= 16) & (pre_grp["pre10_high"] > pre_grp["pre10_low"])].copy()

    # Exakte 10:00-NY-Ausfuehrungskerze an Wochentagen Montag..Freitag (0..4)
    is_10ny = (ny_local.dt.hour == 10) & (ny_local.dt.minute == 0) & (ny_local.dt.day_of_week < 5)
    exec_rows = df.loc[is_10ny].copy()
    exec_rows["exec_date"] = exec_rows["ny_local"].dt.floor("D")
    if "S" not in exec_rows.columns:
        exec_rows["S"] = 0.00010
    exec_df = exec_rows.set_index("exec_date")[["ts_utc", "O", "S"]].rename(
        columns={"ts_utc": "exec_ts_utc", "O": "exec_open", "S": "exec_spread"}
    )
    exec_df = exec_df[~exec_df.index.duplicated(keep="last")]

    joined = exec_df.join(pre_grp, how="left" if keep_bars_without_window else "inner").sort_index()
    return joined


def _compute_safe_haven_stress(
    dukascopy_dir: Path,
    target_dates: pd.DatetimeIndex,
    cutoff_utc: pd.Timestamp = HOLDOUT_CUTOFF_EXCLUSIVE_UTC,
    shock_after_utc: pd.Timestamp | None = None,
) -> np.ndarray:
    """
    Misst vor 10:00 NY das logarithmische Volatilitaets-Verhaeltnis `ln(ATR_5d / ATR_60d)`
    ueber die verfuegbaren JPY- und CHF-Safe-Haven-Paare (`g_t in (-1, 1)`).
    """
    ratios = []
    for pair in SAFE_HAVEN_STRESS_PAIRS:
        p = dukascopy_dir / f"{pair}_HOUR_1.csv"
        if not p.is_file():
            continue
        d = _extract_10ny_daily_series(p, cutoff_utc=cutoff_utc, shock_after_utc=shock_after_utc)
        prev_c = d["pre10_close"].shift(1)
        tr = pd.concat(
            [
                (d["pre10_high"] - d["pre10_low"]).abs(),
                (d["pre10_high"] - prev_c).abs(),
                (d["pre10_low"] - prev_c).abs(),
            ],
            axis=1,
        ).max(axis=1)
        atr5 = tr.ewm(span=5, adjust=False, min_periods=5).mean()
        atr60 = tr.ewm(span=60, adjust=False, min_periods=30).mean()
        log_r = np.log((atr5 + 1e-12) / (atr60 + 1e-12))
        ratios.append(log_r.reindex(target_dates).ffill(limit=3))

    if not ratios:
        return np.zeros(len(target_dates), dtype=np.float64)
    mean_log_r = pd.concat(ratios, axis=1).mean(axis=1, skipna=True).fillna(0.0).to_numpy(dtype=np.float64)
    return _psi(2.5 * mean_log_r)


def build_daily_10ny_panel(
    dukascopy_dir: Path,
    bis_rates: dict[str, pd.DataFrame],
    cftc_tff: dict[str, pd.DataFrame],
    start_date: str = "2007-01-01",
    cutoff_utc: pd.Timestamp = HOLDOUT_CUTOFF_EXCLUSIVE_UTC,
    include_nzd: bool = True,
    min_active_currencies: int = 6,
    shock_after_utc: pd.Timestamp | None = None,
    registered_s32_conventions: bool = False,
) -> Daily10NYPanel:
    """
    Erzeugt das vollstaendige, Dollar-neutrale `10:00 America/New_York`-Tagespanel fuer S-0032.
    Alle Renditen und Features sind einheitlich in Richtung `Nicht-USD / USD` orientiert.

    Fehlt einem Paar an Tag `t+1` die Ausfuehrungskerze, laesst sich das an Tag `t` nicht wissen: Das Paar
    bleibt handelbar, und die Position wird zum naechsten vorhandenen Open und Spread aufgeloest.
    `registered_s32_conventions=True` stellt die alte Regel der registrierten Studien wieder her. Sie sperrte
    das Paar schon an Tag `t` und schloss Positionen in gesperrten Paaren ohne Spread.

    Am letzten Tag gibt es keine spaetere Kerze. Fehlt dort ein Paar, bricht der Aufbau mit `ValueError` ab.
    """
    active_specs = [sp for sp in EXEC_PAIRS if (include_nzd or sp[1] != "NZD")]
    pair_names = tuple(sp[0] for sp in active_specs)
    currencies = tuple(sp[1] for sp in active_specs)
    orientations = np.array([sp[2] for sp in active_specs], dtype=np.float64)
    n_ccy = len(active_specs)

    pair_dailies: dict[str, pd.DataFrame] = {}
    date_sets = []
    for pair, ccy, _ in active_specs:
        csv_p = dukascopy_dir / f"{pair}_HOUR_1.csv"
        if not csv_p.is_file():
            raise FileNotFoundError(f"Fehlende Dukascopy-H1-Datei: {csv_p}")
        d = _extract_10ny_daily_series(
            csv_p,
            cutoff_utc=cutoff_utc,
            shock_after_utc=shock_after_utc,
            keep_bars_without_window=not registered_s32_conventions,
        )
        d = d.loc[d.index >= pd.Timestamp(start_date)]
        pair_dailies[ccy] = d
        date_sets.append(set(d.index[d["pre10_bars"].notna()]))

    # Behalte alle Handelstage, an denen mindestens `min_active_currencies` eine echte 10:00-NY-Kerze besitzen
    all_dates = sorted(set().union(*date_sets))
    valid_dates = [
        dt for dt in all_dates
        if sum(dt in dates for dates in date_sets) >= min(min_active_currencies, n_ccy)
    ]
    if len(valid_dates) < 120:
        raise ValueError(f"Zu wenige gemeinsame 10:00-NY-Handelstage gefunden: {len(valid_dates)}")

    grid = pd.DatetimeIndex(valid_dates)
    # Letzter Tag im Grid hat keinen `t+1`-Exit innerhalb des Pre-Holdouts -> wir brauchen `T - 1` Entscheidungszeilen
    n_full = len(grid)

    exec_open_mat = np.full((n_full, n_ccy), np.nan, dtype=np.float64)
    exec_sp_mat = np.full((n_full, n_ccy), np.nan, dtype=np.float64)
    pre10_c_mat = np.full((n_full, n_ccy), np.nan, dtype=np.float64)
    exit_open_mat = np.full((n_full, n_ccy), np.nan, dtype=np.float64)
    exit_sp_mat = np.full((n_full, n_ccy), np.nan, dtype=np.float64)
    exec_ts_vec = np.zeros(n_full, dtype=np.int64)

    for j, (_, ccy, _) in enumerate(active_specs):
        sub = pair_dailies[ccy].reindex(grid)
        exec_open_mat[:, j] = sub["exec_open"].to_numpy(dtype=np.float64)
        exec_sp_mat[:, j] = np.maximum(0.0, sub["exec_spread"].to_numpy(dtype=np.float64))
        pre10_c_mat[:, j] = sub["pre10_close"].to_numpy(dtype=np.float64)
        exit_bars = next_available_bars(pair_dailies[ccy], grid, ["exec_open", "exec_spread"])
        exit_open_mat[:, j] = exit_bars["exec_open"].to_numpy(dtype=np.float64)
        exit_sp_mat[:, j] = np.maximum(0.0, exit_bars["exec_spread"].to_numpy(dtype=np.float64))
        ts_valid = sub["exec_ts_utc"].dropna()
        if len(ts_valid):
            # Fuelle den gemeinsamen UTC-Zeitstempel fuer diesen Handelstag
            idx_pos = np.searchsorted(grid, ts_valid.index)
            exec_ts_vec[idx_pos] = (pd.DatetimeIndex(ts_valid).as_unit("ns").asi8 // 1_000_000_000)

    # Kausaler As-of-Join fuer BIS-Tageszinsen & CFTC-TFF auf das Tagesraster `grid`
    left_df = pd.DataFrame({"decision_date": grid.astype("datetime64[ns]")})

    usd_rates_df = bis_rates["USD"][["available_date", "annual_rate_pct"]].sort_values("available_date").copy()
    if shock_after_utc is not None:
        sh_d = shock_after_utc.tz_convert(NY_TZ).tz_localize(None).floor("D")
        usd_rates_df.loc[usd_rates_df["available_date"] > sh_d, "annual_rate_pct"] += 5.0
    usd_rates_df["available_date"] = usd_rates_df["available_date"].astype("datetime64[ns]")
    usd_r = pd.merge_asof(
        left_df, usd_rates_df, left_on="decision_date", right_on="available_date", direction="backward"
    )["annual_rate_pct"].to_numpy(dtype=np.float64)

    carry_diff_mat = np.full((n_full, n_ccy), np.nan, dtype=np.float64)
    rate_mom60_raw = np.full((n_full, n_ccy), np.nan, dtype=np.float64)
    pmom20_raw = np.full((n_full, n_ccy), np.nan, dtype=np.float64)
    pmom60_raw = np.full((n_full, n_ccy), np.nan, dtype=np.float64)
    tff_flow_raw = np.full((n_full, n_ccy), np.nan, dtype=np.float64)
    tff_crowd_raw = np.full((n_full, n_ccy), np.nan, dtype=np.float64)

    for j, (_, ccy, orient) in enumerate(active_specs):
        # 1. Zinsdifferenz `r_ccy - r_USD` (immer in Richtung Nicht-USD minus USD!)
        r_df = bis_rates[ccy][["available_date", "annual_rate_pct"]].sort_values("available_date").copy()
        if shock_after_utc is not None:
            sh_d = shock_after_utc.tz_convert(NY_TZ).tz_localize(None).floor("D")
            r_df.loc[r_df["available_date"] > sh_d, "annual_rate_pct"] -= 4.0
        r_df["available_date"] = r_df["available_date"].astype("datetime64[ns]")
        ccy_r = pd.merge_asof(
            left_df, r_df, left_on="decision_date", right_on="available_date", direction="backward"
        )["annual_rate_pct"].to_numpy(dtype=np.float64)

        cdiff = ccy_r - usd_r
        carry_diff_mat[:, j] = cdiff

        cdiff_s = pd.Series(cdiff, index=grid)
        d60 = cdiff_s - cdiff_s.shift(60)
        sd60 = d60.rolling(252, min_periods=60).std().fillna(0.25)
        rate_mom60_raw[:, j] = (d60 / np.maximum(sd60, 0.15)).to_numpy(dtype=np.float64)

        # 2. Preis-Momentum bis `pre10_close` (09:00..10:00 NY Close), normiert auf Nicht-USD / USD
        c_s = pd.Series(pre10_c_mat[:, j], index=grid).ffill(limit=2)
        log_c = float(orient) * np.log(np.maximum(c_s, 1e-12))
        d_ret = log_c.diff()
        vol60 = d_ret.rolling(60, min_periods=30).std().replace(0.0, np.nan)
        pmom20_raw[:, j] = ((log_c - log_c.shift(20)) / (vol60 * math.sqrt(20.0) + 1e-8)).to_numpy(dtype=np.float64)
        pmom60_raw[:, j] = ((log_c - log_c.shift(60)) / (vol60 * math.sqrt(60.0) + 1e-8)).to_numpy(dtype=np.float64)

        # 3. Disaggregierte CFTC-TFF-Features
        t_df = cftc_tff[ccy][["available_date", "tff_inst_flow_4w_z", "tff_lev_crowd_z"]].sort_values("available_date").copy()
        if shock_after_utc is not None:
            sh_d = shock_after_utc.tz_convert(NY_TZ).tz_localize(None).floor("D")
            t_df.loc[t_df["available_date"] > sh_d, "tff_lev_crowd_z"] += 10.0
        t_df["available_date"] = t_df["available_date"].astype("datetime64[ns]")
        t_joined = pd.merge_asof(
            left_df,
            t_df,
            left_on="decision_date",
            right_on="available_date",
            direction="backward",
            tolerance=pd.Timedelta(days=28),
        )
        tff_flow_raw[:, j] = t_joined["tff_inst_flow_4w_z"].to_numpy(dtype=np.float64)
        tff_crowd_raw[:, j] = t_joined["tff_lev_crowd_z"].to_numpy(dtype=np.float64)

    # Querschnitts-Zentrierung je Tag t (ohne Zukunftszugriff!)
    def _cs_zscore(mat: np.ndarray) -> np.ndarray:
        out = np.full_like(mat, np.nan)
        has_any = np.isfinite(mat).any(axis=1)
        if np.any(has_any):
            sub = mat[has_any]
            mu = np.nanmean(sub, axis=1, keepdims=True)
            sd = np.nanstd(sub, axis=1, keepdims=True)
            out[has_any] = (sub - mu) / np.maximum(sd, 0.25)
        return out

    def _cs_demean(mat: np.ndarray) -> np.ndarray:
        out = np.full_like(mat, np.nan)
        has_any = np.isfinite(mat).any(axis=1)
        if np.any(has_any):
            sub = mat[has_any]
            mu = np.nanmean(sub, axis=1, keepdims=True)
            out[has_any] = sub - mu
        return out

    f0 = _psi(_cs_zscore(carry_diff_mat))
    f1 = _psi(_cs_demean(rate_mom60_raw))
    f2 = _psi(_cs_demean(pmom20_raw))
    f3 = _psi(_cs_demean(pmom60_raw))
    f4 = _psi(_cs_demean(tff_flow_raw))
    f5 = _psi(tff_crowd_raw)  # Crowding behaelt seinen absoluten Zeitreihen-Nullpunkt (0 = neutral, +-1 = extrem ueberfuellt)

    feat_full = np.stack([f0, f1, f2, f3, f4, f5], axis=-1)  # (n_full, n_ccy, 6)
    stress_full = _compute_safe_haven_stress(
        dukascopy_dir, grid, cutoff_utc=cutoff_utc, shock_after_utc=shock_after_utc
    )

    # 1-Schritt-Halteertraege von Tag `t` (10:00 NY) bis Tag `t + 1` (10:00 NY) -> Laenge `T = n_full - 1`
    T = n_full - 1
    delta_days = ((grid[1:] - grid[:-1]).total_seconds() / 86400.0).to_numpy(dtype=np.float64)
    delta_days = np.maximum(1.0, np.round(delta_days))

    half_sp_mat = 0.5 * exec_sp_mat / np.maximum(exec_open_mat, 1e-12)
    tradable = np.isfinite(exec_open_mat[:-1]) & np.isfinite(half_sp_mat[:-1])
    if registered_s32_conventions:
        tradable &= np.isfinite(exec_open_mat[1:])
    else:
        # Eine Kerze ohne vollstaendiges Vorfenster loest Positionen auf, begruendet aber kein neues Signal.
        tradable &= np.isfinite(pre10_c_mat[:-1])
        has_final_bar = np.isfinite(exec_open_mat[-1]) & np.isfinite(half_sp_mat[-1])
        if not has_final_bar.all():
            missing = ", ".join(pair for pair, ok in zip(pair_names, has_final_bar) if not ok)
            raise ValueError(f"Keine 10:00-NY-Schlusskerze am {grid[-1].date()} fuer: {missing}")
        exec_open_mat = exit_open_mat
        half_sp_mat = 0.5 * exit_sp_mat / np.maximum(exit_open_mat, 1e-12)

    log_spot = orientations[None, :] * np.log(
        np.maximum(exec_open_mat[1:], 1e-12) / np.maximum(exec_open_mat[:-1], 1e-12)
    )
    spot_simple = np.expm1(log_spot)
    carry_simple = (carry_diff_mat[:-1] / 100.0) * (delta_days[:, None] / 365.0)
    half_sp_rel = half_sp_mat[:-1]

    valid_step = (
        tradable
        & np.isfinite(spot_simple)
        & np.isfinite(carry_simple)
        & np.isfinite(feat_full[:-1]).all(axis=-1)
    )

    # Ersetze NaNs in inaktiven Zellen durch 0.0, damit Numba-Schleifen NaN-frei laufen (`valid_mask` sperrt sie)
    feat_clean = np.where(valid_step[:, :, None], feat_full[:-1], 0.0)
    spot_clean = np.where(valid_step, spot_simple, 0.0)
    carry_clean = np.where(valid_step, carry_simple, 0.0)
    charge_spread = valid_step if registered_s32_conventions else np.isfinite(half_sp_rel)
    sp_clean = np.where(charge_spread, half_sp_rel, 0.0)

    return Daily10NYPanel(
        dates=grid[:-1].values.astype("datetime64[D]"),
        exec_ts_utc=np.ascontiguousarray(exec_ts_vec[:-1], dtype=np.int64),
        currencies=currencies,
        pair_names=pair_names,
        features=np.ascontiguousarray(feat_clean, dtype=np.float64),
        stress_gate=np.ascontiguousarray(stress_full[:-1], dtype=np.float64),
        valid_mask=np.ascontiguousarray(valid_step, dtype=np.bool_),
        spot_simple_ret=np.ascontiguousarray(spot_clean, dtype=np.float64),
        carry_simple_ret=np.ascontiguousarray(carry_clean, dtype=np.float64),
        half_spread_rel=np.ascontiguousarray(sp_clean, dtype=np.float64),
        delta_days=np.ascontiguousarray(delta_days, dtype=np.float64),
        registered_s32_conventions=registered_s32_conventions,
    )
