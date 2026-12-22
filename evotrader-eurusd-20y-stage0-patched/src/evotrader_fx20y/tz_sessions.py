from __future__ import annotations

from dataclasses import dataclass
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd

NY_TZ = ZoneInfo("America/New_York")
LDN_TZ = ZoneInfo("Europe/London")

SESSION_LABELS: dict[int, str] = {
    0: "BLOCKED_ROLLOVER_WEEKEND",
    1: "S1_ASIA_PRE_LONDON",
    2: "S2_LONDON_OPEN",
    3: "S3_LDN_NY_OVERLAP",
    4: "S4_POST_LONDON_NY",
}


@dataclass(frozen=True)
class FXCalendarArrays:
    """Vorberechnete, DST-exakte Zeit-, Session- und Abwicklungs-Masken fuer H1-Kerzen."""

    fx_day_id: np.ndarray          # Eindeutige Tag-ID ab 17:00 America/New_York (int64)
    fx_h4_id: np.ndarray           # Eindeutige 4h-Block-ID ab 17:00 America/New_York (int64)
    fx_week_id: np.ndarray         # Eindeutige Handelswochen-ID ab Sonntag 17:00 NY (int64)
    bar_ldn_hour: np.ndarray       # Londoner Stunde bei Kerzen-Open (0..23, int8)
    decision_ldn_hour: np.ndarray  # Londoner Stunde bei Kerzen-Close = Fill Open[t+1] (0..23, int8)
    decision_ny_hour: np.ndarray   # New Yorker Stunde bei Kerzen-Close = Fill Open[t+1] (0..23, int8)
    session_id: np.ndarray         # 0=gesperrt, 1=Asia, 2=LondonOpen, 3=Overlap, 4=PostLondon (int8)
    session_ok: np.ndarray         # True wenn Neueinstieg zu Open[t+1] erlaubt (bool)
    friday_exit_mask: np.ndarray   # True ab Freitag 15:00 NY (stellt Positionen vor Wochenende glatt)
    swap_mult_bar: np.ndarray      # 1.0 auf Mo/Di/Do 16:00-17:00 NY, 3.0 am Mittwoch, sonst 0.0


def build_fx_calendar(index_utc: pd.DatetimeIndex) -> FXCalendarArrays:
    """
    Leitet rein deterministisch aus den UTC-Open-Zeitstempeln aller H1-Kerzen
    die exakten Londoner und New Yorker Handelszeiten inklusive Sommer-/Winterzeit ab.
    """
    if index_utc.tz is None:
        index_utc = index_utc.tz_localize("UTC")
    else:
        index_utc = index_utc.tz_convert("UTC")

    n = len(index_utc)
    close_utc = index_utc + pd.Timedelta(hours=1)

    # 1. Kerzen-Zugehoerigkeit zum 17:00-NY-Handelstag (fuer H4/D1-Aggregation & Swaps)
    bar_ny_wall = index_utc.tz_convert(NY_TZ).tz_localize(None)
    bar_ldn_wall = index_utc.tz_convert(LDN_TZ).tz_localize(None)
    bar_fx_shifted = bar_ny_wall - pd.Timedelta(hours=17)

    fx_day_id = (bar_fx_shifted.floor("1D").as_unit("ns").asi8 // 86_400_000_000_000).astype(np.int64)
    fx_h4_id = (bar_fx_shifted.floor("4h").as_unit("ns").asi8 // (4 * 3_600_000_000_000)).astype(np.int64)
    # Sonntag 17:00 NY hat in bar_fx_shifted Wochentag 6 -> +1 Tag schiebt Wochenstart exakt auf Montag 00:00
    week_anchor = (bar_fx_shifted + pd.Timedelta(days=1)).floor("1D")
    fx_week_id = ((week_anchor.as_unit("ns").asi8 // 86_400_000_000_000) // 7).astype(np.int64)

    bar_ny_dow = bar_ny_wall.dayofweek.to_numpy(dtype=np.int8)
    bar_ny_hour = bar_ny_wall.hour.to_numpy(dtype=np.int8)
    bar_ldn_hour = bar_ldn_wall.hour.to_numpy(dtype=np.int8)

    # Freitags ab 15:00 NY (Kerze 15:00..16:00 NY schliesst 1h vor Marktschluss) Positionen schliessen
    friday_exit_mask = ((bar_ny_dow == 4) & (bar_ny_hour >= 15)) | (bar_ny_dow == 5)

    # Rollover-Swap auf der Kerze 16:00..17:00 NY (Mittwoch = 3-fach wegen T+2 Spot-Valuta)
    swap_mult_bar = np.zeros(n, dtype=np.float64)
    is_rollover_bar = (bar_ny_hour == 16) & np.isin(bar_ny_dow, [0, 1, 2, 3, 6])
    swap_mult_bar[is_rollover_bar] = 1.0
    swap_mult_bar[(bar_ny_hour == 16) & (bar_ny_dow == 2)] = 3.0

    # 2. Entscheidungs-/Fill-Zeitpunkt (close_utc = Open[t+1]) fuer Session-Einteilung
    dec_ny_wall = close_utc.tz_convert(NY_TZ).tz_localize(None)
    dec_ldn_wall = close_utc.tz_convert(LDN_TZ).tz_localize(None)
    dec_fx_shifted = dec_ny_wall - pd.Timedelta(hours=17)

    dec_fx_dow = dec_fx_shifted.dayofweek.to_numpy(dtype=np.int8)   # 4, 5 = Wochenende geschlossen
    dec_fx_hour = dec_fx_shifted.hour.to_numpy(dtype=np.int8)       # 0..23 Stunden seit 17:00 NY
    dec_ldn_hour = dec_ldn_wall.hour.to_numpy(dtype=np.int8)
    dec_ny_hour = dec_ny_wall.hour.to_numpy(dtype=np.int8)

    # Rollover-Blackout 16:00..18:59 NY (dec_fx_hour in {23, 0, 1}) + Freitags-Neustopp ab 13:00 NY (dec_fx_hour >= 20)
    session_ok = (
        (~np.isin(dec_fx_dow, [4, 5]))
        & (~np.isin(dec_fx_hour, [0, 1, 23]))
        & (~((dec_fx_dow == 3) & (dec_fx_hour >= 20)))
    )

    session_id = np.zeros(n, dtype=np.int8)
    m_s2 = session_ok & (dec_fx_hour < 15) & (dec_ldn_hour >= 8) & (dec_ldn_hour < 16)
    m_s1 = session_ok & (dec_fx_hour < 15) & (~m_s2)
    m_s3 = session_ok & (dec_fx_hour >= 15) & (dec_ldn_hour < 16)
    m_s4 = session_ok & (dec_fx_hour >= 15) & (dec_ldn_hour >= 16)

    session_id[m_s1] = 1
    session_id[m_s2] = 2
    session_id[m_s3] = 3
    session_id[m_s4] = 4

    return FXCalendarArrays(
        fx_day_id=fx_day_id,
        fx_h4_id=fx_h4_id,
        fx_week_id=fx_week_id,
        bar_ldn_hour=bar_ldn_hour,
        decision_ldn_hour=dec_ldn_hour,
        decision_ny_hour=dec_ny_hour,
        session_id=session_id,
        session_ok=session_ok,
        friday_exit_mask=friday_exit_mask,
        swap_mult_bar=swap_mult_bar,
    )


def aggregate_ny17_htf(frame: pd.DataFrame, bucket_ids: np.ndarray, expected_bars: int) -> pd.DataFrame:
    """
    Aggregiert H1-Kerzen entlang der DST-bereinigten 17:00-NY-Bucket-IDs zu H4 (4) oder D1 (24).
    `close_ts` ist exakt das UTC-Ende der letzten enthaltenen H1-Kerze (`last_open_ts + 1h`).
    Unvollstaendige Rand- oder Luecken-Buckets werden verworfen.
    """
    work = frame[["O", "H", "L", "C", "real"]].copy()
    work["_ts"] = frame.index
    work["_bid"] = bucket_ids
    groups = work.groupby("_bid", sort=True)
    bars = groups.agg(
        O=("O", "first"),
        H=("H", "max"),
        L=("L", "min"),
        C=("C", "last"),
        real=("real", "sum"),
        count=("C", "size"),
        open_ts=("_ts", "first"),
        last_open_ts=("_ts", "last"),
    )
    bars["close_ts"] = bars["last_open_ts"] + pd.Timedelta(hours=1)
    valid = (bars["count"] == expected_bars) & (bars["real"] >= expected_bars)
    return bars.loc[valid].drop(columns=["last_open_ts"]).reset_index(drop=True)
