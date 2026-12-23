from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
import re
import numpy as np
import pandas as pd

_G10_PAIR = re.compile(r"(?:EUR|GBP|AUD|NZD|USD|CAD|CHF|JPY|NOK|SEK)(EUR|GBP|AUD|NZD|USD|CAD|CHF|JPY|NOK|SEK)")


# Der Offset zaehlt nur hinter einer Uhrzeit, sonst saehe das Datum "2024-01-10" wie ein Offset aus.
_EXPLICIT_OFFSET = re.compile(
    r"(?:Z|UTC|GMT|(?:T\d{2}|[T\s]\d{1,2}:?\d{2}(?::?\d{2}(?:[.,]\d+)?)?)\s?[+-]\d{2}(?::?\d{2})?)\s*$",
    re.IGNORECASE,
)


def _has_explicit_offset(raw: pd.Series, source: str) -> bool:
    """True, wenn die Zeitstempel ihre Zeitzone selbst nennen; gemischte Dateien sind nicht eindeutig."""
    if isinstance(raw.dtype, pd.DatetimeTZDtype):
        return True
    if pd.api.types.is_datetime64_any_dtype(raw.dtype):
        return False
    explicit = raw.astype(str).str.contains(_EXPLICIT_OFFSET)
    if explicit.any() and not explicit.all():
        raise ValueError(f"{source} mischt Zeitstempel mit und ohne Zeitzonenangabe.")
    return bool(explicit.all())


def server_time_to_utc(timestamps: np.ndarray, server_timezone: str) -> np.ndarray:
    """Rechnet Wanduhr-Sekunden der Broker-Serverzeit in echte Unix-Sekunden (UTC) um.

    "NY+7" ist die uebliche MT5-Serverzeit (Tageswechsel um 17:00 New York, US-Sommerzeit).
    """
    if server_timezone.upper() == "UTC":
        return timestamps
    wall_clock = pd.to_datetime(timestamps, unit="s")
    if server_timezone.upper() == "NY+7":
        wall_clock = wall_clock - pd.Timedelta(hours=7)
        server_timezone = "America/New_York"
    utc = wall_clock.tz_localize(server_timezone).tz_convert("UTC")
    seconds = (utc - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta("1s")
    return np.ascontiguousarray(np.asarray(seconds, dtype=np.int64))


def _require_plausible_pip_size(symbol: str, pip_size: float) -> None:
    """Bricht ab, wenn die Pip-Groesse eines G10-Paares um mehr als Faktor 10 daneben liegt."""
    match = _G10_PAIR.search(symbol.upper())
    if match is None:
        return
    expected = 0.01 if match.group(1) == "JPY" else 0.0001
    if not expected / 10.5 <= pip_size <= expected * 10.5:
        raise ValueError(
            f"pip_size={pip_size:g} passt nicht zu {match.group(0)} (erwartet etwa {expected:g}). "
            "Setze data.pip_size bzw. data.extra_train_pip_sizes je Zusatzpaar."
        )


def _normalize_numeric_timestamps_to_unix_sec(arr: np.ndarray) -> tuple[np.ndarray, bool]:
    """Konvertiert numerische Zeitstempel (s, ms, us, ns) zuverlaessig in Unix-Sekunden."""
    ts = arr.astype(np.int64)
    max_abs = int(np.max(np.abs(ts))) if len(ts) > 0 else 0
    if max_abs < 100_000_000:
        return np.ascontiguousarray(ts), False
    if max_abs >= 10**17:
        ts = ts // 1_000_000_000
    elif max_abs >= 10**14:
        ts = ts // 1_000_000
    elif max_abs >= 10**11:
        ts = ts // 1_000
    return np.ascontiguousarray(ts), True


def _is_headerless_ohlcv(first_line: str, separator: str) -> bool:
    """Detect fwbg's headerless timestamp + OHLC(V) rows without guessing from names."""
    values = [value.strip() for value in first_line.split(separator)]
    if len(values) not in (5, 6, 7):
        return False
    try:
        for value in values[1:5]:
            float(value)
    except ValueError:
        return False

    first = values[0]
    try:
        numeric_timestamp = float(first)
    except ValueError:
        parsed_timestamp = pd.to_datetime(first, utc=True, format="mixed", errors="coerce")
        return not pd.isna(parsed_timestamp)
    return abs(numeric_timestamp) >= 100_000_000


@dataclass(frozen=True)
class OHLCVDataset:
    timestamps: np.ndarray        # Unix-Sekunden (UTC) oder monotone Bar-Indizes
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume: np.ndarray
    spread_cost: np.ndarray | None = None  # Optionale halbe Spread-Kosten als relativer Preisanteil
    spread_is_constant: bool = False  # True: ein Gesamtwert fuer alle Kerzen statt Spread je Kerze
    has_utc_timestamps: bool = True
    symbol: str = "SYNTH"

    @property
    def n_bars(self) -> int:
        return int(len(self.close))

    def validate(self) -> None:
        arrays = (self.open, self.high, self.low, self.close, self.volume)
        lengths = {len(arr) for arr in arrays} | {len(self.timestamps)}
        if self.spread_cost is not None:
            lengths.add(len(self.spread_cost))
        if len(lengths) != 1:
            raise ValueError(f"Inkonsistente Array-Laengen im Datensatz ({self.symbol}): {lengths}")
        if self.n_bars < 50:
            raise ValueError(f"Datensatz zu kurz ({self.n_bars} Kerzen).")

        for name, arr in zip(("open", "high", "low", "close", "volume"), arrays):
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"NaN oder Inf in Spalte '{name}' gefunden.")

        if (
            np.any(self.open <= 0.0)
            or np.any(self.high <= 0.0)
            or np.any(self.low <= 0.0)
            or np.any(self.close <= 0.0)
        ):
            raise ValueError("Preise muessen strikt positiv (> 0) sein.")
        if np.any(self.volume < 0.0):
            raise ValueError("Volumen darf nicht negativ sein.")

        if self.spread_cost is not None:
            if not np.all(np.isfinite(self.spread_cost)) or np.any(self.spread_cost < 0.0):
                raise ValueError("spread_cost darf weder negativ noch NaN/Inf sein.")

        max_oc = np.maximum(self.open, self.close)
        min_oc = np.minimum(self.open, self.close)
        if np.any(self.high + 1e-12 < max_oc) or np.any(self.low - 1e-12 > min_oc):
            raise ValueError("Ungueltige OHLC-Geometrie (High < max(Open,Close) oder Low > min(Open,Close)).")

        if self.n_bars > 1 and np.any(np.diff(self.timestamps) <= 0):
            raise ValueError("Zeitstempel muessen strikt monoton steigend sortiert sein.")


def load_ohlcv_file(
    path: str | Path,
    pip_size: float = 0.0001,
    point_size: float = 0.0,
    server_timezone: str = "UTC",
) -> OHLCVDataset:
    """
    Laedt Standard-CSV/Parquet-Dateien sowie MetaTrader-4/5-Exporte
    (<DATE>, <TIME>, <OPEN>, <HIGH>, <LOW>, <CLOSE>, <TICKVOL>, <SPREAD>).
    `server_timezone` gibt an, in welcher Zeitzone die Kerzenstempel der Datei stehen. Stempel mit eigener
    Zeitzonenangabe (`Z`, `+02:00`) sind schon eindeutig und werden nicht noch einmal umgerechnet.
    """
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Marktdaten-Datei nicht gefunden: {file_path}")

    suffix = file_path.suffix.lower()
    if suffix == ".parquet":
        df = pd.read_parquet(file_path)
    else:
        with file_path.open("r", encoding="utf-8", errors="replace") as fh:
            first_line = fh.readline()
        if "\t" in first_line and "," not in first_line:
            sep = "\t"
        elif ";" in first_line and "," not in first_line:
            sep = ";"
        else:
            sep = ","
        header = None if _is_headerless_ohlcv(first_line, sep) else "infer"
        df = pd.read_csv(file_path, sep=sep, header=header)
        if header is None:
            columns = ["timestamp", "open", "high", "low", "close", "volume", "spread"]
            df.columns = columns[: len(df.columns)]

    norm_map = {col: col.strip().strip("<>").strip().lower() for col in df.columns}
    df = df.rename(columns=norm_map)

    # fwbg CSVs use T,O,H,L,C,V; normalize those names at the file boundary so
    # the rest of the loader and the domain dataset keep one canonical schema.
    fwbg_column_names = {
        "t": "timestamp",
        "o": "open",
        "h": "high",
        "l": "low",
        "c": "close",
        "v": "volume",
    }
    df = df.rename(
        columns={key: value for key, value in fwbg_column_names.items() if key in df.columns}
    )

    if "volume" not in df.columns:
        if "tickvol" in df.columns:
            df["volume"] = df["tickvol"]
        elif "tick_volume" in df.columns:
            df["volume"] = df["tick_volume"]
        elif "vol" in df.columns:
            df["volume"] = df["vol"]
        else:
            df["volume"] = 0.0

    required = ("open", "high", "low", "close", "volume")
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Fehlende Pflichtspalten in {file_path.name}: {missing}")

    has_utc_ts = False
    convert_server_time = server_timezone.upper() != "UTC"
    if "date" in df.columns and "time" in df.columns and "timestamp" not in df.columns:
        dt_str = df["date"].astype(str).str.strip() + " " + df["time"].astype(str).str.strip()
        convert_server_time = convert_server_time and not _has_explicit_offset(dt_str, file_path.name)
        parsed_dt = pd.to_datetime(dt_str, utc=True, format="mixed")
        df["_ts_sec"] = (parsed_dt - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta("1s")
        df = df.sort_values("_ts_sec").drop_duplicates(subset=["_ts_sec"], keep="last").reset_index(drop=True)
        timestamps = np.ascontiguousarray(df["_ts_sec"].to_numpy(dtype=np.int64))
        has_utc_ts = True
    else:
        ts_col = next(
            (c for c in ("timestamp", "datetime", "open_time", "time", "date") if c in df.columns),
            None,
        )
        if ts_col is not None:
            raw_ts = df[ts_col]
            if pd.api.types.is_numeric_dtype(raw_ts.dtype):
                df = df.sort_values(ts_col).drop_duplicates(subset=[ts_col], keep="last").reset_index(drop=True)
                timestamps, has_utc_ts = _normalize_numeric_timestamps_to_unix_sec(
                    df[ts_col].to_numpy()
                )
            else:
                convert_server_time = convert_server_time and not _has_explicit_offset(raw_ts, file_path.name)
                parsed_dt = pd.to_datetime(raw_ts, utc=True, format="mixed")
                df["_ts_sec"] = (parsed_dt - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta("1s")
                df = df.sort_values("_ts_sec").drop_duplicates(subset=["_ts_sec"], keep="last").reset_index(drop=True)
                timestamps = np.ascontiguousarray(df["_ts_sec"].to_numpy(dtype=np.int64))
                has_utc_ts = True
        else:
            timestamps = np.arange(len(df), dtype=np.int64)
            has_utc_ts = False

    if has_utc_ts and convert_server_time:
        timestamps = server_time_to_utc(timestamps, server_timezone)

    close_arr = np.ascontiguousarray(df["close"].to_numpy(dtype=np.float64))

    spread_cost: np.ndarray | None = None
    spread_is_constant = False
    if "spread_bps" in df.columns:
        raw_bps = np.maximum(0.0, df["spread_bps"].to_numpy(dtype=np.float64))
        spread_cost = np.ascontiguousarray(0.5 * raw_bps * 1e-4)
    elif "spread_pips" in df.columns:
        _require_plausible_pip_size(file_path.stem, pip_size)
        raw_pips = np.maximum(0.0, df["spread_pips"].to_numpy(dtype=np.float64))
        spread_cost = np.ascontiguousarray(0.5 * (raw_pips * pip_size) / np.maximum(close_arr, 1e-12))
    elif "spread" in df.columns:
        eff_point = point_size if point_size > 0.0 else (pip_size * 0.1)
        _require_plausible_pip_size(file_path.stem, eff_point * 10.0)
        raw_pts = np.maximum(0.0, df["spread"].to_numpy(dtype=np.float64))
        spread_cost = np.ascontiguousarray(0.5 * (raw_pts * eff_point) / np.maximum(close_arr, 1e-12))

    # fwbg's Dukascopy downloader writes the conservative absolute-price
    # spread estimate to a sibling *.quality.json file, not into each CSV row.
    # Use it when the CSV itself has no spread column; the regular fee_rate
    # remains the fallback when the sidecar has no spread estimate.
    if spread_cost is None:
        quality_path = file_path.with_suffix(".quality.json")
        if quality_path.is_file():
            try:
                quality = json.loads(quality_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise ValueError(
                    f"Ungueltige fwbg-Qualitaetsdatei {quality_path}: {exc}"
                ) from exc
            if not isinstance(quality, dict):
                raise ValueError(
                    f"fwbg-Qualitaetsdatei {quality_path} muss ein JSON-Objekt enthalten."
                )
            spread_p90 = quality.get("spread_p90")
            if spread_p90 is not None:
                spread_price = float(spread_p90)
                if not np.isfinite(spread_price) or spread_price < 0.0:
                    raise ValueError(
                        f"spread_p90 in {quality_path} muss endlich und nicht-negativ sein."
                    )
                spread_cost = np.ascontiguousarray(
                    0.5 * spread_price / np.maximum(close_arr, 1e-12)
                )
                spread_is_constant = True

    dataset = OHLCVDataset(
        timestamps=timestamps,
        open=np.ascontiguousarray(df["open"].to_numpy(dtype=np.float64)),
        high=np.ascontiguousarray(df["high"].to_numpy(dtype=np.float64)),
        low=np.ascontiguousarray(df["low"].to_numpy(dtype=np.float64)),
        close=close_arr,
        volume=np.ascontiguousarray(df["volume"].to_numpy(dtype=np.float64)),
        spread_cost=spread_cost,
        spread_is_constant=spread_is_constant,
        has_utc_timestamps=has_utc_ts,
        symbol=file_path.stem.upper(),
    )
    dataset.validate()
    return dataset
