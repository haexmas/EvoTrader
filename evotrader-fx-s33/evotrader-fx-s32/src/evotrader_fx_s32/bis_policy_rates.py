from __future__ import annotations

import csv
import io
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd

from evotrader_fx_s32.macro_common import HOLDOUT_CUTOFF_EXCLUSIVE, _http_get_bytes


# 8 G10-Waehrungsraeume fuer BIS WS_CBPOL (taegliche Zentralbank-Leitzinsen)
BIS_AREA_MAP: dict[str, str] = {
    "USD": "US",
    "EUR": "XM",
    "GBP": "GB",
    "JPY": "JP",
    "AUD": "AU",
    "CAD": "CA",
    "CHF": "CH",
    "NZD": "NZ",
}
AREA_TO_CCY: dict[str, str] = {v: k for k, v in BIS_AREA_MAP.items()}

# Standard-Endpunkte des BIS Data Portals (zu pruefen bei Portal-Updates; lokaler CSV/ZIP-Drop-in wird vorrangig genutzt)
def build_bis_candidate_urls(cutoff_exclusive: pd.Timestamp) -> tuple[str, ...]:
    end_period = (pd.Timestamp(cutoff_exclusive) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    series = "D.US+XM+GB+JP+AU+CA+CH+NZ"
    return (
        "https://stats.bis.org/api/v2/data/dataflow/BIS/WS_CBPOL/1.0/"
        f"{series}?startPeriod=2005-01-01&endPeriod={end_period}&format=csv",
        "https://stats.bis.org/api/v1/data/WS_CBPOL/"
        f"{series}?startPeriod=2005-01-01&endPeriod={end_period}&format=csv",
        "https://data.bis.org/static/bulk/WS_CBPOL_csv_flat.zip",
        "https://data.bis.org/static/bulk/WS_CBPOL_csv_col.zip",
    )


BIS_CANDIDATE_URLS: tuple[str, ...] = build_bis_candidate_urls(HOLDOUT_CUTOFF_EXCLUSIVE)


def _bis_cache_covers_cutoff(
    frames: dict[str, pd.DataFrame], cutoff_exclusive: pd.Timestamp
) -> bool:
    if pd.Timestamp(cutoff_exclusive) <= HOLDOUT_CUTOFF_EXCLUSIVE:
        return True
    required_last_available = pd.Timestamp(cutoff_exclusive) - pd.Timedelta(days=15)
    return all(
        ccy in frames
        and not frames[ccy].empty
        and pd.to_datetime(frames[ccy]["available_date"]).max() >= required_last_available
        for ccy in BIS_AREA_MAP
    )


def compute_rate_available_date(obs_dates: pd.Series, calendar_lag_days: int = 8) -> pd.Series:
    """
    Date-level BIS availability buffer, set after the source's mid-week release cadence.

    The eight calendar days are deliberately conservative and are not an historical
    release-vintage reconstruction.
    """
    dt = pd.to_datetime(obs_dates).dt.tz_localize(None).dt.floor("D")
    return dt + pd.Timedelta(days=int(calendar_lag_days))


def parse_bis_cbpol_csv_bytes(
    raw_bytes: bytes,
    is_zip: bool = False,
    cutoff_exclusive: pd.Timestamp = HOLDOUT_CUTOFF_EXCLUSIVE,
    calendar_lag_days: int = 8,
) -> dict[str, pd.DataFrame]:
    """
    Parst alle drei ueblichen BIS-WS_CBPOL-Formate:
    1. SDMX-REST-CSV (`FREQ`, `REF_AREA`, `TIME_PERIOD`, `OBS_VALUE`)
    2. BIS-Bulk-Flat-CSV (`FREQ:Frequency`, `REF_AREA:Reference area` mit Werten wie `US: United States`)
    3. BIS-Bulk-Wide-Column-CSV (Zeilen = Serien, Spalten = `YYYY-MM-DD`)
    Stoppt strikt vor `cutoff_exclusive` (`available_date < 2025-07-01`).
    """
    if is_zip or raw_bytes[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(raw_bytes), "r") as zf:
            csv_members = [m for m in zf.namelist() if m.lower().endswith(".csv")]
            if not csv_members:
                raise ValueError("Keine CSV-Datei im BIS-ZIP gefunden.")
            text_stream = io.TextIOWrapper(zf.open(csv_members[0], "r"), encoding="utf-8", errors="replace")
            return _parse_bis_text_stream(
                text_stream, cutoff_exclusive=cutoff_exclusive, calendar_lag_days=calendar_lag_days
            )

    text_stream = io.StringIO(raw_bytes.decode("utf-8", errors="replace"))
    return _parse_bis_text_stream(
        text_stream, cutoff_exclusive=cutoff_exclusive, calendar_lag_days=calendar_lag_days
    )


def _clean_bis_code(val: str) -> str:
    return str(val).split(":", 1)[0].strip().upper()


def _parse_bis_text_stream(
    stream: io.TextIOBase,
    cutoff_exclusive: pd.Timestamp,
    calendar_lag_days: int,
) -> dict[str, pd.DataFrame]:
    reader = csv.reader(stream)
    header = next(reader, None)
    if not header:
        raise ValueError("Leere BIS-CSV-Datei.")

    norm_cols = [h.split(":", 1)[0].strip().upper() for h in header]
    col_idx = {name: i for i, name in enumerate(norm_cols)}

    freq_i = col_idx.get("FREQ")
    area_i = col_idx.get("REF_AREA")
    time_i = col_idx.get("TIME_PERIOD")
    val_i = col_idx.get("OBS_VALUE")

    records: dict[str, list[tuple[pd.Timestamp, float]]] = {ccy: [] for ccy in BIS_AREA_MAP}
    cutoff_str = cutoff_exclusive.strftime("%Y-%m-%d")

    if area_i is not None and time_i is not None and val_i is not None:
        # Long / Flat Format
        for row in reader:
            if len(row) <= max(area_i, time_i, val_i):
                continue
            if freq_i is not None and _clean_bis_code(row[freq_i]) != "D":
                continue
            area = _clean_bis_code(row[area_i])
            ccy = AREA_TO_CCY.get(area)
            if ccy is None:
                continue
            tp = row[time_i].strip()
            if len(tp) < 10 or tp[:10] >= cutoff_str:
                continue
            raw_v = row[val_i].strip()
            if not raw_v or raw_v.upper() in ("NAN", "NA", "."):
                continue
            try:
                val = float(raw_v)
            except ValueError:
                continue
            if np.isfinite(val):
                records[ccy].append((pd.Timestamp(tp[:10]), val))
    elif area_i is not None:
        # Wide Column Format (`WS_CBPOL_csv_col.zip`): Datumsspalten im Header `YYYY-MM-DD`
        date_cols: list[tuple[int, pd.Timestamp]] = []
        for idx_c, h_raw in enumerate(header):
            h_s = h_raw.strip()
            if len(h_s) == 10 and h_s[4] == "-" and h_s[7] == "-" and h_s < cutoff_str:
                try:
                    date_cols.append((idx_c, pd.Timestamp(h_s)))
                except ValueError:
                    pass
        if not date_cols:
            raise ValueError(f"Unbekanntes BIS-CSV-Schema: Header={header[:12]}")
        for row in reader:
            if len(row) <= area_i:
                continue
            if freq_i is not None and _clean_bis_code(row[freq_i]) != "D":
                continue
            area = _clean_bis_code(row[area_i])
            ccy = AREA_TO_CCY.get(area)
            if ccy is None:
                continue
            for idx_c, ts_d in date_cols:
                if idx_c < len(row):
                    raw_v = row[idx_c].strip()
                    if raw_v and raw_v.upper() not in ("NAN", "NA", "."):
                        try:
                            val = float(raw_v)
                            if np.isfinite(val):
                                records[ccy].append((ts_d, val))
                        except ValueError:
                            pass
    else:
        raise ValueError(f"Pflichtspalte REF_AREA fehlt im BIS-Header: {header[:12]}")

    out: dict[str, pd.DataFrame] = {}
    for ccy, rows in records.items():
        if not rows:
            raise ValueError(f"Keine gueltigen BIS-Tageszinsen fuer {ccy} (Area {BIS_AREA_MAP[ccy]}) gefunden.")
        df = pd.DataFrame(rows, columns=["observation_date", "annual_rate_pct"])
        df = df.sort_values("observation_date").drop_duplicates(subset=["observation_date"], keep="last")
        df["available_date"] = compute_rate_available_date(
            df["observation_date"], calendar_lag_days=calendar_lag_days
        )
        # Harte Holdout-Sperre auf Beobachtungs- UND Verfuegbarkeitsdatum
        df = df.loc[
            (df["observation_date"] < cutoff_exclusive)
            & (df["available_date"] < cutoff_exclusive)
        ].reset_index(drop=True)
        out[ccy] = df
    return out


def load_or_fetch_bis_policy_rates(
    macro_dir: Path,
    cutoff_exclusive: pd.Timestamp = HOLDOUT_CUTOFF_EXCLUSIVE,
    calendar_lag_days: int = 8,
    force_download: bool = False,
    custom_url: str | None = None,
    allow_fetch: bool = True,
) -> dict[str, pd.DataFrame]:
    """
    Laedt gecachte `<CCY>_bis_daily_policy.csv` aus `macro_dir / "bis_rates"`,
    parst eine lokal abgelegte `WS_CBPOL*.csv/.zip`, oder ruft die BIS-Endpunkte ab.
    """
    rates_dir = macro_dir / "bis_rates"
    rates_dir.mkdir(parents=True, exist_ok=True)

    cached_paths = {ccy: rates_dir / f"{ccy}_bis_daily_policy.csv" for ccy in BIS_AREA_MAP}
    if (not force_download) and all(p.is_file() for p in cached_paths.values()):
        loaded = {}
        for ccy, p in cached_paths.items():
            df = pd.read_csv(p, parse_dates=["observation_date", "available_date"])
            df["available_date"] = compute_rate_available_date(
                df["observation_date"], calendar_lag_days=calendar_lag_days
            )
            df = df.loc[
                (df["observation_date"] < cutoff_exclusive)
                & (df["available_date"] < cutoff_exclusive)
            ].sort_values("observation_date").reset_index(drop=True)
            loaded[ccy] = df
        if _bis_cache_covers_cutoff(loaded, cutoff_exclusive):
            return loaded

    if not allow_fetch:
        raise RuntimeError("BIS-Cache deckt den gewaehlten Cutoff nicht ab.")

    # Pruefe auf lokal abgelegte Rohdateien in macro_dir
    for local_cand in (
        macro_dir / "bis_cbpol_raw.csv",
        macro_dir / "WS_CBPOL_csv_flat.zip",
        macro_dir / "WS_CBPOL_csv_col.zip",
    ):
        if local_cand.is_file():
            parsed = parse_bis_cbpol_csv_bytes(
                local_cand.read_bytes(),
                is_zip=local_cand.suffix.lower() == ".zip",
                cutoff_exclusive=cutoff_exclusive,
                calendar_lag_days=calendar_lag_days,
            )
            if _bis_cache_covers_cutoff(parsed, cutoff_exclusive):
                for ccy, df in parsed.items():
                    df.to_csv(cached_paths[ccy], index=False)
                return parsed

    urls = (custom_url,) if custom_url else build_bis_candidate_urls(cutoff_exclusive)
    errors = []
    for url in urls:
        if not url:
            continue
        try:
            raw = _http_get_bytes(url, timeout=90)
            parsed = parse_bis_cbpol_csv_bytes(
                raw,
                is_zip=url.lower().endswith(".zip"),
                cutoff_exclusive=cutoff_exclusive,
                calendar_lag_days=calendar_lag_days,
            )
            if _bis_cache_covers_cutoff(parsed, cutoff_exclusive):
                for ccy, df in parsed.items():
                    df.to_csv(cached_paths[ccy], index=False)
                return parsed
            errors.append(f"{url} -> Datenreichweite endet vor dem erforderlichen Release-Puffer.")
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{url} -> {type(exc).__name__}: {exc}")

    raise RuntimeError(
        "BIS WS_CBPOL Download fehlgeschlagen. Lege alternativ `WS_CBPOL_csv_flat.zip` oder `bis_cbpol_raw.csv` "
        f"in {macro_dir} ab. Details:\n  " + "\n  ".join(errors)
    )
