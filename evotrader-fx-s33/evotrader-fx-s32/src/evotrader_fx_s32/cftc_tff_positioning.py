from __future__ import annotations

import csv
import io
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd

from evotrader_fx_s32.cftc_release_calendar import report_available_date
from evotrader_fx_s32.macro_common import HOLDOUT_CUTOFF_EXCLUSIVE, _http_get_bytes


# 7 CME-Waehrungs-Futures im disaggregierten CFTC Traders in Financial Futures (TFF) Report
# Alle 7 CME-Hauptkontrakte notieren nativ in USD pro Fremdwaehrungseinheit (non-USD / USD).
TFF_CME_CONTRACTS: dict[str, dict[str, object]] = {
    "EUR": {
        "code_stripped": "99741",
        "names": ("EURO FX - CHICAGO MERCANTILE EXCHANGE",),
    },
    "JPY": {
        "code_stripped": "97741",
        "names": ("JAPANESE YEN - CHICAGO MERCANTILE EXCHANGE",),
    },
    "GBP": {
        "code_stripped": "96742",
        "names": (
            "BRITISH POUND - CHICAGO MERCANTILE EXCHANGE",
            "BRITISH POUND STERLING - CHICAGO MERCANTILE EXCHANGE",
        ),
    },
    "CHF": {
        "code_stripped": "92741",
        "names": ("SWISS FRANC - CHICAGO MERCANTILE EXCHANGE",),
    },
    "CAD": {
        "code_stripped": "90741",
        "names": ("CANADIAN DOLLAR - CHICAGO MERCANTILE EXCHANGE",),
    },
    "AUD": {
        "code_stripped": "232741",
        "names": ("AUSTRALIAN DOLLAR - CHICAGO MERCANTILE EXCHANGE",),
    },
    "NZD": {
        "code_stripped": "112741",
        "names": (
            "NEW ZEALAND DOLLAR - CHICAGO MERCANTILE EXCHANGE",
            "NZ DOLLAR - CHICAGO MERCANTILE EXCHANGE",
        ),
    },
}

def build_cftc_tff_urls(cutoff_exclusive: pd.Timestamp) -> tuple[str, ...]:
    last_year = max(2025, (pd.Timestamp(cutoff_exclusive) - pd.Timedelta(days=1)).year)
    return (
        "https://www.cftc.gov/files/dea/history/fin_fut_txt_2006_2016.zip",
        *(f"https://www.cftc.gov/files/dea/history/fut_fin_txt_{year}.zip" for year in range(2017, last_year + 1)),
    )


CFTC_TFF_URLS: tuple[str, ...] = build_cftc_tff_urls(HOLDOUT_CUTOFF_EXCLUSIVE)


def _cftc_cache_covers_cutoff(
    frames: dict[str, pd.DataFrame], cutoff_exclusive: pd.Timestamp
) -> bool:
    if pd.Timestamp(cutoff_exclusive) <= HOLDOUT_CUTOFF_EXCLUSIVE:
        return True
    required_last_available = pd.Timestamp(cutoff_exclusive) - pd.Timedelta(days=18)
    return all(
        ccy in frames
        and not frames[ccy].empty
        and pd.to_datetime(frames[ccy]["available_date"]).max() >= required_last_available
        for ccy in TFF_CME_CONTRACTS
    )


def _cache_respects_release_calendar(frames: dict[str, pd.DataFrame]) -> bool:
    return all(
        available >= report_available_date(report)
        for df in frames.values()
        for report, available in zip(df["report_date"], df["available_date"])
    )


def _match_tff_currency(code_raw: str, market_name_raw: str) -> str | None:
    code_clean = code_raw.strip().lstrip("0")
    name_up = market_name_raw.strip().upper()
    if any(bad in name_up for bad in ("MICRO", "E-MINI", "MINI", "/", "CROSS")):
        return None
    for ccy, spec in TFF_CME_CONTRACTS.items():
        if code_clean and code_clean == spec["code_stripped"]:
            return ccy
        if name_up in spec["names"]:
            return ccy
    return None


def _parse_tff_report_date(row_norm: dict[str, str]) -> pd.Timestamp | None:
    for key in ("report_date_as_yyyy-mm-dd", "report_date_as_mm_dd_yyyy"):
        v = row_norm.get(key, "").strip()
        if v:
            return pd.Timestamp(v)
    v6 = row_norm.get("as_of_date_in_form_yymmdd", "").strip()
    if len(v6) == 6 and v6.isdigit():
        return pd.to_datetime(v6, format="%y%m%d")
    return None


def _parse_float_safe(val: str) -> float:
    s = val.strip().replace(",", "")
    if not s or s == ".":
        return float("nan")
    return float(s)


def parse_cftc_tff_text_stream(
    stream: io.TextIOBase,
    cutoff_exclusive: pd.Timestamp = HOLDOUT_CUTOFF_EXCLUSIVE,
    tff_delay_days: int = 7,
    use_release_calendar: bool = True,
) -> dict[str, list[tuple[pd.Timestamp, pd.Timestamp, float, float, float, float]]]:
    """
    Streamt eine CFTC-TFF-Textdatei (`FinFut*.txt`) Zeile fuer Zeile und verwirft JEDE Zeile
    mit `report_date >= cutoff_exclusive` oder `available_date >= cutoff_exclusive`
    bereits VOR dem Parsen der Positionszahlen!
    """
    reader = csv.reader(stream)
    raw_header = next(reader, None)
    if not raw_header:
        return {ccy: [] for ccy in TFF_CME_CONTRACTS}

    cols = [c.strip().lower() for c in raw_header]
    c_idx = {name: i for i, name in enumerate(cols)}

    name_i = c_idx.get("market_and_exchange_names")
    code_i = c_idx.get("cftc_contract_market_code")
    oi_i = c_idx.get("open_interest_all")
    dl_l_i = c_idx.get("dealer_positions_long_all")
    dl_s_i = c_idx.get("dealer_positions_short_all")
    am_l_i = c_idx.get("asset_mgr_positions_long_all")
    am_s_i = c_idx.get("asset_mgr_positions_short_all")
    lv_l_i = c_idx.get("lev_money_positions_long_all")
    lv_s_i = c_idx.get("lev_money_positions_short_all")

    req_indices = [oi_i, dl_l_i, dl_s_i, am_l_i, am_s_i, lv_l_i, lv_s_i]
    if any(ix is None for ix in req_indices) or (name_i is None and code_i is None):
        raise ValueError(f"Fehlende TFF-Pflichtspalten im Header: {raw_header[:15]}")

    date_keys = [
        k for k in ("report_date_as_yyyy-mm-dd", "report_date_as_mm_dd_yyyy", "as_of_date_in_form_yymmdd")
        if k in c_idx
    ]
    if not date_keys:
        raise ValueError("Keine Report-Datumsspalte im CFTC-TFF-Header gefunden.")

    records: dict[str, list[tuple[pd.Timestamp, pd.Timestamp, float, float, float, float]]] = {
        ccy: [] for ccy in TFF_CME_CONTRACTS
    }
    max_needed = max(i for i in [name_i or 0, code_i or 0, *req_indices, *(c_idx[k] for k in date_keys)] if i is not None)

    for row in reader:
        if len(row) <= max_needed:
            continue
        code_val = row[code_i] if code_i is not None else ""
        name_val = row[name_i] if name_i is not None else ""
        ccy = _match_tff_currency(code_val, name_val)
        if ccy is None:
            continue

        date_lookup = {k: row[c_idx[k]] for k in date_keys}
        rep_dt = _parse_tff_report_date(date_lookup)
        if rep_dt is None:
            continue
        avail_dt = report_available_date(rep_dt, tff_delay_days, use_release_calendar)

        # Harte Cutoff-Schranke VOR dem Parsen der numerischen Felder
        if rep_dt >= cutoff_exclusive or avail_dt >= cutoff_exclusive:
            continue

        try:
            oi = _parse_float_safe(row[oi_i])  # type: ignore[index]
            dl_net = _parse_float_safe(row[dl_l_i]) - _parse_float_safe(row[dl_s_i])  # type: ignore[index]
            am_net = _parse_float_safe(row[am_l_i]) - _parse_float_safe(row[am_s_i])  # type: ignore[index]
            lv_net = _parse_float_safe(row[lv_l_i]) - _parse_float_safe(row[lv_s_i])  # type: ignore[index]
        except ValueError:
            continue

        if oi > 0.0 and np.isfinite(dl_net) and np.isfinite(am_net) and np.isfinite(lv_net):
            records[ccy].append((rep_dt, avail_dt, oi, dl_net, am_net, lv_net))

    return records


def build_tff_feature_frames(
    raw_records: dict[str, list[tuple[pd.Timestamp, pd.Timestamp, float, float, float, float]]],
    cutoff_exclusive: pd.Timestamp = HOLDOUT_CUTOFF_EXCLUSIVE,
) -> dict[str, pd.DataFrame]:
    """
    Erzeugt aus den disaggregierten TFF-Rohdaten strikt kausale Positionierungs-Features:
    - `inst_net_oi` = `(asset_mgr_net - dealer_net) / open_interest`
    - `lev_net_oi`  = `lev_money_net / open_interest`
    - `tff_inst_flow_4w_z`: 4-Wochen-Aenderung von `inst_net_oi`, normiert mit rollierender 52w-Std
    - `tff_lev_crowd_z`: rollierender 52-Wochen-Z-Score von `lev_net_oi`

    Alle Fenster zaehlen Zeilen und setzen einen Report je Woche voraus. Seit Mitte Dezember 2026
    veroeffentlicht die CFTC zwei (Montags- und Mittwochsstand); davon zaehlt nur der erste.
    """
    out: dict[str, pd.DataFrame] = {}
    for ccy, rows in raw_records.items():
        if not rows:
            raise ValueError(f"Keine CFTC-TFF-Eintraege fuer {ccy} gefunden.")
        df = pd.DataFrame(
            rows,
            columns=["report_date", "available_date", "open_interest", "dealer_net", "asset_mgr_net", "lev_money_net"],
        )
        df = df.sort_values("report_date").drop_duplicates(subset=["report_date"], keep="last")
        df = df.loc[~df["report_date"].dt.to_period("W-SUN").duplicated(keep="first")]
        df = df.loc[
            (df["report_date"] < cutoff_exclusive)
            & (df["available_date"] < cutoff_exclusive)
        ].reset_index(drop=True)

        df["inst_net_oi"] = (df["asset_mgr_net"] - df["dealer_net"]) / np.maximum(df["open_interest"], 1.0)
        df["lev_net_oi"] = df["lev_money_net"] / np.maximum(df["open_interest"], 1.0)

        inst_diff1 = df["inst_net_oi"].diff()
        inst_std = inst_diff1.rolling(52, min_periods=20).std().replace(0.0, np.nan)
        df["tff_inst_flow_4w_z"] = (df["inst_net_oi"] - df["inst_net_oi"].shift(4)) / (2.0 * inst_std + 1e-8)

        lev_mu = df["lev_net_oi"].rolling(52, min_periods=26).mean()
        lev_sd = df["lev_net_oi"].rolling(52, min_periods=26).std().replace(0.0, np.nan)
        df["tff_lev_crowd_z"] = (df["lev_net_oi"] - lev_mu) / (lev_sd + 1e-8)

        out[ccy] = df.dropna(subset=["tff_inst_flow_4w_z", "tff_lev_crowd_z"]).reset_index(drop=True)
    return out


def load_or_fetch_cftc_tff(
    macro_dir: Path,
    cutoff_exclusive: pd.Timestamp = HOLDOUT_CUTOFF_EXCLUSIVE,
    tff_delay_days: int = 7,
    force_download: bool = False,
    allow_fetch: bool = True,
    use_release_calendar: bool = True,
) -> dict[str, pd.DataFrame]:
    """
    Laedt gecachte `<CCY>_cftc_tff.csv` aus `macro_dir / "cftc_tff"`, parst lokal vorhandene
    `fut_fin_txt_*.zip`-Archive in `macro_dir / "raw_tff_zips"`, oder laedt fehlende Archive von `cftc.gov`.

    `use_release_calendar=False` gilt nur fuer die registrierten Studien S-0032 und S-0033A/B sowie den
    Dry-Run: Es uebernimmt einen vorhandenen Cache unveraendert und rechnet sonst mit fester Verzoegerung.
    """
    tff_dir = macro_dir / "cftc_tff"
    raw_zip_dir = macro_dir / "raw_tff_zips"
    tff_dir.mkdir(parents=True, exist_ok=True)
    raw_zip_dir.mkdir(parents=True, exist_ok=True)

    cached = {ccy: tff_dir / f"{ccy}_cftc_tff.csv" for ccy in TFF_CME_CONTRACTS}
    if (not force_download) and all(p.is_file() for p in cached.values()):
        out = {}
        for ccy, p in cached.items():
            df = pd.read_csv(p, parse_dates=["report_date", "available_date"])
            df = df.loc[
                (df["report_date"] < cutoff_exclusive)
                & (df["available_date"] < cutoff_exclusive)
            ].sort_values("report_date").reset_index(drop=True)
            out[ccy] = df
        if use_release_calendar and not _cache_respects_release_calendar(out):
            raise RuntimeError(
                "CFTC-TFF-Cache wurde ohne verspaetete CFTC-Veroeffentlichungen erzeugt. "
                "Verwende ein neues Makro-Verzeichnis, damit der registrierte Cache erhalten bleibt."
            )
        if _cftc_cache_covers_cutoff(out, cutoff_exclusive):
            return out

    if not allow_fetch:
        raise RuntimeError("CFTC-TFF-Cache deckt den gewaehlten Cutoff nicht ab.")

    def parse_local_archives() -> dict[str, pd.DataFrame]:
        merged_records: dict[str, list[tuple[pd.Timestamp, pd.Timestamp, float, float, float, float]]] = {
            ccy: [] for ccy in TFF_CME_CONTRACTS
        }
        for zp in sorted(raw_zip_dir.glob("*.zip")):
            with zipfile.ZipFile(zp, "r") as zf:
                txt_names = [m for m in zf.namelist() if m.lower().endswith((".txt", ".csv"))]
                for m in txt_names:
                    with io.TextIOWrapper(zf.open(m, "r"), encoding="latin-1", errors="replace") as st:
                        part = parse_cftc_tff_text_stream(
                            st,
                            cutoff_exclusive=cutoff_exclusive,
                            tff_delay_days=tff_delay_days,
                            use_release_calendar=use_release_calendar,
                        )
                        for ccy, rlist in part.items():
                            merged_records[ccy].extend(rlist)
        return build_tff_feature_frames(merged_records, cutoff_exclusive=cutoff_exclusive)

    urls = build_cftc_tff_urls(cutoff_exclusive)
    # Ein unvollstaendiger Satz (leeres Verzeichnis, abgebrochener Download) wird erst ergaenzt.
    # Selbst bereitgestellte Archive mit anderem Namen werden weiterhin direkt gelesen.
    local_names = {path.name for path in raw_zip_dir.glob("*.zip")}
    download_incomplete = local_names < {url.rsplit("/", 1)[-1] for url in urls}
    if not force_download and not download_incomplete:
        frames = parse_local_archives()
        if _cftc_cache_covers_cutoff(frames, cutoff_exclusive):
            for ccy, df in frames.items():
                df.to_csv(cached[ccy], index=False)
            return frames

    latest_year = (pd.Timestamp(cutoff_exclusive) - pd.Timedelta(days=1)).year
    refresh_latest = pd.Timestamp(cutoff_exclusive) > HOLDOUT_CUTOFF_EXCLUSIVE
    for url in urls:
        dest = raw_zip_dir / url.rsplit("/", 1)[-1]
        is_latest_annual = dest.name == f"fut_fin_txt_{latest_year}.zip"
        if force_download or not dest.is_file() or (refresh_latest and is_latest_annual):
            raw_b = _http_get_bytes(url, timeout=90)
            dest.write_bytes(raw_b)

    frames = parse_local_archives()
    if not _cftc_cache_covers_cutoff(frames, cutoff_exclusive):
        raise RuntimeError(
            "CFTC-TFF-Archiv deckt den gewaehlten Cutoff nicht bis in den erwarteten Release-Puffer ab."
        )
    for ccy, df in frames.items():
        df.to_csv(cached[ccy], index=False)
    return frames
