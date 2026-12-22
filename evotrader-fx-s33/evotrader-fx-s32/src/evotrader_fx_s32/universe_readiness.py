from __future__ import annotations

import argparse
import csv
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd

from evotrader_fx_s32.panel_builder import HOLDOUT_CUTOFF_EXCLUSIVE_UTC

# Kandidaten fuer eine eventuelle spaetere FX-Universums-Pruefung (keine Renditeberechnung!)
CANDIDATE_EXPANSION_CURRENCIES: tuple[tuple[str, str, str, str], ...] = (
    ("NOK", "USDNOK", "NO", "Kein liquider CME-TFF-Kontrakt"),
    ("SEK", "USDSEK", "SE", "Kein liquider CME-TFF-Kontrakt"),
    ("MXN", "USDMXN", "MX", "CME Mexican Peso (095741) in CFTC TFF verfuegbar"),
    ("BRL", "USDBRL", "BR", "CME Brazilian Real (102741) in CFTC TFF (NDF-Abrechnung beachten)"),
    ("ZAR", "USDZAR", "ZA", "CME South African Rand (122741) mit duennerem Open Interest"),
    ("PLN", "USDPLN", "PL", "Kein liquider CME-TFF-Kontrakt"),
    ("CZK", "USDCZK", "CZ", "Kein liquider CME-TFF-Kontrakt"),
    ("SGD", "USDSGD", "SG", "Kein liquider CME-TFF-Kontrakt"),
)

NY_ZONE = ZoneInfo("America/New_York")


def _read_pre_cutoff_spread_summary(
    csv_path: Path,
    cutoff_utc: pd.Timestamp,
) -> tuple[str, int, float, float]:
    """Stream only pre-cutoff time/open/spread fields and stop before reading holdout quotes."""
    cutoff = cutoff_utc.to_pydatetime()
    first_date = "none"
    ten_ny_spreads: list[float] = []

    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = csv.DictReader(handle)
        required = {"T", "O", "S"}
        if not rows.fieldnames or not required.issubset(rows.fieldnames):
            return "none", 0, float("nan"), float("nan")

        for row in rows:
            timestamp_text = row["T"].strip()
            timestamp = datetime.fromisoformat(timestamp_text.replace("Z", "+00:00"))
            if timestamp.tzinfo is None:
                timestamp = timestamp.replace(tzinfo=timezone.utc)
            timestamp = timestamp.astimezone(timezone.utc)
            if timestamp + timedelta(hours=1) > cutoff:
                break

            if first_date == "none":
                first_date = timestamp.date().isoformat()
            ny_timestamp = timestamp.astimezone(NY_ZONE)
            if ny_timestamp.hour != 10 or ny_timestamp.weekday() >= 5:
                continue

            open_price = float(row["O"])
            spread = float(row["S"])
            if open_price > 0.0 and spread >= 0.0:
                ten_ny_spreads.append(spread / open_price * 1e4)

    if not ten_ny_spreads:
        return first_date, 0, float("nan"), float("nan")
    values = np.asarray(ten_ny_spreads, dtype=np.float64)
    return first_date, len(values), float(np.median(values)), float(np.quantile(values, 0.90))


def audit_expansion_universe_readiness(
    dukascopy_dir: Path,
    macro_dir: Path,
    output_dir: Path,
    cutoff_utc: pd.Timestamp = HOLDOUT_CUTOFF_EXCLUSIVE_UTC,
) -> dict[str, object]:
    """
    Reiner Metadaten-, Abdeckungs- und `10:00-NY`-Spread-Vorabcheck fuer Prioritaet 5:
    Berechnet KEINE Renditen oder Signale (`0` Return-Snooping, `<= 2025-06-30` Cutoff).
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    for ccy, pair, bis_area, tff_note in CANDIDATE_EXPANSION_CURRENCIES:
        duka_p = dukascopy_dir / f"{pair}_HOUR_1.csv"
        bis_p = macro_dir / "bis_rates" / f"{ccy}_bis_daily_policy.csv"
        tff_p = macro_dir / "cftc_tff" / f"{ccy}_cftc_tff.csv"

        if duka_p.is_file():
            first_duka, n_10ny, p50_sp, p90_sp = _read_pre_cutoff_spread_summary(duka_p, cutoff_utc)
        else:
            first_duka = "missing"
            n_10ny = 0
            p50_sp, p90_sp = float("nan"), float("nan")

        rows.append({
            "currency": ccy,
            "pair": pair,
            "bis_area_code": bis_area,
            "dukascopy_h1_present": duka_p.is_file(),
            "dukascopy_first_date": first_duka,
            "dukascopy_10ny_days": n_10ny,
            "spread_10ny_median_bps": p50_sp if np.isfinite(p50_sp) else None,
            "spread_10ny_p90_bps": p90_sp if np.isfinite(p90_sp) else None,
            "bis_cached_csv_present": bis_p.is_file(),
            "tff_cached_csv_present": tff_p.is_file(),
            "cftc_tff_status": tff_note,
            "requires_real_forward_or_swap_feed": True,
        })

    df_out = pd.DataFrame(rows)
    df_out.to_csv(output_dir / "s33c_fx_expansion_readiness.csv", index=False)
    summary = {
        "stage": "S-0033C_READ_ONLY_FX_EXPANSION_READINESS",
        "returns_inspected": False,
        "cutoff_exclusive": "2025-07-01",
        "candidates": rows,
    }
    (output_dir / "universe_readiness.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="S-0033C Read-Only Daten- & Spread-Vorabcheck fuer FX-Erweiterung.")
    parser.add_argument("--dukascopy-dir", type=Path, required=True)
    parser.add_argument("--macro-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    res = audit_expansion_universe_readiness(args.dukascopy_dir, args.macro_dir, args.output_dir)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
