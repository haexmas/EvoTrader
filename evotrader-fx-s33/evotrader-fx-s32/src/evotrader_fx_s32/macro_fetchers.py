from __future__ import annotations

import argparse
import json
from pathlib import Path

from evotrader_fx_s32.bis_policy_rates import (
    AREA_TO_CCY,
    BIS_AREA_MAP,
    BIS_CANDIDATE_URLS,
    compute_rate_available_date,
    load_or_fetch_bis_policy_rates,
    parse_bis_cbpol_csv_bytes,
)
from evotrader_fx_s32.cftc_tff_positioning import (
    CFTC_TFF_URLS,
    TFF_CME_CONTRACTS,
    build_tff_feature_frames,
    load_or_fetch_cftc_tff,
    parse_cftc_tff_text_stream,
)
from evotrader_fx_s32.macro_common import HOLDOUT_CUTOFF_EXCLUSIVE

__all__ = [
    "AREA_TO_CCY",
    "BIS_AREA_MAP",
    "BIS_CANDIDATE_URLS",
    "CFTC_TFF_URLS",
    "HOLDOUT_CUTOFF_EXCLUSIVE",
    "TFF_CME_CONTRACTS",
    "build_tff_feature_frames",
    "compute_rate_available_date",
    "load_or_fetch_bis_policy_rates",
    "load_or_fetch_cftc_tff",
    "main",
    "parse_bis_cbpol_csv_bytes",
    "parse_cftc_tff_text_stream",
]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Laedt und prueft BIS-Tagesleitzinsen (WS_CBPOL) & CFTC-TFF-Daten mit hartem 2025-06-30-Cutoff."
    )
    parser.add_argument("--macro-dir", type=Path, required=True)
    parser.add_argument("--tff-delay-days", type=int, default=7)
    parser.add_argument("--rate-calendar-lag-days", type=int, default=8)
    parser.add_argument("--force-download", action="store_true")
    parser.add_argument("--bis-url", type=str, default=None)
    args = parser.parse_args(argv)

    rates = load_or_fetch_bis_policy_rates(
        args.macro_dir,
        cutoff_exclusive=HOLDOUT_CUTOFF_EXCLUSIVE,
        calendar_lag_days=args.rate_calendar_lag_days,
        force_download=args.force_download,
        custom_url=args.bis_url,
    )
    tff = load_or_fetch_cftc_tff(
        args.macro_dir,
        cutoff_exclusive=HOLDOUT_CUTOFF_EXCLUSIVE,
        tff_delay_days=args.tff_delay_days,
        force_download=args.force_download,
    )

    audit = {
        "cutoff_exclusive": HOLDOUT_CUTOFF_EXCLUSIVE.strftime("%Y-%m-%d"),
        "rate_calendar_lag_days": args.rate_calendar_lag_days,
        "tff_delay_days": args.tff_delay_days,
        "bis_rates": {
            ccy: {
                "rows": int(len(df)),
                "first_obs": df["observation_date"].min().strftime("%Y-%m-%d"),
                "last_obs": df["observation_date"].max().strftime("%Y-%m-%d"),
                "last_available": df["available_date"].max().strftime("%Y-%m-%d"),
            }
            for ccy, df in rates.items()
        },
        "cftc_tff": {
            ccy: {
                "rows": int(len(df)),
                "first_report": df["report_date"].min().strftime("%Y-%m-%d"),
                "last_report": df["report_date"].max().strftime("%Y-%m-%d"),
                "last_available": df["available_date"].max().strftime("%Y-%m-%d"),
            }
            for ccy, df in tff.items()
        },
    }
    (args.macro_dir / "macro_cutoff_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
