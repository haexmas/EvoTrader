from __future__ import annotations

import argparse
import hashlib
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
from evotrader_fx_s32.cftc_release_calendar import MIN_DELAY_DAYS
from evotrader_fx_s32.cftc_tff_positioning import (
    CFTC_TFF_URLS,
    TFF_CME_CONTRACTS,
    build_tff_feature_frames,
    load_or_fetch_cftc_tff,
    parse_cftc_tff_text_stream,
)
from evotrader_fx_s32.macro_common import (
    FINAL_POSTMORTEM_END,
    HOLDOUT_CUTOFF_EXCLUSIVE,
    assert_final_postmortem_date,
)

POSTMORTEM_TFF_DELAY_DAYS = 7
POSTMORTEM_RATE_LAG_DAYS = 8
_POSTMORTEM_PREPARATION = {
    "cutoff_exclusive": FINAL_POSTMORTEM_END.strftime("%Y-%m-%d"),
    "rate_calendar_lag_days": POSTMORTEM_RATE_LAG_DAYS,
    "tff_delay_days": POSTMORTEM_TFF_DELAY_DAYS,
    "tff_release_calendar": True,
}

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
    "require_postmortem_macro_audit",
]


def _require_fresh_postmortem_dir(macro_dir: Path) -> None:
    """Never let the post-mortem download overwrite the registered pre-holdout caches."""
    audit_path = macro_dir / "macro_cutoff_audit.json"
    if audit_path.is_file():
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        if all(audit.get(key) == value for key, value in _POSTMORTEM_PREPARATION.items()):
            return
    if audit_path.is_file() or any(macro_dir.glob("*/*.csv")):
        raise RuntimeError(
            f"{macro_dir} enthaelt bereits Makro-Caches mit anderem Cutoff oder anderen Verzoegerungen. "
            "Der Post-Mortem-Lauf braucht ein eigenes, leeres Makro-Verzeichnis."
        )


def _macro_file_hashes(macro_dir: Path) -> dict[str, str]:
    return {
        path.relative_to(macro_dir).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for folder in ("bis_rates", "cftc_tff")
        for path in sorted((macro_dir / folder).glob("*.csv"))
    }


def require_postmortem_macro_audit(macro_dir: Path) -> None:
    """Accept only inputs that a completed post-mortem fetch prepared and that are unchanged since."""
    audit_path = macro_dir / "macro_cutoff_audit.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8")) if audit_path.is_file() else {}
    expected = {
        "complete": True,
        **_POSTMORTEM_PREPARATION,
        "files_sha256": _macro_file_hashes(macro_dir),
    }
    mismatched = [key for key, value in expected.items() if audit.get(key) != value]
    if mismatched:
        raise RuntimeError(
            "Makro-Audit passt nicht zu den Post-Mortem-Eingaben: " + ", ".join(mismatched)
            + ". Lade die Makrodaten mit --final-postmortem-2027 in ein leeres Verzeichnis."
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Laedt und prueft BIS-Tagesleitzinsen (WS_CBPOL) & CFTC-TFF-Daten mit hartem Cutoff."
    )
    parser.add_argument("--macro-dir", type=Path, required=True)
    parser.add_argument("--tff-delay-days", type=int, default=7)
    parser.add_argument("--rate-calendar-lag-days", type=int, default=8)
    parser.add_argument("--force-download", action="store_true")
    parser.add_argument("--bis-url", type=str, default=None)
    parser.add_argument(
        "--registered-s32-lag",
        action="store_true",
        help="Feste TFF-Verzoegerung ohne verspaetete CFTC-Termine; nur zur Reproduktion von S-0032/S-0033A/B.",
    )
    parser.add_argument(
        "--final-postmortem-2027",
        action="store_true",
        help="Makrodaten bis Ende 2026 fuer den Post-Mortem-Lauf laden; vor 2027-01-01 UTC gesperrt.",
    )
    args = parser.parse_args(argv)

    if not args.registered_s32_lag and args.tff_delay_days < MIN_DELAY_DAYS:
        parser.error(f"--tff-delay-days muss mindestens {MIN_DELAY_DAYS} betragen.")
    cutoff = HOLDOUT_CUTOFF_EXCLUSIVE
    if args.final_postmortem_2027:
        if args.registered_s32_lag:
            parser.error("--registered-s32-lag ist fuer den Post-Mortem-Lauf nicht erlaubt.")
        if (args.tff_delay_days, args.rate_calendar_lag_days) != (
            POSTMORTEM_TFF_DELAY_DAYS, POSTMORTEM_RATE_LAG_DAYS
        ):
            parser.error("Der Post-Mortem-Lauf erlaubt nur die festgelegten Verzoegerungen.")
        assert_final_postmortem_date()
        _require_fresh_postmortem_dir(args.macro_dir)
        cutoff = FINAL_POSTMORTEM_END
        # Marks the directory first, so an interrupted download can be resumed.
        args.macro_dir.mkdir(parents=True, exist_ok=True)
        (args.macro_dir / "macro_cutoff_audit.json").write_text(
            json.dumps({**_POSTMORTEM_PREPARATION, "complete": False}), encoding="utf-8"
        )

    rates = load_or_fetch_bis_policy_rates(
        args.macro_dir,
        cutoff_exclusive=cutoff,
        calendar_lag_days=args.rate_calendar_lag_days,
        force_download=args.force_download,
        custom_url=args.bis_url,
    )
    tff = load_or_fetch_cftc_tff(
        args.macro_dir,
        cutoff_exclusive=cutoff,
        tff_delay_days=args.tff_delay_days,
        force_download=args.force_download,
        use_release_calendar=not args.registered_s32_lag,
    )

    audit = {
        "complete": True,
        "cutoff_exclusive": cutoff.strftime("%Y-%m-%d"),
        "rate_calendar_lag_days": args.rate_calendar_lag_days,
        "tff_delay_days": args.tff_delay_days,
        "tff_release_calendar": not args.registered_s32_lag,
        "files_sha256": _macro_file_hashes(args.macro_dir),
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
