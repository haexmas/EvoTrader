from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
from typing import Iterator

import numpy as np
import pandas as pd

from evotrader_fx_s32.broker_cost_scenarios import preregistered_broker_scenarios
from evotrader_fx_s32.cma_hysteresis import committee_weight_path
from evotrader_fx_s32.execution_microstructure import extract_execution_microstructure
from evotrader_fx_s32.frozen_scenario_evaluation import (
    evaluate_frozen_weights_under_scenario,
    summarize_fold_evaluations,
)
from evotrader_fx_s32.macro_fetchers import (
    BIS_AREA_MAP,
    HOLDOUT_CUTOFF_EXCLUSIVE,
    TFF_CME_CONTRACTS,
    load_or_fetch_bis_policy_rates,
    load_or_fetch_cftc_tff,
)
from evotrader_fx_s32.panel_builder import (
    Daily10NYPanel,
    EXEC_PAIRS,
    HOLDOUT_CUTOFF_EXCLUSIVE_UTC,
    SAFE_HAVEN_STRESS_PAIRS,
    build_daily_10ny_panel,
)
from evotrader_fx_s32.postmortem_publication import (
    publish_completion_marker,
    sync_output_bundle,
)
from evotrader_fx_s32.walk_forward_folds import S32Fold, build_annual_folds

EXPECTED_T251_GENOMES_SHA256 = "4716bbf2ddfc0d1c08aceeb2f7bd4981ce3cc9dbfb35b78d85d533abfac44496"
EXPECTED_2025H1_NET_BPS_WEEK = -3.2784917574648547
EXPECTED_2025H1_DAYS = 127
K_PROJECT = 220
FINAL_POSTMORTEM_START = pd.Timestamp("2025-07-01")
FINAL_POSTMORTEM_END = pd.Timestamp("2027-01-01")
EARLIEST_FINAL_POSTMORTEM_UTC = datetime(2027, 1, 1, tzinfo=timezone.utc)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _require_complete_local_macro_cache(macro_dir: Path) -> None:
    required = [
        macro_dir / "bis_rates" / f"{ccy}_bis_daily_policy.csv"
        for ccy in BIS_AREA_MAP
    ] + [
        macro_dir / "cftc_tff" / f"{ccy}_cftc_tff.csv"
        for ccy in TFF_CME_CONTRACTS
    ]
    missing = [path for path in required if not path.is_file()]
    if missing:
        names = ", ".join(path.relative_to(macro_dir).as_posix() for path in missing)
        raise FileNotFoundError(f"Dry-Run benoetigt vollstaendige lokale Makro-Caches: {names}")


def _assert_final_postmortem_date(now_utc: datetime | None = None) -> None:
    current = now_utc or datetime.now(timezone.utc)
    if current.tzinfo is None:
        raise ValueError("Post-Mortem-Uhr muss UTC-aware sein.")
    if current.astimezone(timezone.utc) < EARLIEST_FINAL_POSTMORTEM_UTC:
        raise RuntimeError("T-000251-Post-Mortem bleibt bis 2027-01-01 00:00 UTC gesperrt.")


@contextmanager
def _one_time_postmortem_lock(lock_path: Path, genome_sha256: str) -> Iterator[None]:
    """Serialize the final run and persist completion only after a successful yield."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+", encoding="utf-8") as lock_file:
        try:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Ein T-000251-Post-Mortem laeuft bereits.") from exc

        lock_file.seek(0)
        legacy_record = lock_file.read().strip()
        if legacy_record:
            try:
                legacy_completion = json.loads(legacy_record)
            except json.JSONDecodeError:
                legacy_completion = None
            if isinstance(legacy_completion, dict) and "completed_utc" in legacy_completion:
                raise RuntimeError(f"T-000251-Post-Mortem wurde bereits abgeschlossen: {lock_path}")
            lock_file.seek(0)
            lock_file.truncate()
            lock_file.flush()
            os.fsync(lock_file.fileno())

        completion_path = lock_path.with_suffix(".completed.json")
        if completion_path.exists():
            raise RuntimeError(f"T-000251-Post-Mortem wurde bereits abgeschlossen: {completion_path}")
        try:
            yield
        except BaseException:
            raise
        else:
            marker = json.dumps(
                {
                    "completed_utc": datetime.now(timezone.utc).isoformat(),
                    "genome_sha256": genome_sha256,
                    "window": [str(FINAL_POSTMORTEM_START.date()), str(FINAL_POSTMORTEM_END.date())],
                }
            ) + "\n"
            publish_completion_marker(completion_path, marker)
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def _final_input_paths(dukascopy_dir: Path, macro_dir: Path, genomes_path: Path) -> list[Path]:
    pair_names = {pair for pair, _, _ in EXEC_PAIRS} | set(SAFE_HAVEN_STRESS_PAIRS)
    paths = [dukascopy_dir / f"{pair}_HOUR_1.csv" for pair in sorted(pair_names)]
    paths.extend(
        macro_dir / "bis_rates" / f"{ccy}_bis_daily_policy.csv" for ccy in BIS_AREA_MAP
    )
    paths.extend(
        macro_dir / "cftc_tff" / f"{ccy}_cftc_tff.csv" for ccy in TFF_CME_CONTRACTS
    )
    paths.append(genomes_path)
    missing = [path for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Post-Mortem-Eingabearchiv unvollstaendig: "
            + ", ".join(path.name for path in missing)
        )
    return paths


def _shared_postmortem_lock_path(package_root: Path) -> Path:
    result = subprocess.run(
        ["git", "rev-parse", "--git-common-dir"],
        cwd=package_root,
        check=True,
        capture_output=True,
        text=True,
    )
    common_dir = Path(result.stdout.strip())
    if not common_dir.is_absolute():
        common_dir = (package_root / common_dir).resolve()
    return common_dir / "t000251_final_postmortem_2027.lock"


def _verify_final_archive_coverage(
    panel: Daily10NYPanel,
    bis_rates: dict[str, pd.DataFrame],
    cftc_tff: dict[str, pd.DataFrame],
) -> None:
    panel_dates = np.asarray(panel.dates)
    cutoff = FINAL_POSTMORTEM_END
    if len(panel_dates) == 0:
        raise RuntimeError("Post-Mortem-Panel ist leer.")
    last_panel_day = pd.Timestamp(panel_dates[-1])
    last_exit_day = last_panel_day + pd.Timedelta(days=int(round(float(panel.delta_days[-1]))))
    final_liquidation_day = cutoff - pd.Timedelta(days=1)
    if last_exit_day != final_liquidation_day:
        raise RuntimeError(f"Dukascopy-Panel deckt die Endliquidation nicht ab: {last_exit_day.date()}.")

    for ccy, frame in bis_rates.items():
        if frame.empty or frame["available_date"].max() < cutoff - pd.Timedelta(days=15):
            raise RuntimeError(f"BIS-Cache {ccy} deckt den Release-Puffer Ende 2026 nicht ab.")
    for ccy, frame in cftc_tff.items():
        if frame.empty or frame["available_date"].max() < cutoff - pd.Timedelta(days=18):
            raise RuntimeError(f"CFTC-TFF-Cache {ccy} deckt den Release-Puffer Ende 2026 nicht ab.")


def _validate_final_window(
    dates: pd.DatetimeIndex, eval_start: int, eval_end: int, h1_fold: S32Fold | None
) -> None:
    if (
        h1_fold is None
        or eval_start >= len(dates)
        or dates[eval_start] != FINAL_POSTMORTEM_START
        or eval_end - eval_start < 300
    ):
        raise RuntimeError("Post-Mortem-Fenster oder eingefrorener H1-Zustand ist unvollstaendig.")


def run_t251_final_postmortem_2027(
    dukascopy_dir: Path,
    macro_dir: Path,
    frozen_genomes_npz: Path,
    output_dir: Path,
) -> dict[str, object]:
    """Run the single, non-promotable T-000251 post-mortem after the calendar gate."""
    _assert_final_postmortem_date()
    genome_sha256 = _sha256_file(frozen_genomes_npz)
    if genome_sha256 != EXPECTED_T251_GENOMES_SHA256:
        raise RuntimeError(f"T-000251-Genom-Hash stimmt nicht: {genome_sha256}")

    package_root = Path(__file__).resolve().parents[2]
    lock_path = _shared_postmortem_lock_path(package_root)
    with _one_time_postmortem_lock(lock_path, genome_sha256):
        input_paths = _final_input_paths(dukascopy_dir, macro_dir, frozen_genomes_npz)
        input_hashes = {path: _sha256_file(path) for path in input_paths}
        genome_sha256 = input_hashes[frozen_genomes_npz]
        if genome_sha256 != EXPECTED_T251_GENOMES_SHA256:
            raise RuntimeError(f"T-000251-Genom-Hash stimmt nicht: {genome_sha256}")
        bis_rates = load_or_fetch_bis_policy_rates(
            macro_dir, cutoff_exclusive=FINAL_POSTMORTEM_END, allow_fetch=False
        )
        cftc_tff = load_or_fetch_cftc_tff(
            macro_dir, cutoff_exclusive=FINAL_POSTMORTEM_END, allow_fetch=False
        )
        cutoff_utc = pd.Timestamp("2027-01-01T00:00:00Z")
        panel = build_daily_10ny_panel(
            dukascopy_dir=dukascopy_dir,
            bis_rates=bis_rates,
            cftc_tff=cftc_tff,
            start_date="2007-01-01",
            cutoff_utc=cutoff_utc,
            include_nzd=True,
        )
        _verify_final_archive_coverage(panel, bis_rates, cftc_tff)
        micro = extract_execution_microstructure(
            dukascopy_dir, bis_rates, panel, cutoff_utc=cutoff_utc
        )

        dates = pd.DatetimeIndex(pd.to_datetime(panel.dates))
        eval_start = int(dates.searchsorted(FINAL_POSTMORTEM_START, side="left"))
        eval_end = int(dates.searchsorted(FINAL_POSTMORTEM_END, side="left"))
        folds = build_annual_folds(panel.dates, first_test_year=2014)
        h1_fold = next((fold for fold in folds if fold.name == "2025H1"), None)
        _validate_final_window(dates, eval_start, eval_end, h1_fold)

        with np.load(frozen_genomes_npz, allow_pickle=False) as frozen:
            genomes = np.asarray(frozen["fold_2025H1"], dtype=np.float64)
        if genomes.shape != (5, 14) or not np.isfinite(genomes).all():
            raise ValueError(f"Ungueltige fold_2025H1-Genomeform: {genomes.shape}")

        weights_flat = committee_weight_path(panel, genomes, eval_start, eval_end)
        weights_cont_all = committee_weight_path(panel, genomes, h1_fold.test_start, eval_end)
        weights_cont = weights_cont_all[eval_start - h1_fold.test_start :]
        eval_dates = panel.dates[eval_start:eval_end]
        rows: list[dict[str, object]] = []
        for scenario in preregistered_broker_scenarios():
            primary = evaluate_frozen_weights_under_scenario(
                weights_flat, panel, micro, scenario, eval_start, eval_end,
                terminal_exit_half_spread_rel=(
                    micro.terminal_exit_delayed_half_spread_rel
                    if scenario.use_delayed_11ny_fill
                    else micro.terminal_exit_half_spread_rel
                ),
                terminal_exit_range_rel=micro.terminal_exit_range_rel,
            )
            continuous = evaluate_frozen_weights_under_scenario(
                weights_cont, panel, micro, scenario, eval_start, eval_end,
                terminal_exit_half_spread_rel=(
                    micro.terminal_exit_delayed_half_spread_rel
                    if scenario.use_delayed_11ny_fill
                    else micro.terminal_exit_half_spread_rel
                ),
                terminal_exit_range_rel=micro.terminal_exit_range_rel,
            )
            postmortem_fold = S32Fold("POSTMORTEM", 0, 0, 0, 0, eval_start, eval_end)
            primary_metrics = summarize_fold_evaluations(
                panel, [postmortem_fold], [primary], k_project=K_PROJECT
            )
            continuous_metrics = summarize_fold_evaluations(
                panel, [postmortem_fold], [continuous], k_project=K_PROJECT
            )
            rows.append(
                {
                    "cost_case": scenario.name,
                    **primary_metrics,
                    "continuous_state_sens_net_bps_week": continuous_metrics["mean_net_bps_week"],
                }
            )

        manifest = {
            "window_start": str(eval_dates[0]),
            "window_end": str(eval_dates[-1]),
            "cutoff_exclusive": str(FINAL_POSTMORTEM_END.date()),
            "files": {path.name: input_hashes[path] for path in input_paths},
        }
        changed_inputs = [path.name for path in input_paths if _sha256_file(path) != input_hashes[path]]
        if changed_inputs:
            raise RuntimeError("Post-Mortem-Eingaben wurden waehrend des Laufs veraendert: " + ", ".join(changed_inputs))
        summary: dict[str, object] = {
            "study": "S-0033D_T251_FINAL_POSTMORTEM",
            "classification": "NON_PROMOTABLE_POST_MORTEM",
            "source_trial": "T-000251",
            "pinned_committee": "fold_2025H1",
            "genome_sha256": genome_sha256,
            "window": [str(eval_dates[0]), str(eval_dates[-1])],
            "liquidation_date": str(
                pd.Timestamp(panel.dates[eval_end - 1])
                + pd.Timedelta(days=int(round(float(panel.delta_days[eval_end - 1]))))
            ),
            "holdout_used_for_model_selection": False,
            "approved_for_paper_or_live": False,
            "e4_included": False,
            "parameters_retrained": 0,
            "k_project": K_PROJECT,
            "cost_cases": rows,
        }
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "holdout_input_manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        (output_dir / "postmortem_summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        pd.DataFrame(rows).to_csv(output_dir / "postmortem_cost_cases.csv", index=False)
        report = [
            "# T-000251 non-promotable post-mortem",
            "",
            "S-0032's NO-GO verdict remains unchanged. This one-time report is an observation only; it does not authorize paper or live trading.",
            "",
            f"- Evaluation window: `{eval_dates[0]}` through `{eval_dates[-1]}`",
            f"- Liquidation date: `{summary['liquidation_date']}`",
            f"- Frozen committee: `fold_2025H1` (`{genome_sha256}`)",
            "- Retraining: `0`; E4 included: `false`",
            "- Execution profile: generic C0-C4 scenarios; no broker selected",
            "",
            "| Cost case | Net bps/week | Weekly Sharpe | Return % | MaxDD % | Continuous-state sensitivity bps/week |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        report.extend(
            "| {cost_case} | {mean_net_bps_week:.4f} | {weekly_sharpe:.4f} | {total_return_pct:.4f} | {max_drawdown_pct:.4f} | {continuous_state_sens_net_bps_week:.4f} |".format(
                **row
            )
            for row in rows
        )
        (output_dir / "postmortem_report.md").write_text(
            "\n".join(report) + "\n", encoding="utf-8"
        )
        sync_output_bundle(output_dir)
    return summary


def run_t251_2025h1_preholdout_dry_run(
    dukascopy_dir: Path,
    macro_dir: Path,
    frozen_genomes_npz: Path,
    output_dir: Path,
) -> dict[str, object]:
    """Reconcile frozen T-000251 C0 on 2025H1 without reading beyond the cutoff."""
    if not frozen_genomes_npz.is_file():
        raise FileNotFoundError(f"Eingefrorene T-000251-Genome fehlen: {frozen_genomes_npz}")

    genome_sha256 = _sha256_file(frozen_genomes_npz)
    if genome_sha256 != EXPECTED_T251_GENOMES_SHA256:
        raise RuntimeError(f"T-000251-Genom-Hash stimmt nicht: {genome_sha256}")

    _require_complete_local_macro_cache(macro_dir)
    bis_rates = load_or_fetch_bis_policy_rates(
        macro_dir, cutoff_exclusive=HOLDOUT_CUTOFF_EXCLUSIVE
    )
    cftc_tff = load_or_fetch_cftc_tff(
        macro_dir, cutoff_exclusive=HOLDOUT_CUTOFF_EXCLUSIVE
    )
    panel = build_daily_10ny_panel(
        dukascopy_dir=dukascopy_dir,
        bis_rates=bis_rates,
        cftc_tff=cftc_tff,
        start_date="2007-01-01",
        cutoff_utc=HOLDOUT_CUTOFF_EXCLUSIVE_UTC,
        include_nzd=True,
    )
    if len(panel.dates) == 0 or pd.Timestamp(panel.dates[-1]) >= HOLDOUT_CUTOFF_EXCLUSIVE:
        raise RuntimeError("Panel enthaelt keine Daten oder verletzt den Cutoff 2025-07-01.")

    folds = build_annual_folds(panel.dates, first_test_year=2014)
    fold = next((candidate for candidate in folds if candidate.name == "2025H1"), None)
    if fold is None:
        raise RuntimeError("Der eingefrorene Fold 2025H1 fehlt im Panel.")
    if fold.test_end - fold.test_start != EXPECTED_2025H1_DAYS:
        raise RuntimeError(
            f"2025H1 enthaelt {fold.test_end - fold.test_start} statt {EXPECTED_2025H1_DAYS} Handelstage."
        )

    with np.load(frozen_genomes_npz, allow_pickle=False) as frozen:
        if "fold_2025H1" not in frozen.files:
            raise KeyError("T-000251-Datei enthaelt kein fold_2025H1-Komitee.")
        genomes = np.asarray(frozen["fold_2025H1"], dtype=np.float64)
    if genomes.shape != (5, 14) or not np.isfinite(genomes).all():
        raise ValueError(f"Ungueltige fold_2025H1-Genomeform: {genomes.shape}")

    micro = extract_execution_microstructure(
        dukascopy_dir,
        bis_rates,
        panel,
        cutoff_utc=HOLDOUT_CUTOFF_EXCLUSIVE_UTC,
    )
    weights = committee_weight_path(panel, genomes, fold.test_start, fold.test_end)
    c0 = next(
        scenario
        for scenario in preregistered_broker_scenarios()
        if scenario.name == "C0_S32_RECONCILE"
    )
    evaluation = evaluate_frozen_weights_under_scenario(
        weights,
        panel,
        micro,
        c0,
        fold.test_start,
        fold.test_end,
    )
    metrics = summarize_fold_evaluations(panel, [fold], [evaluation], k_project=K_PROJECT)
    observed_bps_week = float(metrics["mean_net_bps_week"])
    if abs(observed_bps_week - EXPECTED_2025H1_NET_BPS_WEEK) > 1e-4:
        raise RuntimeError(
            "2025H1-C0-Abgleich verfehlt: "
            f"{observed_bps_week:.12f} statt {EXPECTED_2025H1_NET_BPS_WEEK:.12f} bps/Woche."
        )

    summary: dict[str, object] = {
        "study": "S-0033D_PREHOLDOUT_DRY_RUN",
        "mode": "dry-run-preholdout",
        "classification": "PRE_2027_VERIFICATION",
        "source_trial": "T-000251",
        "pinned_committee": "fold_2025H1",
        "genome_sha256": genome_sha256,
        "window_start": str(panel.dates[fold.test_start]),
        "window_end": str(panel.dates[fold.test_end - 1]),
        "data_cutoff_exclusive": str(HOLDOUT_CUTOFF_EXCLUSIVE.date()),
        "holdout_loaded": False,
        "parameters_retrained": 0,
        "e4_included": False,
        "cost_case": c0.name,
        "k_project": K_PROJECT,
        "days": int(metrics["oos_days"]),
        "weeks": int(metrics["oos_weeks"]),
        "net_bps_week": observed_bps_week,
        "reference_net_bps_week": EXPECTED_2025H1_NET_BPS_WEEK,
        "absolute_reconciliation_error_bps_week": abs(
            observed_bps_week - EXPECTED_2025H1_NET_BPS_WEEK
        ),
        "total_return_pct": float(metrics["total_return_pct"]),
        "max_drawdown_pct": float(metrics["max_drawdown_pct"]),
        "reconciliation_passed": True,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "dry_run_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="S-0033D: lokaler T-000251-C0-Abgleich auf 2025H1 vor dem Holdout."
    )
    parser.add_argument("--dukascopy-dir", type=Path, required=True)
    parser.add_argument("--macro-dir", type=Path, required=True)
    parser.add_argument("--frozen-genomes-npz", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--final-postmortem-2027",
        action="store_true",
        help="Einmaliger Post-Mortem-Lauf; vor 2027-01-01 UTC per Kalender gesperrt.",
    )
    args = parser.parse_args(argv)
    if args.final_postmortem_2027:
        result = run_t251_final_postmortem_2027(
            dukascopy_dir=args.dukascopy_dir,
            macro_dir=args.macro_dir,
            frozen_genomes_npz=args.frozen_genomes_npz,
            output_dir=args.output_dir,
        )
        print(json.dumps(result, indent=2))
        return 0
    result = run_t251_2025h1_preholdout_dry_run(
        dukascopy_dir=args.dukascopy_dir,
        macro_dir=args.macro_dir,
        frozen_genomes_npz=args.frozen_genomes_npz,
        output_dir=args.output_dir,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
