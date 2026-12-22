from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

from evotrader_fx20y.engine_h4atr import (
    E0_H4_TRAIL,
    E1_H4_FIXED,
    run_engine_preflight,
)
from evotrader_fx20y.pipeline_20y import build_eurusd_20y_store, run_20y_shock_tests
from evotrader_fx20y.sandbox_cutoff import SANDBOX_MAX_CUTOFF_UTC
from evotrader_fx20y.sandbox_dsr import _dsr_approx
from evotrader_fx20y.sandbox_feature_ic import compute_feature_session_ic_matrix
from evotrader_fx20y.sandbox_walkforward import build_sandbox_folds, run_sandbox_archetype_comparison

__all__ = [
    "SANDBOX_MAX_CUTOFF_UTC",
    "build_sandbox_folds",
    "compute_feature_session_ic_matrix",
    "main",
    "run_full_stage0_sandbox",
    "run_sandbox_archetype_comparison",
]


def run_full_stage0_sandbox(
    data_dir: Path,
    out_dir: Path,
    start_utc: str = "2007-01-01T00:00:00Z",
    pop_size: int = 32,
    n_generations: int = 18,
    n_seeds: int = 3,
    include_fixed_tp: bool = False,
    prior_s0027_arms: int = 24,
    prior_s0025_arms: int = 13,
) -> dict[str, object]:
    """Explorativer Stufe-0-Diagnoselauf auf 2007-01-01 .. 2013-12-31."""
    out_dir.mkdir(parents=True, exist_ok=True)
    sandbox_end = "2014-01-01T00:00:00Z"

    shock_res = run_20y_shock_tests(data_dir, end_exclusive_utc=sandbox_end)
    if not shock_res["pass"]:
        raise RuntimeError(f"20y-Schocktest fehlgeschlagen: {shock_res}")

    store = build_eurusd_20y_store(data_dir, start_utc=start_utc, end_exclusive_utc=sandbox_end)
    store.yearly_coverage.to_csv(out_dir / "coverage_by_year_2007_2013.csv", index=False)

    preflight_trail = run_engine_preflight(store, E0_H4_TRAIL)
    preflight_fixed = run_engine_preflight(store, E1_H4_FIXED) if include_fixed_tp else None

    ic_trail = compute_feature_session_ic_matrix(store, E0_H4_TRAIL)
    ic_parts = [ic_trail]
    if include_fixed_tp:
        ic_parts.append(compute_feature_session_ic_matrix(store, E1_H4_FIXED))
    ic_all = pd.concat(ic_parts, ignore_index=True)
    ic_all.to_csv(out_dir / "feature_session_ic_2007_2013.csv", index=False)

    wf_parts = [run_sandbox_archetype_comparison(
        store, E0_H4_TRAIL, pop_size=pop_size, n_generations=n_generations, n_seeds=n_seeds
    )]
    if include_fixed_tp:
        wf_parts.append(run_sandbox_archetype_comparison(
            store, E1_H4_FIXED, pop_size=pop_size, n_generations=n_generations, n_seeds=n_seeds
        ))
    wf_all = pd.concat(wf_parts, ignore_index=True)
    fold_returns = [row for row in wf_all["fold_returns_pct"].tolist() if isinstance(row, list)]
    trial_sharpes = []
    for row in fold_returns:
        arr = np.asarray(row, dtype=np.float64)
        trial_sharpes.append(float(arr.mean() / arr.std(ddof=1)) if len(arr) > 2 and arr.std(ddof=1) > 1e-12 else 0.0)
    current_arms = int(len(wf_all))
    k_s0027 = prior_s0027_arms + current_arms
    k_project = k_s0027 + prior_s0025_arms
    wf_all["dsr_s0027_approx"] = [
        _dsr_approx(row, trial_sharpes, k_s0027) for row in fold_returns
    ]
    wf_all["dsr_project_approx"] = [
        _dsr_approx(row, trial_sharpes, k_project) for row in fold_returns
    ]
    wf_all["dsr_sensitivity_k171_approx"] = [
        _dsr_approx(row, trial_sharpes, k_project + 128) for row in fold_returns
    ]
    wf_all["promote_to_T184_candidate"] = (
        (wf_all["net_ev_bps"] >= 1.0)
        & (wf_all["t_cluster_sandbox"] >= 1.8)
        & (wf_all["trades"] >= int(wf_all["sandbox_folds"].iloc[0]) * 8)
        & (wf_all["excess_net_ev_bps"] >= 1.5)
        & (wf_all["dsr_s0027_approx"] >= 0.90)
    )
    wf_all.drop(columns=["fold_returns_pct"]).to_csv(out_dir / "archetype_comparison_2007_2013.csv", index=False)

    # Pruefe, ob genau ein klarer Spitzenreiter die Sandbox-Vorfilter besteht
    promotable = wf_all[wf_all["promote_to_T184_candidate"]].sort_values("t_cluster_sandbox", ascending=False)
    best_candidate = promotable.iloc[0].to_dict() if len(promotable) > 0 else None

    payload = {
        "sandbox_window_utc": [start_utc, sandbox_end],
        "dev_oos_2014_2025_touched": False,
        "holdout_post_2025_07_touched": False,
        "preflight_version": 4,
        "barrier_geometry": "log_symmetric",
        "tested_exit_profiles": [E0_H4_TRAIL.name] + ([E1_H4_FIXED.name] if include_fixed_tp else []),
        "multiple_testing": {
            "prior_s0027_strategy_arms": prior_s0027_arms,
            "current_stage0_arms": current_arms,
            "k_s0027": k_s0027,
            "prior_s0025_arms": prior_s0025_arms,
            "k_project": k_project,
            "diagnostic_grid_sensitivity_extra_cells": 128,
            "dsr_method": "approximate fold-return DSR; prior-arm Sharpe dispersion unavailable; same-family current-arm dispersion used",
        },
        "gates": {"net_ev_bps": 1.0, "t_cluster": 1.8, "excess_net_ev_bps": 1.5, "dsr_s0027": 0.90},
        "spread_source": store.spread_source,
        "shock_tests": shock_res,
        "preflight": {"E0_H4_TRAIL": preflight_trail, **({"E1_H4_FIXED": preflight_fixed} if include_fixed_tp else {})},
        "recommended_for_T184": best_candidate,
    }
    (out_dir / "sandbox_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md = [
        "# Stufe-0-Sandbox Diagnose-Report (`2007-01` bis `2013-12`)",
        "",
        f"- **Spread-Quelle:** `{store.spread_source}`",
        "- **SL/TP/Trailing-Geometrie:** logarithmisch spiegel-symmetrisch.",
        f"- **20y-Schocktests (`EURUSD` MTF + `EURCHF` +20 % Peg-Break):** `PASS`",
        f"- **`2014-2025H1` (`Dev-OOS`) & `ab 2025-07` (`Holdout`) beruehrt:** `Nein (physisch ausgeschlossen)`",
        f"- **Multiple Testing:** K(S-0027) = {k_s0027}; K gesamt (mit S-0025) = {k_project}; DSR ist wegen fehlender historischer Arm-Sharpe-Verteilungen approximativ.",
        "- **Entry-Benchmark:** Zufallsrichtung auf denselben OOS-Einstiegszeitpunkten; Excess-Net-EV muss mindestens +1,5 bps sein.",
        "",
        "## Archetypen-Vergleich im Sandbox-Walk-Forward",
        "",
        wf_all.drop(columns=["fold_returns_pct"]).to_markdown(index=False)
        if hasattr(wf_all, "to_markdown") else wf_all.drop(columns=["fold_returns_pct"]).to_string(index=False),
        "",
        "## Empfehlung fuer `T-000184` (`2014-01` bis `2025-06`)",
        "",
    ]
    if best_candidate is not None:
        md.append(
            f"Qualifiziert fuer `T-000184`: **`{best_candidate['archetype']}` (`{best_candidate['model']}`, "
            f"`{best_candidate['barrier_profile']}`)** mit `{best_candidate['net_ev_bps']:+.2f} bps` Netto-EV, "
            f"`excess_net_ev = {best_candidate['excess_net_ev_bps']:+.2f} bps`, "
            f"`DSR ≈ {best_candidate['dsr_s0027_approx']:.3f}` und `t_cluster = {best_candidate['t_cluster_sandbox']:+.2f}`."
        )
    else:
        md.append(
            "Kein Archetyp hat alle Sandbox-Huerden (`Net_EV >= +1.0 bps`, `t_cluster >= 1.8`, "
            "`excess_net_ev >= +1.5 bps` und `DSR >= 0.90`) auf `2007-2013` "
            "uebertroffen -> **noch keinen Lauf `T-000184` im Ledger registrieren**, sondern zuerst die "
            "Feature-x-Session-IC-Tabelle (`feature_session_ic_2007_2013.csv`) auswerten."
        )
    (out_dir / "sandbox_report.md").write_text("\n".join(md), encoding="utf-8")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Explorative Stufe-0-Sandbox (2007-2013) fuer EURUSD.")
    parser.add_argument(
        "--data-dir",
        type=str,
        default="/home/haex/fwbg/data/evotrader/dukascopy_g10_preholdout",
        help="Ordner mit den 28 `<PAIR>_HOUR_1.csv`-Dateien.",
    )
    parser.add_argument("--out-dir", type=str, default="results/stage0_2007_2013")
    parser.add_argument("--start-utc", type=str, default="2007-01-01T00:00:00Z")
    parser.add_argument("--pop-size", type=int, default=32)
    parser.add_argument("--generations", type=int, default=18)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--include-fixed-tp", action="store_true", help="zusaetzlich das zweite, vorab definierte Exit-Profil testen")
    parser.add_argument("--prior-s0027-arms", type=int, default=24)
    parser.add_argument("--prior-s0025-arms", type=int, default=13)
    args = parser.parse_args(argv)

    res = run_full_stage0_sandbox(
        data_dir=Path(args.data_dir),
        out_dir=Path(args.out_dir),
        start_utc=args.start_utc,
        pop_size=args.pop_size,
        n_generations=args.generations,
        n_seeds=args.seeds,
        include_fixed_tp=args.include_fixed_tp,
        prior_s0027_arms=args.prior_s0027_arms,
        prior_s0025_arms=args.prior_s0025_arms,
    )
    print("Stufe-0-Sandbox abgeschlossen. Empfehlung fuer T-000184:", res["recommended_for_T184"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
