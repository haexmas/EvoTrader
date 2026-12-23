from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import brentq

from evotrader_fx_s32.broker_cost_scenarios import (
    BrokerCostScenario,
    DAY_COUNT_BASIS,
    XCCY_BASIS_PCT_PA,
    preregistered_broker_scenarios,
)
from evotrader_fx_s32.cma_hysteresis import (
    committee_weight_path,
    fit_predict_ridge_weekly_control,
)
from evotrader_fx_s32.execution_microstructure import (
    ExecutionMicrostructureArrays,
    _spot_value_date,
    extract_execution_microstructure,
)
from evotrader_fx_s32.frozen_scenario_evaluation import (
    evaluate_frozen_weights_under_scenario,
    summarize_fold_evaluations,
)
from evotrader_fx_s32.macro_fetchers import (
    HOLDOUT_CUTOFF_EXCLUSIVE,
    load_or_fetch_bis_policy_rates,
    load_or_fetch_cftc_tff,
)
from evotrader_fx_s32.panel_builder import (
    Daily10NYPanel,
    HOLDOUT_CUTOFF_EXCLUSIVE_UTC,
    build_daily_10ny_panel,
)
from evotrader_fx_s32.walk_forward import build_annual_folds

__all__ = [
    "BrokerCostScenario",
    "DAY_COUNT_BASIS",
    "ExecutionMicrostructureArrays",
    "XCCY_BASIS_PCT_PA",
    "_spot_value_date",
    "evaluate_frozen_weights_under_scenario",
    "extract_execution_microstructure",
    "main",
    "preregistered_broker_scenarios",
    "run_frozen_t251_cost_and_fragility_audit",
    "summarize_fold_evaluations",
]


def run_frozen_t251_cost_and_fragility_audit(
    dukascopy_dir: Path,
    macro_dir: Path,
    frozen_genomes_npz: Path,
    output_dir: Path,
    research_id: str = "S-0033",
    start_date: str = "2007-01-01",
    first_test_year: int = 2014,
    prior_project_arms: int = 208,
    expected_t251_net_bps_wk: float | None = 2.3372246824382437,
    register_fwbg: bool = False,
) -> dict[str, object]:
    """
    Stufe 1 (Vorregistriert, 0 neue Freiheitsgrade):
    1. Laedt die exakt eingefrorenen 60 Seed-Genome aus `T-000251` (`cma_committee_genomes.npz`).
    2. Verifiziert die bitgenaue Reproduktion der S-0032-Baseline (`C0_S32_RECONCILE`).
    3. Rechnet die vorregistrierten Broker-Kosten- und Tom-Next-Finanzierungsszenarien `C0..C4`
       fuer `T-000251` sowie `T-000250` (`RIDGE_TFF_BIS_REF`) durch.
    4. Bestimmt die exakte Break-Even-Finanzierungs- und Ausfuehrungskostengrenze.
    5. Fuehrt die eingefrorene Fragilitaetsanalyse (Leave-One-Currency-Out & Makro-Regime-Zerlegung) durch.
    """
    if not frozen_genomes_npz.is_file():
        raise FileNotFoundError(f"Eingefrorene T-000251-Genomdatei fehlt: {frozen_genomes_npz}")

    output_dir.mkdir(parents=True, exist_ok=True)
    bis_rates = load_or_fetch_bis_policy_rates(macro_dir, cutoff_exclusive=HOLDOUT_CUTOFF_EXCLUSIVE)
    cftc_tff = load_or_fetch_cftc_tff(
        macro_dir, cutoff_exclusive=HOLDOUT_CUTOFF_EXCLUSIVE, use_release_calendar=False
    )
    panel = build_daily_10ny_panel(
        dukascopy_dir=dukascopy_dir,
        bis_rates=bis_rates,
        cftc_tff=cftc_tff,
        start_date=start_date,
        cutoff_utc=HOLDOUT_CUTOFF_EXCLUSIVE_UTC,
        include_nzd=True,
        registered_s32_conventions=True,
    )
    if pd.Timestamp(panel.dates[-1]) >= pd.Timestamp("2025-07-01"):
        raise RuntimeError("Holdout-Verletzung entdeckt!")

    micro = extract_execution_microstructure(dukascopy_dir, bis_rates, panel)
    folds = build_annual_folds(panel.dates, first_test_year=first_test_year)

    npz_data = np.load(frozen_genomes_npz)
    cma_fold_weights: list[np.ndarray] = []
    ridge_fold_weights: list[np.ndarray] = []
    for fold in folds:
        key = f"fold_{fold.name}"
        if key not in npz_data.files:
            raise KeyError(f"Fehlender Fold `{key}` in {frozen_genomes_npz}")
        genomes = npz_data[key]
        cma_fold_weights.append(committee_weight_path(panel, genomes, fold.test_start, fold.test_end))
        ridge_fold_weights.append(
            fit_predict_ridge_weekly_control(panel, fold.train_start, fold.val_end, fold.test_start, fold.test_end)
        )

    scenarios = preregistered_broker_scenarios()
    scenario_rows = []
    scenario_details: dict[str, dict[str, object]] = {}

    for scen in scenarios:
        for model_label, w_list in (("T000251_EVO_CMA_FROZEN", cma_fold_weights), ("T000250_RIDGE_REF_FROZEN", ridge_fold_weights)):
            evals = [
                evaluate_frozen_weights_under_scenario(
                    w_f, panel, micro, scen, fold.test_start, fold.test_end
                )
                for fold, w_f in zip(folds, w_list)
            ]
            stats_d = summarize_fold_evaluations(panel, folds, evals, k_project=prior_project_arms)
            scenario_details[f"{scen.name}__{model_label}"] = stats_d
            scenario_rows.append({
                "scenario": scen.name,
                "model": model_label,
                "mean_gross_exposure": stats_d["mean_gross_exposure"],
                "daily_l1_turnover": stats_d["mean_daily_l1_turnover"],
                "spot_bps_wk": stats_d["spot_bps_week_sum_norm"],
                "net_swap_carry_bps_wk": stats_d["carry_bps_week_sum_norm"],
                "exec_cost_bps_wk": stats_d["exec_cost_bps_week_sum_norm"],
                "net_bps_week": stats_d["mean_net_bps_week"],
                "ci95_low_bps_wk": stats_d["ci95_block_boot_bps_week"][0],
                "ci95_high_bps_wk": stats_d["ci95_block_boot_bps_week"][1],
                "weekly_sharpe": stats_d["weekly_sharpe"],
                "p_one_sided": stats_d["p_value_one_sided"],
                "profitable_folds": f"{stats_d['profitable_folds']}/{stats_d['total_folds']}",
                "total_return_pct": stats_d["total_return_pct"],
                "maxdd_pct": stats_d["max_drawdown_pct"],
            })

    # Reproduktions-Assertion auf C0_S32_RECONCILE fuer T-000251
    c0_cma = scenario_details["C0_S32_RECONCILE__T000251_EVO_CMA_FROZEN"]
    if expected_t251_net_bps_wk is not None:
        diff_repro = abs(float(c0_cma["mean_net_bps_week"]) - float(expected_t251_net_bps_wk))
        if diff_repro > 1e-4:
            raise RuntimeError(
                f"C0-Reproduktion weicht von T-000251 ab: {c0_cma['mean_net_bps_week']:.6f} vs {expected_t251_net_bps_wk:.6f}"
            )

    # Break-Even-Finanzierungs- und Ausfuehrungskostengrenze ausgehend von C1_INST_PRIME_ECN
    c1_scen = scenarios[1]

    def _c1_net_at_extra_drag(extra_bps_pa: float) -> float:
        evs = [
            evaluate_frozen_weights_under_scenario(
                w_f, panel, micro, c1_scen, fold.test_start, fold.test_end, extra_annual_drag_bps=extra_bps_pa
            )
            for fold, w_f in zip(folds, cma_fold_weights)
        ]
        return float(summarize_fold_evaluations(panel, folds, evs, prior_project_arms)["mean_net_bps_week"])

    def _c1_net_at_exec_mult(mult: float) -> float:
        evs = [
            evaluate_frozen_weights_under_scenario(
                w_f, panel, micro, c1_scen, fold.test_start, fold.test_end, extra_exec_cost_mult=mult
            )
            for fold, w_f in zip(folds, cma_fold_weights)
        ]
        return float(summarize_fold_evaluations(panel, folds, evs, prior_project_arms)["mean_net_bps_week"])

    c1_base_net = _c1_net_at_extra_drag(0.0)
    if c1_base_net > 0.0 and _c1_net_at_extra_drag(400.0) < 0.0:
        be_extra_swap_bps_pa = float(brentq(_c1_net_at_extra_drag, 0.0, 400.0, xtol=0.1))
        total_be_swap_drag_per_leg_bps_pa = float(c1_scen.broker_swap_spread_bps_pa + be_extra_swap_bps_pa)
    else:
        be_extra_swap_bps_pa = 0.0
        total_be_swap_drag_per_leg_bps_pa = float(c1_scen.broker_swap_spread_bps_pa) if c1_base_net > 0 else 0.0

    if c1_base_net > 0.0 and _c1_net_at_exec_mult(15.0) < 0.0:
        be_c1_exec_mult = float(brentq(_c1_net_at_exec_mult, 1.0, 15.0, xtol=0.01))
    else:
        be_c1_exec_mult = 15.0 if c1_base_net > 0.0 else 0.0

    # Prioritaet 4 (Eingefroren, 0 Neutraining): Leave-One-Currency-Out (LOCO) auf T-000251 unter C0 & C1
    loco_rows = []
    for drop_idx, drop_ccy in enumerate(panel.currencies):
        masked_valid = panel.valid_mask.copy()
        masked_valid[:, drop_idx] = False
        masked_panel = Daily10NYPanel(
            dates=panel.dates,
            exec_ts_utc=panel.exec_ts_utc,
            currencies=panel.currencies,
            pair_names=panel.pair_names,
            features=panel.features,
            stress_gate=panel.stress_gate,
            valid_mask=masked_valid,
            spot_simple_ret=panel.spot_simple_ret,
            carry_simple_ret=panel.carry_simple_ret,
            half_spread_rel=panel.half_spread_rel,
            delta_days=panel.delta_days,
            registered_s32_conventions=panel.registered_s32_conventions,
        )
        loco_w = [
            committee_weight_path(masked_panel, npz_data[f"fold_{fold.name}"], fold.test_start, fold.test_end)
            for fold in folds
        ]
        ev_c0 = [
            evaluate_frozen_weights_under_scenario(w_f, masked_panel, micro, scenarios[0], fold.test_start, fold.test_end)
            for fold, w_f in zip(folds, loco_w)
        ]
        ev_c1 = [
            evaluate_frozen_weights_under_scenario(w_f, masked_panel, micro, c1_scen, fold.test_start, fold.test_end)
            for fold, w_f in zip(folds, loco_w)
        ]
        st_c0 = summarize_fold_evaluations(masked_panel, folds, ev_c0, prior_project_arms)
        st_c1 = summarize_fold_evaluations(masked_panel, folds, ev_c1, prior_project_arms)
        loco_rows.append({
            "excluded_currency": drop_ccy,
            "c0_net_bps_week": st_c0["mean_net_bps_week"],
            "c0_weekly_sharpe": st_c0["weekly_sharpe"],
            "c1_inst_net_bps_week": st_c1["mean_net_bps_week"],
            "c1_inst_weekly_sharpe": st_c1["weekly_sharpe"],
            "c1_profitable_folds": f"{st_c1['profitable_folds']}/{st_c1['total_folds']}",
            "c1_maxdd_pct": st_c1["max_drawdown_pct"],
        })

    # Prioritaet 4b: Makro-Regime-Auswertung fuer T-000251 unter C0 und C1
    regimes = (
        ("R1_QE_LOW_RATE_2014_2016", {"2014", "2015", "2016"}),
        ("R2_LATE_CYCLE_LOW_VOL_2017_2019", {"2017", "2018", "2019"}),
        ("R3_PANDEMIC_ZIRP_2020_2021", {"2020", "2021"}),
        ("R4_INFLATION_HIKE_SHOCK_2022_2023", {"2022", "2023"}),
        ("R5_CARRY_UNWIND_TARIFF_2024_2025H1", {"2024", "2025H1"}),
    )
    c1_evals_full = [
        evaluate_frozen_weights_under_scenario(w_f, panel, micro, c1_scen, fold.test_start, fold.test_end)
        for fold, w_f in zip(folds, cma_fold_weights)
    ]
    c0_evals_full = [
        evaluate_frozen_weights_under_scenario(w_f, panel, micro, scenarios[0], fold.test_start, fold.test_end)
        for fold, w_f in zip(folds, cma_fold_weights)
    ]
    regime_rows = []
    for reg_name, fold_set in regimes:
        idx_f = [i for i, f in enumerate(folds) if f.name in fold_set]
        if not idx_f:
            continue
        sub_folds = [folds[i] for i in idx_f]
        st0 = summarize_fold_evaluations(panel, sub_folds, [c0_evals_full[i] for i in idx_f], prior_project_arms)
        st1 = summarize_fold_evaluations(panel, sub_folds, [c1_evals_full[i] for i in idx_f], prior_project_arms)
        regime_rows.append({
            "regime": reg_name,
            "folds": ",".join(f.name for f in sub_folds),
            "weeks": st1["oos_weeks"],
            "mean_exposure": st1["mean_gross_exposure"],
            "c0_net_bps_wk": st0["mean_net_bps_week"],
            "c0_sharpe": st0["weekly_sharpe"],
            "c1_inst_net_bps_wk": st1["mean_net_bps_week"],
            "c1_inst_sharpe": st1["weekly_sharpe"],
            "c1_spot_bps_wk": st1["spot_bps_week_sum_norm"],
            "c1_swap_bps_wk": st1["carry_bps_week_sum_norm"],
            "c1_exec_cost_bps_wk": st1["exec_cost_bps_week_sum_norm"],
        })

    scen_df = pd.DataFrame(scenario_rows)
    loco_df = pd.DataFrame(loco_rows)
    reg_df = pd.DataFrame(regime_rows)

    scen_df.to_csv(output_dir / "s33a_broker_cost_scenarios.csv", index=False)
    loco_df.to_csv(output_dir / "s33a_frozen_loco_fragility.csv", index=False)
    reg_df.to_csv(output_dir / "s33a_frozen_regime_breakdown.csv", index=False)

    if register_fwbg:
        from fwbg.research.study import register_trial

        c1_t251 = scenario_details["C1_INST_PRIME_ECN__T000251_EVO_CMA_FROZEN"]
        c2_t251 = scenario_details["C2_RETAIL_ECN_RAW__T000251_EVO_CMA_FROZEN"]
        register_trial(
            research_id,
            {
                "study": "S-0033A preregistered frozen T-000251 broker cost, T+2/T+1 rollover & LOCO fragility audit",
                "timeframe": "1D",
                "execution_session": "10:00 America/New_York",
                "start_date": start_date,
                "end_date": "2025-06-30",
                "source_frozen_trial": "T-000251",
                "t251_parameters_retrained": 0,
                "ridge_reference_refit_per_fold": True,
                "k_selectable_arms_added": 0,
                "k_project_unchanged": prior_project_arms,
                "scenarios": [s.name for s in scenarios],
                "data_cutoff_exclusive": "2025-07-01",
            },
            list(panel.pair_names),
            {
                p: {
                    "c1_inst_sharpe": c1_t251["weekly_sharpe"],
                    "c2_retail_ecn_sharpe": c2_t251["weekly_sharpe"],
                }
                for p in panel.pair_names
            },
            "S-0033A frozen cost/financing & fragility audit of T-000251; zero parameter selection, holdout unopened.",
        )

    summary = {
        "stage": "S-0033A_FROZEN_COST_AND_FRAGILITY_AUDIT",
        "frozen_source_trial": "T-000251",
        "start_date": start_date,
        "end_date": "2025-06-30",
        "holdout_loaded": False,
        "parameters_retrained": 0,
        "ridge_reference_refit_per_fold": True,
        "k_project_before": prior_project_arms,
        "k_project_after_stage1": prior_project_arms,
        "c0_reconciliation_net_bps_week": c0_cma["mean_net_bps_week"],
        "c0_reconciliation_passed": bool(
            expected_t251_net_bps_wk is not None
            and abs(float(c0_cma["mean_net_bps_week"]) - float(expected_t251_net_bps_wk)) <= 1e-4
        ),
        "rollover_calendar_method": "weekday_only_proxy_without_currency_holidays",
        "break_even_frontier_from_C1_INST_PRIME_ECN": {
            "c1_net_bps_week": c1_base_net,
            "max_total_leg_swap_spread_bps_pa_until_zero_net": total_be_swap_drag_per_leg_bps_pa,
            "max_pair_swap_spread_bps_pa_until_zero_net": 2.0 * total_be_swap_drag_per_leg_bps_pa,
            "max_c1_execution_cost_multiplier_until_zero_net": be_c1_exec_mult,
        },
        "scenarios": scenario_rows,
        "loco_fragility": loco_rows,
        "regime_breakdown": regime_rows,
    }
    (output_dir / "cost_audit_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    md = [
        "# S-0033A: Vorregistrierte Kosten-, Swap- und Fragilitaetspruefung des eingefrorenen `T-000251`",
        "",
        "- **Eingefrorene Quelle:** `T-000251` (`cma_committee_genomes.npz`); die 60 CMA-Genome bleiben unverändert. Der Ridge-Referenzarm wird je Fold nach dem bestehenden S-0032-Verfahren angepasst.",
        "- **Kostenannahmen:** `C1` bis `C4` sind generische modellierte Stressfälle, keine Kalibrierung auf einen festgelegten Broker.",
        "- **Rollover:** T+2/T+1 nutzt eine Wochentags-Näherung ohne Währungsfeiertage.",
        "- **Holdout ab `2025-07-01`:** `Nicht geladen`.",
        f"- **Break-Even-Grenze ab `C1_INST_PRIME_ECN`:** Überlebt bis zu **`{2.0 * total_be_swap_drag_per_leg_bps_pa:.0f} bps/Jahr` Paar-Swap-Spread** (`{total_be_swap_drag_per_leg_bps_pa:.0f} bps/Jahr` je Leg) bzw. bis zum **`{be_c1_exec_mult:.2f}×`-Fachen** der institutionellen Ausführungskosten.",
        "",
        "## 1. Broker-Kosten- & Übernacht-Finanzierungsszenarien (`2014–2025H1`)",
        "",
        scen_df.to_markdown(index=False) if hasattr(scen_df, "to_markdown") else scen_df.to_string(index=False),
        "",
        "## 2. Eingefrorene Leave-One-Currency-Out-Fragilität (`T-000251`)",
        "",
        loco_df.to_markdown(index=False) if hasattr(loco_df, "to_markdown") else loco_df.to_string(index=False),
        "",
        "## 3. Makro-Regime-Zerlegung (`T-000251`)",
        "",
        reg_df.to_markdown(index=False) if hasattr(reg_df, "to_markdown") else reg_df.to_string(index=False),
    ]
    (output_dir / "S-0033A-Kosten-und-Fragilitaetsbericht.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="S-0033A Vorregistrierte Kosten- & Fragilitaetspruefung fuer T-000251.")
    parser.add_argument("--dukascopy-dir", type=Path, required=True)
    parser.add_argument("--macro-dir", type=Path, required=True)
    parser.add_argument("--frozen-genomes-npz", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--research-id", type=str, default="S-0033")
    parser.add_argument("--prior-project-arms", type=int, default=208)
    parser.add_argument("--skip-repro-assert", action="store_true")
    parser.add_argument("--register-fwbg", action="store_true")
    args = parser.parse_args(argv)

    res = run_frozen_t251_cost_and_fragility_audit(
        dukascopy_dir=args.dukascopy_dir,
        macro_dir=args.macro_dir,
        frozen_genomes_npz=args.frozen_genomes_npz,
        output_dir=args.output_dir,
        research_id=args.research_id,
        prior_project_arms=args.prior_project_arms,
        expected_t251_net_bps_wk=None if args.skip_repro_assert else 2.3372246824382437,
        register_fwbg=args.register_fwbg,
    )
    print(
        "S-0033A abgeschlossen. Break-Even Paar-Swap-Spread (bps/J.):",
        round(res["break_even_frontier_from_C1_INST_PRIME_ECN"]["max_pair_swap_spread_bps_pa_until_zero_net"], 1),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
