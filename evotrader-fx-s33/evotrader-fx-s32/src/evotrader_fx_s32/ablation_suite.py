from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

from evotrader_fx_s32.ablation_cma_constraints import (
    _project_cma_genome_constraints,
    _train_constrained_cma_committee,
)
from evotrader_fx_s32.ablation_ridge_rules import (
    _fit_ridge_beta_subset,
    _generate_ridge_rule_weights,
)
from evotrader_fx_s32.cma_hysteresis import committee_weight_path
from evotrader_fx_s32.frozen_cost_audit import (
    evaluate_frozen_weights_under_scenario,
    extract_execution_microstructure,
    preregistered_broker_scenarios,
    summarize_fold_evaluations,
)
from evotrader_fx_s32.macro_fetchers import (
    HOLDOUT_CUTOFF_EXCLUSIVE,
    load_or_fetch_bis_policy_rates,
    load_or_fetch_cftc_tff,
)
from evotrader_fx_s32.panel_builder import (
    HOLDOUT_CUTOFF_EXCLUSIVE_UTC,
    build_daily_10ny_panel,
)
from evotrader_fx_s32.walk_forward import build_annual_folds

__all__ = [
    "_fit_ridge_beta_subset",
    "_generate_ridge_rule_weights",
    "_project_cma_genome_constraints",
    "_train_constrained_cma_committee",
    "main",
    "run_exploratory_mechanism_ablations",
]


def run_exploratory_mechanism_ablations(
    dukascopy_dir: Path,
    macro_dir: Path,
    frozen_genomes_npz: Path,
    stage1_summary_json: Path,
    output_dir: Path,
    research_id: str = "S-0033",
    start_date: str = "2007-01-01",
    first_test_year: int = 2014,
    pop_size: int = 40,
    n_generations: int = 24,
    n_seeds: int = 5,
    prior_project_arms: int = 208,
    register_fwbg: bool = False,
) -> dict[str, object]:
    """
    Stufe 2 (Klar als explorative Mechanismen-Diagnose markiert):
    - Setzt zwingend einen erfolgreichen S-0033A-C0-Abgleich voraus.
    - Zaehlt alle 12 neuen Modellvarianten transparent in `K_project` hoch (`208 + 12 = 220`).
    - Beantwortet Prioritaet 3 (Evolution vs. einfache Expositions-/Umschlagsregeln) und
      Prioritaet 2 (Ceteris-Paribus-Ablationsleiter von 6-Paar-Price-Only bis zum vollen TFF+BIS-CMA-System),
      jeweils ausgewiesen unter `C0_S32_RECONCILE` UND `C1_INST_PRIME_ECN`.
    """
    if not stage1_summary_json.is_file():
        raise RuntimeError(
            f"Reihenfolge-Schutz: Stufe 1 (`{stage1_summary_json}`) muss VOR der explorativen Ablation ausgeführt werden!"
        )
    try:
        stage1 = json.loads(stage1_summary_json.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError("Reihenfolge-Schutz: S-0033A-Zusammenfassung ist unlesbar oder kein JSON.") from exc
    if not isinstance(stage1, dict):
        raise RuntimeError("Reihenfolge-Schutz: S-0033A-Zusammenfassung muss ein JSON-Objekt sein.")
    stage1_ok = (
        stage1.get("stage") == "S-0033A_FROZEN_COST_AND_FRAGILITY_AUDIT"
        and stage1.get("frozen_source_trial") == "T-000251"
        and stage1.get("holdout_loaded") is False
        and stage1.get("parameters_retrained") == 0
        and stage1.get("c0_reconciliation_passed") is True
        and stage1.get("k_project_before") == prior_project_arms
        and stage1.get("k_project_after_stage1") == prior_project_arms
    )
    if not stage1_ok:
        raise RuntimeError(
            "Reihenfolge-Schutz: S-0033A muss T-000251 eingefroren und ohne Holdout/Neutraining "
            "bei unverändertem K erfolgreich auf C0 reproduziert haben."
        )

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
    micro = extract_execution_microstructure(dukascopy_dir, bis_rates, panel)
    folds = build_annual_folds(panel.dates, first_test_year=first_test_year)
    scenarios = preregistered_broker_scenarios()
    c0_scen, c1_scen = scenarios[0], scenarios[1]
    npz_t251 = np.load(frozen_genomes_npz)

    mask_all7 = np.ones(len(panel.currencies), dtype=np.bool_)
    mask_no_nzd6 = np.array([c != "NZD" for c in panel.currencies], dtype=np.bool_)

    # 12 neue diagnostische Varianten + 2 bereits registrierte S-0032-Referenzarme (T-000250, T-000251)
    n_new_exploratory_arms = 12
    k_project_updated = int(prior_project_arms + n_new_exploratory_arms)

    variant_paths: list[tuple[str, str, str, list[np.ndarray], bool]] = []

    # Referenzen aus S-0032 (bereits in prior_project_arms=208 gezaehlt -> is_new=False)
    w_t250 = []
    w_e2_075 = []
    w_e3_vol = []
    w_e4_disp = []
    w_e5_hyst = []
    w_t251 = []

    for fold in folds:
        beta6, q20, q60 = _fit_ridge_beta_subset(
            panel, fold.train_start, fold.val_end, (0, 1, 2, 3, 4, 5), mask_all7, ridge_alpha=250.0
        )
        w_t250.append(_generate_ridge_rule_weights(panel, beta6, mask_all7, fold.test_start, fold.test_end, "WEEKLY_100X"))
        w_e2_075.append(_generate_ridge_rule_weights(panel, beta6, mask_all7, fold.test_start, fold.test_end, "STATIC_075X"))
        w_e3_vol.append(_generate_ridge_rule_weights(panel, beta6, mask_all7, fold.test_start, fold.test_end, "EXANTE_VOL_TARGET"))
        w_e4_disp.append(
            _generate_ridge_rule_weights(panel, beta6, mask_all7, fold.test_start, fold.test_end, "CONVICTION_DISPERSION", q20, q60)
        )
        w_e5_hyst.append(
            _generate_ridge_rule_weights(panel, beta6, mask_all7, fold.test_start, fold.test_end, "DAILY_RANK_HYSTERESIS")
        )
        w_t251.append(committee_weight_path(panel, npz_t251[f"fold_{fold.name}"], fold.test_start, fold.test_end))

    variant_paths.extend([
        ("P3_EVOLUTION_VALUE", "REF_T000250_RIDGE_100X", "Gepoolte Ridge 100% Exposition (Dienstag 10:00 NY)", w_t250, False),
        ("P3_EVOLUTION_VALUE", "E1_RIDGE_STATIC_075X", "Konstante 74.9% Exposition auf denselben Ridge-Scores", w_e2_075, True),
        ("P3_EVOLUTION_VALUE", "E2_RIDGE_EXANTE_VOL_TARGET", "Kausale 60d-Volatilitaetssteuerung (Ziel 2.57% p.a., Cap 1.0x)", w_e3_vol, True),
        ("P3_EVOLUTION_VALUE", "E3_RIDGE_DISPERSION_GATE", "0%/50%/100% Exposition nach Trainings-Score-Spannweite", w_e4_disp, True),
        ("P3_EVOLUTION_VALUE", "E4_RIDGE_DAILY_RANK_HYST", "Taeglicher Top-3/Bottom-3-Rangpuffer ohne CMA (74.9% Exp.)", w_e5_hyst, True),
        ("P3_EVOLUTION_VALUE", "REF_T000251_EVO_CMA_HYST", "Eingefrorenes sep-CMA-ES-Komitee (14 Gene, TFF/Stress-Gates)", w_t251, False),
    ])

    # Block P2: Kontrollierte Feature- & Universums-Ablationsleiter (S-0031 -> S-0032)
    ridge_ladder_specs = (
        ("F1_RIDGE_6CCY_PRICE_ALPHA25", "6 Paare (ohne NZD), nur Preis (f2,f3), alpha=25 (S-0031-nah)", (2, 3), mask_no_nzd6, 25.0),
        ("F2_RIDGE_6CCY_PRICE_ALPHA250", "6 Paare (ohne NZD), nur Preis (f2,f3), alpha=250", (2, 3), mask_no_nzd6, 250.0),
        ("F3_RIDGE_7CCY_PRICE_ONLY", "7 Paare (+NZD), nur Preis (f2,f3), alpha=250", (2, 3), mask_all7, 250.0),
        ("F4_RIDGE_7CCY_PLUS_BIS_CARRY", "7 Paare, Preis + BIS-Zinsniveau (f0,f2,f3)", (0, 2, 3), mask_all7, 250.0),
        ("F5_RIDGE_7CCY_PLUS_BIS_RATEMOM", "7 Paare, Preis + BIS-Niveau + 60d-Zinsmomentum (f0..f3)", (0, 1, 2, 3), mask_all7, 250.0),
        ("F6_RIDGE_7CCY_PLUS_TFF_INST", "7 Paare, Preis + BIS + TFF-Institutionen-Flow (f0..f4)", (0, 1, 2, 3, 4), mask_all7, 250.0),
    )
    for v_name, v_desc, f_idx, c_mask, r_alpha in ridge_ladder_specs:
        w_list = []
        for fold in folds:
            b_sub, _, _ = _fit_ridge_beta_subset(panel, fold.train_start, fold.val_end, f_idx, c_mask, ridge_alpha=r_alpha)
            w_list.append(_generate_ridge_rule_weights(panel, b_sub, c_mask, fold.test_start, fold.test_end, "WEEKLY_100X"))
        variant_paths.append(("P2_FEATURE_ABLATION", v_name, v_desc, w_list, True))

    # Zwei kontrollierte CMA-Ablationen (ohne TFF vs. ohne nichtlineare Gates)
    for v_name, v_desc, no_tff, no_gates in (
        ("F7_CMA_PRICE_BIS_NO_TFF", "sep-CMA-ES Hysterese NUR auf Preis + BIS (ohne TFF f4,f5)", True, False),
        ("F8_CMA_LINEAR_HYST_NO_GATES", "sep-CMA-ES Hysterese auf allen 6 Features OHNE nichtlineare Stress-/Crowding-Gates", False, True),
    ):
        w_cma_abl = []
        for f_i, fold in enumerate(folds):
            g_abl = _train_constrained_cma_committee(
                panel,
                fold,
                fold_idx=f_i,
                zero_tff_features=no_tff,
                disable_nonlinear_gates=no_gates,
                pop_size=pop_size,
                n_generations=n_generations,
                n_seeds=n_seeds,
            )
            w_cma_abl.append(committee_weight_path(panel, g_abl, fold.test_start, fold.test_end))
        variant_paths.append(("P2_FEATURE_ABLATION", v_name, v_desc, w_cma_abl, True))

    rows = []
    for block_id, v_name, v_desc, w_list, is_new in variant_paths:
        ev0 = [
            evaluate_frozen_weights_under_scenario(w_f, panel, micro, c0_scen, fold.test_start, fold.test_end)
            for fold, w_f in zip(folds, w_list)
        ]
        ev1 = [
            evaluate_frozen_weights_under_scenario(w_f, panel, micro, c1_scen, fold.test_start, fold.test_end)
            for fold, w_f in zip(folds, w_list)
        ]
        s0 = summarize_fold_evaluations(panel, folds, ev0, k_project=k_project_updated)
        s1 = summarize_fold_evaluations(panel, folds, ev1, k_project=k_project_updated)
        rows.append({
            "block": block_id,
            "variant": v_name,
            "counts_toward_new_k": is_new,
            "description": v_desc,
            "mean_exposure": s1["mean_gross_exposure"],
            "daily_l1_turnover": s1["mean_daily_l1_turnover"],
            "c0_net_bps_wk": s0["mean_net_bps_week"],
            "c0_weekly_sharpe": s0["weekly_sharpe"],
            "c1_inst_net_bps_wk": s1["mean_net_bps_week"],
            "c1_inst_weekly_sharpe": s1["weekly_sharpe"],
            "c1_pos_folds": f"{s1['profitable_folds']}/{s1['total_folds']}",
            "c1_maxdd_pct": s1["max_drawdown_pct"],
            "dsr_at_k_updated": s1["dsr_project"],
        })

        if register_fwbg and is_new:
            from fwbg.research.study import register_trial

            register_trial(
                research_id,
                {
                    "study": "S-0033B exploratory mechanism & exposure-rule ablation (non-promotable diagnostic)",
                    "timeframe": "1D",
                    "execution_session": "10:00 America/New_York",
                    "start_date": start_date,
                    "end_date": "2025-06-30",
                    "block": block_id,
                    "variant": v_name,
                    "exploratory_diagnostic": True,
                    "eligible_for_holdout_promotion": False,
                    "k_project_cumulative": k_project_updated,
                    "data_cutoff_exclusive": "2025-07-01",
                },
                list(panel.pair_names),
                {p: {"c1_inst_sharpe": s1["weekly_sharpe"]} for p in panel.pair_names},
                f"Exploratory S-0033B ablation {v_name}; counted in K_project={k_project_updated}, holdout unopened.",
            )

    abl_df = pd.DataFrame(rows)
    abl_df.to_csv(output_dir / "s33b_exploratory_ablations.csv", index=False)

    payload = {
        "stage": "S-0033B_EXPLORATORY_MECHANISM_AND_EXPOSURE_ABLATIONS",
        "exploratory_only_not_independent_validation": True,
        "eligible_for_holdout_promotion": False,
        "holdout_loaded": False,
        "k_project_before_stage2": prior_project_arms,
        "new_exploratory_arms_evaluated": n_new_exploratory_arms,
        "k_project_after_stage2": k_project_updated,
        "results": rows,
    }
    (output_dir / "ablation_summary.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    p3_df = abl_df[abl_df["block"] == "P3_EVOLUTION_VALUE"]
    p2_df = abl_df[abl_df["block"] == "P2_FEATURE_ABLATION"]
    md = [
        "# S-0033B: Explorative Feature-, Universums- und Expositions-Ablation (`2014–2025H1`)",
        "",
        "> **Methodischer Status:** Explorative Mechanismendiagnose auf bereits bekannten Entwicklungsdaten (`<= 2025-06-30`).",
        f"> Liefert keinen unabhängigen Erfolgsnachweis; die `{n_new_exploratory_arms}` neuen Diagnose-Arme erhöhen `K_project` transparent von `{prior_project_arms}` auf **`{k_project_updated}`**.",
        "",
        "## 1. Nutzen der Evolution vs. einfache Expositions- und Umschlagsregeln (Priorität 3)",
        "",
        p3_df.to_markdown(index=False) if hasattr(p3_df, "to_markdown") else p3_df.to_string(index=False),
        "",
        "## 2. Ceteris-Paribus-Ablationsleiter `S-0031 → S-0032` (Priorität 2)",
        "",
        p2_df.to_markdown(index=False) if hasattr(p2_df, "to_markdown") else p2_df.to_string(index=False),
    ]
    (output_dir / "S-0033B-Explorativer-Ablationsbericht.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="S-0033B Explorative Feature- & Expositions-Ablation (nach S-0033A).")
    parser.add_argument("--dukascopy-dir", type=Path, required=True)
    parser.add_argument("--macro-dir", type=Path, required=True)
    parser.add_argument("--frozen-genomes-npz", type=Path, required=True)
    parser.add_argument("--stage1-summary-json", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--research-id", type=str, default="S-0033")
    parser.add_argument("--pop-size", type=int, default=40)
    parser.add_argument("--generations", type=int, default=24)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--prior-project-arms", type=int, default=208)
    parser.add_argument("--register-fwbg", action="store_true")
    parser.add_argument(
        "--confirm-stage1-completed",
        action="store_true",
        required=True,
        help="Explizite Bestaetigung, dass die vorregistrierte Kostenpruefung (S-0033A) abgeschlossen ist.",
    )
    args = parser.parse_args(argv)

    res = run_exploratory_mechanism_ablations(
        dukascopy_dir=args.dukascopy_dir,
        macro_dir=args.macro_dir,
        frozen_genomes_npz=args.frozen_genomes_npz,
        stage1_summary_json=args.stage1_summary_json,
        output_dir=args.output_dir,
        research_id=args.research_id,
        pop_size=args.pop_size,
        n_generations=args.generations,
        n_seeds=args.seeds,
        prior_project_arms=args.prior_project_arms,
        register_fwbg=args.register_fwbg,
    )
    print("S-0033B abgeschlossen. Neues K_project:", res["k_project_after_stage2"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
