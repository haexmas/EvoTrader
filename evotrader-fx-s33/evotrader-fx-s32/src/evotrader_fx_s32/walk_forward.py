from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from evotrader_fx_s32.cma_hysteresis import (
    committee_weight_path,
    fit_predict_ridge_weekly_control,
    train_cma_hysteresis_committee,
)
from evotrader_fx_s32.macro_fetchers import (
    HOLDOUT_CUTOFF_EXCLUSIVE,
    load_or_fetch_bis_policy_rates,
    load_or_fetch_cftc_tff,
)
from evotrader_fx_s32.panel_builder import (
    CURRENCY_FEATURE_NAMES,
    HOLDOUT_CUTOFF_EXCLUSIVE_UTC,
    build_daily_10ny_panel,
)
from evotrader_fx_s32.permutation_benchmark import paired_random_permutation_benchmark
from evotrader_fx_s32.preflight import run_s32_preflight
from evotrader_fx_s32.simulator import decode_s32_genome, evaluate_weight_path
from evotrader_fx_s32.walk_forward_folds import S32Fold, build_annual_folds
from evotrader_fx_s32.weekly_statistics import (
    EULER_GAMMA,
    aggregate_to_iso_weeks,
    compute_weekly_dsr,
    moving_block_bootstrap_ci,
)

__all__ = [
    "EULER_GAMMA",
    "S32Fold",
    "aggregate_to_iso_weeks",
    "build_annual_folds",
    "compute_weekly_dsr",
    "main",
    "moving_block_bootstrap_ci",
    "paired_random_permutation_benchmark",
    "run_s32_study",
]


def run_s32_study(
    dukascopy_dir: Path,
    macro_dir: Path,
    output_dir: Path,
    research_id: str = "S-0032",
    start_date: str = "2007-01-01",
    first_test_year: int = 2014,
    include_nzd: bool = True,
    pop_size: int = 40,
    n_generations: int = 24,
    n_seeds: int = 5,
    commission_per_side: float = 0.00003,
    prior_project_arms: int = 206,
    register_fwbg: bool = True,
) -> dict[str, object]:
    """
    Fuehrt die vorregistrierte 2-Arm-Studie S-0032 (`RIDGE_TFF_BIS_REF` vs. `EVO_CMA_HYSTERESIS`)
    auf Pre-Holdout-Daten (`<= 2025-06-30`) durch.
    """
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
        include_nzd=include_nzd,
        registered_s32_conventions=True,
    )
    preflight = run_s32_preflight(dukascopy_dir, bis_rates, cftc_tff, panel, include_nzd=include_nzd)
    folds = build_annual_folds(panel.dates, first_test_year=first_test_year)

    k_s32 = 2
    k_project = int(prior_project_arms + k_s32)

    arms = ("RIDGE_TFF_BIS_REF", "EVO_CMA_HYSTERESIS")
    fold_rows = []
    daily_rows = []
    leg_rows = []
    saved_genomes: dict[str, np.ndarray] = {}
    arm_summaries: dict[str, dict[str, object]] = {}
    arm_weekly_net: dict[str, pd.Series] = {}

    for arm in arms:
        fold_weights: list[np.ndarray] = []
        daily_net_all = []
        daily_gross_all = []
        daily_spot_all = []
        daily_carry_all = []
        daily_cost_all = []
        daily_to_all = []
        daily_exp_all = []
        daily_rand_all = []
        daily_dates_all = []
        fold_net_bps_wk = []

        for f_idx, fold in enumerate(folds):
            if arm == "RIDGE_TFF_BIS_REF":
                w_test = fit_predict_ridge_weekly_control(
                    panel, fold.train_start, fold.val_end, fold.test_start, fold.test_end
                )
            else:
                genomes = train_cma_hysteresis_committee(
                    panel,
                    fold.train_start,
                    fold.train_end,
                    fold.val_start,
                    fold.val_end,
                    fold_idx=f_idx,
                    pop_size=pop_size,
                    n_generations=n_generations,
                    n_seeds=n_seeds,
                    commission_per_side=commission_per_side,
                )
                saved_genomes[f"fold_{fold.name}"] = genomes
                w_test = committee_weight_path(panel, genomes, fold.test_start, fold.test_end)

            fold_weights.append(w_test)
            nr, gr, sp_c, ca_c, tc, to_l1, g_exp, f_ret, f_dd = evaluate_weight_path(
                w_test,
                panel.spot_simple_ret,
                panel.carry_simple_ret,
                panel.half_spread_rel,
                panel.delta_days,
                fold.test_start,
                fold.test_end,
                commission_per_side=commission_per_side,
                cost_mult=1.0,
            )
            rand_nr = paired_random_permutation_benchmark(
                panel, w_test, fold.test_start, fold.test_end, commission_per_side=commission_per_side
            )

            f_dates = panel.dates[fold.test_start : fold.test_end]
            f_wk = aggregate_to_iso_weeks(f_dates, nr)
            f_wk_bps = float(f_wk.mean() * 1e4) if len(f_wk) else 0.0
            fold_net_bps_wk.append(f_wk_bps)

            daily_net_all.append(nr)
            daily_gross_all.append(gr)
            daily_spot_all.append(sp_c)
            daily_carry_all.append(ca_c)
            daily_cost_all.append(tc)
            daily_to_all.append(to_l1)
            daily_exp_all.append(g_exp)
            daily_rand_all.append(rand_nr)
            daily_dates_all.append(f_dates)

            fold_rows.append({
                "arm": arm,
                "fold": fold.name,
                "test_days": int(fold.test_end - fold.test_start),
                "active_day_share": float(np.mean(g_exp > 1e-6)),
                "mean_gross_exposure": float(np.mean(g_exp)),
                "mean_daily_l1_turnover": float(np.mean(to_l1)),
                "mean_net_bps_week": f_wk_bps,
                "fold_return_pct": float(f_ret * 100.0),
                "fold_maxdd_pct": float(f_dd * 100.0),
            })

            for j_d in range(len(f_dates)):
                dt_str = str(f_dates[j_d])
                daily_rows.append({
                    "arm": arm,
                    "fold": fold.name,
                    "date": dt_str,
                    "net_return": float(nr[j_d]),
                    "gross_return": float(gr[j_d]),
                    "spot_contrib": float(sp_c[j_d]),
                    "carry_contrib": float(ca_c[j_d]),
                    "transaction_cost": float(tc[j_d]),
                    "turnover_l1": float(to_l1[j_d]),
                    "gross_exposure": float(g_exp[j_d]),
                    "paired_random_net_return": float(rand_nr[j_d]),
                })
                for c_i, (pname, ccy) in enumerate(zip(panel.pair_names, panel.currencies)):
                    if abs(w_test[j_d, c_i]) > 1e-9:
                        leg_rows.append({
                            "arm": arm,
                            "fold": fold.name,
                            "date": dt_str,
                            "pair": pname,
                            "currency": ccy,
                            "weight": float(w_test[j_d, c_i]),
                            "spot_ret": float(panel.spot_simple_ret[fold.test_start + j_d, c_i]),
                            "carry_ret": float(panel.carry_simple_ret[fold.test_start + j_d, c_i]),
                        })

        # Kosten- & Finanzierungs-Stresstests ohne Neutraining
        stress_results = {}
        for s_name, cm, haircut in (
            ("cost_0_00x", 0.0, 0.0),
            ("cost_1_25x", 1.25, 0.0),
            ("cost_1_50x", 1.50, 0.0),
            ("cost_1_25x_plus_50bps_carry_haircut", 1.25, 0.0050),
        ):
            s_daily = []
            for fold, w_test in zip(folds, fold_weights):
                s_nr, _, _, _, _, _, _, _, _ = evaluate_weight_path(
                    w_test,
                    panel.spot_simple_ret,
                    panel.carry_simple_ret,
                    panel.half_spread_rel,
                    panel.delta_days,
                    fold.test_start,
                    fold.test_end,
                    commission_per_side=commission_per_side,
                    cost_mult=cm,
                    annual_carry_haircut=haircut,
                )
                s_daily.append(s_nr)
            s_cat = np.concatenate(s_daily)
            s_eq = np.cumprod(np.maximum(1e-12, 1.0 + s_cat))
            s_wk = aggregate_to_iso_weeks(np.concatenate(daily_dates_all), s_cat).to_numpy()
            s_sr = float((s_wk.mean() / s_wk.std(ddof=1)) * math.sqrt(52.0)) if len(s_wk) > 1 and s_wk.std(ddof=1) > 1e-12 else 0.0
            stress_results[s_name] = {
                "mean_net_bps_week": float(s_wk.mean() * 1e4) if len(s_wk) else 0.0,
                "weekly_sharpe": s_sr,
                "total_return_pct": float((s_eq[-1] - 1.0) * 100.0) if len(s_eq) else 0.0,
            }

        cat_dates = np.concatenate(daily_dates_all)
        cat_net = np.concatenate(daily_net_all)
        cat_gross = np.concatenate(daily_gross_all)
        cat_cost = np.concatenate(daily_cost_all)
        cat_to = np.concatenate(daily_to_all)
        cat_exp = np.concatenate(daily_exp_all)
        cat_rand = np.concatenate(daily_rand_all)

        wk_net_s = aggregate_to_iso_weeks(cat_dates, cat_net)
        wk_gross_s = aggregate_to_iso_weeks(cat_dates, cat_gross)
        wk_rand_s = aggregate_to_iso_weeks(cat_dates, cat_rand)
        arm_weekly_net[arm] = wk_net_s

        wk_arr = wk_net_s.to_numpy()
        wk_ex_arr = (wk_net_s - wk_rand_s).to_numpy()
        n_wks = len(wk_arr)
        sd_wk = float(np.std(wk_arr, ddof=1)) if n_wks > 1 else 0.0
        sr_wk = float((wk_arr.mean() / sd_wk) * math.sqrt(52.0)) if sd_wk > 1e-12 else 0.0
        t_wk = float(wk_arr.mean() / (sd_wk / math.sqrt(n_wks))) if sd_wk > 1e-12 else 0.0
        p_one_sided = float(1.0 - student_t.cdf(t_wk, df=max(1, n_wks - 1)))

        sd_ex = float(np.std(wk_ex_arr, ddof=1)) if n_wks > 1 else 0.0
        t_ex = float(wk_ex_arr.mean() / (sd_ex / math.sqrt(n_wks))) if sd_ex > 1e-12 else 0.0
        ci_lo, ci_hi = moving_block_bootstrap_ci(wk_arr * 1e4)

        _, dsr_s32 = compute_weekly_dsr(t_wk, k_s32, wk_arr)
        _, dsr_proj = compute_weekly_dsr(t_wk, k_project, wk_arr)

        eq_full = np.cumprod(np.maximum(1e-12, 1.0 + cat_net))
        peaks = np.maximum.accumulate(np.r_[1.0, eq_full])[1:]
        maxdd = float(np.max(1.0 - eq_full / peaks)) if len(eq_full) else 0.0
        tot_ret = float(eq_full[-1] - 1.0) if len(eq_full) else 0.0

        fold_arr = np.asarray(fold_net_bps_wk, dtype=np.float64)
        pos_fold_share = float(np.mean(fold_arr > 0.0))
        rebalance_events = int(np.sum(cat_to > 1e-6))

        # Preregistrierte S-0032-Gates + Kosten-/Carry-Stress + Projekt-DSR
        passes_s32_card = bool(
            sr_wk >= 0.50
            and rebalance_events >= 100
            and maxdd <= 0.25
            and pos_fold_share >= 0.50
            and p_one_sided <= 0.10
            and stress_results["cost_1_25x_plus_50bps_carry_haircut"]["mean_net_bps_week"] > 0.0
        )
        passes_strict_project_dsr = bool(passes_s32_card and dsr_proj >= 0.95 and t_ex >= 2.0)

        arm_summaries[arm] = {
            "oos_days": int(len(cat_net)),
            "oos_weeks": int(n_wks),
            "rebalance_days": rebalance_events,
            "active_day_share": float(np.mean(cat_exp > 1e-6)),
            "flat_day_share": float(np.mean(cat_exp <= 1e-6)),
            "mean_gross_exposure": float(np.mean(cat_exp)),
            "mean_daily_l1_turnover": float(np.mean(cat_to)),
            "mean_gross_bps_week": float(wk_gross_s.mean() * 1e4),
            "mean_cost_bps_week": float((wk_gross_s.mean() - wk_net_s.mean()) * 1e4),
            "mean_net_bps_week": float(wk_arr.mean() * 1e4),
            "ci95_block_boot_bps_week": [ci_lo, ci_hi],
            "paired_random_net_bps_week": float(wk_rand_s.mean() * 1e4),
            "excess_over_random_bps_week": float(wk_ex_arr.mean() * 1e4),
            "weekly_sharpe": sr_wk,
            "t_week_net": t_wk,
            "t_week_excess": t_ex,
            "p_value_one_sided": p_one_sided,
            "dsr_series_k2": dsr_s32,
            "dsr_project_cumulative": dsr_proj,
            "k_project_used": k_project,
            "profitable_folds": int(np.sum(fold_arr > 0.0)),
            "total_folds": int(len(fold_arr)),
            "profitable_fold_share": pos_fold_share,
            "median_fold_net_bps_week": float(np.median(fold_arr)),
            "worst_fold_net_bps_week": float(np.min(fold_arr)),
            "total_return_pct": float(tot_ret * 100.0),
            "max_drawdown": maxdd,
            "stress_tests": stress_results,
            "passes_s32_registered_gates": passes_s32_card,
            "unlocks_post_2025_07_holdout": passes_strict_project_dsr,
        }

        if register_fwbg:
            from fwbg.research.study import register_trial

            cfg = {
                "study": "S-0032 FX daily 10:00-NY dollar-neutral hysteresis with BIS daily policy rates & CFTC TFF",
                "arm": arm,
                "timeframe": "1D",
                "execution_session": "10:00 America/New_York",
                "start_date": start_date,
                "end_date": "2025-06-30",
                "data_cutoff_exclusive": "2025-07-01",
                "symbols": list(panel.pair_names),
                "features": list(CURRENCY_FEATURE_NAMES) + ["g_jpy_chf_stress"],
                "commission_per_side": commission_per_side,
                "k_project_used": k_project,
                "bis_lag_calendar_days": 8,
                "tff_lag_calendar_days": 7,
                "funding_haircut_bps_per_year": 50.0,
                "funding_haircut_per_gross_notional": 0.005,
            }
            register_trial(
                research_id,
                cfg,
                list(panel.pair_names),
                {p: {"oos_weeks": n_wks, "portfolio_sharpe": sr_wk} for p in panel.pair_names},
                f"S-0032 preregistered arm {arm}; pre-holdout data <= 2025-06-30 only.",
            )

    # Gepaarter Wochen-Differenztest (EVO_CMA_HYSTERESIS minus RIDGE_TFF_BIS_REF)
    both_wk = pd.concat(
        [arm_weekly_net["RIDGE_TFF_BIS_REF"].rename("ridge"), arm_weekly_net["EVO_CMA_HYSTERESIS"].rename("cma")],
        axis=1,
    ).dropna()
    delta_bps = (both_wk["cma"] - both_wk["ridge"]).to_numpy() * 1e4
    d_lo, d_hi = moving_block_bootstrap_ci(delta_bps)

    pd.DataFrame(fold_rows).to_csv(output_dir / "folds.csv", index=False)
    pd.DataFrame(daily_rows).to_csv(output_dir / "daily_portfolio.csv", index=False)
    pd.DataFrame(leg_rows).to_csv(output_dir / "active_legs.csv", index=False)
    if saved_genomes:
        np.savez_compressed(output_dir / "cma_committee_genomes.npz", **saved_genomes)

    decision = (
        "UNLOCK_SINGLE_FINAL_HOLDOUT_2025H2_PLUS"
        if any(bool(s["unlocks_post_2025_07_holdout"]) for s in arm_summaries.values())
        else "NO_GO_DO_NOT_OPEN_HOLDOUT"
    )

    summary = {
        "research_id": research_id,
        "cutoff_exclusive": "2025-07-01",
        "holdout_prices_or_macro_loaded": False,
        "currencies": list(panel.currencies),
        "pairs": list(panel.pair_names),
        "preflight": preflight,
        "arms": arm_summaries,
        "paired_cma_minus_ridge_bps_week": {
            "weeks": int(len(delta_bps)),
            "mean_delta_bps_week": float(delta_bps.mean()) if len(delta_bps) else 0.0,
            "ci95_block_boot_bps_week": [d_lo, d_hi],
        },
        "decision": decision,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # Markdown-Auswertungsbericht schreiben
    md_lines = [
        f"# {research_id}: G10 FX 10:00-NY Dollar-Neutral Hysteresis (`BIS WS_CBPOL` + `CFTC TFF`)",
        "",
        f"## Entscheidung: `{decision}`",
        "",
        f"- **Paare (`Nicht-USD / USD`):** `{', '.join(panel.pair_names)}`",
        "- **Holdout ab `2025-07-01` geladen:** `Nein` (Preise, BIS-Zinsen & TFF-Streams stoppen vor Cutoff)",
        f"- **Preflight (Preis-/BIS-/TFF-Zukunftsschock + Dollar-Neutralitaet):** `PASS` (`max_net_usd = {preflight['max_abs_net_usd_exposure']:.2e}`)",
        f"- **Kumuliertes Projekt-`K_eff` fuer DSR:** `{k_project}` (`{prior_project_arms}` Vorarme + `2` S-0032-Arme)",
        "",
        "## Hauptergebnisse (`2014` bis `2025H1`)",
        "",
        "| Arm | Wochen | Flat-Quote | Ø Brutto-Exp. | Netto bps/Wo. | 95%-Block-CI | Wochen-Sharpe | Pos. Folds | MaxDD | 1,25× Kosten + 50 bps Carry-Haircut | DSR (`K_proj`) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm_n, s in arm_summaries.items():
        ci = s["ci95_block_boot_bps_week"]
        st_h = s["stress_tests"]["cost_1_25x_plus_50bps_carry_haircut"]["mean_net_bps_week"]
        md_lines.append(
            f"| `{arm_n}` | {s['oos_weeks']} | {s['flat_day_share']*100:.1f}% | {s['mean_gross_exposure']*100:.1f}% | "
            f"**{s['mean_net_bps_week']:+.2f}** | [{ci[0]:+.2f}, {ci[1]:+.2f}] | **{s['weekly_sharpe']:+.3f}** | "
            f"{s['profitable_folds']}/{s['total_folds']} | {s['max_drawdown']*100:.2f}% | {st_h:+.2f} bps/Wo. | {s['dsr_project_cumulative']:.4f} |"
        )
    md_lines += [
        "",
        f"- **Gepaarte Differenz (`EVO_CMA_HYSTERESIS` − `RIDGE_TFF_BIS_REF`):** "
        f"`{summary['paired_cma_minus_ridge_bps_week']['mean_delta_bps_week']:+.2f} bps/Woche` "
        f"(95%-Block-CI `[{d_lo:+.2f}, {d_hi:+.2f}]`).",
    ]
    (output_dir / "S-0032-Auswertung.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="S-0032 G10 FX Daily 10:00-NY Hysteresis Walk-Forward.")
    parser.add_argument("--dukascopy-dir", type=Path, required=True)
    parser.add_argument("--macro-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--research-id", type=str, default="S-0032")
    parser.add_argument("--start-date", type=str, default="2007-01-01")
    parser.add_argument("--first-test-year", type=int, default=2014)
    parser.add_argument("--exclude-nzd", action="store_true")
    parser.add_argument("--pop-size", type=int, default=40)
    parser.add_argument("--generations", type=int, default=24)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--prior-project-arms", type=int, default=206)
    args = parser.parse_args(argv)

    res = run_s32_study(
        dukascopy_dir=args.dukascopy_dir,
        macro_dir=args.macro_dir,
        output_dir=args.output_dir,
        research_id=args.research_id,
        start_date=args.start_date,
        first_test_year=args.first_test_year,
        include_nzd=not args.exclude_nzd,
        pop_size=args.pop_size,
        n_generations=args.generations,
        n_seeds=args.seeds,
        prior_project_arms=args.prior_project_arms,
        register_fwbg=True,
    )
    print("S-0032 abgeschlossen. Entscheidung:", res["decision"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
