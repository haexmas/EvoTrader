from __future__ import annotations

import math
from collections.abc import Callable
from functools import lru_cache

import numpy as np

from evo_trader.config import ExperimentConfig, PolicyConfig
from evo_trader.data.loader import OHLCVDataset
from evo_trader.engine.backtest import make_backtest_kernels
from evo_trader.engine.fitness import aggregate_population_fitness
from evo_trader.evaluation.ensemble import make_ensemble_evaluator, select_diverse_top_k
from evo_trader.evaluation.multi_pair import PreparedMarketData, prepare_market_data
from evo_trader.evaluation.optimizer_factory import _build_optimizer
from evo_trader.evaluation.walk_forward_models import (
    CandidateEvaluation,
    FoldResult,
    WalkForwardReport,
    WalkForwardSplit,
)
from evo_trader.evaluation.walk_forward_splits import (
    _resolve_aux_train_end,
    build_walk_forward_splits,
)
from evo_trader.policies.candles import make_candle_policy
from evo_trader.policies.mlp import (
    build_mlp_param_scales,
    decode_effective_deadband,
    make_mlp_policy,
)

__all__ = [
    "CandidateEvaluation",
    "FoldResult",
    "WalkForwardReport",
    "WalkForwardSplit",
    "_build_optimizer",
    "_compute_max_drawdown_from_returns",
    "_resolve_aux_train_end",
    "build_walk_forward_splits",
    "run_walk_forward",
]


def _compute_max_drawdown_from_returns(log_returns: np.ndarray) -> float:
    if len(log_returns) == 0:
        return 0.0
    cum_eq = np.cumsum(log_returns)
    running_peak = np.maximum.accumulate(np.maximum(0.0, cum_eq))
    return float(np.max(running_peak - cum_eq))


@lru_cache(maxsize=2)
def _policy_kernels(
    n_mkt: int | None, hidden: int, deadband: float, evolve: bool
) -> tuple[Callable, Callable, Callable, np.ndarray]:
    """Bei CNNs ist die Fensterbreite dynamisch. Nur einmal pro Architektur kompilieren."""
    if n_mkt is None:
        policy, scales = make_candle_policy(
            PolicyConfig(n_hidden=hidden, deadband=deadband, evolve_deadband=evolve)
        )
    else:
        policy = make_mlp_policy(n_mkt, hidden, deadband, evolve)
        scales = build_mlp_param_scales(n_mkt, hidden, evolve)
    simulate, evaluate = make_backtest_kernels(policy, n_mkt, hidden, relative_pnl=n_mkt is None)
    ensemble = make_ensemble_evaluator(policy, n_mkt, hidden, relative_pnl=n_mkt is None)
    return simulate, evaluate, ensemble, scales


def run_walk_forward(
    dataset: OHLCVDataset,
    cfg: ExperimentConfig,
    extra_train_datasets: list[OHLCVDataset] | None = None,
    verbose: bool = True,
    capture_candidate_metrics: bool = False,
) -> WalkForwardReport:
    """
    Rollierendes Multi-Seed-Walk-Forward-Training mit:
    - optionalem Cross-Pair-Episoden-Sampling ueber `extra_train_datasets`,
    - optionalen IPOP-Restarts bei Stagnation (`stagnation_gens > 0`),
    - Anker-Validierung & diversifiziertem Mehrheits-Ensemble.
    """
    wf = cfg.walk_forward
    fit_cfg = cfg.fitness
    exec_cfg = cfg.execution
    pol_cfg = cfg.policy

    primary = prepare_market_data(dataset, cfg)
    aux_prepared: list[PreparedMarketData] = [
        prepare_market_data(aux_ds, cfg) for aux_ds in (extra_train_datasets or [])
    ]

    splits = build_walk_forward_splits(
        n_bars=dataset.n_bars,
        warmup_bars=wf.warmup_bars,
        train_bars=wf.train_bars,
        val_bars=wf.val_bars,
        test_bars=wf.test_bars,
        step_bars=wf.step_bars,
        purge_bars=wf.purge_bars,
        episode_len=wf.episode_len,
    )

    simulate_episode_fn, evaluate_pop_fn, evaluate_ensemble_fn, param_scales = _policy_kernels(
        None if pol_cfg.candle_lookback else primary.n_market_features,
        pol_cfg.n_hidden, pol_cfg.deadband, pol_cfg.evolve_deadband,
    )

    fold_results: list[FoldResult] = []
    chained_ens_chunks: list[np.ndarray] = []
    chained_bh_chunks: list[np.ndarray] = []

    if verbose:
        pair_info = f"1+{len(aux_prepared)} Paare" if aux_prepared else dataset.symbol
        print(
            f"Starte Walk-Forward [{pair_info}] ({len(splits)} Folds x {cfg.optimizer.n_seeds} Seeds | "
            f"Params={len(param_scales)}, Opt={cfg.optimizer.kind}, Pop={cfg.optimizer.pop_size}, Gens={cfg.optimizer.n_generations})"
        )
        print("-" * 114)
        print(
            f"{'Fold':>4} | {'OOS Fenster':>15} | {'Val Fit':>8} | {'Deadb':>6} | "
            f"{'Single OOS':>10} | {'Ens OOS':>10} | {'Ens MaxDD':>9} | {'Trades':>6} | {'Buy&Hold':>9}"
        )
        print("-" * 114)

    for split in splits:
        # Zulaessige Trainingsfenster fuer Hauptpaar + optionale Zusatzpaare bestimmen
        market_windows: list[tuple[PreparedMarketData, int, int]] = []
        market_windows.append((primary, split.train_start, split.train_end - wf.episode_len))
        for aux_m in aux_prepared:
            aux_end = _resolve_aux_train_end(primary.dataset, aux_m.dataset, split)
            aux_start = max(wf.warmup_bars, aux_end - wf.train_bars)
            if aux_end - wf.episode_len >= aux_start:
                market_windows.append((aux_m, aux_start, aux_end - wf.episode_len))

        val_anchor_starts = np.linspace(
            split.val_start,
            split.val_end - wf.episode_len,
            num=wf.validation_anchor_eps,
            dtype=np.int64,
        )

        candidate_pool: list[np.ndarray] = []
        candidate_evaluations: list[CandidateEvaluation] = []
        fold_restarts = 0

        for s_idx in range(cfg.optimizer.n_seeds):
            run_seed = cfg.data.seed + split.fold_id * 1_000 + s_idx * 97
            ep_rng = np.random.default_rng(run_seed + 13)
            cur_pop_size = cfg.optimizer.pop_size
            optimizer = _build_optimizer(cfg, param_scales, seed=run_seed, pop_size_override=cur_pop_size)

            best_train_seen = -1e18
            gens_without_improve = 0

            for gen in range(1, cfg.optimizer.n_generations + 1):
                solutions = optimizer.ask()

                # Episoden gleichmaessig ueber alle verfuegbaren Trainings-Paare verteilen
                n_mkts = len(market_windows)
                base_eps = wf.episodes_per_gen // n_mkts
                rem_eps = wf.episodes_per_gen % n_mkts
                ep_score_blocks: list[np.ndarray] = []

                for m_idx, (mkt_data, m_start, m_max_start) in enumerate(market_windows):
                    m_n_eps = base_eps + (1 if m_idx < rem_eps else 0)
                    if m_n_eps <= 0:
                        continue
                    ep_starts = ep_rng.integers(
                        m_start, m_max_start + 1, size=m_n_eps, dtype=np.int64
                    )
                    raw_block = evaluate_pop_fn(
                        solutions,
                        mkt_data.market_features,
                        mkt_data.dataset.open,
                        mkt_data.dataset.close,
                        mkt_data.atr14,
                        mkt_data.vol_ratio,
                        mkt_data.exec_log_ret,
                        mkt_data.schedules.base_order_cost,
                        mkt_data.schedules.swap_long_bar,
                        mkt_data.schedules.swap_short_bar,
                        mkt_data.schedules.force_flat_mask,
                        ep_starts,
                        wf.episode_len,
                        exec_cfg.slippage_rate,
                        fit_cfg.alpha_out,
                        fit_cfg.kappa_dd,
                        fit_cfg.eps0,
                        fit_cfg.d_tol,
                        fit_cfg.lambda_dd,
                        fit_cfg.tau_free,
                        fit_cfg.lambda_l1,
                        fit_cfg.lambda_turn,
                        fit_cfg.n_min,
                        fit_cfg.lambda_min,
                    )
                    ep_score_blocks.append(raw_block[:, :, 0])

                combined_ep_scores = (
                    ep_score_blocks[0]
                    if len(ep_score_blocks) == 1
                    else np.hstack(ep_score_blocks)
                )
                pop_fitness = aggregate_population_fitness(
                    combined_ep_scores, solutions, fit_cfg.lambda_w
                )

                if capture_candidate_metrics:
                    candidate_val_raw = evaluate_pop_fn(
                        solutions,
                        primary.market_features,
                        primary.dataset.open,
                        primary.dataset.close,
                        primary.atr14,
                        primary.vol_ratio,
                        primary.exec_log_ret,
                        primary.schedules.base_order_cost,
                        primary.schedules.swap_long_bar,
                        primary.schedules.swap_short_bar,
                        primary.schedules.force_flat_mask,
                        val_anchor_starts,
                        wf.episode_len,
                        exec_cfg.slippage_rate,
                        fit_cfg.alpha_out,
                        fit_cfg.kappa_dd,
                        fit_cfg.eps0,
                        fit_cfg.d_tol,
                        fit_cfg.lambda_dd,
                        fit_cfg.tau_free,
                        fit_cfg.lambda_l1,
                        fit_cfg.lambda_turn,
                        fit_cfg.n_min,
                        fit_cfg.lambda_min,
                    )
                    candidate_val_fitness = aggregate_population_fitness(
                        candidate_val_raw[:, :, 0], solutions, fit_cfg.lambda_w
                    )
                    for candidate_idx, weights in enumerate(solutions):
                        _, _, _, _, candidate_trades, candidate_eq, candidate_dd = simulate_episode_fn(
                            weights,
                            primary.market_features,
                            primary.dataset.open,
                            primary.dataset.close,
                            primary.atr14,
                            primary.vol_ratio,
                            primary.exec_log_ret,
                            primary.schedules.base_order_cost,
                            primary.schedules.swap_long_bar,
                            primary.schedules.swap_short_bar,
                            primary.schedules.force_flat_mask,
                            split.test_start,
                            split.test_end - split.test_start,
                            exec_cfg.slippage_rate,
                            fit_cfg.alpha_out,
                            fit_cfg.kappa_dd,
                            fit_cfg.eps0,
                            fit_cfg.d_tol,
                            fit_cfg.lambda_dd,
                            fit_cfg.tau_free,
                            fit_cfg.lambda_l1,
                            fit_cfg.lambda_turn,
                            fit_cfg.n_min,
                            fit_cfg.lambda_min,
                            True,
                        )
                        candidate_evaluations.append(
                            CandidateEvaluation(
                                fold_id=split.fold_id,
                                seed_index=s_idx,
                                generation=gen,
                                population_index=candidate_idx,
                                train_fitness=float(pop_fitness[candidate_idx]),
                                validation_fitness=float(candidate_val_fitness[candidate_idx]),
                                oos_log_ret=float(candidate_eq),
                                oos_max_dd=float(candidate_dd),
                                oos_trades=int(candidate_trades),
                                weights=weights.copy(),
                            )
                        )
                optimizer.tell(solutions, pop_fitness)

                gen_best = float(np.max(pop_fitness))
                if gen_best > best_train_seen + 1e-4:
                    best_train_seen = gen_best
                    gens_without_improve = 0
                else:
                    gens_without_improve += 1

                if gen >= max(3, cfg.optimizer.n_generations // 4) and (
                    gen % wf.checkpoint_every == 0 or gen == cfg.optimizer.n_generations
                ):
                    candidate_pool.append(optimizer.center.copy())

                # Optionaler IPOP-Restart bei Stagnation (falls noch genug Rest-Budget da ist)
                if (
                    cfg.optimizer.stagnation_gens > 0
                    and gens_without_improve >= cfg.optimizer.stagnation_gens
                    and (cfg.optimizer.n_generations - gen) >= 8
                ):
                    candidate_pool.append(optimizer.center.copy())
                    fold_restarts += 1
                    cur_pop_size = int(round(cur_pop_size * max(1.1, cfg.optimizer.ipop_factor)))
                    optimizer = _build_optimizer(
                        cfg,
                        param_scales,
                        seed=run_seed + 500 + fold_restarts * 31,
                        pop_size_override=cur_pop_size,
                    )
                    best_train_seen = -1e18
                    gens_without_improve = 0

        candidates_arr = np.asarray(candidate_pool, dtype=np.float64)
        val_raw = evaluate_pop_fn(
            candidates_arr,
            primary.market_features,
            primary.dataset.open,
            primary.dataset.close,
            primary.atr14,
            primary.vol_ratio,
            primary.exec_log_ret,
            primary.schedules.base_order_cost,
            primary.schedules.swap_long_bar,
            primary.schedules.swap_short_bar,
            primary.schedules.force_flat_mask,
            val_anchor_starts,
            wf.episode_len,
            exec_cfg.slippage_rate,
            fit_cfg.alpha_out,
            fit_cfg.kappa_dd,
            fit_cfg.eps0,
            fit_cfg.d_tol,
            fit_cfg.lambda_dd,
            fit_cfg.tau_free,
            fit_cfg.lambda_l1,
            fit_cfg.lambda_turn,
            fit_cfg.n_min,
            fit_cfg.lambda_min,
        )
        val_fit = aggregate_population_fitness(val_raw[:, :, 0], candidates_arr, fit_cfg.lambda_w)

        best_idx = int(np.argmax(val_fit))
        best_single_w = candidates_arr[best_idx]
        learned_db = decode_effective_deadband(
            best_single_w, pol_cfg.deadband, pol_cfg.evolve_deadband
        )

        ensemble_weights = select_diverse_top_k(
            candidates_arr,
            val_fit,
            k=wf.ensemble_size,
            min_rms_dist=wf.min_ensemble_dist,
        )

        oos_len = split.test_end - split.test_start
        _, _, _, _, tr_single, eq_single, dd_single = simulate_episode_fn(
            best_single_w,
            primary.market_features,
            primary.dataset.open,
            primary.dataset.close,
            primary.atr14,
            primary.vol_ratio,
            primary.exec_log_ret,
            primary.schedules.base_order_cost,
            primary.schedules.swap_long_bar,
            primary.schedules.swap_short_bar,
            primary.schedules.force_flat_mask,
            split.test_start,
            oos_len,
            exec_cfg.slippage_rate,
            fit_cfg.alpha_out,
            fit_cfg.kappa_dd,
            fit_cfg.eps0,
            fit_cfg.d_tol,
            fit_cfg.lambda_dd,
            fit_cfg.tau_free,
            fit_cfg.lambda_l1,
            fit_cfg.lambda_turn,
            fit_cfg.n_min,
            fit_cfg.lambda_min,
            True,
        )

        ens_step_rets, eq_ens, dd_ens, tr_ens = evaluate_ensemble_fn(
            ensemble_weights,
            primary.market_features,
            primary.dataset.open,
            primary.dataset.close,
            primary.atr14,
            primary.vol_ratio,
            primary.exec_log_ret,
            primary.schedules.base_order_cost,
            primary.schedules.swap_long_bar,
            primary.schedules.swap_short_bar,
            primary.schedules.force_flat_mask,
            split.test_start,
            oos_len,
            exec_cfg.slippage_rate,
            True,
        )

        bh_slice = primary.exec_log_ret[split.test_start : split.test_end].copy()
        bh_ret = float(np.sum(bh_slice))

        fold_res = FoldResult(
            split=split,
            best_val_fitness=float(val_fit[best_idx]),
            learned_deadband=learned_db,
            ipop_restarts=fold_restarts,
            single_oos_log_ret=float(eq_single),
            single_oos_max_dd=float(dd_single),
            single_oos_trades=int(tr_single),
            ensemble_oos_log_ret=float(eq_ens),
            ensemble_oos_max_dd=float(dd_ens),
            ensemble_oos_trades=int(tr_ens),
            buy_hold_oos_log_ret=bh_ret,
            ensemble_step_returns=ens_step_rets,
            ensemble_weights=ensemble_weights.copy(),
            candidate_evaluations=candidate_evaluations,
        )
        fold_results.append(fold_res)
        chained_ens_chunks.append(ens_step_rets)
        chained_bh_chunks.append(bh_slice)

        if verbose:
            win_str = f"[{split.test_start}..{split.test_end})"
            print(
                f"{split.fold_id:4d} | {win_str:>15} | {fold_res.best_val_fitness:8.3f} | "
                f"{learned_db:6.3f} | {(math.exp(eq_single) - 1.0) * 100:+9.2f}% | "
                f"{(math.exp(eq_ens) - 1.0) * 100:+9.2f}% | "
                f"{(1.0 - math.exp(-dd_ens)) * 100:8.2f}% | "
                f"{int(tr_ens):6d} | {(math.exp(bh_ret) - 1.0) * 100:+8.2f}%"
            )

    chained_ens = np.concatenate(chained_ens_chunks)
    chained_bh = np.concatenate(chained_bh_chunks)
    total_ens_eq = float(np.sum(chained_ens))
    total_ens_dd = _compute_max_drawdown_from_returns(chained_ens)
    total_ens_trades = sum(f.ensemble_oos_trades for f in fold_results)
    total_single_eq = sum(f.single_oos_log_ret for f in fold_results)
    total_bh_eq = float(np.sum(chained_bh))

    if verbose:
        print("-" * 114)
        print(
            f"VERKETTETE OUT-OF-SAMPLE BILANZ (1x Nominal, {len(chained_ens)} Kerzen ueber {len(splits)} Folds):"
        )
        print(f"  Buy & Hold Referenz       : {(math.exp(total_bh_eq) - 1.0) * 100:+7.2f} %")
        print(f"  Bester Val-Single (Summe) : {(math.exp(total_single_eq) - 1.0) * 100:+7.2f} %")
        print(
            f"  Multi-Seed Ensemble       : {(math.exp(total_ens_eq) - 1.0) * 100:+7.2f} % | "
            f"MaxDD (1x) = {(1.0 - math.exp(-total_ens_dd)) * 100:5.2f} % | Trades = {total_ens_trades}"
        )

    return WalkForwardReport(
        folds=fold_results,
        chained_ensemble_returns=chained_ens,
        chained_buy_hold_returns=chained_bh,
        total_ensemble_log_ret=total_ens_eq,
        total_ensemble_max_dd=total_ens_dd,
        total_ensemble_trades=total_ens_trades,
        total_single_log_ret=total_single_eq,
        total_buy_hold_log_ret=total_bh_eq,
    )
