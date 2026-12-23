from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from evo_trader._numba import HAS_NUMBA
from evo_trader.config import ExperimentConfig
from evo_trader.data.loader import OHLCVDataset, load_ohlcv_file
from evo_trader.data.synthetic import generate_synthetic_forex_ohlcv, generate_synthetic_ohlcv
from evo_trader.evaluation.walk_forward import run_walk_forward


DEFAULT_CONFIG_PATH = Path("configs/forex_majors_1h.toml")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Modulares Walk-Forward-Training fuer evolutionaere Forex- & Krypto-Agents."
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help=f"Pfad zur TOML-Konfigurationsdatei (Standard: {DEFAULT_CONFIG_PATH}, falls vorhanden).",
    )
    parser.add_argument(
        "--export-dir",
        type=str,
        default="",
        help="Optionaler Zielordner fuer OOS-Equity-CSV und trainierte Ensemble-Gewichte (.npy).",
    )
    args = parser.parse_args(argv)

    if args.config is not None:
        cfg_path = Path(args.config)
        if not cfg_path.is_file():
            parser.error(f"Konfigurationsdatei nicht gefunden: {cfg_path}")
        cfg = ExperimentConfig.from_toml(cfg_path)
    elif DEFAULT_CONFIG_PATH.is_file():
        cfg = ExperimentConfig.from_toml(DEFAULT_CONFIG_PATH)
    else:
        print(f"[Hinweis] {DEFAULT_CONFIG_PATH} fehlt - es gelten die eingebauten Standardwerte.")
        cfg = ExperimentConfig()

    if not HAS_NUMBA:
        print(
            "[Hinweis] Numba ist nicht installiert - laeuft im Python-Fallback "
            "(`pip install numba` fuer deutlich schnellere JIT-Simulation)."
        )

    extra_datasets: list[OHLCVDataset] = []

    if cfg.data.path:
        dataset = load_ohlcv_file(
            cfg.data.path,
            pip_size=cfg.data.pip_size,
            point_size=cfg.data.point_size,
            server_timezone=cfg.data.server_timezone,
        )
        for aux_p, aux_pip, aux_point in cfg.data.extra_train_sources():
            extra_datasets.append(
                load_ohlcv_file(
                    aux_p,
                    pip_size=aux_pip,
                    point_size=aux_point,
                    server_timezone=cfg.data.server_timezone,
                )
            )
        print(
            f"Marktdaten geladen: {cfg.data.path} ({dataset.n_bars} Kerzen, "
            f"Zusatzpaare={len(extra_datasets)}) | Numba JIT: {HAS_NUMBA}"
        )
    else:
        if cfg.data.synthetic_mode.lower() == "forex":
            dataset = generate_synthetic_forex_ohlcv(
                n_bars=cfg.data.synthetic_bars, seed=cfg.data.seed
            )
            print(
                f"Synthetischer 24/5-Forex-Benchmark ({dataset.symbol}, {dataset.n_bars} Kerzen, "
                f"Seed={cfg.data.seed}) | Numba JIT: {HAS_NUMBA}"
            )
        else:
            dataset = generate_synthetic_ohlcv(
                n_bars=cfg.data.synthetic_bars, seed=cfg.data.seed
            )
            print(
                f"Synthetischer 24/7-Benchmark ({dataset.n_bars} Kerzen, Seed={cfg.data.seed}) | "
                f"Numba JIT: {HAS_NUMBA}"
            )

    report = run_walk_forward(dataset, cfg, extra_train_datasets=extra_datasets, verbose=True)

    if args.export_dir:
        out_dir = Path(args.export_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        # 1. Verkettete Out-of-Sample-Renditen & Equity-Kurve als CSV speichern
        cum_ens = np.cumsum(report.chained_ensemble_returns)
        cum_bh = np.cumsum(report.chained_buy_hold_returns)
        df_oos = pd.DataFrame(
            {
                "step": np.arange(len(cum_ens), dtype=np.int64),
                "ensemble_step_log_ret": report.chained_ensemble_returns,
                "buy_hold_step_log_ret": report.chained_buy_hold_returns,
                "ensemble_cum_log_equity": cum_ens,
                "buy_hold_cum_log_equity": cum_bh,
                "ensemble_equity_mult": np.exp(cum_ens),
                "buy_hold_equity_mult": np.exp(cum_bh),
            }
        )
        csv_file = out_dir / "oos_equity_curve.csv"
        df_oos.to_csv(csv_file, index=False)

        # 2. Letztes validiertes Fold-Ensemble fuer Demo-/Shadow-Trading exportieren
        latest_weights = report.folds[-1].ensemble_weights
        weights_file = out_dir / "latest_fold_ensemble_weights.npy"
        np.save(weights_file, latest_weights)
        print(f"Ergebnisse exportiert nach: {out_dir} ({csv_file.name}, {weights_file.name})")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
