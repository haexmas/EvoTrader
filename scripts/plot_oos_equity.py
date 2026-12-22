"""
Visualisiert die exportierte Walk-Forward Out-of-Sample Equity-Kurve & den Drawdown.
Voraussetzung:
  1. Lauf mit Export: evo-trader --config configs/forex_majors_1h.toml --export-dir results/fx_h1
  2. Plot erzeugen  : python scripts/plot_oos_equity.py --csv results/fx_h1/oos_equity_curve.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def plot_equity(csv_path: Path, out_png: Path) -> None:
    import matplotlib.pyplot as plt

    df = pd.read_csv(csv_path)
    eq = df["ensemble_equity_mult"].to_numpy(dtype=np.float64)
    bh = df["buy_hold_equity_mult"].to_numpy(dtype=np.float64)
    peaks = np.maximum.accumulate(np.maximum(1.0, eq))
    dd_pct = (eq / peaks - 1.0) * 100.0

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True, gridspec_kw={"height_ratios": [2.3, 1.0]})
    ax1.plot(df["step"], (eq - 1.0) * 100.0, label="Multi-Seed Ensemble (1x Nominal, netto)", linewidth=1.6, color="#1b6ca8")
    ax1.plot(df["step"], (bh - 1.0) * 100.0, label="Buy & Hold Referenz", linewidth=1.1, alpha=0.75, color="#7f8c8d")
    ax1.axhline(0.0, color="#333333", linewidth=0.7, linestyle="--")
    ax1.set_ylabel("Kumulierte Rendite (%)")
    ax1.set_title("Walk-Forward Out-of-Sample Performance")
    ax1.legend(loc="upper left")
    ax1.grid(True, alpha=0.25)

    ax2.fill_between(df["step"], dd_pct, 0.0, color="#c0392b", alpha=0.30)
    ax2.plot(df["step"], dd_pct, color="#c0392b", linewidth=1.0)
    ax2.set_ylabel("Drawdown (%)")
    ax2.set_xlabel("Out-of-Sample Kerzen (verkettet)")
    ax2.grid(True, alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"Chart gespeichert unter: {out_png}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Erstellt Equity- und Drawdown-Chart aus oos_equity_curve.csv.")
    parser.add_argument("--csv", type=str, default="results/fx_h1/oos_equity_curve.csv")
    parser.add_argument("--out", type=str, default="")
    args = parser.parse_args()

    csv_file = Path(args.csv)
    out_png = Path(args.out) if args.out else csv_file.with_name("oos_equity_chart.png")
    plot_equity(csv_file, out_png)


if __name__ == "__main__":
    main()
