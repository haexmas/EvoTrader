"""Estimate direction-free expansion probabilities at H1 quiet onsets."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from .cma_models import SimpleSepCMAES, weekly_cluster_stats
from .pipeline_20y import _asof_htf
from .quiet_events import GRID, event_windows, stage0_bars


def closed_context(levels: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Align only completed ranges to each H1 close. Never fill gaps with older bars."""
    index = pd.DatetimeIndex(levels["H1"].index)
    hour = index.tz_convert("America/New_York").hour * 2 * np.pi / 24
    features = pd.DataFrame({"sin": np.sin(hour), "cos": np.cos(hour)}, index=index)
    for level, age in (("H1", 1), ("H4", 4), ("D1", 24)):
        bars = levels[level]
        for n in GRID[level][0]:
            width = bars.H.rolling(n).max() - bars.L.rolling(n).min()
            recent = (bars.H - bars.L).rolling(n // 2).mean()
            average = (bars.H - bars.L).rolling(n).mean()
            values = pd.DataFrame(
                {
                    "close_ts": bars.index,
                    "contraction": recent / average.where(average > 0),
                    "drift": (bars.C - bars.O.shift(n - 1)).abs()
                    / width.where(width > 0),
                }
            )
            for key in ("contraction", "drift"):
                aligned, _ = _asof_htf(index - pd.Timedelta(hours=1), values, key, age)
                features[f"{level}_{n}_{key}"] = aligned
    return features


def onset_sample(
    bars: pd.DataFrame, context: pd.DataFrame, horizon: int
) -> pd.DataFrame:
    """Keep the shortest concurrent trigger and enforce one shared cooldown."""
    lengths, _, history = GRID["H1"]
    candidates = []
    for n in lengths:
        rows = event_windows(bars, n, horizon, history)
        candidates.append(
            rows.loc[rows.onset, ["bar", "strong", "barrier_bp"]].assign(length=n)
        )
    events = pd.concat(candidates).sort_index(kind="stable")
    events = events.loc[~events.index.duplicated()].join(context).dropna()
    events["end_utc"] = bars.index[events.bar.to_numpy() + horizon]
    events = events.loc[
        events.index.year.isin([2012, 2013])
        & (events.index.year == events.end_utc.dt.year)
    ]
    keep = []
    next_bar = 0
    for i, bar in enumerate(events.bar):
        if bar >= next_bar:
            keep.append(i)
            next_bar = bar + horizon
    return events.iloc[keep].copy()


def evolve_odds(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Average three regularized logistic fits in log-odds space."""
    if len(y) < 30 or np.unique(y).size != 2:
        raise ValueError("Need at least 30 training events and both outcomes")
    winners = []
    for seed in (17, 42, 73):
        optimizer = SimpleSepCMAES(x.shape[1], seed=seed)
        best = -np.inf
        for _ in range(60):
            population = optimizer.ask()
            logits = x @ population.T
            loss = np.logaddexp(0, logits) - y[:, None] * logits
            fitness = -loss.mean(axis=0) - 0.01 * np.square(population[:, 1:]).sum(
                axis=1
            )
            i = int(fitness.argmax())
            if fitness[i] > best:
                best = fitness[i]
                winner = population[i].copy()
            optimizer.tell(fitness)
        winners.append(winner)
    return np.mean(winners, axis=0)


def forecast_onsets(
    sample: pd.DataFrame, columns: pd.Index
) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = sample.loc[pd.DatetimeIndex(sample.index).year == 2012]
    test = sample.loc[pd.DatetimeIndex(sample.index).year == 2013].copy()
    if test.empty:
        raise ValueError("No complete 2013 evaluation events")
    y = train.strong.to_numpy(dtype=float)
    test["base"] = y.mean()
    weights = {}
    for name in ("clock", "H1", "MTF"):
        keys = [
            key
            for key in columns
            if key in ("sin", "cos")
            or name == "MTF"
            or (name == "H1" and key.startswith("H1_"))
        ]
        center = train[keys].mean()
        scale = train[keys].std(ddof=0).replace(0, 1)
        z = (sample[keys] - center) / scale
        z.insert(0, "bias", 1.0)
        w = evolve_odds(z.loc[train.index].to_numpy(), y)
        threshold = np.quantile(expit(z.loc[train.index].to_numpy() @ w), 0.9)
        test[name] = expit(z.loc[test.index].to_numpy() @ w)
        test[f"{name}_threshold"] = threshold
        test[f"{name}_alert"] = test[name] >= threshold
        # Export coefficients for unscaled inputs.
        raw = pd.Series(w, index=z.columns)
        raw.loc[keys] = raw.loc[keys] / scale
        raw.loc["bias"] -= raw.loc[keys] @ center
        weights[name] = raw
    return test, pd.DataFrame(weights).fillna(0.0)


def expansion_study(source: Path, output: Path) -> None:
    levels = stage0_bars(source)
    context = closed_context(levels)
    output.mkdir(parents=True, exist_ok=True)
    stats = []
    for horizon in GRID["H1"][1]:
        sample = onset_sample(levels["H1"], context, horizon)
        test, weights = forecast_onsets(sample, context.columns)
        test.to_csv(output / f"predictions_{horizon}.csv", index_label="close_utc")
        weights.to_csv(output / f"weights_{horizon}.csv", index_label="feature")
        actual = test.strong.to_numpy(dtype=float)
        weeks = (
            (test.index - pd.Timestamp("2012-12-31", tz="UTC")).days // 7
        ).to_numpy()
        for model in ("base", "clock", "H1", "MTF"):
            p = test[model].to_numpy()
            errors = (actual - p) ** 2
            diff = errors - (actual - test.H1.to_numpy()) ** 2
            delta, _, se, _ = weekly_cluster_stats(
                diff, np.arange(len(diff)), weeks, 0, len(diff)
            )
            alerts = (
                test[f"{model}_alert"].to_numpy()
                if model != "base"
                else np.zeros(len(test), dtype=bool)
            )
            stats.append(
                {
                    "hours": horizon,
                    "model": model,
                    "train": len(sample) - len(test),
                    "test": len(test),
                    "hits": int(actual.sum()),
                    "alerts": int(alerts.sum()),
                    "alert_hits": int(actual[alerts].sum()),
                    "mean_p": p.mean(),
                    "brier": errors.mean(),
                    "vs_H1": delta,
                    "low": delta - 1.96 * se,
                    "high": delta + 1.96 * se,
                }
            )
    pd.DataFrame(stats).to_csv(
        output / "comparison.csv", index=False, float_format="%.7f"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    expansion_study(args.source, args.output)
