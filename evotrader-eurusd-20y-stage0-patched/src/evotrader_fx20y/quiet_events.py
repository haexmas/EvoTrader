"""Descriptive EUR/USD event study inside the Stage 0 time boundary."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .tz_sessions import NY_TZ, aggregate_ny17_htf, build_fx_calendar

# Lookback lengths, forecast horizons and historical reference in completed bars.
GRID = {
    "H1": ((6, 24, 72), (6, 24), 1440),
    "H4": ((4, 12, 30), (3, 12), 360),
    "D1": ((3, 10, 20), (2, 5), 120),
}


def stage0_bars(path: Path) -> dict[str, pd.DataFrame]:
    raw = pd.read_csv(path).rename(
        columns={
            "timestamp": "T",
            "open": "O",
            "high": "H",
            "low": "L",
            "close": "C",
            "volume": "V",
        }
    )
    t = raw.pop("T")
    raw.index = pd.to_datetime(
        t, unit="ms" if pd.api.types.is_numeric_dtype(t) else None, utc=True
    )
    raw = raw.loc[(raw.index >= "2007-01-01") & (raw.index < "2014-01-01")].sort_index()
    if (
        raw.empty
        or raw.index.has_duplicates
        or (raw.index != raw.index.floor("h")).any()
    ):
        raise ValueError("Expected unique hourly UTC timestamps in 2007–2013")
    raw = raw[["O", "H", "L", "C", "V"]].astype(float)
    if not np.isfinite(raw.values).all() or (raw.V < 0).any():
        raise ValueError("Invalid quotes or volume")
    # Keep missing trading hours explicit so a window cannot silently bridge a gap.
    hours = pd.date_range(raw.index.min(), raw.index.max(), freq="h")
    shifted = hours.tz_convert(NY_TZ).tz_localize(None) - pd.Timedelta(hours=17)
    bars = raw.reindex(hours[~shifted.day_of_week.isin([4, 5])])
    bars["real"] = bars.V > 0
    bars.loc[~bars.real, ["O", "H", "L", "C"]] = np.nan
    if (
        (bars.L <= 0).any()
        or (bars.L > bars[["O", "C"]].min(axis=1)).any()
        or (bars.H < bars[["O", "C"]].max(axis=1)).any()
    ):
        raise ValueError("Invalid OHLC range")
    cal = build_fx_calendar(bars.index)
    levels = {}
    for name, ids, size in [
        ("H1", np.arange(len(bars)), 1),
        ("H4", cal.fx_h4_id, 4),
        ("D1", cal.fx_day_id, 24),
    ]:
        complete = aggregate_ny17_htf(bars, ids, size).set_index("close_ts")
        ends = bars.index[np.r_[np.diff(ids) != 0, True]] + pd.Timedelta(hours=1)
        levels[name] = complete.reindex(ends)
    return levels


def event_windows(
    bars: pd.DataFrame, length: int, horizon: int, history: int
) -> pd.DataFrame:
    c = bars.C
    width = bars.H.rolling(length).max() - bars.L.rolling(length).min()
    span = width / c
    # The reference observations end before the current lookback starts.
    prior = span.shift(length).rolling(history, min_periods=history // 2)
    quiet = span <= prior.quantile(0.2)
    scale = (
        c.pct_change(horizon, fill_method=None)
        .abs()
        .where(c.rolling(horizon + 1).count() == horizon + 1)
    )
    barrier = (
        scale.shift(length).rolling(history, min_periods=history // 2).quantile(0.9)
    )
    future = pd.concat([c.shift(-i) / c - 1 for i in range(1, horizon + 1)], axis=1)
    end = future.iloc[:, -1]
    peak, trough = future.max(axis=1), future.min(axis=1)
    crossed = future.abs().ge(barrier, axis=0)
    outcome = np.select(
        [end >= barrier, end <= -barrier, crossed.any(axis=1)],
        ["up", "down", "reverted"],
        default="none",
    )
    half = length // 2
    recent = bars.H.rolling(half).max() - bars.L.rolling(half).min()
    earlier = (
        bars.H.rolling(length - half).max() - bars.L.rolling(length - half).min()
    ).shift(half)
    result = pd.DataFrame(
        {
            "bar": np.arange(len(c)),
            "year": c.index.year,
            "hour_ny": c.index.tz_convert(NY_TZ).hour,
            "quiet": quiet,
            "onset": quiet
            & ~quiet.shift(fill_value=False)
            & span.shift().notna()
            & prior.median().shift().gt(0),
            "span_bp": span * 1e4,
            "relative_span": span / prior.median(),
            "contracting": recent < earlier,
            "drift": (c - bars.O.shift(length - 1)) / width,
            "barrier_bp": barrier * 1e4,
            "end_bp": end * 1e4,
            "peak_bp": peak * 1e4,
            "trough_bp": trough * 1e4,
            "first_hit": np.where(
                crossed.any(axis=1), crossed.values.argmax(axis=1) + 1, 0
            ),
            "outcome": outcome,
            "strong": end.abs() >= barrier,
        },
        index=c.index,
    )
    valid = (
        (width > 0) & (barrier > 0) & prior.median().gt(0) & future.notna().all(axis=1)
    )
    # Select starts before consulting their outcomes. Avoid counting adjacent
    # decisions on a single move as separate events within this configuration.
    selected = np.zeros(len(c), dtype=bool)
    next_bar = 0
    for i in np.flatnonzero(result.onset & valid):
        if i >= next_bar:
            selected[i] = True
            next_bar = i + horizon
    result["selected"] = selected
    return result.loc[valid]


def shape_groups(bars: pd.DataFrame, rows: pd.DataFrame, length: int) -> pd.Series:
    """Freeze three normalized price paths before the final sandbox year."""
    from scipy.cluster.vq import kmeans2, vq

    events = rows.loc[rows.selected]
    train = (events.year < 2013).to_numpy()
    labels = pd.Series("ungrouped", index=events.index)
    if train.sum() < 30:
        return labels
    positions = events.bar.to_numpy()[:, None] + np.arange(1 - length, 1)
    prices = bars.C.to_numpy()[positions]
    widths = bars.H.to_numpy()[positions].max(axis=1) - bars.L.to_numpy()[
        positions
    ].min(axis=1)
    paths = (prices - bars.O.to_numpy()[positions[:, 0], None]) / widths[:, None]
    if len(np.unique(paths[train], axis=0)) < 3:
        return labels
    centers, _ = kmeans2(paths[train], 3, iter=30, minit="++", seed=42)
    ordered = centers[centers[:, -1].argsort()]
    groups, _ = vq(paths, ordered)
    labels[:] = np.array(["A", "B", "C"])[groups]
    return labels


def event_summary(rows: pd.DataFrame) -> dict[str, float]:
    controls = rows.loc[~rows.quiet]
    rates = controls.groupby(["year", "hour_ny"]).strong.mean()
    events = rows.loc[rows.selected]
    matched = events.join(rates.rename("control"), on=["year", "hour_ny"]).dropna(
        subset=["control"]
    )
    return {
        "events": len(events),
        "up": int((events.outcome == "up").sum()),
        "down": int((events.outcome == "down").sum()),
        "reverted": int((events.outcome == "reverted").sum()),
        "none": int((events.outcome == "none").sum()),
        "strong_pct": 100 * events.strong.mean(),
        "all_pct": 100 * rows.strong.mean(),
        "matched": len(matched),
        "control_pct": 100 * matched.control.mean(),
        "difference_pp": 100 * (matched.strong - matched.control).mean(),
    }


def run_catalog(source: Path, output: Path, charts: bool = False) -> None:
    levels = stage0_bars(source)
    output.mkdir(parents=True, exist_ok=True)
    summaries = []
    details = []
    for level, (lengths, horizons, history) in GRID.items():
        bars = levels[level]
        for length in lengths:
            for horizon in horizons:
                rows = event_windows(bars, length, horizon, history)
                if rows.empty:
                    raise ValueError(
                        f"Insufficient complete {level} history for {length}/{horizon}"
                    )
                config = {"level": level, "length": length, "horizon": horizon}
                summaries.append({**config, **event_summary(rows)})
                for year, block in rows.groupby("year"):
                    summaries.append({**config, "year": year, **event_summary(block)})
                rows["pattern"] = shape_groups(bars, rows, length)
                details.append(rows.assign(**config))
                if charts:
                    from .quiet_charts import event_pages

                    event_pages(
                        bars,
                        rows.loc[rows.selected],
                        length,
                        horizon,
                        output / f"{level}_{length}_{horizon}.pdf",
                    )
    catalog = pd.concat(details)
    catalog.to_csv(
        output / "windows.csv.gz", index_label="close_utc", float_format="%.6f"
    )
    selected = catalog[catalog.selected]
    patterns = selected.groupby(["level", "length", "horizon", "pattern", "year"]).agg(
        events=("strong", "size"),
        mean_drift=("drift", "mean"),
        strong_pct=("strong", "mean"),
        up=("outcome", lambda x: (x == "up").sum()),
        down=("outcome", lambda x: (x == "down").sum()),
    )
    patterns["strong_pct"] *= 100
    patterns.to_csv(output / "patterns.csv", float_format="%.3f")
    selected.to_csv(output / "events.csv", index_label="close_utc", float_format="%.6f")
    pd.DataFrame(summaries).to_csv(
        output / "summary.csv", index=False, float_format="%.3f"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--charts", action="store_true")
    args = parser.parse_args()
    run_catalog(args.source, args.output, args.charts)
