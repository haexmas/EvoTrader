from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from evotrader_fx20y.quiet_events import (
    event_summary,
    event_windows,
    shape_groups,
    stage0_bars,
)


def test_cutoff_and_incomplete_buckets(tmp_path: Path) -> None:
    idx = pd.date_range("2013-12-29 22:00", periods=90, freq="h", tz="UTC")
    raw = pd.DataFrame({"T": idx, "O": 1, "H": 2, "L": 0.9, "C": 1, "V": 1})
    raw.loc[1, "V"] = 0
    raw.loc[75, "C"] = 100
    path = tmp_path / "bars.csv"
    raw.to_csv(path, index=False)
    levels = stage0_bars(path)
    assert levels["H1"].index.max() == pd.Timestamp("2014-01-01", tz="UTC")
    for frame in levels.values():
        assert frame.C.isna().sum() >= 1
        assert frame.C.max() == 1
    assert levels["H4"].C.count() == 11
    pd.concat([raw, raw]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="unique"):
        stage0_bars(path)


def test_outcomes_do_not_change_inputs_or_overlap() -> None:
    rng = np.random.default_rng(42)
    idx = pd.date_range("2012-10-01", periods=4000, freq="h", tz="UTC")
    c = 1 + rng.normal(0, 0.001, len(idx)).cumsum(dtype=np.float64)
    bars = pd.DataFrame({"O": c, "H": c + 0.0002, "L": c - 0.0002, "C": c}, index=idx)
    base = event_windows(bars, 6, 6, 120)
    events = base[base.selected]
    assert np.diff(events.bar).min() >= 6
    assert events.quiet.all()
    t = events.index[0]
    i = int(events.bar.iloc[0])
    for move, label in [(1.2, "up"), (0.8, "down"), (1, "reverted")]:
        changed = bars.copy()
        changed.iloc[i + 1 : i + 6] = 1.2 * c[i]
        changed.iloc[i + 6] = move * c[i]
        result = event_windows(changed, 6, 6, 120)
        assert result.loc[t, "outcome"] == label
        assert result.loc[t, "first_hit"] == 1
        for key in ["span_bp", "drift", "barrier_bp", "selected", "contracting"]:
            assert result.loc[t, key] == base.loc[t, key]
    bars.iloc[i + 1] = np.nan
    assert t not in event_windows(bars, 6, 6, 120).index
    labels = shape_groups(
        pd.DataFrame({"O": c, "H": c + 0.0002, "L": c - 0.0002, "C": c}, index=idx),
        base,
        6,
    )
    assert set(labels) == set("ABC")
    bars.iloc[i + 1] = [c[i + 1], c[i + 1] + 0.0002, c[i + 1] - 0.0002, c[i + 1]]
    bars.loc["2013":] *= 2
    pd.testing.assert_series_equal(
        labels.loc[:"2012"], shape_groups(bars, base, 6).loc[:"2012"]
    )


def test_controls_match_year_and_local_hour() -> None:
    rows = pd.DataFrame(
        {
            "selected": [True, False, False, False],
            "quiet": [True, False, False, False],
            "year": [2012, 2013, 2012, 2012],
            "hour_ny": [7, 7, 9, 7],
            "strong": [True, True, True, False],
            "outcome": ["up", "up", "up", "none"],
        }
    )
    stats = event_summary(rows)
    assert stats["control_pct"] == 0 and stats["difference_pp"] == 100
