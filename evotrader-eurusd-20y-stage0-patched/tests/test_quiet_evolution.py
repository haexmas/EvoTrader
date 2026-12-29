import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from evotrader_fx20y.quiet_evolution import (
    closed_context,
    forecast_onsets,
    onset_sample,
)


def test_context_waits_for_the_close_and_respects_gaps() -> None:
    levels = {}
    for name, h in (("H1", 1), ("H4", 4), ("D1", 24)):
        idx = pd.date_range("2012-01-01", periods=720 // h, freq=f"{h}h", tz="UTC")
        levels[name] = pd.DataFrame({"H": 3.0, "L": 1.0, "O": 2.0, "C": 2.0}, index=idx)
    t = pd.Timestamp("2012-01-26", tz="UTC")
    levels["D1"].loc[t, "C"] = 3.0
    levels["H4"].loc[t, "C"] = 1.0
    levels["H4"].loc[t + pd.Timedelta(hours=4)] = np.nan
    frame = closed_context(levels)
    for col in ("D1_20_drift", "H4_30_drift"):
        assert frame.loc[t - pd.Timedelta(hours=1), col] == 0
        assert frame.loc[t, col] == 0.5
    assert np.isnan(frame.loc[t + pd.Timedelta(hours=5), "H4_30_drift"])


def test_context_older_than_its_limit_is_dropped() -> None:
    levels = {}
    for name, h in (("H1", 1), ("H4", 4), ("D1", 24)):
        idx = pd.date_range("2012-01-01", periods=720 // h, freq=f"{h}h", tz="UTC")
        levels[name] = pd.DataFrame({"H": 3.0, "L": 1.0, "O": 2.0, "C": 2.0}, index=idx)
    last = pd.Timestamp("2012-01-26", tz="UTC")
    resumed = last + pd.Timedelta(hours=48)
    for name in ("H4", "D1"):
        index = levels[name].index
        levels[name] = levels[name].loc[(index <= last) | (index >= resumed)]
    frame = closed_context(levels)
    for col, age in (("H4_30_drift", 4), ("D1_20_drift", 24)):
        assert frame.loc[last + pd.Timedelta(hours=age), col] == 0
        assert np.isnan(frame.loc[last + pd.Timedelta(hours=age + 1), col])
        assert frame.loc[resumed, col] == 0


def test_pooled_onsets_purge_year_boundary_and_overlap() -> None:
    idx = pd.date_range("2012-10-01", periods=4000, freq="h", tz="UTC")
    c = 1 + np.random.default_rng(42).normal(0, 0.001, len(idx)).cumsum(
        dtype=np.float64
    )
    bars = pd.DataFrame({"O": c, "H": c + 0.001, "L": c - 0.001, "C": c}, index=idx)
    events = onset_sample(bars, pd.DataFrame(index=idx), 24)
    dates = pd.DatetimeIndex(events.index)
    assert set(dates.year) == {2012, 2013}
    assert (events.end_utc.dt.year == dates.year).all()
    assert np.diff(events.bar).min() >= 24


def test_test_labels_never_change_probabilities_or_alerts() -> None:
    idx = pd.date_range("2012-11-01", periods=100, tz="UTC")
    columns = pd.Index(["sin", "cos", "H1_6_drift", "H4_4_drift", "D1_3_drift"])
    sample = pd.DataFrame(
        np.random.default_rng(17).normal(size=(100, 5)), columns=columns, index=idx
    )
    sample["strong"] = np.arange(100) % 7 == 0
    predictions, weights = forecast_onsets(sample, columns)
    sample.loc["2013":, "strong"] = ~sample.loc["2013":, "strong"]
    changed, other = forecast_onsets(sample, columns)
    pd.testing.assert_frame_equal(weights, other)
    pd.testing.assert_frame_equal(
        predictions.drop(columns="strong"), changed.drop(columns="strong")
    )
    for name in ("clock", "H1", "MTF"):
        logit = (
            predictions[columns] @ weights.loc[columns, name]
            + weights.loc["bias", name]
        )
        np.testing.assert_allclose(expit(logit), predictions[name])
    sample["strong"] = False
    with pytest.raises(ValueError, match="both outcomes"):
        forecast_onsets(sample, columns)
