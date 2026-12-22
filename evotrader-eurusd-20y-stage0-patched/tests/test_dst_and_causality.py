from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

from evotrader_fx20y.pipeline_20y import SIGNAL_PAIRS, build_eurusd_20y_store, run_20y_shock_tests
from evotrader_fx20y.tz_sessions import build_fx_calendar


def create_synthetic_28pair_dir(root: Path, start: str = "2012-01-02", hours: int = 3_600) -> None:
    rng = np.random.default_rng(77)
    idx = pd.date_range(start, periods=hours, freq="1h", tz="UTC")
    cal = build_fx_calendar(idx)
    open_m = ~np.isin((idx.tz_convert("America/New_York").tz_localize(None) - pd.Timedelta(hours=17)).dayofweek, [4, 5])
    idx = idx[open_m]
    cal = build_fx_calendar(idx)
    n = len(idx)

    # Gemeinsame latente Waehrungsfaktoren fuer realistische 28-Paar-Struktur
    ccy_log = {c: np.cumsum(rng.normal(0.0, 0.0007, size=n)) for c in ("EUR", "USD", "GBP", "JPY", "CHF", "AUD", "CAD", "NZD")}

    for pair in SIGNAL_PAIRS:
        base_p = 105.0 if "JPY" in pair else 1.15
        log_p = np.log(base_p) + ccy_log[pair[:3]] - ccy_log[pair[3:]] + rng.normal(0.0, 0.0002, size=n)
        c = np.exp(log_p)
        o = np.r_[c[0], c[:-1]]
        w_up = np.abs(rng.normal(0.0, 0.0005, size=n)) * c
        w_dn = np.abs(rng.normal(0.0, 0.0005, size=n)) * c
        h = np.maximum(o, c) + w_up
        l = np.minimum(o, c) - w_dn

        # Stundengenaue Spread-Spalte S: in London enger als im Rollover
        sp = np.where(np.isin(cal.session_id, [2, 3]), 0.00006, 0.00013) * (100.0 if "JPY" in pair else 1.0)
        df = pd.DataFrame({
            "T": idx.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "O": o,
            "H": h,
            "L": l,
            "C": c,
            "V": rng.uniform(100, 1000, size=n),
            "S": sp,
        })
        csv_p = root / f"{pair}_HOUR_1.csv"
        df.to_csv(csv_p, index=False)
        (root / f"{pair}_HOUR_1.quality.json").write_text(
            json.dumps({"spread_p90": float(np.quantile(sp, 0.90))}), encoding="utf-8"
        )


class TestDSTAnd20YCausality(unittest.TestCase):
    def test_dst_ny17_every_open_fx_day_has_24_bars(self) -> None:
        idx = pd.date_range("2011-01-01", "2015-12-31 23:00:00", freq="1h", tz="UTC")
        open_m = ~np.isin((idx.tz_convert("America/New_York").tz_localize(None) - pd.Timedelta(hours=17)).dayofweek, [4, 5])
        idx_open = idx[open_m]
        cal = build_fx_calendar(idx_open)

        counts = pd.Series(1, index=idx_open).groupby(cal.fx_day_id).sum()
        # Alle vollstaendigen inneren FX-Handelstage muessen trotz US/EU-Sommerzeitwechseln exakt 24 H1-Kerzen haben
        self.assertEqual(set(counts.iloc[1:-1].unique()), {24})
        # 4 Sessions partitionieren session_ok exakt
        self.assertTrue(bool(np.all((cal.session_id > 0) == cal.session_ok)))

    def test_mtf_shock_and_eurchf_peg_break_cap_and_cutoff(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            create_synthetic_28pair_dir(root, start="2013-06-01", hours=6_000)

            # 1. Harte Sandbox-Grenze < 2014-01-01 pruefen
            store = build_eurusd_20y_store(root, end_exclusive_utc="2014-01-01T00:00:00Z")
            max_close_ts = pd.to_datetime(store.timestamps, unit="s", utc=True).max() + pd.Timedelta(hours=1)
            self.assertLessEqual(max_close_ts, pd.Timestamp("2014-01-01T00:00:00Z"))
            self.assertIn("causal_hourly_rolling", store.spread_source)

            # 2. Doppelter Schocktest (EURUSD + EURCHF +20 % Peg-Break)
            res = run_20y_shock_tests(root, end_exclusive_utc="2014-01-01T00:00:00Z")
            self.assertTrue(bool(res["pass"]))
            self.assertEqual(res["changed_values_eurusd_shock"], 0)
            self.assertEqual(res["changed_values_eurchf_peg_shock"], 0)


if __name__ == "__main__":
    unittest.main()
