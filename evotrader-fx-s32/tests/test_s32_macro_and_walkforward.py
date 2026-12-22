from __future__ import annotations

import io
import tempfile
import unittest
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd

from evotrader_fx_s32.macro_fetchers import (
    BIS_AREA_MAP,
    HOLDOUT_CUTOFF_EXCLUSIVE,
    TFF_CME_CONTRACTS,
    build_tff_feature_frames,
    compute_rate_available_date,
    parse_bis_cbpol_csv_bytes,
    parse_cftc_tff_text_stream,
)
from evotrader_fx_s32.panel_builder import EXEC_PAIRS, SAFE_HAVEN_STRESS_PAIRS, build_daily_10ny_panel
from evotrader_fx_s32.preflight import run_s32_preflight
from evotrader_fx_s32.simulator import evaluate_weight_path
from evotrader_fx_s32.walk_forward import run_s32_study


def _build_synthetic_s32_environment(root: Path, start_date: str = "2011-01-03", n_days: int = 1_650) -> tuple[Path, Path]:
    """Erzeugt realistische synthetische H1-Dukascopy-, BIS-Tageszins- & CFTC-TFF-Daten fuer End-to-End-Tests."""
    duka_dir = root / "duka"
    macro_dir = root / "macro"
    (macro_dir / "bis_rates").mkdir(parents=True, exist_ok=True)
    (macro_dir / "cftc_tff").mkdir(parents=True, exist_ok=True)
    duka_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(3200)
    # Stundengitter (nur Wochentage fuer kompakten, schnellen Test)
    b_days = pd.bdate_range(start_date, periods=n_days, tz="UTC")
    # 24 Stunden pro Geschaeftstag
    ts_list = [d + pd.Timedelta(hours=h) for d in b_days for h in range(24)]
    idx = pd.DatetimeIndex(ts_list)
    n_h = len(idx)

    all_pairs = sorted({p for p, _, _ in EXEC_PAIRS} | set(SAFE_HAVEN_STRESS_PAIRS))
    ccy_factors = {
        c: np.cumsum(rng.normal(0.0, 0.0005, size=n_h))
        for c in ("EUR", "USD", "GBP", "JPY", "CHF", "AUD", "CAD", "NZD")
    }

    for pair in all_pairs:
        base_p = 110.0 if "JPY" in pair else 1.15
        lp = np.log(base_p) + ccy_factors[pair[:3]] - ccy_factors[pair[3:]] + rng.normal(0.0, 0.00015, size=n_h)
        c = np.exp(lp)
        o = np.r_[c[0], c[:-1]]
        h = np.maximum(o, c) * (1.0 + np.abs(rng.normal(0.0, 0.0004, size=n_h)))
        l = np.minimum(o, c) * (1.0 - np.abs(rng.normal(0.0, 0.0004, size=n_h)))
        sp = np.full(n_h, 0.012 if "JPY" in pair else 0.00008)
        pd.DataFrame({
            "T": idx.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "O": o, "H": h, "L": l, "C": c, "V": 500.0, "S": sp,
        }).to_csv(duka_dir / f"{pair}_HOUR_1.csv", index=False)

    # Synthetische BIS-Zinsen (vor 2011 startend)
    rate_days = pd.bdate_range("2010-01-01", periods=n_days + 300)
    rate_days = rate_days[rate_days < pd.Timestamp("2025-06-25")]
    base_levels = {"USD": 2.0, "EUR": 1.0, "GBP": 2.2, "JPY": -0.1, "AUD": 3.5, "CAD": 1.8, "CHF": 0.2, "NZD": 3.8}
    for ccy, lvl in base_levels.items():
        r_series = lvl + np.cumsum(rng.normal(0.0, 0.01, size=len(rate_days)))
        avail = rate_days + pd.Timedelta(days=1)
        df_r = pd.DataFrame({
            "observation_date": rate_days,
            "annual_rate_pct": r_series,
            "available_date": avail,
        })
        df_r = df_r[df_r["available_date"] < HOLDOUT_CUTOFF_EXCLUSIVE]
        df_r.to_csv(macro_dir / "bis_rates" / f"{ccy}_bis_daily_policy.csv", index=False)

    # Synthetische CFTC-TFF-Wochenreihen (ab 2009 fuer 52w-Rollfenster-Warmup)
    tuesdays = pd.date_range("2009-01-06", periods=(n_days // 5) + 140, freq="W-TUE")
    raw_tff = {}
    for ccy in TFF_CME_CONTRACTS:
        rows = []
        am = 10_000.0
        dl = -8_000.0
        lv = 0.0
        for dt in tuesdays:
            av = dt + pd.Timedelta(days=7)
            if dt >= HOLDOUT_CUTOFF_EXCLUSIVE or av >= HOLDOUT_CUTOFF_EXCLUSIVE:
                continue
            am += float(rng.normal(0.0, 1200.0))
            dl -= float(rng.normal(0.0, 900.0))
            lv = 0.85 * lv + float(rng.normal(0.0, 2500.0))
            rows.append((dt, av, 150_000.0, dl, am, lv))
        raw_tff[ccy] = rows

    tff_frames = build_tff_feature_frames(raw_tff)
    for ccy, df_t in tff_frames.items():
        df_t.to_csv(macro_dir / "cftc_tff" / f"{ccy}_cftc_tff.csv", index=False)

    return duka_dir, macro_dir


class TestS32ParsersAndWalkForward(unittest.TestCase):
    def test_bis_availability_waits_eight_calendar_days_after_midweek_release_cycle(self) -> None:
        observations = pd.Series(pd.to_datetime(["2025-06-20", "2025-06-23"]))

        available = compute_rate_available_date(observations)

        self.assertEqual(
            available.tolist(),
            [pd.Timestamp("2025-06-28"), pd.Timestamp("2025-07-01")],
        )

    def test_fifty_bps_annual_haircut_is_charged_at_full_gross_exposure(self) -> None:
        weights = np.array([[0.25, -0.25, 0.25, -0.25]], dtype=np.float64)
        zeros = np.zeros((2, 4), dtype=np.float64)
        daily = np.array([365.0, 0.0], dtype=np.float64)

        net, _, _, carry, costs, _, _, _, _ = evaluate_weight_path(
            weights,
            zeros,
            zeros,
            zeros,
            daily,
            0,
            1,
            cost_mult=0.0,
            annual_carry_haircut=0.005,
            liquidate_at_end=False,
        )

        self.assertAlmostEqual(float(carry[0]), -0.005)
        self.assertAlmostEqual(float(net[0]), -0.005)
        self.assertAlmostEqual(float(costs[0]), 0.0)

    def test_bis_parser_handles_colon_flat_and_wide_formats_and_enforces_cutoff(self) -> None:
        # 1. BIS Flat-Format mit Doppelpunkt-Labels + Nach-Cutoff-Zeile (2025-07-02 muss verworfen werden!)
        lines = ["FREQ:Frequency,REF_AREA:Reference area,TIME_PERIOD:Time period,OBS_VALUE:Value"]
        for ccy, area in BIS_AREA_MAP.items():
            lines.append(f"D: Daily,{area}: Area Name,2025-06-20,3.25")
            lines.append(f"D: Daily,{area}: Area Name,2025-06-30,9.99")  # +8 Kalendertage = 2025-07-08 -> MUSS raus!
            lines.append(f"D: Daily,{area}: Area Name,2025-07-02,8.88")  # Nach Cutoff -> MUSS raus!
        raw_csv = "\n".join(lines).encode("utf-8")

        parsed = parse_bis_cbpol_csv_bytes(raw_csv, is_zip=False)
        self.assertEqual(set(parsed.keys()), set(BIS_AREA_MAP.keys()))
        for ccy, df in parsed.items():
            self.assertEqual(len(df), 1)
            self.assertLess(df["available_date"].max(), HOLDOUT_CUTOFF_EXCLUSIVE)
            self.assertAlmostEqual(float(df["annual_rate_pct"].iloc[0]), 3.25)

        # 2. BIS Wide-Column-ZIP
        wide_header = "FREQ,REF_AREA,2024-05-01,2025-07-03"
        wide_rows = [wide_header] + [f"D,{area},2.50,7.75" for area in BIS_AREA_MAP.values()]
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("WS_CBPOL_col.csv", "\n".join(wide_rows))
        parsed_w = parse_bis_cbpol_csv_bytes(buf.getvalue(), is_zip=True)
        for df in parsed_w.values():
            self.assertEqual(len(df), 1)
            self.assertEqual(df["observation_date"].iloc[0], pd.Timestamp("2024-05-01"))

    def test_cftc_tff_streaming_stops_before_parsing_post_cutoff_corrupt_values(self) -> None:
        header = (
            "Market_and_Exchange_Names,Report_Date_as_YYYY-MM-DD,CFTC_Contract_Market_Code,"
            "Open_Interest_All,Dealer_Positions_Long_All,Dealer_Positions_Short_All,"
            "Asset_Mgr_Positions_Long_All,Asset_Mgr_Positions_Short_All,"
            "Lev_Money_Positions_Long_All,Lev_Money_Positions_Short_All"
        )
        rows = [
            header,
            # Gueltige Vor-Cutoff-Zeilen (inkl. GBP Sterling -> GBP Namenswechsel & NZD 112741)
            "BRITISH POUND STERLING - CHICAGO MERCANTILE EXCHANGE,2021-06-08,096742,180000,20000,40000,50000,30000,35000,25000",
            "BRITISH POUND - CHICAGO MERCANTILE EXCHANGE,2024-06-11,096742,190000,25000,35000,55000,28000,40000,20000",
            "NEW ZEALAND DOLLAR - CHICAGO MERCANTILE EXCHANGE,2024-06-11,112741,65000,10000,20000,15000,8000,12000,9000",
            # Cross-Kontrakt & Micro-Kontrakt muessen ignoriert werden:
            "MICRO EURO FX - CHICAGO MERCANTILE EXCHANGE,2024-06-11,099741,50000,1000,1000,1000,1000,1000,1000",
            # 2025-06-24 + 7 Tage = 2025-07-01 (Verfuegbarkeit faellt in den Holdout -> MUSS vor Float-Parsing verworfen werden!)
            "EURO FX - CHICAGO MERCANTILE EXCHANGE,2025-06-24,099741,CORRUPT_POST_CUTOFF,X,X,X,X,X,X",
            "EURO FX - CHICAGO MERCANTILE EXCHANGE,2025-07-08,099741,CORRUPT_POST_CUTOFF,X,X,X,X,X,X",
        ]
        recs = parse_cftc_tff_text_stream(io.StringIO("\n".join(rows)), tff_delay_days=7)
        self.assertEqual(len(recs["GBP"]), 2)
        self.assertEqual(len(recs["NZD"]), 1)
        self.assertEqual(len(recs["EUR"]), 0)

    def test_preflight_causality_and_end_to_end_walk_forward(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            duka_dir, macro_dir = _build_synthetic_s32_environment(root, start_date="2011-01-03", n_days=1_350)
            out_dir = root / "out"

            summary = run_s32_study(
                dukascopy_dir=duka_dir,
                macro_dir=macro_dir,
                output_dir=out_dir,
                start_date="2011-01-03",
                first_test_year=2014,
                pop_size=12,
                n_generations=5,
                n_seeds=3,
                prior_project_arms=206,
                register_fwbg=False,
            )

            self.assertTrue(bool(summary["preflight"]["pass"]))
            self.assertEqual(summary["preflight"]["changed_feature_values_before_or_at_shock"], 0)
            self.assertLess(summary["preflight"]["max_abs_net_usd_exposure"], 1e-12)
            self.assertIn("RIDGE_TFF_BIS_REF", summary["arms"])
            self.assertIn("EVO_CMA_HYSTERESIS", summary["arms"])
            self.assertTrue((out_dir / "S-0032-Auswertung.md").is_file())
            self.assertTrue((out_dir / "daily_portfolio.csv").is_file())
            self.assertTrue((out_dir / "cma_committee_genomes.npz").is_file())

            # Pruefe exakt 0.0 Netto-USD-Exposure an jedem einzelnen OOS-Tag
            legs = pd.read_csv(out_dir / "active_legs.csv")
            if len(legs) > 0:
                max_day_usd = legs.groupby(["arm", "date"])["weight"].sum().abs().max()
                self.assertLess(float(max_day_usd), 1e-12)


if __name__ == "__main__":
    unittest.main()
