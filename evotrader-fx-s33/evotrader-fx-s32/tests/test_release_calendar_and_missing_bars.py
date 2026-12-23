from __future__ import annotations

import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from evotrader_fx_s32 import cftc_tff_positioning, macro_fetchers
from evotrader_fx_s32.cftc_release_calendar import LATE_RELEASES, report_available_date
from evotrader_fx_s32.cftc_tff_positioning import (
    TFF_CME_CONTRACTS,
    build_tff_feature_frames,
    load_or_fetch_cftc_tff,
    parse_cftc_tff_text_stream,
)
from evotrader_fx_s32.execution_microstructure import extract_execution_microstructure
from evotrader_fx_s32.macro_fetchers import load_or_fetch_bis_policy_rates
from evotrader_fx_s32.panel_builder import build_daily_10ny_panel
from evotrader_fx_s32.simulator import evaluate_weight_path
from test_s32_macro_and_walkforward import _build_synthetic_s32_environment


def _raw_records(report_dates: pd.DatetimeIndex) -> dict[str, list[tuple]]:
    rng = np.random.default_rng(11)
    return {
        ccy: [
            (day, day + pd.Timedelta(days=7), 1_000.0, *rng.normal(0.0, 100.0, size=3)) for day in report_dates
        ]
        for ccy in TFF_CME_CONTRACTS
    }


class TestCftcReleaseCalendar(unittest.TestCase):
    def test_late_reports_become_available_the_day_after_release(self) -> None:
        cases = {
            "2014-12-23": "2014-12-31",
            "2018-12-18": "2018-12-25",  # normal
            "2018-12-24": "2019-02-02",
            "2023-01-31": "2023-02-25",
            "2025-09-30": "2025-11-20",
            "2025-12-23": "2025-12-30",  # normal again
        }
        for report, expected in cases.items():
            self.assertEqual(report_available_date(pd.Timestamp(report)), pd.Timestamp(expected), report)
        self.assertEqual(
            report_available_date(pd.Timestamp("2025-09-30"), use_release_calendar=False), pd.Timestamp("2025-10-07")
        )

    def test_calendar_mode_rejects_delays_before_regular_publication(self) -> None:
        report = pd.Timestamp("2024-01-02")
        with self.assertRaisesRegex(ValueError, "at least 7"):
            report_available_date(report, delay_days=0)
        self.assertEqual(report_available_date(report, 0, use_release_calendar=False), report)

    def test_first_download_starts_from_an_empty_directory(self) -> None:
        header = (
            "Market_and_Exchange_Names,Report_Date_as_YYYY-MM-DD,CFTC_Contract_Market_Code,Open_Interest_All,"
            "Dealer_Positions_Long_All,Dealer_Positions_Short_All,Asset_Mgr_Positions_Long_All,"
            "Asset_Mgr_Positions_Short_All,Lev_Money_Positions_Long_All,Lev_Money_Positions_Short_All"
        )
        rng = np.random.default_rng(5)
        rows = [
            ",".join([spec["names"][0], f"{day:%Y-%m-%d}", spec["code_stripped"], "1000", *map(str, rng.integers(1, 99, 6))])
            for spec in TFF_CME_CONTRACTS.values()
            for day in pd.date_range("2025-12-23", "2026-12-15", freq="W-TUE")
        ]
        payload = io.BytesIO()
        with zipfile.ZipFile(payload, "w") as archive:
            archive.writestr("tff.txt", "\n".join([header, *rows]))
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            cftc_tff_positioning, "build_cftc_tff_urls", return_value=("https://example/fut_fin_txt_2026.zip",)
        ), patch.object(cftc_tff_positioning, "_http_get_bytes", return_value=payload.getvalue()) as download:
            frames = load_or_fetch_cftc_tff(Path(tmp), cutoff_exclusive=pd.Timestamp("2027-01-01"))
            download.assert_called_once()
        self.assertEqual(frames["EUR"]["available_date"].max(), pd.Timestamp("2026-12-22"))

    def test_release_calendar_never_reorders_reports(self) -> None:
        reports = sorted(LATE_RELEASES)
        available = [report_available_date(report) for report in reports]
        self.assertEqual(available, sorted(available))
        self.assertTrue(all(release > report for report, release in LATE_RELEASES.items()))

    def test_parser_drops_report_released_only_after_the_cutoff(self) -> None:
        text = (
            "Market_and_Exchange_Names,Report_Date_as_YYYY-MM-DD,CFTC_Contract_Market_Code,Open_Interest_All,"
            "Dealer_Positions_Long_All,Dealer_Positions_Short_All,Asset_Mgr_Positions_Long_All,"
            "Asset_Mgr_Positions_Short_All,Lev_Money_Positions_Long_All,Lev_Money_Positions_Short_All\n"
            "EURO FX - CHICAGO MERCANTILE EXCHANGE,2025-09-30,099741,100,1,1,1,1,1,1\n"
        )
        cutoff = pd.Timestamp("2025-11-01")
        self.assertEqual(parse_cftc_tff_text_stream(io.StringIO(text), cutoff_exclusive=cutoff)["EUR"], [])
        fixed = parse_cftc_tff_text_stream(io.StringIO(text), cutoff_exclusive=cutoff, use_release_calendar=False)
        self.assertEqual(len(fixed["EUR"]), 1)

    def test_semiweekly_reports_do_not_shorten_the_weekly_windows(self) -> None:
        cutoff = pd.Timestamp("2027-06-01")
        weekly = pd.date_range("2025-01-07", "2026-12-08", freq="W-TUE")
        mondays = pd.to_datetime(["2026-12-14", "2026-12-21", "2026-12-28"])
        raw = _raw_records(weekly.append(mondays))
        expected = build_tff_feature_frames(raw, cutoff_exclusive=cutoff)
        for rows in raw.values():
            rows.extend((day, day + pd.Timedelta(days=7), 1_000.0, 9e5, -9e5, 9e5)
                        for day in mondays + pd.Timedelta(days=2))
        actual = build_tff_feature_frames(raw, cutoff_exclusive=cutoff)
        for ccy in TFF_CME_CONTRACTS:
            pd.testing.assert_frame_equal(actual[ccy], expected[ccy])

    def test_fixed_lag_cache_is_rejected_and_left_untouched(self) -> None:
        cutoff = pd.Timestamp("2025-07-01")
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / "cftc_tff"
            cache.mkdir()
            frames = build_tff_feature_frames(_raw_records(pd.date_range("2022-01-04", "2024-01-02", freq="W-TUE")))
            for ccy, frame in frames.items():
                frame.to_csv(cache / f"{ccy}_cftc_tff.csv", index=False)
            before = {path: path.read_bytes() for path in cache.iterdir()}

            with self.assertRaisesRegex(RuntimeError, "neues Makro-Verzeichnis"):
                load_or_fetch_cftc_tff(Path(tmp), cutoff_exclusive=cutoff)
            registered = load_or_fetch_cftc_tff(Path(tmp), cutoff_exclusive=cutoff, use_release_calendar=False)

            self.assertEqual(len(registered["EUR"]), len(frames["EUR"]))
            self.assertEqual({path: path.read_bytes() for path in cache.iterdir()}, before)


class TestPostmortemMacroFetch(unittest.TestCase):
    def test_postmortem_fetch_is_locked_before_2027(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            macro_fetchers, "assert_final_postmortem_date", side_effect=RuntimeError("gesperrt")
        ), patch.object(macro_fetchers, "load_or_fetch_bis_policy_rates") as fetch:
            with self.assertRaisesRegex(RuntimeError, "gesperrt"):
                macro_fetchers.main(["--macro-dir", tmp, "--final-postmortem-2027"])
            fetch.assert_not_called()

    def test_postmortem_fetch_uses_final_cutoff_and_can_resume(self) -> None:
        rates = pd.DataFrame({"observation_date": [pd.Timestamp("2026-12-01")], "available_date": [pd.Timestamp("2026-12-09")]})
        tff = pd.DataFrame({"report_date": [pd.Timestamp("2026-12-08")], "available_date": [pd.Timestamp("2026-12-15")]})
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            macro_fetchers, "assert_final_postmortem_date"
        ), patch.object(macro_fetchers, "load_or_fetch_bis_policy_rates", return_value={"EUR": rates}) as bis, patch.object(
            macro_fetchers, "load_or_fetch_cftc_tff", side_effect=[OSError("offline"), {"EUR": tff}]
        ) as cftc, patch("builtins.print"):
            args = ["--macro-dir", tmp, "--final-postmortem-2027"]
            with self.assertRaises(OSError):
                macro_fetchers.main(args)
            self.assertEqual(macro_fetchers.main(args), 0)

            self.assertEqual(bis.call_args.kwargs["cutoff_exclusive"], pd.Timestamp("2027-01-01"))
            self.assertEqual(cftc.call_args.kwargs["cutoff_exclusive"], pd.Timestamp("2027-01-01"))
            self.assertTrue(cftc.call_args.kwargs["use_release_calendar"])
            audit = json.loads((Path(tmp) / "macro_cutoff_audit.json").read_text())
            self.assertTrue(audit["complete"])

    def test_postmortem_fetch_rejects_other_delays(self) -> None:
        for option in ("--tff-delay-days", "--rate-calendar-lag-days"):
            with tempfile.TemporaryDirectory() as tmp, patch("sys.stderr"), patch.object(
                macro_fetchers, "assert_final_postmortem_date"
            ), self.assertRaises(SystemExit):
                macro_fetchers.main(["--macro-dir", tmp, "--final-postmortem-2027", option, "14"])

    def test_postmortem_run_accepts_only_audited_and_unchanged_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "cftc_tff").mkdir()
            cache = root / "cftc_tff" / "EUR_cftc_tff.csv"
            cache.write_text("prepared\n")
            with self.assertRaisesRegex(RuntimeError, "complete"):
                macro_fetchers.require_postmortem_macro_audit(root)
            audit = {
                "complete": True, "cutoff_exclusive": "2027-01-01", "rate_calendar_lag_days": 8,
                "tff_delay_days": 7, "tff_release_calendar": True,
                "files_sha256": macro_fetchers._macro_file_hashes(root),
            }
            audit_path = root / "macro_cutoff_audit.json"
            audit_path.write_text(json.dumps(audit))
            macro_fetchers.require_postmortem_macro_audit(root)

            audit_path.write_text(json.dumps({**audit, "tff_delay_days": 14}))
            with self.assertRaisesRegex(RuntimeError, "tff_delay_days"):
                macro_fetchers.require_postmortem_macro_audit(root)
            audit_path.write_text(json.dumps(audit))
            cache.write_text("changed\n")
            with self.assertRaisesRegex(RuntimeError, "files_sha256"):
                macro_fetchers.require_postmortem_macro_audit(root)

    def test_postmortem_fetch_resumes_only_its_own_delays(self) -> None:
        for recorded in ({}, {"rate_calendar_lag_days": 8, "tff_delay_days": 8, "tff_release_calendar": True}):
            with tempfile.TemporaryDirectory() as tmp, patch.object(
                macro_fetchers, "assert_final_postmortem_date"
            ), patch.object(macro_fetchers, "load_or_fetch_bis_policy_rates") as fetch:
                audit_path = Path(tmp) / "macro_cutoff_audit.json"
                audit_path.write_text(json.dumps({"cutoff_exclusive": "2027-01-01", "complete": False, **recorded}))
                with self.assertRaisesRegex(RuntimeError, "Verzoegerungen"):
                    macro_fetchers.main(["--macro-dir", tmp, "--final-postmortem-2027"])
                fetch.assert_not_called()

    def test_postmortem_fetch_refuses_the_registered_macro_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, patch.object(macro_fetchers, "assert_final_postmortem_date"):
            (Path(tmp) / "bis_rates").mkdir()
            (Path(tmp) / "bis_rates" / "EUR_bis_daily_policy.csv").write_text("x\n")
            with self.assertRaisesRegex(RuntimeError, "leeres Makro-Verzeichnis"):
                macro_fetchers.main(["--macro-dir", tmp, "--final-postmortem-2027"])


class TestMissingExecutionBar(unittest.TestCase):
    def test_missing_next_bar_neither_blocks_today_nor_makes_the_exit_free(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            duka_dir, macro_dir = _build_synthetic_s32_environment(Path(tmp), n_days=400)
            rates = load_or_fetch_bis_policy_rates(macro_dir)
            tff = load_or_fetch_cftc_tff(macro_dir)

            def build(registered: bool = False):
                return build_daily_10ny_panel(
                    duka_dir, rates, tff, start_date="2011-01-03", registered_s32_conventions=registered
                )

            full = build()
            t, eur = 300, full.currencies.index("EUR")
            self.assertTrue(full.valid_mask[t - 1 : t + 2, eur].all())
            path = duka_dir / "EURUSD_HOUR_1.csv"
            bars = pd.read_csv(path)
            missing = pd.to_datetime(int(full.exec_ts_utc[t + 1]), unit="s", utc=True).strftime("%Y-%m-%dT%H:%M:%SZ")
            bars[bars["T"] != missing].to_csv(path, index=False)

            gap = build()
            np.testing.assert_array_equal(gap.dates, full.dates)
            self.assertTrue(gap.valid_mask[t, eur])
            self.assertFalse(gap.valid_mask[t + 1, eur])
            self.assertFalse(build(registered=True).valid_mask[t, eur])

            # The position is carried to the next available open, so no price move is lost.
            two_day_return = (1 + full.spot_simple_ret[t, eur]) * (1 + full.spot_simple_ret[t + 1, eur]) - 1
            self.assertAlmostEqual(gap.spot_simple_ret[t, eur], two_day_return, places=12)
            self.assertEqual(gap.spot_simple_ret[t + 1, eur], 0.0)

            weights = np.zeros((2, len(full.currencies)))
            weights[0, eur] = 0.25
            cost = evaluate_weight_path(
                weights, gap.spot_simple_ret, gap.carry_simple_ret, gap.half_spread_rel, gap.delta_days, t, t + 2,
                commission_per_side=0.0,
            )[4]
            self.assertGreater(gap.half_spread_rel[t + 2, eur], 0.0)
            self.assertAlmostEqual(cost[1], 0.25 * gap.half_spread_rel[t + 2, eur], places=15)

            micro = extract_execution_microstructure(duka_dir, rates, gap)
            for costs in (micro.worst_10_11_half_spread_rel, micro.delayed_11ny_half_spread_rel):
                self.assertAlmostEqual(costs[t + 1, eur], costs[t + 2, eur], places=15)
                self.assertGreater(costs[t + 1, eur], 0.0)

    def test_exit_uses_a_real_bar_on_a_day_outside_the_signal_grid(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            duka_dir, macro_dir = _build_synthetic_s32_environment(Path(tmp), n_days=400)
            rates = load_or_fetch_bis_policy_rates(macro_dir)
            tff = load_or_fetch_cftc_tff(macro_dir)
            full = build_daily_10ny_panel(duka_dir, rates, tff, start_date="2011-01-03")
            full_micro = extract_execution_microstructure(duka_dir, rates, full)
            t, eur = 300, full.currencies.index("EUR")
            missing_bar, thin_bar = pd.to_datetime(full.exec_ts_utc[[t + 1, t + 2]], unit="s", utc=True)
            for pair in ("EURUSD", "GBPUSD", "AUDUSD"):
                path = duka_dir / f"{pair}_HOUR_1.csv"
                bars = pd.read_csv(path)
                opened = pd.to_datetime(bars["T"], utc=True)
                if pair == "EURUSD":
                    drop = opened == missing_bar
                else:  # Two thin windows take day t + 2 below the six-currency threshold.
                    drop = (opened > missing_bar) & (opened < thin_bar)
                bars[~drop].to_csv(path, index=False)

            gap = build_daily_10ny_panel(duka_dir, rates, tff, start_date="2011-01-03")
            self.assertNotIn(full.dates[t + 2], gap.dates)
            self.assertTrue(gap.valid_mask[t, eur])
            expected = (1 + full.spot_simple_ret[t, eur]) * (1 + full.spot_simple_ret[t + 1, eur]) - 1
            self.assertAlmostEqual(gap.spot_simple_ret[t, eur], expected, places=12)
            self.assertAlmostEqual(gap.half_spread_rel[t + 1, eur], full.half_spread_rel[t + 2, eur], places=15)

            micro = extract_execution_microstructure(duka_dir, rates, gap)
            for name in ("worst_10_11_half_spread_rel", "delayed_11ny_half_spread_rel", "exec_10_11_range_rel"):
                self.assertAlmostEqual(
                    getattr(micro, name)[t + 1, eur], getattr(full_micro, name)[t + 2, eur], places=15
                )
            delayed = full_micro.delayed_11ny_spot_simple_ret
            self.assertAlmostEqual(
                micro.delayed_11ny_spot_simple_ret[t, eur],
                (1 + delayed[t, eur]) * (1 + delayed[t + 1, eur]) - 1, places=12,
            )

    def test_real_bars_survive_thin_windows_and_the_final_bar_is_required(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            duka_dir, macro_dir = _build_synthetic_s32_environment(Path(tmp), n_days=400)
            rates = load_or_fetch_bis_policy_rates(macro_dir)
            tff = load_or_fetch_cftc_tff(macro_dir)
            full = build_daily_10ny_panel(duka_dir, rates, tff, start_date="2011-01-03")
            t, eur = 300, full.currencies.index("EUR")
            path = duka_dir / "EURUSD_HOUR_1.csv"
            bars = pd.read_csv(path)
            opened = pd.to_datetime(bars["T"], utc=True)
            this_bar, next_bar = pd.to_datetime(full.exec_ts_utc[[t, t + 1]], unit="s", utc=True)

            bars[~((opened > this_bar) & (opened < next_bar))].to_csv(path, index=False)
            thin = build_daily_10ny_panel(duka_dir, rates, tff, start_date="2011-01-03")
            self.assertAlmostEqual(thin.spot_simple_ret[t, eur], full.spot_simple_ret[t, eur], places=15)
            self.assertAlmostEqual(thin.half_spread_rel[t + 1, eur], full.half_spread_rel[t + 1, eur], places=15)
            self.assertFalse(thin.valid_mask[t + 1, eur])
            registered = build_daily_10ny_panel(
                duka_dir, rates, tff, start_date="2011-01-03", registered_s32_conventions=True
            )
            self.assertFalse(registered.valid_mask[t, eur])

            last_day = pd.Timestamp(full.dates[-1]) + pd.Timedelta(days=int(full.delta_days[-1]))
            bars[opened < last_day.tz_localize("UTC")].to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "Schlusskerze.*EURUSD"):
                build_daily_10ny_panel(duka_dir, rates, tff, start_date="2011-01-03")


if __name__ == "__main__":
    unittest.main()
