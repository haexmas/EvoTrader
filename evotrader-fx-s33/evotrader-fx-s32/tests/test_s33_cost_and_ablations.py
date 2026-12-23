from __future__ import annotations

import io
import json
import tempfile
import unittest
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import pandas as pd

from evotrader_fx_s32.ablation_suite import run_exploratory_mechanism_ablations
from evotrader_fx_s32.bis_policy_rates import build_bis_candidate_urls
from evotrader_fx_s32.cftc_tff_positioning import build_cftc_tff_urls
from evotrader_fx_s32 import bis_policy_rates, cftc_tff_positioning
from evotrader_fx_s32.macro_common import assert_final_postmortem_date
from evotrader_fx_s32.macro_fetchers import BIS_AREA_MAP, TFF_CME_CONTRACTS
from evotrader_fx_s32.frozen_cost_audit import (
    _spot_value_date,
    run_frozen_t251_cost_and_fragility_audit,
)
from evotrader_fx_s32.panel_builder import _read_cutoff_bounded_h1_csv
from evotrader_fx_s32.s33d_preholdout_dry_run import (
    _one_time_postmortem_lock,
    _verify_final_archive_coverage,
    _validate_final_window,
)
from evotrader_fx_s32.simulator import evaluate_weight_path
from evotrader_fx_s32.universe_readiness import audit_expansion_universe_readiness
from evotrader_fx_s32.walk_forward import run_s32_study
from test_s32_macro_and_walkforward import _build_synthetic_s32_environment


class TestS33CostAuditAndAblationSuite(unittest.TestCase):
    def test_future_macro_url_builders_cover_cutoff_year(self) -> None:
        cutoff = pd.Timestamp("2027-01-01")
        bis_urls = build_bis_candidate_urls(cutoff)
        tff_urls = build_cftc_tff_urls(cutoff)

        self.assertTrue(any("endPeriod=2026-12-31" in url for url in bis_urls))
        self.assertTrue(any("fut_fin_txt_2026.zip" in url for url in tff_urls))

    def test_final_postmortem_calendar_gate_and_one_time_lock(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "bis 2027-01-01"):
            assert_final_postmortem_date(datetime(2026, 12, 31, 23, 59, tzinfo=timezone.utc))

        with tempfile.TemporaryDirectory() as tmp:
            lock_path = Path(tmp) / "postmortem.lock"
            with _one_time_postmortem_lock(lock_path, "pinned-sha"):
                pass
            completion_path = lock_path.with_suffix(".completed.json")
            self.assertTrue(completion_path.is_file())
            self.assertEqual(json.loads(completion_path.read_text())["genome_sha256"], "pinned-sha")
            self.assertEqual(lock_path.read_text(), "")
            with self.assertRaisesRegex(RuntimeError, "bereits abgeschlossen"):
                with _one_time_postmortem_lock(lock_path, "pinned-sha"):
                    self.fail("Eine abgeschlossene Einmal-Sperre darf nicht erneut oeffnen.")

    def test_failed_final_postmortem_does_not_consume_one_time_lock(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lock_path = Path(tmp) / "postmortem.lock"
            with self.assertRaisesRegex(ValueError, "fixture failure"):
                with _one_time_postmortem_lock(lock_path, "pinned-sha"):
                    raise ValueError("fixture failure")
            with _one_time_postmortem_lock(lock_path, "pinned-sha"):
                pass

    def test_bis_rejected_candidate_does_not_replace_processed_cache(self) -> None:
        cutoff = pd.Timestamp("2027-01-01")
        with tempfile.TemporaryDirectory() as tmp:
            macro_dir = Path(tmp)
            cache_dir = macro_dir / "bis_rates"
            cache_dir.mkdir()
            original = {}
            for ccy in BIS_AREA_MAP:
                path = cache_dir / f"{ccy}_bis_daily_policy.csv"
                path.write_text("observation_date,annual_rate_pct,available_date\n")
                original[path] = path.read_bytes()
            (macro_dir / "bis_cbpol_raw.csv").write_text("candidate")
            rejected = {
                ccy: pd.DataFrame(columns=["observation_date", "annual_rate_pct", "available_date"])
                for ccy in BIS_AREA_MAP
            }
            with patch.object(bis_policy_rates, "parse_bis_cbpol_csv_bytes", return_value=rejected), patch.object(
                bis_policy_rates, "_http_get_bytes", side_effect=OSError("offline")
            ), self.assertRaises(RuntimeError):
                bis_policy_rates.load_or_fetch_bis_policy_rates(macro_dir, cutoff_exclusive=cutoff)
            self.assertEqual({path: path.read_bytes() for path in original}, original)

    def test_cftc_rebuild_uses_sufficient_local_archive_without_network(self) -> None:
        cutoff = pd.Timestamp("2027-01-01")
        recent = {
            ccy: pd.DataFrame(
                {"report_date": [pd.Timestamp("2026-12-01")], "available_date": [pd.Timestamp("2026-12-25")]}
            )
            for ccy in TFF_CME_CONTRACTS
        }
        with tempfile.TemporaryDirectory() as tmp:
            raw_dir = Path(tmp) / "raw_tff_zips"
            raw_dir.mkdir()
            with zipfile.ZipFile(raw_dir / "combined_local.zip", "w") as archive:
                archive.writestr("local.txt", "fixture")
            with patch.object(cftc_tff_positioning, "parse_cftc_tff_text_stream", return_value={}), patch.object(
                cftc_tff_positioning, "build_tff_feature_frames", return_value=recent
            ), patch.object(cftc_tff_positioning, "_http_get_bytes", side_effect=AssertionError("network used")):
                result = cftc_tff_positioning.load_or_fetch_cftc_tff(
                    Path(tmp), cutoff_exclusive=cutoff
                )
            self.assertEqual(set(result), set(TFF_CME_CONTRACTS))

    def test_cftc_downloads_missing_archives_before_parsing(self) -> None:
        frames = {
            ccy: pd.DataFrame(
                {"report_date": [pd.Timestamp("2025-06-17")], "available_date": [pd.Timestamp("2025-06-24")]}
            )
            for ccy in TFF_CME_CONTRACTS
        }
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("report.txt", "fixture")
        names = ("fut_fin_txt_2024.zip", "fut_fin_txt_2025.zip")
        for present in ((), names[:1]):
            with self.subTest(present=present), tempfile.TemporaryDirectory() as tmp:
                raw_dir = Path(tmp) / "raw_tff_zips"
                raw_dir.mkdir()
                for name in present:
                    (raw_dir / name).write_bytes(buffer.getvalue())

                def build(*_args: object, **_kwargs: object) -> dict[str, pd.DataFrame]:
                    self.assertEqual({path.name for path in raw_dir.iterdir()}, set(names))
                    return frames

                with patch.object(
                    cftc_tff_positioning, "build_cftc_tff_urls", return_value=tuple(f"https://example/{n}" for n in names)
                ), patch.object(cftc_tff_positioning, "parse_cftc_tff_text_stream", return_value={}), patch.object(
                    cftc_tff_positioning, "build_tff_feature_frames", side_effect=build
                ), patch.object(
                    cftc_tff_positioning, "_http_get_bytes", return_value=buffer.getvalue()
                ) as download:
                    cftc_tff_positioning.load_or_fetch_cftc_tff(Path(tmp))
                self.assertEqual(download.call_count, len(names) - len(present))

    def test_cftc_refreshes_stale_latest_annual_archive(self) -> None:
        cutoff = pd.Timestamp("2027-01-01")
        stale = {
            ccy: pd.DataFrame(
                {"report_date": [pd.Timestamp("2026-11-01")], "available_date": [pd.Timestamp("2026-11-08")]}
            )
            for ccy in TFF_CME_CONTRACTS
        }
        recent = {
            ccy: pd.DataFrame(
                {"report_date": [pd.Timestamp("2026-12-01")], "available_date": [pd.Timestamp("2026-12-25")]}
            )
            for ccy in TFF_CME_CONTRACTS
        }
        with tempfile.TemporaryDirectory() as tmp:
            raw_dir = Path(tmp) / "raw_tff_zips"
            raw_dir.mkdir()
            archive_path = raw_dir / "fut_fin_txt_2026.zip"
            with zipfile.ZipFile(archive_path, "w") as archive:
                archive.writestr("local.txt", "fixture")
            refreshed_archive = archive_path.read_bytes()
            with patch.object(cftc_tff_positioning, "build_cftc_tff_urls", return_value=("https://example/fut_fin_txt_2026.zip",)), patch.object(
                cftc_tff_positioning, "parse_cftc_tff_text_stream", return_value={}
            ), patch.object(
                cftc_tff_positioning, "build_tff_feature_frames", side_effect=[stale, recent]
            ), patch.object(cftc_tff_positioning, "_http_get_bytes", return_value=refreshed_archive) as download:
                cftc_tff_positioning.load_or_fetch_cftc_tff(Path(tmp), cutoff_exclusive=cutoff)
            download.assert_called_once()
            self.assertEqual(archive_path.read_bytes(), refreshed_archive)

    def test_final_archive_coverage_accepts_complete_and_blocks_stale_macro_inputs(self) -> None:
        panel = SimpleNamespace(
            dates=np.array(["2026-12-30"], dtype="datetime64[D]"),
            delta_days=np.array([1.0]),
        )
        bis = {
            ccy: pd.DataFrame({"available_date": [pd.Timestamp("2026-12-17")]})
            for ccy in BIS_AREA_MAP
        }
        tff = {
            ccy: pd.DataFrame({"available_date": [pd.Timestamp("2026-12-14")]})
            for ccy in TFF_CME_CONTRACTS
        }

        _verify_final_archive_coverage(panel, bis, tff)

        bis["EUR"] = pd.DataFrame({"available_date": [pd.Timestamp("2026-12-16")]})
        with self.assertRaisesRegex(RuntimeError, "BIS-Cache EUR"):
            _verify_final_archive_coverage(panel, bis, tff)

    def test_final_window_rejects_missing_initial_holdout_rows(self) -> None:
        dates = pd.date_range("2025-10-01", "2026-12-30", freq="B")
        fold = SimpleNamespace(name="2025H1")
        with self.assertRaisesRegex(RuntimeError, "Fenster"):
            _validate_final_window(dates, 0, len(dates), fold)

    def test_final_liquidation_can_use_an_explicit_terminal_cost_row(self) -> None:
        result = evaluate_weight_path(
            weights=np.array([[1.0]]),
            spot_simple_ret=np.zeros((2, 1)),
            carry_simple_ret=np.zeros((2, 1)),
            half_spread_rel=np.array([[0.001], [0.002]]),
            delta_days=np.ones(2),
            start=0,
            end=1,
            commission_per_side=0.0,
            exit_half_spread_rel=np.array([0.01]),
        )
        self.assertAlmostEqual(result[4][0], 0.011)

    def test_final_macro_loaders_refuse_to_fetch_when_frozen_cache_is_incomplete(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(bis_policy_rates, "_http_get_bytes", side_effect=AssertionError("network used")):
                with self.assertRaisesRegex(RuntimeError, "Cache"):
                    bis_policy_rates.load_or_fetch_bis_policy_rates(
                        Path(tmp), cutoff_exclusive=pd.Timestamp("2027-01-01"), allow_fetch=False
                    )
            with patch.object(cftc_tff_positioning, "_http_get_bytes", side_effect=AssertionError("network used")):
                with self.assertRaisesRegex(RuntimeError, "Cache"):
                    cftc_tff_positioning.load_or_fetch_cftc_tff(
                        Path(tmp), cutoff_exclusive=pd.Timestamp("2027-01-01"), allow_fetch=False
                    )

    def test_cutoff_reader_skips_post_cutoff_prices_before_numeric_conversion(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "EURUSD_HOUR_1.csv"
            path.write_text(
                "T,O,H,L,C,S\n"
                "2025-06-30T22:00:00Z,1.0,1.1,0.9,1.0,0.0001\n"
                "2025-06-30T23:00:00Z,1.0,1.1,0.9,1.0,0.0001\n"
                "2025-07-01T00:00:00Z,not-a-price,invalid,invalid,invalid,invalid\n",
                encoding="utf-8",
            )

            frame = _read_cutoff_bounded_h1_csv(
                path, pd.Timestamp("2025-07-01T00:00:00Z"), chunksize=1
            )

            self.assertEqual(len(frame), 2)
            self.assertEqual(frame["ts_utc"].max(), pd.Timestamp("2025-06-30T23:00:00Z"))
            self.assertTrue(np.isfinite(frame[["O", "H", "L", "C", "S"]].to_numpy()).all())

    def test_t_plus_2_wednesday_and_t_plus_1_thursday_rollover_nights(self) -> None:
        # Normale Woche Mo..Fr + naechster Mo: 2024-06-03 (Mo) .. 2024-06-10 (Mo)
        days = np.array(
            ["2024-06-03", "2024-06-04", "2024-06-05", "2024-06-06", "2024-06-07", "2024-06-10"],
            dtype="datetime64[D]",
        )
        # T+2 (EUR, GBP, JPY, ...): Mo->1, Di->1, Mi(2024-06-05)->3!, Do->1, Fr->1
        v_t2 = _spot_value_date(days, settle_bday_lag=2)
        nights_t2 = (v_t2[1:] - v_t2[:-1]).astype("timedelta64[D]").astype(int).tolist()
        self.assertEqual(nights_t2, [1, 1, 3, 1, 1])

        # T+1 (USDCAD): Mo->1, Di->1, Mi->1, Do(2024-06-06)->3!, Fr->1
        v_t1 = _spot_value_date(days, settle_bday_lag=1)
        nights_t1 = (v_t1[1:] - v_t1[:-1]).astype("timedelta64[D]").astype(int).tolist()
        self.assertEqual(nights_t1, [1, 1, 1, 3, 1])

    def test_s33c_stops_before_parsing_post_cutoff_spread_values(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            duka_dir = root / "dukascopy"
            macro_dir = root / "macro"
            duka_dir.mkdir()
            (duka_dir / "USDMXN_HOUR_1.csv").write_text(
                "T,O,S\n"
                "2025-06-30T14:00:00Z,1.0,0.0002\n"
                "2025-07-01T14:00:00Z,invalid,invalid\n",
                encoding="utf-8",
            )
            result = audit_expansion_universe_readiness(
                duka_dir, macro_dir, root / "out"
            )

            mxn = next(row for row in result["candidates"] if row["currency"] == "MXN")
            self.assertFalse(result["returns_inspected"])
            self.assertEqual(mxn["dukascopy_10ny_days"], 1)
            self.assertAlmostEqual(mxn["spread_10ny_median_bps"], 2.0)
            self.assertAlmostEqual(mxn["spread_10ny_p90_bps"], 2.0)
            saved = (root / "out" / "universe_readiness.json").read_text(encoding="utf-8")
            self.assertNotIn("NaN", saved)
            saved_summary = json.loads(saved)
            nok = next(row for row in saved_summary["candidates"] if row["currency"] == "NOK")
            self.assertIsNone(nok["spread_10ny_median_bps"])

    def test_stage1_frozen_audit_reconciles_c0_and_unlocks_stage2_ablation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            duka_dir, macro_dir = _build_synthetic_s32_environment(root, start_date="2011-01-03", n_days=1_350)
            s32_out = root / "s32_base"
            s33a_out = root / "s33a_cost"
            s33b_out = root / "s33b_abl"
            s33c_out = root / "s33c_univ"

            # 1. Erzeuge synthetisches eingefrorenes Referenz-Komitee
            base_sum = run_s32_study(
                dukascopy_dir=duka_dir,
                macro_dir=macro_dir,
                output_dir=s32_out,
                start_date="2011-01-03",
                first_test_year=2014,
                pop_size=10,
                n_generations=4,
                n_seeds=2,
                prior_project_arms=206,
                register_fwbg=False,
            )
            expected_c0_net = float(base_sum["arms"]["EVO_CMA_HYSTERESIS"]["mean_net_bps_week"])
            genomes_npz = s32_out / "cma_committee_genomes.npz"

            # 2. Reihenfolge-Schutz: Stufe 2 MUSS scheitern, solange Stufe 1 noch nicht lief!
            with self.assertRaises(RuntimeError):
                run_exploratory_mechanism_ablations(
                    dukascopy_dir=duka_dir,
                    macro_dir=macro_dir,
                    frozen_genomes_npz=genomes_npz,
                    stage1_summary_json=s33a_out / "cost_audit_summary.json",
                    output_dir=s33b_out,
                    start_date="2011-01-03",
                    first_test_year=2014,
                    pop_size=8,
                    n_generations=4,
                    n_seeds=2,
                )

            s33a_out.mkdir(parents=True, exist_ok=True)
            invalid_summary = s33a_out / "cost_audit_summary.json"
            invalid_summary.write_text('{"stage": "unrelated"}', encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "S-0033A muss T-000251"):
                run_exploratory_mechanism_ablations(
                    dukascopy_dir=duka_dir,
                    macro_dir=macro_dir,
                    frozen_genomes_npz=genomes_npz,
                    stage1_summary_json=invalid_summary,
                    output_dir=s33b_out,
                    start_date="2011-01-03",
                    first_test_year=2014,
                    pop_size=8,
                    n_generations=4,
                    n_seeds=2,
                )

            # 3. Fuehre Stufe 1 (Frozen Cost & Fragility Audit) aus und verifiziere exakte C0-Reproduktion
            s33a_res = run_frozen_t251_cost_and_fragility_audit(
                dukascopy_dir=duka_dir,
                macro_dir=macro_dir,
                frozen_genomes_npz=genomes_npz,
                output_dir=s33a_out,
                start_date="2011-01-03",
                first_test_year=2014,
                prior_project_arms=208,
                expected_t251_net_bps_wk=expected_c0_net,
                register_fwbg=False,
            )
            self.assertEqual(s33a_res["parameters_retrained"], 0)
            self.assertEqual(s33a_res["k_project_after_stage1"], 208)
            self.assertAlmostEqual(s33a_res["c0_reconciliation_net_bps_week"], expected_c0_net, places=6)

            # Harsher broker scenarios C1..C3 must strictly reduce net return relative to C0
            scen_df = pd.read_csv(s33a_out / "s33a_broker_cost_scenarios.csv")
            cma_scens = scen_df[scen_df["model"] == "T000251_EVO_CMA_FROZEN"].set_index("scenario")
            self.assertLess(cma_scens.loc["C1_INST_PRIME_ECN", "net_bps_week"], cma_scens.loc["C0_S32_RECONCILE", "net_bps_week"])
            self.assertLess(cma_scens.loc["C2_RETAIL_ECN_RAW", "net_bps_week"], cma_scens.loc["C1_INST_PRIME_ECN", "net_bps_week"])
            self.assertLess(cma_scens.loc["C3_RETAIL_CFD_ALL_IN", "net_bps_week"], cma_scens.loc["C2_RETAIL_ECN_RAW", "net_bps_week"])
            self.assertEqual(len(s33a_res["loco_fragility"]), 7)

            # 4. Fuehre Stufe 2 (Explorative Ablation) NACH Stufe 1 aus
            s33b_res = run_exploratory_mechanism_ablations(
                dukascopy_dir=duka_dir,
                macro_dir=macro_dir,
                frozen_genomes_npz=genomes_npz,
                stage1_summary_json=s33a_out / "cost_audit_summary.json",
                output_dir=s33b_out,
                start_date="2011-01-03",
                first_test_year=2014,
                pop_size=8,
                n_generations=4,
                n_seeds=2,
                prior_project_arms=208,
                register_fwbg=False,
            )
            self.assertFalse(bool(s33b_res["eligible_for_holdout_promotion"]))
            self.assertEqual(s33b_res["k_project_after_stage2"], 220)
            self.assertTrue((s33b_out / "S-0033B-Explorativer-Ablationsbericht.md").is_file())

            # 5. Fuehre Read-Only Universe Readiness Check (Stufe 3) aus
            s33c_res = audit_expansion_universe_readiness(duka_dir, macro_dir, s33c_out)
            self.assertFalse(bool(s33c_res["returns_inspected"]))
            self.assertEqual(len(s33c_res["candidates"]), 8)


if __name__ == "__main__":
    unittest.main()
