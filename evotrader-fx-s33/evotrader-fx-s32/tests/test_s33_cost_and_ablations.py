from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

from evotrader_fx_s32.ablation_suite import run_exploratory_mechanism_ablations
from evotrader_fx_s32.frozen_cost_audit import (
    _spot_value_date,
    run_frozen_t251_cost_and_fragility_audit,
)
from evotrader_fx_s32.universe_readiness import audit_expansion_universe_readiness
from evotrader_fx_s32.walk_forward import run_s32_study
from test_s32_macro_and_walkforward import _build_synthetic_s32_environment


class TestS33CostAuditAndAblationSuite(unittest.TestCase):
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
