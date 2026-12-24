"""The study steps on invented data, with fixed formulas in place of the evolution."""

from __future__ import annotations

import json
from argparse import Namespace
from dataclasses import replace

import numpy as np
import pytest

from evo_trader.perp_pilot import checks, study
from evo_trader.perp_pilot.checks import (
    future_is_ignored,
    net_equals_gross_without_cost,
    weights_are_balanced,
)
from evo_trader.perp_pilot.daily import DailyBars, build_panel
from evo_trader.perp_pilot.evolution import Found
from evo_trader.perp_pilot.local_data import LoadedBars
from evo_trader.perp_pilot.panel import FEATURE_NAMES, LAST_VETO_WEEK
from evo_trader.perp_pilot.planted import KNOWN_FORMULA, known_scores
from evo_trader.perp_pilot.portfolio import net_returns, target_weights
from evo_trader.perp_pilot.provenance import claim_once, write_once
from evo_trader.perp_pilot.synthetic import synthetic_bars
from experiments import perp_pilot_study


@pytest.fixture(scope="module")
def bars() -> DailyBars:
    return synthetic_bars(3)


def always(formula: tuple[int, ...]):
    return lambda function, tasks: [Found(formula, 0.0) for _ in tasks]


def test_technical_checks_hold_and_notice_errors(bars) -> None:
    panel = build_panel(bars)
    scores = known_scores(panel)
    assert future_is_ignored(bars, panel, 120)
    assert weights_are_balanced(panel, scores)
    assert net_equals_gross_without_cost(panel, scores)
    leaking = replace(panel, feature_ranks=panel.feature_ranks + 0.1)
    assert not future_is_ignored(bars, leaking, 120)


def test_accounting_check_knows_the_total_loss(bars) -> None:
    panel = build_panel(bars)
    scores = known_scores(panel)
    ruinous = panel.price_return.copy()
    ruinous[150] = np.where(target_weights(panel, scores)[150] < 0, 20.0, 0.0)
    ruined = replace(panel, price_return=ruinous)
    assert net_returns(ruined, scores, 0.0)[150] == -1.0
    assert net_equals_gross_without_cost(ruined, scores)


def test_preflight_accepts_the_known_formula_and_rejects_a_useless_one(bars) -> None:
    found = study.run_preflight(bars, always(KNOWN_FORMULA))
    assert all(found["checks"].values())
    assert found["outcome"] is None and found["detections"] >= 16
    missed = study.run_preflight(bars, always((FEATURE_NAMES.index("btc_beta_60d"),)))
    assert missed["outcome"] == "STOP_NOT_TESTABLE"


def test_preflight_ends_before_the_detection_when_a_check_fails(bars, monkeypatch) -> None:
    monkeypatch.setattr(checks, "weights_are_balanced", lambda *_: False)
    monkeypatch.setattr(study, "_detect", lambda *_: pytest.fail("must not run"))
    assert study.run_preflight(bars, always(KNOWN_FORMULA))["outcome"] == "INVALID"


def test_main_run_reports_everything_needed_to_recompute_the_gates(bars, tmp_path) -> None:
    result = study.run_main(bars, always(KNOWN_FORMULA))
    assert result["outcome"] == "STOP_EVOLUTION"  # invented prices carry no signal
    assert len(result["weeks"]) == 176 and len(result["permuted_sharpes"]) == 99
    assert set(result["arms"]) == {"EVO", "RIDGE", "EQUAL", "FUNDING"}
    assert len(result["formulas"]) == 35 and len(result["learned_rules"]) == 7
    weekly = result["arms"]["EVO"]["base_cost"]["weekly_net_returns"]
    ratio = np.mean(weekly) / np.std(weekly, ddof=1) * np.sqrt(52)
    assert result["gates"]["G1"]["values"]["sharpe"] == pytest.approx(ratio)
    path = tmp_path / "main.json"
    write_once(path, result)
    assert json.loads(path.read_text())["gates"] == result["gates"]
    with pytest.raises(FileExistsError):
        write_once(path, result)


def main_result(passed: bool) -> dict[str, object]:
    rows = [
        {"window": window, "tokens": list(KNOWN_FORMULA) if window == 7 else [0]}
        for window in (6, 7)
        for _ in range(5)
    ]
    gates = {f"G{number}": {"passed": True, "values": {}} for number in range(1, 7)}
    gates["G4"]["passed"] = passed
    return {"formulas": rows, "gates": gates}


def test_veto_uses_the_last_formulas_on_78_weeks() -> None:
    bars = synthetic_bars(3, last_week=LAST_VETO_WEEK)
    result = study.run_veto(main_result(passed=True), lambda: bars)
    assert result["weeks"][0] == "2025-05-19" and result["weeks"][-1] == "2026-11-09"
    assert len(result["weeks"]) == 78
    mean = result["EVO"]["mean_weekly_net_return"]
    assert result["outcome"] == ("GO_FORWARD" if mean > 0 else "STOP_EVOLUTION")


def test_veto_data_stays_unread_after_a_missed_gate() -> None:
    result = study.run_veto(main_result(passed=False), lambda: pytest.fail("must not load"))
    assert result == {"outcome": "STOP_EVOLUTION"}


def test_result_files_are_complete_or_absent(tmp_path) -> None:
    path = tmp_path / "result.json"
    with pytest.raises(TypeError):
        write_once(path, {"value": object()})
    assert list(tmp_path.iterdir()) == []
    write_once(path, {"sharpe": float("nan"), "interval": (float("inf"), 1.0)})
    assert json.loads(path.read_text()) == {"sharpe": None, "interval": [None, 1.0]}
    assert list(tmp_path.iterdir()) == [path]


def test_a_claim_allows_only_the_same_inputs_again(tmp_path) -> None:
    path = tmp_path / "main.veto-claim.json"
    claim_once(path, {"sha256": {"veto_files": "a"}, "unavailable": []})
    claim_once(path, {"sha256": {"veto_files": "a"}, "unavailable": []})
    with pytest.raises(ValueError, match="already taken"):
        claim_once(path, {"sha256": {"veto_files": "b"}, "unavailable": []})


def test_the_veto_step_refuses_a_second_look_on_other_data(tmp_path, monkeypatch) -> None:
    bars = synthetic_bars(3, last_week=LAST_VETO_WEEK)
    before = {
        **main_result(passed=True),
        **{"step": "main", "outcome": None, "commit": "c", "register_id": "S-0001"},
        "data": {"sha256": {"development_files": "d", "exchange_info": "e"}},
    }
    write_once(tmp_path / "main.json", before)
    arguments = Namespace(
        main=tmp_path / "main.json", development=None, veto=None, exchange_info=None, unavailable=[]
    )

    def look(veto_files: str) -> dict[str, object]:
        digests = {"development_files": "d", "exchange_info": "e", "veto_files": veto_files}
        loaded = LoadedBars(bars, {"sha256": digests, "unavailable": []})
        monkeypatch.setattr(perp_pilot_study, "load_veto_bars", lambda *_: loaded)
        return perp_pilot_study._run_veto_step(arguments, "c")

    assert look("v") == look("v")
    with pytest.raises(ValueError, match="already taken"):
        look("other")
