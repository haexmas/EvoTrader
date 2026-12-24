"""Reliability study on invented data, with fixed formulas in place of the evolution."""

from __future__ import annotations

import numpy as np
import pytest

from evo_trader.perp_pilot import checks, reliability
from evo_trader.perp_pilot.arms import evo_scores
from evo_trader.perp_pilot.daily import DailyBars, build_panel
from evo_trader.perp_pilot.evolution import Found, SearchSettings, search, training_fitness
from evo_trader.perp_pilot.panel import FEATURE_NAMES, evaluation_windows
from evo_trader.perp_pilot.provenance import require_same_data
from evo_trader.perp_pilot.reliability import SIGNAL_A, SIGNAL_B, VARIANTS, Verdict
from evo_trader.perp_pilot.synthetic import synthetic_bars

USELESS = (FEATURE_NAMES.index("btc_beta_60d"),)


@pytest.fixture(scope="module")
def bars() -> DailyBars:
    return synthetic_bars(3)


@pytest.fixture(autouse=True)
def few_datasets(monkeypatch) -> None:
    for name, value in (("DATASETS", 4), ("MIN_KNOWN", 4), ("MIN_DETECTED", 4)):
        monkeypatch.setattr(reliability, name, value)
    monkeypatch.setattr(reliability, "MAX_FALSE_ALARMS", 0)
    monkeypatch.setattr(reliability, "technical_checks", lambda *_: {"all": True})


def pretend_search(monkeypatch, choose, fitness: float = 0.0) -> None:
    """Replace the evolution by ``choose(settings)`` with a claimed training score."""

    def run(panel, windows, mapper=map, settings=VARIANTS["BASE"]):
        found = [Found(choose(settings), fitness)] * (5 * len(windows))
        return evo_scores(panel, windows, found), found

    monkeypatch.setattr(reliability, "run_evo", run)


def test_the_variants_differ_only_as_registered() -> None:
    settings = {name: (each.population, each.node_penalty) for name, each in VARIANTS.items()}
    assert settings == {
        "BASE": (200, 0.02),
        "SELECT": (200, 0.10),
        "BUDGET": (600, 0.02),
        "BOTH": (600, 0.10),
    }
    assert {each.generations for each in VARIANTS.values()} == {30}


def test_equal_counts_prefer_the_registered_order() -> None:
    for counts, expected in (
        ((90, 90, 90, 90), "BASE"),
        ((80, 91, 91, 91), "SELECT"),
        ((80, 81, 82, 93), "BOTH"),
    ):
        assert reliability.choose_variant(dict(zip(VARIANTS, counts))) == expected


@pytest.mark.parametrize(
    ("counts", "verdict"),
    [
        ((90, 90, 5), Verdict.RELIABLE),
        ((89, 100, 0), Verdict.UNRELIABLE),
        ((100, 89, 0), Verdict.UNRELIABLE),
        ((100, 100, 6), Verdict.UNRELIABLE),
    ],
)
def test_confirmation_needs_all_three_conditions(monkeypatch, counts, verdict) -> None:
    monkeypatch.setattr(reliability, "MIN_DETECTED", 90)
    monkeypatch.setattr(reliability, "MAX_FALSE_ALARMS", 5)
    assert reliability.confirm(*counts) == verdict


def test_stage1_chooses_the_variant_that_finds_the_signal(bars, monkeypatch) -> None:
    pretend_search(monkeypatch, lambda each: SIGNAL_A if each == VARIANTS["BUDGET"] else USELESS)
    result = reliability.run_stage1(bars)
    assert result["chosen_variant"] == "BUDGET" and result["outcome"] is None
    assert result["known_detections"] == 4
    assert {name: each["detections"] for name, each in result["variants"].items()} == {
        "BASE": 0,
        "SELECT": 0,
        "BUDGET": 4,
        "BOTH": 0,
    }


@pytest.mark.parametrize(("fitness", "cause"), [(-9.0, "SEARCH"), (99.0, "SELECTION")])
def test_a_miss_is_blamed_on_search_or_selection(bars, monkeypatch, fitness, cause) -> None:
    pretend_search(monkeypatch, lambda _: USELESS, fitness)
    result = reliability.run_stage1(bars)
    assert result["outcome"] == "UNRELIABLE"
    assert all(each["causes"][cause] == 4 for each in result["variants"].values())
    assert all(sum(each["causes"].values()) == 4 for each in result["variants"].values())


def test_a_miss_of_the_known_formula_is_noise(bars, monkeypatch) -> None:
    pretend_search(monkeypatch, lambda _: USELESS, -9.0)
    monkeypatch.setattr(reliability, "MIN_KNOWN", 0)
    reference = reliability._reference

    def missed(dataset):
        each = reference(dataset)
        return reliability._Reference(each.ridge_returns, {**each.known, "detected": False})

    monkeypatch.setattr(reliability, "_reference", missed)
    causes = reliability.run_stage1(bars)["variants"]["BASE"]["causes"]
    assert causes == {"NOISE": 4, "SEARCH": 0, "SELECTION": 0}


def test_no_search_runs_when_the_known_formula_fails_too_often(bars, monkeypatch) -> None:
    monkeypatch.setattr(reliability, "MIN_KNOWN", 5)
    monkeypatch.setattr(reliability, "run_evo", lambda *_, **__: pytest.fail("must not search"))
    assert reliability.run_stage1(bars)["outcome"] == "NOT_DECIDABLE"
    assert reliability.run_stage2(bars, "BASE")["outcome"] == "NOT_DECIDABLE"


def test_a_failed_technical_check_ends_stage1(bars, monkeypatch) -> None:
    monkeypatch.setattr(reliability, "technical_checks", lambda *_: {"all": False})
    monkeypatch.setattr(reliability, "run_evo", lambda *_, **__: pytest.fail("must not search"))
    assert reliability.run_stage1(bars)["outcome"] == "INVALID"


def test_stage2_needs_both_signals(bars, monkeypatch) -> None:
    pretend_search(monkeypatch, lambda _: SIGNAL_A)
    result = reliability.run_stage2(bars, "SELECT")
    assert result["signal_a"]["detections"] == 4
    assert result["signal_b"]["detections"] < 4 and result["outcome"] == "UNRELIABLE"
    assert result["signal_b"]["known_detections"] == 4  # signal B itself is findable
    assert result["no_signal"]["detections"] == 0
    assert "cause" not in result["no_signal"]["datasets"][0]


def test_stage2_does_not_trust_a_named_winner() -> None:
    counts = {"BASE": 1, "SELECT": 4, "BUDGET": 3, "BOTH": 4}
    stage1 = {
        "variants": {name: {"detections": count} for name, count in counts.items()},
        "chosen_variant": "SELECT",
    }
    assert reliability.confirmable_variant(stage1) == "SELECT"
    with pytest.raises(ValueError, match="do not support"):
        reliability.confirmable_variant({**stage1, "chosen_variant": "BOTH"})


@pytest.mark.parametrize("before", [{"development_files": "d"}, {}])
def test_missing_checksums_of_the_step_before_are_refused(before) -> None:
    now = {"sha256": {"development_files": "d", "exchange_info": "e"}}
    require_same_data(now, {"data": now})
    with pytest.raises(ValueError, match="changed"):
        require_same_data(now, {"data": {"sha256": before}})


def test_all_data_sets_are_different(bars) -> None:
    panel = build_panel(bars)
    shuffled = [
        each.price_return.tobytes()
        for group in reliability._Group
        for each in reliability._shuffle(panel, group)
    ]
    assert len(set(shuffled)) == 16


def test_settings_reach_the_search(bars) -> None:
    train = build_panel(bars).slice(0, 57)
    small, large = (search(train, 1, 1, SearchSettings(size, 2, 0.1)) for size in (20, 60))
    assert small != large
    assert small.fitness == training_fitness(small.formula, train, 0.1)
    gap = training_fitness(SIGNAL_B, train, 0.02) - training_fitness(SIGNAL_B, train, 0.1)
    assert gap == pytest.approx(0.08 * len(SIGNAL_B))


def test_technical_checks_are_those_of_the_pilot(bars, monkeypatch) -> None:
    panel = build_panel(bars)
    windows = evaluation_windows(panel.weeks)
    scores = np.zeros((windows[-1].test_stop - windows[0].test_start, panel.symbol_ids.shape[1]))
    monkeypatch.setattr(checks, "run_evo", lambda *_: (scores, []))
    result = checks.technical_checks(bars, panel, panel, map)
    assert len(result) == 4 and all(result.values())
