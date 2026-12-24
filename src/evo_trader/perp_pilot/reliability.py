"""How reliably the formula search finds planted signals (specs/002-formula-search-reliability).

Both stages work on shuffled returns only and return JSON-ready results. A mapper receives one
job per data set or per data set and variant, so jobs can run in separate processes.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum

import numpy as np

from evo_trader.perp_pilot.arms import (
    evaluation_returns,
    evo_scores,
    learn_ridge,
    linear_arm_scores,
    run_evo,
)
from evo_trader.perp_pilot.checks import technical_checks
from evo_trader.perp_pilot.daily import DailyBars, build_panel
from evo_trader.perp_pilot.decision import detection
from evo_trader.perp_pilot.evolution import (
    PILOT_SEARCH,
    START_VALUES,
    Found,
    SearchSettings,
    training_fitness,
)
from evo_trader.perp_pilot.formula import MUL, Formula
from evo_trader.perp_pilot.panel import (
    FEATURE_NAMES,
    WeeklyPanel,
    Window,
    evaluation_windows,
    permute_returns,
)
from evo_trader.perp_pilot.planted import (
    KNOWN_FORMULA,
    calibrate_strength,
    known_scores,
    plant_signal,
)
from evo_trader.perp_pilot.portfolio import BASE_COST
from evo_trader.perp_pilot.statistics import seeded_rng
from evo_trader.perp_pilot.study import formula_rows

RELIABILITY_STREAM = 5
DATASETS = 100
MIN_KNOWN = 95
MIN_DETECTED = 90
MAX_FALSE_ALARMS = 5

# In the order that decides between equal counts (FR-005, FR-010).
VARIANTS: Mapping[str, SearchSettings] = {
    "BASE": PILOT_SEARCH,
    "SELECT": SearchSettings(node_penalty=0.10),
    "BUDGET": SearchSettings(population=600),
    "BOTH": SearchSettings(population=600, node_penalty=0.10),
}
SIGNAL_A = KNOWN_FORMULA
SIGNAL_B: Formula = (MUL, FEATURE_NAMES.index("ret_84d"), FEATURE_NAMES.index("turnover_ratio"))

Mapper = Callable[..., Iterable]
Result = dict[str, object]


class Verdict(str, Enum):
    RELIABLE = "RELIABLE"
    UNRELIABLE = "UNRELIABLE"
    NOT_DECIDABLE = "NOT_DECIDABLE"
    INVALID = "INVALID"


class Cause(str, Enum):
    """Why a data set was missed; the first that applies counts (FR-008)."""

    NOISE = "NOISE"
    SEARCH = "SEARCH"
    SELECTION = "SELECTION"


class _Group(int, Enum):
    """Independent sets of shuffled returns (Z-01)."""

    STAGE1_A = 1
    STAGE2_A = 2
    STAGE2_B = 3
    STAGE2_NONE = 4


@dataclass(frozen=True)
class _Dataset:
    """Shuffled returns, with the formula of the planted signal if there is one."""

    panel: WeeklyPanel
    known: Formula | None


@dataclass(frozen=True)
class _Reference:
    """What every variant is compared with on one data set."""

    ridge_returns: np.ndarray
    known: Result | None


@dataclass(frozen=True)
class _Job:
    dataset: _Dataset
    reference: _Reference
    settings: SearchSettings


def choose_variant(detections: Mapping[str, int]) -> str:
    """The variant with the most detections, the earlier one between equals (FR-010)."""
    return max(VARIANTS, key=lambda name: detections[name])


def confirmable_variant(stage1: Mapping[str, object]) -> str:
    """The winner of stage 1, derived again from its counts instead of trusting its name."""
    detections = {name: each["detections"] for name, each in stage1["variants"].items()}
    chosen = choose_variant(detections)
    if chosen != stage1["chosen_variant"] or detections[chosen] < MIN_DETECTED:
        raise ValueError("the counts of stage 1 do not support its chosen variant")
    return chosen


def confirm(signal_a: int, signal_b: int, false_alarms: int) -> Verdict:
    """The decision of stage 2 (FR-013)."""
    passed = min(signal_a, signal_b) >= MIN_DETECTED and false_alarms <= MAX_FALSE_ALARMS
    return Verdict.RELIABLE if passed else Verdict.UNRELIABLE


def _shuffle(panel: WeeklyPanel, group: _Group) -> list[WeeklyPanel]:
    return [
        permute_returns(panel, seeded_rng(RELIABILITY_STREAM, group.value, number))
        for number in range(1, DATASETS + 1)
    ]


def _plant(
    shuffled: Sequence[WeeklyPanel], windows: Sequence[Window], known: Formula
) -> tuple[float, list[_Dataset]]:
    strength = calibrate_strength(shuffled, windows, known)
    return strength, [_Dataset(plant_signal(each, strength, known), known) for each in shuffled]


def _reference(dataset: _Dataset) -> _Reference:
    panel, windows = dataset.panel, evaluation_windows(dataset.panel.weeks)

    def returns(scores: np.ndarray) -> np.ndarray:
        return evaluation_returns(panel, windows, scores, BASE_COST)

    ridge = returns(linear_arm_scores(learn_ridge, panel, windows))
    if dataset.known is None:
        return _Reference(ridge, None)
    known = known_scores(panel, dataset.known)[windows[0].test_start : windows[-1].test_stop]
    result = detection(returns(known), ridge)
    return _Reference(
        ridge,
        {
            "detected": result["detected"],
            "sharpe": result["evo_sharpe"],
            "p_value_against_ridge": result["p_value_against_ridge"],
        },
    )


def _known_count(references: Sequence[_Reference]) -> int:
    return sum(bool(reference.known["detected"]) for reference in references)


def _repaired(
    job: _Job, windows: Sequence[Window], found: Sequence[Found]
) -> tuple[list[Found], list[float]]:
    """``found`` with the known formula wherever it scores better in training (FR-008)."""
    known = job.dataset.known
    fitness = [
        training_fitness(
            known, job.dataset.panel.slice(0, window.train_stop), job.settings.node_penalty
        )
        for window in windows
    ]
    size = len(START_VALUES)
    repaired = [
        Found(known, fitness[index // size]) if each.fitness < fitness[index // size] else each
        for index, each in enumerate(found)
    ]
    return repaired, fitness


def _run_job(job: _Job) -> Result:
    """Search one data set with one variant and explain a miss."""
    panel, windows = job.dataset.panel, evaluation_windows(job.dataset.panel.weeks)

    def judge(scores: np.ndarray) -> Result:
        returns = evaluation_returns(panel, windows, scores, BASE_COST)
        return detection(returns, job.reference.ridge_returns)

    scores, found = run_evo(panel, windows, settings=job.settings)
    result: Result = {**judge(scores), "formulas": formula_rows(found)}
    if job.dataset.known is None:
        return result

    repaired, fitness = _repaired(job, windows, found)
    result["known_training_fitness"] = fitness
    if not result["detected"]:
        if not job.reference.known["detected"]:
            cause = Cause.NOISE
        elif judge(evo_scores(panel, windows, repaired))["detected"]:
            cause = Cause.SEARCH
        else:
            cause = Cause.SELECTION
        result["cause"] = cause.value
    return result


def _run_jobs(
    datasets: Sequence[_Dataset],
    references: Sequence[_Reference],
    settings: SearchSettings,
    mapper: Mapper,
) -> Result:
    """All data sets with one variant."""
    jobs = [_Job(*pair, settings) for pair in zip(datasets, references)]
    rows = list(mapper(_run_job, jobs))
    causes = Counter(row["cause"] for row in rows if "cause" in row)
    return {
        "detections": sum(bool(row["detected"]) for row in rows),
        "causes": {cause.value: causes[cause.value] for cause in Cause},
        "datasets": rows,
    }


def run_stage1(bars: DailyBars, mapper: Mapper = map) -> Result:
    """All variants on the same data sets; ``outcome`` stays open if one may be confirmed."""
    panel = build_panel(bars)
    windows = evaluation_windows(panel.weeks)
    shuffled = _shuffle(panel, _Group.STAGE1_A)
    strength, datasets = _plant(shuffled, windows, SIGNAL_A)
    references = list(mapper(_reference, datasets))
    result: Result = {
        "planted_strength": strength,
        "known_detections": _known_count(references),
        "known": [reference.known for reference in references],
    }
    if result["known_detections"] < MIN_KNOWN:
        return {**result, "outcome": Verdict.NOT_DECIDABLE.value}

    result["checks"] = technical_checks(bars, panel, shuffled[0], mapper)
    if not all(result["checks"].values()):
        return {**result, "outcome": Verdict.INVALID.value}

    result["variants"] = {
        name: _run_jobs(datasets, references, settings, mapper)
        for name, settings in VARIANTS.items()
    }
    detections = {name: each["detections"] for name, each in result["variants"].items()}
    chosen = choose_variant(detections)
    enough = detections[chosen] >= MIN_DETECTED
    outcome = None if enough else Verdict.UNRELIABLE.value
    return {**result, "chosen_variant": chosen, "outcome": outcome}


def run_stage2(bars: DailyBars, variant: str, mapper: Mapper = map) -> Result:
    """The single confirmation of the chosen variant on new data sets (FR-011 to FR-013)."""
    panel = build_panel(bars)
    windows = evaluation_windows(panel.weeks)
    result: Result = {"variant": variant}
    groups = {}
    for name, group, known in (
        ("signal_a", _Group.STAGE2_A, SIGNAL_A),
        ("signal_b", _Group.STAGE2_B, SIGNAL_B),
    ):
        strength, datasets = _plant(_shuffle(panel, group), windows, known)
        references = list(mapper(_reference, datasets))
        groups[name] = (datasets, references)
        result[name] = {
            "planted_strength": strength,
            "known_detections": _known_count(references),
            "known": [reference.known for reference in references],
        }
    if min(result[name]["known_detections"] for name in groups) < MIN_KNOWN:
        return {**result, "outcome": Verdict.NOT_DECIDABLE.value}

    unplanted = [_Dataset(each, None) for each in _shuffle(panel, _Group.STAGE2_NONE)]
    groups["no_signal"] = (unplanted, list(mapper(_reference, unplanted)))
    for name, (datasets, references) in groups.items():
        outcome = _run_jobs(datasets, references, VARIANTS[variant], mapper)
        result[name] = {**result.get(name, {}), **outcome}
    counts = [result[name]["detections"] for name in ("signal_a", "signal_b", "no_signal")]
    return {**result, "outcome": confirm(*counts).value}
