"""Evolutionary search for one training window and one start value (FR-010, P-18 to P-25)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from evo_trader._numba import njit
from evo_trader.perp_pilot.formula import (
    BINARY,
    FIRST_OPERATOR,
    MAX_NODES,
    UNARY,
    Formula,
    arity,
    evaluate_tokens,
    random_leaf,
    random_tree,
    subtree_stop,
    to_text,
)
from evo_trader.perp_pilot.panel import WeeklyPanel
from evo_trader.perp_pilot.portfolio import BASE_COST, MIN_CONTRACTS, simulate_weeks
from evo_trader.perp_pilot.statistics import seeded_rng, sharpe

EVOLUTION_STREAM = 1
START_VALUES = (1, 2, 3, 4, 5)
N_BLOCKS = 4
_ELITES = 2
_TOURNAMENT = 5
_SIZE_RETRIES = 10


@dataclass(frozen=True)
class SearchSettings:
    """Size of a search and what a node costs in training; the defaults are those of 001."""

    population: int = 200
    generations: int = 30
    node_penalty: float = 0.02


PILOT_SEARCH = SearchSettings()


@dataclass(frozen=True)
class Found:
    """The best formula of one search with its training score."""

    formula: Formula
    fitness: float


def block_bounds(n_weeks: int) -> np.ndarray:
    """Edges of the four contiguous blocks; earlier blocks take the extra weeks (P-25)."""
    sizes = [len(part) for part in np.array_split(np.arange(n_weeks), N_BLOCKS)]
    return np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)


@njit(cache=True, nogil=True)
def _varies_every_week(values, n_contracts):
    for week in range(len(n_contracts)):
        count = n_contracts[week]
        if count < MIN_CONTRACTS:
            continue
        differs = False
        for slot in range(count):
            if not math.isfinite(values[week, slot]):
                return False
            differs = differs or values[week, slot] != values[week, 0]
        if not differs:
            return False
    return True


@njit(cache=True, nogil=True)
def _fitness(
    tokens,
    bounds,
    feature_ranks,
    n_contracts,
    symbol_ids,
    price_return,
    funding,
    forced_exit,
    enterable,
    n_symbols,
    node_penalty,
):
    values = evaluate_tokens(tokens, feature_ranks)
    if not _varies_every_week(values, n_contracts):
        return -np.inf
    net = simulate_weeks(
        values,
        n_contracts,
        symbol_ids,
        price_return,
        funding,
        forced_exit,
        enterable,
        n_symbols,
        BASE_COST,
    )
    ratios = np.empty(len(bounds) - 1)
    for block in range(len(ratios)):
        ratios[block] = sharpe(net[bounds[block] : bounds[block + 1]])
        if not math.isfinite(ratios[block]):
            return -np.inf
    mean = ratios.mean()
    spread = math.sqrt(((ratios - mean) ** 2).sum() / (len(ratios) - 1))
    return mean - 0.5 * spread - node_penalty * len(tokens)


def training_fitness(
    formula: Formula, train: WeeklyPanel, node_penalty: float = PILOT_SEARCH.node_penalty
) -> float:
    """Training score of FR-011; minus infinity for an invalid formula (P-23)."""
    return _fitness(
        np.asarray(formula, dtype=np.int64),
        block_bounds(len(train.weeks)),
        train.feature_ranks,
        train.n_contracts,
        train.symbol_ids,
        train.price_return,
        train.funding,
        train.forced_exit,
        train.enterable,
        train.n_symbols,
        node_penalty,
    )


def _crossover(parent: Formula, mate: Formula, rng: np.random.Generator) -> Formula:
    start = int(rng.integers(len(parent)))
    source = int(rng.integers(len(mate)))
    graft = mate[source : subtree_stop(mate, source)]
    return parent[:start] + graft + parent[subtree_stop(parent, start) :]


def _mutate_subtree(parent: Formula, rng: np.random.Generator) -> Formula:
    start = int(rng.integers(len(parent)))
    graft = random_tree(rng, depth=int(rng.integers(1, 4)), full=bool(rng.integers(2)))
    return parent[:start] + graft + parent[subtree_stop(parent, start) :]


def _mutate_point(parent: Formula, rng: np.random.Generator) -> Formula:
    position = int(rng.integers(len(parent)))
    old = new = parent[position]
    while new == old:
        if old < FIRST_OPERATOR:
            new = random_leaf(rng)
        else:
            new = int(rng.choice(UNARY if arity(old) == 1 else BINARY))
    return parent[:position] + (new,) + parent[position + 1 :]


def _offspring(ranked: list[Formula], rng: np.random.Generator) -> Formula:
    """One child; ``ranked`` is the population from best to worst."""

    def select() -> Formula:
        return ranked[int(rng.integers(len(ranked), size=_TOURNAMENT).min())]

    parent = select()
    operation = rng.random()
    for _ in range(1 + _SIZE_RETRIES):
        if operation < 0.7:
            child = _crossover(parent, select(), rng)
        elif operation < 0.9:
            child = _mutate_subtree(parent, rng)
        else:
            child = _mutate_point(parent, rng)
        if len(child) <= MAX_NODES:
            return child
    return parent


def search(
    train: WeeklyPanel,
    window_number: int,
    start_value: int,
    settings: SearchSettings = PILOT_SEARCH,
) -> Found:
    """Run one evolution and return its best valid formula over all generations."""
    rng = seeded_rng(EVOLUTION_STREAM, window_number, start_value)
    keys: dict[Formula, tuple[float, int, str]] = {}

    def sort_key(formula: Formula) -> tuple[float, int, str]:
        if formula not in keys:
            fitness = training_fitness(formula, train, settings.node_penalty)
            keys[formula] = (-fitness, len(formula), to_text(formula))
        return keys[formula]

    population = [
        random_tree(rng, depth=index % 4 + 1, full=index // 4 % 2 == 0)
        for index in range(settings.population)
    ]
    for _ in range(settings.generations - 1):
        ranked = sorted(population, key=sort_key)
        elites = list(dict.fromkeys(ranked))[:_ELITES]
        children = [_offspring(ranked, rng) for _ in range(settings.population - len(elites))]
        population = elites + children
    for formula in population:
        sort_key(formula)

    best = min(keys, key=keys.__getitem__)
    fitness = -keys[best][0]
    if not math.isfinite(fitness):
        raise RuntimeError("the search found no valid formula")
    return Found(best, fitness)
