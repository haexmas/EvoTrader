"""Formulas as prefix token sequences: random creation, text form and evaluation (FR-009)."""

from __future__ import annotations

import numpy as np

from evo_trader._numba import njit
from evo_trader.perp_pilot.panel import FEATURE_NAMES

Formula = tuple[int, ...]

MAX_NODES = 9
CONSTANTS = (-1.0, -0.5, 0.5, 1.0)
N_FEATURES = len(FEATURE_NAMES)
FIRST_OPERATOR = N_FEATURES + len(CONSTANTS)
ADD, SUB, MUL, MIN, MAX, ABS, NEG = range(FIRST_OPERATOR, FIRST_OPERATOR + 7)
BINARY = (ADD, SUB, MUL, MIN, MAX)
UNARY = (ABS, NEG)
_OPERATOR_NAMES = dict(
    zip((*BINARY, *UNARY), ("add", "sub", "mul", "min", "max", "abs", "neg"))
)
_FEATURE_LEAF_SHARE = 0.8


def arity(token: int) -> int:
    """Number of arguments a token takes."""
    if token < FIRST_OPERATOR:
        return 0
    return 1 if token in UNARY else 2


def subtree_stop(formula: Formula, start: int) -> int:
    """Index just after the subtree that begins at ``start``."""
    open_arguments = 1
    position = start
    while open_arguments:
        open_arguments += arity(formula[position]) - 1
        position += 1
    return position


def to_text(formula: Formula) -> str:
    """Readable form, for example ``mul(ret_7d, vol_28d)``."""

    def render(position: int) -> tuple[str, int]:
        token = formula[position]
        position += 1
        if token < N_FEATURES:
            return FEATURE_NAMES[token], position
        if token < FIRST_OPERATOR:
            return f"{CONSTANTS[token - N_FEATURES]:g}", position
        arguments = []
        for _ in range(arity(token)):
            text, position = render(position)
            arguments.append(text)
        return f"{_OPERATOR_NAMES[token]}({', '.join(arguments)})", position

    return render(0)[0]


def random_leaf(rng: np.random.Generator) -> int:
    """A feature with probability 0.8, otherwise a constant."""
    if rng.random() < _FEATURE_LEAF_SHARE:
        return int(rng.integers(N_FEATURES))
    return N_FEATURES + int(rng.integers(len(CONSTANTS)))


def random_tree(rng: np.random.Generator, depth: int, full: bool) -> Formula:
    """A tree of at most ``depth`` levels and MAX_NODES nodes (P-19); ``full`` fills every level."""

    def grow(levels: int) -> list[int]:
        if levels == 1 or (not full and rng.random() < 0.5):
            return [random_leaf(rng)]
        token = int(rng.integers(FIRST_OPERATOR, NEG + 1))
        tokens = [token]
        for _ in range(arity(token)):
            tokens += grow(levels - 1)
        return tokens

    while True:
        tokens = grow(depth)
        if len(tokens) <= MAX_NODES:
            return tuple(tokens)


@njit(cache=True, nogil=True)
def evaluate_tokens(tokens, feature_ranks):
    """Formula values with shape (week, slot), computed right to left on a stack."""
    n_weeks, n_slots = feature_ranks.shape[1], feature_ranks.shape[2]
    stack = np.empty((MAX_NODES, n_weeks, n_slots))
    top = -1
    for position in range(len(tokens) - 1, -1, -1):
        token = tokens[position]
        if token < N_FEATURES:
            top += 1
            stack[top] = feature_ranks[token]
        elif token < FIRST_OPERATOR:
            top += 1
            stack[top] = CONSTANTS[token - N_FEATURES]
        elif token == ABS:
            stack[top] = np.abs(stack[top])
        elif token == NEG:
            stack[top] = -stack[top]
        else:
            left, right = stack[top], stack[top - 1]
            if token == ADD:
                right[:] = left + right
            elif token == SUB:
                right[:] = left - right
            elif token == MUL:
                right[:] = left * right
            elif token == MIN:
                right[:] = np.minimum(left, right)
            else:
                right[:] = np.maximum(left, right)
            top -= 1
    return stack[0].copy()


def evaluate(formula: Formula, feature_ranks: np.ndarray) -> np.ndarray:
    """Formula values with shape (week, slot)."""
    return evaluate_tokens(np.asarray(formula, dtype=np.int64), feature_ranks)
