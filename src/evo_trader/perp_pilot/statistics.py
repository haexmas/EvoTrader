"""Sharpe ratio, circular block bootstrap and p-values (FR-014, P-31 to P-34)."""

from __future__ import annotations

import math

import numpy as np

from evo_trader._numba import njit

ROOT_SEED = 20261224
PERMUTATION_STREAM = 2
PLANTED_STREAM = 3
BOOTSTRAP_STREAM = 4
BLOCK_WEEKS = 4
RESAMPLES = 10_000


def seeded_rng(*key: int) -> np.random.Generator:
    """The PCG64 generator of one purpose (P-38)."""
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence((ROOT_SEED, *key))))


@njit(cache=True, nogil=True)
def sharpe(returns):
    """Annualised Sharpe ratio of weekly returns; NaN without any spread."""
    if len(returns) < 2:
        return np.nan
    mean = returns.mean()
    spread = math.sqrt(((returns - mean) ** 2).sum() / (len(returns) - 1))
    if spread <= 1e-12:
        return np.nan
    return mean / spread * math.sqrt(52.0)


def _resample_indices(n_weeks: int) -> np.ndarray:
    rng = seeded_rng(BOOTSTRAP_STREAM)
    starts = rng.integers(0, n_weeks, size=(RESAMPLES, math.ceil(n_weeks / BLOCK_WEEKS)))
    blocks = starts[:, :, None] + np.arange(BLOCK_WEEKS)
    return blocks.reshape(RESAMPLES, -1)[:, :n_weeks] % n_weeks


def mean_interval(returns: np.ndarray) -> tuple[float, float]:
    """95 % bootstrap interval of the mean weekly return."""
    means = returns[_resample_indices(len(returns))].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return float(low), float(high)


def sharpe_interval(returns: np.ndarray) -> tuple[float, float]:
    """95 % bootstrap interval of the annualised Sharpe ratio."""
    samples = returns[_resample_indices(len(returns))]
    ratios = samples.mean(axis=1) / samples.std(axis=1, ddof=1) * math.sqrt(52.0)
    low, high = np.quantile(ratios, [0.025, 0.975])
    return float(low), float(high)


def paired_p_value(returns: np.ndarray, reference: np.ndarray) -> float:
    """One-sided p-value that ``returns`` has the higher mean (G2, P-33)."""
    difference = returns - reference
    observed = difference.mean()
    centred = difference - observed
    means = centred[_resample_indices(len(difference))].mean(axis=1)
    return float((1 + np.count_nonzero(means >= observed)) / (RESAMPLES + 1))


def permutation_p_value(observed: float, permuted: np.ndarray) -> float:
    """Share of searches on shuffled data that do at least as well (G3, FR-015)."""
    return float((1 + np.count_nonzero(permuted >= observed)) / (len(permuted) + 1))
