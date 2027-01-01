"""Experimental accelerator for the four filters. Execution stays in the CPU simulator."""

import ctypes as c
import os
from functools import lru_cache
from time import perf_counter

import numpy as np
from numba import njit, prange

import evo_trader.evaluation.walk_forward as wf
from evo_trader.engine.backtest import make_backtest_kernels
from evo_trader.policies.mlp import make_mlp_policy

library = c.CDLL(os.environ["FILTER_LIB"])
array = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
library.batch.argtypes = [array] * 4 + [c.c_int] * 6
library.batch.restype = c.c_int
cpu_kernels = wf._policy_kernels


def encode(pop, matrix, starts, steps, exact):
    bots, stride = pop.shape
    episodes = len(starts)
    length = matrix.shape[1] // 4
    assert stride >= 64 and length in (32, 64, 128, 256, 512)
    assert 0 < steps <= 2048 and bots * episodes * steps < 4_000_000
    assert min(starts) >= length - 1 and max(starts) + steps + 1 < len(matrix)
    bars = np.stack([matrix[t - length + 1 : t + steps, -4:] for t in starts])
    assert bars.shape == (episodes, length + steps - 1, 4)
    bars = np.ascontiguousarray(bars, dtype=np.float64)
    windows = np.lib.stride_tricks.sliding_window_view(bars, length, axis=1)
    span = windows[:, :, 1].max(axis=2) - windows[:, :, 2].min(axis=2)
    scales = np.divide(1.0, span, out=np.zeros_like(span), where=span > 0)
    out = np.empty((bots, episodes, steps, 8))
    code = library.batch(
        bars,
        np.ascontiguousarray(pop),
        scales,
        out,
        bots,
        episodes,
        length,
        steps,
        stride,
        exact,
    )
    if code:
        raise RuntimeError(f"CUDA error {code}")
    return out


@lru_cache(maxsize=2)
def compiled(hidden, deadband, evolve):
    head = make_mlp_policy(8, hidden, deadband, evolve)
    simulate, _ = make_backtest_kernels(head, 8, hidden, relative_pnl=True)

    @njit(parallel=True)
    def score(
        pop,
        features,
        op,
        close,
        atr,
        vol,
        ret,
        cost,
        long,
        short,
        flat,
        starts,
        steps,
        params,
    ):
        results = np.empty((len(pop), len(starts), 7))
        for i in prange(len(pop)):
            for j in range(len(starts)):
                t = starts[j]
                results[i, j, :] = simulate(
                    pop[i, 64:],
                    features[i, j],
                    op[t:],
                    close[t:],
                    atr[t:],
                    vol[t:],
                    ret[t:],
                    cost[t:],
                    long[t:],
                    short[t:],
                    flat[t:],
                    0,
                    steps,
                    *params,
                )
        return results

    return score


def accelerated(n_market, hidden, deadband, evolve):
    sim, original, ensemble, scales = cpu_kernels(n_market, hidden, deadband, evolve)
    if n_market is not None:
        return sim, original, ensemble, scales
    score = compiled(hidden, deadband, evolve)

    def evaluate(pop, matrix, *args):
        starts, steps = args[9:11]
        exact = int(os.environ.get("EXACT", "1"))
        features = encode(pop, matrix, starts, steps, exact)
        return score(pop, features, *args[:11], (*args[11:], False))

    return sim, evaluate, ensemble, scales


if __name__ == "__main__":
    from batch import annual_slice, data, root

    from evo_trader.config import ExperimentConfig
    from evo_trader.data.loader import load_ohlcv_file
    from evo_trader.evaluation.multi_pair import prepare_market_data

    cfg = ExperimentConfig.from_toml(root / "study.toml")
    ds = annual_slice(load_ohlcv_file(data / "EURUSD_H1.csv"), 2009, cfg.walk_forward)
    fit = cfg.fitness
    _, reference, _, scales = cpu_kernels(None, 8, 0.06, True)
    _, device, _, _ = accelerated(None, 8, 0.06, True)
    for length in (32, 64, 128, 256, 512):
        cfg.policy.candle_lookback = length
        m = prepare_market_data(ds, cfg)
        sched = m.schedules
        pop = np.random.default_rng(707).normal(0.0, 1.0, (64, len(scales))) * scales
        args = (
            pop,
            m.market_features,
            ds.open,
            ds.close,
            m.atr14,
            m.vol_ratio,
            m.exec_log_ret,
            sched.base_order_cost,
            sched.swap_long_bar,
            sched.swap_short_bar,
            sched.force_flat_mask,
            np.array([512, 2000, 2345, 3201, 5654, 11324]),
            384,
            cfg.execution.slippage_rate,
            fit.alpha_out,
            fit.kappa_dd,
            fit.eps0,
            fit.d_tol,
            fit.lambda_dd,
            fit.tau_free,
            fit.lambda_l1,
            fit.lambda_turn,
            fit.n_min,
            fit.lambda_min,
        )
        if length == 32:
            expected = reference(*args)
            np.testing.assert_array_equal(expected, device(*args))
        t = perf_counter()
        expected = reference(*args)
        print(length, "cpu", perf_counter() - t)
        for exact in ("1", "0"):
            os.environ["EXACT"] = exact
            t = perf_counter()
            got = device(*args)
            print(
                length,
                "device",
                exact,
                perf_counter() - t,
                "maxdiff",
                np.max(abs(expected - got)),
            )
            np.testing.assert_array_equal(expected, got)
