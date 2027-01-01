"""Score all predeclared checkpoints before and after the freeze boundary."""

import time
import json
from hashlib import sha256

import numpy as np
import pandas as pd
from device import encode
from numba import njit, prange
from universe import annual, b, configuration, read_prices, root

from evo_trader.evaluation.ensemble import make_ensemble_evaluator
from evo_trader.policies.mlp import make_mlp_policy, mlp_param_count

raw = root / "raw"
pairs = ["EURUSD", "GBPUSD", "AUDUSD", "NZDUSD", "USDCAD"]
frames = ["M15", "H1", "H4"]
capacities = [4, 8, 16, 32]


def book(market, position, lag=0):
    """Apply the study's next-open ledger and order-cost schedule."""
    schedule = market.schedules
    idx = np.arange(512, market.dataset.n_bars - 2)
    if lag:
        position = np.r_[np.zeros(lag, dtype=np.int8), position[:-lag]]
        position[schedule.force_flat_mask[idx + 1]] = 0
    assert len(position) == len(idx) and np.isin(position, [-1, 0, 1]).all()
    gross = position * market.exec_log_ret[idx]
    swap = np.where(
        position > 0,
        schedule.swap_long_bar[idx + 1],
        np.where(position < 0, schedule.swap_short_bar[idx + 1], 0.0),
    )
    orders = np.abs(np.diff(position, prepend=0))
    fees = orders * schedule.base_order_cost[idx + 1]
    fees[-1] += abs(position[-1]) * schedule.base_order_cost[idx[-1] + 2]
    trades = int(np.count_nonzero((orders > 0) & (position != 0)))
    return gross + swap - fees, fees, trades


def get_models(path, hidden):
    with np.load(path) as arrays:
        champion = arrays["champions"]
        assert champion.shape == (3, 36, 68 + 15 * hidden)
        models = {"ensemble": arrays["ensemble"]}
        for seed in range(3):
            for generation in range(6, 37, 6):
                models[f"s{seed}g{generation:02}"] = champion[
                    seed, generation - 1 : generation
                ]
    return models


def verify_capacity_lock():
    lock_path = raw / "frozen.json"
    lock = json.loads(lock_path.read_text())
    if lock["n_models"] != 72:
        raise ValueError("Capacity lock does not contain all 72 model cells.")
    for folder, key in ((raw / "registered_models", "models"), (raw / "registered_models", "run_metadata")):
        for name, expected in lock[key].items():
            if sha256((folder / name).read_bytes()).hexdigest() != expected:
                raise ValueError(f"Frozen artifact changed: {name}")
    project = root.parents[1]
    for name, expected in lock["code"].items():
        if sha256((root / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Frozen study code changed: {name}")
    for name, expected in lock["dependencies"].items():
        if sha256((project / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Frozen dependency changed: {name}")
    for name, expected in lock["inputs"].items():
        if sha256((raw / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Frozen input changed: {name}")
    if sha256((root / "design.md").read_bytes()).hexdigest() != lock["design"]:
        raise ValueError("Frozen design changed.")


def signal_functions(hidden):
    head = make_mlp_policy(8, hidden, 0.06, True)

    @njit
    def dispatch(w, x, state, previous):
        first = int(w[0]) * 8
        inp = np.empty(11)
        inp[:8] = x[first : first + 8]
        inp[8:] = x[-3:]
        return head(w[1:], inp, state, previous)

    run = make_ensemble_evaluator(dispatch, None, hidden, relative_pnl=True)

    @njit(parallel=True)
    def targets(weights, features, op, close, flat):
        n = features.shape[1]
        out = np.empty((len(weights), n), dtype=np.int8)
        zeros = np.zeros(len(op))
        ones = np.ones(len(op))
        for k in prange(len(weights)):
            path, _, _, _ = run(
                weights[k],
                features[k],
                op,
                close,
                zeros,
                zeros,
                ones,
                zeros,
                zeros,
                zeros,
                flat,
                0,
                n,
                0.0,
                True,
            )
            out[k] = path
        return out

    def signals(market, bots):
        ds = market.dataset
        n = ds.n_bars - 514
        count, members, width = bots.shape
        assert width == 68 + 15 * hidden
        size = min(1024, n)
        starts = np.arange(0, n, size)
        starts[-1] = n - size
        pop = bots.reshape(-1, width)
        block = encode(pop, market.market_features, starts + 512, size, 0)
        seq = np.concatenate(
            (
                block[:, :-1].reshape(len(pop), -1, 8),
                block[:, -1, -(n - (len(starts) - 1) * size) :],
            ),
            axis=1,
        )
        assert seq.shape == (len(pop), n, 8)
        features = np.ascontiguousarray(
            seq.reshape(count, members, n, 8).transpose(0, 2, 1, 3)
        ).reshape(count, n, members * 8)
        heads = np.empty((count, members, 1 + mlp_param_count(8, hidden, True)))
        heads[:, :, 0] = np.arange(members)
        heads[:, :, 1:] = bots[:, :, 64:]
        return targets(
            heads,
            features,
            ds.open[512:],
            ds.close[512:],
            market.schedules.force_flat_mask[512:],
        )

    return signals


def score_one(market, cfg, bots, signals, verify=False):
    paths = signals(market, bots)
    rows = []
    for i, pos in enumerate(paths):
        net, fee, trades = book(market, pos)
        delayed, delayed_fee, _ = book(market, pos, 1)
        row = dict(
            net=float(net.sum()),
            fee=float(fee.sum()),
            delay=float(delayed.sum()),
            net_1_5x=float(net.sum() - 0.5 * fee.sum()),
            net_2x=float(net.sum() - fee.sum()),
            delay_1_5x=float(delayed.sum() - 0.5 * delayed_fee.sum()),
            delay_2x=float(delayed.sum() - delayed_fee.sum()),
            trades=trades,
            bars=len(pos),
            dd=float(
                np.max(
                    np.maximum.accumulate(np.r_[0.0, net.cumsum()])
                    - np.r_[0.0, net.cumsum()]
                )
            ),
        )
        if verify:
            split = type(
                "Split", (), {"test_start": 512, "test_end": market.dataset.n_bars - 2}
            )
            curve, _, _, count = b.replay(market, cfg, split, bots[i], 1.0)
            assert count == trades
            np.testing.assert_allclose(curve, net, atol=1e-13, rtol=0.0)
        rows.append(row)
    return rows


def evaluate():
    verify_capacity_lock()
    target = raw / "scores"
    target.mkdir(exist_ok=True)
    records = []
    for tf in frames:
        for pair in pairs:
            full = read_prices(pair, tf, 2025)
            for hidden in capacities:
                for mode in ("single", "shared"):
                    train_pair = pair if mode == "single" else "EURUSD"
                    name = f"{mode}_{train_pair}_{tf}_128_h{hidden}.npz"
                    path = raw / "registered_models" / name
                    if not path.exists():
                        raise FileNotFoundError(path)
                    digest = sha256(path.read_bytes()).hexdigest()
                    bots_by_name = get_models(path, hidden)
                    signals = signal_functions(hidden)
                    cfg = configuration(tf, 128, 4)
                    cfg.policy.n_hidden = hidden
                    for year in range(2019, 2025):
                        out = (
                            target
                            / f"{mode}_{train_pair}_on_{pair}_{tf}_h{hidden}_{year}.csv"
                        )
                        if out.exists():
                            existing = pd.read_csv(out, nrows=1)
                            if {"net_1_5x", "net_2x", "delay_1_5x", "delay_2x"} <= set(existing.columns):
                                continue
                            out.unlink()
                        ds = annual(full, year)
                        market = b.prepare_market_data(ds, cfg)
                        vals = []
                        labels = []
                        for members in (1, 3):
                            selected = [
                                (label, weights)
                                for label, weights in bots_by_name.items()
                                if len(weights) == members
                            ]
                            if not selected:
                                continue
                            batch_labels = [label for label, _ in selected]
                            batch = np.stack([weights for _, weights in selected])
                            vals.extend(
                                score_one(market, cfg, batch, signals, verify=True)
                            )
                            labels.extend(batch_labels)
                        frame = pd.DataFrame(vals)
                        frame.insert(0, "checkpoint", labels)
                        frame["generation"] = frame.checkpoint.str.extract(
                            r"g(\d+)", expand=False
                        ).fillna("ensemble")
                        frame["mode"] = mode
                        frame["pair"] = pair
                        frame["tf"] = tf
                        frame["length"] = 128
                        frame["hidden"] = hidden
                        frame["parameters"] = 68 + 15 * hidden
                        frame["year"] = year
                        frame["weights_sha256"] = digest
                        frame.to_csv(out.with_suffix(".tmp"), index=False)
                        out.with_suffix(".tmp").replace(out)
                        print(time.strftime("%FT%T"), out.name, len(frame), flush=True)
    files = sorted(target.glob("*.csv"))
    all_scores = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
    all_scores.to_csv(raw / "scores.csv", index=False)


if __name__ == "__main__":
    evaluate()
