"""Train a preregistered capacity x training-universe factorial."""

import time
from functools import partial

from device import accelerated, wf
from universe import b, configuration, read_prices, root, training

b.champions, b.stats = [], []
wf._policy_kernels = accelerated
out = root / "raw" / "registered_models"
out.mkdir(exist_ok=True)
pairs = ["EURUSD", "GBPUSD", "AUDUSD", "NZDUSD", "USDCAD"]
frames = ["M15", "H1", "H4"]
capacities = [4, 8, 16, 32]
for tf in frames:
    data = {pair: read_prices(pair, tf) for pair in pairs}
    for mode, targets in (("single", pairs), ("shared", ["EURUSD"])):
        for pair in targets:
            extra = [ds for name, ds in data.items() if name != pair]
            if mode == "shared":
                b.run_walk_forward = partial(
                    wf.run_walk_forward, extra_train_datasets=extra
                )
            else:
                b.run_walk_forward = wf.run_walk_forward
            for hidden in capacities:
                name = f"{mode}_{pair}_{tf}_128_h{hidden}.npz"
                dest = out / name
                if dest.exists():
                    continue
                cfg = configuration(tf, 128, 4, 910223 + pairs.index(pair) * 1000)
                cfg.policy.n_hidden = hidden
                cfg.walk_forward.episodes_per_gen = len(pairs)
                ds = training(data[pair], cfg)
                print(time.strftime("%FT%T"), name, "start", flush=True)
                b.run_case(cfg, ds, dest.with_suffix(".json"))
                print(time.strftime("%FT%T"), name, "done", flush=True)
