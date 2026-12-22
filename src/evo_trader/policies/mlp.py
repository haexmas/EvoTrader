from __future__ import annotations

import math
from typing import Callable
import numpy as np
from evo_trader._numba import njit

N_STATE_FEATURES = 3
N_ACTIONS = 3


def mlp_param_count(
    n_market_features: int = 13,
    n_hidden: int = 12,
    evolve_deadband: bool = True,
) -> int:
    """Gesamtanzahl freier Parameter fuer (n_in -> n_hidden -> 3) [+ optionales Deadband-Gen]."""
    n_in = int(n_market_features) + N_STATE_FEATURES
    base = n_hidden * n_in + n_hidden + N_ACTIONS * n_hidden + N_ACTIONS
    return base + (1 if evolve_deadband else 0)


def build_mlp_param_scales(
    n_market_features: int = 13,
    n_hidden: int = 12,
    evolve_deadband: bool = True,
) -> np.ndarray:
    """Schicht-spezifische Xavier-Startskalierung fuer W1, b1, W2, b2 und optionales Deadband-Gen."""
    n_in = int(n_market_features) + N_STATE_FEATURES
    n_params = mlp_param_count(n_market_features, n_hidden, evolve_deadband)
    scales = np.empty(n_params, dtype=np.float64)

    w1_end = n_hidden * n_in
    b1_end = w1_end + n_hidden
    w2_end = b1_end + N_ACTIONS * n_hidden
    b2_end = w2_end + N_ACTIONS

    scales[:w1_end] = 1.0 / math.sqrt(float(n_in))
    scales[w1_end:b1_end] = 0.08
    scales[b1_end:w2_end] = 1.0 / math.sqrt(float(n_hidden))
    scales[w2_end:b2_end] = 0.08
    if evolve_deadband:
        scales[b2_end] = 0.35
    return scales


def decode_effective_deadband(
    w: np.ndarray,
    base_deadband: float,
    evolve_deadband: bool,
) -> float:
    """Liest die tatsaechlich gelernte Hysterese-Schwelle eines Agenten aus."""
    if not evolve_deadband:
        return float(base_deadband)
    g = float(w[-1])
    g_clipped = max(-2.5, min(2.0, g))
    return float(max(0.002, base_deadband) * math.exp(g_clipped))


def make_mlp_policy(
    n_market_features: int = 13,
    n_hidden: int = 12,
    deadband: float = 0.06,
    evolve_deadband: bool = True,
) -> Callable[[np.ndarray, np.ndarray, np.ndarray, int], int]:
    """
    Erzeugt eine kompilierte @njit-Policy-Funktion fuer ((n_market_features + 3) -> n_hidden -> 3).
    Ist `evolve_deadband=True`, skaliert das letzte Gewicht `w[db_gene_idx]` die Hysterese
    weich im Bereich [base * exp(-2.5), base * exp(+2.0)].
    """
    n_in = int(n_market_features) + N_STATE_FEATURES
    n_hid = int(n_hidden)
    n_out = int(N_ACTIONS)
    base_margin = float(deadband)
    base_for_evo = max(0.002, base_margin)
    use_evo_db = bool(evolve_deadband)

    w2_offset = n_hid * n_in + n_hid
    b2_offset = w2_offset + n_out * n_hid
    db_gene_idx = b2_offset + n_out

    @njit
    def select_action(
        w: np.ndarray,
        x_buf: np.ndarray,
        h_buf: np.ndarray,
        prev_pos: int,
    ) -> int:
        for h in range(n_hid):
            acc = w[n_hid * n_in + h]
            base1 = h * n_in
            for i in range(n_in):
                acc += w[base1 + i] * x_buf[i]
            h_buf[h] = math.tanh(acc)

        logits_0 = 0.0
        logits_1 = 0.0
        logits_2 = 0.0

        for o in range(n_out):
            acc = w[b2_offset + o]
            base2 = w2_offset + o * n_hid
            for h in range(n_hid):
                acc += w[base2 + h] * h_buf[h]
            if o == 0:
                logits_0 = acc
            elif o == 1:
                logits_1 = acc
            else:
                logits_2 = acc

        best_cls = 0
        best_val = logits_0
        if logits_1 > best_val:
            best_val = logits_1
            best_cls = 1
        if logits_2 > best_val:
            best_val = logits_2
            best_cls = 2

        prev_cls = prev_pos + 1
        if best_cls != prev_cls:
            if use_evo_db:
                g = w[db_gene_idx]
                if g < -2.5:
                    g = -2.5
                elif g > 2.0:
                    g = 2.0
                eff_margin = base_for_evo * math.exp(g)
            else:
                eff_margin = base_margin

            prev_val = logits_0 if prev_cls == 0 else (logits_1 if prev_cls == 1 else logits_2)
            if (best_val - prev_val) <= eff_margin:
                return prev_pos

        return best_cls - 1

    return select_action
