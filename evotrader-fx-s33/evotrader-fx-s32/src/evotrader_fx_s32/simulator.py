from __future__ import annotations

import math
import numpy as np

from evotrader_fx_s32._numba import njit


@njit
def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


@njit
def decode_s32_genome(raw: np.ndarray):
    """
    Dekodiert den unbeschraenkten 14-Parameter-Vektor glatt und ohne tote Clip-Plateaus:
    - w (6,): normierter Richtungsvektor auf [carry_cs, rate_mom_60d, pmom_20d, pmom_60d, tff_flow, tff_crowd]
    - alpha_stress in (0, 1): blendet Carry-Gewicht bei Safe-Haven-Stress herunter
    - beta_safe in (-0.6, 0.6): neigt bei Volatilitaetsspitzen zu Niedrigzins-/Safe-Haven-Waehrungen
    - tau_crowd in (0.25, 0.80), kappa_crowd in (0.0, 1.5): nichtlinearer Hedgefonds-Crowding-Daempfer
    - hyst_bonus in (0.0, 0.35): Halte-Bonus fuer bereits offene Positionen (reduziert Umschlag)
    - theta_open_1 in (0.10, 0.90), delta_close_1 in (0.05, 0.40): Ein-/Ausstiegsschwelle Paar 1 (+-0.25)
    - theta_open_2_extra in (0.05, 0.75): Zusatzhuerde fuer Paar 2 (+-0.25)
    """
    w = np.empty(6, dtype=np.float64)
    norm_sq = 0.0
    for k in range(6):
        w[k] = raw[k]
        norm_sq += raw[k] * raw[k]
    inv_norm = 1.0 / (math.sqrt(norm_sq) + 1e-12)
    for k in range(6):
        w[k] *= inv_norm

    alpha_stress = _sigmoid(raw[6])
    beta_safe = 0.60 * math.tanh(raw[7])
    tau_crowd = 0.25 + 0.55 * _sigmoid(raw[8])
    kappa_crowd = 1.50 * _sigmoid(raw[9])
    hyst_bonus = 0.35 * _sigmoid(raw[10])
    theta_open_1 = 0.10 + 0.80 * _sigmoid(raw[11])
    delta_close_1 = 0.05 + 0.35 * _sigmoid(raw[12])
    theta_open_2_extra = 0.05 + 0.70 * _sigmoid(raw[13])
    return (
        w,
        alpha_stress,
        beta_safe,
        tau_crowd,
        kappa_crowd,
        hyst_bonus,
        theta_open_1,
        delta_close_1,
        theta_open_2_extra,
    )


@njit
def generate_seed_weights(
    features: np.ndarray,       # (T, C, 6)
    stress_gate: np.ndarray,    # (T,)
    valid_mask: np.ndarray,     # (T, C)
    raw_genome: np.ndarray,     # (14,)
    start: int,
    end: int,
) -> np.ndarray:
    """
    Erzeugt die zustandsbehaftete, an jedem Tag exakt Dollar-neutrale Gewichtsmatrix `W`
    der Form `(end - start, C)` fuer ein einzelnes 14-Gen-Individuum:
    - Moegliche Tages-Zustaende: `0 %` (`Flat`), `50 %` (1 Long +0.25 / 1 Short -0.25),
      oder `100 %` (2 Long je +0.25 / 2 Short je -0.25).
    """
    (
        w,
        alpha_stress,
        beta_safe,
        tau_crowd,
        kappa_crowd,
        hyst_bonus,
        theta_open_1,
        delta_close_1,
        theta_open_2_extra,
    ) = decode_s32_genome(raw_genome)

    n_steps = max(0, end - start)
    n_ccy = features.shape[1]
    out_w = np.zeros((n_steps, n_ccy), dtype=np.float64)
    prev_w = np.zeros(n_ccy, dtype=np.float64)
    pair1_active = False
    pair2_active = False

    scores = np.empty(n_ccy, dtype=np.float64)
    order = np.empty(n_ccy, dtype=np.int32)

    for t in range(start, end):
        step_i = t - start
        g_pos = stress_gate[t] if stress_gate[t] > 0.0 else 0.0
        w0_eff = w[0] * (1.0 - alpha_stress * g_pos)

        n_valid = 0
        for c in range(n_ccy):
            if valid_mask[t, c]:
                f0 = features[t, c, 0]
                raw_sc = (
                    w0_eff * f0
                    + w[1] * features[t, c, 1]
                    + w[2] * features[t, c, 2]
                    + w[3] * features[t, c, 3]
                    + w[4] * features[t, c, 4]
                    + w[5] * features[t, c, 5]
                    - beta_safe * g_pos * f0
                )
                # Nichtlineares Hedgefonds-Crowding-Gate
                sgn = 1.0 if raw_sc >= 0.0 else -1.0
                align_crowd = sgn * features[t, c, 5]
                excess_cr = align_crowd - tau_crowd
                if excess_cr > 0.0:
                    raw_sc = raw_sc * (1.0 - kappa_crowd * excess_cr)

                # Halte-Hysterese fuer bestehende Positionen aus t-1
                if prev_w[c] > 0.0:
                    raw_sc += hyst_bonus
                elif prev_w[c] < 0.0:
                    raw_sc -= hyst_bonus

                scores[c] = raw_sc
                order[n_valid] = c
                n_valid += 1
            else:
                scores[c] = 0.0

        # Falls weniger als 4 liquide Waehrungen verfuegbar sind -> Flat
        if n_valid < 4:
            for c in range(n_ccy):
                prev_w[c] = 0.0
            pair1_active = False
            pair2_active = False
            continue

        # Insertion-Sort auf `order[:n_valid]` aufsteigend nach `scores` (n_valid <= 7 -> extrem schnell)
        for i_s in range(1, n_valid):
            key_c = order[i_s]
            key_v = scores[key_c]
            j_s = i_s - 1
            while j_s >= 0 and scores[order[j_s]] > key_v:
                order[j_s + 1] = order[j_s]
                j_s -= 1
            order[j_s + 1] = key_c

        bot1 = order[0]
        bot2 = order[1]
        top2 = order[n_valid - 2]
        top1 = order[n_valid - 1]

        spread_1 = scores[top1] - scores[bot1]
        spread_2 = scores[top2] - scores[bot2]

        th1_eff = max(0.05, theta_open_1 - delta_close_1) if pair1_active else theta_open_1
        th2_base = max(0.08, theta_open_1 - 0.15 + theta_open_2_extra)
        th2_eff = max(0.05, th2_base - delta_close_1) if pair2_active else th2_base

        for c in range(n_ccy):
            prev_w[c] = 0.0

        if spread_1 > th1_eff:
            pair1_active = True
            prev_w[top1] = 0.25
            prev_w[bot1] = -0.25
            if spread_2 > th2_eff:
                pair2_active = True
                prev_w[top2] = 0.25
                prev_w[bot2] = -0.25
            else:
                pair2_active = False
        else:
            pair1_active = False
            pair2_active = False

        for c in range(n_ccy):
            out_w[step_i, c] = prev_w[c]

    return out_w


@njit
def evaluate_weight_path(
    weights: np.ndarray,           # (N_steps, C) Zielgewichte fuer [start, end)
    spot_simple_ret: np.ndarray,   # (T, C)
    carry_simple_ret: np.ndarray,  # (T, C)
    half_spread_rel: np.ndarray,   # (T, C)
    delta_days: np.ndarray,        # (T,)
    start: int,
    end: int,
    commission_per_side: float = 0.00003,
    cost_mult: float = 1.0,
    annual_carry_haircut: float = 0.0,  # 0.005 charges 50 bps/year per unit of gross portfolio exposure
    liquidate_at_end: bool = True,
    exit_half_spread_rel: np.ndarray | None = None,
):
    """
    Bewertet einen beliebigen Pfad von Zielgewichten `weights` umsatzgenau:
    - Rebalancing-Kosten (Halbspread + 0.3 bps Kommission) fallen NUR auf `|w_{c,t} - w_{c,t-1}|` an.
    - Am Ende des Folds (`liquidate_at_end=True`) wird das Restportfolio zum Ausstiegsspread glattgestellt.
    """
    n_steps = max(0, end - start)
    n_ccy = weights.shape[1]

    net_ret = np.zeros(n_steps, dtype=np.float64)
    gross_ret = np.zeros(n_steps, dtype=np.float64)
    spot_contrib = np.zeros(n_steps, dtype=np.float64)
    carry_contrib = np.zeros(n_steps, dtype=np.float64)
    cost_vec = np.zeros(n_steps, dtype=np.float64)
    turnover_l1 = np.zeros(n_steps, dtype=np.float64)
    gross_exposure = np.zeros(n_steps, dtype=np.float64)

    prev_w = np.zeros(n_ccy, dtype=np.float64)
    equity = 1.0
    peak = 1.0
    maxdd = 0.0

    for j in range(n_steps):
        t = start + j
        sp_step = 0.0
        ca_step = 0.0
        tc_step = 0.0
        to_step = 0.0
        exp_step = 0.0
        haircut_step = (annual_carry_haircut * delta_days[t] / 365.0) if annual_carry_haircut > 0.0 else 0.0

        for c in range(n_ccy):
            w_c = weights[j, c]
            dw = abs(w_c - prev_w[c])
            to_step += dw
            exp_step += abs(w_c)

            unit_cost = (half_spread_rel[t, c] + commission_per_side) * cost_mult
            tc_step += dw * unit_cost
            sp_step += w_c * spot_simple_ret[t, c]
            ca_step += w_c * carry_simple_ret[t, c] - abs(w_c) * haircut_step
            prev_w[c] = w_c

        if liquidate_at_end and (j == n_steps - 1):
            for c in range(n_ccy):
                aw = abs(prev_w[c])
                if aw > 0.0:
                    to_step += aw
                    exit_spread = (
                        exit_half_spread_rel[c]
                        if exit_half_spread_rel is not None
                        else half_spread_rel[min(half_spread_rel.shape[0] - 1, t + 1), c]
                    )
                    tc_step += aw * (exit_spread + commission_per_side) * cost_mult

        gr = sp_step + ca_step
        nr = gr - tc_step
        spot_contrib[j] = sp_step
        carry_contrib[j] = ca_step
        gross_ret[j] = gr
        cost_vec[j] = tc_step
        net_ret[j] = nr
        turnover_l1[j] = to_step
        gross_exposure[j] = exp_step

        equity *= max(1e-12, 1.0 + nr)
        if equity > peak:
            peak = equity
        dd = 1.0 - (equity / peak)
        if dd > maxdd:
            maxdd = dd

    return (
        net_ret,
        gross_ret,
        spot_contrib,
        carry_contrib,
        cost_vec,
        turnover_l1,
        gross_exposure,
        equity - 1.0,
        maxdd,
    )
