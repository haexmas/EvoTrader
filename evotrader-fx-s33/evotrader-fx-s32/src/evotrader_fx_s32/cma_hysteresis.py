from __future__ import annotations

import math
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from evotrader_fx_s32._numba import njit
from evotrader_fx_s32.panel_builder import Daily10NYPanel
from evotrader_fx_s32.simulator import evaluate_weight_path, generate_seed_weights

GENOME_DIM = 14


@njit
def _weekly_sharpe_from_daily(net_ret: np.ndarray, block_days: int = 5) -> tuple[float, int]:
    """
    Aggregiert Tagesrenditen in disjunkte 5-Tages-Wochenbloecke, damit serielle Abhaengigkeiten
    und mehrtaegige Haltephasen die Trainings-Sharpe-Ratio nicht kuenstlich aufblaehen.
    """
    n = len(net_ret)
    n_blocks = n // block_days
    if n_blocks < 6:
        return 0.0, n_blocks

    wks = np.empty(n_blocks, dtype=np.float64)
    for b in range(n_blocks):
        eq = 1.0
        base = b * block_days
        for k in range(block_days):
            eq *= 1.0 + net_ret[base + k]
        wks[b] = eq - 1.0

    mu = 0.0
    for b in range(n_blocks):
        mu += wks[b]
    mu /= float(n_blocks)

    var_s = 0.0
    for b in range(n_blocks):
        d = wks[b] - mu
        var_s += d * d
    sd = math.sqrt(var_s / float(n_blocks - 1))
    if sd <= 1e-12:
        return 0.0, n_blocks
    return (mu / sd) * math.sqrt(52.0), n_blocks


@njit
def cma_training_fitness(
    raw_genome: np.ndarray,
    features: np.ndarray,
    stress_gate: np.ndarray,
    valid_mask: np.ndarray,
    spot_simple_ret: np.ndarray,
    carry_simple_ret: np.ndarray,
    half_spread_rel: np.ndarray,
    delta_days: np.ndarray,
    start: int,
    end: int,
    commission_per_side: float = 0.00003,
    min_active_share: float = 0.20,
    max_daily_l1_turnover: float = 0.35,
    l2_reg: float = 0.005,
) -> float:
    """
    Pfadabhaengige Trainingsfitness fuer sep-CMA-ES:
    - Maximiert die wochengeclusterte Netto-Sharpe-Ratio.
    - Glatte quadratische Rampe gegen Inaktivitaet (`active_share < 20 %`), verhindert Null-Trade-Flucht.
    - Glatte Bremse gegen exzessives Tages-Churning (`mean(L1_turnover) > 0.35/Tag`).
    - Drawdown-Strafe ab `MaxDD > 12 %` + leichte L2-Regularisierung.
    """
    w_path = generate_seed_weights(features, stress_gate, valid_mask, raw_genome, start, end)
    net_ret, _, _, _, _, to_l1, gross_exp, _, maxdd = evaluate_weight_path(
        w_path, spot_simple_ret, carry_simple_ret, half_spread_rel, delta_days,
        start, end, commission_per_side=commission_per_side, cost_mult=1.0,
        annual_carry_haircut=0.0, liquidate_at_end=True,
    )

    n = max(1, end - start)
    active_days = 0
    to_sum = 0.0
    for j in range(n):
        if gross_exp[j] > 1e-6:
            active_days += 1
        to_sum += to_l1[j]

    reg_pen = 0.0
    for k in range(len(raw_genome)):
        reg_pen += raw_genome[k] * raw_genome[k]
    reg_pen = l2_reg * (reg_pen / float(len(raw_genome)))

    if active_days == 0:
        return -5.0 - reg_pen

    sr_wk, _ = _weekly_sharpe_from_daily(net_ret, 5)
    act_share = float(active_days) / float(n)
    shortfall = max(0.0, (min_active_share - act_share) / max(1e-6, min_active_share))
    act_pen = 5.0 * shortfall * shortfall

    mean_daily_to = to_sum / float(n)
    churn_excess = max(0.0, mean_daily_to - max_daily_l1_turnover)
    churn_pen = 6.0 * churn_excess * churn_excess

    dd_excess = max(0.0, maxdd - 0.12)
    dd_pen = 18.0 * dd_excess * dd_excess

    return sr_wk - act_pen - churn_pen - dd_pen - reg_pen


class SepCMAESOptimizer:
    """Abhaengigkeitsfreier sep-CMA-ES-Maximierer fuer den 14-dimensionalen Hysterese-Agenten."""

    def __init__(self, dim: int = GENOME_DIM, pop_size: int = 40, sigma0: float = 0.50, seed: int = 42) -> None:
        self.rng = np.random.default_rng(seed)
        self.dim = int(dim)
        self.pop_size = int(pop_size)
        self.mu = max(1, self.pop_size // 2)
        self.mean = self.rng.normal(0.0, 0.20, size=self.dim)
        # Starte mit moderater Einstiegsschwelle (theta_open_1 ~ 0.35), damit Generation 1 sofort aktiv handelt
        if self.dim >= 12:
            self.mean[11] = -0.80
        self.sigma = float(sigma0)
        self.gen = 0

        raw_w = np.log(self.mu + 0.5) - np.log(np.arange(1, self.mu + 1, dtype=np.float64))
        self.weights = raw_w / np.sum(raw_w)
        self.mu_eff = float(1.0 / np.sum(self.weights ** 2))

        d = float(self.dim)
        self.c_sigma = (self.mu_eff + 2.0) / (d + self.mu_eff + 5.0)
        self.d_sigma = 1.0 + 2.0 * max(0.0, math.sqrt((self.mu_eff - 1.0) / (d + 1.0)) - 1.0) + self.c_sigma
        self.chi_d = math.sqrt(d) * (1.0 - 1.0 / (4.0 * d) + 1.0 / (21.0 * d * d))
        self.c_c = (4.0 + self.mu_eff / d) / (d + 4.0 + 2.0 * self.mu_eff / d)

        c1_full = 2.0 / ((d + 1.3) ** 2 + self.mu_eff)
        cmu_full = min(1.0 - c1_full, 2.0 * (self.mu_eff - 2.0 + 1.0 / self.mu_eff) / ((d + 2.0) ** 2 + self.mu_eff))
        sep_factor = (d + 2.0) / 3.0
        self.c1 = min(1.0, c1_full * sep_factor)
        self.cmu = min(1.0 - self.c1, cmu_full * sep_factor)

        self.p_sigma = np.zeros(self.dim, dtype=np.float64)
        self.p_c = np.zeros(self.dim, dtype=np.float64)
        self.diag_c = np.ones(self.dim, dtype=np.float64)
        self.d_vec = np.ones(self.dim, dtype=np.float64)
        self._last_z: np.ndarray | None = None
        self._last_y: np.ndarray | None = None

    def ask(self) -> np.ndarray:
        z = self.rng.standard_normal((self.pop_size, self.dim))
        y = z * self.d_vec
        self._last_z = z
        self._last_y = y
        return self.mean + self.sigma * y

    def tell(self, fitness: np.ndarray) -> None:
        assert self._last_z is not None and self._last_y is not None
        self.gen += 1
        order = np.argsort(fitness)[::-1]
        top = order[: self.mu]
        z_top = self._last_z[top]
        y_top = self._last_y[top]

        z_w = self.weights @ z_top
        y_w = self.weights @ y_top
        self.mean = self.mean + self.sigma * y_w

        self.p_sigma = (1.0 - self.c_sigma) * self.p_sigma + math.sqrt(
            self.c_sigma * (2.0 - self.c_sigma) * self.mu_eff
        ) * z_w
        norm_ps = float(np.linalg.norm(self.p_sigma))
        ps_corr = norm_ps / math.sqrt(1.0 - (1.0 - self.c_sigma) ** (2 * self.gen))
        h_sig = 1.0 if ps_corr < (1.4 + 2.0 / (self.dim + 1.0)) * self.chi_d else 0.0
        delta_h = (1.0 - h_sig) * self.c_c * (2.0 - self.c_c)

        self.p_c = (1.0 - self.c_c) * self.p_c + h_sig * math.sqrt(
            self.c_c * (2.0 - self.c_c) * self.mu_eff
        ) * y_w

        old_f = 1.0 + self.c1 * delta_h - self.c1 - self.cmu
        self.diag_c = np.clip(
            old_f * self.diag_c + self.c1 * (self.p_c ** 2) + self.cmu * (self.weights @ (y_top ** 2)),
            1e-12,
            1e4,
        )
        self.d_vec = np.sqrt(self.diag_c)
        self.sigma = float(
            np.clip(self.sigma * math.exp((self.c_sigma / self.d_sigma) * (norm_ps / self.chi_d - 1.0)), 1e-3, 3.0)
        )


def train_cma_hysteresis_committee(
    panel: Daily10NYPanel,
    train_start: int,
    train_end: int,
    val_start: int,
    val_end: int,
    fold_idx: int,
    pop_size: int = 40,
    n_generations: int = 24,
    n_seeds: int = 5,
    commission_per_side: float = 0.00003,
) -> np.ndarray:
    """
    Trainiert ein unselektiertes `n_seeds`-Komitee mit sep-CMA-ES auf `[train_start, train_end)`.
    `[val_start, val_end)` waehlt je Seed ausschliesslich den Early-Stopping-Checkpoint (`Gen 6, 12, 18, 24`).
    Gibt Matrix der Form `(n_seeds, 14)` zurueck.
    """
    ckpts = {6, 12, 18, n_generations}
    selected_genomes = []

    for s_i in range(n_seeds):
        seed = 32000 + fold_idx * 503 + s_i * 97
        opt = SepCMAESOptimizer(dim=GENOME_DIM, pop_size=pop_size, sigma0=0.50, seed=seed)
        best_val = None

        for gen in range(1, n_generations + 1):
            pop = opt.ask()
            fits = np.array(
                [
                    cma_training_fitness(
                        pop[i],
                        panel.features,
                        panel.stress_gate,
                        panel.valid_mask,
                        panel.spot_simple_ret,
                        panel.carry_simple_ret,
                        panel.half_spread_rel,
                        panel.delta_days,
                        train_start,
                        train_end,
                        commission_per_side=commission_per_side,
                    )
                    for i in range(pop_size)
                ],
                dtype=np.float64,
            )
            opt.tell(fits)

            if gen in ckpts:
                cand = opt.mean.copy()
                v_w = generate_seed_weights(
                    panel.features, panel.stress_gate, panel.valid_mask, cand, val_start, val_end
                )
                v_net, _, _, _, _, _, v_exp, _, _ = evaluate_weight_path(
                    v_w,
                    panel.spot_simple_ret,
                    panel.carry_simple_ret,
                    panel.half_spread_rel,
                    panel.delta_days,
                    val_start,
                    val_end,
                    commission_per_side=commission_per_side,
                )
                v_sr, _ = _weekly_sharpe_from_daily(v_net, 5)
                act_days = int(np.sum(v_exp > 1e-6))
                v_score = v_sr if act_days >= max(10, (val_end - val_start) // 8) else v_sr - 4.0
                if best_val is None or v_score > best_val[0]:
                    best_val = (v_score, cand)

        assert best_val is not None
        selected_genomes.append(best_val[1])

    return np.asarray(selected_genomes, dtype=np.float64)


def committee_weight_path(
    panel: Daily10NYPanel,
    seed_genomes: np.ndarray,   # (S, 14)
    start: int,
    end: int,
) -> np.ndarray:
    """
    Mittelt die zustandsbehafteten Zielgewichte aller `S` Komitee-Seeds:
    Bewahrt an jedem Tag exakte Dollar-Neutralitaet (`sum_c w_c == 0`), haelt das Brutto-Exposure
    innerhalb `[0, 1.0]` und reduziert unnoetigen Umschlag bei Seed-Uneinigkeit automatisch.
    """
    paths = [
        generate_seed_weights(panel.features, panel.stress_gate, panel.valid_mask, seed_genomes[m], start, end)
        for m in range(seed_genomes.shape[0])
    ]
    return np.mean(paths, axis=0)


def fit_predict_ridge_weekly_control(
    panel: Daily10NYPanel,
    train_start: int,
    train_end: int,
    test_start: int,
    test_end: int,
    ridge_alpha: float = 250.0,
) -> np.ndarray:
    """
    Lineare Kontroll-Baseline (`RIDGE_TFF_BIS_REF`):
    - Nutzt exakt dieselben 6 `TFF + BIS`-Features wie CMA-ES.
    - Gepoolte Ridge-Regression ohne Intercept (`alpha = 250.0` gegen Kollinearitaet) auf die
      querschnittszentrierte 5-Tages-Vorwaertsrendite (`Spot + Carry`).
    - Rebalanciert woechentlich dienstags um `10:00 NY` (`2 Long +0.25 / 2 Short -0.25`, Dollar-neutral),
      identisch zum S-0031-Referenzprotokoll.
    """
    n_ccy = len(panel.currencies)
    gross_1d = panel.spot_simple_ret + panel.carry_simple_ret

    # 5-Tages-Vorwaertsrendite im Trainingsfenster (endet strikt vor `train_end`)
    xs = []
    ys = []
    for t in range(train_start, max(train_start, train_end - 5), 5):
        valid_c = np.flatnonzero(panel.valid_mask[t])
        if len(valid_c) < 4:
            continue
        fwd5 = np.prod(1.0 + gross_1d[t : t + 5, valid_c], axis=0) - 1.0
        fwd5_centered = fwd5 - np.mean(fwd5)
        xs.append(panel.features[t, valid_c, :])
        ys.append(fwd5_centered)

    if len(xs) < 15:
        beta = np.zeros(6, dtype=np.float64)
        beta[0] = 1.0
    else:
        X_tr = np.vstack(xs)
        y_tr = np.concatenate(ys)
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        model = Ridge(alpha=ridge_alpha, fit_intercept=False)
        model.fit(X_tr_s, y_tr)
        beta = model.coef_ / np.maximum(scaler.scale_, 1e-12)

    n_steps = max(0, test_end - test_start)
    w_out = np.zeros((n_steps, n_ccy), dtype=np.float64)
    cur_w = np.zeros(n_ccy, dtype=np.float64)
    initialized = False

    for j in range(n_steps):
        t = test_start + j
        # Dienstag hat Wochentag 1 (`datetime64[D]` Epoch 1970-01-01 war Donnerstag = 3 -> `(days + 3) % 7 == 1`)
        days_since_epoch = int(panel.dates[t].astype("int64"))
        dow = (days_since_epoch + 3) % 7
        if (not initialized) or (dow == 1):
            valid_c = np.flatnonzero(panel.valid_mask[t])
            cur_w[:] = 0.0
            if len(valid_c) >= 4:
                sc = panel.features[t, valid_c, :] @ beta
                rk = valid_c[np.argsort(sc, kind="stable")]
                cur_w[rk[-2:]] = 0.25
                cur_w[rk[:2]] = -0.25
                initialized = True
        w_out[j, :] = cur_w

    return w_out
