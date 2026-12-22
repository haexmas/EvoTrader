from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from evotrader_fx20y.engine_h4atr import (
    E0_H4_TRAIL,
    H4BarrierProfile,
    label_hypothetical_trade,
    simulate_eurusd_h4atr,
)
from evotrader_fx20y.pipeline_20y import EURUSD20YStore


def allowed_mask_for_archetype(archetype: str) -> np.ndarray:
    """
    Definiert, welche Lokalzeit-Sessions (0..4) ein Struktur-Archetyp handeln darf:
    - `LONDON_EXPANSION`: nur S2_LONDON_OPEN (2) und S3_LDN_NY_OVERLAP (3)
    - `POST_LONDON_REVERSION`: nur S4_POST_LONDON_NY (4) (optional + S1_ASIA falls gewuenscht, hier fokussiert S4)
    - `TWO_REGIME_GATE`: alle 4 validen Sessions (1..4), aber mit getrennten Vektoren w_exp (2,3) und w_rev (1,4)
    """
    key = archetype.upper()
    if key == "LONDON_EXPANSION":
        return np.array([False, False, True, True, False], dtype=np.bool_)
    if key == "POST_LONDON_REVERSION":
        return np.array([False, False, False, False, True], dtype=np.bool_)
    if key == "TWO_REGIME_GATE":
        return np.array([False, True, True, True, True], dtype=np.bool_)
    raise ValueError(f"Unbekannter Archetyp: {archetype}")


def decode_cma_genome(raw: np.ndarray, two_regime: bool) -> tuple[np.ndarray, np.ndarray, float, float, float, float, float]:
    """
    Weiche, differenzierbare Abbildung unbeschraenkter CMA-ES-Koordinaten auf gueltige Strategieparameter:
    Verhindert tote Clip-Plateaus (`raw_theta = +15`), auf denen CMA-ES in T-000181..183 steckenblieb.
    - `two_regime=False` (11 Gene): w (8), raw_theta (1), raw_g_vol (1), raw_g_reg (1)
    - `two_regime=True`  (21 Gene): w_exp (8), w_rev (8), raw_th_exp, raw_th_rev, raw_g_vol, raw_g_sqz, raw_g_adx
    """
    if not two_regime:
        w = raw[:8].astype(np.float64)
        w = w / (float(np.linalg.norm(w)) + 1e-12)
        # Weiche Sigmoid/tanh-Skalierung in (0.20, 0.56) -> garantiert erreichbare Schwellen!
        th = 0.20 + 0.36 * 0.5 * (math.tanh(float(raw[8])) + 1.0)
        g_vol = 0.18 * math.tanh(float(raw[9]))
        g_aux = 0.18 * math.tanh(float(raw[10]))
        return w, w, th, th, g_vol, g_aux, abs(g_aux)

    w_exp = raw[:8].astype(np.float64)
    w_exp = w_exp / (float(np.linalg.norm(w_exp)) + 1e-12)
    w_rev = raw[8:16].astype(np.float64)
    w_rev = w_rev / (float(np.linalg.norm(w_rev)) + 1e-12)

    th_exp = 0.20 + 0.36 * 0.5 * (math.tanh(float(raw[16])) + 1.0)
    th_rev = 0.20 + 0.36 * 0.5 * (math.tanh(float(raw[17])) + 1.0)
    g_vol = 0.18 * math.tanh(float(raw[18]))
    g_sqz = 0.18 * math.tanh(float(raw[19]))
    g_adx = 0.20 * 0.5 * (math.tanh(float(raw[20])) + 1.0)  # >= 0: starke H4-ADX-Trends bremsen Reversion
    return w_exp, w_rev, th_exp, th_rev, g_vol, g_sqz, g_adx


def weekly_cluster_stats(
    net_bps: np.ndarray,
    exit_ids: np.ndarray,
    fx_week_id: np.ndarray,
    start: int,
    end: int,
) -> tuple[float, float, float, int]:
    """Berechnet (net_ev_bps, t_cluster, se_cluster, n_weeks) inkl. Null-Trade-Wochen."""
    if len(net_bps) == 0 or end <= start:
        return 0.0, 0.0, float("inf"), 0

    all_weeks = fx_week_id[start:end]
    lo = int(all_weeks.min())
    hi = int(all_weeks.max())
    B = hi - lo + 1
    if B <= 1:
        ev = float(np.mean(net_bps))
        return ev, 0.0, float("inf"), B

    G = np.zeros(B, dtype=np.float64)
    K = np.zeros(B, dtype=np.float64)
    trade_weeks = fx_week_id[exit_ids] - lo
    np.add.at(G, trade_weeks, net_bps)
    np.add.at(K, trade_weeks, 1.0)

    n_tot = max(1.0, float(K.sum()))
    ev = float(G.sum() / n_tot)
    resid = G - ev * K
    se = math.sqrt((B / (B - 1.0)) * float(np.sum(resid * resid))) / n_tot
    t_val = ev / se if (se > 0.0 and math.isfinite(se)) else 0.0
    return ev, t_val, se, B


class SimpleSepCMAES:
    """Kompakter, abhaengigkeitsfreier sep-CMA-ES-Maximierer fuer 11..21 stetige Parameter."""

    def __init__(self, dim: int, pop_size: int = 36, sigma0: float = 0.45, seed: int = 42) -> None:
        self.rng = np.random.default_rng(seed)
        self.dim = int(dim)
        self.pop_size = int(pop_size)
        self.mu = max(1, self.pop_size // 2)
        self.mean = self.rng.normal(0.0, 0.20, size=self.dim)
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
        self.sigma = float(np.clip(self.sigma * math.exp((self.c_sigma / self.d_sigma) * (norm_ps / self.chi_d - 1.0)), 1e-3, 3.0))


def cma_candidate_fitness(
    raw_genome: np.ndarray,
    store: EURUSD20YStore,
    allowed_mask: np.ndarray,
    two_regime: bool,
    start: int,
    end: int,
    min_trades: int,
    profile: H4BarrierProfile = E0_H4_TRAIL,
    l2_reg: float = 0.01,
) -> float:
    """
    Gepatchte Trainingsfitness gegen die Null-Trade-Falle:
    - 0 Trades liefert ca. `-4.5` (glatte quadratische Rampe bis `min_trades`),
      sodass aktives Handeln im Zielband strikt bevorzugt wird.
    - Oberhalb `min_trades` maximiert CMA-ES direkt den wochengeclusterten Netto-`t`-Wert
      abzueglich eines Drawdown-Ueberschusses (`dd > 6 %`) und leichter L2-Regularisierung.
    """
    w_exp, w_rev, th_exp, th_rev, g_vol, g_sqz, g_adx = decode_cma_genome(raw_genome, two_regime)
    out = simulate_eurusd_h4atr(
        store.features, store.o, store.h, store.l, store.c, store.h4_atr14, store.h4_vol_ratio,
        store.spread_side, store.real, store.tradable, store.calendar.session_id,
        store.calendar.friday_exit_mask, store.calendar.swap_mult_bar,
        allowed_mask, w_exp, w_rev, th_exp, th_rev, g_vol, g_sqz, g_adx,
        start, end,
        sl_mult=profile.sl_h4_atr, tp_mult=profile.tp_h4_atr, use_trailing=profile.use_trailing,
        trail_start_mult=profile.trail_start_h4_atr, trail_dist_mult=profile.trail_dist_h4_atr,
        max_hold_bars=profile.max_hold_bars, cost_mult=1.0,
        commission_side=profile.commission_side, slippage_base=profile.slippage_base,
        swap_long_daily=profile.swap_long_daily, swap_short_daily=profile.swap_short_daily,
        record=True,
    )
    nt = int(out[7])
    maxdd = float(out[9])
    if nt == 0:
        return -4.50 - l2_reg * float(np.mean(raw_genome ** 2))

    _, t_cl, _, _ = weekly_cluster_stats(out[1], out[5], store.calendar.fx_week_id, start, end)
    shortfall = max(0.0, (float(min_trades) - float(nt)) / max(1.0, float(min_trades)))
    activity_pen = 4.50 * (shortfall * shortfall)
    dd_pen = 15.0 * max(0.0, maxdd - 0.06) ** 2
    reg_pen = l2_reg * float(np.mean(raw_genome ** 2))
    return t_cl - activity_pen - dd_pen - reg_pen


@dataclass(frozen=True)
class CommitteeModel:
    w_exp: np.ndarray
    w_rev: np.ndarray
    theta_exp: float
    theta_rev: float
    gamma_vol: float
    gamma_squeeze: float
    gamma_adx_rev: float


def average_seed_committees(raw_genomes: list[np.ndarray], two_regime: bool) -> CommitteeModel:
    """Mittelt die Seed-Richtungsvektoren und re-normiert sie auf Einheitslaenge `||w||_2 = 1.0`."""
    decoded = [decode_cma_genome(g, two_regime) for g in raw_genomes]
    w_exp_mean = np.mean([d[0] for d in decoded], axis=0)
    w_exp_mean = w_exp_mean / (float(np.linalg.norm(w_exp_mean)) + 1e-12)

    w_rev_mean = np.mean([d[1] for d in decoded], axis=0)
    w_rev_mean = w_rev_mean / (float(np.linalg.norm(w_rev_mean)) + 1e-12)

    return CommitteeModel(
        w_exp=np.ascontiguousarray(w_exp_mean, dtype=np.float64),
        w_rev=np.ascontiguousarray(w_rev_mean, dtype=np.float64),
        theta_exp=float(np.mean([d[2] for d in decoded])),
        theta_rev=float(np.mean([d[3] for d in decoded])),
        gamma_vol=float(np.mean([d[4] for d in decoded])),
        gamma_squeeze=float(np.mean([d[5] for d in decoded])),
        gamma_adx_rev=float(np.mean([d[6] for d in decoded])),
    )


def fit_ridge_session_baseline(
    store: EURUSD20YStore,
    allowed_mask: np.ndarray,
    train_start: int,
    train_end: int,
    purge_end: int,
    val_start: int,
    val_end: int,
    profile: H4BarrierProfile = E0_H4_TRAIL,
    ridge_lambda: float = 500.0,
) -> CommitteeModel:
    """Geschlossene Ridge-Referenz fuer denselben Session-Filter und dasselbe H4-ATR-Exit-Profil."""
    horizon_lim = min(purge_end, len(store.c))
    entry_lim = min(train_end, horizon_lim - profile.max_hold_bars - 1)

    xs = []
    ys = []
    seen = 0
    for t in range(train_start, max(train_start, entry_lim)):
        if store.tradable[t] and allowed_mask[int(store.calendar.session_id[t])]:
            seen += 1
            if seen % 3 == 0:
                _, net_r_l, _, _ = label_hypothetical_trade(
                    t, 1, store.o, store.h, store.l, store.c, store.h4_atr14, store.h4_vol_ratio,
                    store.spread_side, store.calendar.friday_exit_mask, store.calendar.swap_mult_bar,
                    horizon_lim, sl_mult=profile.sl_h4_atr, tp_mult=profile.tp_h4_atr,
                    use_trailing=profile.use_trailing, trail_start_mult=profile.trail_start_h4_atr,
                    trail_dist_mult=profile.trail_dist_h4_atr, max_hold_bars=profile.max_hold_bars,
                )
                _, net_r_s, _, _ = label_hypothetical_trade(
                    t, -1, store.o, store.h, store.l, store.c, store.h4_atr14, store.h4_vol_ratio,
                    store.spread_side, store.calendar.friday_exit_mask, store.calendar.swap_mult_bar,
                    horizon_lim, sl_mult=profile.sl_h4_atr, tp_mult=profile.tp_h4_atr,
                    use_trailing=profile.use_trailing, trail_start_mult=profile.trail_start_h4_atr,
                    trail_dist_mult=profile.trail_dist_h4_atr, max_hold_bars=profile.max_hold_bars,
                )
                xs.append(store.features[t, :8])
                ys.append(net_r_l - net_r_s)

    if len(ys) < 30:
        w = np.zeros(8, dtype=np.float64)
        w[0] = 1.0
    else:
        X = np.asarray(xs, dtype=np.float64)
        y = np.asarray(ys, dtype=np.float64)
        w = np.linalg.solve(X.T @ X + ridge_lambda * np.eye(8), X.T @ y)
        w = w / (float(np.linalg.norm(w)) + 1e-12)

    best_th = 0.35
    best_score = -1e18
    for th in np.arange(0.20, 0.56, 0.05):
        out = simulate_eurusd_h4atr(
            store.features, store.o, store.h, store.l, store.c, store.h4_atr14, store.h4_vol_ratio,
            store.spread_side, store.real, store.tradable, store.calendar.session_id,
            store.calendar.friday_exit_mask, store.calendar.swap_mult_bar,
            allowed_mask, w, w, float(th), float(th), 0.0, 0.0, 0.0,
            val_start, val_end,
            sl_mult=profile.sl_h4_atr, tp_mult=profile.tp_h4_atr, use_trailing=profile.use_trailing,
            trail_start_mult=profile.trail_start_h4_atr, trail_dist_mult=profile.trail_dist_h4_atr,
            max_hold_bars=profile.max_hold_bars, record=True,
        )
        _, tc, _, _ = weekly_cluster_stats(out[1], out[5], store.calendar.fx_week_id, val_start, val_end)
        sc = tc if int(out[7]) >= 8 else tc - 5.0
        if sc > best_score:
            best_score = sc
            best_th = float(th)

    return CommitteeModel(w, w, best_th, best_th, 0.0, 0.0, 0.0)
