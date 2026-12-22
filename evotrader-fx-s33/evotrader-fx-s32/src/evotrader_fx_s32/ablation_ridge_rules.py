from __future__ import annotations

import math
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from evotrader_fx_s32.panel_builder import Daily10NYPanel


def _fit_ridge_beta_subset(
    panel: Daily10NYPanel,
    train_start: int,
    train_end: int,
    feature_indices: tuple[int, ...],
    active_ccy_mask: np.ndarray,
    ridge_alpha: float = 250.0,
) -> tuple[np.ndarray, float, float]:
    """
    Schaetzt Ridge ohne Intercept ausschliesslich auf `feature_indices` und den erlaubten Waehrungen
    (`active_ccy_mask`, z. B. 6 Paare ohne NZD vs. 7 Paare mit NZD).
    Gibt zusaetzlich das 20%- und 60%-Quantil der Trainings-Score-Spannweite fuer die Dispersions-Regel zurueck.
    """
    gross_1d = panel.spot_simple_ret + panel.carry_simple_ret
    xs = []
    ys = []
    for t in range(train_start, max(train_start, train_end - 5), 5):
        valid_c = np.flatnonzero(panel.valid_mask[t] & active_ccy_mask)
        if len(valid_c) < 4:
            continue
        fwd5 = np.prod(1.0 + gross_1d[t : t + 5, valid_c], axis=0) - 1.0
        fwd5_centered = fwd5 - np.mean(fwd5)
        xs.append(panel.features[t, valid_c, :][:, feature_indices])
        ys.append(fwd5_centered)

    beta_full = np.zeros(6, dtype=np.float64)
    if len(xs) < 15:
        beta_full[feature_indices[0]] = 1.0
        return beta_full, 0.0, 0.0

    X_tr = np.vstack(xs)
    y_tr = np.concatenate(ys)
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    model = Ridge(alpha=ridge_alpha, fit_intercept=False)
    model.fit(X_tr_s, y_tr)
    beta_sub = model.coef_ / np.maximum(scaler.scale_, 1e-12)
    for idx_k, f_i in enumerate(feature_indices):
        beta_full[f_i] = beta_sub[idx_k]

    # Berechne kausal im Trainingsfenster die Verteilung der Top-vs-Bottom-Score-Spannweite
    spreads = []
    for t in range(train_start, train_end, 5):
        valid_c = np.flatnonzero(panel.valid_mask[t] & active_ccy_mask)
        if len(valid_c) >= 4:
            sc = panel.features[t, valid_c, :] @ beta_full
            spreads.append(float(np.max(sc) - np.min(sc)))
    q20, q60 = np.quantile(spreads, [0.20, 0.60]) if len(spreads) >= 10 else (0.0, 0.0)
    return beta_full, float(q20), float(q60)


def _generate_ridge_rule_weights(
    panel: Daily10NYPanel,
    beta_full: np.ndarray,
    active_ccy_mask: np.ndarray,
    test_start: int,
    test_end: int,
    rule_mode: str = "WEEKLY_100X",
    q20_disp: float = 0.0,
    q60_disp: float = 0.0,
    target_ann_vol: float = 0.0257,  # Ex-post Volatilitaet von T-000251 (~2.57 % p.a.)
) -> np.ndarray:
    """
    Erzeugt nicht-evolutionaere Vergleichs-Gewichtspfade fuer Prioritaet 2 & 3:
    - `WEEKLY_100X`: Standard-Dienstags-Rebalance auf 1.00x Brutto-Exposure
    - `STATIC_075X`: Konstante 0.749x Brutto-Exposition (gleiche mittlere Exposition wie T-000251)
    - `EXANTE_VOL_TARGET`: Kausale 60-Tages-Volatilitaetssteuerung auf `target_ann_vol = 2.57 %` (gedeckelt bei 1.00x)
    - `CONVICTION_DISPERSION`: `0 %` (`Flat`) unter `q20_disp`, `50 %` zwischen `q20..q60`, `100 %` ueber `q60_disp`
    - `DAILY_RANK_HYSTERESIS`: Taegliche Pruefung um 10:00 NY mit festem Rang-Puffer (behalte offene Positionen,
      solange sie in den Top-3 bzw. Bottom-3 bleiben; skaliert auf 0.75x Brutto-Exposition)
    """
    n_steps = max(0, test_end - test_start)
    n_ccy = len(panel.currencies)
    w_out = np.zeros((n_steps, n_ccy), dtype=np.float64)
    cur_w = np.zeros(n_ccy, dtype=np.float64)
    initialized = False
    gross_1d = panel.spot_simple_ret + panel.carry_simple_ret

    for j in range(n_steps):
        t = test_start + j
        days_since_epoch = int(panel.dates[t].astype("int64"))
        dow = (days_since_epoch + 3) % 7
        valid_c = np.flatnonzero(panel.valid_mask[t] & active_ccy_mask)

        if rule_mode == "DAILY_RANK_HYSTERESIS":
            if len(valid_c) < 4:
                cur_w[:] = 0.0
            else:
                sc = panel.features[t, valid_c, :] @ beta_full
                rk = valid_c[np.argsort(sc, kind="stable")]
                top3 = set(rk[-3:].tolist())
                bot3 = set(rk[:3].tolist())

                prev_longs = [c for c in valid_c if cur_w[c] > 0.0 and c in top3]
                prev_shorts = [c for c in valid_c if cur_w[c] < 0.0 and c in bot3]

                for c_cand in reversed(rk.tolist()):
                    if len(prev_longs) >= 2:
                        break
                    if c_cand not in prev_longs and c_cand not in prev_shorts:
                        prev_longs.append(c_cand)

                for c_cand in rk.tolist():
                    if len(prev_shorts) >= 2:
                        break
                    if c_cand not in prev_shorts and c_cand not in prev_longs:
                        prev_shorts.append(c_cand)

                cur_w[:] = 0.0
                leg_w = 0.25 * 0.74884267
                for c_l in prev_longs[:2]:
                    cur_w[c_l] = leg_w
                for c_s in prev_shorts[:2]:
                    cur_w[c_s] = -leg_w
            w_out[j, :] = cur_w
            continue

        # Woechentliche Dienstags-Entscheidung fuer die vier Ridge-Kontrollregeln
        if (not initialized) or (dow == 1):
            cur_w[:] = 0.0
            if len(valid_c) >= 4:
                sc = panel.features[t, valid_c, :] @ beta_full
                rk = valid_c[np.argsort(sc, kind="stable")]
                disp = float(sc[np.argmax(sc)] - sc[np.argmin(sc)])

                base_w = np.zeros(n_ccy, dtype=np.float64)
                base_w[rk[-2:]] = 0.25
                base_w[rk[:2]] = -0.25

                scale = 1.0
                if rule_mode == "STATIC_075X":
                    scale = 0.74884267
                elif rule_mode == "EXANTE_VOL_TARGET":
                    h0 = max(0, t - 60)
                    if t - h0 >= 20:
                        hist_port = gross_1d[h0:t, :] @ base_w
                        realized_ann_vol = float(np.std(hist_port, ddof=1) * math.sqrt(260.0))
                        if realized_ann_vol > 1e-6:
                            scale = min(1.0, target_ann_vol / realized_ann_vol)
                    else:
                        scale = 0.75
                elif rule_mode == "CONVICTION_DISPERSION":
                    if disp < q20_disp:
                        scale = 0.0
                    elif disp < q60_disp:
                        scale = 0.50
                    else:
                        scale = 1.00

                cur_w[:] = base_w * scale
                initialized = True

        w_out[j, :] = cur_w

    return w_out
