from __future__ import annotations

import math
import numpy as np
from scipy.stats import norm


def _dsr_approx(fold_returns: list[float], trial_sharpes: list[float], trials: int) -> float:
    """Approximate Bailey-López de Prado DSR from fold returns; report as diagnostic only."""
    values = np.asarray(fold_returns, dtype=np.float64)
    if len(values) < 3 or not np.isfinite(values).all():
        return float("nan")
    sd = float(values.std(ddof=1))
    if sd <= 1e-12:
        return float("nan")
    sr = float(values.mean() / sd)
    centered = values - values.mean()
    skew = float(np.mean(centered**3) / (np.mean(centered**2) ** 1.5 + 1e-12))
    kurt = float(np.mean(centered**4) / (np.mean(centered**2) ** 2 + 1e-12))
    arm_sharpes = np.asarray(trial_sharpes, dtype=np.float64)
    arm_sharpes = arm_sharpes[np.isfinite(arm_sharpes)]
    sigma_sr = float(arm_sharpes.std(ddof=1)) if len(arm_sharpes) > 1 else 0.0
    n_trials = max(1, int(trials))
    gamma = 0.5772156649015329
    sr0 = float(arm_sharpes.mean()) if len(arm_sharpes) else 0.0
    if n_trials > 1 and sigma_sr > 0.0:
        sr0 += sigma_sr * (
            (1.0 - gamma) * norm.ppf(1.0 - 1.0 / n_trials)
            + gamma * norm.ppf(1.0 - 1.0 / (n_trials * math.e))
        )
    denom = math.sqrt(max(1e-12, 1.0 - skew * sr + ((kurt - 1.0) / 4.0) * sr * sr))
    return float(norm.cdf((sr - sr0) * math.sqrt(len(values) - 1.0) / denom))
