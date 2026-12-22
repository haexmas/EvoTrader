from __future__ import annotations

import math
import numpy as np
from evo_trader._numba import njit


@njit(cache=True)
def compute_cyclical_utc_time_features(
    timestamps: np.ndarray,
    has_utc_timestamps: bool = True,
) -> np.ndarray:
    """
    Berechnet strikt kausal (nur aus timestamps[t]) die zyklische UTC-Tageszeit:
    Spalte 0: sin(2*pi * sec_of_day / 86400) in [-1, 1]
    Spalte 1: cos(2*pi * sec_of_day / 86400) in [-1, 1]
    Falls keine echten Kalender-Zeitstempel vorliegen, wird ein Null-Array geliefert.
    """
    n = len(timestamps)
    out = np.zeros((n, 2), dtype=np.float64)
    if not has_utc_timestamps:
        return out

    two_pi = 2.0 * math.pi
    for t in range(n):
        sec_in_day = timestamps[t] % 86_400
        if sec_in_day < 0:
            sec_in_day += 86_400
        angle = two_pi * (float(sec_in_day) / 86_400.0)
        out[t, 0] = math.sin(angle)
        out[t, 1] = math.cos(angle)

    return out
