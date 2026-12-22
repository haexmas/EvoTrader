from __future__ import annotations

import pandas as pd

# Harte Zeitgrenze der explorativen Forschungs-Sandbox:
# Kein einziger Zeitstempel ab 2014-01-01 darf in Stufe 0 gelesen werden!
SANDBOX_MAX_CUTOFF_UTC = pd.Timestamp("2014-01-01T00:00:00Z")
