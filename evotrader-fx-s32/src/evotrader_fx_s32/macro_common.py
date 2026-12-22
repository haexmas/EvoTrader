from __future__ import annotations

import urllib.request
import pandas as pd


HOLDOUT_CUTOFF_EXCLUSIVE = pd.Timestamp("2025-07-01")


def _http_get_bytes(url: str, timeout: int = 60) -> bytes:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (compatible; fwbg-evotrader-s32/0.1)",
            "Accept": "text/csv,application/zip,application/octet-stream,*/*",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()
