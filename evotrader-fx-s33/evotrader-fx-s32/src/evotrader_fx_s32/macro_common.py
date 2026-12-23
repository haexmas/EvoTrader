from __future__ import annotations

from datetime import datetime, timezone
import urllib.request
import pandas as pd


HOLDOUT_CUTOFF_EXCLUSIVE = pd.Timestamp("2025-07-01")
FINAL_POSTMORTEM_END = pd.Timestamp("2027-01-01")
EARLIEST_FINAL_POSTMORTEM_UTC = datetime(2027, 1, 1, tzinfo=timezone.utc)


def assert_final_postmortem_date(now_utc: datetime | None = None) -> None:
    current = now_utc or datetime.now(timezone.utc)
    if current.tzinfo is None:
        raise ValueError("Post-Mortem-Uhr muss UTC-aware sein.")
    if current.astimezone(timezone.utc) < EARLIEST_FINAL_POSTMORTEM_UTC:
        raise RuntimeError("T-000251-Post-Mortem bleibt bis 2027-01-01 00:00 UTC gesperrt.")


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
