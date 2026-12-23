"""Known late publications of the CFTC Commitments of Traders report.

The CFTC normally releases Tuesday's positions on Friday at 15:30 New York time. During government
shutdowns and the ION outage, reports appeared weeks later. Decisions fall at 10:00 New York time,
so a report is usable no earlier than the calendar day after its release.

Sources (https://www.cftc.gov): press releases 6745-13, 7864-19 and 9147-25, plus the page
"COT Historical Special Announcements".
"""

from __future__ import annotations

import pandas as pd

# Covers regular releases, including those moved to the Monday after a holiday week.
MIN_DELAY_DAYS = 7

# Report date -> release date.
_LATE_RELEASES: dict[str, str] = {
    # Shutdown 2013: only the first date was announced exactly. The others were announced as "two
    # reports in the week of" 28 October and 4 November; the last day of that week is used.
    "2013-10-01": "2013-10-25",
    "2013-10-08": "2013-11-01",
    "2013-10-15": "2013-11-01",
    "2013-10-22": "2013-11-08",
    "2013-10-29": "2013-11-08",
    # Federal holidays on 25 and 26 December 2014.
    "2014-12-23": "2014-12-30",
    # Shutdown 2018/19: announced as 1 February, then every Tuesday and Friday in order.
    "2018-12-24": "2019-02-01",
    "2018-12-31": "2019-02-05",
    "2019-01-08": "2019-02-08",
    "2019-01-15": "2019-02-12",
    "2019-01-22": "2019-02-15",
    "2019-01-29": "2019-02-19",
    "2019-02-05": "2019-02-22",
    "2019-02-12": "2019-02-26",
    "2019-02-19": "2019-03-01",
    "2019-02-26": "2019-03-05",
    # Additional federal holiday on 24 December 2020.
    "2020-12-21": "2020-12-28",
    # ION outage 2023: actual release days.
    "2023-01-31": "2023-02-24",
    "2023-02-07": "2023-03-03",
    "2023-02-14": "2023-03-08",
    "2023-02-21": "2023-03-10",
    "2023-02-28": "2023-03-14",
    "2023-03-07": "2023-03-16",
    "2023-03-14": "2023-03-21",
    # Shutdown 2025: accelerated schedule of 9 December 2025.
    "2025-09-30": "2025-11-19",
    "2025-10-07": "2025-11-21",
    "2025-10-14": "2025-11-25",
    "2025-10-21": "2025-12-02",
    "2025-10-28": "2025-12-05",
    "2025-11-04": "2025-12-09",
    "2025-11-10": "2025-12-10",
    "2025-11-18": "2025-12-12",
    "2025-11-25": "2025-12-15",
    "2025-12-02": "2025-12-17",
    "2025-12-09": "2025-12-19",
    "2025-12-16": "2025-12-23",
}

LATE_RELEASES: dict[pd.Timestamp, pd.Timestamp] = {
    pd.Timestamp(report): pd.Timestamp(release) for report, release in _LATE_RELEASES.items()
}


def report_available_date(
    report_date: pd.Timestamp, delay_days: int = 7, use_release_calendar: bool = True
) -> pd.Timestamp:
    """First day on which a 10:00 New York decision may use the report."""
    if use_release_calendar and delay_days < MIN_DELAY_DAYS:
        raise ValueError(f"CFTC reports need a delay of at least {MIN_DELAY_DAYS} days.")
    available = report_date + pd.Timedelta(days=int(delay_days))
    release = LATE_RELEASES.get(report_date) if use_release_calendar else None
    if release is None:
        return available
    return max(available, release + pd.Timedelta(days=1))
