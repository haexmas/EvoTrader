"""Read the local price and funding files of the study (FR-001 to FR-003, P-03, P-06, P-40).

A data directory holds ``px/<SYMBOL>.csv`` (date, c, v) and ``funding/<SYMBOL>.csv``
(time, rate), both in ascending UTC order. Reading stops at the first row after the
requested period, so later prices never enter the process (FR-002).
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections.abc import Collection, Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from evo_trader.perp_pilot.daily import MIN_HISTORY_DAYS, DailyBars, funding_by_day
from evo_trader.perp_pilot.panel import LAST_TEST_WEEK, LAST_VETO_WEEK

_DAY = np.timedelta64(1, "D")
_FIRST_DAY = np.datetime64("2019-09-01")
LAST_DEVELOPMENT_DAY = LAST_TEST_WEEK + 6 * _DAY
LAST_VETO_DAY = LAST_VETO_WEEK + 6 * _DAY
_NON_CRYPTO = "TRADIFI_PERPETUAL"
_KINDS = ("px", "funding")


@dataclass(frozen=True)
class LoadedBars:
    """Daily bars and what the report has to say about their origin (FR-025)."""

    bars: DailyBars
    record: dict[str, object]


@dataclass(frozen=True)
class _Contract:
    close: np.ndarray
    volume: np.ndarray
    funding: np.ndarray


@dataclass(frozen=True)
class _Listing:
    """What the archived exchange listing says about USDT perpetuals."""

    non_crypto_since: dict[str, np.datetime64]
    crypto_since: dict[str, np.datetime64]


def _read_listing(path: Path) -> _Listing:
    since: dict[bool, dict[str, np.datetime64]] = {True: {}, False: {}}
    for entry in json.loads(path.read_text(encoding="utf-8"))["symbols"]:
        kind = entry["contractType"]
        if entry["quoteAsset"] == "USDT" and kind in ("PERPETUAL", _NON_CRYPTO):
            day = np.datetime64(int(entry["onboardDate"]), "ms").astype("datetime64[D]")
            since[kind == _NON_CRYPTO][entry["symbol"]] = day
    return _Listing(non_crypto_since=since[True], crypto_since=since[False])


def _rows(path: Path, columns: tuple[str, ...], end: str) -> Iterator[list[str]]:
    """Rows whose first column is before ``end``; the first later row ends the reading."""
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        if tuple(next(reader, ())) != columns:
            raise ValueError(f"{path.name}: expected the columns {columns}")
        previous = ""
        for row in reader:
            if row[0] >= end:
                return
            if row[0] <= previous:
                raise ValueError(f"{path.name}: rows are not in ascending order at {row[0]}")
            previous = row[0]
            yield row


def _read_contract(directory: Path, symbol: str, dates: np.ndarray) -> _Contract:
    """One contract on ``dates``; days without a row have volume zero."""
    close, volume = np.full(len(dates), np.nan), np.zeros(len(dates))
    end = dates[-1] + _DAY
    for day, price, size in _rows(directory / "px" / f"{symbol}.csv", ("date", "c", "v"), str(end)):
        index = int((np.datetime64(day, "D") - dates[0]) / _DAY)
        if index >= 0:
            close[index], volume[index] = float(price), float(size)

    # Payments snap to the nearest hour (P-06), so 00:00 of the next day runs up to 00:30.
    path = directory / "funding" / f"{symbol}.csv"
    events = list(_rows(path, ("time", "rate"), f"{end} 00:30"))
    times = np.array([time for time, _ in events], dtype="datetime64[ms]")
    rates = np.array([float(rate) for _, rate in events])
    paid_days = funding_by_day(times, np.ones(len(rates)), dates) > 0
    funding = np.where(paid_days, funding_by_day(times, rates, dates), np.nan)
    return _Contract(close, volume, funding)


def _symbols(directory: Path) -> list[str]:
    names = {kind: {path.stem for path in (directory / kind).glob("*.csv")} for kind in _KINDS}
    if names["px"] != names["funding"]:
        raise ValueError(f"price and funding files differ: {names['px'] ^ names['funding']}")
    if not names["px"]:
        raise ValueError("the data directory holds no price files")
    return sorted(names["px"])


def _digest(directory: Path) -> str:
    """One checksum over names and contents of all price and funding files."""
    total = hashlib.sha256()
    for kind in _KINDS:
        for path in sorted((directory / kind).glob("*.csv")):
            content = hashlib.sha256(path.read_bytes()).hexdigest()
            total.update(f"{content}  {kind}/{path.name}\n".encode())
    return total.hexdigest()


def _file_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_period(directory: Path, dates: np.ndarray, listing: _Listing) -> dict[str, _Contract]:
    """All contracts of a directory, without the days of a non-crypto contract (P-03)."""
    contracts = {}
    for symbol in _symbols(directory):
        contract = _read_contract(directory, symbol, dates)
        since = listing.non_crypto_since.get(symbol)
        if since is not None:
            contract.volume[dates >= since] = 0.0
        contracts[symbol] = contract
    return contracts


def _assemble(
    dates: np.ndarray, contracts: dict[str, _Contract], listing: _Listing
) -> tuple[DailyBars, dict[str, object]]:
    traded = {symbol: contract.volume > 0 for symbol, contract in contracts.items()}
    symbols = tuple(sorted(symbol for symbol, days in traded.items() if days.any()))
    without_funding = {
        symbol: [str(day) for day in dates[traded[symbol] & np.isnan(contracts[symbol].funding)]]
        for symbol in symbols
    }
    bars = DailyBars(
        dates=dates,
        symbols=symbols,
        close=np.stack([contracts[symbol].close for symbol in symbols], axis=1),
        volume=np.stack([contracts[symbol].volume for symbol in symbols], axis=1),
        funding=np.nan_to_num(np.stack([contracts[symbol].funding for symbol in symbols], axis=1)),
    )
    unused = sorted(set(contracts) - set(symbols))
    record = {
        "first_day": str(dates[0]),
        "last_day": str(dates[-1]),
        "contracts": len(symbols),
        "excluded_non_crypto": [name for name in unused if name in listing.non_crypto_since],
        "without_prices": [name for name in unused if name not in listing.non_crypto_since],
        "days_without_funding": {name: days for name, days in without_funding.items() if days},
    }
    return bars, record


def _development_dates() -> np.ndarray:
    return np.arange(_FIRST_DAY, LAST_DEVELOPMENT_DAY + _DAY)


def load_development_bars(directory: Path, exchange_info: Path) -> LoadedBars:
    """All bars up to the last exit before the veto period (FR-002)."""
    listing = _read_listing(exchange_info)
    dates = _development_dates()
    bars, record = _assemble(dates, _read_period(directory, dates, listing), listing)
    record["sha256"] = {
        "development_files": _digest(directory),
        "exchange_info": _file_digest(exchange_info),
    }
    return LoadedBars(bars, record)


def load_veto_bars(
    development: Path, veto: Path, exchange_info: Path, unavailable: Collection[str] = ()
) -> LoadedBars:
    """Development bars continued by the veto period; call only after all gates passed (FR-020).

    ``unavailable`` names contracts for which the source has no data (P-40).
    """
    listing = _read_listing(exchange_info)
    early = _development_dates()
    late = np.arange(LAST_DEVELOPMENT_DAY + _DAY, LAST_VETO_DAY + _DAY)
    before = _read_period(development, early, listing)

    newest = LAST_VETO_DAY - MIN_HISTORY_DAYS * _DAY
    required = {symbol for symbol, contract in before.items() if contract.volume[-1] > 0}
    required |= {symbol for symbol, since in listing.crypto_since.items() if since <= newest}
    after = _read_period(veto, late, listing)
    present = {symbol for symbol, contract in after.items() if np.any(contract.volume > 0)}
    missing = required - present - set(unavailable)
    if missing:
        raise ValueError(f"veto data is missing for {sorted(missing)} (P-40)")

    joined = {
        symbol: _Contract(
            *(
                np.concatenate([getattr(first, name), getattr(second, name)])
                for name in ("close", "volume", "funding")
            )
        )
        for symbol in set(before) | set(after)
        for first in [before.get(symbol) or _absent(len(early))]
        for second in [after.get(symbol) or _absent(len(late))]
    }
    bars, record = _assemble(np.concatenate([early, late]), joined, listing)
    record["unavailable"] = sorted(unavailable)
    record["sha256"] = {
        "development_files": _digest(development),
        "veto_files": _digest(veto),
        "exchange_info": _file_digest(exchange_info),
    }
    return LoadedBars(bars, record)


def _absent(n_days: int) -> _Contract:
    return _Contract(np.full(n_days, np.nan), np.zeros(n_days), np.full(n_days, np.nan))
