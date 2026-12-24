"""Loading of the local files: cutoff, contract types, funding days and the veto seam."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from evo_trader.perp_pilot.local_data import (
    LAST_DEVELOPMENT_DAY,
    load_development_bars,
    load_veto_bars,
)

DAY = np.timedelta64(1, "D")


def write_contract(root: Path, symbol: str, first: str, last: str, price: float = 10.0) -> None:
    days = np.arange(np.datetime64(first), np.datetime64(last) + DAY)
    for kind in ("px", "funding"):
        (root / kind).mkdir(parents=True, exist_ok=True)
    bars = "".join(f"{day},{price},5.0\n" for day in days)
    (root / "px" / f"{symbol}.csv").write_text("date,c,v\n" + bars)
    paid = "".join(f"{day + DAY} 00:00:00.004,0.001\n" for day in days)
    (root / "funding" / f"{symbol}.csv").write_text("time,rate\n" + paid)


def write_listing(root: Path, **contracts: tuple[str, str]) -> Path:
    entries = [
        {
            "symbol": symbol,
            "contractType": kind,
            "quoteAsset": "USDT",
            "onboardDate": int(np.datetime64(day, "ms").astype(np.int64)),
        }
        for symbol, (kind, day) in contracts.items()
    ]
    path = root / "exchange.json"
    path.write_text(json.dumps({"symbols": entries}))
    return path


@pytest.fixture
def source(tmp_path: Path) -> tuple[Path, Path]:
    root = tmp_path / "development"
    write_contract(root, "BTCUSDT", "2025-05-01", "2025-05-19")
    return root, write_listing(tmp_path, BTCUSDT=("PERPETUAL", "2019-09-08"))


def test_reading_stops_before_the_veto_period(source) -> None:
    root, listing = source
    path = root / "px" / "BTCUSDT.csv"
    before = load_development_bars(root, listing).record["sha256"]
    path.write_text(path.read_text() + "2025-05-20,not-a-number,never read\n")
    loaded = load_development_bars(root, listing)
    assert loaded.record["sha256"] == before
    assert loaded.bars.dates[-1] == LAST_DEVELOPMENT_DAY == np.datetime64("2025-05-18")
    # The payment at 00:00 of 2025-05-19 closes the last day, the next one is not loaded.
    assert loaded.bars.funding[-1, 0] == pytest.approx(0.001)


def test_funding_times_may_use_the_iso_separator(source) -> None:
    root, listing = source
    path = root / "funding" / "BTCUSDT.csv"
    path.write_text(path.read_text().replace(" 00:00", "T00:00"))
    assert load_development_bars(root, listing).bars.funding[-1, 0] == pytest.approx(0.001)


@pytest.mark.parametrize("rate", ["inf", "nan"])
def test_undefined_funding_rates_are_refused(source, rate: str) -> None:
    root, listing = source
    path = root / "funding" / "BTCUSDT.csv"
    path.write_text(path.read_text().replace("0.001", rate, 1))
    with pytest.raises(ValueError, match="finite"):
        load_development_bars(root, listing)


def test_reused_ticker_keeps_its_earlier_crypto_contract(source, tmp_path: Path) -> None:
    root, _ = source
    write_contract(root, "NUUSDT", "2025-05-01", "2025-05-10")
    write_contract(root, "TSLAUSDT", "2025-05-12", "2025-05-18")
    listing = write_listing(
        tmp_path,
        NUUSDT=("TRADIFI_PERPETUAL", "2026-11-12"),
        TSLAUSDT=("TRADIFI_PERPETUAL", "2025-05-12"),
    )
    loaded = load_development_bars(root, listing)
    assert loaded.bars.symbols == ("BTCUSDT", "NUUSDT")
    assert loaded.record["excluded_non_crypto"] == ["TSLAUSDT"]


def test_empty_files_and_days_without_funding_are_named(source) -> None:
    root, listing = source
    (root / "px" / "NEWUSDT.csv").write_text("date,c,v\n")
    (root / "funding" / "NEWUSDT.csv").write_text("time,rate\n")
    path = root / "funding" / "BTCUSDT.csv"
    header, _, *rest = path.read_text().splitlines()
    path.write_text("\n".join([header, *rest]) + "\n")
    loaded = load_development_bars(root, listing)
    assert loaded.record["without_prices"] == ["NEWUSDT"]
    assert loaded.record["days_without_funding"] == {"BTCUSDT": ["2025-05-01"]}
    assert np.all(np.isfinite(loaded.bars.funding))


@pytest.mark.parametrize("row", ["2025-05-19,1.0,1.0", "2025-05-03,1.0,1.0"])
def test_unordered_rows_are_refused(source, row: str) -> None:
    root, listing = source
    path = root / "px" / "BTCUSDT.csv"
    lines = path.read_text().splitlines()
    path.write_text("\n".join([lines[0], "2025-05-03,1.0,1.0", *lines[1:3], row]) + "\n")
    with pytest.raises(ValueError, match="ascending"):
        load_development_bars(root, listing)


def test_checksum_follows_the_content(source) -> None:
    root, listing = source
    before = load_development_bars(root, listing).record["sha256"]
    write_contract(root, "BTCUSDT", "2025-05-01", "2025-05-19", price=11.0)
    after = load_development_bars(root, listing).record["sha256"]
    assert before["development_files"] != after["development_files"]
    assert before["exchange_info"] == after["exchange_info"]


def test_veto_bars_continue_the_development_bars(source, tmp_path: Path) -> None:
    root, listing = source
    write_contract(root, "GONEUSDT", "2025-05-01", "2025-05-10")
    veto = tmp_path / "veto"
    write_contract(veto, "BTCUSDT", "2025-05-01", "2026-11-19", price=20.0)
    write_contract(veto, "NEWUSDT", "2025-08-01", "2026-11-19")
    bars = load_veto_bars(root, veto, listing).bars
    assert bars.symbols == ("BTCUSDT", "GONEUSDT", "NEWUSDT")
    assert bars.dates[-1] == np.datetime64("2026-11-15")
    seam = int((np.datetime64("2025-05-19") - bars.dates[0]) / DAY)
    assert bars.close[seam - 1 : seam + 1, 0].tolist() == [10.0, 20.0]
    assert bars.funding[seam - 1 : seam + 1, 0] == pytest.approx([0.001, 0.001])


def test_missing_veto_contracts_must_be_named(source, tmp_path: Path) -> None:
    root, listing = source
    write_contract(root, "AERGOUSDT", "2025-05-01", "2025-05-19")
    veto = tmp_path / "veto"
    write_contract(veto, "BTCUSDT", "2025-05-19", "2026-11-19")
    with pytest.raises(ValueError, match="AERGOUSDT"):
        load_veto_bars(root, veto, listing)
    loaded = load_veto_bars(root, veto, listing, ["AERGOUSDT"])
    assert loaded.record["unavailable"] == ["AERGOUSDT"]


def test_a_reused_ticker_does_not_count_as_veto_data(source, tmp_path: Path) -> None:
    root, _ = source
    write_contract(root, "MDTUSDT", "2025-05-01", "2025-05-19")
    veto = tmp_path / "veto"
    write_contract(veto, "BTCUSDT", "2025-05-19", "2026-11-19")
    write_contract(veto, "MDTUSDT", "2026-10-21", "2026-11-19")
    listing = write_listing(tmp_path, MDTUSDT=("TRADIFI_PERPETUAL", "2026-10-21"))
    with pytest.raises(ValueError, match="MDTUSDT"):
        load_veto_bars(root, veto, listing)
