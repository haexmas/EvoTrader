"""
Hilfsskript zum direkten Exportieren sauberer UTC-Kerzen (inkl. echtem Broker-Spread)
aus MetaTrader 5 (Windows) in das CSV-Format von evo-trader.

Voraussetzung: pip install -e . MetaTrader5   (im Repository-Verzeichnis, installiert auch evo-trader)
Beispiel:      python scripts/export_mt5_forex_utc.py --symbol EURUSD --timeframe H1 --bars 25000 --server-timezone NY+7

MT5 liefert Kerzenzeiten in der Serverzeit des Brokers. `--server-timezone` ist deshalb Pflicht:
"NY+7" (uebliche Forex-Serverzeit), ein IANA-Name wie "Europe/Athens" oder "UTC".
"""

from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd

from evo_trader.data.loader import server_time_to_utc


def export_from_mt5(symbol: str, timeframe_str: str, n_bars: int, out_dir: Path, server_timezone: str) -> Path:
    try:
        import MetaTrader5 as mt5
    except ImportError as exc:
        raise SystemExit(
            "Das Paket 'MetaTrader5' ist nicht installiert (`pip install MetaTrader5`). "
            "Alternativ kannst du Kerzen direkt im MT5-Terminal unter 'Symbole -> Balken -> Exportieren' als CSV speichern."
        ) from exc

    tf_map = {
        "M5": mt5.TIMEFRAME_M5,
        "M15": mt5.TIMEFRAME_M15,
        "M30": mt5.TIMEFRAME_M30,
        "H1": mt5.TIMEFRAME_H1,
        "H4": mt5.TIMEFRAME_H4,
        "D1": mt5.TIMEFRAME_D1,
    }
    if timeframe_str.upper() not in tf_map:
        raise ValueError(f"Unbekannter Timeframe '{timeframe_str}'. Erlaubt: {list(tf_map)}")

    if not mt5.initialize():
        raise RuntimeError(f"MT5 initialize() fehlgeschlagen: {mt5.last_error()}")

    try:
        rates = mt5.copy_rates_from_pos(symbol, tf_map[timeframe_str.upper()], 0, int(n_bars))
        if rates is None or len(rates) == 0:
            raise RuntimeError(f"Keine Historie fuer {symbol} erhalten: {mt5.last_error()}")

        df = pd.DataFrame(rates)
        out_df = pd.DataFrame(
            {
                "timestamp": server_time_to_utc(df["time"].to_numpy(dtype="int64"), server_timezone),
                "open": df["open"],
                "high": df["high"],
                "low": df["low"],
                "close": df["close"],
                "tickvol": df["tick_volume"],
                "spread": df["spread"],
            }
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{symbol.upper()}_{timeframe_str.upper()}.csv"
        out_df.to_csv(out_path, index=False)
        print(f"Exportiert: {out_path} ({len(out_df)} Kerzen)")
        return out_path
    finally:
        mt5.shutdown()


def main() -> None:
    parser = argparse.ArgumentParser(description="Exportiert MT5-Forex-Historie fuer evo-trader.")
    parser.add_argument("--symbol", type=str, default="EURUSD")
    parser.add_argument("--timeframe", type=str, default="H1")
    parser.add_argument("--bars", type=int, default=25_000)
    parser.add_argument("--out-dir", type=str, default="data")
    parser.add_argument("--server-timezone", type=str, required=True, help='"NY+7", IANA-Name oder "UTC".')
    args = parser.parse_args()
    export_from_mt5(args.symbol, args.timeframe, args.bars, Path(args.out_dir), args.server_timezone)


if __name__ == "__main__":
    main()
