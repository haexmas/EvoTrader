from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class H4BarrierProfile:
    name: str = "E0_H4_TRAIL"
    sl_h4_atr: float = 1.25          # 1.0 R Referenzrisiko (~35-45 bps auf EURUSD)
    tp_h4_atr: float = 2.50          # +2.0 R Ziel
    use_trailing: bool = True
    trail_start_h4_atr: float = 1.50 # Aktiviert ab +1.2 R, wirksam ab Folgekerze
    trail_dist_h4_atr: float = 0.75
    max_hold_bars: int = 96          # 4 volle Handelstage
    commission_side: float = 0.00003 # 0.3 bps je Seite = 0.6 bps Round-Turn
    slippage_base: float = 0.00002   # 0.2 bps * (ATR14_H4 / ATR100_H4)
    swap_long_daily: float = -0.00002
    swap_short_daily: float = -0.00001


E0_H4_TRAIL = H4BarrierProfile(name="E0_H4_TRAIL", use_trailing=True)
E1_H4_FIXED = H4BarrierProfile(name="E1_H4_FIXED", use_trailing=False, sl_h4_atr=1.25, tp_h4_atr=2.00)
