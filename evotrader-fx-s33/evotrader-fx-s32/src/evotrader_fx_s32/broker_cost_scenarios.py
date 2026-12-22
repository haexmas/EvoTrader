from __future__ import annotations

from dataclasses import dataclass


# Geldmarkt-Zinskonventionen je Waehrung (ACT/365 fuer Commonwealth, ACT/360 fuer USD/EUR/CHF/JPY)
DAY_COUNT_BASIS: dict[str, float] = {
    "USD": 360.0,
    "EUR": 360.0,
    "CHF": 360.0,
    "JPY": 360.0,
    "GBP": 365.0,
    "AUD": 365.0,
    "NZD": 365.0,
    "CAD": 365.0,
}

# Konservative Cross-Currency-Basis-Aufschlaege (in Prozentpunkten p.a.) gegenueber reinen Leitzinsdifferenzen:
# Historisch zahlten Nicht-USD-Finanzierungen (v. a. EUR, JPY, CHF) am Tom-Next-Swapmarkt im Mittel eine USD-Knappheitspraemie.
XCCY_BASIS_PCT_PA: dict[str, float] = {
    "EUR": -0.20,
    "JPY": -0.25,
    "CHF": -0.20,
    "GBP": -0.10,
    "AUD": -0.05,
    "NZD": -0.05,
    "CAD": -0.05,
}


@dataclass(frozen=True)
class BrokerCostScenario:
    name: str
    description: str
    reconcile_s32_baseline: bool = False
    use_delayed_11ny_fill: bool = False
    spread_multiplier: float = 1.0
    spread_addon_bps: float = 0.0             # Additiver Halbspread-Aufschlag in bps
    pair_half_spread_floor_bps: dict[str, float] | None = None
    commission_per_side: float = 0.00003      # 0.00003 = 0.30 bps einseitig
    intrabar_range_slippage_frac: float = 0.0 # Anteil der 10:00..11:00-NY-H1-Spanne als Slippage je Einheit |dw|
    apply_xccy_basis: bool = False
    broker_swap_spread_bps_pa: float = 0.0    # Jaehrlicher Broker-Finanzierungsabschlag je Einheit |w_c| (in bps/Jahr)
    pos_carry_haircut_frac: float = 0.0       # Abschlag auf positive Netto-Zinsgutschriften (z. B. 0.20 = -20 %)
    neg_carry_surcharge_frac: float = 0.0     # Aufschlag auf negative Netto-Zinsbelastungen (z. B. 0.20 = +20 %)


def preregistered_broker_scenarios() -> tuple[BrokerCostScenario, ...]:
    """
    Fuenf vorab definierte Kosten- und Finanzierungsfaelle von der exakten S-0032-Reproduktion
    bis zum Retail-CFD- und 10:00-NY-Option-Cut-/Delayed-Fill-Stresstest.
    """
    return (
        BrokerCostScenario(
            name="C0_S32_RECONCILE",
            description="Exakte S-0032-Referenz (Dukascopy S/2, 0.30 bps Komm., Kalendertage-Carry ohne Broker-Markup)",
            reconcile_s32_baseline=True,
            commission_per_side=0.00003,
        ),
        BrokerCostScenario(
            name="C1_INST_PRIME_ECN",
            description="Institutioneller Prime-of-Prime/ECN-Fall (Paar-Spread-Floors, 0.25 bps Komm., 2% H1-Range-Slippage, T+2/T+1-Swap, XCCY-Basis + 15 bps/J. Leg-Financing-Spread)",
            spread_multiplier=1.0,
            pair_half_spread_floor_bps={
                "EUR": 0.15, "JPY": 0.18, "GBP": 0.25, "AUD": 0.25, "CAD": 0.25, "CHF": 0.28, "NZD": 0.35,
            },
            commission_per_side=0.000025,
            intrabar_range_slippage_frac=0.02,
            apply_xccy_basis=True,
            broker_swap_spread_bps_pa=15.0,   # 15 bps/J. je Leg = 30 bps/J. auf ein Long/Short-Paar
            pos_carry_haircut_frac=0.10,
            neg_carry_surcharge_frac=0.10,
        ),
        BrokerCostScenario(
            name="C2_RETAIL_ECN_RAW",
            description="Typischer Retail-Raw-Spread-ECN (1.2x Spread, hoehere Floors, 0.35 bps Komm., 4% H1-Range-Slippage, T+2/T+1-Swap, 40 bps/J. Leg-Swap-Spread + +-20% Asymmetrie)",
            spread_multiplier=1.20,
            pair_half_spread_floor_bps={
                "EUR": 0.25, "JPY": 0.28, "GBP": 0.40, "AUD": 0.40, "CAD": 0.40, "CHF": 0.45, "NZD": 0.55,
            },
            commission_per_side=0.000035,
            intrabar_range_slippage_frac=0.04,
            apply_xccy_basis=True,
            broker_swap_spread_bps_pa=40.0,   # 40 bps/J. je Leg = 80 bps/J. je Paar
            pos_carry_haircut_frac=0.20,
            neg_carry_surcharge_frac=0.20,
        ),
        BrokerCostScenario(
            name="C3_RETAIL_CFD_ALL_IN",
            description="Spread-Only Retail-CFD-Broker (0 Komm., breite All-in-Spreads ab 1.1..2.1 Pips Vollspread, 5% H1-Range-Slippage, 65 bps/J. Leg-Swap-Spread + +-25% Asymmetrie)",
            spread_multiplier=1.50,
            spread_addon_bps=0.35,
            pair_half_spread_floor_bps={
                "EUR": 0.55, "JPY": 0.60, "GBP": 0.80, "AUD": 0.80, "CAD": 0.80, "CHF": 0.85, "NZD": 1.05,
            },
            commission_per_side=0.0,
            intrabar_range_slippage_frac=0.05,
            apply_xccy_basis=True,
            broker_swap_spread_bps_pa=65.0,   # 65 bps/J. je Leg = 130 bps/J. je Paar
            pos_carry_haircut_frac=0.25,
            neg_carry_surcharge_frac=0.25,
        ),
        BrokerCostScenario(
            name="C4_11NY_DELAY_AND_OPTION_CUT_STRESS",
            description="Ausfuehrungs-Stresstest: C2-Retail-ECN-Gebuehren/Swaps + 1h verzoegerte Fill-Ausfuehrung um 11:00 NY + 6% H1-Range-Slippage (Option-Cut/ISM-Whipsaw)",
            use_delayed_11ny_fill=True,
            spread_multiplier=1.25,
            pair_half_spread_floor_bps={
                "EUR": 0.25, "JPY": 0.28, "GBP": 0.40, "AUD": 0.40, "CAD": 0.40, "CHF": 0.45, "NZD": 0.55,
            },
            commission_per_side=0.000035,
            intrabar_range_slippage_frac=0.06,
            apply_xccy_basis=True,
            broker_swap_spread_bps_pa=40.0,
            pos_carry_haircut_frac=0.20,
            neg_carry_surcharge_frac=0.20,
        ),
    )
