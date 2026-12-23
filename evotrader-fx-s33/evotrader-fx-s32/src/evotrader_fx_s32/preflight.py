from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from evotrader_fx_s32.panel_builder import (
    Daily10NYPanel,
    HOLDOUT_CUTOFF_EXCLUSIVE_UTC,
    build_daily_10ny_panel,
)
from evotrader_fx_s32.simulator import evaluate_weight_path, generate_seed_weights


def run_s32_preflight(
    dukascopy_dir: Path,
    bis_rates: dict[str, pd.DataFrame],
    cftc_tff: dict[str, pd.DataFrame],
    baseline_panel: Daily10NYPanel,
    include_nzd: bool = True,
) -> dict[str, object]:
    """
    Fuehrt vier harte Integritaets- und Kausalitaetspruefungen vor dem Walk-Forward aus:
    1. Holdout-Sperre (< 2025-07-01) fuer Preise, BIS-Zinsen und CFTC-TFF.
    2. Gemeinsamer Preis- + BIS-Zins- + TFF-Zukunftsschock: Ein massiver Schock in der zweiten
       Stichprobenhaelfte darf keinen einzigen Feature- oder Stress-Gate-Wert davor veraendern.
    3. Dollar-Neutralitaets- & Exposure-Invariante (`|sum_c w_c| < 1e-12`, `sum_c |w_c| <= 1.0`).
    4. Kostenfrei-Identitaet (`cost_mult = 0.0` => Netto == Brutto `< 1e-12`).
    """
    max_panel_date = pd.Timestamp(baseline_panel.dates[-1])
    if max_panel_date >= pd.Timestamp("2025-07-01"):
        raise RuntimeError(f"Holdout-Verletzung im Tagespanel: {max_panel_date}")

    for ccy, rdf in bis_rates.items():
        if rdf["observation_date"].max() >= pd.Timestamp("2025-07-01") or rdf["available_date"].max() >= pd.Timestamp("2025-07-01"):
            raise RuntimeError(f"Holdout-Verletzung in BIS-Zinsen ({ccy})")
    for ccy, tdf in cftc_tff.items():
        if tdf["report_date"].max() >= pd.Timestamp("2025-07-01") or tdf["available_date"].max() >= pd.Timestamp("2025-07-01"):
            raise RuntimeError(f"Holdout-Verletzung in CFTC-TFF ({ccy})")

    # 2. Kombinierter Preis- + Zins- + TFF-Schocktest in der Stichprobenmitte
    mid = len(baseline_panel.dates) // 2
    shock_ts_utc = pd.to_datetime(int(baseline_panel.exec_ts_utc[mid]), unit="s", utc=True)

    shocked_panel = build_daily_10ny_panel(
        dukascopy_dir=dukascopy_dir,
        bis_rates=bis_rates,
        cftc_tff=cftc_tff,
        start_date=str(baseline_panel.dates[0]),
        cutoff_utc=HOLDOUT_CUTOFF_EXCLUSIVE_UTC,
        include_nzd=include_nzd,
        shock_after_utc=shock_ts_utc,
        registered_s32_conventions=baseline_panel.registered_s32_conventions,
    )

    # Alle Entscheidungszeilen bis einschliesslich `mid` (10:00 NY vor dem Schock auf `exec_open[mid]`)
    # nutzen ausschliesslich Kerzen `< shock_ts_utc` und Makrodaten `<= decision_date[mid]`!
    changed_feats = int(
        np.count_nonzero(
            ~np.isclose(
                baseline_panel.features[: mid + 1],
                shocked_panel.features[: mid + 1],
                rtol=0.0,
                atol=0.0,
                equal_nan=True,
            )
        )
    )
    changed_stress = int(
        np.count_nonzero(
            ~np.isclose(
                baseline_panel.stress_gate[: mid + 1],
                shocked_panel.stress_gate[: mid + 1],
                rtol=0.0,
                atol=0.0,
                equal_nan=True,
            )
        )
    )
    changed_valid = int(
        np.count_nonzero(baseline_panel.valid_mask[: mid + 1] != shocked_panel.valid_mask[: mid + 1])
    )
    if changed_feats != 0 or changed_stress != 0 or changed_valid != 0:
        raise RuntimeError(
            f"Kausalitaets-Schocktest fehlgeschlagen: changed_feats={changed_feats}, "
            f"changed_stress={changed_stress}, changed_valid={changed_valid}"
        )

    # 3. Dollar-Neutralitaets-, Exposure- & Kostenfrei-Check
    rng = np.random.default_rng(32026)
    test_genome = rng.normal(0.0, 0.5, size=14)
    test_genome[11] = -1.2  # aktive Schwelle erzwingen
    s0 = max(65, len(baseline_panel.dates) // 4)
    s1 = min(len(baseline_panel.dates), s0 + 250)

    w_path = generate_seed_weights(
        baseline_panel.features, baseline_panel.stress_gate, baseline_panel.valid_mask, test_genome, s0, s1
    )
    max_abs_net_usd = float(np.max(np.abs(np.sum(w_path, axis=1))))
    max_gross_exp = float(np.max(np.sum(np.abs(w_path), axis=1)))
    if max_abs_net_usd > 1e-12 or max_gross_exp > 1.0 + 1e-12:
        raise RuntimeError(
            f"Portfolio-Invariante verletzt: max_net_usd={max_abs_net_usd}, max_gross_exp={max_gross_exp}"
        )

    net0, gross0, _, _, cost0, _, _, _, _ = evaluate_weight_path(
        w_path,
        baseline_panel.spot_simple_ret,
        baseline_panel.carry_simple_ret,
        baseline_panel.half_spread_rel,
        baseline_panel.delta_days,
        s0,
        s1,
        cost_mult=0.0,
        annual_carry_haircut=0.0,
    )
    max_costless_err = float(np.max(np.abs(net0 - gross0))) if len(net0) else 0.0
    if max_costless_err > 1e-12 or float(np.max(np.abs(cost0))) > 1e-12:
        raise RuntimeError(f"Kostenfrei-Identitaet verletzt: err={max_costless_err}")

    return {
        "max_panel_date": str(baseline_panel.dates[-1]),
        "shock_ts_utc": shock_ts_utc.isoformat(),
        "checked_prefix_days": int(mid + 1),
        "changed_feature_values_before_or_at_shock": changed_feats,
        "changed_stress_values_before_or_at_shock": changed_stress,
        "changed_valid_values_before_or_at_shock": changed_valid,
        "max_abs_net_usd_exposure": max_abs_net_usd,
        "max_gross_exposure": max_gross_exp,
        "costless_max_abs_error": max_costless_err,
        "pass": True,
    }
