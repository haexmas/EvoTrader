"""Summarize the frozen capacity and transfer comparison."""

import numpy as np
import pandas as pd
from universe import root

raw = root / "raw"


def build():
    scores = pd.read_csv(raw / "scores.csv")
    ensemble = scores[scores.checkpoint.eq("ensemble")].copy()
    ensemble["return_pct"] = 100 * np.expm1(ensemble.net)
    ensemble["annual_pct"] = 100 * np.expm1(ensemble.net / 1.0)
    test = ensemble[ensemble.year.ge(2020)]
    summary = test.groupby(
        ["mode", "pair", "tf", "hidden", "parameters"], as_index=False
    ).agg(
        years=("year", "nunique"),
        total_log_return=("net", "sum"),
        positive_years=("net", lambda x: int((x > 0).sum())),
        total_trades=("trades", "sum"),
        median_annual_bar_dd=("dd", "median"),
        total_fees=("fee", "sum"),
        positive_delay_years=("delay", lambda x: int((x > 0).sum())),
        positive_1_5x_years=("net_1_5x", lambda x: int((x > 0).sum())),
        positive_2x_years=("net_2x", lambda x: int((x > 0).sum())),
        positive_delay_1_5x_years=("delay_1_5x", lambda x: int((x > 0).sum())),
        positive_delay_2x_years=("delay_2x", lambda x: int((x > 0).sum())),
    )
    summary["annual_pct"] = 100 * np.expm1(summary.total_log_return / summary.years)
    summary["total_pct"] = 100 * np.expm1(summary.total_log_return)
    summary["median_annual_bar_dd_pct"] = 100 * np.expm1(-summary.median_annual_bar_dd)
    summary.to_csv(raw / "capacity_summary.csv", index=False, float_format="%.8f")

    pivot = summary.pivot_table(
        index=["pair", "tf", "hidden"], columns="mode", values="annual_pct"
    ).reset_index()
    pivot["shared_minus_single_pp"] = pivot.shared - pivot.single
    paired = (
        pivot.groupby(["tf", "hidden"])
        .shared_minus_single_pp.agg(["count", "mean", "median", "min", "max"])
        .reset_index()
    )
    paired.to_csv(raw / "shared_vs_single.csv", index=False, float_format="%.8f")

    with (root / "capacity_report.md").open("w") as f:
        f.write("# Kerzenmodellgröße und Mehrpaartraining\n\n")
        f.write(
            "Die vorab festgelegten Modelle verwenden 128 Kerzen. Die Tabelle vergleicht den Ensemble-Checkpoint, dessen Mitglieder auf 2018-Validierung gewählt wurden. Die Jahre 2020–2024 bilden den Bestätigungszeitraum dieses Vergleichs. Diese Jahre waren bereits in früheren Kerzenstudien betrachtet worden. Kostenstress bei 1,5x und 2x sowie eine um eine Kerze verspätete Ausführung werden getrennt und kombiniert ausgewiesen.\n\n"
        )
        f.write("## Zusammenfassung nach Architektur und Trainingsart\n\n")
        cols = ["mode", "tf", "hidden", "parameters"]
        overview = summary.groupby(cols, as_index=False).agg(
            model_market_cells=("pair", "size"),
            median_annual_pct=("annual_pct", "median"),
            mean_annual_pct=("annual_pct", "mean"),
            positive_year_cells=("positive_years", "sum"),
            trades=("total_trades", "sum"),
        )
        f.write(overview.to_markdown(index=False, floatfmt=".2f"))
        f.write("\n\n## Mehrpaar minus Einzelpaar\n\n")
        f.write(
            "Differenz der geometrischen Fünfjahresrendite pro Zielpaar in Prozentpunkten. Positive Werte begünstigen den gemeinsamen Gewichtssatz.\n\n"
        )
        f.write(paired.to_markdown(index=False, floatfmt=".2f"))
        f.write(
            "\n\nVollständige Modelle und Jahre stehen in [capacity_summary.csv](raw/capacity_summary.csv). Alle Einzelmodelle samt Jahreswerten stehen in [scores.csv](raw/scores.csv).\n"
        )
    print(summary.groupby(["mode", "tf", "hidden"]).annual_pct.median())
    print("mean paired difference", pivot.shared_minus_single_pp.mean())


if __name__ == "__main__":
    build()
