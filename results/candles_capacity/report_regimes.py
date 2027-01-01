"""Summarize annual-window results without ranking a post-hoc winner."""

import numpy as np
import pandas as pd
from universe import root

raw = root / "raw"


def build():
    scores = pd.read_csv(raw / "regime_scores.csv")
    scores["annual_pct"] = 100 * np.expm1(scores.net)
    scores["return_1_5x_pct"] = 100 * np.expm1(scores.net_1_5x)
    scores["return_2x_pct"] = 100 * np.expm1(scores.net_2x)
    scores["delay_pct"] = 100 * np.expm1(scores.delay)
    scores["delay_1_5x_pct"] = 100 * np.expm1(scores.delay_1_5x)
    scores["delay_2x_pct"] = 100 * np.expm1(scores.delay_2x)
    scores["variant"] = np.where(
        scores.window.eq("static_2014_2017"), "static", "rolling"
    )

    summary = scores.groupby("window", as_index=False).agg(
        market_years=("pair", "size"),
        median_return_pct=("annual_pct", "median"),
        mean_return_pct=("annual_pct", "mean"),
        worst_return_pct=("annual_pct", "min"),
        positive_years=("annual_pct", lambda x: int((x > 0).sum())),
        positive_1_5x=("return_1_5x_pct", lambda x: int((x > 0).sum())),
        positive_2x=("return_2x_pct", lambda x: int((x > 0).sum())),
        positive_delay=("delay_pct", lambda x: int((x > 0).sum())),
        positive_delay_1_5x=("delay_1_5x_pct", lambda x: int((x > 0).sum())),
        positive_delay_2x=("delay_2x_pct", lambda x: int((x > 0).sum())),
        median_drawdown_log=("dd", "median"),
        total_trades=("trades", "sum"),
    )
    baseline = scores[scores.variant.eq("static")][
        ["pair", "year", "annual_pct", "return_1_5x_pct", "return_2x_pct"]
    ].rename(
        columns={
            "annual_pct": "static_pct",
            "return_1_5x_pct": "static_1_5x_pct",
            "return_2x_pct": "static_2x_pct",
        }
    )
    rolling = scores[scores.variant.eq("rolling")].merge(
        baseline, on=["pair", "year"], validate="many_to_one"
    )
    rolling["delta_vs_static_pp"] = rolling.annual_pct - rolling.static_pct
    paired = rolling.groupby("window", as_index=False).agg(
        market_years=("pair", "size"),
        mean_delta_pp=("delta_vs_static_pp", "mean"),
        median_delta_pp=("delta_vs_static_pp", "median"),
        positive_deltas=("delta_vs_static_pp", lambda x: int((x > 0).sum())),
        worst_delta_pp=("delta_vs_static_pp", "min"),
        best_delta_pp=("delta_vs_static_pp", "max"),
    )
    summary.to_csv(raw / "regime_window_summary.csv", index=False, float_format="%.8f")
    paired.to_csv(raw / "regime_window_vs_static.csv", index=False, float_format="%.8f")

    report = root / "regime_windows_report.md"
    with report.open("w") as f:
        f.write("# Jährliche Neuanpassung und Trainingshistorie\n\n")
        f.write(
            "Der H1-Vergleich umfasst fünf FX-Paare und die Kalenderjahre 2019–2024. Jede Jahresvariante wurde vor ihrem Testjahr trainiert und mit dem Vorjahr validiert. `static_all_2010_2017` bezeichnet die einmal auf der vollständigen verfügbaren Historie trainierten Gewichte, die danach unverändert bleiben. Die Jahre wurden in früherer EvoTrader-Forschung bereits betrachtet und sind kein unberührter Projekt-Holdout.\n\n"
        )
        f.write("## Gesamtergebnisse\n\n")
        f.write(summary.to_markdown(index=False, floatfmt=".2f"))
        f.write("\n\n## Paarweise Differenz zur statischen Referenz\n\n")
        f.write(
            "Geometrische Einjahresrendite minus statische Referenz in Prozentpunkten, für dieselbe Kombination aus Paar und Kalenderjahr.\n\n"
        )
        f.write(paired.to_markdown(index=False, floatfmt=".2f"))
        f.write(
            "\n\nAlle Einzelwerte stehen in [regime_scores.csv](raw/regime_scores.csv). Die Tabellen enthalten keine Auswahl eines späteren Gewinners; die Datenhistorie ist retrospektiv.\n"
        )
    print(summary.to_string(index=False))
    print(paired.to_string(index=False))


if __name__ == "__main__":
    build()
