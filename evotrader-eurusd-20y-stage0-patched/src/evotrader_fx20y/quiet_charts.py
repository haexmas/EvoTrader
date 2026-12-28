"""Small multiples of all selected events in chronological order."""

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure


def event_pages(
    bars: pd.DataFrame, events: pd.DataFrame, length: int, horizon: int, path: Path
) -> None:
    colors = {
        "up": "#007965",
        "down": "#ae3447",
        "reverted": "#b46600",
        "none": "#546377",
    }
    labels = {
        "up": "Anstieg",
        "down": "Rückgang",
        "reverted": "Rückkehr",
        "none": "ohne Treffer",
    }
    fig = Figure(figsize=(11.69, 8.27))
    fig.subplots_adjust(
        left=0.04, right=0.96, top=0.86, bottom=0.06, wspace=0.2, hspace=0.6
    )
    fig.text(
        0.04,
        0.94,
        f"EUR/USD   /   {path.stem.split('_')[0]}     ·     {length} Kerzen Ruhefenster     /     {horizon} Kerzen danach",
        size=17,
    )
    fig.text(
        0.04,
        0.90,
        "Schlusskurse relativ zum Entscheidungszeitpunkt (vertikal)   ·   Gestrichelt ± Bewegungsschwelle   ·   Einzelne Skalen   ·   UTC",
        size=10,
    )
    axes = fig.subplots(5, 4).flatten()
    with PdfPages(path) as pdf:
        for start in range(0, max(1, len(events)), 20):
            page = events.iloc[start : start + 20]
            for j, ax in enumerate(axes):
                ax.clear()
                ax.set_axis_off()
                if j >= len(page):
                    continue
                row = page.iloc[j]
                i = int(row.bar)
                y = (
                    bars.C.iloc[i - length + 1 : i + horizon + 1].to_numpy()
                    / bars.C.iloc[i]
                    - 1
                ) * 1e4
                x = np.arange(1 - length, horizon + 1)
                ax.axvline(0, color="#b7c3d2", lw=0.8)
                for sign in (-1, 1):
                    ax.axhline(sign * row.barrier_bp, color="#a4b2c2", ls="--", lw=0.7)
                ax.plot(x[:length], y[:length], color="#182e50")
                ax.plot(x[length - 1 :], y[length - 1 :], color=colors[row.outcome])
                ax.set_title(
                    f"{page.index[j]:%d.%m.%y %Hh}   {labels[row.outcome]}   {row.end_bp:+.1f} bp",
                    fontsize=8,
                    color=colors[row.outcome],
                )
            pdf.savefig(fig)
