from __future__ import annotations

from typing import Protocol
import numpy as np


class AskTellOptimizer(Protocol):
    """Einheitliches Ask-Tell-Interface fuer evolutionaere Blackbox-Optimierer."""

    @property
    def center(self) -> np.ndarray:
        ...

    @property
    def sigma(self) -> float:
        ...

    @property
    def mode_label(self) -> str:
        ...

    def ask(self) -> np.ndarray:
        ...

    def tell(self, solutions: np.ndarray, fitness: np.ndarray) -> None:
        ...
