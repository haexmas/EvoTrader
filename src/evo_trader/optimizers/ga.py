from __future__ import annotations

import numpy as np


class GeneticAlgorithmOptimizer:
    """Elitistischer Genetischer Algorithmus hinter demselben Ask-Tell-Interface."""

    def __init__(
        self,
        param_scales: np.ndarray,
        pop_size: int = 100,
        n_generations: int = 50,
        sigma_init: float = 0.12,
        sigma_final: float = 0.025,
        elite_frac: float = 0.08,
        parent_frac: float = 0.25,
        crossover_prob: float = 0.35,
        seed: int = 42,
    ) -> None:
        self.rng = np.random.default_rng(seed)
        self.dim = len(param_scales)
        self.pop_size = int(pop_size)
        self.n_generations = max(1, int(n_generations))
        self.sigma_init = float(sigma_init)
        self.sigma_final = float(sigma_final)
        self.elite_frac = float(elite_frac)
        self.parent_frac = float(parent_frac)
        self.crossover_prob = float(crossover_prob)
        self.gen = 0

        self._pop = self.rng.normal(0.0, 1.0, size=(self.pop_size, self.dim)) * param_scales
        self._center = self._pop[0].copy()
        self._sigma = self.sigma_init

    @property
    def center(self) -> np.ndarray:
        return self._center

    @property
    def sigma(self) -> float:
        return self._sigma

    @property
    def mode_label(self) -> str:
        return "GA"

    def ask(self) -> np.ndarray:
        return self._pop.copy()

    def tell(self, solutions: np.ndarray, fitness: np.ndarray) -> None:
        order = np.argsort(fitness)[::-1]
        self._center = solutions[order[0]].copy()

        self.gen += 1
        progress = min(1.0, self.gen / max(1, self.n_generations - 1))
        self._sigma = self.sigma_init * ((self.sigma_final / self.sigma_init) ** progress)

        n_elite = max(2, int(round(self.elite_frac * self.pop_size)))
        n_parents = max(n_elite + 2, int(round(self.parent_frac * self.pop_size)))
        elites = solutions[order[:n_elite]]
        parents = solutions[order[:n_parents]]
        parent_fit = fitness[order[:n_parents]]

        next_pop = np.empty_like(solutions)
        next_pop[:n_elite] = elites

        for idx in range(n_elite, self.pop_size):
            c_a = self.rng.integers(0, n_parents, size=3)
            p1 = parents[c_a[np.argmax(parent_fit[c_a])]].copy()

            if self.rng.random() < self.crossover_prob:
                c_b = self.rng.integers(0, n_parents, size=3)
                p2 = parents[c_b[np.argmax(parent_fit[c_b])]]
                mask = self.rng.random(self.dim) < 0.5
                child = np.where(mask, p1, p2)
            else:
                child = p1

            u = self.rng.random()
            if u < 0.70:
                child += self.rng.normal(0.0, self._sigma, size=self.dim)
            elif u < 0.90:
                child += self.rng.normal(0.0, 0.35 * self._sigma, size=self.dim)
            else:
                sparse = self.rng.random(self.dim) < 0.20
                child += sparse * self.rng.normal(0.0, 2.0 * self._sigma, size=self.dim)

            next_pop[idx] = child

        self._pop = next_pop
