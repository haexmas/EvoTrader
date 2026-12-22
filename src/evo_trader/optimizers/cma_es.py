from __future__ import annotations

import math
import numpy as np


class CustomCMAES:
    """
    Abhaengigkeitsfreie CMA-ES-Implementierung (Maximierer) mit sep-CMA-ES
    und optionalem Hybrid-Uebergang auf volle Kovarianzmatrix.
    """

    def __init__(
        self,
        x0: np.ndarray,
        sigma0: float,
        pop_size: int,
        param_scales: np.ndarray | None = None,
        diagonal_gens: int = 30,
        seed: int = 42,
    ) -> None:
        self.rng = np.random.default_rng(seed)
        self._mean = np.array(x0, dtype=np.float64, copy=True)
        self.dim = len(self._mean)
        self._sigma = float(sigma0)
        self.pop_size = int(pop_size)
        self.mu = max(1, self.pop_size // 2)
        self.diagonal_gens = int(diagonal_gens)
        self.gen = 0

        raw_w = np.log(self.mu + 0.5) - np.log(np.arange(1, self.mu + 1, dtype=np.float64))
        self.weights = raw_w / np.sum(raw_w)
        self.mu_eff = float(1.0 / np.sum(self.weights ** 2))

        d = float(self.dim)
        self.c_sigma = (self.mu_eff + 2.0) / (d + self.mu_eff + 5.0)
        self.d_sigma = (
            1.0
            + 2.0 * max(0.0, math.sqrt((self.mu_eff - 1.0) / (d + 1.0)) - 1.0)
            + self.c_sigma
        )
        self.chi_d = math.sqrt(d) * (1.0 - 1.0 / (4.0 * d) + 1.0 / (21.0 * d * d))

        self.c_c = (4.0 + self.mu_eff / d) / (d + 4.0 + 2.0 * self.mu_eff / d)
        self.c1_full = 2.0 / ((d + 1.3) ** 2 + self.mu_eff)
        self.cmu_full = min(
            1.0 - self.c1_full,
            2.0 * (self.mu_eff - 2.0 + 1.0 / self.mu_eff) / ((d + 2.0) ** 2 + self.mu_eff),
        )

        sep_factor = (d + 2.0) / 3.0
        self.c1_sep = min(1.0, self.c1_full * sep_factor)
        self.cmu_sep = min(1.0 - self.c1_sep, self.cmu_full * sep_factor)

        self.p_sigma = np.zeros(self.dim, dtype=np.float64)
        self.p_c = np.zeros(self.dim, dtype=np.float64)

        scales = (
            np.ones(self.dim, dtype=np.float64)
            if param_scales is None
            else np.asarray(param_scales, dtype=np.float64)
        )
        self.diag_c = scales ** 2
        self.d_vec = scales.copy()
        self.B: np.ndarray | None = None
        self.C: np.ndarray | None = None

        self.eigen_interval = max(1, int(1.0 / (10.0 * (self.c1_full + self.cmu_full) * d)))
        self._last_eigen_gen = 0

        if self.diagonal_gens == 0:
            self._activate_full_covariance()

        self._last_z: np.ndarray | None = None
        self._last_y: np.ndarray | None = None

    @property
    def center(self) -> np.ndarray:
        return self._mean

    @property
    def sigma(self) -> float:
        return self._sigma

    @property
    def mode_label(self) -> str:
        return "DIAG" if self.C is None else "FULL"

    def _should_stay_diagonal(self) -> bool:
        return self.diagonal_gens < 0 or self.gen < self.diagonal_gens

    def _activate_full_covariance(self) -> None:
        if self.C is None:
            self.C = np.diag(self.diag_c)
            self.B = np.eye(self.dim, dtype=np.float64)
            self.d_vec = np.sqrt(np.maximum(self.diag_c, 1e-16))
            self._last_eigen_gen = self.gen

    def ask(self) -> np.ndarray:
        z = self.rng.standard_normal((self.pop_size, self.dim))
        if self.C is None:
            y = z * self.d_vec
        else:
            y = (z * self.d_vec) @ self.B.T
        self._last_z = z
        self._last_y = y
        return self._mean + self._sigma * y

    def tell(self, solutions: np.ndarray, fitness: np.ndarray) -> None:
        if self._last_z is None or self._last_y is None:
            raise RuntimeError("ask() muss vor tell() aufgerufen werden.")
        if solutions.shape != (self.pop_size, self.dim) or len(fitness) != self.pop_size:
            raise ValueError("Dimensionen von solutions/fitness passen nicht zu pop_size.")

        self.gen += 1
        order = np.argsort(fitness)[::-1]
        top_idx = order[: self.mu]

        z_top = self._last_z[top_idx]
        y_top = self._last_y[top_idx]

        z_w = self.weights @ z_top
        y_w = self.weights @ y_top

        self._mean = self._mean + self._sigma * y_w

        c_inv_sqrt_yw = z_w if self.C is None else (self.B @ z_w)
        self.p_sigma = (
            (1.0 - self.c_sigma) * self.p_sigma
            + math.sqrt(self.c_sigma * (2.0 - self.c_sigma) * self.mu_eff) * c_inv_sqrt_yw
        )
        norm_ps = float(np.linalg.norm(self.p_sigma))

        ps_corr = norm_ps / math.sqrt(1.0 - (1.0 - self.c_sigma) ** (2 * self.gen))
        h_thresh = (1.4 + 2.0 / (self.dim + 1.0)) * self.chi_d
        h_sigma = 1.0 if ps_corr < h_thresh else 0.0
        delta_h = (1.0 - h_sigma) * self.c_c * (2.0 - self.c_c)

        self.p_c = (
            (1.0 - self.c_c) * self.p_c
            + h_sigma * math.sqrt(self.c_c * (2.0 - self.c_c) * self.mu_eff) * y_w
        )

        if self.C is None:
            old_factor = 1.0 + self.c1_sep * delta_h - self.c1_sep - self.cmu_sep
            rank_one_diag = self.p_c * self.p_c
            rank_mu_diag = self.weights @ (y_top * y_top)
            self.diag_c = (
                old_factor * self.diag_c
                + self.c1_sep * rank_one_diag
                + self.cmu_sep * rank_mu_diag
            )
            self.diag_c = np.clip(self.diag_c, 1e-16, 1e6)
            self.d_vec = np.sqrt(self.diag_c)
        else:
            old_factor = 1.0 + self.c1_full * delta_h - self.c1_full - self.cmu_full
            rank_one = np.outer(self.p_c, self.p_c)
            rank_mu = (y_top.T * self.weights) @ y_top
            self.C = old_factor * self.C + self.c1_full * rank_one + self.cmu_full * rank_mu

            if (self.gen - self._last_eigen_gen) >= self.eigen_interval:
                self.C = 0.5 * (self.C + self.C.T)
                eigvals, eigvecs = np.linalg.eigh(self.C)
                eigvals = np.clip(eigvals, 1e-16, 1e6)
                self.d_vec = np.sqrt(eigvals)
                self.B = eigvecs
                self._last_eigen_gen = self.gen

        self._sigma *= math.exp((self.c_sigma / self.d_sigma) * ((norm_ps / self.chi_d) - 1.0))
        flat_idx = min(self.pop_size - 1, int(0.7 * self.pop_size))
        if abs(fitness[order[0]] - fitness[order[flat_idx]]) < 1e-12:
            self._sigma *= math.exp(0.2 + self.c_sigma / self.d_sigma)
        self._sigma = float(np.clip(self._sigma, 1e-4, 5.0))

        if not self._should_stay_diagonal() and self.C is None:
            self._activate_full_covariance()

        self._last_z = None
        self._last_y = None


class PyCMAAdapter:
    """Adapter fuer das offizielle pycma-Paket (`pip install cma`)."""

    def __init__(
        self,
        x0: np.ndarray,
        sigma0: float,
        pop_size: int,
        param_scales: np.ndarray,
        diagonal_gens: int = 30,
        seed: int = 42,
    ) -> None:
        try:
            import cma
        except ImportError as exc:
            raise ImportError(
                "pycma ist nicht installiert (`pip install cma`). Nutze kind='cma_custom'."
            ) from exc

        cma_diag_opt: bool | int = True if diagonal_gens < 0 else int(diagonal_gens)
        opts = {
            "popsize": int(pop_size),
            "CMA_diagonal": cma_diag_opt,
            "CMA_stds": param_scales.tolist(),
            "seed": int(seed),
            "verb_disp": 0,
            "verb_log": 0,
        }
        self._diagonal_gens = diagonal_gens
        self._es = cma.CMAEvolutionStrategy(x0.tolist(), float(sigma0), opts)

    @property
    def center(self) -> np.ndarray:
        xfav = self._es.result.xfavorite
        return np.asarray(self._es.mean if xfav is None else xfav, dtype=np.float64)

    @property
    def sigma(self) -> float:
        return float(self._es.sigma)

    @property
    def mode_label(self) -> str:
        is_diag = self._diagonal_gens < 0 or self._es.countiter < self._diagonal_gens
        return "DIAG" if is_diag else "FULL"

    def ask(self) -> np.ndarray:
        return np.asarray(self._es.ask(), dtype=np.float64)

    def tell(self, solutions: np.ndarray, fitness: np.ndarray) -> None:
        self._es.tell(list(solutions), (-fitness).tolist())
