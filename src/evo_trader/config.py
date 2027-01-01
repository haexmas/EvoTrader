from __future__ import annotations

import ast
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    import tomllib  # Python 3.11+
except ImportError:
    try:
        import tomli as tomllib  # type: ignore[no-redef]
    except ImportError:
        tomllib = None  # type: ignore[assignment]


def _parse_simple_toml(text: str) -> dict[str, dict[str, Any]]:
    """Fallback-Parser fuer flache [section]-TOML-Dateien unter Python 3.10 ohne tomli."""
    result: dict[str, dict[str, Any]] = {}
    current: dict[str, Any] = {}
    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            sec = line[1:-1].strip()
            current = result.setdefault(sec, {})
            continue
        if "=" in line:
            key, val_str = (part.strip() for part in line.split("=", 1))
            low = val_str.lower()
            if low in ("true", "false"):
                current[key] = low == "true"
            else:
                current[key] = ast.literal_eval(val_str)
    return result


def load_toml_dict(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if tomllib is not None:
        with p.open("rb") as fh:
            return tomllib.load(fh)
    return _parse_simple_toml(p.read_text(encoding="utf-8"))


@dataclass
class DataConfig:
    path: str = ""
    extra_train_paths: list[str] = field(default_factory=list)
    extra_train_pip_sizes: list[float] = field(default_factory=list)  # Leer => pip_size; sonst ein Wert je Zusatzpaar
    synthetic_mode: str = "forex"  # "forex" (24/5 mit Sessions) oder "generic" (24/7)
    synthetic_bars: int = 18_000
    pip_size: float = 0.0001       # 0.0001 fuer EUR/USD, GBP/USD; 0.01 fuer USD/JPY
    point_size: float = 0.0        # Optional fuer MT5 <SPREAD> in Points (0.0 => pip_size / 10)
    server_timezone: str = "UTC"   # Zeitzone der Kerzenstempel: "UTC", IANA-Name oder "NY+7" (uebliche MT5-Serverzeit)
    seed: int = 42

    def extra_train_sources(self) -> list[tuple[str, float, float]]:
        """Pfad, Pip- und Point-Groesse je Zusatzpaar; das Verhaeltnis Point/Pip gilt fuer alle Paare."""
        pips = self.extra_train_pip_sizes or [self.pip_size] * len(self.extra_train_paths)
        if len(pips) != len(self.extra_train_paths):
            raise ValueError(
                "extra_train_pip_sizes muss genau einen Wert je Eintrag in extra_train_paths enthalten."
            )
        points_per_pip = self.point_size / self.pip_size
        return [(path, pip, pip * points_per_pip) for path, pip in zip(self.extra_train_paths, pips)]


@dataclass
class PolicyConfig:
    n_hidden: int = 12
    use_time_features: bool = True
    deadband: float = 0.06
    evolve_deadband: bool = True
    candle_lookback: int = 0  # 0 verwendet die bisherigen technischen Merkmale


@dataclass
class ExecutionConfig:
    fee_rate: float = 0.00007             # All-in-Kosten je Order, wenn kein Datensatz-Spread vorliegt
    commission_rate: float = 0.0           # Zusatzkommission je Order, wenn Datensatz-Spread vorliegt
    slippage_rate: float = 0.00003        # Basis-Slippage * (ATR_14 / ATR_100)
    use_dataset_spread: bool = True       # Nutzt echte Spread-Spalte falls im Datensatz vorhanden
    rollover_start_hour_utc: int = 21     # -1 deaktiviert Rollover-Spread-Multiplikator
    rollover_end_hour_utc: int = 23
    rollover_spread_mult: float = 2.5
    swap_hour_utc: int = 22               # -1 deaktiviert Overnight-Swap
    swap_long_daily: float = -0.00002
    swap_short_daily: float = -0.00001
    triple_swap_weekday: int = 2          # Mittwoch = 2 (Mo=0..So=6), -1 deaktiviert 3x-Swap
    flatten_friday_hour_utc: int = 20     # Freitags ab Stunde X glattstellen (-1 deaktiviert)


@dataclass
class FitnessConfig:
    alpha_out: float = 0.75
    kappa_dd: float = 0.60
    eps0: float = 0.005
    d_tol: float = 0.015
    lambda_dd: float = 25.0
    tau_free: float = 0.06
    lambda_l1: float = 0.25
    lambda_turn: float = 30.0
    n_min: int = 12
    lambda_min: float = 2.0
    lambda_w: float = 0.015


@dataclass
class OptimizerConfig:
    kind: str = "cma_custom"  # "cma_custom" | "cma_pycma" | "ga"
    pop_size: int = 80
    n_generations: int = 45
    sigma0: float = 0.50
    diagonal_gens: int = 30
    n_seeds: int = 3
    stagnation_gens: int = 18  # IPOP-Restart bei Stagnation (0 = deaktiviert)
    ipop_factor: float = 1.5


@dataclass
class WalkForwardConfig:
    warmup_bars: int = 120
    train_bars: int = 6_000
    val_bars: int = 1_500
    test_bars: int = 1_500
    step_bars: int = 1_500
    purge_bars: int = 120
    episode_len: int = 500
    episodes_per_gen: int = 12
    validation_anchor_eps: int = 20
    checkpoint_every: int = 5
    ensemble_size: int = 5
    min_ensemble_dist: float = 0.035


@dataclass
class ExperimentConfig:
    data: DataConfig = field(default_factory=DataConfig)
    policy: PolicyConfig = field(default_factory=PolicyConfig)
    execution: ExecutionConfig = field(default_factory=ExecutionConfig)
    fitness: FitnessConfig = field(default_factory=FitnessConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    walk_forward: WalkForwardConfig = field(default_factory=WalkForwardConfig)

    @classmethod
    def from_toml(cls, path: str | Path) -> ExperimentConfig:
        raw = load_toml_dict(path)
        return cls(
            data=DataConfig(**raw.get("data", {})),
            policy=PolicyConfig(**raw.get("policy", {})),
            execution=ExecutionConfig(**raw.get("execution", {})),
            fitness=FitnessConfig(**raw.get("fitness", {})),
            optimizer=OptimizerConfig(**raw.get("optimizer", {})),
            walk_forward=WalkForwardConfig(**raw.get("walk_forward", {})),
        )
