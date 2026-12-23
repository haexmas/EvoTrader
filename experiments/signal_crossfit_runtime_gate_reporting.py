from __future__ import annotations

import math
from typing import Any

import numpy as np

from experiments.signal_decay_abstention import _mean_t_interval


def _student_t_p_two_sided(values: list[float]) -> float:
    sample = np.asarray(values, dtype=np.float64)
    sd = float(np.std(sample, ddof=1))
    if sd <= 1e-15:
        return 1.0 if abs(float(np.mean(sample))) <= 1e-15 else 0.0
    t_value = float(np.mean(sample)) / (sd / math.sqrt(len(sample)))
    degrees_freedom = len(sample) - 1
    x = degrees_freedom / (degrees_freedom + t_value * t_value)
    return _regularized_beta(x, degrees_freedom / 2.0, 0.5)


def _beta_fraction(a: float, b: float, x: float) -> float:
    max_iterations = 200
    epsilon = 3.0e-14
    tiny = 1.0e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    d = 1.0 / (tiny if abs(d) < tiny else d)
    h = d
    for iteration in range(1, max_iterations + 1):
        m2 = 2 * iteration
        aa = iteration * (b - iteration) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = tiny if abs(d) < tiny else d
        c = 1.0 + aa / c
        c = tiny if abs(c) < tiny else c
        d = 1.0 / d
        h *= d * c
        aa = -(a + iteration) * (qab + iteration) * x / (
            (a + m2) * (qap + m2)
        )
        d = 1.0 + aa * d
        d = tiny if abs(d) < tiny else d
        c = 1.0 + aa / c
        c = tiny if abs(c) < tiny else c
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < epsilon:
            break
    return h


def _regularized_beta(x: float, a: float, b: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    factor = math.exp(
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log1p(-x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return factor * _beta_fraction(a, b, x) / a
    return 1.0 - factor * _beta_fraction(b, a, 1.0 - x) / b


def _median_iqr(values: list[float]) -> tuple[float, list[float]]:
    q1, median, q3 = np.percentile(values, [25.0, 50.0, 75.0])
    return float(median), [float(q1), float(q3)]


def _paired_cell_delta(
    left: dict[str, Any], right: dict[str, Any], metric: str
) -> tuple[float, list[float]]:
    deltas = [
        float(a[metric]) - float(b[metric])
        for a, b in zip(left["clusters"], right["clusters"], strict=True)
    ]
    return float(np.mean(deltas)), _mean_t_interval(deltas)


def _zero_verdict(interval: list[float]) -> str:
    return "includes zero" if interval[0] <= 0.0 <= interval[1] else "excludes zero"


def _holm_verdict(item: dict[str, Any]) -> str:
    return "passes" if item["holm_t_p"] < 0.05 else "does not pass"


def _holm_adjust(items: list[dict[str, Any]]) -> None:
    order = sorted(range(len(items)), key=lambda index: items[index]["raw_t_p"])
    running_max = 0.0
    for rank, index in enumerate(order):
        adjusted = min(1.0, (len(items) - rank) * items[index]["raw_t_p"])
        running_max = max(running_max, adjusted)
        items[index]["holm_t_p"] = running_max


def render_report(result: dict[str, Any]) -> str:
    protocol = result["protocol"]
    lines = [
        "# Chronological Ridge calibration and runtime gate",
        "",
        "## Protocol",
        "",
        "This is a synthetic-only comparison of in-sample versus chronological OOF Ridge scores and a causal 96-observation runtime gate. Both Ridge arms optimize thresholds on the same 366-bar calibration tail and use the same 1.05 decoder. The in-sample Ridge is fit on all 920 training bars; the OOF Ridge is fit on the first 550 labels, followed by a two-decision-index purge before threshold calibration. The gate observes only completed outcomes through decision t-2; during its 96-observation warm-up it is open. It monitors the net returns of a continuously evaluated shadow policy so it can turn back on after a good window.",
        "",
        f"There are {protocol['clusters']} independent training clusters and {protocol['test_paths_per_cluster']} test paths per cluster. CMA-ES uses {protocol['generations']} generations × {protocol['population']} candidates. Costs are C=1 and C=5. Four primary contrasts were fixed in the preregistration. Paired cluster-mean t intervals and t tests target mean net return; Holm correction covers those four tests. Sign tests are secondary and target direction/median, not the same estimand.",
        "",
        "## Results",
        "",
        "| Condition | C | Fit | Gate | Mean net | Mean turnover | Gate on fraction |",
        "|---|---:|---|---|---:|---:|---:|",
    ]
    for cell in result["cells"]:
        lines.append(
            f'| {cell["condition"]} | {cell["cost_multiplier"]:g} | {cell["fit_mode"]} | '
            f'{cell["gate_mode"]} | {cell["mean_net"]:.4%} | '
            f'{cell["mean_turnover"]:.1f} | {cell["mean_gate_on_fraction"]:.1%} |'
        )
    lines.extend(
        [
            "",
            "## Primary paired contrasts",
            "",
            "| Contrast | Mean delta | 95% t interval | Median delta | IQR | Paired t p | Holm p | Sign p | Positive clusters |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for item in result["primary_contrasts"]:
        low, high = item["t_ci95"]
        q1, q3 = item["iqr_paired_delta"]
        lines.append(
            f'| {item["name"]} | {item["mean_paired_delta"]:.4%} | '
            f'[{low:.4%}, {high:.4%}] | {item["median_paired_delta"]:.4%} | '
            f'[{q1:.4%}, {q3:.4%}] | {item["raw_t_p"]:.4g} | '
            f'{item["holm_t_p"]:.4g} | {item["sign_test_p"]:.4g} | '
            f'{item["positive_clusters"]}/{protocol["clusters"]} |'
        )
    lookup = {
        (cell["condition"], cell["cost_multiplier"], cell["fit_mode"], cell["gate_mode"]): cell
        for cell in result["cells"]
    }
    primary = {item["name"]: item for item in result["primary_contrasts"]}
    null_is = lookup[("null", 1.0, "in_sample", "off")]
    null_oof = lookup[("null", 1.0, "chronological_oof", "off")]
    null_gate = lookup[("null", 1.0, "chronological_oof", "rolling_shadow_net_96")]
    collapse_off = lookup[("collapse", 1.0, "chronological_oof", "off")]
    collapse_gate = lookup[("collapse", 1.0, "chronological_oof", "rolling_shadow_net_96")]
    collapse_cost_off = lookup[("collapse", 5.0, "chronological_oof", "off")]
    collapse_cost_gate = lookup[("collapse", 5.0, "chronological_oof", "rolling_shadow_net_96")]
    stationary_off = lookup[("stationary", 1.0, "chronological_oof", "off")]
    stationary_gate = lookup[("stationary", 1.0, "chronological_oof", "rolling_shadow_net_96")]
    null_fit = primary["null_oof_minus_in_sample_C1_gate_off"]
    stationary_fit = primary["stationary_oof_minus_in_sample_C1_gate_off"]
    null_test = primary["null_gate_on_minus_off_C1_oof"]
    collapse_test = primary["collapse_gate_on_minus_off_C1_oof"]
    turnover_delta, turnover_ci = _paired_cell_delta(null_oof, null_is, "mean_turnover")
    retention_delta, retention_ci = _paired_cell_delta(
        stationary_gate, stationary_off, "mean_net"
    )
    gated_sign = "negative" if collapse_gate["mean_net"] < 0.0 else "non-negative"
    lines.extend(
        [
            "",
            "## Readout",
            "",
            f'- For null at C=1 with the gate off, chronological OOF changes net return by {null_fit["mean_paired_delta"]:.2%} versus the in-sample fit (Holm p={null_fit["holm_t_p"]:.4g}); mean turnover changes from {null_is["mean_turnover"]:.1f} to {null_oof["mean_turnover"]:.1f}. The paired turnover delta is {turnover_delta:.1f} with a descriptive 95% t interval of [{turnover_ci[0]:.1f}, {turnover_ci[1]:.1f}], which {_zero_verdict(turnover_ci)}.',
            f'- For stationary at C=1 with the gate off, chronological OOF changes net return by {stationary_fit["mean_paired_delta"]:.2%} versus the in-sample fit; this primary contrast {_holm_verdict(stationary_fit)} the four-test Holm correction (Holm p={stationary_fit["holm_t_p"]:.4g}).',
            f'- For collapse at C=1 with OOF calibration, enabling the runtime gate changes mean net return from {collapse_off["mean_net"]:.2%} to {collapse_gate["mean_net"]:.2%} and turnover from {collapse_off["mean_turnover"]:.1f} to {collapse_gate["mean_turnover"]:.1f}; the paired mean delta is {collapse_test["mean_paired_delta"]:.2%}. This primary contrast {_holm_verdict(collapse_test)} the four-test Holm correction (Holm p={collapse_test["holm_t_p"]:.4g}). The gated mean net return is {gated_sign}.',
            f'- For null at C=1, the gate changes mean net return from {null_oof["mean_net"]:.2%} to {null_gate["mean_net"]:.2%} and turnover from {null_oof["mean_turnover"]:.1f} to {null_gate["mean_turnover"]:.1f}; this primary contrast {_holm_verdict(null_test)} the four-test Holm correction (Holm p={null_test["holm_t_p"]:.4g}).',
            f'- Signal retention: for stationary at C=1 with OOF calibration, the gate changes mean net return from {stationary_off["mean_net"]:.2%} to {stationary_gate["mean_net"]:.2%}. The paired mean delta is {retention_delta:.2%} with an unadjusted 95% t interval of [{retention_ci[0]:.2%}, {retention_ci[1]:.2%}], which {_zero_verdict(retention_ci)}. This comparison is secondary, but it measures what the gate {"costs" if retention_delta < 0.0 else "adds"} when the signal persists and must be weighed against the collapse result.',
            f'- At C=5 in collapse, the OOF gate changes mean net return from {collapse_cost_off["mean_net"]:.2%} to {collapse_cost_gate["mean_net"]:.2%}, with turnover {collapse_cost_off["mean_turnover"]:.1f} to {collapse_cost_gate["mean_turnover"]:.1f}. This cost-stress result is descriptive.',
            "",
            "## Scope limits",
            "",
            "The in-sample arm deliberately overlaps Ridge fitting and threshold selection. The OOF arm uses a smaller Ridge fit, so any difference includes the cost of less Ridge training data. The runtime gate uses a shadow policy and constant synthetic spread-plus-commission costs. This experiment does not call production `fx_costs.py` or `backtest.py`, model session-dependent spreads/slippage, or estimate historical FX performance.",
            "",
        ]
    )
    return "\n".join(lines)
