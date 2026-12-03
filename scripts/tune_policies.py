"""Grid search on validation split to select tuned policy settings.

Runs each policy with each grid setting on every validation application
and aggregate, records cost and violation rate, selects the setting on
the Pareto front that meets the violation budget at lowest cost.

Writes configs/tuned_policies.yaml.

Usage:
    uv run python scripts/tune_policies.py
"""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from joblib import Parallel, delayed

from cqscale.data.splits import SplitConfig
from cqscale.policies.cost_calibrated_reactive import CostCalibratedReactive
from cqscale.policies.cq_scale import CQScalePolicy
from cqscale.policies.fixed_quantile import FixedQuantilePolicy
from cqscale.policies.point_forecast import PointForecastPolicy
from cqscale.policies.reactive_hpa import ReactiveHPA
from cqscale.policies.reactive_thresholds import ReactiveThresholds
from cqscale.simulation.config import SimConfig
from cqscale.simulation.simulator import Simulator

PROCESSED_DIR = Path("data/processed")
TUNED_PATH = Path("configs/tuned_policies.yaml")
VIOLATION_BUDGET = 0.05

GRIDS: dict[str, list[dict]] = {
    "reactive_hpa": [
        {"target_utilisation": u} for u in [0.5, 0.6, 0.7, 0.8]
    ],
    "reactive_thresholds": [
        {"upper_threshold": u, "lower_threshold": lo}
        for u, lo in itertools.product([0.7, 0.8, 0.9], [0.2, 0.3, 0.4])
    ],
    "point_forecast": [
        {"buffer": b} for b in [0.1, 0.2, 0.3, 0.5]
    ],
    "fixed_quantile": [
        {"quantile_key": q} for q in ["q75", "q80", "q85", "q90", "q95"]
    ],
    "cq_scale": [
        {"tau": t, "gamma": g}
        for t, g in itertools.product(
            [0.5, 0.7, 0.8, 0.9, 0.95],
            [0.005, 0.01, 0.02],
        )
    ],
    "cost_calibrated_reactive": [
        {"tau_star": t} for t in [0.5, 0.7, 0.8, 0.9, 0.95]
    ],
}


def _make_policy(name: str, params: dict, mu: float):
    if name == "reactive_hpa":
        return ReactiveHPA(**params)
    elif name == "reactive_thresholds":
        return ReactiveThresholds(**params)
    elif name == "point_forecast":
        return PointForecastPolicy(mu=mu, **params)
    elif name == "fixed_quantile":
        return FixedQuantilePolicy(mu=mu, **params)
    elif name == "cq_scale":
        c_u = params["tau"] / (1 - params["tau"]) if params["tau"] < 1 else 100.0
        return CQScalePolicy(c_u=c_u, c_o=1.0, gamma=params["gamma"], mu=mu)
    elif name == "cost_calibrated_reactive":
        return CostCalibratedReactive(mu=mu, **params)
    else:
        raise ValueError(f"Unknown policy: {name}")


def _run_one(
    policy_name: str,
    params: dict,
    trace: pd.DataFrame,
    config: SimConfig,
) -> dict:
    """Run one (policy, params, trace) combination and return metrics."""
    policy = _make_policy(policy_name, params, config.mu)
    sim = Simulator(config)
    summary = sim.run(trace, policy, config=config)
    return {
        "policy": policy_name,
        "params": params,
        "cost": summary.total_cost,
        "violation_rate": summary.violation_rate,
        "mean_util": summary.mean_utilisation,
    }


def _load_validation_traces() -> list[pd.DataFrame]:
    """Load all validation-split traces."""
    cfg = SplitConfig.load()
    traces = []
    for path in sorted(PROCESSED_DIR.glob("*.parquet")):
        if path.stem.startswith("synth_"):
            continue
        df = pd.read_parquet(path)
        val_df = cfg.slice(df, "validation")
        if len(val_df) > 0:
            traces.append(val_df)
    return traces


def _pareto_select(results: list[dict]) -> dict:
    """Select the setting that meets violation budget at lowest cost."""
    meeting_budget = [
        r for r in results if r["violation_rate"] <= VIOLATION_BUDGET
    ]

    if meeting_budget:
        best = min(meeting_budget, key=lambda r: r["cost"])
        rule = f"lowest cost with violation_rate <= {VIOLATION_BUDGET}"
    else:
        best = min(results, key=lambda r: r["violation_rate"])
        rule = "lowest violation rate (none met budget)"

    return {"selected": best, "rule": rule}


def tune_all(
    config: SimConfig | None = None,
    n_jobs: int = 1,
) -> dict:
    """Run the full tuning grid and write results."""
    if config is None:
        config_path = Path("configs/sim_default.yaml")
        if config_path.exists():
            config = SimConfig.from_yaml(config_path)
        else:
            config = SimConfig()

    traces = _load_validation_traces()
    if not traces:
        print("No validation traces found. Using a small synthetic trace.")
        from cqscale.data.synthetic import SyntheticConfig, generate_synthetic_trace
        synth = generate_synthetic_trace(
            SyntheticConfig(base_rate=500, duration_days=3, seed=42)
        )
        traces = [synth]

    all_results: dict[str, dict] = {}

    for policy_name, grid in GRIDS.items():
        print(f"\nTuning {policy_name} ({len(grid)} settings)...")
        policy_results: list[dict] = []

        jobs = []
        for params in grid:
            for trace in traces:
                jobs.append((policy_name, params, trace, config))

        if n_jobs == 1:
            raw = [_run_one(*job) for job in jobs]
        else:
            raw = Parallel(n_jobs=n_jobs)(
                delayed(_run_one)(*job) for job in jobs
            )

        grouped: dict[str, list[dict]] = {}
        for r in raw:
            key = str(r["params"])
            grouped.setdefault(key, []).append(r)

        for params in grid:
            key = str(params)
            group = grouped.get(key, [])
            if not group:
                continue
            avg_cost = float(np.mean([r["cost"] for r in group]))
            avg_viol = float(np.mean([r["violation_rate"] for r in group]))
            policy_results.append({
                "params": params,
                "avg_cost": avg_cost,
                "avg_violation_rate": avg_viol,
            })

        selection = _pareto_select([
            {"params": r["params"], "cost": r["avg_cost"],
             "violation_rate": r["avg_violation_rate"]}
            for r in policy_results
        ])

        all_results[policy_name] = {
            "grid": grid,
            "results": policy_results,
            "selected_params": selection["selected"]["params"],
            "selected_cost": selection["selected"]["cost"],
            "selected_violation_rate": selection["selected"]["violation_rate"],
            "selection_rule": selection["rule"],
        }

        sel = selection["selected"]
        print(
            f"  Selected: {sel['params']} "
            f"(cost={sel['cost']:.4f}, viol={sel['violation_rate']:.4f})"
        )

    TUNED_PATH.parent.mkdir(parents=True, exist_ok=True)
    TUNED_PATH.write_text(yaml.dump(all_results, default_flow_style=False))
    print(f"\nWrote {TUNED_PATH}")

    return all_results


if __name__ == "__main__":
    tune_all()
