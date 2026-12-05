"""Experiment runner: runs policies over traffic series with one SimConfig.

Resets state per run, writes outputs, enforces Oracle config equality.
Produces results/{experiment}/summaries.csv, steps/*.parquet, run_log.txt.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from cqscale.forecasting.base import QUANTILE_COLS
from cqscale.policies.base import BasePolicy
from cqscale.policies.cost_calibrated_reactive import CostCalibratedReactive
from cqscale.policies.cq_scale import CQScalePolicy
from cqscale.policies.fixed_quantile import FixedQuantilePolicy
from cqscale.policies.oracle import OraclePolicy
from cqscale.policies.point_forecast import PointForecastPolicy
from cqscale.policies.reactive_hpa import ReactiveHPA
from cqscale.policies.reactive_thresholds import ReactiveThresholds
from cqscale.policies.static import StaticPolicy
from cqscale.simulation.config import SimConfig
from cqscale.simulation.simulator import Simulator

logger = logging.getLogger(__name__)

RESULTS_DIR = Path("results")


def make_policy(
    name: str,
    params: dict,
    config: SimConfig,
    future_demand: np.ndarray | None = None,
    peak_demand: float | None = None,
) -> BasePolicy:
    """Instantiate a policy by name with the given parameters."""
    mu = config.mu
    if name == "static":
        return StaticPolicy(peak_demand=peak_demand or 0.0, mu=mu)
    elif name == "oracle":
        if future_demand is None:
            raise ValueError("Oracle requires future_demand")
        return OraclePolicy(future_demand, config, config_hash=config.config_hash())
    elif name == "reactive_hpa":
        return ReactiveHPA(**params)
    elif name == "reactive_thresholds":
        return ReactiveThresholds(**params)
    elif name == "cost_calibrated_reactive":
        return CostCalibratedReactive(mu=mu, **params)
    elif name == "point_forecast":
        return PointForecastPolicy(mu=mu, **params)
    elif name == "fixed_quantile":
        return FixedQuantilePolicy(mu=mu, **params)
    elif name == "cq_scale":
        c_u = params.get("c_u", 1.0)
        c_o = params.get("c_o", 1.0)
        if "tau" in params:
            tau = params["tau"]
            c_u = tau / (1 - tau) if tau < 1 else 100.0
            c_o = 1.0
        gamma = params.get("gamma", 0.01)
        billing = params.get("billing_granularity", config.billing_granularity)
        return CQScalePolicy(c_u=c_u, c_o=c_o, gamma=gamma, mu=mu, billing_granularity=billing)
    else:
        raise ValueError(f"Unknown policy: {name}")


def _build_forecast_fn(forecaster, series_df: pd.DataFrame, config: SimConfig):
    """Build a forecast function for the simulator.

    Returns a callable(state, step_idx) -> forecast dict or None.
    The forecaster must already be fit on training data.
    """
    if forecaster is None:
        return None

    timestamps = series_df["timestamp"].values
    dt = 60.0
    if len(series_df) >= 2:
        dt = (
            pd.Timestamp(timestamps[1]) - pd.Timestamp(timestamps[0])
        ).total_seconds()

    if dt != getattr(forecaster, "interval_s", 60):
        raise ValueError("Minute forecaster requires minute traffic")
    cache = {}

    def forecast_fn(state, step_idx):
        now = pd.Timestamp(state["timestamp"])
        origin = now.floor(f"{int(dt)}s") - pd.Timedelta(seconds=dt)
        target = (now + pd.Timedelta(seconds=config.delay_steps * config.step_s)).floor(f"{int(dt)}s")
        horizon = max(1, int((target - origin).total_seconds() / dt))
        key = (origin, horizon)
        if key in cache:
            return cache[key]
        df = forecaster.predict(origin, horizon=horizon)

        row = df.iloc[-1] if len(df) > 0 else None
        if row is None:
            raise RuntimeError("Empty forecast")

        quantiles = {col: float(row[col]) for col in QUANTILE_COLS if col in row.index}
        point = quantiles.get("q50", 0.0)
        rps = point / dt if dt > 0 else point

        q_rps = {}
        for k, v in quantiles.items():
            q_rps[k] = v / dt if dt > 0 else v

        for level in (80, 85):
            q_rps[f"q{level}"] = float(np.interp(level, [75, 90], [q_rps["q75"], q_rps["q90"]]))
        cache[key] = {"point": rps, "quantiles": q_rps, "horizon": horizon, "target_timestamp": target, "interval_s": int(dt)}
        return cache[key]

    return forecast_fn


def run_experiment(
    experiment_name: str,
    policies: dict[str, dict],
    series_dict: dict[str, pd.DataFrame],
    config: SimConfig,
    forecaster=None,
    include_oracle: bool = True,
    include_static: bool = True,
    output_dir: Path | None = None,
) -> pd.DataFrame:
    """Run all policies over all series and collect results.

    Parameters
    ----------
    experiment_name : str
        Name for the output folder under results/.
    policies : dict
        {policy_name: {param_name: value, ...}} for each policy to run.
    series_dict : dict
        {series_id: DataFrame} with 'timestamp' and 'requests' columns.
    config : SimConfig
        Shared simulation config (all policies use the same one).
    forecaster : BaseForecaster, optional
        A fitted forecaster for predictive policies.
    include_oracle : bool
        Auto-add Oracle under the same config.
    include_static : bool
        Auto-add Static (peak provisioning) under the same config.
    output_dir : Path, optional
        Override output directory (default: results/{experiment_name}).

    Returns
    -------
    pd.DataFrame
        Summary table with one row per (policy, series).
    """
    if output_dir is None:
        output_dir = RESULTS_DIR / experiment_name
    output_dir.mkdir(parents=True, exist_ok=True)
    steps_dir = output_dir / "steps"
    steps_dir.mkdir(exist_ok=True)

    config_hash = config.config_hash()
    summaries = []
    run_log_lines = [
        f"Experiment: {experiment_name}",
        f"Started: {datetime.now().isoformat()}",
        f"Config hash: {config_hash}",
        f"Policies: {list(policies.keys())}",
        f"Series: {list(series_dict.keys())}",
        f"SimConfig: {asdict(config)}",
        "",
    ]

    for series_id, series_df in series_dict.items():
        sim = Simulator(config)

        trace_demand = series_df["requests"].values.astype(np.float64)
        rps_demand = trace_demand / 60.0
        resampled, _ = sim._resample_trace(series_df)
        peak_rps = float(np.max(resampled)) if len(resampled) else 0.0

        forecast_fn = _build_forecast_fn(forecaster.get(series_id) if isinstance(forecaster, dict) else forecaster, series_df, config)

        all_policies = dict(policies)
        if include_oracle and "oracle" not in all_policies:
            all_policies["oracle"] = {}
        if include_static and "static" not in all_policies:
            all_policies["static"] = {}

        oracle_summary = None

        for policy_name, params in all_policies.items():
            t0 = time.time()
            logger.info(f"Running {policy_name} on {series_id}...")

            sim.reset(series_df, config)
            future_demand_arr = sim._trace

            policy = make_policy(
                policy_name,
                params,
                config,
                future_demand=future_demand_arr,
                peak_demand=peak_rps,
            )
            if hasattr(policy, "reset"):
                policy.reset()

            if policy_name == "cost_calibrated_reactive":
                model = forecaster.get(series_id) if isinstance(forecaster, dict) else forecaster
                calibration = getattr(model, "_validation_calibration", None)
                if calibration is not None:
                    if calibration.timestamp.max() >= series_df.timestamp.min():
                        raise ValueError("Calibration overlaps evaluation")
                    values, _ = sim._resample_trace(calibration)
                    policy.calibrate(values, config.delay_steps)

            needs_forecast = policy_name in (
                "point_forecast", "fixed_quantile", "cq_scale",
            )
            fn = forecast_fn if needs_forecast else None

            summary = sim.run(series_df, policy, config=config, forecast_fn=fn)
            elapsed = time.time() - t0

            step_df = sim.results_to_dataframe()
            step_path = steps_dir / f"{policy_name}_{series_id}.parquet"
            step_df.to_parquet(step_path, index=False, engine="pyarrow")

            if policy_name == "oracle":
                oracle_summary = summary

            row = {
                "experiment": experiment_name,
                "policy": policy_name,
                "series": series_id,
                "total_cost": summary.total_cost,
                "violation_rate": summary.violation_rate,
                "violated_steps": summary.violated_steps,
                "total_steps": summary.total_steps,
                "mean_utilisation": summary.mean_utilisation,
                "total_scaling_actions": summary.total_scaling_actions,
                "max_instances": summary.max_instances,
                "mean_instances": summary.mean_instances,
                "total_server_seconds": summary.total_server_seconds,
                "unserved_demand": summary.unserved_demand,
                "config_hash": config_hash,
                "elapsed_s": elapsed,
            }
            summaries.append(row)

            run_log_lines.append(
                f"{policy_name}/{series_id}: cost={summary.total_cost:.4f} "
                f"viol={summary.violation_rate:.4f} elapsed={elapsed:.1f}s"
            )

        if oracle_summary is not None:
            for row in summaries:
                if row["series"] == series_id and row["policy"] != "oracle":
                    row["oracle_cost"] = oracle_summary.total_cost
                    if oracle_summary.total_cost > 0:
                        row["cost_ratio_to_oracle"] = (
                            row["total_cost"] / oracle_summary.total_cost
                        )

    summary_df = pd.DataFrame(summaries)
    summary_df.to_csv(output_dir / "summaries.csv", index=False)

    run_log_lines.append(f"\nFinished: {datetime.now().isoformat()}")
    (output_dir / "run_log.txt").write_text("\n".join(run_log_lines))

    config.to_yaml(output_dir / "config.yaml")

    logger.info(f"Results written to {output_dir}")
    return summary_df


def load_tuned_policies(path: str | Path = "configs/tuned_policies.yaml") -> dict[str, dict]:
    """Load tuned policy parameters from YAML.

    Returns dict of {policy_name: selected_params}.
    """
    path = Path(path)
    if not path.exists():
        return {}
    raw = yaml.safe_load(path.read_text())
    result = {}
    for name, info in raw.items():
        result[name] = info.get("selected_params", {})
    return result
