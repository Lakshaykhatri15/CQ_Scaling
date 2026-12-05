"""E2: Main comparison — all tuned policies on the test range.

All tuned policies; delay 3 min; per-second billing; test range;
all applications and aggregates. Produces Pareto plots and full summary.

Usage:
    uv run python scripts/e2_main_comparison.py
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
import yaml

from cqscale.data.splits import SplitConfig
from cqscale.forecasting.lgbm_model import LightGBMQuantile
from cqscale.forecasting.seasonal_naive import SeasonalNaive
from cqscale.experiment_inputs import prepare_minute_workloads
from cqscale.runner import load_tuned_policies, run_experiment
from cqscale.simulation.config import SimConfig

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)

PROCESSED_DIR = Path("data/processed")
AGG_CONFIG = Path("configs/aggregate_selections.yaml")
CONFIG_PATH = Path("configs/experiment_e2.yaml")


def _load_config() -> dict:
    return yaml.safe_load(CONFIG_PATH.read_text())


def _load_aggregates(split_cfg: SplitConfig, split: str) -> dict[str, pd.DataFrame]:
    """Load aggregate traffic series from processed data."""
    agg_raw = yaml.safe_load(AGG_CONFIG.read_text())
    series = {}

    for agg_name, app_hashes in agg_raw.items():
        dfs = []
        for app_hash in app_hashes:
            path = PROCESSED_DIR / f"{app_hash}.parquet"
            if path.exists():
                df = pd.read_parquet(path)
                df = split_cfg.slice(df, split)
                if len(df) > 0:
                    dfs.append(df)

        if dfs:
            merged = dfs[0][["timestamp"]].copy()
            merged["requests"] = sum(df["requests"].values for df in dfs)
            series[agg_name] = merged

    return series


def _load_synthetic(split_cfg: SplitConfig, split: str) -> dict[str, pd.DataFrame]:
    """Load synthetic traces."""
    series = {}
    for name in ["synth_periodic", "synth_bursty", "synth_trending", "synth_noisy"]:
        path = PROCESSED_DIR / f"{name}.parquet"
        if path.exists():
            df = pd.read_parquet(path)
            sliced = split_cfg.slice(df, split)
            if len(sliced) > 0:
                series[name] = sliced
    return series


def _fit_forecaster(forecaster_name: str, split_cfg: SplitConfig) -> object:
    """Fit a forecaster on the training data of a representative series."""
    for path in sorted(PROCESSED_DIR.glob("*.parquet")):
        if path.stem.startswith("synth_"):
            continue
        df = pd.read_parquet(path)
        train_df = split_cfg.slice(df, "train")
        if len(train_df) > 2000:
            if forecaster_name == "lightgbm":
                fc = LightGBMQuantile(n_estimators=100, max_depth=5)
            else:
                fc = SeasonalNaive()
            fc.fit(train_df)
            return fc
    return None


def main() -> None:
    cfg = _load_config()
    split_cfg = SplitConfig.load()

    sim_cfg_data = cfg.get("sim_config", {})
    sim_config = SimConfig(**{
        k: v for k, v in sim_cfg_data.items()
        if k in SimConfig.__dataclass_fields__
    })

    tuned = load_tuned_policies()
    policies = {}
    for policy_name in cfg.get("policies", []):
        if policy_name in ("static", "oracle"):
            continue
        policies[policy_name] = tuned.get(policy_name, {})

    series_dict = {}

    real_aggs = _load_aggregates(split_cfg, cfg.get("split", "test"))
    for name in cfg.get("traffic", {}).get("real_aggregates", []):
        if name in real_aggs:
            series_dict[name] = real_aggs[name]

    synth = _load_synthetic(split_cfg, cfg.get("split", "test"))
    for name in cfg.get("traffic", {}).get("synthetic", []):
        if name in synth:
            series_dict[name] = synth[name]

    if not series_dict:
        logger.warning("No traffic series loaded. Using synthetic fallback.")
        from cqscale.data.synthetic import SyntheticConfig, generate_synthetic_trace
        for seed, name in [(100, "synth_periodic"), (200, "synth_bursty")]:
            df = generate_synthetic_trace(SyntheticConfig(seed=seed, duration_days=14))
            series_dict[name] = split_cfg.slice(df, "test")

    forecaster_name = cfg.get("forecaster", "lightgbm")
    series_dict, forecaster = prepare_minute_workloads(series_dict, split_cfg, cfg.get("split", "test"), cfg.get("forecaster", "lightgbm"))

    logger.info(
        f"Running E2: {len(policies)} policies × {len(series_dict)} series "
        f"(delay={sim_config.provisioning_delay_s}s)"
    )

    summary_df = run_experiment(
        experiment_name="e2_main_comparison",
        policies=policies,
        series_dict=series_dict,
        config=sim_config,
        forecaster=forecaster,
        include_oracle=True,
        include_static=True,
    )

    cols = ["policy", "series", "total_cost", "violation_rate"]
    logger.info(f"\nE2 summary:\n{summary_df[cols].to_string()}")

    cost_at_budget = []
    for policy in summary_df["policy"].unique():
        pdf = summary_df[summary_df["policy"] == policy]
        avg_cost = pdf["total_cost"].mean()
        avg_viol = pdf["violation_rate"].mean()
        cost_at_budget.append({
            "policy": policy,
            "avg_cost": avg_cost,
            "avg_violation_rate": avg_viol,
            "meets_1pct": avg_viol <= 0.01,
            "meets_5pct": avg_viol <= 0.05,
        })

    pareto_df = pd.DataFrame(cost_at_budget)
    pareto_df.to_csv(Path("results/e2_main_comparison/pareto_summary.csv"), index=False)
    logger.info(f"\nPareto summary:\n{pareto_df.to_string()}")


if __name__ == "__main__":
    main()
