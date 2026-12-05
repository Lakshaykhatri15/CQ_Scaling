"""E4: Cost ratio and billing comparison (short form).

Cost ratio c_u/c_o across a short sweep (1, 5, 20, 100);
per-second vs per-hour billing; CQ-Scale and the no-predictor baseline.

Usage:
    uv run python scripts/e4_cost_billing.py
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
import yaml

from cqscale.data.splits import SplitConfig
from cqscale.forecasting.lgbm_model import LightGBMQuantile
from cqscale.experiment_inputs import prepare_minute_workloads
from cqscale.runner import load_tuned_policies, run_experiment
from cqscale.simulation.config import SimConfig

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)

PROCESSED_DIR = Path("data/processed")
AGG_CONFIG = Path("configs/aggregate_selections.yaml")
CONFIG_PATH = Path("configs/experiment_e4.yaml")
RESULTS_DIR = Path("results/e4_cost_billing")


def _load_config() -> dict:
    return yaml.safe_load(CONFIG_PATH.read_text())


def _load_series(split_cfg: SplitConfig, split: str, cfg: dict) -> dict[str, pd.DataFrame]:
    series = {}
    agg_raw = yaml.safe_load(Path(AGG_CONFIG).read_text())
    for agg_name in cfg.get("traffic", {}).get("real_aggregates", []):
        app_hashes = agg_raw.get(agg_name, [])
        dfs = []
        for h in app_hashes:
            p = PROCESSED_DIR / f"{h}.parquet"
            if p.exists():
                df = pd.read_parquet(p)
                df = split_cfg.slice(df, split)
                if len(df) > 0:
                    dfs.append(df)
        if dfs:
            merged = dfs[0][["timestamp"]].copy()
            merged["requests"] = sum(d["requests"].values for d in dfs)
            series[agg_name] = merged

    for name in cfg.get("traffic", {}).get("synthetic", []):
        p = PROCESSED_DIR / f"{name}.parquet"
        if p.exists():
            df = pd.read_parquet(p)
            sliced = split_cfg.slice(df, split)
            if len(sliced) > 0:
                series[name] = sliced

    if not series:
        from cqscale.data.synthetic import SyntheticConfig, generate_synthetic_trace
        df = generate_synthetic_trace(SyntheticConfig(seed=100, duration_days=14))
        series["synth_periodic"] = split_cfg.slice(df, split)

    return series


def _fit_forecaster(split_cfg: SplitConfig):
    for path in sorted(PROCESSED_DIR.glob("*.parquet")):
        if path.stem.startswith("synth_"):
            continue
        df = pd.read_parquet(path)
        train_df = split_cfg.slice(df, "train")
        if len(train_df) > 2000:
            fc = LightGBMQuantile(n_estimators=100, max_depth=5)
            fc.fit(train_df)
            return fc
    from cqscale.data.synthetic import SyntheticConfig, generate_synthetic_trace
    df = generate_synthetic_trace(SyntheticConfig(seed=100, duration_days=14))
    train_df = split_cfg.slice(df, "train")
    fc = LightGBMQuantile(n_estimators=100, max_depth=5)
    fc.fit(train_df)
    return fc


def main() -> None:
    cfg = _load_config()
    split_cfg = SplitConfig.load()
    split = cfg.get("split", "test")

    base_config = cfg.get("sim_config_base", {})
    cost_ratios = cfg.get("cost_ratios", [1, 5, 20, 100])
    billing_modes = cfg.get("billing_modes", ["per_second", "per_hour"])

    tuned = load_tuned_policies()
    series_dict = _load_series(split_cfg, split, cfg)
    series_dict, forecaster = prepare_minute_workloads(series_dict, split_cfg, cfg.get("split", "test"), cfg.get("forecaster", "lightgbm"))

    all_summaries = []

    for cost_ratio in cost_ratios:
        for billing in billing_modes:
            logger.info(f"\n--- c_u/c_o={cost_ratio}, billing={billing} ---")

            sim_cfg = SimConfig(**{
                **{k: v for k, v in base_config.items()
                   if k in SimConfig.__dataclass_fields__},
                "billing_granularity": billing,
            })

            cq_params = dict(tuned.get("cq_scale", {}))
            tau = cost_ratio / (cost_ratio + 1.0)
            cq_params["tau"] = tau

            ccr_params = dict(tuned.get("cost_calibrated_reactive", {}))
            ccr_params["tau_star"] = tau

            policies = {
                "cq_scale": cq_params,
                "cost_calibrated_reactive": ccr_params,
            }

            exp_name = f"e4_cr{cost_ratio}_{billing}"
            summary_df = run_experiment(
                experiment_name=exp_name,
                policies=policies,
                series_dict=series_dict,
                config=sim_cfg,
                forecaster=forecaster,
                include_oracle=True,
                include_static=False,
            )
            summary_df["cost_ratio"] = cost_ratio
            summary_df["billing"] = billing
            all_summaries.append(summary_df)

    if not all_summaries:
        logger.warning("No results.")
        return

    combined = pd.concat(all_summaries, ignore_index=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    combined.to_csv(RESULTS_DIR / "summaries.csv", index=False)

    pivot = combined.groupby(["cost_ratio", "billing", "policy"]).agg({
        "total_cost": "mean",
        "violation_rate": "mean",
    }).round(4)
    pivot.to_csv(RESULTS_DIR / "pivot_summary.csv")
    logger.info(f"\nPivot summary:\n{pivot}")

    (RESULTS_DIR / "run_log.txt").write_text(
        f"E4 cost billing\nCost ratios: {cost_ratios}\n"
        f"Billing modes: {billing_modes}\n"
        f"Series: {list(series_dict.keys())}\n"
    )


if __name__ == "__main__":
    main()
