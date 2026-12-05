"""E6: Ablation — which CQ-Scale components matter?

Three CQ-Scale variants: fixed q90 instead of tau*, no ACI, no billing-aware.

Usage:
    uv run python scripts/e6_ablation.py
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
CONFIG_PATH = Path("configs/experiment_e6.yaml")
RESULTS_DIR = Path("results/e6_ablation")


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
        for seed, name in [(100, "synth_periodic"), (200, "synth_bursty")]:
            df = generate_synthetic_trace(SyntheticConfig(seed=seed, duration_days=14))
            series[name] = split_cfg.slice(df, split)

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

    sim_cfg_data = cfg.get("sim_config", {})
    sim_config = SimConfig(**{
        k: v for k, v in sim_cfg_data.items()
        if k in SimConfig.__dataclass_fields__
    })

    tuned = load_tuned_policies()
    base_cq = tuned.get("cq_scale", {})

    variants = cfg.get("variants", {})
    policies = {}

    for variant_name, variant_cfg in variants.items():
        vtype = variant_cfg.get("type", "cq_scale")
        extra_params = variant_cfg.get("params", {})

        if vtype == "cq_scale":
            params = dict(base_cq)
            params.update(extra_params)
            policies[variant_name] = params
        elif vtype == "fixed_quantile":
            policies[variant_name] = extra_params

    series_dict = _load_series(split_cfg, split, cfg)
    series_dict, forecaster = prepare_minute_workloads(series_dict, split_cfg, cfg.get("split", "test"), cfg.get("forecaster", "lightgbm"))

    logger.info(f"Running E6 ablation: {list(policies.keys())}")

    all_summaries = []

    for variant_name, params in policies.items():
        logger.info(f"\n--- Variant: {variant_name} ---")

        vtype = variants.get(variant_name, {}).get("type", "cq_scale")

        policy_dict = {vtype: params}

        summary_df = run_experiment(
            experiment_name=f"e6_{variant_name}",
            policies=policy_dict,
            series_dict=series_dict,
            config=sim_config,
            forecaster=forecaster,
            include_oracle=True,
            include_static=False,
        )
        summary_df["variant"] = variant_name
        summary_df["description"] = variants.get(variant_name, {}).get("description", "")
        all_summaries.append(summary_df)

    if not all_summaries:
        logger.warning("No results.")
        return

    combined = pd.concat(all_summaries, ignore_index=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    combined.to_csv(RESULTS_DIR / "summaries.csv", index=False)

    ablation_table = combined.groupby(["variant", "policy"]).agg({
        "total_cost": "mean",
        "violation_rate": "mean",
        "mean_utilisation": "mean",
        "total_scaling_actions": "mean",
    }).round(4)
    ablation_table.to_csv(RESULTS_DIR / "ablation_table.csv")
    logger.info(f"\nAblation table:\n{ablation_table}")

    (RESULTS_DIR / "run_log.txt").write_text(
        f"E6 ablation\nVariants: {list(policies.keys())}\n"
        f"Series: {list(series_dict.keys())}\n"
    )


if __name__ == "__main__":
    main()
