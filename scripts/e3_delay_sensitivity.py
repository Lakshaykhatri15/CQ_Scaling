"""E3: Delay sensitivity — advantage-over-HPA vs provisioning delay.

Delays 0, 10, 30, 60s (synthetic, per-second traffic) and
1, 3, 5, 10 min (real and synthetic). All policies; LightGBM forecasts
at the matching horizon.

Usage:
    uv run python scripts/e3_delay_sensitivity.py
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
CONFIG_PATH = Path("configs/experiment_e3.yaml")
RESULTS_DIR = Path("results/e3_delay_sensitivity")


def _load_config() -> dict:
    return yaml.safe_load(CONFIG_PATH.read_text())


def _load_series(split_cfg: SplitConfig, split: str, cfg: dict) -> dict[str, pd.DataFrame]:
    """Load traffic series from config."""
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

    base_config = cfg.get("sim_config_base", {})
    tuned = load_tuned_policies()

    policy_names = cfg.get("policies", [])
    policies = {}
    for name in policy_names:
        policies[name] = tuned.get(name, {})

    series_dict = _load_series(split_cfg, split, cfg)
    groups = []
    for resolution, interval, names in [("short", 10, [n for n in series_dict if n.startswith("synth_")]), ("minute", 60, list(series_dict))]:
        traces, models = prepare_minute_workloads({n: series_dict[n] for n in names}, split_cfg, split, cfg.get("forecaster", "lightgbm"), interval_s=interval)
        delays = cfg["delays_s"]["synthetic_per_second" if interval == 10 else "real_per_minute"]
        groups.extend((resolution, d, traces, models) for d in delays)
    all_summaries = []
    for resolution, delay_s, traces, forecaster in groups:
        logger.info(f"\n--- Delay = {delay_s}s ---")

        sim_cfg = SimConfig(**{
            **{k: v for k, v in base_config.items() if k in SimConfig.__dataclass_fields__},
            "provisioning_delay_s": delay_s,
        })

        exp_name = f"e3_{resolution}_{delay_s}s"
        summary_df = run_experiment(
            experiment_name=exp_name,
            policies=policies,
            series_dict=traces,
            config=sim_cfg,
            forecaster=forecaster,
            include_oracle=True,
            include_static=False,
        )
        summary_df["delay_s"] = delay_s
        summary_df["resolution"] = resolution
        all_summaries.append(summary_df)

    if not all_summaries:
        logger.warning("No results.")
        return

    combined = pd.concat(all_summaries, ignore_index=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    combined.to_csv(RESULTS_DIR / "summaries.csv", index=False)

    advantage = []
    for (resolution, delay_s), delay_df in combined.groupby(["resolution", "delay_s"]):
        hpa_rows = delay_df[delay_df["policy"] == "reactive_hpa"]
        if len(hpa_rows) == 0:
            continue
        hpa_cost = hpa_rows["total_cost"].mean()

        for policy in policies:
            if policy == "reactive_hpa":
                continue
            pol_rows = delay_df[delay_df["policy"] == policy]
            if len(pol_rows) == 0:
                continue
            pol_cost = pol_rows["total_cost"].mean()
            pol_viol = pol_rows["violation_rate"].mean()
            hpa_viol = hpa_rows["violation_rate"].mean()

            adv = (hpa_cost - pol_cost) / hpa_cost * 100 if hpa_cost > 0 else 0
            advantage.append({
                "delay_s": delay_s,
                "resolution": resolution,
                "policy": policy,
                "avg_cost": pol_cost,
                "avg_violation_rate": pol_viol,
                "hpa_avg_cost": hpa_cost,
                "hpa_avg_violation_rate": hpa_viol,
                "cost_advantage_pct": adv,
            })

    adv_df = pd.DataFrame(advantage)
    adv_df.to_csv(RESULTS_DIR / "advantage_over_hpa.csv", index=False)
    logger.info(f"\nAdvantage over HPA:\n{adv_df.to_string()}")

    (RESULTS_DIR / "run_log.txt").write_text(
        f"E3 delay sensitivity\nDelays: {[(r,d) for r,d,_,_ in groups]}\n"
        f"Policies: {list(policies.keys())}\n"
        f"Series: {list(series_dict.keys())}\n"
    )


if __name__ == "__main__":
    main()
