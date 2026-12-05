"""Statistical analysis for CQ-Scale experiments.

Paired Wilcoxon signed-rank test, Holm correction, Cliff's delta,
95% bootstrap confidence intervals.

Each traffic series = one test case. Holm-corrected p < 0.05 for significance.
Effect sizes and CIs always reported.

Usage:
    uv run python scripts/statistical_analysis.py
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)

RESULTS_DIR = Path("results")
STATS_DIR = RESULTS_DIR / "stats"


def paired_wilcoxon(x: np.ndarray, y: np.ndarray) -> dict:
    """Paired Wilcoxon signed-rank test.

    Returns stat, p_value, n. If n < 6 or all differences are zero,
    returns p=1.0 (insufficient data).
    """
    diff = x - y
    nonzero = diff[diff != 0]

    if len(nonzero) < 6:
        return {"statistic": 0.0, "p_value": 1.0, "n": len(x), "n_nonzero": len(nonzero)}

    result = stats.wilcoxon(nonzero, alternative="two-sided")
    return {
        "statistic": float(result.statistic),
        "p_value": float(result.pvalue),
        "n": len(x),
        "n_nonzero": len(nonzero),
    }


def holm_correction(p_values: list[float]) -> list[float]:
    """Holm-Bonferroni step-down correction for multiple comparisons.

    Adjusted p-values are monotone and at least the raw p-values.
    """
    m = len(p_values)
    if m == 0:
        return []

    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [0.0] * m

    cummax = 0.0
    for rank, (orig_idx, raw_p) in enumerate(indexed):
        corrected = raw_p * (m - rank)
        corrected = min(corrected, 1.0)
        corrected = max(corrected, raw_p)
        cummax = max(cummax, corrected)
        adjusted[orig_idx] = cummax

    return adjusted


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> dict:
    """Cliff's delta effect size for two independent or paired samples.

    Returns delta in [-1, 1] and its magnitude label.
    |d| < 0.147 → negligible, < 0.33 → small, < 0.474 → medium, else large.
    """
    n_x, n_y = len(x), len(y)
    if n_x == 0 or n_y == 0:
        return {"delta": 0.0, "magnitude": "negligible"}

    more = 0
    less = 0
    for xi in x:
        for yi in y:
            if xi > yi:
                more += 1
            elif xi < yi:
                less += 1

    delta = (more - less) / (n_x * n_y)

    abs_d = abs(delta)
    if abs_d < 0.147:
        mag = "negligible"
    elif abs_d < 0.33:
        mag = "small"
    elif abs_d < 0.474:
        mag = "medium"
    else:
        mag = "large"

    return {"delta": delta, "magnitude": mag}


def bootstrap_ci(
    x: np.ndarray,
    y: np.ndarray,
    n_resamples: int = 10000,
    ci: float = 0.95,
    seed: int = 42,
) -> dict:
    """95% bootstrap CI for the mean difference (x - y).

    Uses the percentile method with a fixed seed for reproducibility.
    """
    rng = np.random.RandomState(seed)
    diff = x - y
    n = len(diff)

    if n == 0:
        return {"mean_diff": 0.0, "ci_lower": 0.0, "ci_upper": 0.0}

    boot_means = np.empty(n_resamples)
    for i in range(n_resamples):
        idx = rng.randint(0, n, size=n)
        boot_means[i] = np.mean(diff[idx])

    alpha = 1.0 - ci
    lower = float(np.percentile(boot_means, 100 * alpha / 2))
    upper = float(np.percentile(boot_means, 100 * (1 - alpha / 2)))

    return {
        "mean_diff": float(np.mean(diff)),
        "ci_lower": lower,
        "ci_upper": upper,
    }


def compare_policies(
    summary_df: pd.DataFrame,
    metric: str = "total_cost",
    baseline: str = "reactive_hpa",
    seed: int = 42,
) -> pd.DataFrame:
    """Run all pairwise comparisons of each policy against a baseline.

    Parameters
    ----------
    summary_df : pd.DataFrame
        Must have columns: policy, series, and the metric column.
    metric : str
        The metric to compare (e.g. "total_cost", "violation_rate").
    baseline : str
        The baseline policy name.

    Returns
    -------
    pd.DataFrame
        One row per comparison with Wilcoxon, Cliff's delta, bootstrap CI.
    """
    policies = [p for p in summary_df["policy"].unique() if p != baseline]
    if baseline not in summary_df["policy"].unique():
        logger.warning(f"Baseline {baseline} not in data.")
        return pd.DataFrame()

    baseline_df = summary_df[summary_df["policy"] == baseline]
    baseline_by_series = baseline_df.set_index("series")[metric]

    results = []
    raw_p_values = []

    for policy in policies:
        pol_df = summary_df[summary_df["policy"] == policy]
        pol_by_series = pol_df.set_index("series")[metric]

        common = sorted(set(baseline_by_series.index) & set(pol_by_series.index))
        if len(common) < 3:
            continue

        x = np.array([baseline_by_series[s] for s in common])
        y = np.array([pol_by_series[s] for s in common])

        wilcoxon = paired_wilcoxon(x, y)
        cliff = cliffs_delta(x, y)
        boot = bootstrap_ci(x, y, seed=seed)

        raw_p_values.append(wilcoxon["p_value"])
        results.append({
            "policy": policy,
            "baseline": baseline,
            "metric": metric,
            "n_series": len(common),
            "baseline_mean": float(np.mean(x)),
            "policy_mean": float(np.mean(y)),
            "wilcoxon_stat": wilcoxon["statistic"],
            "p_value_raw": wilcoxon["p_value"],
            "cliffs_delta": cliff["delta"],
            "effect_magnitude": cliff["magnitude"],
            "mean_diff": boot["mean_diff"],
            "ci_lower": boot["ci_lower"],
            "ci_upper": boot["ci_upper"],
        })

    if results:
        adjusted = holm_correction(raw_p_values)
        for i, row in enumerate(results):
            row["p_value_holm"] = adjusted[i]
            row["significant"] = adjusted[i] < 0.05

    return pd.DataFrame(results)


def analyze_experiment(experiment_dir: str | Path, baseline: str = "reactive_hpa") -> None:
    """Run statistical analysis on an experiment's summaries.csv."""
    experiment_dir = Path(experiment_dir)
    summary_path = experiment_dir / "summaries.csv"

    if not summary_path.exists():
        logger.warning(f"No summaries.csv in {experiment_dir}")
        return

    df = pd.read_csv(summary_path)
    experiment_name = experiment_dir.name

    STATS_DIR.mkdir(parents=True, exist_ok=True)

    if not {"policy", "series", "total_cost", "violation_rate"}.issubset(df.columns):
        return
    keys = [k for k in ("resolution", "delay_s", "cost_ratio", "billing") if k in df.columns]
    if "variant" in df.columns:
        df = df[df.policy != "oracle"].copy()
        df["policy"] = df["variant"]
        baseline = "cq_scale_full"
    elif "cost_ratio" in df.columns:
        baseline = "cost_calibrated_reactive"
    groups = df.groupby(keys) if keys else [((), df)]
    for condition, group in groups:
        if group.duplicated(["policy", "series"]).any():
            raise ValueError("Duplicate policy/workload pairing")
        suffix = "_" + str(condition).replace(" ", "").replace("'", "") if keys else ""
        for metric in ("total_cost", "violation_rate"):
            result = compare_policies(group, metric=metric, baseline=baseline)
            if not result.empty:
                result.to_csv(STATS_DIR / f"{experiment_name}{suffix}_{metric}.csv", index=False)


def main() -> None:
    for exp_dir in sorted(RESULTS_DIR.iterdir()):
        if not exp_dir.is_dir() or exp_dir.name == "stats" or exp_dir.name == "figures":
            continue
        summary = exp_dir / "summaries.csv"
        if summary.exists():
            logger.info(f"\nAnalyzing {exp_dir.name}...")
            analyze_experiment(exp_dir)

    logger.info(f"\nAll statistics written to {STATS_DIR}")


if __name__ == "__main__":
    main()
