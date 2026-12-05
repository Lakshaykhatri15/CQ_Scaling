"""Generate all paper figures from saved results only.

PDF vectors with a colourblind-safe palette.
Reads only from results/; never reads raw data.

Figures:
  1. E2 Pareto front (cost vs violation rate)
  2. E3 advantage-vs-delay
  3. E4 cost-ratio heatmap
  4. E6 ablation table (rendered as bar chart)
  5. Example time series of demand and capacity (from step data)

Usage:
    uv run python scripts/make_figures.py
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)

RESULTS_DIR = Path("results")
FIGURES_DIR = RESULTS_DIR / "figures"

PALETTE = {
    "static": "#999999",
    "oracle": "#000000",
    "reactive_hpa": "#E69F00",
    "reactive_thresholds": "#56B4E9",
    "cost_calibrated_reactive": "#009E73",
    "point_forecast": "#F0E442",
    "fixed_quantile": "#0072B2",
    "cq_scale": "#D55E00",
}

MARKERS = {
    "static": "s",
    "oracle": "*",
    "reactive_hpa": "o",
    "reactive_thresholds": "^",
    "cost_calibrated_reactive": "v",
    "point_forecast": "D",
    "fixed_quantile": "P",
    "cq_scale": "X",
}


def _setup_style():
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "font.size": 10,
        "axes.labelsize": 11,
        "axes.titlesize": 12,
        "legend.fontsize": 8,
    })


def fig_e2_pareto() -> bool:
    """E2: Pareto front — cost vs violation rate."""
    path = RESULTS_DIR / "e2_main_comparison" / "summaries.csv"
    if not path.exists():
        logger.warning("E2 summaries not found, skipping Pareto figure.")
        return False

    df = pd.read_csv(path)

    agg = df.groupby("policy").agg({
        "total_cost": "mean",
        "violation_rate": "mean",
    }).reset_index()

    fig, ax = plt.subplots(figsize=(8, 6))

    for _, row in agg.iterrows():
        policy = row["policy"]
        ax.scatter(
            row["violation_rate"] * 100,
            row["total_cost"],
            color=PALETTE.get(policy, "#333333"),
            marker=MARKERS.get(policy, "o"),
            s=100,
            label=policy.replace("_", " ").title(),
            zorder=5,
        )

    ax.axvline(x=1.0, color="red", linestyle="--", alpha=0.5, label="1% SLO budget")
    ax.axvline(x=5.0, color="orange", linestyle="--", alpha=0.5, label="5% SLO budget")

    ax.set_xlabel("Violation Rate (%)")
    ax.set_ylabel("Total Cost ($)")
    ax.set_title("E2: Cost vs Violation Rate")
    ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left", frameon=True)

    fig.savefig(FIGURES_DIR / "e2_pareto.pdf")
    plt.close(fig)
    logger.info("  Created e2_pareto.pdf")
    return True


def fig_e3_advantage() -> bool:
    """E3: Advantage over HPA vs provisioning delay."""
    path = RESULTS_DIR / "e3_delay_sensitivity" / "advantage_over_hpa.csv"
    if not path.exists():
        logger.warning("E3 advantage data not found, skipping.")
        return False

    df = pd.read_csv(path)

    fig, ax = plt.subplots(figsize=(8, 5))

    for (resolution, policy), pdf in df.groupby(["resolution", "policy"]):
        pdf = pdf.sort_values("delay_s")
        ax.plot(
            pdf["delay_s"] / 60,
            pdf["cost_advantage_pct"],
            color=PALETTE.get(policy, "#333333"),
            marker=MARKERS.get(policy, "o"),
            label=f"{policy} ({resolution})",
            linewidth=2,
            markersize=8,
        )

    ax.axhline(y=0, color="gray", linestyle="-", alpha=0.3)
    ax.set_xlabel("Provisioning Delay (minutes)")
    ax.set_ylabel("Cost Advantage over HPA (%)")
    ax.set_title("E3: Cost Advantage vs Provisioning Delay")
    ax.legend(frameon=True)

    fig.savefig(FIGURES_DIR / "e3_advantage_vs_delay.pdf")
    plt.close(fig)
    logger.info("  Created e3_advantage_vs_delay.pdf")
    return True


def fig_e4_heatmap() -> bool:
    """E4: Cost ratio and billing heatmap."""
    path = RESULTS_DIR / "e4_cost_billing" / "summaries.csv"
    if not path.exists():
        logger.warning("E4 summaries not found, skipping.")
        return False

    df = pd.read_csv(path)

    for metric, label in [("total_cost", "Cost"), ("violation_rate", "Violation Rate")]:
        for policy in df["policy"].unique():
            if policy in ("oracle", "static"):
                continue

            pdf = df[df["policy"] == policy]
            if len(pdf) == 0:
                continue

            pivot = pdf.groupby(["cost_ratio", "billing"])[metric].mean().reset_index()
            if len(pivot) == 0:
                continue

            try:
                heat = pivot.pivot(index="cost_ratio", columns="billing", values=metric)
            except (ValueError, KeyError):
                continue

            fig, ax = plt.subplots(figsize=(6, 4))
            sns.heatmap(
                heat, annot=True, fmt=".4f", cmap="YlOrRd", ax=ax,
                linewidths=0.5,
            )
            ax.set_title(f"E4: {label} — {policy.replace('_', ' ').title()}")
            ax.set_ylabel("Cost Ratio (c_u/c_o)")
            ax.set_xlabel("Billing Mode")

            fig.savefig(FIGURES_DIR / f"e4_{policy}_{metric}.pdf")
            plt.close(fig)
            logger.info(f"  Created e4_{policy}_{metric}.pdf")

    return True


def fig_e6_ablation() -> bool:
    """E6: Ablation bar chart."""
    path = RESULTS_DIR / "e6_ablation" / "summaries.csv"
    if not path.exists():
        logger.warning("E6 summaries not found, skipping.")
        return False

    df = pd.read_csv(path)

    if "variant" not in df.columns:
        logger.warning("E6 missing 'variant' column.")
        return False

    agg = df[df["policy"] != "oracle"].groupby("variant").agg({
        "total_cost": "mean",
        "violation_rate": "mean",
    }).reset_index()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    colors = ["#D55E00", "#0072B2", "#009E73", "#E69F00"]
    agg_sorted = agg.sort_values("total_cost")

    ax1.barh(
        agg_sorted["variant"], agg_sorted["total_cost"],
        color=colors[:len(agg_sorted)],
    )
    ax1.set_xlabel("Average Cost ($)")
    ax1.set_title("E6 Ablation: Cost Comparison")

    ax2.barh(
        agg_sorted["variant"], agg_sorted["violation_rate"] * 100,
        color=colors[:len(agg_sorted)],
    )
    ax2.set_xlabel("Violation Rate (%)")
    ax2.set_title("E6 Ablation: Violation Rate")
    ax2.axvline(x=5.0, color="red", linestyle="--", alpha=0.5, label="5% budget")
    ax2.legend()

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "e6_ablation.pdf")
    plt.close(fig)
    logger.info("  Created e6_ablation.pdf")
    return True


def fig_example_timeseries() -> bool:
    """Example time series of demand and capacity from E2 step data."""
    steps_dir = RESULTS_DIR / "e2_main_comparison" / "steps"
    if not steps_dir.exists():
        logger.warning("E2 step data not found, skipping time series figure.")
        return False

    step_files = sorted(steps_dir.glob("*.parquet"))
    if not step_files:
        return False

    target_policies = ["reactive_hpa", "cq_scale", "oracle"]
    series_name = None

    for f in step_files:
        parts = f.stem.rsplit("_", 1)
        if len(parts) == 2 and parts[0] in target_policies:
            series_name = parts[1]
            break

    if series_name is None:
        for f in step_files:
            name = f.stem
            for pol in target_policies:
                if name.startswith(pol + "_"):
                    series_name = name[len(pol) + 1:]
                    break
            if series_name:
                break

    if series_name is None:
        return False

    fig, ax = plt.subplots(figsize=(12, 5))

    demand_plotted = False
    for policy in target_policies:
        path = steps_dir / f"{policy}_{series_name}.parquet"
        if not path.exists():
            continue
        step_df = pd.read_parquet(path)
        if len(step_df) == 0:
            continue

        n_points = min(len(step_df), 2000)
        step_s = max(1, len(step_df) // n_points)
        plot_df = step_df.iloc[::step_s]

        x = range(len(plot_df))

        if not demand_plotted:
            ax.plot(x, plot_df["demand"], color="black", alpha=0.4,
                    linewidth=0.5, label="Demand (rps)")
            demand_plotted = True

        capacity = plot_df["active_instances"] * 100
        ax.plot(x, capacity,
                color=PALETTE.get(policy, "#333333"),
                linewidth=1.5,
                label=f"{policy.replace('_', ' ').title()} capacity")

    ax.set_xlabel("Time Step (sampled)")
    ax.set_ylabel("Requests / sec")
    ax.set_title(f"Demand vs Capacity — {series_name}")
    ax.legend(frameon=True)

    fig.savefig(FIGURES_DIR / "example_timeseries.pdf")
    plt.close(fig)
    logger.info("  Created example_timeseries.pdf")
    return True


def main() -> None:
    _setup_style()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    created = []
    for name, fn in [
        ("e2_pareto", fig_e2_pareto),
        ("e3_advantage", fig_e3_advantage),
        ("e4_heatmap", fig_e4_heatmap),
        ("e6_ablation", fig_e6_ablation),
        ("example_timeseries", fig_example_timeseries),
    ]:
        try:
            if fn():
                created.append(name)
        except Exception as e:
            logger.error(f"Failed to create {name}: {e}")

    if created:
        logger.info(f"\nCreated {len(created)} figures in {FIGURES_DIR}")
    else:
        logger.warning("No figures created. Run experiments first.")


if __name__ == "__main__":
    main()
