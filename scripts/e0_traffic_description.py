#!/usr/bin/env python3
"""
E0: Traffic description experiment.

For each processed application, compute properties and assign a traffic label.
Produce a property table (CSV) and example plots (one per label minimum).

Usage:
    uv run python scripts/e0_traffic_description.py

Output: results/e0/
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cqscale.data.azure_loader import (
    LABEL_THRESHOLDS,
    PROCESSED_DIR,
    assign_label,
    compute_app_properties,
)

RESULTS_DIR = Path("results/e0")


def load_processed_apps() -> dict[str, pd.DataFrame]:
    """Load all per-app Parquet files (excluding aggregates and synthetics)."""
    apps = {}
    for path in sorted(PROCESSED_DIR.glob("*.parquet")):
        name = path.stem
        if name.startswith("agg_") or name.startswith("synth_"):
            continue
        apps[name] = pd.read_parquet(path)
    return apps


def build_property_table(apps: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Compute properties for all apps and return as a DataFrame."""
    rows = []
    for app_id, df in apps.items():
        props = compute_app_properties(df)
        props["app_id"] = app_id
        props["label"] = assign_label(props)
        rows.append(props)

    table = pd.DataFrame(rows)
    cols = [
        "app_id", "label", "mean", "std", "cv", "zero_frac",
        "lag1440_ac", "burstiness", "trend_slope", "trend_pvalue",
        "total_invocations",
    ]
    return table[cols].sort_values("label").reset_index(drop=True)


def plot_example_traces(
    apps: dict[str, pd.DataFrame],
    table: pd.DataFrame,
) -> list[Path]:
    """Plot one example trace per label, plus overview plots."""
    paths = []
    labels_seen = set()

    for _, row in table.iterrows():
        label = row["label"]
        if label in labels_seen:
            continue
        labels_seen.add(label)

        app_id = row["app_id"]
        df = apps[app_id]

        fig, ax = plt.subplots(figsize=(14, 4))
        hours = np.arange(len(df)) / 60.0
        ax.plot(hours, df["requests"].values, linewidth=0.3, alpha=0.8)
        ax.set_xlabel("Hours from start")
        ax.set_ylabel("Requests / minute")
        ax.set_title(f"{label.upper()} — {app_id[:16]}...")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()

        path = RESULTS_DIR / f"trace_{label}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        paths.append(path)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Traffic Label Distribution and Properties", fontsize=14)

    label_counts = table["label"].value_counts()
    axes[0, 0].bar(label_counts.index, label_counts.values)
    axes[0, 0].set_title("Apps per Label")
    axes[0, 0].set_ylabel("Count")

    for label_name in table["label"].unique():
        subset = table[table["label"] == label_name]
        axes[0, 1].scatter(subset["cv"], subset["lag1440_ac"], label=label_name, alpha=0.7)
    axes[0, 1].set_xlabel("CV")
    axes[0, 1].set_ylabel("Lag-1440 Autocorrelation")
    axes[0, 1].set_title("CV vs Daily Autocorrelation")
    axes[0, 1].legend()

    axes[1, 0].hist(table["cv"].values, bins=20, edgecolor="black", alpha=0.7)
    axes[1, 0].set_xlabel("Coefficient of Variation")
    axes[1, 0].set_title("CV Distribution")

    axes[1, 1].hist(table["zero_frac"].values, bins=20, edgecolor="black", alpha=0.7)
    axes[1, 1].set_xlabel("Zero Fraction")
    axes[1, 1].set_title("Zero-Minute Fraction Distribution")

    fig.tight_layout()
    path = RESULTS_DIR / "overview.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    paths.append(path)

    return paths


def save_threshold_record() -> None:
    """Record the labelling thresholds used, for reproducibility."""
    path = RESULTS_DIR / "label_thresholds.yaml"
    import yaml

    path.write_text(yaml.dump(LABEL_THRESHOLDS, default_flow_style=False))


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading processed applications...")
    apps = load_processed_apps()
    if not apps:
        print("No processed apps found. Run the preprocessing pipeline first.")
        return

    print(f"Computing properties for {len(apps)} apps...")
    table = build_property_table(apps)

    csv_path = RESULTS_DIR / "traffic_properties.csv"
    table.to_csv(csv_path, index=False)
    print(f"Property table saved to {csv_path}")

    print("\nLabel distribution:")
    for label, count in table["label"].value_counts().items():
        print(f"  {label}: {count}")

    print("\nGenerating plots...")
    plot_paths = plot_example_traces(apps, table)
    for p in plot_paths:
        print(f"  {p}")

    save_threshold_record()
    print(f"\nLabel thresholds recorded in {RESULTS_DIR / 'label_thresholds.yaml'}")

    print(f"\nE0 complete. Results in {RESULTS_DIR}/")


if __name__ == "__main__":
    main()
