"""
Load Azure Functions Trace 2019 invocation-count CSVs into per-application
Parquet files matching the interface in docs/interfaces.md.

Raw CSV layout (from AzureFunctionsDataset2019.md, verified against header):
    HashOwner, HashApp, HashFunction, Trigger, 1, 2, ..., 1440
    - Columns 1..1440 are per-minute invocation counts within the 24h period.
    - Each file covers one day (d01..d14).

Processing steps:
    1. Sum invocations per (HashApp, minute) across all functions in that app.
    2. Build a continuous minute index over all 14 days (20160 minutes).
    3. Fill missing minutes with zero invocations.
    4. Filter: keep apps with >= 1000 total invocations.
    5. Write per-app Parquet: timestamp (datetime64[s]), requests (int64).
    6. Build aggregated workloads by summing selected apps.

Usage:
    uv run python -m cqscale.data.azure_loader
"""

from __future__ import annotations

import random
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
AGG_SELECTION_PATH = Path("configs/aggregate_selections.yaml")

DAYS = 14
MINUTES_PER_DAY = 1440
TOTAL_MINUTES = DAYS * MINUTES_PER_DAY

EPOCH = datetime(2019, 7, 15, 0, 0, 0, tzinfo=timezone.utc)
MIN_INVOCATIONS = 1000
AGG_SEED = 42
AGG_SIZES = [1, 5, 20]


def _load_day_per_app(day: int) -> dict[str, np.ndarray]:
    """
    Load one daily CSV and return {HashApp: 1440-element int array}.

    Groups functions by app and sums their minute columns using numpy,
    avoiding the expensive melt operation.
    """
    path = RAW_DIR / f"invocations_per_function_md.anon.d{day:02d}.csv"
    df = pd.read_csv(path)

    minute_cols = [str(m) for m in range(1, MINUTES_PER_DAY + 1)]
    minute_data = df[minute_cols].fillna(0).values.astype(np.int64)

    app_arrays: dict[str, np.ndarray] = {}
    for app_id, group_idx in df.groupby("HashApp").groups.items():
        idx = group_idx.values if hasattr(group_idx, "values") else list(group_idx)
        app_arrays[app_id] = minute_data[idx].sum(axis=0)

    return app_arrays


def load_all_days() -> dict[str, np.ndarray]:
    """
    Load all 14 daily CSVs and return {HashApp: 20160-element int array}.

    Each app gets a contiguous array of per-minute invocation counts
    over the full 14-day period. Apps not present on a given day get zeros.
    """
    all_apps: dict[str, np.ndarray] = {}

    for day in range(1, DAYS + 1):
        print(f"  Loading day {day:02d}...", flush=True)
        day_data = _load_day_per_app(day)
        offset = (day - 1) * MINUTES_PER_DAY

        for app_id, minute_array in day_data.items():
            if app_id not in all_apps:
                all_apps[app_id] = np.zeros(TOTAL_MINUTES, dtype=np.int64)
            all_apps[app_id][offset:offset + MINUTES_PER_DAY] = minute_array

    return all_apps


def build_app_series(all_apps: dict[str, np.ndarray], app_id: str) -> pd.DataFrame:
    """Build a continuous minute-level series for one app."""
    requests = all_apps[app_id]
    timestamps = pd.date_range(
        start=EPOCH.replace(tzinfo=None),
        periods=TOTAL_MINUTES,
        freq="min",
    ).values.astype("datetime64[s]")

    return pd.DataFrame({
        "timestamp": timestamps,
        "requests": requests,
    })


def filter_apps(all_apps: dict[str, np.ndarray]) -> list[str]:
    """Return app IDs with >= MIN_INVOCATIONS total invocations."""
    return sorted(
        app_id for app_id, arr in all_apps.items()
        if arr.sum() >= MIN_INVOCATIONS
    )


def select_apps(
    all_apps: dict[str, np.ndarray],
    app_ids: list[str],
    target_count: int = 25,
) -> list[str]:
    """
    Select 20-30 apps spanning traffic labels.

    Returns up to target_count apps, balanced across labels where possible.
    If fewer than target_count pass the filter, return all of them.
    """
    if len(app_ids) <= target_count:
        return app_ids

    props = {}
    for app_id in app_ids:
        series = build_app_series(all_apps, app_id)
        props[app_id] = compute_app_properties(series)

    labeled: dict[str, list[str]] = {
        "periodic": [], "trending": [], "bursty": [], "sparse": [],
    }
    for app_id, p in props.items():
        label = assign_label(p)
        if label in labeled:
            labeled[label].append(app_id)

    rng = random.Random(AGG_SEED)
    selected: list[str] = []
    per_label = max(4, target_count // 4)

    for label_name in ["periodic", "trending", "bursty", "sparse"]:
        candidates = labeled[label_name]
        rng.shuffle(candidates)
        selected.extend(candidates[:per_label])

    remaining = [a for a in app_ids if a not in selected]
    rng.shuffle(remaining)
    while len(selected) < target_count and remaining:
        selected.append(remaining.pop(0))

    return sorted(selected)


def compute_app_properties(series: pd.DataFrame) -> dict:
    """Compute E0 properties for one application's time series."""
    requests = series["requests"].values.astype(np.float64)
    n = len(requests)

    mean_val = float(np.mean(requests))
    std_val = float(np.std(requests, ddof=1)) if n > 1 else 0.0
    cv = std_val / mean_val if mean_val > 0 else 0.0

    zero_frac = float(np.sum(requests == 0)) / n if n > 0 else 0.0

    if n > MINUTES_PER_DAY:
        x = requests[MINUTES_PER_DAY:]
        y = requests[:n - MINUTES_PER_DAY]
        if np.std(x) > 0 and np.std(y) > 0:
            lag1440_ac = float(np.corrcoef(x, y)[0, 1])
        else:
            lag1440_ac = 0.0
    else:
        lag1440_ac = 0.0

    daily_means = [
        float(np.mean(requests[d * MINUTES_PER_DAY:(d + 1) * MINUTES_PER_DAY]))
        for d in range(DAYS)
    ]
    if len(daily_means) >= 2:
        x_days = np.arange(len(daily_means), dtype=np.float64)
        trend_slope = float(np.polyfit(x_days, daily_means, 1)[0])
        trend_pvalue = _trend_significance(x_days, daily_means)
    else:
        trend_slope = 0.0
        trend_pvalue = 1.0

    if mean_val > 0 and std_val > 0:
        burstiness = (std_val - mean_val) / (std_val + mean_val)
    else:
        burstiness = 0.0

    return {
        "mean": mean_val,
        "std": std_val,
        "cv": cv,
        "zero_frac": zero_frac,
        "lag1440_ac": lag1440_ac,
        "trend_slope": trend_slope,
        "trend_pvalue": trend_pvalue,
        "burstiness": burstiness,
        "total_invocations": int(np.sum(requests)),
    }


def _trend_significance(x: np.ndarray, y: list[float]) -> float:
    """P-value for linear trend (simple t-test on slope)."""
    from scipy import stats

    result = stats.linregress(x, y)
    return float(result.pvalue)


LABEL_THRESHOLDS = {
    "sparse_zero_frac": 0.30,
    "bursty_cv": 2.0,
    "bursty_burstiness": 0.3,
    "periodic_lag1440_ac": 0.4,
    "trending_pvalue": 0.05,
}


def assign_label(props: dict) -> str:
    """
    Assign a traffic label following the priority order in Phase 1 Section 4.3.

    Order: sparse → bursty → periodic → trending → unlabelled.
    Thresholds are set before E0 is run and recorded in output.
    """
    t = LABEL_THRESHOLDS

    if props["zero_frac"] > t["sparse_zero_frac"]:
        return "sparse"
    if props["cv"] > t["bursty_cv"] or props["burstiness"] > t["bursty_burstiness"]:
        return "bursty"
    if props["lag1440_ac"] > t["periodic_lag1440_ac"]:
        return "periodic"
    if props["trend_pvalue"] < t["trending_pvalue"]:
        return "trending"
    return "unlabelled"


def write_app_parquet(series: pd.DataFrame, app_id: str) -> Path:
    """Write a per-app Parquet file."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    path = PROCESSED_DIR / f"{app_id}.parquet"
    series.to_parquet(path, index=False, engine="pyarrow")
    return path


def build_aggregates(
    all_apps: dict[str, np.ndarray],
    selected_apps: list[str],
) -> dict[int, list[str]]:
    """
    Build aggregated workloads for sizes 1, 5, 20 and all selected apps.
    Returns {size: [app_ids used]}.
    """
    rng = random.Random(AGG_SEED)
    selections: dict[int, list[str]] = {}

    for size in AGG_SIZES:
        if size > len(selected_apps):
            continue
        chosen = rng.sample(selected_apps, size)
        selections[size] = sorted(chosen)

    selections[len(selected_apps)] = sorted(selected_apps)

    timestamps = pd.date_range(
        start=EPOCH.replace(tzinfo=None),
        periods=TOTAL_MINUTES,
        freq="min",
    ).values.astype("datetime64[s]")

    for size, apps in selections.items():
        combined = np.zeros(TOTAL_MINUTES, dtype=np.int64)
        for app_id in apps:
            combined += all_apps[app_id]

        agg_df = pd.DataFrame({
            "timestamp": timestamps,
            "requests": combined,
        })
        agg_df["timestamp"] = agg_df["timestamp"].astype("datetime64[s]")
        path = PROCESSED_DIR / f"agg_{size}.parquet"
        agg_df.to_parquet(path, index=False, engine="pyarrow")
        print(f"  Wrote aggregate of {size} apps → {path}")

    return selections


def save_aggregate_selections(selections: dict[int, list[str]]) -> None:
    """Save the aggregate app selections to YAML."""
    AGG_SELECTION_PATH.parent.mkdir(parents=True, exist_ok=True)
    data = {f"agg_{k}": v for k, v in sorted(selections.items())}
    AGG_SELECTION_PATH.write_text(yaml.dump(data, default_flow_style=False))


def run_pipeline() -> None:
    """Run the full preprocessing pipeline."""
    print("Loading raw Azure data...")
    all_apps = load_all_days()
    print(f"  {len(all_apps)} unique apps found across 14 days")

    print("Filtering applications...")
    passing_apps = filter_apps(all_apps)
    print(f"  {len(passing_apps)} apps with >= {MIN_INVOCATIONS} invocations")

    print("Selecting 20-30 apps across labels...")
    selected = select_apps(all_apps, passing_apps, target_count=25)
    print(f"  Selected {len(selected)} apps")

    print("Writing per-app Parquet files...")
    for app_id in selected:
        series = build_app_series(all_apps, app_id)
        path = write_app_parquet(series, app_id)
        print(f"  {app_id[:12]}... → {path}")

    print("Building aggregates...")
    selections = build_aggregates(all_apps, selected)
    save_aggregate_selections(selections)

    print(f"\nDone. {len(selected)} apps written to {PROCESSED_DIR}/")
    return selected


if __name__ == "__main__":
    run_pipeline()
