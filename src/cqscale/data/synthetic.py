"""
Synthetic per-second traffic generator with controllable predictability.

Generates traces in the same Parquet schema as real data:
    timestamp (datetime64[s]), requests (int64)
but at one-second resolution instead of one-minute.

Parameters:
    base_rate:      Mean requests per second (baseline)
    daily_amplitude: Fraction of base_rate for daily sinusoidal variation
    daily_peak_hour: Hour of day (0-23) when daily traffic peaks
    trend:          Linear trend per day (requests/sec/day)
    noise_type:     "gaussian" or "poisson"
    noise_scale:    Std dev multiplier for gaussian, or rate multiplier for poisson
    spike_prob:     Per-second probability of a spike starting
    spike_magnitude: Multiplier on base_rate during a spike
    spike_duration_s: Duration of each spike in seconds
    duration_days:  Number of days to generate
    seed:           Random seed for reproducibility

Usage:
    from cqscale.data.synthetic import generate_synthetic_trace
    df = generate_synthetic_trace(SyntheticConfig(base_rate=500, ...))
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

PROCESSED_DIR = Path("data/processed")
EPOCH = datetime(2019, 7, 15, 0, 0, 0, tzinfo=timezone.utc)


@dataclass
class SyntheticConfig:
    base_rate: float = 500.0
    daily_amplitude: float = 0.4
    daily_peak_hour: float = 14.0
    trend: float = 0.0
    noise_type: str = "gaussian"
    noise_scale: float = 0.1
    spike_prob: float = 0.0001
    spike_magnitude: float = 5.0
    spike_duration_s: int = 60
    duration_days: int = 14
    seed: int = 42


def generate_synthetic_trace(config: SyntheticConfig) -> pd.DataFrame:
    """
    Generate a per-second synthetic traffic trace.

    Returns DataFrame with columns: timestamp (datetime64[s]), requests (int64).
    """
    rng = np.random.RandomState(config.seed)
    total_seconds = config.duration_days * 86400
    t = np.arange(total_seconds, dtype=np.float64)

    daily_cycle = config.base_rate * config.daily_amplitude * np.sin(
        2 * math.pi * (t / 86400 - config.daily_peak_hour / 24 + 0.25)
    )

    trend_component = config.trend * (t / 86400)

    base = config.base_rate + daily_cycle + trend_component

    if config.noise_type == "gaussian":
        noise = rng.normal(0, config.noise_scale * config.base_rate, size=total_seconds)
    elif config.noise_type == "poisson":
        noise = rng.poisson(config.noise_scale * config.base_rate, size=total_seconds).astype(
            np.float64
        ) - config.noise_scale * config.base_rate
    else:
        raise ValueError(f"Unknown noise_type: {config.noise_type}")

    signal = base + noise

    spike_starts = rng.random(total_seconds) < config.spike_prob
    spikes = np.zeros(total_seconds, dtype=np.float64)
    for idx in np.where(spike_starts)[0]:
        end = min(idx + config.spike_duration_s, total_seconds)
        spikes[idx:end] = config.base_rate * (config.spike_magnitude - 1)

    signal += spikes

    requests = np.maximum(0, np.round(signal)).astype(np.int64)

    timestamps = pd.date_range(
        start=EPOCH.replace(tzinfo=None),
        periods=total_seconds,
        freq="s",
    ).values.astype("datetime64[s]")

    return pd.DataFrame({"timestamp": timestamps, "requests": requests})


def write_synthetic_trace(
    config: SyntheticConfig,
    name: str = "synth_default",
) -> Path:
    """Generate and write a synthetic trace to Parquet."""
    df = generate_synthetic_trace(config)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    path = PROCESSED_DIR / f"{name}.parquet"
    df.to_parquet(path, index=False, engine="pyarrow")
    return path


def generate_standard_traces() -> dict[str, Path]:
    """Generate the standard set of synthetic traces for experiments."""
    traces = {}

    traces["synth_periodic"] = write_synthetic_trace(
        SyntheticConfig(
            base_rate=500, daily_amplitude=0.5, noise_scale=0.05,
            spike_prob=0, seed=100,
        ),
        name="synth_periodic",
    )

    traces["synth_bursty"] = write_synthetic_trace(
        SyntheticConfig(
            base_rate=500, daily_amplitude=0.3, noise_scale=0.3,
            spike_prob=0.001, spike_magnitude=8.0, spike_duration_s=30,
            seed=200,
        ),
        name="synth_bursty",
    )

    traces["synth_trending"] = write_synthetic_trace(
        SyntheticConfig(
            base_rate=300, daily_amplitude=0.3, trend=50.0,
            noise_scale=0.1, spike_prob=0, seed=300,
        ),
        name="synth_trending",
    )

    traces["synth_noisy"] = write_synthetic_trace(
        SyntheticConfig(
            base_rate=500, daily_amplitude=0.1, noise_scale=0.5,
            noise_type="poisson", spike_prob=0.0005, seed=400,
        ),
        name="synth_noisy",
    )

    return traces


if __name__ == "__main__":
    print("Generating standard synthetic traces...")
    paths = generate_standard_traces()
    for name, path in paths.items():
        print(f"  {name} → {path}")
    print("Done.")
