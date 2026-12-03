"""
Phase 1 tests: data pipeline, synthetic generator, splits.

Tests that require downloaded data are marked with pytest.mark.slow
and skipped when data/raw/ is empty.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cqscale.data.azure_loader import (
    TOTAL_MINUTES,
    assign_label,
)
from cqscale.data.splits import SplitConfig
from cqscale.data.synthetic import SyntheticConfig, generate_synthetic_trace

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")

has_raw_data = RAW_DIR.exists() and any(RAW_DIR.glob("*.csv"))
has_processed = PROCESSED_DIR.exists() and any(PROCESSED_DIR.glob("*.parquet"))


# ------------------------------------------------------------------ #
# Synthetic generator tests
# ------------------------------------------------------------------ #


class TestSyntheticDeterminism:
    """Same seed and parameters produce identical output."""

    def test_deterministic(self):
        cfg = SyntheticConfig(base_rate=100, duration_days=1, seed=42)
        df1 = generate_synthetic_trace(cfg)
        df2 = generate_synthetic_trace(cfg)
        pd.testing.assert_frame_equal(df1, df2)

    def test_different_seeds_differ(self):
        cfg1 = SyntheticConfig(base_rate=100, duration_days=1, seed=42)
        cfg2 = SyntheticConfig(base_rate=100, duration_days=1, seed=99)
        df1 = generate_synthetic_trace(cfg1)
        df2 = generate_synthetic_trace(cfg2)
        assert not df1["requests"].equals(df2["requests"])


class TestSyntheticSchema:
    """Output format matches the interface contract."""

    def test_columns(self):
        cfg = SyntheticConfig(base_rate=100, duration_days=1, seed=1)
        df = generate_synthetic_trace(cfg)
        assert list(df.columns) == ["timestamp", "requests"]

    def test_timestamp_dtype(self):
        cfg = SyntheticConfig(base_rate=100, duration_days=1, seed=1)
        df = generate_synthetic_trace(cfg)
        assert df["timestamp"].dtype == np.dtype("datetime64[s]")

    def test_requests_dtype(self):
        cfg = SyntheticConfig(base_rate=100, duration_days=1, seed=1)
        df = generate_synthetic_trace(cfg)
        assert df["requests"].dtype == np.int64

    def test_row_count(self):
        cfg = SyntheticConfig(base_rate=100, duration_days=2, seed=1)
        df = generate_synthetic_trace(cfg)
        assert len(df) == 2 * 86400

    def test_non_negative(self):
        cfg = SyntheticConfig(base_rate=100, duration_days=1, seed=1)
        df = generate_synthetic_trace(cfg)
        assert (df["requests"] >= 0).all()


class TestSyntheticContinuity:
    """Timestamps are contiguous at one-second spacing."""

    def test_no_gaps(self):
        cfg = SyntheticConfig(base_rate=100, duration_days=1, seed=1)
        df = generate_synthetic_trace(cfg)
        diffs = pd.to_datetime(df["timestamp"]).diff().dropna()
        assert (diffs == pd.Timedelta(seconds=1)).all()


class TestSyntheticParameterEffects:
    """Higher noise increases variance; higher trend increases mean over time."""

    def test_noise_increases_variance(self):
        low = generate_synthetic_trace(
            SyntheticConfig(base_rate=500, noise_scale=0.01, duration_days=1, seed=1)
        )
        high = generate_synthetic_trace(
            SyntheticConfig(base_rate=500, noise_scale=0.5, duration_days=1, seed=1)
        )
        assert high["requests"].std() > low["requests"].std()

    def test_trend_increases_mean(self):
        df = generate_synthetic_trace(
            SyntheticConfig(
                base_rate=500, trend=100.0, duration_days=7,
                daily_amplitude=0, noise_scale=0.01, seed=1,
            )
        )
        first_day = df["requests"].iloc[:86400].mean()
        last_day = df["requests"].iloc[-86400:].mean()
        assert last_day > first_day + 50


# ------------------------------------------------------------------ #
# Splits tests
# ------------------------------------------------------------------ #


class TestSplitsConfig:
    """Split configuration is valid."""

    def test_load_default(self):
        cfg = SplitConfig.load()
        assert cfg.train.start_minute == 0
        assert cfg.test.end_minute == 20160

    def test_ranges_disjoint(self):
        cfg = SplitConfig.load()
        assert cfg.ranges_disjoint()

    def test_no_overlap(self):
        cfg = SplitConfig.load()
        assert cfg.train.end_minute <= cfg.validation.start_minute
        assert cfg.validation.end_minute <= cfg.test.start_minute

    def test_covers_14_days(self):
        cfg = SplitConfig.load()
        total = (
            cfg.train.duration_minutes
            + cfg.validation.duration_minutes
            + cfg.test.duration_minutes
        )
        assert total == 20160

    def test_slice_function(self):
        cfg = SplitConfig.load()
        epoch = datetime(2019, 7, 15, 0, 0, 0)
        timestamps = [epoch + timedelta(minutes=m) for m in range(20160)]
        df = pd.DataFrame({
            "timestamp": pd.to_datetime(timestamps).astype("datetime64[s]"),
            "requests": np.ones(20160, dtype=np.int64),
        })

        train = cfg.slice(df, "train")
        val = cfg.slice(df, "validation")
        test = cfg.slice(df, "test")

        assert len(train) == 10080
        assert len(val) == 4320
        assert len(test) == 5760
        assert len(train) + len(val) + len(test) == 20160


# ------------------------------------------------------------------ #
# Label assignment tests
# ------------------------------------------------------------------ #


class TestLabelling:
    """Traffic label assignment follows the documented priority order."""

    def test_sparse_takes_priority(self):
        props = {
            "zero_frac": 0.5, "cv": 3.0, "burstiness": 0.5,
            "lag1440_ac": 0.8, "trend_pvalue": 0.01,
        }
        assert assign_label(props) == "sparse"

    def test_bursty_before_periodic(self):
        props = {
            "zero_frac": 0.1, "cv": 3.0, "burstiness": 0.5,
            "lag1440_ac": 0.8, "trend_pvalue": 0.01,
        }
        assert assign_label(props) == "bursty"

    def test_periodic(self):
        props = {
            "zero_frac": 0.1, "cv": 1.0, "burstiness": 0.1,
            "lag1440_ac": 0.8, "trend_pvalue": 0.5,
        }
        assert assign_label(props) == "periodic"

    def test_trending(self):
        props = {
            "zero_frac": 0.1, "cv": 1.0, "burstiness": 0.1,
            "lag1440_ac": 0.2, "trend_pvalue": 0.01,
        }
        assert assign_label(props) == "trending"

    def test_unlabelled(self):
        props = {
            "zero_frac": 0.1, "cv": 1.0, "burstiness": 0.1,
            "lag1440_ac": 0.2, "trend_pvalue": 0.5,
        }
        assert assign_label(props) == "unlabelled"


# ------------------------------------------------------------------ #
# Tests that require processed data (run after the pipeline)
# ------------------------------------------------------------------ #


@pytest.mark.skipif(not has_processed, reason="No processed data")
class TestProcessedSchema:
    """Every processed file has the correct schema."""

    def test_columns_and_types(self):
        for path in PROCESSED_DIR.glob("*.parquet"):
            if path.stem.startswith("synth_"):
                continue
            df = pd.read_parquet(path)
            assert list(df.columns) == ["timestamp", "requests"], f"Bad columns in {path}"
            assert np.issubdtype(df["timestamp"].dtype, np.datetime64), f"Bad ts dtype in {path}"
            assert df["requests"].dtype == np.int64, f"Bad req dtype in {path}"


@pytest.mark.skipif(not has_processed, reason="No processed data")
class TestProcessedContinuity:
    """Timestamps are contiguous at one-minute spacing."""

    def test_no_gaps_no_duplicates(self):
        for path in PROCESSED_DIR.glob("*.parquet"):
            if path.stem.startswith("agg_") or path.stem.startswith("synth_"):
                continue
            df = pd.read_parquet(path)
            diffs = pd.to_datetime(df["timestamp"]).diff().dropna()
            assert (diffs == pd.Timedelta(minutes=1)).all(), f"Gap in {path}"
            assert len(df) == TOTAL_MINUTES, f"Wrong row count in {path}: {len(df)}"


@pytest.mark.skipif(not has_processed, reason="No processed data")
class TestProcessedNonNegativity:
    """No negative request counts."""

    def test_no_negatives(self):
        for path in PROCESSED_DIR.glob("*.parquet"):
            df = pd.read_parquet(path)
            assert (df["requests"] >= 0).all(), f"Negative requests in {path}"


@pytest.mark.skipif(not has_processed, reason="No processed data")
class TestAggregation:
    """Aggregate of size n equals the sum of its listed applications."""

    def test_aggregate_matches_sum(self):
        import yaml

        sel_path = Path("configs/aggregate_selections.yaml")
        if not sel_path.exists():
            pytest.skip("No aggregate selections file")

        selections = yaml.safe_load(sel_path.read_text())
        for agg_name, app_ids in selections.items():
            agg_path = PROCESSED_DIR / f"{agg_name}.parquet"
            if not agg_path.exists():
                continue

            agg_df = pd.read_parquet(agg_path)

            component_sum = None
            for app_id in app_ids:
                app_path = PROCESSED_DIR / f"{app_id}.parquet"
                if not app_path.exists():
                    pytest.skip(f"Missing component {app_id}")
                app_df = pd.read_parquet(app_path)
                if component_sum is None:
                    component_sum = app_df["requests"].values.copy()
                else:
                    component_sum += app_df["requests"].values

            np.testing.assert_array_equal(
                agg_df["requests"].values,
                component_sum,
                err_msg=f"Aggregate {agg_name} does not match sum of components",
            )
