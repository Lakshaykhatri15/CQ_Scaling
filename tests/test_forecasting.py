"""Phase 3 tests: forecasters, ACI, format validation, leakage checks."""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from cqscale.forecasting.aci import ACI
from cqscale.forecasting.base import QUANTILE_COLS, REQUIRED_COLS
from cqscale.forecasting.lgbm_model import LightGBMQuantile, _isotonic_fixup
from cqscale.forecasting.seasonal_naive import SeasonalNaive


def _make_minute_series(n_days: int = 10, base_rate: float = 500.0) -> pd.DataFrame:
    """Create a synthetic minute-level series with daily pattern."""
    n_minutes = n_days * 1440
    epoch = datetime(2019, 7, 15)
    timestamps = [epoch + timedelta(minutes=m) for m in range(n_minutes)]
    rng = np.random.RandomState(42)

    t = np.arange(n_minutes, dtype=np.float64)
    daily = base_rate * 0.4 * np.sin(2 * np.pi * (t / 1440 - 14 / 24 + 0.25))
    noise = rng.normal(0, base_rate * 0.05, size=n_minutes)
    values = np.maximum(0, np.round(base_rate + daily + noise)).astype(np.int64)

    return pd.DataFrame({
        "timestamp": pd.to_datetime(timestamps).astype("datetime64[s]"),
        "requests": values,
    })


# ------------------------------------------------------------------ #
# Forecast format and validation
# ------------------------------------------------------------------ #


class TestForecastFormat:
    """Forecast output has correct columns, types, and quantile ordering."""

    def test_seasonal_naive_format(self):
        series = _make_minute_series(5)
        forecaster = SeasonalNaive()
        forecaster.fit(series)

        origin = series["timestamp"].iloc[2 * 1440]
        df = forecaster.predict(pd.Timestamp(origin), horizon=10)

        for col in REQUIRED_COLS:
            assert col in df.columns, f"Missing column: {col}"
        assert len(df) == 10
        assert df["horizon"].dtype == np.int32

    def test_quantile_ordering(self):
        series = _make_minute_series(5)
        forecaster = SeasonalNaive()
        forecaster.fit(series)

        origin = series["timestamp"].iloc[2 * 1440]
        df = forecaster.predict(pd.Timestamp(origin), horizon=5)

        for _, row in df.iterrows():
            prev = -np.inf
            for col in QUANTILE_COLS:
                assert row[col] >= prev, f"Crossing at h={row['horizon']}: {col}"
                prev = row[col]

    def test_non_negative_quantiles(self):
        series = _make_minute_series(5)
        forecaster = SeasonalNaive()
        forecaster.fit(series)

        origin = series["timestamp"].iloc[2 * 1440]
        df = forecaster.predict(pd.Timestamp(origin), horizon=5)

        for col in QUANTILE_COLS:
            assert (df[col] >= 0).all(), f"Negative values in {col}"


# ------------------------------------------------------------------ #
# Leakage check
# ------------------------------------------------------------------ #


class TestLeakageCheck:
    """Forecasts must not contain data after origin + horizon."""

    def test_no_leakage_seasonal_naive(self):
        series = _make_minute_series(5)
        forecaster = SeasonalNaive()
        forecaster.fit(series)

        origin = series["timestamp"].iloc[2 * 1440]
        df = forecaster.predict(pd.Timestamp(origin), horizon=10)

        max_allowed = pd.Timestamp(origin) + timedelta(minutes=10)
        assert (df["timestamp"] <= max_allowed).all()

    def test_leakage_detection(self):
        """The validator catches rows with timestamps after origin + horizon."""
        origin = pd.Timestamp("2019-07-17 00:00:00")
        df = pd.DataFrame({
            "timestamp": [origin + timedelta(minutes=m) for m in range(1, 12)],
            "horizon": list(range(1, 12)),
            **{col: [100.0] * 11 for col in QUANTILE_COLS},
        })
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df["horizon"] = df["horizon"].astype(np.int32)

        forecaster = SeasonalNaive()
        with pytest.raises(ValueError, match="Leakage"):
            forecaster.validate_forecast(df, origin, horizon=10)


# ------------------------------------------------------------------ #
# Isotonic fix-up
# ------------------------------------------------------------------ #


class TestIsotonicFixup:
    def test_no_crossing(self):
        vals = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
        fixed = _isotonic_fixup(vals)
        np.testing.assert_array_equal(vals, fixed)

    def test_crossing_fixed(self):
        vals = np.array([1.0, 3.0, 2.0, 4.0, 3.5, 6.0, 5.0])
        fixed = _isotonic_fixup(vals)
        for i in range(1, len(fixed)):
            assert fixed[i] >= fixed[i - 1]

    def test_zero_crossings_after_fix(self):
        vals = np.array([5.0, 3.0, 4.0, 2.0, 6.0, 1.0, 7.0])
        fixed = _isotonic_fixup(vals)
        for i in range(1, len(fixed)):
            assert fixed[i] >= fixed[i - 1]


# ------------------------------------------------------------------ #
# LightGBM forecaster (quick test with small data)
# ------------------------------------------------------------------ #


class TestLightGBMQuantile:
    def test_fit_predict(self):
        series = _make_minute_series(3, base_rate=200.0)
        forecaster = LightGBMQuantile(n_estimators=10, max_depth=3)
        forecaster.fit(series)

        origin = series["timestamp"].iloc[2 * 1440]
        df = forecaster.predict(pd.Timestamp(origin), horizon=5)

        assert len(df) == 5
        for col in REQUIRED_COLS:
            assert col in df.columns

    def test_quantiles_ordered_after_isotonic(self):
        series = _make_minute_series(3, base_rate=200.0)
        forecaster = LightGBMQuantile(n_estimators=10, max_depth=3)
        forecaster.fit(series)

        origin = series["timestamp"].iloc[2 * 1440]
        df = forecaster.predict(pd.Timestamp(origin), horizon=5)

        for _, row in df.iterrows():
            prev = -np.inf
            for col in QUANTILE_COLS:
                assert row[col] >= prev - 1e-9
                prev = row[col]


# ------------------------------------------------------------------ #
# ACI
# ------------------------------------------------------------------ #


class TestACI:
    def test_initial_level(self):
        aci = ACI(target_alpha=0.1, gamma=0.01)
        assert abs(aci.current_level - 0.9) < 1e-6

    def test_miss_raises_level(self):
        """A miss means we under-provisioned; ACI raises the quantile level."""
        aci = ACI(target_alpha=0.1, gamma=0.01)
        initial = aci.current_level
        aci.update(err=True)
        assert aci.current_level > initial

    def test_hit_lowers_level(self):
        """A hit means we had enough; ACI lowers the quantile level."""
        aci = ACI(target_alpha=0.1, gamma=0.01)
        initial = aci.current_level
        aci.update(err=False)
        assert aci.current_level < initial

    def test_long_run_miss_rate_converges(self):
        """On stationary data, ACI miss rate should converge near target."""
        rng = np.random.RandomState(42)
        aci = ACI(target_alpha=0.1, gamma=0.01)
        for _ in range(2000):
            miss = rng.random() < 0.1
            aci.update(miss)
        assert abs(aci.miss_rate - 0.1) < 0.03

    def test_interpolation(self):
        aci = ACI(target_alpha=0.1)
        quantiles = {
            "q05": 100, "q10": 110, "q25": 130,
            "q50": 150, "q75": 170, "q90": 190, "q95": 200,
        }
        val = aci.interpolate_quantile(quantiles)
        assert 180 <= val <= 200

    def test_level_clamped(self):
        aci = ACI(target_alpha=0.5, gamma=0.5)
        for _ in range(100):
            aci.update(err=True)
        assert aci.current_level >= 0.05
        aci2 = ACI(target_alpha=0.5, gamma=0.5)
        for _ in range(100):
            aci2.update(err=False)
        assert aci2.current_level <= 0.95

    def test_reset(self):
        aci = ACI(target_alpha=0.1, gamma=0.01)
        aci.update(err=True)
        aci.update(err=True)
        aci.reset()
        assert abs(aci.current_level - 0.9) < 1e-6
        assert aci.miss_rate == 0.0
