"""Phase 4 tests: statistical analysis functions."""

from __future__ import annotations

# Import from the script module
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from statistical_analysis import (
    bootstrap_ci,
    cliffs_delta,
    compare_policies,
    holm_correction,
    paired_wilcoxon,
)


class TestPairedWilcoxon:
    def test_identical_samples(self):
        x = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
        result = paired_wilcoxon(x, x)
        assert result["p_value"] == 1.0

    def test_clearly_different(self):
        x = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0])
        y = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
        result = paired_wilcoxon(x, y)
        assert result["p_value"] < 0.05

    def test_too_few_nonzero(self):
        x = np.array([1.0, 2.0, 3.0])
        y = np.array([1.0, 2.0, 3.0])
        result = paired_wilcoxon(x, y)
        assert result["p_value"] == 1.0

    def test_returns_n(self):
        x = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
        y = np.array([2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
        result = paired_wilcoxon(x, y)
        assert result["n"] == 7


class TestHolmCorrection:
    def test_single_p(self):
        result = holm_correction([0.03])
        assert len(result) == 1
        assert result[0] == 0.03

    def test_monotone(self):
        raw = [0.01, 0.04, 0.03, 0.001]
        adjusted = holm_correction(raw)
        sorted_adj = sorted(adjusted)
        for i in range(len(sorted_adj) - 1):
            assert sorted_adj[i] <= sorted_adj[i + 1]

    def test_at_least_raw(self):
        raw = [0.01, 0.04, 0.03, 0.001]
        adjusted = holm_correction(raw)
        for r, a in zip(raw, adjusted):
            assert a >= r

    def test_capped_at_one(self):
        raw = [0.5, 0.6, 0.7, 0.8]
        adjusted = holm_correction(raw)
        for a in adjusted:
            assert a <= 1.0

    def test_empty(self):
        assert holm_correction([]) == []

    def test_all_significant_stay_significant(self):
        raw = [0.001, 0.002, 0.003]
        adjusted = holm_correction(raw)
        for a in adjusted:
            assert a < 0.05


class TestCliffsDelta:
    def test_identical(self):
        x = np.array([1.0, 2.0, 3.0])
        result = cliffs_delta(x, x)
        assert result["delta"] == 0.0
        assert result["magnitude"] == "negligible"

    def test_clearly_larger(self):
        x = np.array([10.0, 20.0, 30.0])
        y = np.array([1.0, 2.0, 3.0])
        result = cliffs_delta(x, y)
        assert result["delta"] > 0.5
        assert result["magnitude"] == "large"

    def test_clearly_smaller(self):
        x = np.array([1.0, 2.0, 3.0])
        y = np.array([10.0, 20.0, 30.0])
        result = cliffs_delta(x, y)
        assert result["delta"] < -0.5
        assert result["magnitude"] == "large"

    def test_empty(self):
        result = cliffs_delta(np.array([]), np.array([1.0]))
        assert result["delta"] == 0.0

    def test_magnitude_thresholds(self):
        x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        y = np.array([1.1, 2.1, 3.1, 4.1, 5.1])
        result = cliffs_delta(x, y)
        assert result["magnitude"] in ("negligible", "small")


class TestBootstrapCI:
    def test_zero_diff(self):
        x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        result = bootstrap_ci(x, x, seed=42)
        assert result["mean_diff"] == 0.0
        assert result["ci_lower"] == 0.0
        assert result["ci_upper"] == 0.0

    def test_positive_diff(self):
        x = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
        y = np.array([5.0, 10.0, 15.0, 20.0, 25.0])
        result = bootstrap_ci(x, y, seed=42)
        assert result["mean_diff"] > 0
        assert result["ci_lower"] > 0

    def test_reproducible(self):
        x = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
        y = np.array([2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
        r1 = bootstrap_ci(x, y, seed=42)
        r2 = bootstrap_ci(x, y, seed=42)
        assert r1["ci_lower"] == r2["ci_lower"]
        assert r1["ci_upper"] == r2["ci_upper"]

    def test_ci_contains_mean(self):
        rng = np.random.RandomState(99)
        x = rng.normal(10, 2, 30)
        y = rng.normal(8, 2, 30)
        result = bootstrap_ci(x, y, seed=42)
        assert result["ci_lower"] <= result["mean_diff"] <= result["ci_upper"]

    def test_empty(self):
        result = bootstrap_ci(np.array([]), np.array([]), seed=42)
        assert result["mean_diff"] == 0.0


class TestComparePolicies:
    def _make_summary(self) -> pd.DataFrame:
        rows = []
        for series in ["s1", "s2", "s3", "s4", "s5", "s6", "s7"]:
            rows.append({"policy": "reactive_hpa", "series": series,
                         "total_cost": 100.0, "violation_rate": 0.05})
            rows.append({"policy": "cq_scale", "series": series,
                         "total_cost": 70.0, "violation_rate": 0.03})
            rows.append({"policy": "point_forecast", "series": series,
                         "total_cost": 90.0, "violation_rate": 0.04})
        return pd.DataFrame(rows)

    def test_basic_comparison(self):
        df = self._make_summary()
        result = compare_policies(df, metric="total_cost", baseline="reactive_hpa")
        assert len(result) == 2
        assert "cq_scale" in result["policy"].values
        assert "point_forecast" in result["policy"].values

    def test_has_holm_correction(self):
        df = self._make_summary()
        result = compare_policies(df, metric="total_cost", baseline="reactive_hpa")
        assert "p_value_holm" in result.columns
        for _, row in result.iterrows():
            assert row["p_value_holm"] >= row["p_value_raw"]

    def test_has_effect_size(self):
        df = self._make_summary()
        result = compare_policies(df, metric="total_cost", baseline="reactive_hpa")
        assert "cliffs_delta" in result.columns
        assert "effect_magnitude" in result.columns

    def test_has_bootstrap_ci(self):
        df = self._make_summary()
        result = compare_policies(df, metric="total_cost", baseline="reactive_hpa")
        assert "ci_lower" in result.columns
        assert "ci_upper" in result.columns

    def test_missing_baseline(self):
        df = pd.DataFrame([
            {"policy": "cq_scale", "series": "s1", "total_cost": 70.0},
        ])
        result = compare_policies(df, metric="total_cost", baseline="reactive_hpa")
        assert len(result) == 0
