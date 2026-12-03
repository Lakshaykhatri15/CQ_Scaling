"""Phase 4 tests: experiment runner, make_policy, and run_experiment."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cqscale.policies.base import BasePolicy
from cqscale.runner import make_policy, run_experiment
from cqscale.simulation.config import SimConfig


def _make_trace(n_minutes: int = 100, base_rate: float = 500.0) -> pd.DataFrame:
    """Create a small synthetic minute-level trace."""
    epoch = datetime(2019, 7, 15)
    timestamps = [epoch + timedelta(minutes=m) for m in range(n_minutes)]
    rng = np.random.RandomState(42)
    values = np.maximum(0, np.round(base_rate + rng.normal(0, 50, n_minutes))).astype(np.int64)
    return pd.DataFrame({
        "timestamp": pd.to_datetime(timestamps).astype("datetime64[s]"),
        "requests": values,
    })


class TestMakePolicy:
    """make_policy returns valid BasePolicy instances."""

    def test_static(self):
        cfg = SimConfig()
        policy = make_policy("static", {}, cfg, peak_demand=500.0)
        assert isinstance(policy, BasePolicy)

    def test_oracle(self):
        cfg = SimConfig()
        demand = np.array([100.0, 200.0, 300.0])
        policy = make_policy("oracle", {}, cfg, future_demand=demand)
        assert isinstance(policy, BasePolicy)

    def test_oracle_requires_future_demand(self):
        cfg = SimConfig()
        with pytest.raises(ValueError, match="future_demand"):
            make_policy("oracle", {}, cfg)

    def test_reactive_hpa(self):
        cfg = SimConfig()
        policy = make_policy("reactive_hpa", {"target_utilisation": 0.7}, cfg)
        assert isinstance(policy, BasePolicy)

    def test_reactive_thresholds(self):
        cfg = SimConfig()
        policy = make_policy(
            "reactive_thresholds",
            {"upper_threshold": 0.8, "lower_threshold": 0.3}, cfg,
        )
        assert isinstance(policy, BasePolicy)

    def test_cost_calibrated_reactive(self):
        cfg = SimConfig()
        policy = make_policy("cost_calibrated_reactive", {"tau_star": 0.8}, cfg)
        assert isinstance(policy, BasePolicy)

    def test_point_forecast(self):
        cfg = SimConfig()
        policy = make_policy("point_forecast", {"buffer": 0.2}, cfg)
        assert isinstance(policy, BasePolicy)

    def test_fixed_quantile(self):
        cfg = SimConfig()
        policy = make_policy("fixed_quantile", {"quantile_key": "q90"}, cfg)
        assert isinstance(policy, BasePolicy)

    def test_cq_scale_with_tau(self):
        cfg = SimConfig()
        policy = make_policy("cq_scale", {"tau": 0.8, "gamma": 0.01}, cfg)
        assert isinstance(policy, BasePolicy)

    def test_cq_scale_with_c_u_c_o(self):
        cfg = SimConfig()
        policy = make_policy("cq_scale", {"c_u": 4.0, "c_o": 1.0, "gamma": 0.01}, cfg)
        assert isinstance(policy, BasePolicy)

    def test_unknown_policy(self):
        cfg = SimConfig()
        with pytest.raises(ValueError, match="Unknown"):
            make_policy("nonexistent", {}, cfg)


class TestRunExperiment:
    """run_experiment produces the right output structure."""

    def test_basic_run(self, tmp_path: Path):
        trace = _make_trace(60)
        config = SimConfig(provisioning_delay_s=0, step_s=10)

        policies = {
            "reactive_hpa": {"target_utilisation": 0.7},
        }
        series = {"test_series": trace}

        df = run_experiment(
            experiment_name="test_exp",
            policies=policies,
            series_dict=series,
            config=config,
            include_oracle=True,
            include_static=True,
            output_dir=tmp_path / "test_exp",
        )

        assert len(df) > 0
        assert "policy" in df.columns
        assert "series" in df.columns
        assert "total_cost" in df.columns
        assert "violation_rate" in df.columns
        assert (tmp_path / "test_exp" / "summaries.csv").exists()
        assert (tmp_path / "test_exp" / "run_log.txt").exists()

    def test_oracle_included(self, tmp_path: Path):
        trace = _make_trace(60)
        config = SimConfig(provisioning_delay_s=0, step_s=10)

        policies = {"reactive_hpa": {"target_utilisation": 0.7}}
        series = {"s1": trace}

        df = run_experiment(
            experiment_name="test_oracle",
            policies=policies,
            series_dict=series,
            config=config,
            include_oracle=True,
            include_static=False,
            output_dir=tmp_path / "test_oracle",
        )

        assert "oracle" in df["policy"].values

    def test_config_hash_consistent(self, tmp_path: Path):
        trace = _make_trace(60)
        config = SimConfig(provisioning_delay_s=0, step_s=10)

        policies = {"reactive_hpa": {"target_utilisation": 0.7}}
        series = {"s1": trace}

        df = run_experiment(
            experiment_name="hash_test",
            policies=policies,
            series_dict=series,
            config=config,
            output_dir=tmp_path / "hash_test",
        )

        assert df["config_hash"].nunique() == 1

    def test_step_parquet_written(self, tmp_path: Path):
        trace = _make_trace(30)
        config = SimConfig(provisioning_delay_s=0, step_s=10)

        policies = {"reactive_hpa": {"target_utilisation": 0.7}}
        series = {"s1": trace}

        run_experiment(
            experiment_name="steps_test",
            policies=policies,
            series_dict=series,
            config=config,
            include_oracle=False,
            include_static=False,
            output_dir=tmp_path / "steps_test",
        )

        parquets = list((tmp_path / "steps_test" / "steps").glob("*.parquet"))
        assert len(parquets) >= 1

    def test_multiple_series(self, tmp_path: Path):
        trace1 = _make_trace(30, base_rate=300)
        trace2 = _make_trace(30, base_rate=600)
        config = SimConfig(provisioning_delay_s=0, step_s=10)

        policies = {"reactive_hpa": {"target_utilisation": 0.7}}
        series = {"s1": trace1, "s2": trace2}

        df = run_experiment(
            experiment_name="multi_test",
            policies=policies,
            series_dict=series,
            config=config,
            include_oracle=False,
            include_static=False,
            output_dir=tmp_path / "multi_test",
        )

        assert set(df["series"].unique()) == {"s1", "s2"}

    def test_oracle_zero_delay_zero_violations(self, tmp_path: Path):
        """Oracle with zero delay should have zero violations (key invariant)."""
        trace = _make_trace(60, base_rate=500)
        config = SimConfig(provisioning_delay_s=0, step_s=10, capacity_only=True)

        policies = {}
        series = {"s1": trace}

        df = run_experiment(
            experiment_name="oracle_invariant",
            policies=policies,
            series_dict=series,
            config=config,
            include_oracle=True,
            include_static=False,
            output_dir=tmp_path / "oracle_invariant",
        )

        oracle_rows = df[df["policy"] == "oracle"]
        assert len(oracle_rows) > 0
        assert oracle_rows["violation_rate"].iloc[0] == 0.0
