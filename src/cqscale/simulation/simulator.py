"""Discrete-time cloud simulator with 10-second steps.

Simulates server provisioning, billing, and SLO tracking for
a given traffic trace and scaling policy.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from .billing import compute_server_lifetime_cost, step_cost_per_second
from .config import SimConfig
from .erlang import p95_response_time
from .summary import RunSummary


@dataclass
class ServerRecord:
    """Track when a server was requested and when it becomes active."""

    requested_at: int
    active_at: int
    stopped_at: int | None = None


@dataclass
class StepResult:
    """Output of a single simulation step."""

    step_idx: int
    timestamp: datetime
    demand: float
    target_instances: int
    active_instances: int
    pending_instances: int
    p95_latency: float
    slo_violated: bool
    cost: float
    utilisation: float


class Simulator:
    """Discrete-time cloud simulator.

    Handles provisioning delay, Erlang-C latency, billing rules,
    cooldowns, and SLO violation tracking.
    """

    def __init__(self, config: SimConfig | None = None):
        self.config = config or SimConfig()
        self._trace: np.ndarray | None = None
        self._timestamps: list[datetime] = []
        self._servers: list[ServerRecord] = []
        self._step_idx: int = 0
        self._prev_target: int = 0
        self._results: list[StepResult] = []
        self._last_scale_up_step: int = -9999
        self._last_scale_down_step: int = -9999
        self._csv_writer: csv.DictWriter | None = None
        self._csv_file = None
        self._csv_path: Path | None = None

    def reset(self, trace: pd.DataFrame, config: SimConfig | None = None) -> dict:
        """Load a traffic trace and config, return initial state."""
        if config is not None:
            self.config = config

        cfg = self.config
        self._trace, self._timestamps = self._resample_trace(trace)
        self._step_idx = 0
        self._results = []
        self._last_scale_up_step = -9999
        self._last_scale_down_step = -9999

        self._servers = []
        for _ in range(cfg.min_instances):
            self._servers.append(ServerRecord(requested_at=0, active_at=0))
        self._prev_target = cfg.min_instances

        self._close_csv()

        return self._build_state()

    def step(self, target_instances: int) -> StepResult:
        """Advance one time step with the given scaling decision."""
        cfg = self.config
        idx = self._step_idx
        target_instances = max(target_instances, cfg.min_instances)

        self._apply_scaling(target_instances)

        active = self._count_active(idx)
        pending = self._count_pending(idx)
        active = max(active, cfg.min_instances)

        demand = float(self._trace[idx]) if idx < len(self._trace) else 0.0

        if demand <= 0 or active <= 0:
            p95_lat = 0.0
            slo_violated = False
            utilisation = 0.0
        else:
            rho = demand / (active * cfg.mu)
            if rho >= 1.0:
                p95_lat = float("inf")
                slo_violated = True
            elif cfg.capacity_only:
                p95_lat = 0.0
                slo_violated = False
            else:
                p95_lat = p95_response_time(demand, cfg.mu, active)
                slo_violated = p95_lat > cfg.slo_p95
            utilisation = min(rho, 1.0)

        cost = step_cost_per_second(active, cfg.step_s, cfg.price_per_second)

        ts = self._timestamps[idx] if idx < len(self._timestamps) else (
            self._timestamps[-1] + timedelta(seconds=cfg.step_s)
        )

        result = StepResult(
            step_idx=idx,
            timestamp=ts,
            demand=demand,
            target_instances=target_instances,
            active_instances=active,
            pending_instances=pending,
            p95_latency=p95_lat,
            slo_violated=slo_violated,
            cost=cost,
            utilisation=utilisation,
        )
        self._results.append(result)
        self._write_csv_row(result)
        self._step_idx += 1
        self._prev_target = target_instances

        return result

    def get_state(self) -> dict:
        """Return the current state dict for the policy (past and current only)."""
        return self._build_state()

    def summarise(self) -> RunSummary:
        """Compute aggregate metrics from all recorded steps."""
        if not self._results:
            return RunSummary()

        total_steps = len(self._results)
        violated = sum(1 for r in self._results if r.slo_violated)
        mean_util = float(np.mean([r.utilisation for r in self._results]))
        max_inst = max(r.active_instances for r in self._results)
        mean_inst = float(np.mean([r.active_instances for r in self._results]))

        actions = 0
        for i in range(1, len(self._results)):
            if self._results[i].target_instances != self._results[i - 1].target_instances:
                actions += 1

        total_cost = self._compute_run_cost()

        total_server_seconds = sum(
            r.active_instances * self.config.step_s for r in self._results
        )

        cfg = self.config
        unserved = 0.0
        for r in self._results:
            capacity = r.active_instances * cfg.mu
            if r.demand > capacity:
                unserved += (r.demand - capacity) * cfg.step_s

        return RunSummary(
            total_cost=total_cost,
            total_steps=total_steps,
            violated_steps=violated,
            violation_rate=violated / total_steps if total_steps > 0 else 0.0,
            mean_utilisation=mean_util,
            total_scaling_actions=actions,
            max_instances=max_inst,
            mean_instances=mean_inst,
            total_server_seconds=total_server_seconds,
            unserved_demand=unserved,
        )

    def results_to_dataframe(self) -> pd.DataFrame:
        """Export step-level results as a DataFrame."""
        return pd.DataFrame([
            {
                "step": r.step_idx,
                "timestamp": r.timestamp,
                "demand": r.demand,
                "target_instances": r.target_instances,
                "active_instances": r.active_instances,
                "pending_instances": r.pending_instances,
                "p95_latency": r.p95_latency,
                "slo_violated": r.slo_violated,
                "cost": r.cost,
                "utilisation": r.utilisation,
            }
            for r in self._results
        ])

    def write_results_csv(self, path: str | Path) -> Path:
        """Write per-step results to CSV."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        df = self.results_to_dataframe()
        df.to_csv(path, index=False)
        return path

    def enable_streaming_csv(self, path: str | Path) -> None:
        """Open a CSV file and write rows as the simulation progresses."""
        self._csv_path = Path(path)
        self._csv_path.parent.mkdir(parents=True, exist_ok=True)
        self._csv_file = open(self._csv_path, "w", newline="")
        fieldnames = [
            "step", "timestamp", "demand", "target_instances",
            "active_instances", "pending_instances", "p95_latency",
            "slo_violated", "cost", "utilisation",
        ]
        self._csv_writer = csv.DictWriter(self._csv_file, fieldnames=fieldnames)
        self._csv_writer.writeheader()
        self._csv_file.flush()

    def run(
        self,
        trace: pd.DataFrame,
        policy,
        config: SimConfig | None = None,
        forecast_fn=None,
        csv_path: str | Path | None = None,
        json_path: str | Path | None = None,
    ) -> RunSummary:
        """Run a full simulation: reset, step through trace, write outputs.

        Parameters
        ----------
        trace : pd.DataFrame
            Traffic trace with 'timestamp' and 'requests' columns.
        policy : BasePolicy
            Scaling policy.
        config : SimConfig, optional
            Override config for this run.
        forecast_fn : callable, optional
            Called each step with (state, step_idx) -> forecast dict or None.
        csv_path : path, optional
            Write per-step CSV here.
        json_path : path, optional
            Write summary JSON here.
        """
        state = self.reset(trace, config)

        if csv_path is not None:
            self.enable_streaming_csv(csv_path)

        try:
            for _ in range(self.total_steps):
                state = self.get_state()
                forecast = forecast_fn(state, self._step_idx) if forecast_fn else None
                target = policy.decide(state, forecast)
                self.step(target)
        finally:
            self._close_csv()

        summary = self.summarise()

        if json_path is not None:
            summary.to_json(json_path)

        return summary

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #

    def _resample_trace(
        self, trace: pd.DataFrame,
    ) -> tuple[np.ndarray, list[datetime]]:
        """Convert a trace to per-second demand at step_s resolution."""
        cfg = self.config
        trace = trace.sort_values("timestamp").reset_index(drop=True)

        if len(trace) >= 2:
            dt = (trace["timestamp"].iloc[1] - trace["timestamp"].iloc[0]).total_seconds()
        else:
            dt = 60.0

        if trace.empty:
            return np.array([], dtype=np.float64), []
        if dt <= 0 or cfg.step_s <= 0:
            raise ValueError("Invalid traffic interval")
        if len(trace) > 1 and not (trace["timestamp"].diff().iloc[1:].dt.total_seconds() == dt).all():
            raise ValueError("Traffic timestamps must be regularly spaced")
        counts = trace["requests"].to_numpy(dtype=np.float64)
        if dt >= cfg.step_s and dt % cfg.step_s == 0:
            demands = np.repeat(counts / dt, int(dt / cfg.step_s))
        elif dt < cfg.step_s and cfg.step_s % dt == 0:
            group = int(cfg.step_s / dt)
            if len(counts) % group:
                raise ValueError("Partial simulation step at trace end")
            demands = counts.reshape(-1, group).sum(axis=1) / cfg.step_s
        else:
            raise ValueError("Traffic and simulation intervals must divide evenly")
        timestamps = list(pd.date_range(trace["timestamp"].iloc[0], periods=len(demands), freq=pd.Timedelta(seconds=cfg.step_s)))
        return demands, timestamps

    def _apply_scaling(self, target: int) -> None:
        """Add or remove servers based on the target, respecting cooldowns."""
        cfg = self.config
        idx = self._step_idx
        current_total = self._count_all_alive(idx)

        if target > current_total:
            if idx - self._last_scale_up_step < cfg.cooldown_scale_up_steps:
                return
            for _ in range(target - current_total):
                self._servers.append(
                    ServerRecord(
                        requested_at=idx,
                        active_at=idx + cfg.delay_steps,
                    )
                )
            self._last_scale_up_step = idx
        elif target < current_total:
            if idx - self._last_scale_down_step < cfg.cooldown_scale_down_steps:
                return
            to_remove = current_total - target
            active_servers = [
                (i, s) for i, s in enumerate(self._servers)
                if s.active_at <= idx and s.stopped_at is None
            ]
            active_servers.sort(key=lambda x: x[1].requested_at, reverse=True)
            remaining_active = len(active_servers)
            removed = 0
            for _, server in active_servers:
                if removed >= to_remove:
                    break
                if remaining_active <= cfg.min_instances:
                    break
                server.stopped_at = idx
                removed += 1
                remaining_active -= 1
            if removed > 0:
                self._last_scale_down_step = idx

    def _count_active(self, step_idx: int) -> int:
        return sum(
            1 for s in self._servers
            if s.active_at <= step_idx and (s.stopped_at is None or s.stopped_at > step_idx)
        )

    def _count_pending(self, step_idx: int) -> int:
        return sum(
            1 for s in self._servers
            if s.requested_at <= step_idx < s.active_at
            and (s.stopped_at is None or s.stopped_at > step_idx)
        )

    def _count_all_alive(self, step_idx: int) -> int:
        return self._count_active(step_idx) + self._count_pending(step_idx)

    def _compute_run_cost(self) -> float:
        """Compute total run cost with proper billing rules applied per server."""
        cfg = self.config
        total_steps = len(self._results)
        total = 0.0
        for s in self._servers:
            start = s.active_at
            stop = s.stopped_at if s.stopped_at is not None else total_steps
            if stop <= start:
                if cfg.billing_granularity == "per_second" and cfg.min_billing_s > 0:
                    total += cfg.min_billing_s * cfg.price_per_second
                continue
            total += compute_server_lifetime_cost(
                start_step=start,
                stop_step=stop,
                total_steps=total_steps,
                step_s=cfg.step_s,
                billing_granularity=cfg.billing_granularity,
                min_billing_s=cfg.min_billing_s,
                price_per_server_hour=cfg.price_per_server_hour,
            )
        return total

    def _build_state(self) -> dict:
        idx = self._step_idx
        has_trace = self._trace is not None and idx < len(self._trace)
        demand = float(self._trace[idx]) if has_trace else 0.0
        active = self._count_active(idx) if self._servers else self.config.min_instances

        history = [r.demand for r in self._results[-20:]] if self._results else []

        has_ts = self._timestamps and idx < len(self._timestamps)
        ts = self._timestamps[idx] if has_ts else datetime.now()

        return {
            "current_instances": active,
            "delay_steps": self.config.delay_steps,
            "current_demand": demand,
            "mu": self.config.mu,
            "timestamp": ts,
            "history": history,
        }

    def _write_csv_row(self, result: StepResult) -> None:
        if self._csv_writer is None:
            return
        self._csv_writer.writerow({
            "step": result.step_idx,
            "timestamp": result.timestamp.isoformat(),
            "demand": result.demand,
            "target_instances": result.target_instances,
            "active_instances": result.active_instances,
            "pending_instances": result.pending_instances,
            "p95_latency": result.p95_latency,
            "slo_violated": result.slo_violated,
            "cost": result.cost,
            "utilisation": result.utilisation,
        })
        self._csv_file.flush()

    def _close_csv(self) -> None:
        if self._csv_file is not None:
            self._csv_file.close()
            self._csv_file = None
            self._csv_writer = None

    @property
    def total_steps(self) -> int:
        return len(self._trace) if self._trace is not None else 0
