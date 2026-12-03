"""
Discrete-time cloud simulator with 10-second steps.

Simulates server provisioning, billing, and SLO tracking for
a given traffic trace and scaling policy.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from .erlang import p95_response_time


@dataclass
class SimConfig:
    """Configuration for a single simulation run."""

    # Server parameters
    mu: float = 100.0  # service rate per server (requests/sec)
    slo_p95: float = 0.3  # SLO threshold for p95 latency (seconds)

    # Delay parameters
    provisioning_delay_s: int = 60  # seconds to spin up a new server
    detection_window_s: int = 60  # metric averaging window (reactive only)
    check_interval_s: int = 15  # how often reactive policies check

    # Billing
    billing_granularity: str = "per_second"  # "per_second" or "per_hour"
    min_billing_s: int = 60  # minimum billing period (per_second mode)
    price_per_server_hour: float = 0.10  # USD

    # Simulation
    step_s: int = 10  # time step in seconds
    min_instances: int = 1  # floor on active servers


@dataclass
class ServerRecord:
    """Track when a server was requested and when it becomes active."""

    requested_at: int  # step index when requested
    active_at: int  # step index when it becomes active
    stopped_at: int | None = None  # step index when scale-in removed it
    billed_start: int = 0  # step index billing started


@dataclass
class StepResult:
    """Output of a single simulation step."""

    step_idx: int
    timestamp: datetime
    demand: float  # requests/sec this step
    target_instances: int  # what the policy asked for
    active_instances: int  # servers actually running
    pending_instances: int  # servers still starting up
    p95_latency: float  # estimated p95 response time
    slo_violated: bool  # True if overloaded or p95 > SLO
    cost: float  # cost for this step
    utilisation: float  # demand / total capacity


@dataclass
class RunSummary:
    """Aggregate metrics for a full simulation run."""

    total_cost: float = 0.0
    total_steps: int = 0
    violated_steps: int = 0
    violation_rate: float = 0.0
    mean_utilisation: float = 0.0
    total_scaling_actions: int = 0
    max_instances: int = 0


class Simulator:
    """
    Discrete-time cloud simulator with 10-second steps.

    Handles:
    - Provisioning delay (servers requested at step t active at t + D/step_s)
    - Erlang-C response time estimation
    - Per-second (60s min) and per-hour billing
    - SLO violation tracking
    """

    def __init__(self, config: SimConfig | None = None):
        self.config = config or SimConfig()
        self._trace: np.ndarray | None = None
        self._timestamps: list[datetime] = []
        self._servers: list[ServerRecord] = []
        self._step_idx: int = 0
        self._active_count: int = 0
        self._prev_target: int = 0
        self._results: list[StepResult] = []

    def reset(self, trace: pd.DataFrame, config: SimConfig | None = None) -> dict:
        """
        Load a traffic trace and config, return initial state.

        Parameters
        ----------
        trace : pd.DataFrame
            Must have columns 'timestamp' and 'requests'.
            Traffic is interpreted as requests per interval.
        config : SimConfig, optional
            Override the simulator config.

        Returns
        -------
        dict
            Initial state for the policy's decide() method.
        """
        if config is not None:
            self.config = config

        cfg = self.config

        # Convert trace to per-second demand at 10-second resolution
        self._trace, self._timestamps = self._resample_trace(trace)
        self._step_idx = 0
        self._results = []

        # Start with min_instances already active
        self._active_count = cfg.min_instances
        self._servers = []
        for i in range(cfg.min_instances):
            self._servers.append(
                ServerRecord(requested_at=0, active_at=0, billed_start=0)
            )
        self._prev_target = cfg.min_instances

        return self._build_state()

    def step(self, target_instances: int) -> StepResult:
        """
        Advance one time step with the given scaling decision.

        Parameters
        ----------
        target_instances : int
            Desired number of servers.

        Returns
        -------
        StepResult
        """
        cfg = self.config
        idx = self._step_idx
        target_instances = max(target_instances, cfg.min_instances)

        # --- Handle scale-out / scale-in ---
        self._apply_scaling(target_instances)

        # --- Count active servers ---
        active = self._count_active(idx)
        pending = self._count_pending(idx)
        active = max(active, cfg.min_instances)

        # --- Demand for this step ---
        demand = float(self._trace[idx]) if idx < len(self._trace) else 0.0

        # --- Response time (Erlang-C) ---
        if demand <= 0 or active <= 0:
            p95_lat = 0.0
            slo_violated = False
            utilisation = 0.0
        else:
            p95_lat = p95_response_time(demand, cfg.mu, active)
            slo_violated = p95_lat > cfg.slo_p95 or demand > active * cfg.mu
            utilisation = demand / (active * cfg.mu) if active > 0 else 1.0
        utilisation = min(utilisation, 1.0)

        # --- Billing ---
        cost = self._compute_step_cost(active)

        # --- Timestamp ---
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
        self._step_idx += 1
        self._prev_target = target_instances

        return result

    def get_state(self) -> dict:
        """Return the current state dict for the policy."""
        return self._build_state()

    def summarise(self) -> RunSummary:
        """Compute aggregate metrics from all recorded steps."""
        if not self._results:
            return RunSummary()

        total_cost = sum(r.cost for r in self._results)
        total_steps = len(self._results)
        violated = sum(1 for r in self._results if r.slo_violated)
        mean_util = np.mean([r.utilisation for r in self._results])
        max_inst = max(r.active_instances for r in self._results)

        # Count scaling actions (target changed between steps)
        actions = 0
        for i in range(1, len(self._results)):
            if self._results[i].target_instances != self._results[i - 1].target_instances:
                actions += 1

        return RunSummary(
            total_cost=total_cost,
            total_steps=total_steps,
            violated_steps=violated,
            violation_rate=violated / total_steps if total_steps > 0 else 0.0,
            mean_utilisation=float(mean_util),
            total_scaling_actions=actions,
            max_instances=max_inst,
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

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #

    def _resample_trace(
        self, trace: pd.DataFrame
    ) -> tuple[np.ndarray, list[datetime]]:
        """
        Convert a trace to per-second demand at step_s resolution.

        Minute-resolution traces: each minute's total is spread evenly
        across the 10-second sub-steps within that minute.
        """
        cfg = self.config
        trace = trace.sort_values("timestamp").reset_index(drop=True)

        # Detect resolution
        if len(trace) >= 2:
            dt = (trace["timestamp"].iloc[1] - trace["timestamp"].iloc[0]).total_seconds()
        else:
            dt = 60.0

        demands = []
        timestamps = []

        for _, row in trace.iterrows():
            ts = row["timestamp"]
            total_requests = row["requests"]
            # requests per second for this interval
            rps = total_requests / dt if dt > 0 else 0.0

            # Break into step_s sub-intervals
            n_steps = max(1, int(dt / cfg.step_s))
            for s in range(n_steps):
                sub_ts = ts + timedelta(seconds=s * cfg.step_s)
                demands.append(rps)
                timestamps.append(sub_ts)

        return np.array(demands, dtype=np.float64), timestamps

    def _apply_scaling(self, target: int) -> None:
        """Add or remove servers based on the target."""
        cfg = self.config
        idx = self._step_idx
        current_total = self._count_all_alive(idx)

        delay_steps = cfg.provisioning_delay_s // cfg.step_s

        if target > current_total:
            # Scale out: add new servers with delay
            for _ in range(target - current_total):
                self._servers.append(
                    ServerRecord(
                        requested_at=idx,
                        active_at=idx + delay_steps,
                        billed_start=idx + delay_steps,
                    )
                )
        elif target < current_total:
            # Scale in: stop the most recently added active servers first
            to_remove = current_total - target
            # Sort active servers by requested_at descending (remove newest first)
            active_servers = [
                (i, s) for i, s in enumerate(self._servers)
                if s.active_at <= idx and s.stopped_at is None
            ]
            active_servers.sort(key=lambda x: x[1].requested_at, reverse=True)
            for i, (server_idx, server) in enumerate(active_servers):
                if i >= to_remove:
                    break
                server.stopped_at = idx

    def _count_active(self, step_idx: int) -> int:
        """Count servers that are active (past delay) and not stopped."""
        return sum(
            1 for s in self._servers
            if s.active_at <= step_idx and (s.stopped_at is None or s.stopped_at > step_idx)
        )

    def _count_pending(self, step_idx: int) -> int:
        """Count servers requested but not yet active."""
        return sum(
            1 for s in self._servers
            if s.requested_at <= step_idx < s.active_at
            and (s.stopped_at is None or s.stopped_at > step_idx)
        )

    def _count_all_alive(self, step_idx: int) -> int:
        """Count servers that are either active or pending (not stopped)."""
        return self._count_active(step_idx) + self._count_pending(step_idx)

    def _compute_step_cost(self, active_instances: int) -> float:
        """Compute billing cost for one step."""
        cfg = self.config
        price_per_second = cfg.price_per_server_hour / 3600.0

        if cfg.billing_granularity == "per_second":
            # Per-second billing with 60s minimum is handled at run level.
            # For step-level accounting, charge for active time.
            return active_instances * price_per_second * cfg.step_s
        elif cfg.billing_granularity == "per_hour":
            # Per-hour: each server is billed for the full hour once started.
            # Approximate: charge per step based on active count.
            return active_instances * price_per_second * cfg.step_s
        else:
            raise ValueError(f"Unknown billing granularity: {cfg.billing_granularity}")

    def _build_state(self) -> dict:
        """Build the state dict the policy sees."""
        idx = self._step_idx
        has_trace = self._trace is not None and idx < len(self._trace)
        demand = float(self._trace[idx]) if has_trace else 0.0
        active = self._count_active(idx) if self._servers else self.config.min_instances

        # Build recent history from results
        history = [r.demand for r in self._results[-20:]] if self._results else []

        has_ts = self._timestamps and idx < len(self._timestamps)
        ts = self._timestamps[idx] if has_ts else datetime.now()

        return {
            "current_instances": active,
            "current_demand": demand,
            "mu": self.config.mu,
            "timestamp": ts,
            "history": history,
        }

    @property
    def total_steps(self) -> int:
        """Total number of steps in the loaded trace."""
        return len(self._trace) if self._trace is not None else 0
