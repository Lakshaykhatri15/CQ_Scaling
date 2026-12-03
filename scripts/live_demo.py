"""Live demo: replay a synthetic trace showing demand, capacity, and p95 latency.

Replays a 2-hour pre-selected synthetic trace with a clear spike.
Shows demand, active servers, and p95 latency updating over time,
with a switch between Tuned Reactive (HPA), CQ-Scale, and Oracle.

Usage:
    uv run python scripts/live_demo.py [--speed 10] [--policy cq_scale]

For the presentation:
    1. Run with --policy reactive_hpa first (shows reactive lag)
    2. Run with --policy cq_scale (shows predictive provisioning)
    3. Run with --policy oracle (shows theoretical best)
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import numpy as np

from cqscale.data.synthetic import SyntheticConfig, generate_synthetic_trace
from cqscale.policies.cq_scale import CQScalePolicy
from cqscale.policies.oracle import OraclePolicy
from cqscale.policies.reactive_hpa import ReactiveHPA
from cqscale.simulation.config import SimConfig
from cqscale.simulation.simulator import Simulator

DEMO_CONFIG = SyntheticConfig(
    base_rate=500,
    daily_amplitude=0.4,
    daily_peak_hour=14.0,
    noise_scale=0.1,
    spike_prob=0.0005,
    spike_magnitude=6.0,
    spike_duration_s=120,
    duration_days=1,
    seed=777,
)

SIM_CONFIG = SimConfig(
    provisioning_delay_s=180,
    billing_granularity="per_second",
    min_billing_s=60,
    step_s=10,
    mu=100.0,
    slo_p95=0.3,
    min_instances=1,
    seed=42,
)

DEMO_WINDOW_MINUTES = 120
POLICY_COLORS = {
    "reactive_hpa": "#E69F00",
    "cq_scale": "#D55E00",
    "oracle": "#000000",
}


def _make_policy(name: str, future_demand: np.ndarray):
    if name == "reactive_hpa":
        return ReactiveHPA(target_utilisation=0.7)
    elif name == "cq_scale":
        return CQScalePolicy(c_u=4.0, c_o=1.0, gamma=0.01, mu=100.0)
    elif name == "oracle":
        return OraclePolicy(future_demand, SIM_CONFIG)
    else:
        raise ValueError(f"Unknown policy: {name}")


def _resample_to_minute(trace_df):
    """Extract a 2-hour window from the per-second trace, at minute resolution."""
    peak_hour = int(DEMO_CONFIG.daily_peak_hour)
    start_s = (peak_hour - 1) * 3600
    end_s = start_s + DEMO_WINDOW_MINUTES * 60

    window = trace_df.iloc[start_s:end_s].copy()

    n_minutes = DEMO_WINDOW_MINUTES
    minute_df_rows = []
    for m in range(n_minutes):
        chunk = window.iloc[m * 60:(m + 1) * 60]
        if len(chunk) == 0:
            continue
        minute_df_rows.append({
            "timestamp": chunk["timestamp"].iloc[0],
            "requests": int(chunk["requests"].sum()),
        })

    import pandas as pd
    return pd.DataFrame(minute_df_rows)


def run_demo(policy_name: str, speed: int = 10) -> None:
    """Run the live demo with the given policy."""
    print(f"Generating demo trace (seed={DEMO_CONFIG.seed})...")
    full_trace = generate_synthetic_trace(DEMO_CONFIG)

    print(f"Extracting {DEMO_WINDOW_MINUTES}-minute window around peak hour...")
    trace = _resample_to_minute(full_trace)

    print(f"Policy: {policy_name}, Speed: {speed}x, Delay: {SIM_CONFIG.provisioning_delay_s}s")

    sim = Simulator(SIM_CONFIG)
    sim.reset(trace, SIM_CONFIG)
    future_demand = sim._trace

    policy = _make_policy(policy_name, future_demand)

    plt.ion()
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    fig.suptitle(
        f"CQ-Scale Live Demo — {policy_name.replace('_', ' ').title()}"
        f" (delay={SIM_CONFIG.provisioning_delay_s}s)",
        fontsize=14,
    )

    steps_x = []
    demand_y = []
    capacity_y = []
    latency_y = []
    violated_x = []
    violated_lat = []

    color = POLICY_COLORS.get(policy_name, "#333333")
    total_steps = sim.total_steps
    total_cost = 0.0
    violated_count = 0

    for step_idx in range(total_steps):
        state = sim.get_state()
        forecast = None
        target = policy.decide(state, forecast)
        result = sim.step(target)

        steps_x.append(step_idx)
        demand_y.append(result.demand)
        capacity_y.append(result.active_instances * SIM_CONFIG.mu)
        latency_y.append(min(result.p95_latency, 2.0))
        total_cost += result.cost
        if result.slo_violated:
            violated_count += 1
            violated_x.append(step_idx)
            violated_lat.append(min(result.p95_latency, 2.0))

        if step_idx % (speed * 6) == 0 or step_idx == total_steps - 1:
            ax1.clear()
            ax1.fill_between(steps_x, demand_y, alpha=0.3, color="steelblue")
            ax1.plot(steps_x, demand_y, color="steelblue", linewidth=0.8, label="Demand")
            ax1.plot(steps_x, capacity_y, color=color, linewidth=1.5, label="Capacity")
            ax1.set_ylabel("Requests/sec")
            ax1.legend(loc="upper right")
            ax1.set_title("Demand vs Capacity")

            ax2.clear()
            ax2.plot(steps_x, [r * SIM_CONFIG.mu for r in [
                d / (c if c > 0 else 1) for d, c in zip(demand_y, capacity_y)
            ]], color=color, linewidth=1)
            ax2.axhline(y=SIM_CONFIG.mu * 0.7, color="orange", linestyle="--",
                         alpha=0.5, label="70% target")
            ax2.set_ylabel("Utilisation × μ")
            ax2.legend(loc="upper right")
            ax2.set_title("Server Utilisation")

            ax3.clear()
            ax3.plot(steps_x, latency_y, color=color, linewidth=0.8)
            if violated_x:
                ax3.scatter(violated_x, violated_lat, color="red", s=10,
                           zorder=5, label="SLO violated")
            ax3.axhline(y=SIM_CONFIG.slo_p95, color="red", linestyle="--",
                        alpha=0.5, label=f"SLO ({SIM_CONFIG.slo_p95*1000:.0f}ms)")
            ax3.set_ylabel("p95 Latency (s)")
            ax3.set_xlabel("Simulation Step (10s each)")
            ax3.legend(loc="upper right")
            ax3.set_title("p95 Response Time")

            viol_rate = violated_count / (step_idx + 1) * 100
            fig.texts = [t for t in fig.texts if "Cost:" not in t.get_text()]
            fig.text(0.5, 0.01,
                     f"Cost: ${total_cost:.2f}  |  Violations: {violated_count}"
                     f" ({viol_rate:.1f}%)  |  Step: {step_idx}/{total_steps}",
                     ha="center", fontsize=11, style="italic")

            plt.tight_layout(rect=[0, 0.03, 1, 0.95])
            plt.pause(0.001)

    summary = sim.summarise()
    print("\n--- Demo Complete ---")
    print(f"Policy: {policy_name}")
    print(f"Total cost: ${summary.total_cost:.4f}")
    print(f"Violation rate: {summary.violation_rate*100:.2f}%")
    print(f"Mean utilisation: {summary.mean_utilisation*100:.1f}%")
    print(f"Scaling actions: {summary.total_scaling_actions}")

    plt.ioff()
    plt.show()


def main() -> None:
    parser = argparse.ArgumentParser(description="CQ-Scale live demo")
    parser.add_argument("--policy", default="cq_scale",
                        choices=["reactive_hpa", "cq_scale", "oracle"],
                        help="Policy to demonstrate")
    parser.add_argument("--speed", type=int, default=10,
                        help="Update speed multiplier (higher = faster)")
    args = parser.parse_args()

    run_demo(args.policy, args.speed)


if __name__ == "__main__":
    main()
