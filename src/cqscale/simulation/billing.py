"""Billing rules for the simulator. Pure functions with no state."""

from __future__ import annotations

import math


def per_second_cost(
    active_seconds: float,
    min_billing_s: int,
    price_per_second: float,
) -> float:
    """Cost of one server for a given active duration under per-second billing.

    Per-second billing with a minimum: a server running for any time less
    than min_billing_s is billed for min_billing_s.
    """
    billed_seconds = max(active_seconds, min_billing_s)
    return billed_seconds * price_per_second


def per_hour_cost(
    active_seconds: float,
    price_per_server_hour: float,
) -> float:
    """Cost of one server under per-hour billing.

    A server stopped before its hour ends is billed for the full hour.
    """
    billed_hours = math.ceil(active_seconds / 3600.0) if active_seconds > 0 else 0
    return billed_hours * price_per_server_hour


def step_cost_per_second(
    active_instances: int,
    step_s: int,
    price_per_second: float,
) -> float:
    """Cost for one simulation step under per-second billing (steady-state).

    This is for servers already past the minimum billing period.
    New/stopped servers are accounted for separately at run end.
    """
    return active_instances * step_s * price_per_second


def step_cost_per_hour(
    active_instances: int,
    step_s: int,
    price_per_second: float,
) -> float:
    """Cost for one simulation step under per-hour billing (steady-state).

    Per-hour rounding is applied at server lifetime level, not per step.
    For step-level accounting we charge the proportional per-second rate;
    the run-level summary corrects for hourly rounding.
    """
    return active_instances * step_s * price_per_second


def compute_server_lifetime_cost(
    start_step: int,
    stop_step: int | None,
    total_steps: int,
    step_s: int,
    billing_granularity: str,
    min_billing_s: int,
    price_per_server_hour: float,
) -> float:
    """Total cost for one server over its lifetime.

    Handles per-second (with minimum) and per-hour billing correctly.
    """
    end = stop_step if stop_step is not None else total_steps
    active_seconds = (end - start_step) * step_s
    price_per_sec = price_per_server_hour / 3600.0

    if billing_granularity == "per_second":
        return per_second_cost(active_seconds, min_billing_s, price_per_sec)
    elif billing_granularity == "per_hour":
        return per_hour_cost(active_seconds, price_per_server_hour)
    else:
        raise ValueError(f"Unknown billing granularity: {billing_granularity}")
