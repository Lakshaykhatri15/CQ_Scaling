"""
Erlang-C (M/M/c) queueing model with numerically stable Erlang-B recursion.

Used to estimate p95 response time given arrival rate, service rate,
and number of servers.
"""

import math


def erlang_b(c: int, offered_load: float) -> float:
    """
    Compute Erlang-B blocking probability using the stable recursion.

    B(0, A) = 1
    B(n, A) = (A * B(n-1, A)) / (n + A * B(n-1, A))

    Parameters
    ----------
    c : int
        Number of servers.
    offered_load : float
        Offered load A = arrival_rate / service_rate.

    Returns
    -------
    float
        Blocking probability.
    """
    if c < 0:
        raise ValueError("c must be non-negative")
    if offered_load < 0:
        raise ValueError("offered_load must be non-negative")

    b = 1.0  # B(0, A)
    for n in range(1, c + 1):
        b = (offered_load * b) / (n + offered_load * b)
    return b


def erlang_c(c: int, offered_load: float) -> float:
    """
    Compute Erlang-C wait probability using the Erlang-B recursion.

    P_wait = c * B(c, A) / (c - A * (1 - B(c, A)))

    Parameters
    ----------
    c : int
        Number of servers (must be > offered_load for stability).
    offered_load : float
        Offered load A = arrival_rate / service_rate.

    Returns
    -------
    float
        Probability that an arriving request must wait.
    """
    if c <= 0:
        raise ValueError("c must be positive")
    if offered_load < 0:
        raise ValueError("offered_load must be non-negative")
    if offered_load >= c:
        # System is overloaded; wait probability is effectively 1
        return 1.0

    b_c = erlang_b(c, offered_load)
    denominator = c - offered_load * (1.0 - b_c)
    if denominator <= 0:
        return 1.0
    return (c * b_c) / denominator


def p95_response_time(
    arrival_rate: float,
    service_rate: float,
    c: int,
    slo_target: float | None = None,
) -> float:
    """
    Estimate the p95 response time for an M/M/c queue.

    T_p = (1/mu) + P_wait * (1 / (c*mu - lambda)) * (-ln(1 - p)) / (1 - P_wait*(1-p))

    Simplified: for p95, we use the standard M/M/c percentile formula.

    For the M/M/c queue, the CDF of response time T is:
        P(T <= t) = 1 - P_wait * exp(-(c*mu - lambda)*t) * ...

    Corrected approximation (accounts for P_wait < 1):
        T_p95 = (1/mu) + P_wait * ln(20 * P_wait) / (c*mu - lambda)

    when P_wait > 0 and rho < 1. The earlier ln(20) form is only
    correct when P_wait = 1.

    Parameters
    ----------
    arrival_rate : float
        Requests per second (lambda).
    service_rate : float
        Requests per second per server (mu).
    c : int
        Number of active servers.

    Returns
    -------
    float
        Estimated p95 response time in seconds.
        Returns float('inf') if the system is overloaded.
    """
    if c <= 0 or service_rate <= 0:
        return float("inf")

    offered_load = arrival_rate / service_rate

    if offered_load >= c:
        return float("inf")

    mean_service_time = 1.0 / service_rate
    p_wait = erlang_c(c, offered_load)
    excess_capacity = c * service_rate - arrival_rate

    if excess_capacity <= 0:
        return float("inf")

    if p_wait < 1e-12:
        return mean_service_time

    ln_term = math.log(20.0 * p_wait)
    if ln_term <= 0:
        return mean_service_time

    wait_component = p_wait * ln_term / excess_capacity
    return mean_service_time + wait_component
