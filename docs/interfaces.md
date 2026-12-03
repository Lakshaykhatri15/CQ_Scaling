# Interface Agreement — CQ-Scale

Agreed between Lakshay and Shashank, Week 1.

---

## 1. Data Format

One Parquet file per app. Columns:

| Column      | Type              | Description                        |
|-------------|-------------------|------------------------------------|
| `timestamp` | datetime64[s]     | Start of the interval (UTC)        |
| `requests`  | int64             | Total requests in that interval    |

Minute-resolution for Azure traces. Second-resolution for synthetic traffic.

File naming: `data/processed/{app_id}.parquet`

---

## 2. Forecast Format

One Parquet file per app per forecaster. Columns:

| Column      | Type              | Description                              |
|-------------|-------------------|------------------------------------------|
| `timestamp` | datetime64[s]     | The time being predicted                 |
| `horizon`   | int32             | Steps ahead (1 = next interval)          |
| `q05`       | float64           | 5th percentile forecast                  |
| `q10`       | float64           | 10th percentile forecast                 |
| `q25`       | float64           | 25th percentile forecast                 |
| `q50`       | float64           | 50th (median) forecast                   |
| `q75`       | float64           | 75th percentile forecast                 |
| `q90`       | float64           | 90th percentile forecast                 |
| `q95`       | float64           | 95th percentile forecast                 |

File naming: `data/forecasts/{forecaster}/{app_id}.parquet`

---

## 3. Policy Interface

```python
class BasePolicy:
    """All scaling policies implement this interface."""

    def decide(self, state: dict, forecast: dict | None) -> int:
        """
        Given the current state and an optional forecast,
        return the target number of server instances.

        Parameters
        ----------
        state : dict
            - "current_instances": int — servers currently active
            - "current_demand": float — observed requests/sec right now
            - "mu": float — service rate per server (requests/sec)
            - "timestamp": datetime — current simulation time
            - "history": list[float] — recent demand observations

        forecast : dict | None
            None for reactive policies. For predictive policies:
            - "point": float — median (q50) predicted demand
            - "quantiles": dict[str, float] — e.g. {"q05": 400, "q90": 700, ...}
            - "horizon": int — how many steps ahead this covers

        Returns
        -------
        int
            Target number of instances (>= 1).
        """
        raise NotImplementedError
```

---

## 4. Simulator Interface

```python
class Simulator:
    """Discrete-time simulator with 10-second steps."""

    def step(self, target_instances: int) -> dict:
        """
        Advance one time step with the given scaling decision.

        Parameters
        ----------
        target_instances : int
            Desired number of servers (may not be active yet due to delay).

        Returns
        -------
        dict
            - "timestamp": datetime
            - "active_instances": int — servers actually running
            - "demand": float — requests/sec this step
            - "p95_latency": float — estimated p95 response time (Erlang-C)
            - "slo_violated": bool — True if overloaded or p95 > SLO
            - "cost": float — billing cost for this step
            - "utilisation": float — demand / capacity
        """
        raise NotImplementedError

    def reset(self, trace: pd.DataFrame, config: dict) -> dict:
        """Load a traffic trace and config, return initial state."""
        raise NotImplementedError
```

---

## 5. No-Predictor Baseline (Cost-Calibrated Reactive) — Growth Window

The Cost-Calibrated Reactive policy (Policy 5) uses τ\* without a forecaster.
It must be fully defined before any code is written. Decision recorded Week 1.

**Growth window:** The policy measures demand growth over the last `D` minutes,
where `D` is the provisioning delay (the same lookahead the predictive policies
use as their forecast horizon). This ensures a fair comparison: reactive and
predictive policies both respond to the same time horizon.

**Validation history:** The τ\*-quantile of observed demand growth rates is
computed from a rolling window of 3 days of validation data. This window
slides forward but never includes test data.

**Quantile computation:** From the validation history, collect all observed
D-minute demand growth ratios: `r_t = demand(t) / demand(t - D)` (clipped to
`[0.5, 5.0]` to bound outliers). The τ\*-quantile of these ratios gives the
growth factor `g`. The policy provisions:

```
target = ceil(current_demand * g / mu)
```

clamped to `[1, peak_capacity]`.

**Parameters:**
- Growth measurement window: `D` minutes (same as provisioning delay)
- Rolling validation history: 3 days (4,320 minutes at minute resolution)
- Growth ratio clipping: `[0.5, 5.0]`
- τ\* from newsvendor: `c_u / (c_u + c_o)`
