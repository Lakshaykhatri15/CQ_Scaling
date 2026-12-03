# BACC Reading Note

**Paper:** Liu, F., Farkiani, B., Li, G., Crowley, P. "BACC: Budget-Aware
Calibration and Control for Horizontal Autoscaling." arXiv:2606.20575v2,
October 2026.

## Summary

BACC is a model-agnostic horizontal autoscaling framework that separates
workload prediction, online forecast calibration, and budget-paced capacity
control. Given a fixed-period SLO with violation budget ε, BACC adjusts a
per-decision risk tolerance a_k: lowering it when violations run ahead of
budget and raising it when budget remains. Forecast calibration uses
split-conformal quantile selection on ratio scores (actual peak / predicted
peak), with the quantile index driven by a_k. A budget ceiling caps a_k
based on remaining budget and an affordable forecast-miss probability.

**Forecasters:** AutoARIMA (primary), Chronos-2 (sensitivity check).
**Service model:** 250 mCPU Go service on Kubernetes, profiled with PAVA.
**Traces:** 5 Azure Functions (14 days each, days 13–14 for evaluation).
**Baselines:** Kubernetes HPA (tuned CPU target), reimplemented OptScaler MPC.
**Metric:** violation rate / mean replicas per (trace, metric, target) cell.

## How CQ-Scale differs on each axis

### 1. Target risk

BACC uses a violation-budget pacer: it starts with a_0 = ε and adjusts a_k
using an asymmetric accumulator (η_tighten = 1.0, η_relax = 0.2) driven by
max(rolling, cumulative) violation rate minus ε. The objective is to track the
budget pace, not to minimise cost at a given risk. The newsvendor cost ratio
does not appear.

**CQ-Scale** selects the provisioning quantile directly from τ* = c_u / (c_u + c_o),
the newsvendor critical fractile. The cost ratio is an explicit input, not
derived from a violation budget. ACI calibrates the forecast interval to
maintain coverage at 1 − τ*, adapting α online.

### 2. Delay variation

BACC assumes a one-minute startup delay matching its simulator. The only
delay experiment (RQ3) raises realised delay to two minutes while BACC keeps
the one-minute assumption. No sub-minute delays and no sweep beyond two
minutes.

**CQ-Scale** sweeps provisioning delay from 0 seconds to 10 minutes (0, 10,
30, 60 s on synthetic traces; 1, 3, 5, 10 min on real and synthetic). This
is a core experiment (E3) that directly tests hypothesis H2.

### 3. Comparison method

BACC reports pairwise tables of (violation rate, mean replicas) per cell.
Savings are stated only where both methods comply. There are no Pareto
fronts, no tuning-grid sweeps across the cost–violation curve.

**CQ-Scale** tunes every policy (including baselines) on a validation grid and
plots full Pareto fronts of cost versus violation rate on the test split.
This shows the entire trade-off surface, not just one operating point.

### 4. Predictability

BACC describes per-trace statistics (CV, P99/P50, autocorrelation, spectral
entropy) but does not analyse how predictability affects the advantage of
prediction-based scaling. Results are per-trace, not grouped by predictability
type.

**CQ-Scale** labels traces as periodic, trending, bursty, or sparse and
reports results broken down by label. Experiment E3 tests whether the
prediction advantage shrinks as predictability falls (H2).

## Shared elements

Both use Adaptive Conformal Inference (Gibbs and Candès) for online
calibration, though applied differently: BACC to budget-pacing error,
CQ-Scale to forecast coverage. Both use Azure Functions 2019 traces.
Calibration alone is not claimed as new by CQ-Scale.

## Key BACC results

- 20/20 primary compliance (5 traces × 2 metrics × 2 targets), vs HPA 16/20,
  OptScaler 12/20.
- Where HPA also complies: 10.7–39.3% replica savings (latency),
  13.5–55.5% (CPU).
- On bursty trace D: BACC complies but uses ~50% more replicas than HPA
  (which does not comply).
- Kubernetes replay: 3/3 compliance on D, HPA 0/3.
- Ablation: prediction + sizing alone fails 10/20; fixed calibration complies
  but wastes 42–100% of budget; pacing reduces replicas up to 35%.

## Limitations noted by BACC authors

- Five traces, not a random sample.
- Single Go service, single node type.
- Kubernetes validation is 1 day × 2 traces × 3 reps.
- OptScaler is a reimplementation (no public code).
- Budget compliance is not guaranteed for every workload.
