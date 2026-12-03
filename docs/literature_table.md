# Literature Positioning Table — CQ-Scale

Searches conducted on arXiv, with queries: "quantile autoscaling",
"conformal prediction autoscaling", "billing granularity autoscaling",
"cost-aware predictive autoscaling", "newsvendor cloud scaling",
"predictive autoscaling delay", "FIRM resource management",
"autopilot workload autoscaling". Frozen at start of Phase 1.
The search was not exhaustive; missed papers are possible.

## Four differentiating axes

| Code | Axis | CQ-Scale |
|------|------|----------|
| A | Cost-ratio quantile selection (newsvendor τ*) | Yes |
| B | Systematic delay variation (sub-minute to 10 min) | Yes |
| C | Full Pareto fronts (not pairwise savings) | Yes |
| D | Predictability analysis by workload type | Yes |

## Papers

| # | Title | First author | Year | Venue | A | B | C | D | Link |
|---|-------|-------------|------|-------|---|---|---|---|------|
| 1 | BACC: Budget-Aware Calibration and Control for Horizontal Autoscaling | Liu, F. | 2026 | arXiv (cs.NI) | No (violation-budget pacing) | No (1-min delay, one 2-min mismatch test) | No (pairwise tables) | No (per-trace stats only, no predictability analysis) | arXiv:2606.20575 |
| 2 | Decomposing Predictive Kubernetes Autoscaling for LLM Serving Under Long Startup Delays | Liu, T. | 2026 | CloudCom 2026 | No | Partial (2–10 min startup; delay is the largest factor) | No | Partial (heavy-tailed LLM workloads) | arXiv:2609.20874 |
| 3 | AAPA: Archetype-Aware Predictive Autoscaler with Uncertainty Quantification | Zhang, G. | 2025 | arXiv (cs.DC) | No | No | No (composite index) | Yes (SPIKE, PERIODIC, RAMP, STATIONARY) | arXiv:2507.05653 |
| 4 | ScaleRAN: Runtime for Elastic GPU Resource Management in AI-RAN | Hamard, A. | 2026 | arXiv (cs.NI) | No | No | No | No | arXiv:2610.23072 |
| 5 | InferScale: Kubernetes-Native Predictive Autoscaling for SLO-Aware AI Inference | Huang, W. | 2026 | IEEE CLOUD 2026 | No | Partial (cold-start delay studied) | No | No | arXiv:2610.34006 |
| 6 | COLA: Collective Autoscaling for Cloud Microservices | Sachidananda, V. | 2021 | arXiv | No (cost minimisation under latency target) | No | No | Partial (63 workloads, 5 apps) | arXiv:2112.14845 |
| 7 | FIRM: Intelligent Fine-Grained Resource Management for SLO-Oriented Microservices | Qiu, H. | 2020 | OSDI '20 | No | No | No | No | arXiv:2008.08509 |
| 8 | An Auto-Scaling Approach for Serverless Environments Based on Multi-Expert Consensus | Kashaniyan, M. | 2026 | J. Ambient Intelligence | No (cost-aware, not quantile-based) | No | No | No | arXiv:2607.15511 |
| 9 | Azure Functions Trace 2019 (Shahrad et al.) | Shahrad, M. | 2020 | USENIX ATC '20 | — | — | — | — | Dataset paper |

## Coverage summary

No paper found covers all four axes. The closest competitor is BACC (#1),
which shares the use of ACI-style calibration but differs on every axis
(see `docs/bacc_reading_note.md`). AAPA (#3) is the only paper with
explicit workload-type predictability analysis. Paper #2 is the strongest
on delay variation but does not use a cost-ratio rule or Pareto fronts.

No paper was found for "newsvendor cloud scaling" or "critical fractile
autoscaling" on arXiv. The newsvendor framing for capacity decisions
appears in operations research literature (not cloud-specific) but has
not been applied to online autoscaling with conformal calibration.
