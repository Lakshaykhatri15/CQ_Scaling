# CQ-Scale — Presentation Deck Outline

**14 slides** | Dept. of CSE, BMSIT&M | Guide: Prof. Shama H. M.

---

## Slide 1: Title
- **CQ-Scale: Cost-Calibrated Quantile Autoscaling with Adaptive Conformal Inference**
- Lakshay Khatri, Shashank
- Guide: Prof. Shama H. M.
- Dept. of CSE, BMS Institute of Technology and Management
- 2026–27

---

## Slide 2: The Problem
- Cloud apps must decide how many servers to run as traffic changes
- **Over-provisioning**: wasted money (idle servers)
- **Under-provisioning**: SLO violations (slow responses, dropped requests)
- **Provisioning delay**: 1–10 minutes to start new servers
- Diagram: reactive vs. predictive response to a traffic spike

---

## Slide 3: Research Question and Hypotheses
- **RQ**: Can a cost-calibrated quantile approach improve the cost–violation trade-off?
- **H1**: CQ-Scale reaches a better trade-off than reactive and point-forecast policies on regular daily traffic
- **H2**: The advantage grows with provisioning delay and shrinks with low predictability
- **H3**: Pinball loss predicts cost better than MAE

---

## Slide 4: What Is Already Known (Literature)
- Literature positioning table (4 axes × 8 papers)
- **Gap**: No prior work combines all four axes:
  1. Cost-ratio quantile selection (newsvendor τ*)
  2. Systematic delay variation (0s – 10 min)
  3. Full Pareto fronts (not pairwise savings)
  4. Predictability analysis by workload type
- Closest: BACC (ACI + budget pacing) — differs on all 4 axes

---

## Slide 5: CQ-Scale Method (Part 1)
- **Quantile Forecasting**: SeasonalNaïve + LightGBM quantile regression
  - 7 quantile levels: q05, q10, q25, q50, q75, q90, q95
- **Newsvendor Critical Ratio**:
  - τ* = c_u / (c_u + c_o)
  - Higher c_u/c_o → more conservative provisioning
  - Explicit economic trade-off as an input

---

## Slide 6: CQ-Scale Method (Part 2)
- **Adaptive Conformal Inference (ACI)**:
  - α_{t+1} = α_t + γ(α − err_t)
  - Miss → raise quantile level (more conservative)
  - Hit → lower quantile level (more efficient)
  - Distribution-free, works online
- **Billing-Aware Scale-In**:
  - Per-second (60s minimum) or per-hour billing
  - Hysteresis prevents churn at billing boundaries

---

## Slide 7: Experimental Setup
- **Simulator**: Discrete-time, 10s steps, Erlang-C (M/M/c) queueing
- **Data**: Azure Functions 2019 (14 days, 20–25 apps) + Synthetic (periodic, bursty, trending, noisy)
- **Split**: 7d train / 3d val / 4d test (time-ordered)
- **8 Policies**: Static, Oracle, Tuned HPA, Reactive Thresholds, Cost-Calibrated Reactive, Point Forecast, Fixed Quantile, CQ-Scale
- **Statistics**: Paired Wilcoxon, Holm correction, Cliff's delta, 95% bootstrap CIs

---

## Slide 8: E2 — Main Results (Pareto Front)
- **Figure**: E2 Pareto plot (cost vs. violation rate)
- CQ-Scale: lowest cost among policies meeting 5% violation budget
- Oracle provides lower bound; Static provides upper bound
- Key numbers from `results/e2_main_comparison/pareto_summary.csv`

---

## Slide 9: E2 — Statistical Significance
- Paired Wilcoxon results table
- Cliff's delta effect sizes
- Bootstrap confidence intervals
- Numbers from `results/stats/e2_main_comparison_total_cost.csv`

---

## Slide 10: E3 — Delay Sensitivity
- **Figure**: Advantage over HPA (%) vs. delay (minutes)
- CQ-Scale advantage grows with delay
- At zero delay: reactive HPA is competitive
- At 3–10 min: CQ-Scale's predictive provisioning reduces cost
- Periodic > bursty > noisy (predictability effect)

---

## Slide 11: E6 — Ablation
- **Table/Bar chart**: Three CQ-Scale variants
  1. No cost rule (fixed q90)
  2. No ACI (γ = 0)
  3. No billing-aware scale-in
- Each component contributes to the final result
- Numbers from `results/e6_ablation/ablation_table.csv`

---

## Slide 12: Limitations and Honest Takeaways
- M/M/c model is a simplification — relative trends, not measured latency
- 14 days, one trace — weekly/seasonal patterns not learnable
- Sub-minute conclusions: synthetic only
- No real cloud deployment
- Moderate statistical power (20–30 series)
- Aggregates overlap (not independent)
- **Takeaway**: CQ-Scale helps most when delay is significant and traffic is predictable

---

## Slide 13: Live Demo
- `uv run python scripts/live_demo.py`
- 2-hour synthetic trace with spike
- Switch between HPA, CQ-Scale, and Oracle
- Shows demand, capacity, p95 latency in real time
- **Backup**: recorded video + static E2 Pareto slide

---

## Slide 14: Conclusion and Future Work
- **Key findings**:
  - Cost-ratio quantile selection + ACI calibration = better trade-off
  - Advantage grows with provisioning delay
  - Each component (cost rule, ACI, billing-aware) contributes
- **Future work**:
  - Neural forecasters (LSTM, Chronos)
  - Live Kubernetes validation
  - Spike injection experiments
  - Extend to LLM serving workloads

---

## Slide Content Rule
Every number on a slide appears in the paper with the same value.
Source: `docs/number_check.csv`

## Demo Checklist
- [ ] Run demo on presentation machine
- [ ] Record backup video
- [ ] Test backup slide (static E2 Pareto)
- [ ] Dress rehearsal: full presentation from recorded demo
- [ ] Dress rehearsal: full presentation with live demo
