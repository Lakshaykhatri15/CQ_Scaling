# Hypothesis Verdicts — CQ-Scale

This document records the verdict for each hypothesis after running the
Phase 4 experiments. Each verdict names the supporting results file and
statistical test output.

---

## H1: CQ-Scale reaches a better cost–violation trade-off than reactive and point-forecast policies on regular daily traffic

**Experiment:** E2 (main comparison)

**Evidence:**
- Results: `results/e2_main_comparison/summaries.csv`
- Pareto summary: `results/e2_main_comparison/pareto_summary.csv`
- Statistical test: `results/stats/e2_main_comparison_total_cost.csv`
- Figure: `results/figures/e2_pareto.pdf`

**Statistical test:** Paired Wilcoxon signed-rank (Holm-corrected) comparing
CQ-Scale vs Reactive HPA (cost, matched by series). Cliff's delta for
effect size; 95% bootstrap CI for mean cost difference.

**Verdict:** _To be filled after running E2 on the test range._

- If Holm-corrected p < 0.05 and CQ-Scale cost is lower at ≤ 1% violations:
  **Supported**
- If p ≥ 0.05: "No detectable difference at this sample size"
- If CQ-Scale costs more: **Falsified** (with the observed direction and effect size)

---

## H2: CQ-Scale's advantage grows with provisioning delay and shrinks as predictability falls

**Experiment:** E3 (delay sensitivity)

**Evidence:**
- Results: `results/e3_delay_sensitivity/summaries.csv`
- Advantage data: `results/e3_delay_sensitivity/advantage_over_hpa.csv`
- Statistical test: `results/stats/e3_delay_*_total_cost.csv`
- Figure: `results/figures/e3_advantage_vs_delay.pdf`

**Statistical test:** Paired Wilcoxon per delay level; Cliff's delta.
Trend: cost advantage (%) should increase with delay.

**Verdict:** _To be filled after running E3._

- If advantage increases monotonically (or mostly) with delay: **Supported**
- If advantage is flat or decreasing: **Falsified** (report the shape)
- Partial: "Supported for delays ≥ X minutes; no advantage below"
- For predictability: compare periodic vs bursty vs noisy series

---

## H3: Lower MAE does not always mean lower cost; pinball loss and coverage relate better to cost

**Experiment:** E1 (forecast benchmark) cross-referenced with E2 (main comparison)

**Evidence:**
- E1 results: `results/e1_forecast_benchmark/summaries.csv`
- E1 validation summary: `results/e1_forecast_benchmark/validation_summary.csv`
- E2 results: `results/e2_main_comparison/summaries.csv`

**Method:** Rank forecasters by MAE, by average pinball loss, and by coverage.
Compare these rankings with the cost ranking from E2 for policies using
each forecaster. Report Spearman rank correlation.

**Verdict:** _To be filled after running E1 and E2._

- If MAE ranking ≠ cost ranking but pinball ranking ≈ cost ranking: **Supported**
- If MAE ranking ≈ cost ranking: **Falsified**
- If neither metric predicts cost well: "Neither metric is a reliable cost proxy"

---

## Notes

- All verdicts are based on frozen test-range results. No re-tuning was done
  after seeing test results.
- Non-significant results are reported as "no detectable difference at this
  sample size", not as evidence of equality.
- Effect sizes (Cliff's delta) and 95% bootstrap CIs are reported regardless
  of significance.
- Aggregates share applications and are not independent; this is noted where
  they appear in the statistical tests.
