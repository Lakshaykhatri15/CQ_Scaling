# Gap Statement — CQ-Scale

Recent predictive autoscalers calibrate forecast uncertainty online
(BACC uses ACI-based budget pacing; AAPA uses archetype-aware
uncertainty quantification), but none selects the provisioning quantile
from the economic cost ratio between under- and over-provisioning
(the newsvendor critical fractile τ* = c_u / (c_u + c_o)).
Delay variation is studied only narrowly: BACC tests a single
one-minute mismatch; Liu et al. (2026) decompose delay effects for
LLM serving but do not sweep from sub-minute to ten minutes across
workload types. No paper reports full Pareto fronts of cost versus
SLO violations with tuned baselines; comparisons are pairwise savings
conditional on both methods meeting the target. Finally, only AAPA
breaks results down by workload archetype, but without linking
predictability to the advantage of prediction-based scaling over
reactive rules. CQ-Scale addresses all four gaps: cost-ratio quantile
selection, systematic delay sweeps (0 s to 10 min), Pareto-front
comparisons with tuned reactive and predictive baselines, and
per-type predictability analysis on Azure Functions and synthetic
traces. The literature search (see `literature_table.md`) covered
arXiv with targeted queries and is not exhaustive.
