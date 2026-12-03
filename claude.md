# CQ-Scale — Project Context for Claude Code

## What this project is

CQ-Scale (Cost-Calibrated Quantile Autoscaling) is a cloud computing
mini-project (research) for Dept. of CSE, BMSIT&M, 2026-27. Single executor:
Lakshay. Guide: Prof. Shama H. M.

It is a trace-driven simulation study, not a live deployment. The core idea:
pick a provisioning quantile using the newsvendor cost ratio tau* = c_u /
(c_u + c_o), calibrate forecast intervals online with Adaptive Conformal
Inference (ACI), and account for billing granularity in scale-in decisions.

## The four differentiating axes (vs BACC, the closest competitor)

1. Cost-ratio quantile selection (not budget pacing)
2. Systematic delay variation from sub-minute to 10 minutes
3. Full Pareto fronts (not pairwise savings)
4. Predictability analysis by workload type

## Architecture

```
Traffic data (Azure 2019 + synthetic)
  → Clean & split
  → Prediction model (range forecast)
  → Range correction (ACI)
  → Scaling rule (how many servers)
  → Simulator (delay, latency via Erlang-C, billing)
  → Results & comparison
```

## Key technical details

- Simulator: discrete-time, 10-second steps, Erlang-C (M/M/c) queueing
  via numerically stable Erlang-B recursion
- ACI update: alpha_{t+1} = alpha_t + gamma * (alpha - err_t)
- Newsvendor critical ratio: tau* = c_u / (c_u + c_o)
- p95 response time: T_{p95} = (1/mu) + P_wait * ln(20 * P_wait) / (c*mu - lambda)
  when P_wait > 0 and rho < 1; infinity when rho >= 1
- SLO: p95 response time <= 300 ms
- Service rate: mu = 100 rps per server
- Azure data stored as invocations/minute; conversion to rps (÷60) in simulator

## Eight policies

1. Static (peak provisioning) — upper reference
2. Oracle (future knowledge, same delay as others) — lower reference
3. Tuned Reactive / HPA — core baseline
4. Reactive thresholds — optional reference
5. Cost-Calibrated Reactive (no-predictor cost rule) — core baseline
6. Point-Forecast Predictive (prediction + fixed buffer) — core baseline
7. Predictive fixed quantile (e.g. q90, no cost rule) — ablation reference
8. CQ-Scale — proposed method

## Forecasters

- SeasonalNaive: value at t-1440, quantiles from empirical residuals
- LightGBM quantile regression: lag features, rolling stats, one model per quantile
- AutoETS (statsforecast): include if time allows (Decision D7)

## Experiments

- E0: Traffic description (labels: periodic, trending, bursty, sparse)
- E1: Forecast benchmark (MAE, MASE, pinball loss, coverage)
- E2: Main comparison (all policies, test split, Pareto fronts) — H1
- E3: Delay sensitivity (0s to 10 min sweep) — H2
- E6: Ablation (remove cost rule, ACI, or billing-aware scale-in) — component contribution
- E4: Cost ratio and billing (short form)
- E5, E7, E9: optional, only after v0.1-mvp

## Hypotheses

- H1: CQ-Scale reaches a better cost-vs-violation trade-off than reactive and
  point-forecast policies on regular daily traffic
- H2: Its advantage grows with provisioning delay and shrinks as predictability falls
- H3: Lower MAE does not always mean lower cost; pinball loss and coverage
  relate better

## Data

- Azure Functions Trace 2019 (Shahrad et al., USENIX ATC 2020): per-minute,
  14 days, 20-30 selected apps
- Synthetic traffic: per-second, controllable predictability
- Split: 7 days train / 3 days validation / 4 days test (time-ordered)
- Confirmation apps held out entirely

## Build phases (SRE roadmap)

- P0 Setup (M0) ✅ DONE — repo, interfaces, literature, gap statement
- P1 Data pipeline (M1) — download, preprocess, splits, E0
- P2 Simulator (M1.5, M2) — partially done (Erlang-C, simulator, Static, Oracle)
- P3 Forecasts and policies (M3) — forecasters, ACI, all policies, tuning
- P4 Experiments (M4) — E1, E2, E3, E4, E6, statistics
- P5 Paper and release (M5, M6) — paper, slides, demo, tags

## Repo layout

```
cq-scale/
├── pyproject.toml, uv.lock, .gitignore, README.md, CLAUDE.md
├── .github/workflows/ci.yml
├── docs/          interfaces.md, gap_statement.md, literature_table.md,
│         