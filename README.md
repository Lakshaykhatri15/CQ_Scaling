# CQ-Scale: Cost-Calibrated Quantile Autoscaling

**Batch 05 · Dept. of CSE, BMSIT&M · Guide: Prof. Shama H. M.**

Cloud apps must decide how many servers to run as traffic changes. CQ-Scale picks a provisioning quantile using the newsvendor cost ratio τ* = c_u / (c_u + c_o) and calibrates forecast intervals online with Adaptive Conformal Inference (ACI).

## Four Differentiating Axes (vs. BACC)

1. **Cost-ratio quantile selection** — not budget pacing
2. **Systematic delay variation** — sub-minute to 10 minutes
3. **Full Pareto fronts** — not pairwise savings
4. **Predictability analysis** — by workload type

## Setup

```bash
# Install uv if you don't have it
curl -LsSf https://astral.sh/uv/install.sh | sh

# Clone and install
git clone <repo-url> && cd cq-scale
uv sync --all-extras
```

## Run Tests

```bash
uv run pytest
```

## Reproduce Results

### 1. Download and preprocess data

```bash
uv run python scripts/download_azure.py
```

### 2. Generate synthetic traces

```bash
uv run python -c "from cqscale.data.synthetic import generate_standard_traces; generate_standard_traces()"
```

### 3. Run traffic description (E0)

```bash
uv run python scripts/e0_traffic_description.py
```

### 4. Tune policies on validation data

```bash
uv run python scripts/tune_policies.py
```

### 5. Run experiments

```bash
uv run python scripts/e1_forecast_benchmark.py
uv run python scripts/e2_main_comparison.py
uv run python scripts/e3_delay_sensitivity.py
uv run python scripts/e4_cost_billing.py
uv run python scripts/e6_ablation.py
```

### 6. Run statistical analysis

```bash
uv run python scripts/statistical_analysis.py
```

### 7. Generate all figures (single command)

```bash
uv run python scripts/make_figures.py
```

This regenerates all paper figures from `results/` as PDF vectors in
`results/figures/`.

### 8. Copy figures to paper and build

```bash
uv run python scripts/copy_figures.py
cd paper && make
```

## Live Demo

```bash
# Show reactive lag
uv run python scripts/live_demo.py --policy reactive_hpa --speed 15

# Show CQ-Scale anticipating demand
uv run python scripts/live_demo.py --policy cq_scale --speed 15

# Show Oracle (theoretical best)
uv run python scripts/live_demo.py --policy oracle --speed 15
```

## Repository Structure

```
cq-scale/
├── src/cqscale/           Core library
│   ├── data/              Azure loader, synthetic generator, splits
│   ├── forecasting/       SeasonalNaïve, LightGBM, ACI
│   ├── policies/          8 scaling policies (Static → CQ-Scale)
│   ├── simulation/        Simulator, Erlang-C, billing, config
│   └── runner.py          Experiment runner
├── scripts/               Experiment scripts (E0–E6), tuning, stats, figures, demo
├── configs/               SimConfig, splits, aggregates, experiment YAMLs
├── tests/                 175+ tests (Phases 0–4)
├── paper/                 LaTeX source (IEEEtran, 6–8 pages)
├── slides/                Deck outline, demo instructions
├── docs/                  Interfaces, gap statement, literature, hypothesis verdicts
└── results/               Generated: summaries, step data, stats, figures
```

## Experiments

| ID | Question | Hypothesis |
|----|----------|-----------|
| E0 | Traffic description | — |
| E1 | Are forecasts good enough? | H3 input |
| E2 | Best cost–violation trade-off? | H1 |
| E3 | Benefit vs. provisioning delay? | H2 |
| E4 | Cost rule adaptation? | Supports H2 |
| E6 | Which CQ-Scale components matter? | Ablation |

## Release Tags

| Tag | Description | Commit |
|-----|-------------|--------|
| `v0.1-mvp` | E0–E3, E6 complete; paper draft done | _(to be tagged)_ |
| `v1.0-paper` | Number check and clean-clone check pass | _(to be tagged)_ |

## Team

| Member   | Role                                    |
|----------|-----------------------------------------|
| Lakshay  | Simulator, Policies, Experiments, Paper |
| Shashank | Data Pipeline, Forecasting, Literature  |
