# CQ-Scale: Cost-Calibrated Quantile Autoscaling

**Batch 05 · Dept. of CSE, BMSIT&M · Guide: Prof. Shama H. M.**

Cloud apps must decide how many servers to run as traffic changes. CQ-Scale picks a provisioning quantile using the newsvendor cost ratio and calibrates forecast intervals online with Adaptive Conformal Inference.

## Setup

```bash
# Install uv if you don't have it
curl -LsSf https://astral.sh/uv/install.sh | sh

# Clone and install
git clone <repo-url> && cd cq-scale
uv sync --all-extras
```

## Run tests

```bash
uv run pytest
```

## Team

| Member   | Role                                    |
|----------|-----------------------------------------|
| Lakshay  | Simulator, Policies, Experiments, Paper |
| Shashank | Data Pipeline, Forecasting, Literature  |
