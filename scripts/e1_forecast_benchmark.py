"""E1: Forecast benchmark — accuracy tables.

MAE, MASE, pinball loss, coverage on validation; test range reported.
Reads configs/experiment_e1.yaml.

Usage:
    uv run python scripts/e1_forecast_benchmark.py
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from cqscale.data.splits import SplitConfig
from cqscale.forecasting.base import QUANTILE_COLS, QUANTILE_LEVELS
from cqscale.forecasting.lgbm_model import LightGBMQuantile
from cqscale.forecasting.seasonal_naive import SeasonalNaive

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)

PROCESSED_DIR = Path("data/processed")
RESULTS_DIR = Path("results/e1_forecast_benchmark")
CONFIG_PATH = Path("configs/experiment_e1.yaml")


def _load_config() -> dict:
    return yaml.safe_load(CONFIG_PATH.read_text())


def _make_forecaster(name: str):
    if name == "seasonal_naive":
        return SeasonalNaive()
    elif name == "lightgbm":
        return LightGBMQuantile(n_estimators=100, max_depth=5)
    else:
        raise ValueError(f"Unknown forecaster: {name}")


def _mae(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.mean(np.abs(actual - predicted)))


def _mase(actual: np.ndarray, predicted: np.ndarray, season: int = 1440) -> float:
    naive_errors = np.abs(actual[season:] - actual[:-season])
    scale = np.mean(naive_errors) if len(naive_errors) > 0 else 1.0
    if scale < 1e-10:
        scale = 1.0
    return float(np.mean(np.abs(actual - predicted)) / scale)


def _pinball_loss(actual: np.ndarray, quantile_preds: np.ndarray, tau: float) -> float:
    errors = actual - quantile_preds
    loss = np.where(errors >= 0, tau * errors, (tau - 1) * errors)
    return float(np.mean(loss))


def _coverage(actual: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    covered = (actual >= lower) & (actual <= upper)
    return float(np.mean(covered))


def evaluate_forecaster(
    forecaster_name: str,
    series_df: pd.DataFrame,
    split_cfg: SplitConfig,
    horizons: list[int],
    eval_split: str = "validation",
) -> list[dict]:
    """Evaluate one forecaster on one series across horizons."""
    train_df = split_cfg.slice(series_df, "train")
    eval_df = split_cfg.slice(series_df, eval_split)

    if len(train_df) < 2000 or len(eval_df) < 100:
        return []

    forecaster = _make_forecaster(forecaster_name)
    forecaster.fit(train_df)
    # Model parameters remain frozen; only observed history advances.
    history = series_df[series_df["timestamp"] < eval_df["timestamp"].iloc[-1] + pd.Timedelta(minutes=1)]
    forecaster._data = history[["timestamp", "requests"]].sort_values("timestamp").reset_index(drop=True)
    train_values = train_df["requests"].to_numpy(dtype=np.float64)
    scale = np.mean(np.abs(train_values[1440:] - train_values[:-1440]))

    results = []
    eval_values = eval_df["requests"].values.astype(np.float64)
    eval_timestamps = eval_df["timestamp"].values

    for horizon in horizons:
        actuals = []
        point_preds = []
        quantile_preds = {col: [] for col in QUANTILE_COLS}

        step = max(1, horizon)
        for i in range(0, len(eval_df) - horizon, step):
            origin = pd.Timestamp(eval_timestamps[i])
            actual = eval_values[i + horizon]

            try:
                fc = forecaster.predict(origin, horizon=horizon)
            except (ValueError, RuntimeError):
                continue

            if len(fc) < horizon:
                continue

            row = fc.iloc[horizon - 1]
            actuals.append(actual)
            point_preds.append(row["q50"])
            for col in QUANTILE_COLS:
                quantile_preds[col].append(row[col])

        if len(actuals) < 10:
            continue

        actuals_arr = np.array(actuals)
        point_arr = np.array(point_preds)

        mae = _mae(actuals_arr, point_arr)
        mase = mae / scale if scale > 1e-10 else float("nan")

        pinball_scores = {}
        for col, tau in zip(QUANTILE_COLS, QUANTILE_LEVELS):
            q_arr = np.array(quantile_preds[col])
            pinball_scores[f"pinball_{col}"] = _pinball_loss(actuals_arr, q_arr, tau)
        avg_pinball = float(np.mean(list(pinball_scores.values())))

        lower = np.array(quantile_preds["q05"])
        upper = np.array(quantile_preds["q95"])
        cov_90 = _coverage(actuals_arr, lower, upper)

        lower_25 = np.array(quantile_preds["q25"])
        upper_75 = np.array(quantile_preds["q75"])
        cov_50 = _coverage(actuals_arr, lower_25, upper_75)

        result = {
            "forecaster": forecaster_name,
            "horizon": horizon,
            "split": eval_split,
            "n_samples": len(actuals),
            "mae": mae,
            "mase": mase,
            "avg_pinball": avg_pinball,
            "coverage_90": cov_90,
            "coverage_50": cov_50,
            **pinball_scores,
        }
        results.append(result)

    return results


def main() -> None:
    cfg = _load_config()
    split_cfg = SplitConfig.load()

    horizons = cfg.get("horizons", [1, 3, 5, 10])
    forecasters = cfg.get("forecasters", ["seasonal_naive", "lightgbm"])

    all_results = []

    app_files = sorted(PROCESSED_DIR.glob("*.parquet"))
    if not app_files:
        logger.warning("No processed data found. Run the data pipeline first.")
        return

    for path in app_files:
        series_id = path.stem
        logger.info(f"Loading {series_id}...")
        series_df = pd.read_parquet(path).sort_values("timestamp").reset_index(drop=True)
        if series_id.startswith("synth_"):
            total = series_df["requests"].sum()
            series_df = series_df.set_index("timestamp").resample("1min")["requests"].sum().reset_index()
            assert series_df["requests"].sum() == total
        if not series_df["timestamp"].diff().iloc[1:].eq(pd.Timedelta(minutes=1)).all():
            raise ValueError(f"Non-minute trace: {series_id}")

        for fc_name in forecasters:
            logger.info(f"  Evaluating {fc_name}...")

            for eval_split in ["validation", "test"]:
                results = evaluate_forecaster(
                    fc_name, series_df, split_cfg, horizons, eval_split=eval_split,
                )
                for r in results:
                    r["series"] = series_id
                all_results.extend(results)

    if not all_results:
        logger.warning("No results produced. Check data availability.")
        return

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(all_results)
    df.to_csv(RESULTS_DIR / "summaries.csv", index=False)

    val_df = df[df["split"] == "validation"]
    if len(val_df) > 0:
        summary = val_df.groupby(["forecaster", "horizon"]).agg({
            "mae": "mean",
            "mase": "mean",
            "avg_pinball": "mean",
            "coverage_90": "mean",
            "coverage_50": "mean",
        }).round(4)
        summary.to_csv(RESULTS_DIR / "validation_summary.csv")
        logger.info(f"\nValidation summary:\n{summary}")

    (RESULTS_DIR / "run_log.txt").write_text(
        f"E1 forecast benchmark\n"
        f"Forecasters: {forecasters}\n"
        f"Horizons: {horizons}\n"
        f"Series count: {len(app_files)}\n"
        f"Total results: {len(all_results)}\n"
    )

    logger.info(f"Results written to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
