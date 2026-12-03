"""SeasonalNaive forecaster: value at t-1440, quantiles from empirical residuals."""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import pandas as pd

from .base import QUANTILE_COLS, QUANTILE_LEVELS, BaseForecaster


class SeasonalNaive(BaseForecaster):
    """Point forecast = value at same time yesterday.

    Quantiles from empirical residuals over the last 3 days before the origin.
    """

    SEASON = 1440  # one day in minutes
    RESIDUAL_WINDOW = 3 * 1440  # 3 days of residuals

    def __init__(self) -> None:
        self._data: pd.DataFrame | None = None

    def fit(self, train: pd.DataFrame) -> None:
        self._data = (
            train[["timestamp", "requests"]]
            .sort_values("timestamp")
            .reset_index(drop=True)
        )

    def predict(self, origin: pd.Timestamp, horizon: int) -> pd.DataFrame:
        if self._data is None:
            raise RuntimeError("Must call fit() before predict()")

        data = self._data
        available = data[data["timestamp"] <= origin]
        if len(available) < self.SEASON + 1:
            raise ValueError(
                f"Not enough history before origin {origin}: "
                f"need {self.SEASON + 1}, have {len(available)}"
            )

        values = available["requests"].values.astype(np.float64)

        residual_start = max(self.SEASON, len(values) - self.RESIDUAL_WINDOW)
        residuals = []
        for i in range(residual_start, len(values)):
            actual = values[i]
            naive_pred = values[i - self.SEASON]
            residuals.append(actual - naive_pred)
        residuals = np.array(residuals, dtype=np.float64)

        rows = []
        for h in range(1, horizon + 1):
            target_idx = len(values) - self.SEASON + h
            if 0 <= target_idx < len(values):
                point = values[target_idx]
            else:
                point = values[-self.SEASON] if len(values) >= self.SEASON else 0.0

            target_ts = origin + timedelta(minutes=h)

            quantile_values = {}
            for col, level in zip(QUANTILE_COLS, QUANTILE_LEVELS):
                q_residual = float(np.quantile(residuals, level))
                quantile_values[col] = max(0.0, point + q_residual)

            rows.append({
                "timestamp": target_ts,
                "horizon": h,
                **quantile_values,
            })

        df = pd.DataFrame(rows)
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df["horizon"] = df["horizon"].astype(np.int32)
        for col in QUANTILE_COLS:
            df[col] = df[col].astype(np.float64)

        self.validate_forecast(df, origin, horizon)
        return df
