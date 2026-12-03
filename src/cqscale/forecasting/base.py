"""Abstract base class for all forecasters."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd

QUANTILE_COLS = ["q05", "q10", "q25", "q50", "q75", "q90", "q95"]
QUANTILE_LEVELS = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]
REQUIRED_COLS = ["timestamp", "horizon"] + QUANTILE_COLS


class BaseForecaster(ABC):
    """All forecasters implement this interface."""

    @abstractmethod
    def fit(self, train: pd.DataFrame) -> None:
        """Fit the model on training data.

        Parameters
        ----------
        train : pd.DataFrame
            Columns: timestamp (datetime64[s]), requests (int64).
        """

    @abstractmethod
    def predict(self, origin: pd.Timestamp, horizon: int) -> pd.DataFrame:
        """Produce quantile forecasts from the given origin.

        Parameters
        ----------
        origin : pd.Timestamp
            Decision time; forecast must not use data after this.
        horizon : int
            Minutes ahead to forecast (1 to H).

        Returns
        -------
        pd.DataFrame
            Columns: timestamp, horizon, q05..q95.
        """

    def validate_forecast(
        self, df: pd.DataFrame, origin: pd.Timestamp, horizon: int,
    ) -> None:
        """Check forecast format, quantile ordering, and no leakage."""
        missing = [c for c in REQUIRED_COLS if c not in df.columns]
        if missing:
            raise ValueError(f"Missing forecast columns: {missing}")

        for _, row in df.iterrows():
            prev = -np.inf
            for col in QUANTILE_COLS:
                val = row[col]
                if val < prev - 1e-9:
                    raise ValueError(
                        f"Quantile crossing at horizon {row['horizon']}: "
                        f"{col}={val} < previous={prev}"
                    )
                prev = val

        from datetime import timedelta
        max_allowed = origin + timedelta(minutes=horizon)
        future_rows = df[df["timestamp"] > max_allowed]
        if len(future_rows) > 0:
            raise ValueError(
                f"Leakage: {len(future_rows)} rows have timestamp after "
                f"origin ({origin}) + horizon ({horizon} min)"
            )
