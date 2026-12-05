"""LightGBM quantile regression forecaster with isotonic fix-up."""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import pandas as pd

from .base import QUANTILE_COLS, QUANTILE_LEVELS, BaseForecaster


def _build_features(
    values: np.ndarray, timestamps: np.ndarray, indices: np.ndarray,
) -> pd.DataFrame:
    """Build lag and rolling features for the given indices."""
    rows = []
    for idx in indices:
        if idx < 60:
            continue
        feats: dict = {}
        for lag in range(1, 11):
            feats[f"lag_{lag}"] = values[idx - lag]

        for window in [5, 15, 60]:
            start = max(0, idx - window)
            window_vals = values[start:idx]
            feats[f"roll_mean_{window}"] = float(np.mean(window_vals))
            feats[f"roll_std_{window}"] = float(np.std(window_vals))

        ts = pd.Timestamp(timestamps[idx])
        feats["hour"] = ts.hour + ts.minute / 60.0
        feats["dow"] = ts.day_of_week

        feats["_idx"] = idx
        rows.append(feats)

    return pd.DataFrame(rows)


def _isotonic_fixup(row_quantiles: np.ndarray) -> np.ndarray:
    """Enforce monotonicity: q05 <= q10 <= ... <= q95."""
    result = row_quantiles.copy()
    for i in range(1, len(result)):
        if result[i] < result[i - 1]:
            result[i] = result[i - 1]
    return result


class LightGBMQuantile(BaseForecaster):
    """One LightGBM model per quantile level, with isotonic fix-up."""

    def __init__(
        self,
        n_estimators: int = 200,
        max_depth: int = 6,
        learning_rate: float = 0.05,
        min_child_samples: int = 20,
        interval_s: int = 60,
    ) -> None:
        self.interval_s = interval_s
        self._models: dict[float, object] = {}
        self._n_estimators = n_estimators
        self._max_depth = max_depth
        self._learning_rate = learning_rate
        self._min_child_samples = min_child_samples
        self._data: pd.DataFrame | None = None
        self._feature_cols: list[str] = []
        self._crossings_fixed: int = 0

    def fit(self, train: pd.DataFrame) -> None:
        import lightgbm as lgb

        self._data = (
            train[["timestamp", "requests"]]
            .sort_values("timestamp")
            .reset_index(drop=True)
        )
        values = self._data["requests"].values.astype(np.float64)
        timestamps = self._data["timestamp"].values
        indices = np.arange(60, len(values))
        features = _build_features(values, timestamps, indices)
        self._feature_cols = [c for c in features.columns if c != "_idx"]

        X = features[self._feature_cols].values
        y = values[features["_idx"].values.astype(int)]

        for level in QUANTILE_LEVELS:
            model = lgb.LGBMRegressor(
                objective="quantile",
                alpha=level,
                n_estimators=self._n_estimators,
                max_depth=self._max_depth,
                learning_rate=self._learning_rate,
                min_child_samples=self._min_child_samples,
                verbose=-1,
                n_jobs=1,
            )
            model.fit(X, y)
            self._models[level] = model

    def predict(self, origin: pd.Timestamp, horizon: int) -> pd.DataFrame:
        if not self._models:
            raise RuntimeError("Must call fit() before predict()")

        data = self._data
        available = data[data["timestamp"] <= origin]
        values = available["requests"].values.astype(np.float64)
        timestamps = available["timestamp"].values

        self._crossings_fixed = 0
        rows = []

        recursive = []
        for h in range(1, horizon + 1):
            target_ts = origin + timedelta(seconds=h*self.interval_s)
            idx = len(values) - 1 + h
            extended_values = np.concatenate([values, recursive, [0.0]])
            extended_ts = np.concatenate([
                timestamps,
                np.array([
                    np.datetime64(origin + timedelta(seconds=(m + 1)*self.interval_s))
                    for m in range(h)
                ]),
            ])

            feat_df = _build_features(
                extended_values, extended_ts, np.array([idx]),
            )
            if len(feat_df) == 0:
                q_vals = np.zeros(len(QUANTILE_LEVELS))
            else:
                X = feat_df[self._feature_cols].values
                q_vals = np.array([
                    float(self._models[level].predict(X)[0])
                    for level in QUANTILE_LEVELS
                ])

            q_vals = np.maximum(q_vals, 0.0)
            fixed = _isotonic_fixup(q_vals)
            if not np.array_equal(q_vals, fixed):
                self._crossings_fixed += 1
            q_vals = fixed
            recursive.append(float(q_vals[QUANTILE_COLS.index("q50")]))

            row = {"timestamp": target_ts, "horizon": h}
            for col, val in zip(QUANTILE_COLS, q_vals):
                row[col] = val
            rows.append(row)

        df = pd.DataFrame(rows)
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df["horizon"] = df["horizon"].astype(np.int32)
        for col in QUANTILE_COLS:
            df[col] = df[col].astype(np.float64)

        self.validate_forecast(df, origin, horizon)
        return df

    @property
    def crossings_fixed(self) -> int:
        return self._crossings_fixed
