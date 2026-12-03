"""Adaptive Conformal Inference: online calibration of forecast quantile levels."""

from __future__ import annotations

import numpy as np

from .base import QUANTILE_LEVELS


class ACI:
    """Online update of the target miss rate for quantile selection.

    Update rule: alpha_{t+1} = alpha_t + gamma * (alpha - err_t)
    where alpha = target miss rate, err_t = 1 if demand exceeded the
    provisioned quantile.

    The adjusted level (1 - alpha_t) is mapped to a demand value by
    linear interpolation between forecast quantiles, clamped to [0.05, 0.95].
    """

    def __init__(self, target_alpha: float, gamma: float = 0.01) -> None:
        self._target_alpha = target_alpha
        self._gamma = gamma
        self._alpha_t = target_alpha
        self._total_updates = 0
        self._total_misses = 0

    def reset(self) -> None:
        self._alpha_t = self._target_alpha
        self._total_updates = 0
        self._total_misses = 0

    def update(self, err: bool) -> None:
        """Update alpha after observing whether demand exceeded the quantile.

        Parameters
        ----------
        err : bool
            True if realised demand exceeded the provisioned quantile (a miss).
        """
        err_val = 1.0 if err else 0.0
        self._alpha_t += self._gamma * (self._target_alpha - err_val)
        self._alpha_t = max(0.01, min(0.99, self._alpha_t))
        self._total_updates += 1
        if err:
            self._total_misses += 1

    @property
    def current_level(self) -> float:
        """The adjusted quantile level (1 - alpha_t), clamped to [0.05, 0.95]."""
        return max(0.05, min(0.95, 1.0 - self._alpha_t))

    @property
    def miss_rate(self) -> float:
        if self._total_updates == 0:
            return 0.0
        return self._total_misses / self._total_updates

    def interpolate_quantile(self, quantiles: dict[str, float]) -> float:
        """Map current_level to a demand value by interpolating forecast quantiles.

        Parameters
        ----------
        quantiles : dict
            e.g. {"q05": 400, "q10": 420, ..., "q95": 700}

        Returns
        -------
        float
            Interpolated demand at the current adjusted level.
        """
        level = self.current_level

        levels = np.array(QUANTILE_LEVELS)
        values = np.array([
            quantiles.get(f"q{int(lv * 100):02d}", 0.0)
            for lv in levels
        ])

        if level <= levels[0]:
            return float(values[0])
        if level >= levels[-1]:
            return float(values[-1])

        idx = np.searchsorted(levels, level) - 1
        idx = max(0, min(idx, len(levels) - 2))
        lo_level, hi_level = levels[idx], levels[idx + 1]
        lo_val, hi_val = values[idx], values[idx + 1]

        if hi_level == lo_level:
            return float(lo_val)

        frac = (level - lo_level) / (hi_level - lo_level)
        return float(lo_val + frac * (hi_val - lo_val))
