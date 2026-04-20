"""Traffic-decay models for a single article.

Three families are supported:

* ``ExponentialDecay``       T(t) = peak * exp(-lam * t)
* ``PowerLawDecay``          T(t) = peak * (1 + t) ** (-alpha)
* ``HybridDecay``            T(t) = peak * w * exp(-lam * t)
                                  + peak * (1 - w) * (1 + t) ** (-alpha)

Every model is a callable that maps ``t`` (months since peak, zero-indexed)
to predicted traffic. ``fit_best`` fits all three families to an observed
traffic series via non-linear least squares and returns the one with the
lowest AIC.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import math
from typing import Optional

import numpy as np
from scipy.optimize import curve_fit


class DecayModel(ABC):
    """Abstract base for traffic-decay models.

    Subclasses must implement ``traffic(t)``. ``peak`` is the month-zero
    expected traffic. Models operate on monthly cadence: ``t`` is in months.
    """

    peak: float

    @abstractmethod
    def traffic(self, t: np.ndarray | float) -> np.ndarray | float:
        """Return predicted traffic at month ``t``."""

    def __call__(self, t: np.ndarray | float) -> np.ndarray | float:
        return self.traffic(t)

    def series(self, months: int) -> np.ndarray:
        """Return the vector [T(0), T(1), ..., T(months-1)]."""
        return np.asarray(self.traffic(np.arange(months)), dtype=float)

    def half_life(self, max_months: int = 240) -> Optional[float]:
        """Return the first month t* where T(t*) <= peak/2, by linear search.

        Returns ``None`` if the model never decays to half peak within
        ``max_months`` (e.g. a degenerate flat decay).
        """
        target = self.peak / 2.0
        prev = self.peak
        for t in range(1, max_months + 1):
            cur = float(self.traffic(t))
            if cur <= target:
                # linear interpolate between t-1 and t
                if prev == cur:
                    return float(t)
                frac = (prev - target) / (prev - cur)
                return (t - 1) + frac
            prev = cur
        return None


# -----------------------------------------------------------------------------
# Concrete models
# -----------------------------------------------------------------------------


@dataclass
class ExponentialDecay(DecayModel):
    """Classic half-life model: T(t) = peak * exp(-lam * t).

    ``lam`` is the monthly decay constant; ``half_life = ln(2) / lam``.
    """

    peak: float
    lam: float

    def traffic(self, t):
        t_arr = np.asarray(t, dtype=float)
        return self.peak * np.exp(-self.lam * t_arr)


@dataclass
class PowerLawDecay(DecayModel):
    """Heavy-tailed decay: T(t) = peak * (1 + t) ** (-alpha).

    Useful for evergreen content where the tail stays meaningful for years.
    """

    peak: float
    alpha: float

    def traffic(self, t):
        t_arr = np.asarray(t, dtype=float)
        return self.peak * np.power(1.0 + t_arr, -self.alpha)


@dataclass
class HybridDecay(DecayModel):
    """Mixture: a share ``w`` of traffic decays exponentially, the rest as a power law.

    T(t) = peak * (w * exp(-lam * t) + (1 - w) * (1 + t) ** (-alpha))
    """

    peak: float
    w: float
    lam: float
    alpha: float

    def __post_init__(self) -> None:
        if not 0.0 <= self.w <= 1.0:
            raise ValueError("HybridDecay: w must be in [0, 1].")

    def traffic(self, t):
        t_arr = np.asarray(t, dtype=float)
        expo = np.exp(-self.lam * t_arr)
        plaw = np.power(1.0 + t_arr, -self.alpha)
        return self.peak * (self.w * expo + (1.0 - self.w) * plaw)


# -----------------------------------------------------------------------------
# Fitting
# -----------------------------------------------------------------------------


def _aic(y: np.ndarray, y_hat: np.ndarray, k: int) -> float:
    """Gaussian-residual AIC. Lower is better."""
    resid = y - y_hat
    n = len(y)
    rss = float(np.sum(resid * resid))
    # guard against rss == 0 (perfect fit on synthetic data)
    rss = max(rss, 1e-12)
    return 2.0 * k + n * math.log(rss / n)


def _fit_exponential(traffic: np.ndarray) -> ExponentialDecay:
    t = np.arange(len(traffic), dtype=float)
    peak0 = float(max(traffic[0], 1.0))
    lam0 = 0.05  # ~14-month half-life as a starting point

    def fn(t_vals, peak, lam):
        return peak * np.exp(-lam * t_vals)

    try:
        popt, _ = curve_fit(
            fn,
            t,
            traffic,
            p0=[peak0, lam0],
            bounds=([1e-6, 1e-6], [np.inf, 5.0]),
            maxfev=10_000,
        )
        peak, lam = popt
    except (RuntimeError, ValueError):
        peak, lam = peak0, lam0
    return ExponentialDecay(peak=float(peak), lam=float(lam))


def _fit_power_law(traffic: np.ndarray) -> PowerLawDecay:
    t = np.arange(len(traffic), dtype=float)
    peak0 = float(max(traffic[0], 1.0))
    alpha0 = 0.6

    def fn(t_vals, peak, alpha):
        return peak * np.power(1.0 + t_vals, -alpha)

    try:
        popt, _ = curve_fit(
            fn,
            t,
            traffic,
            p0=[peak0, alpha0],
            bounds=([1e-6, 1e-6], [np.inf, 5.0]),
            maxfev=10_000,
        )
        peak, alpha = popt
    except (RuntimeError, ValueError):
        peak, alpha = peak0, alpha0
    return PowerLawDecay(peak=float(peak), alpha=float(alpha))


def _fit_hybrid(traffic: np.ndarray) -> HybridDecay:
    t = np.arange(len(traffic), dtype=float)
    peak0 = float(max(traffic[0], 1.0))

    def fn(t_vals, peak, w, lam, alpha):
        expo = np.exp(-lam * t_vals)
        plaw = np.power(1.0 + t_vals, -alpha)
        return peak * (w * expo + (1.0 - w) * plaw)

    try:
        popt, _ = curve_fit(
            fn,
            t,
            traffic,
            p0=[peak0, 0.5, 0.05, 0.6],
            bounds=([1e-6, 0.0, 1e-6, 1e-6], [np.inf, 1.0, 5.0, 5.0]),
            maxfev=20_000,
        )
        peak, w, lam, alpha = popt
    except (RuntimeError, ValueError):
        peak, w, lam, alpha = peak0, 0.5, 0.05, 0.6
    return HybridDecay(
        peak=float(peak),
        w=float(w),
        lam=float(lam),
        alpha=float(alpha),
    )


def fit_best(traffic_series: np.ndarray | list[float]) -> DecayModel:
    """Fit exponential, power-law and hybrid models and return the lowest-AIC fit.

    ``traffic_series`` is a 1-D array of monthly traffic values starting at
    the peak-traffic month (t=0). A minimum of five data points is required.
    """
    y = np.asarray(traffic_series, dtype=float)
    if y.ndim != 1:
        raise ValueError("fit_best: traffic_series must be 1-D.")
    if len(y) < 5:
        raise ValueError("fit_best: need at least 5 monthly observations.")
    if np.any(y < 0):
        raise ValueError("fit_best: traffic cannot be negative.")

    t = np.arange(len(y), dtype=float)

    candidates: list[tuple[DecayModel, int]] = [
        (_fit_exponential(y), 2),
        (_fit_power_law(y), 2),
        (_fit_hybrid(y), 4),
    ]

    best: Optional[DecayModel] = None
    best_aic = math.inf
    for model, k in candidates:
        y_hat = np.asarray(model.traffic(t), dtype=float)
        aic = _aic(y, y_hat, k)
        if aic < best_aic:
            best_aic = aic
            best = model
    assert best is not None  # at least one candidate always survives
    return best
