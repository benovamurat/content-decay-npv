"""Decay-model tests."""

from __future__ import annotations

import numpy as np
import pytest

from content_decay_npv.decay import (
    ExponentialDecay,
    HybridDecay,
    PowerLawDecay,
    fit_best,
)


def test_exponential_is_monotone_decreasing() -> None:
    m = ExponentialDecay(peak=1000.0, lam=0.05)
    t = np.arange(0, 48)
    y = np.asarray(m.traffic(t), dtype=float)
    assert np.all(np.diff(y) < 0)
    assert np.isclose(y[0], 1000.0)


def test_power_law_is_monotone_decreasing() -> None:
    m = PowerLawDecay(peak=500.0, alpha=0.8)
    t = np.arange(0, 60)
    y = np.asarray(m.traffic(t), dtype=float)
    assert np.all(np.diff(y) < 0)
    assert np.isclose(y[0], 500.0)


def test_hybrid_rejects_bad_weight() -> None:
    with pytest.raises(ValueError):
        HybridDecay(peak=100.0, w=1.5, lam=0.05, alpha=0.6)


def test_hybrid_is_monotone_decreasing() -> None:
    m = HybridDecay(peak=800.0, w=0.4, lam=0.08, alpha=0.7)
    t = np.arange(0, 48)
    y = np.asarray(m.traffic(t), dtype=float)
    assert np.all(np.diff(y) < 0)


def test_half_life_matches_analytic_for_exponential() -> None:
    lam = 0.05
    m = ExponentialDecay(peak=1000.0, lam=lam)
    expected = np.log(2.0) / lam
    hl = m.half_life()
    assert hl is not None
    # bisection via linear interp should land within half a month
    assert abs(hl - expected) < 0.6


def test_fit_best_recovers_exponential() -> None:
    rng = np.random.default_rng(0)
    truth = ExponentialDecay(peak=1000.0, lam=0.07)
    t = np.arange(24, dtype=float)
    y = np.asarray(truth.traffic(t), dtype=float)
    y_noisy = y * rng.normal(1.0, 0.03, size=len(y))
    fitted = fit_best(y_noisy)
    # best-AIC fit is the pure exponential (or a near-degenerate hybrid)
    assert isinstance(fitted, (ExponentialDecay, HybridDecay))
    # regardless of family, the fitted curve should track truth within 10% avg
    err = np.abs(np.asarray(fitted.traffic(t)) - y) / np.maximum(y, 1.0)
    assert float(err.mean()) < 0.1


def test_fit_best_requires_enough_points() -> None:
    with pytest.raises(ValueError):
        fit_best([1.0, 2.0])


def test_fit_best_rejects_negative_traffic() -> None:
    with pytest.raises(ValueError):
        fit_best([100.0, 90.0, 80.0, -5.0, 70.0, 60.0])
