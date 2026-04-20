"""NPV and IRR tests."""

from __future__ import annotations

import numpy as np
import pytest

from content_decay_npv.decay import ExponentialDecay, PowerLawDecay
from content_decay_npv.npv import article_irr, article_npv, monthly_discount_rate


def test_monthly_rate_roundtrips() -> None:
    r = monthly_discount_rate(0.12)
    assert abs((1.0 + r) ** 12 - 1.12) < 1e-9


def test_zero_discount_matches_undiscounted_sum() -> None:
    m = ExponentialDecay(peak=1000.0, lam=0.05)
    horizon = 24
    raw = (
        np.asarray(m.traffic(np.arange(1, horizon + 1)), dtype=float)
        * 0.02
        * 50.0
    ).sum()
    npv = article_npv(
        decay=m,
        conversion_rate=0.02,
        revenue_per_conversion=50.0,
        discount_rate=0.0,
        horizon_months=horizon,
    )
    assert abs(npv - raw) < 1e-6


def test_npv_positive_when_revenue_exceeds_cost() -> None:
    m = ExponentialDecay(peak=2000.0, lam=0.04)
    npv = article_npv(
        decay=m,
        conversion_rate=0.03,
        revenue_per_conversion=80.0,
        discount_rate=0.12,
        horizon_months=48,
        production_cost=3_000.0,
    )
    assert npv > 0.0


def test_npv_negative_when_cost_dwarfs_revenue() -> None:
    m = ExponentialDecay(peak=50.0, lam=0.3)
    npv = article_npv(
        decay=m,
        conversion_rate=0.001,
        revenue_per_conversion=10.0,
        discount_rate=0.12,
        horizon_months=24,
        production_cost=5_000.0,
    )
    assert npv < 0.0


def test_npv_is_monotone_decreasing_in_discount_rate() -> None:
    m = PowerLawDecay(peak=1200.0, alpha=0.7)
    rates = [0.0, 0.05, 0.12, 0.25, 0.5]
    values = [
        article_npv(
            decay=m,
            conversion_rate=0.02,
            revenue_per_conversion=60.0,
            discount_rate=r,
            horizon_months=36,
        )
        for r in rates
    ]
    assert all(v1 > v2 for v1, v2 in zip(values, values[1:]))


def test_irr_positive_for_strong_asset() -> None:
    m = ExponentialDecay(peak=1500.0, lam=0.03)
    irr = article_irr(
        decay=m,
        conversion_rate=0.03,
        revenue_per_conversion=80.0,
        writing_cost=2_500.0,
        horizon_months=48,
    )
    assert irr is not None and irr > 0.10


def test_irr_none_for_loss_making_asset() -> None:
    m = ExponentialDecay(peak=20.0, lam=0.4)
    irr = article_irr(
        decay=m,
        conversion_rate=0.001,
        revenue_per_conversion=5.0,
        writing_cost=10_000.0,
        horizon_months=24,
    )
    assert irr is None


def test_irr_drives_npv_near_zero_for_interior_solution() -> None:
    # Picked so the IRR is modest and lies well inside the default bounds.
    m = ExponentialDecay(peak=500.0, lam=0.06)
    cost = 3_000.0
    irr = article_irr(
        decay=m,
        conversion_rate=0.01,
        revenue_per_conversion=80.0,
        writing_cost=cost,
        horizon_months=36,
    )
    assert irr is not None
    assert 0.5 < irr < 3.0
    npv_at_irr = article_npv(
        decay=m,
        conversion_rate=0.01,
        revenue_per_conversion=80.0,
        discount_rate=irr,
        horizon_months=36,
        production_cost=cost,
    )
    assert abs(npv_at_irr) < 1.0


def test_article_npv_rejects_invalid_inputs() -> None:
    m = ExponentialDecay(peak=100.0, lam=0.05)
    with pytest.raises(ValueError):
        article_npv(
            decay=m,
            conversion_rate=1.5,
            revenue_per_conversion=10.0,
            discount_rate=0.1,
            horizon_months=12,
        )
    with pytest.raises(ValueError):
        article_npv(
            decay=m,
            conversion_rate=0.02,
            revenue_per_conversion=-1.0,
            discount_rate=0.1,
            horizon_months=12,
        )
    with pytest.raises(ValueError):
        article_npv(
            decay=m,
            conversion_rate=0.02,
            revenue_per_conversion=10.0,
            discount_rate=0.1,
            horizon_months=0,
        )
