"""Sensitivity-sweep smoke tests."""

from __future__ import annotations

import numpy as np

from content_decay_npv.decay import ExponentialDecay, PowerLawDecay
from content_decay_npv.portfolio import Article, Portfolio
from content_decay_npv.sensitivity import (
    sweep_ctr_shift,
    sweep_new_articles_per_month,
    sweep_refresh_cadence,
)


def _portfolio() -> Portfolio:
    articles = [
        Article(
            slug="evergreen-1",
            decay=PowerLawDecay(peak=900.0, alpha=0.6),
            writing_cost=3_000.0,
            conversion_rate=0.025,
            revenue_per_conversion=80.0,
        ),
        Article(
            slug="evergreen-2",
            decay=ExponentialDecay(peak=1100.0, lam=0.04),
            writing_cost=3_200.0,
            conversion_rate=0.028,
            revenue_per_conversion=85.0,
        ),
    ]
    return Portfolio(articles=articles, discount_rate=0.12, horizon_months=48)


def test_cadence_sweep_returns_expected_rows() -> None:
    portfolio = _portfolio()
    df = sweep_refresh_cadence(portfolio, [0, 6, 12, 24], refresh_cost=300.0)
    assert list(df["cadence_months"]) == [0, 6, 12, 24]
    assert (df["total_npv"].notna()).all()


def test_new_articles_sweep_is_monotone_in_k() -> None:
    portfolio = _portfolio()
    template = Article(
        slug="tmpl",
        decay=ExponentialDecay(peak=800.0, lam=0.05),
        writing_cost=2_500.0,
        conversion_rate=0.02,
        revenue_per_conversion=70.0,
    )
    df = sweep_new_articles_per_month(portfolio, [0, 1, 2, 3], template, growth_months=6)
    # more additions => more NPV (positive-NPV template)
    vals = df["total_npv"].to_numpy()
    assert np.all(np.diff(vals) >= -1e-6)


def test_ctr_sweep_is_increasing() -> None:
    portfolio = _portfolio()
    df = sweep_ctr_shift(portfolio, [0.8, 1.0, 1.2])
    vals = df["total_npv"].to_numpy()
    assert vals[0] < vals[1] < vals[2]
