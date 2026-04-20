"""Portfolio aggregation tests."""

from __future__ import annotations

import pytest

from content_decay_npv.decay import ExponentialDecay, PowerLawDecay
from content_decay_npv.portfolio import Article, MaintenanceSchedule, Portfolio


def _sample_articles() -> list[Article]:
    return [
        Article(
            slug="evergreen-frameworks",
            decay=PowerLawDecay(peak=900.0, alpha=0.55),
            writing_cost=3_000.0,
            conversion_rate=0.025,
            revenue_per_conversion=80.0,
            category="evergreen",
        ),
        Article(
            slug="product-comparison",
            decay=ExponentialDecay(peak=1200.0, lam=0.07),
            writing_cost=2_500.0,
            conversion_rate=0.03,
            revenue_per_conversion=110.0,
            category="comparison",
        ),
        Article(
            slug="trend-analysis",
            decay=ExponentialDecay(peak=1500.0, lam=0.15),
            writing_cost=1_800.0,
            conversion_rate=0.015,
            revenue_per_conversion=50.0,
            category="trend",
        ),
    ]


def test_total_npv_equals_sum_of_article_npvs() -> None:
    articles = _sample_articles()
    portfolio = Portfolio(articles=articles, discount_rate=0.12, horizon_months=48)
    expected = sum(a.npv(0.12, 48) for a in articles)
    assert abs(portfolio.total_npv - expected) < 1e-6
    assert abs(portfolio.npv_by_article.sum() - expected) < 1e-6


def test_duplicate_slug_raises() -> None:
    a1 = _sample_articles()[0]
    a2 = Article(
        slug=a1.slug,
        decay=ExponentialDecay(peak=500.0, lam=0.05),
    )
    with pytest.raises(ValueError):
        Portfolio(articles=[a1, a2])


def test_add_enforces_unique_slug() -> None:
    portfolio = Portfolio(articles=_sample_articles(), discount_rate=0.12, horizon_months=48)
    with pytest.raises(ValueError):
        portfolio.add(
            Article(
                slug="evergreen-frameworks",
                decay=ExponentialDecay(peak=200.0, lam=0.08),
            )
        )


def test_maintenance_improves_npv_when_lift_exceeds_cost() -> None:
    portfolio = Portfolio(
        articles=_sample_articles(), discount_rate=0.12, horizon_months=60
    )
    base_npv = portfolio.total_npv
    cheap_schedule = MaintenanceSchedule(
        cadence_months=12, cost=150.0, lift_factor=1.4, recover_months=6
    )
    improved = portfolio.with_maintenance(cheap_schedule).total_npv
    assert improved > base_npv


def test_heavy_maintenance_hurts_npv() -> None:
    portfolio = Portfolio(
        articles=_sample_articles(), discount_rate=0.12, horizon_months=60
    )
    base_npv = portfolio.total_npv
    expensive = MaintenanceSchedule(
        cadence_months=3, cost=5_000.0, lift_factor=1.01, recover_months=1
    )
    worsened = portfolio.with_maintenance(expensive).total_npv
    assert worsened < base_npv


def test_forecast_shape_and_cumulative_is_monotone() -> None:
    portfolio = Portfolio(
        articles=_sample_articles(), discount_rate=0.10, horizon_months=36
    )
    fc = portfolio.forecast(24)
    assert len(fc) == 24
    assert set(["month", "traffic", "revenue", "revenue_pv", "cumulative_pv"]).issubset(
        fc.columns
    )
    # revenue non-negative
    assert (fc["revenue"] >= 0).all()
    # cumulative PV strictly increases as long as revenue > 0
    diffs = fc["cumulative_pv"].diff().dropna()
    assert (diffs > 0).all()


def test_per_slug_maintenance_applies_only_where_named() -> None:
    articles = _sample_articles()
    portfolio = Portfolio(articles=articles, discount_rate=0.10, horizon_months=36)
    slug = articles[0].slug
    schedule = {
        slug: MaintenanceSchedule(
            cadence_months=12, cost=200.0, lift_factor=1.3, recover_months=4
        )
    }
    new_portfolio = portfolio.with_maintenance(schedule)
    # only the first article has maintenance set
    maint_flags = [a.maintenance is not None for a in new_portfolio.articles]
    assert maint_flags == [True, False, False]
