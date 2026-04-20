"""Refresh-allocator tests."""

from __future__ import annotations

import pytest

from content_decay_npv.allocator import optimal_refresh
from content_decay_npv.decay import ExponentialDecay, PowerLawDecay
from content_decay_npv.portfolio import Article, Portfolio


def _make_portfolio() -> Portfolio:
    articles = [
        Article(
            slug=f"art-{i:02d}",
            decay=(
                ExponentialDecay(peak=600.0 + 120 * i, lam=0.06 + 0.01 * (i % 3))
                if i % 2 == 0
                else PowerLawDecay(peak=500.0 + 80 * i, alpha=0.55 + 0.05 * (i % 4))
            ),
            writing_cost=2_500.0 + 200.0 * (i % 5),
            conversion_rate=0.02 + 0.005 * (i % 4),
            revenue_per_conversion=60.0 + 6.0 * (i % 6),
            category="evergreen" if i % 2 == 0 else "comparison",
        )
        for i in range(12)
    ]
    return Portfolio(articles=articles, discount_rate=0.12, horizon_months=48)


def test_refresh_respects_budget() -> None:
    portfolio = _make_portfolio()
    plan = optimal_refresh(
        portfolio=portfolio,
        budget=2_000.0,
        cost_per_refresh=500.0,
        lift_factor=1.35,
    )
    assert plan.total_cost <= 2_000.0 + 1e-6
    # maximum selectable with $500 cost and $2000 budget is 4
    assert len(plan.selected_slugs) <= 4


def test_refresh_produces_non_negative_incremental() -> None:
    portfolio = _make_portfolio()
    plan = optimal_refresh(
        portfolio=portfolio,
        budget=3_000.0,
        cost_per_refresh=400.0,
        lift_factor=1.5,
    )
    assert plan.incremental_npv >= 0.0
    selected = plan.scores[plan.scores["selected"]]
    assert (selected["incremental_npv"] > 0).all()


def test_refresh_scores_cover_all_articles() -> None:
    portfolio = _make_portfolio()
    plan = optimal_refresh(
        portfolio=portfolio,
        budget=1_000.0,
        cost_per_refresh=600.0,
        lift_factor=1.3,
    )
    assert set(plan.scores["slug"]) == {a.slug for a in portfolio.articles}


def test_zero_budget_selects_nothing() -> None:
    portfolio = _make_portfolio()
    plan = optimal_refresh(
        portfolio=portfolio,
        budget=0.0,
        cost_per_refresh=400.0,
        lift_factor=1.3,
    )
    assert plan.selected_slugs == []
    assert plan.total_cost == 0.0
    assert plan.incremental_npv == 0.0


def test_negative_budget_raises() -> None:
    portfolio = _make_portfolio()
    with pytest.raises(ValueError):
        optimal_refresh(
            portfolio=portfolio,
            budget=-100.0,
            cost_per_refresh=400.0,
            lift_factor=1.3,
        )


def test_lift_factor_must_exceed_one() -> None:
    portfolio = _make_portfolio()
    with pytest.raises(ValueError):
        optimal_refresh(
            portfolio=portfolio,
            budget=1_000.0,
            cost_per_refresh=400.0,
            lift_factor=0.9,
        )
