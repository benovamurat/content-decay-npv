"""Refresh-budget allocator.

Given a portfolio, a total refresh budget, a per-article refresh cost, and
an expected traffic ``lift_factor``, pick the subset of articles whose
refresh produces the largest incremental portfolio NPV.

The allocator uses a greedy knapsack: it scores each article by the
"incremental NPV if refreshed" and picks the top-ranked articles until the
budget is exhausted. Greedy is optimal here because every item has the
same cost; when ``cost_per_refresh`` is scalar the problem reduces to
selecting the top-k by incremental score.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Optional

import pandas as pd

from .portfolio import Article, MaintenanceSchedule, Portfolio


@dataclass
class RefreshPlan:
    """Output of ``optimal_refresh``.

    Attributes
    ----------
    selected_slugs
        Article slugs the allocator picked.
    incremental_npv
        Portfolio NPV gained by executing the plan.
    total_cost
        Aggregate refresh cost (<= budget).
    scores
        DataFrame of per-article scores for audit: slug, incremental_npv,
        refresh_cost, selected.
    """

    selected_slugs: list[str]
    incremental_npv: float
    total_cost: float
    scores: pd.DataFrame


def _refresh_schedule(
    cost: float,
    lift_factor: float,
    horizon: int,
) -> MaintenanceSchedule:
    """A one-shot refresh at month 1, with a 12-month lift window.

    ``cadence_months`` is set beyond the horizon so no second event fires.
    """
    return MaintenanceSchedule(
        cadence_months=max(1, horizon + 12),
        cost=cost,
        lift_factor=lift_factor,
        recover_months=12,
        first_event_month=1,
    )


def optimal_refresh(
    portfolio: Portfolio,
    budget: float,
    cost_per_refresh: float,
    lift_factor: float = 1.4,
) -> RefreshPlan:
    """Select articles to refresh to maximise incremental portfolio NPV.

    Parameters
    ----------
    portfolio
        The current portfolio (valued at ``portfolio.discount_rate`` over
        ``portfolio.horizon_months``).
    budget
        Total refresh budget.
    cost_per_refresh
        Per-article refresh cost. Must be positive.
    lift_factor
        Multiplicative traffic lift applied for 12 months after each refresh.
    """
    if budget < 0:
        raise ValueError("optimal_refresh: budget must be >= 0.")
    if cost_per_refresh <= 0:
        raise ValueError("optimal_refresh: cost_per_refresh must be > 0.")
    if lift_factor <= 1.0:
        raise ValueError("optimal_refresh: lift_factor must be > 1.")

    horizon = portfolio.horizon_months
    rate = portfolio.discount_rate

    schedule = _refresh_schedule(
        cost=cost_per_refresh,
        lift_factor=lift_factor,
        horizon=horizon,
    )

    rows = []
    for a in portfolio.articles:
        base_npv = a.npv(rate, horizon)
        lifted = replace(a, maintenance=schedule)
        lifted_npv = lifted.npv(rate, horizon)
        incr = lifted_npv - base_npv
        rows.append(
            {
                "slug": a.slug,
                "base_npv": base_npv,
                "lifted_npv": lifted_npv,
                "incremental_npv": incr,
                "refresh_cost": cost_per_refresh,
            }
        )

    df = pd.DataFrame(rows).sort_values("incremental_npv", ascending=False)
    df = df.reset_index(drop=True)

    # Greedy fill, skip articles with non-positive incremental NPV.
    selected: list[str] = []
    spent = 0.0
    gained = 0.0
    for _, row in df.iterrows():
        if row["incremental_npv"] <= 0:
            continue
        if spent + row["refresh_cost"] > budget + 1e-9:
            continue
        selected.append(row["slug"])
        spent += float(row["refresh_cost"])
        gained += float(row["incremental_npv"])

    df["selected"] = df["slug"].isin(selected)
    return RefreshPlan(
        selected_slugs=selected,
        incremental_npv=gained,
        total_cost=spent,
        scores=df,
    )
