"""Refresh allocator: given a $5k budget, pick which articles to refresh.

Run from the repo root:

    python examples/refresh_allocator.py
"""

from __future__ import annotations

import pandas as pd

from content_decay_npv import (
    Article,
    Portfolio,
    fit_best,
    generate_article_traffic,
    optimal_refresh,
)


def main() -> None:
    df = generate_article_traffic(n_articles=25, months=18, seed=42)

    articles = []
    for slug, rows in df.groupby("slug"):
        rows = rows.sort_values("month")
        meta = rows.iloc[0]
        articles.append(
            Article(
                slug=slug,
                decay=fit_best(rows["traffic"].to_numpy()),
                writing_cost=float(meta["writing_cost"]),
                conversion_rate=float(meta["conversion_rate"]),
                revenue_per_conversion=float(meta["revenue_per_conversion"]),
                category=str(meta["category"]),
            )
        )

    portfolio = Portfolio(articles=articles, discount_rate=0.12, horizon_months=48)
    print(f"Baseline portfolio NPV: ${portfolio.total_npv:,.0f}")

    plan = optimal_refresh(
        portfolio=portfolio,
        budget=5_000.0,
        cost_per_refresh=600.0,
        lift_factor=1.4,
    )

    print(
        f"\nRefresh plan: {len(plan.selected_slugs)} articles, "
        f"spend ${plan.total_cost:,.0f} of $5,000"
    )
    print(f"Incremental NPV: ${plan.incremental_npv:,.0f}")
    print(f"Incremental NPV per $1 spent: {plan.incremental_npv / max(plan.total_cost, 1e-9):.2f}")

    with pd.option_context("display.float_format", "${:,.0f}".format):
        print("\nTop-10 candidates by incremental NPV:")
        print(
            plan.scores.head(10)[
                ["slug", "base_npv", "lifted_npv", "incremental_npv", "selected"]
            ].to_string(index=False)
        )


if __name__ == "__main__":
    main()
