"""Quickstart: fit decay, build a 10-article portfolio, print NPV and IRR.

Run from the repo root:

    python examples/quickstart.py
"""

from __future__ import annotations

import pandas as pd

from content_decay_npv import (
    Article,
    Portfolio,
    MaintenanceSchedule,
    fit_best,
    generate_article_traffic,
)


def main() -> None:
    # --- 1. Synthetic traffic histories --------------------------------------
    df = generate_article_traffic(n_articles=10, months=24, seed=11)

    # --- 2. Fit a decay model per article ------------------------------------
    articles: list[Article] = []
    for slug, rows in df.groupby("slug"):
        rows = rows.sort_values("month")
        traffic = rows["traffic"].to_numpy()
        model = fit_best(traffic)
        meta = rows.iloc[0]
        articles.append(
            Article(
                slug=slug,
                decay=model,
                writing_cost=float(meta["writing_cost"]),
                conversion_rate=float(meta["conversion_rate"]),
                revenue_per_conversion=float(meta["revenue_per_conversion"]),
                category=str(meta["category"]),
            )
        )

    # --- 3. Portfolio: no maintenance ----------------------------------------
    portfolio = Portfolio(articles=articles, discount_rate=0.12, horizon_months=60)
    print("Portfolio size:              ", len(portfolio))
    print(f"Total NPV (no maintenance):   ${portfolio.total_npv:,.0f}")

    irr = portfolio.irr_by_article.dropna().sort_values(ascending=False)
    top3 = irr.head(3)
    print("\nTop-3 articles by content IRR (annual):")
    for slug, val in top3.items():
        shown = f">{1000*100:.0f}%" if val >= 999.0 else f"{val * 100:6.1f}%"
        print(f"  {slug:<18s}  {shown}")

    # --- 4. Portfolio: annual refresh ----------------------------------------
    schedule = MaintenanceSchedule(
        cadence_months=12,
        cost=500.0,
        lift_factor=1.3,
        recover_months=6,
    )
    maintained = portfolio.with_maintenance(schedule)
    print(
        f"\nTotal NPV (annual $500 refresh): ${maintained.total_npv:,.0f}  "
        f"(delta = ${maintained.total_npv - portfolio.total_npv:,.0f})"
    )

    # --- 5. Quick forecast preview -------------------------------------------
    forecast = maintained.forecast(24)
    with pd.option_context("display.float_format", "${:,.0f}".format):
        print("\nFirst 6 months of the maintained forecast:")
        print(
            forecast.head(6)[
                ["month", "traffic", "revenue", "maintenance", "cumulative_pv"]
            ].to_string(index=False)
        )


if __name__ == "__main__":
    main()
