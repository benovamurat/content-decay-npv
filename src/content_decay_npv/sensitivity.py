"""Portfolio sensitivity sweeps.

Three helpers, each returning a pandas DataFrame suitable for plotting:

* ``sweep_refresh_cadence`` --- portfolio NPV vs. maintenance cadence.
* ``sweep_new_articles_per_month`` --- NPV when the existing portfolio is
  supplemented with ``k`` new articles per month for ``growth_months``.
* ``sweep_ctr_shift`` --- NPV under a uniform traffic multiplier
  (e.g. CTR regression / uplift).
"""

from __future__ import annotations

from dataclasses import replace
from typing import Iterable

import numpy as np
import pandas as pd

from .portfolio import Article, MaintenanceSchedule, Portfolio


def sweep_refresh_cadence(
    portfolio: Portfolio,
    cadences: Iterable[int],
    refresh_cost: float,
    lift_factor: float = 1.3,
    recover_months: int = 6,
) -> pd.DataFrame:
    """NPV as a function of uniform refresh cadence, in months."""
    rows = []
    for cad in cadences:
        if cad <= 0:
            maintained = portfolio
        else:
            schedule = MaintenanceSchedule(
                cadence_months=int(cad),
                cost=refresh_cost,
                lift_factor=lift_factor,
                recover_months=recover_months,
            )
            maintained = portfolio.with_maintenance(schedule)
        rows.append(
            {
                "cadence_months": int(cad),
                "total_npv": maintained.total_npv,
            }
        )
    return pd.DataFrame(rows)


def sweep_new_articles_per_month(
    base: Portfolio,
    k_values: Iterable[int],
    template_article: Article,
    growth_months: int = 12,
) -> pd.DataFrame:
    """NPV when we add ``k`` copies of ``template_article`` per month for ``growth_months``.

    Each copy keeps the template's decay and economics but receives a unique
    slug (``tmpl-copy-<idx>``). The copies' cash flows start at their
    publication month, so later copies contribute less PV within the fixed
    portfolio horizon.
    """
    rows = []
    for k in k_values:
        extended = Portfolio(
            articles=list(base.articles),
            discount_rate=base.discount_rate,
            horizon_months=base.horizon_months,
        )
        idx = 0
        for m in range(1, growth_months + 1):
            if m >= base.horizon_months:
                break
            for _ in range(int(k)):
                idx += 1
                slug = f"{template_article.slug}-copy-{idx:04d}"
                extended.add(
                    replace(template_article, slug=slug)
                )
        rows.append(
            {
                "new_per_month": int(k),
                "total_articles": len(extended),
                "total_npv": extended.total_npv,
            }
        )
    return pd.DataFrame(rows)


def sweep_ctr_shift(
    portfolio: Portfolio,
    multipliers: Iterable[float],
) -> pd.DataFrame:
    """Uniformly scale per-article peak traffic and re-value the portfolio."""
    rows = []
    for mult in multipliers:
        scaled_articles: list[Article] = []
        for a in portfolio.articles:
            scaled_decay = _scale_peak(a.decay, float(mult))
            scaled_articles.append(replace(a, decay=scaled_decay))
        scaled_portfolio = Portfolio(
            articles=scaled_articles,
            discount_rate=portfolio.discount_rate,
            horizon_months=portfolio.horizon_months,
        )
        rows.append(
            {
                "traffic_multiplier": float(mult),
                "total_npv": scaled_portfolio.total_npv,
            }
        )
    return pd.DataFrame(rows)


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------


def _scale_peak(decay, mult: float):
    """Return a shallow copy of ``decay`` with ``peak`` multiplied by ``mult``."""
    scaled = replace(decay, peak=decay.peak * mult) if hasattr(
        decay, "__dataclass_fields__"
    ) else None
    if scaled is not None:
        return scaled
    # Fallback: lightweight proxy class
    class _Scaled:
        peak = decay.peak * mult

        def traffic(self, t):
            return np.asarray(decay.traffic(t), dtype=float) * mult

    proxy = _Scaled()
    proxy.peak = decay.peak * mult
    return proxy
