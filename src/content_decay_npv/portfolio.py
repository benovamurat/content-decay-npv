"""Portfolio of content assets and aggregate NPV / IRR.

A ``Portfolio`` is just a list of ``Article`` objects. Each article carries
its fitted decay model and the economic parameters needed to value it. The
portfolio surface provides:

* ``total_npv`` --- sum of article NPVs
* ``irr_by_article`` --- per-article content IRR
* ``with_maintenance(schedule)`` --- return a copy with a refresh schedule
* ``forecast(n_months)`` --- monthly traffic and discounted-value projections
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Iterable, Optional

import numpy as np
import pandas as pd

from .decay import DecayModel
from .npv import article_irr, article_npv, monthly_discount_rate


# -----------------------------------------------------------------------------
# Data classes
# -----------------------------------------------------------------------------


@dataclass
class MaintenanceSchedule:
    """Refresh schedule for a single article.

    Events fire at months ``first_event_month``, ``first_event_month +
    cadence_months``, ``first_event_month + 2 * cadence_months``, and so on,
    as long as they land inside the valuation horizon. Each event costs
    ``cost`` and applies a multiplicative ``lift_factor`` to traffic for
    ``recover_months`` months, starting at the event. Overlapping windows
    do not stack.

    Set ``cadence_months`` to a value larger than the horizon for a
    one-shot refresh.
    """

    cadence_months: int = 12
    cost: float = 0.0
    lift_factor: float = 1.25
    recover_months: int = 6
    first_event_month: int = 0  # 0 => first event at cadence_months

    def _event_months(self, horizon_months: int) -> list[int]:
        if self.cadence_months <= 0:
            return []
        first = (
            self.first_event_month
            if self.first_event_month > 0
            else self.cadence_months
        )
        events: list[int] = []
        t = first
        while t <= horizon_months:
            events.append(t)
            t += self.cadence_months
        return events

    def cost_series(self, horizon_months: int) -> np.ndarray:
        """Vector of per-month maintenance costs over the horizon."""
        out = np.zeros(horizon_months, dtype=float)
        for t in self._event_months(horizon_months):
            out[t - 1] = self.cost
        return out

    def lift_series(self, horizon_months: int) -> np.ndarray:
        """Vector of multiplicative traffic lifts over the horizon (default 1.0).

        Overlapping lift windows do **not** stack; each event simply sets
        the multiplier to ``lift_factor`` for ``recover_months`` months
        starting at the refresh event.
        """
        out = np.ones(horizon_months, dtype=float)
        if self.lift_factor <= 1.0:
            return out
        for t in self._event_months(horizon_months):
            end = min(horizon_months, t + self.recover_months - 1)
            out[t - 1 : end] = np.maximum(out[t - 1 : end], self.lift_factor)
        return out


@dataclass
class Article:
    """A content asset with a decay model and economics.

    Parameters
    ----------
    slug
        Stable identifier (e.g. URL slug).
    decay
        Fitted ``DecayModel``.
    writing_cost
        Upfront production cost (C0).
    conversion_rate
        Share of traffic that converts.
    revenue_per_conversion
        Revenue per conversion.
    maintenance
        Optional ``MaintenanceSchedule``.
    category
        Free-text bucket (e.g. evergreen, trend, comparison).
    """

    slug: str
    decay: DecayModel
    writing_cost: float = 0.0
    conversion_rate: float = 0.02
    revenue_per_conversion: float = 80.0
    maintenance: Optional[MaintenanceSchedule] = None
    category: str = "evergreen"

    def npv(
        self,
        discount_rate: float,
        horizon_months: int,
    ) -> float:
        maint = (
            self.maintenance.cost_series(horizon_months)
            if self.maintenance is not None
            else None
        )
        return article_npv(
            decay=self._effective_decay(horizon_months),
            conversion_rate=self.conversion_rate,
            revenue_per_conversion=self.revenue_per_conversion,
            discount_rate=discount_rate,
            horizon_months=horizon_months,
            production_cost=self.writing_cost,
            maintenance=maint,
        )

    def irr(self, horizon_months: int) -> Optional[float]:
        maint = (
            self.maintenance.cost_series(horizon_months)
            if self.maintenance is not None
            else None
        )
        return article_irr(
            decay=self._effective_decay(horizon_months),
            conversion_rate=self.conversion_rate,
            revenue_per_conversion=self.revenue_per_conversion,
            writing_cost=self.writing_cost,
            horizon_months=horizon_months,
            maintenance=maint,
        )

    # -------------------------------------------------------------
    # Internal: apply lift multipliers to the traffic curve
    # -------------------------------------------------------------
    def _effective_decay(self, horizon_months: int) -> DecayModel:
        """Return a decay proxy that embeds refresh lifts, if any."""
        if self.maintenance is None:
            return self.decay
        return _LiftedDecay(
            base=self.decay,
            lift=self.maintenance.lift_series(horizon_months),
        )

    def traffic_series(self, horizon_months: int) -> np.ndarray:
        t = np.arange(1, horizon_months + 1, dtype=float)
        return np.asarray(
            self._effective_decay(horizon_months).traffic(t), dtype=float
        )

    def monthly_revenue(self, horizon_months: int) -> np.ndarray:
        return (
            self.traffic_series(horizon_months)
            * self.conversion_rate
            * self.revenue_per_conversion
        )


class _LiftedDecay(DecayModel):
    """Wrap a decay model with a per-month multiplicative lift vector.

    Used internally by ``Article`` when a maintenance schedule is attached.
    """

    def __init__(self, base: DecayModel, lift: np.ndarray) -> None:
        self.base = base
        self.lift = np.asarray(lift, dtype=float)
        self.peak = base.peak

    def traffic(self, t):
        t_arr = np.asarray(t, dtype=float)
        raw = np.asarray(self.base.traffic(t_arr), dtype=float)
        if t_arr.ndim == 0:
            idx = int(t_arr) - 1
            mult = self.lift[idx] if 0 <= idx < len(self.lift) else 1.0
            return raw * mult
        idx = (t_arr.astype(int) - 1)
        mult = np.ones_like(raw)
        mask = (idx >= 0) & (idx < len(self.lift))
        mult[mask] = self.lift[idx[mask]]
        return raw * mult


# -----------------------------------------------------------------------------
# Portfolio
# -----------------------------------------------------------------------------


@dataclass
class Portfolio:
    """A collection of articles valued with a shared discount rate.

    Parameters
    ----------
    articles
        Iterable of ``Article`` instances.
    discount_rate
        Annual discount rate applied to every article.
    horizon_months
        Horizon used by ``total_npv``, ``irr_by_article`` and ``forecast``.
    """

    articles: list[Article] = field(default_factory=list)
    discount_rate: float = 0.12
    horizon_months: int = 60

    def __post_init__(self) -> None:
        self.articles = list(self.articles)
        slugs = [a.slug for a in self.articles]
        if len(set(slugs)) != len(slugs):
            raise ValueError("Portfolio: article slugs must be unique.")

    # -------------------------------------------------------------
    # Aggregates
    # -------------------------------------------------------------

    @property
    def total_npv(self) -> float:
        return float(
            sum(
                a.npv(self.discount_rate, self.horizon_months)
                for a in self.articles
            )
        )

    @property
    def npv_by_article(self) -> pd.Series:
        data = {
            a.slug: a.npv(self.discount_rate, self.horizon_months)
            for a in self.articles
        }
        return pd.Series(data, name="npv")

    @property
    def irr_by_article(self) -> pd.Series:
        data = {a.slug: a.irr(self.horizon_months) for a in self.articles}
        return pd.Series(data, name="irr_annual")

    # -------------------------------------------------------------
    # Maintenance
    # -------------------------------------------------------------

    def with_maintenance(
        self,
        schedule: MaintenanceSchedule | dict[str, MaintenanceSchedule],
    ) -> "Portfolio":
        """Return a copy of the portfolio with ``schedule`` applied.

        If ``schedule`` is a single ``MaintenanceSchedule`` it is cloned onto
        every article. If it is a dict keyed by slug, only matching articles
        receive it.
        """
        if isinstance(schedule, MaintenanceSchedule):
            new_articles = [replace(a, maintenance=schedule) for a in self.articles]
        else:
            new_articles = [
                replace(a, maintenance=schedule.get(a.slug, a.maintenance))
                for a in self.articles
            ]
        return Portfolio(
            articles=new_articles,
            discount_rate=self.discount_rate,
            horizon_months=self.horizon_months,
        )

    # -------------------------------------------------------------
    # Forecasting
    # -------------------------------------------------------------

    def forecast(self, n_months: Optional[int] = None) -> pd.DataFrame:
        """Return month-level traffic, revenue and discounted revenue.

        Columns:
            month, traffic, revenue, revenue_pv, maintenance, cumulative_pv.
        """
        h = int(n_months if n_months is not None else self.horizon_months)
        if h <= 0:
            raise ValueError("forecast: n_months must be positive.")

        t = np.arange(1, h + 1, dtype=float)
        r_monthly = monthly_discount_rate(self.discount_rate)
        discount = np.power(1.0 + r_monthly, t)

        traffic = np.zeros(h, dtype=float)
        revenue = np.zeros(h, dtype=float)
        maint = np.zeros(h, dtype=float)

        for a in self.articles:
            traffic += a.traffic_series(h)
            revenue += a.monthly_revenue(h)
            if a.maintenance is not None:
                maint += a.maintenance.cost_series(h)

        revenue_pv = (revenue - maint) / discount
        cumulative_pv = (
            np.cumsum(revenue_pv)
            - float(sum(a.writing_cost for a in self.articles))
        )

        return pd.DataFrame(
            {
                "month": np.arange(1, h + 1, dtype=int),
                "traffic": traffic,
                "revenue": revenue,
                "maintenance": maint,
                "revenue_pv": revenue_pv,
                "cumulative_pv": cumulative_pv,
            }
        )

    # -------------------------------------------------------------
    # Convenience
    # -------------------------------------------------------------

    def add(self, article: Article) -> None:
        if any(a.slug == article.slug for a in self.articles):
            raise ValueError(f"Portfolio: duplicate slug {article.slug!r}.")
        self.articles.append(article)

    def __iter__(self) -> Iterable[Article]:
        return iter(self.articles)

    def __len__(self) -> int:
        return len(self.articles)
