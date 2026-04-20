"""NPV and IRR for a single content asset.

The NPV of an article is the discounted sum of monthly traffic value minus
monthly maintenance, minus the upfront production cost:

    NPV = -C0 + sum_{t=1..T}  (V_t - M_t) / (1 + r)^t

with

    V_t = traffic(t) * conversion_rate * revenue_per_conversion.

The monthly discount rate ``r`` is converted from an annual discount rate
``r_annual`` via ``(1 + r_annual) ** (1/12) - 1``. Content IRR is the monthly
rate that sets NPV(traffic) = writing_cost, found by bisection.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from .decay import DecayModel


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------


def monthly_discount_rate(annual_rate: float) -> float:
    """Convert an annual discount rate to its monthly equivalent."""
    if annual_rate <= -1.0:
        raise ValueError("monthly_discount_rate: annual_rate must be > -1.")
    return (1.0 + annual_rate) ** (1.0 / 12.0) - 1.0


def _coerce_maintenance(
    maintenance: Optional[Sequence[float] | np.ndarray | float],
    horizon_months: int,
) -> np.ndarray:
    if maintenance is None:
        return np.zeros(horizon_months, dtype=float)
    if np.isscalar(maintenance):
        return np.full(horizon_months, float(maintenance), dtype=float)
    m = np.asarray(maintenance, dtype=float)
    if len(m) < horizon_months:
        out = np.zeros(horizon_months, dtype=float)
        out[: len(m)] = m
        return out
    return m[:horizon_months]


# -----------------------------------------------------------------------------
# Core computations
# -----------------------------------------------------------------------------


@dataclass
class NPVBreakdown:
    """Diagnostic view of an NPV computation.

    ``monthly_value`` is the undiscounted per-month value stream.
    ``monthly_value_pv`` is the discounted stream net of maintenance.
    ``cumulative_pv`` is the running cumulative NPV (starts at -C0).
    """

    npv: float
    production_cost: float
    monthly_value: np.ndarray
    monthly_maintenance: np.ndarray
    monthly_value_pv: np.ndarray
    cumulative_pv: np.ndarray
    monthly_rate: float


def article_npv(
    decay: DecayModel,
    conversion_rate: float,
    revenue_per_conversion: float,
    discount_rate: float,
    horizon_months: int,
    *,
    production_cost: float = 0.0,
    maintenance: Optional[Sequence[float] | np.ndarray | float] = None,
    annualized_rate: bool = True,
    return_breakdown: bool = False,
) -> float | NPVBreakdown:
    """Return NPV of a single article over ``horizon_months`` months.

    Parameters
    ----------
    decay
        A ``DecayModel`` that returns traffic at month ``t``.
    conversion_rate
        Share of monthly traffic that converts, in [0, 1].
    revenue_per_conversion
        Revenue generated per conversion, in currency units.
    discount_rate
        Discount rate. Interpreted as annual by default; pass
        ``annualized_rate=False`` to pass a pre-converted monthly rate.
    horizon_months
        Number of future months to discount (t = 1 .. horizon_months).
    production_cost
        Upfront writing cost C0, subtracted from NPV.
    maintenance
        Per-month maintenance cost. Scalar (constant), sequence, or None.
    annualized_rate
        Whether ``discount_rate`` is annual (default) or already monthly.
    return_breakdown
        If True, return an ``NPVBreakdown`` instead of a float.
    """
    if horizon_months <= 0:
        raise ValueError("article_npv: horizon_months must be positive.")
    if not 0.0 <= conversion_rate <= 1.0:
        raise ValueError("article_npv: conversion_rate must be in [0, 1].")
    if revenue_per_conversion < 0.0:
        raise ValueError("article_npv: revenue_per_conversion must be >= 0.")

    r_monthly = (
        monthly_discount_rate(discount_rate) if annualized_rate else discount_rate
    )
    if r_monthly <= -1.0:
        raise ValueError("article_npv: effective monthly rate must be > -1.")

    # Value is realised over months 1..H. Traffic at month t is decay(t).
    t_vals = np.arange(1, horizon_months + 1, dtype=float)
    traffic = np.asarray(decay.traffic(t_vals), dtype=float)
    traffic = np.clip(traffic, 0.0, None)

    value = traffic * conversion_rate * revenue_per_conversion
    maint = _coerce_maintenance(maintenance, horizon_months)

    discount = np.power(1.0 + r_monthly, t_vals)
    value_pv = (value - maint) / discount

    npv = -float(production_cost) + float(np.sum(value_pv))

    if return_breakdown:
        cumulative = np.cumsum(value_pv) - float(production_cost)
        return NPVBreakdown(
            npv=npv,
            production_cost=float(production_cost),
            monthly_value=value,
            monthly_maintenance=maint,
            monthly_value_pv=value_pv,
            cumulative_pv=cumulative,
            monthly_rate=r_monthly,
        )
    return npv


# -----------------------------------------------------------------------------
# IRR
# -----------------------------------------------------------------------------


def article_irr(
    decay: DecayModel,
    conversion_rate: float,
    revenue_per_conversion: float,
    writing_cost: float,
    horizon_months: int,
    *,
    maintenance: Optional[Sequence[float] | np.ndarray | float] = None,
    bounds: tuple[float, float] = (-0.99, 1000.0),
    tol: float = 1e-7,
    max_iter: int = 200,
) -> Optional[float]:
    """Return the annual rate at which NPV(traffic) equals ``writing_cost``.

    Bisection on the annual rate. Returns ``None`` when even a negative
    discount rate fails to recover the production cost (i.e. the traffic
    stream is too thin). ``bounds[1]`` should be large enough to bracket
    the root for highly profitable articles; the default (``1000``, i.e.
    10000%) is generous.
    """
    if writing_cost <= 0.0:
        raise ValueError("article_irr: writing_cost must be positive.")

    def npv_at(r_annual: float) -> float:
        return article_npv(
            decay=decay,
            conversion_rate=conversion_rate,
            revenue_per_conversion=revenue_per_conversion,
            discount_rate=r_annual,
            horizon_months=horizon_months,
            production_cost=writing_cost,
            maintenance=maintenance,
            annualized_rate=True,
        )

    lo, hi = bounds
    f_lo = npv_at(lo)
    f_hi = npv_at(hi)

    # If at the lowest rate NPV is still negative, the asset never pays back.
    if f_lo < 0.0:
        return None
    # If at the highest rate NPV is still positive, IRR is above bounds[1].
    if f_hi > 0.0:
        return float(hi)

    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        f_mid = npv_at(mid)
        if abs(f_mid) < tol:
            return float(mid)
        if f_mid > 0.0:
            lo = mid
        else:
            hi = mid
    return float(0.5 * (lo + hi))
