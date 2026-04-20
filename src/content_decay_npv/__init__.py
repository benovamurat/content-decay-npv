"""Content Decay NPV.

A small library that models SEO articles as depreciating capital assets.
Fit traffic-decay curves, compute per-article and portfolio NPV, solve for
Content IRR, run sensitivity sweeps, and allocate a refresh budget to
maximise incremental NPV.
"""

from .decay import (
    DecayModel,
    ExponentialDecay,
    PowerLawDecay,
    HybridDecay,
    fit_best,
)
from .npv import article_npv, article_irr, monthly_discount_rate
from .portfolio import Portfolio, Article, MaintenanceSchedule
from .allocator import optimal_refresh, RefreshPlan
from .data import generate_article_traffic
from . import plots

__all__ = [
    "DecayModel",
    "ExponentialDecay",
    "PowerLawDecay",
    "HybridDecay",
    "fit_best",
    "article_npv",
    "article_irr",
    "monthly_discount_rate",
    "Portfolio",
    "Article",
    "MaintenanceSchedule",
    "optimal_refresh",
    "RefreshPlan",
    "generate_article_traffic",
    "plots",
]

__version__ = "0.1.0"
