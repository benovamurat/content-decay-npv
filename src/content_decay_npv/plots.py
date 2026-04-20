"""Matplotlib helpers for visual diagnostics.

Two plots:

* ``plot_decay_fit`` --- observed monthly traffic vs. fitted decay curve.
* ``plot_portfolio_trajectory`` --- monthly traffic and cumulative NPV
  over the full horizon for a ``Portfolio``.

Both helpers accept an optional ``ax`` so they compose inside a figure grid,
and return the axes for further styling.
"""

from __future__ import annotations

from typing import Optional

import matplotlib.pyplot as plt
import numpy as np

from .decay import DecayModel
from .portfolio import Portfolio


def plot_decay_fit(
    traffic_series,
    model: DecayModel,
    ax: Optional[plt.Axes] = None,
    *,
    title: str = "Decay fit",
    show_half_life: bool = True,
):
    """Scatter observed traffic and overlay the fitted decay curve."""
    y = np.asarray(traffic_series, dtype=float)
    t = np.arange(len(y), dtype=float)
    if ax is None:
        _, ax = plt.subplots(figsize=(7.5, 4.5))

    ax.scatter(t, y, s=22, alpha=0.75, label="observed")
    t_fine = np.linspace(0, len(y) - 1, 300)
    ax.plot(
        t_fine,
        np.asarray(model.traffic(t_fine), dtype=float),
        color="#c14343",
        linewidth=2.0,
        label=f"{type(model).__name__} fit",
    )

    if show_half_life:
        hl = model.half_life(max_months=len(y) * 10)
        if hl is not None:
            ax.axvline(
                hl,
                color="#444",
                linestyle="--",
                alpha=0.5,
                label=f"half-life ~ {hl:.1f} mo",
            )

    ax.set_xlabel("Months since peak")
    ax.set_ylabel("Monthly traffic")
    ax.set_title(title)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best", framealpha=0.9)
    return ax


def plot_portfolio_trajectory(
    portfolio: Portfolio,
    n_months: Optional[int] = None,
    ax: Optional[plt.Axes] = None,
    *,
    title: str = "Portfolio trajectory",
):
    """Twin-axis plot: monthly traffic (bar) and cumulative NPV (line)."""
    df = portfolio.forecast(n_months)
    if ax is None:
        _, ax = plt.subplots(figsize=(8.5, 4.8))

    ax.bar(
        df["month"],
        df["traffic"],
        color="#b9cdd6",
        edgecolor="#5d7884",
        linewidth=0.3,
        label="monthly traffic",
    )
    ax.set_xlabel("Month")
    ax.set_ylabel("Monthly traffic (sessions)")
    ax.set_title(title)
    ax.grid(True, alpha=0.25)

    ax2 = ax.twinx()
    ax2.plot(
        df["month"],
        df["cumulative_pv"],
        color="#2b6a8a",
        linewidth=2.0,
        label="cumulative NPV",
    )
    ax2.axhline(0, color="#666", linewidth=0.7, linestyle=":")
    ax2.set_ylabel("Cumulative NPV")

    lines_1, labels_1 = ax.get_legend_handles_labels()
    lines_2, labels_2 = ax2.get_legend_handles_labels()
    ax.legend(lines_1 + lines_2, labels_1 + labels_2, loc="best", framealpha=0.9)
    return ax
