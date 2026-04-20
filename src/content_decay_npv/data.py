"""Synthetic data generators for content-traffic histories.

``generate_article_traffic`` returns a pandas DataFrame with one row per
article-month. Each article is drawn from one of four archetypes
(evergreen, trend, news, comparison), each with its own peak range,
half-life range and noise profile. The month-zero traffic is the peak;
subsequent months follow a hybrid decay curve with additive noise.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class _Archetype:
    name: str
    peak_range: tuple[float, float]
    half_life_range: tuple[float, float]  # months
    alpha_range: tuple[float, float]
    exp_weight_range: tuple[float, float]  # share of traffic that decays exponentially
    writing_cost_range: tuple[float, float]
    conv_range: tuple[float, float]
    rev_per_conv_range: tuple[float, float]
    noise_sigma: float  # fraction of mean


_ARCHETYPES: list[_Archetype] = [
    _Archetype(
        name="evergreen",
        peak_range=(150.0, 500.0),
        half_life_range=(24.0, 42.0),
        alpha_range=(0.4, 0.8),
        exp_weight_range=(0.2, 0.5),
        writing_cost_range=(2500.0, 6000.0),
        conv_range=(0.012, 0.028),
        rev_per_conv_range=(60.0, 120.0),
        noise_sigma=0.08,
    ),
    _Archetype(
        name="trend",
        peak_range=(250.0, 900.0),
        half_life_range=(8.0, 16.0),
        alpha_range=(0.9, 1.4),
        exp_weight_range=(0.55, 0.85),
        writing_cost_range=(1500.0, 3500.0),
        conv_range=(0.008, 0.018),
        rev_per_conv_range=(40.0, 90.0),
        noise_sigma=0.12,
    ),
    _Archetype(
        name="news",
        peak_range=(400.0, 1400.0),
        half_life_range=(1.5, 4.0),
        alpha_range=(1.3, 2.0),
        exp_weight_range=(0.85, 0.98),
        writing_cost_range=(600.0, 1800.0),
        conv_range=(0.003, 0.010),
        rev_per_conv_range=(25.0, 60.0),
        noise_sigma=0.18,
    ),
    _Archetype(
        name="comparison",
        peak_range=(200.0, 700.0),
        half_life_range=(10.0, 20.0),
        alpha_range=(0.7, 1.1),
        exp_weight_range=(0.4, 0.7),
        writing_cost_range=(1800.0, 4500.0),
        conv_range=(0.015, 0.038),
        rev_per_conv_range=(80.0, 150.0),
        noise_sigma=0.10,
    ),
]


def _draw(rng: np.random.Generator, bounds: tuple[float, float]) -> float:
    lo, hi = bounds
    return float(rng.uniform(lo, hi))


def generate_article_traffic(
    n_articles: int = 20,
    months: int = 24,
    seed: int | None = 7,
    archetypes: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Generate a synthetic per-month traffic dataset.

    Parameters
    ----------
    n_articles
        Number of articles to generate.
    months
        Observed history length (months since peak, inclusive of t=0).
    seed
        Seed for reproducibility. Pass ``None`` for non-deterministic output.
    archetypes
        Optional filter over archetype names (evergreen, trend, news,
        comparison). Defaults to all four.

    Returns
    -------
    DataFrame with columns:
        slug, category, month, traffic, writing_cost, conversion_rate,
        revenue_per_conversion, peak, half_life_months.
    """
    if n_articles <= 0:
        raise ValueError("generate_article_traffic: n_articles must be positive.")
    if months < 5:
        raise ValueError("generate_article_traffic: months must be >= 5.")

    rng = np.random.default_rng(seed)

    allowed = {a.name for a in _ARCHETYPES}
    if archetypes is not None:
        requested = set(archetypes)
        missing = requested - allowed
        if missing:
            raise ValueError(f"Unknown archetype(s): {sorted(missing)}")
        pool = [a for a in _ARCHETYPES if a.name in requested]
    else:
        pool = list(_ARCHETYPES)

    rows: list[dict] = []
    t_vals = np.arange(months, dtype=float)

    for i in range(n_articles):
        arch = pool[int(rng.integers(0, len(pool)))]
        peak = _draw(rng, arch.peak_range)
        half_life = _draw(rng, arch.half_life_range)
        lam = np.log(2.0) / max(half_life, 0.5)
        alpha = _draw(rng, arch.alpha_range)
        w = _draw(rng, arch.exp_weight_range)

        # Hybrid ground truth
        expo = np.exp(-lam * t_vals)
        plaw = np.power(1.0 + t_vals, -alpha)
        truth = peak * (w * expo + (1.0 - w) * plaw)

        # Multiplicative log-normal-ish noise
        noise = rng.normal(loc=1.0, scale=arch.noise_sigma, size=months)
        noise = np.clip(noise, 0.1, None)
        traffic = np.clip(truth * noise, 0.0, None)

        writing_cost = _draw(rng, arch.writing_cost_range)
        conv = _draw(rng, arch.conv_range)
        rpc = _draw(rng, arch.rev_per_conv_range)

        slug = f"{arch.name}-{i + 1:03d}"
        for m, val in enumerate(traffic):
            rows.append(
                {
                    "slug": slug,
                    "category": arch.name,
                    "month": m,
                    "traffic": float(val),
                    "writing_cost": writing_cost,
                    "conversion_rate": conv,
                    "revenue_per_conversion": rpc,
                    "peak": peak,
                    "half_life_months": half_life,
                }
            )

    return pd.DataFrame(rows)
