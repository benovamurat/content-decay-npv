# Content Decay NPV

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![Status: research](https://img.shields.io/badge/status-research-orange.svg)](#)

A reference implementation of the content-as-capital-asset model. Treat each
SEO article as a depreciating investment with a fitted traffic-decay curve,
value it as a stream of discounted cash flows, compute a content IRR, and
allocate a refresh budget across the portfolio to maximise incremental NPV.

## What is this

`content-decay-npv` is a small Python library and a set of runnable examples
for modelling organic-search content the same way finance teams model
physical capital: purchase cost, depreciation schedule, maintenance cost,
useful life and discount rate. It takes a monthly traffic history per
article and returns:

- A fitted decay model (exponential, power-law, or hybrid), auto-selected by AIC.
- Per-article NPV, IRR, and payback.
- Portfolio-level NPV with and without a maintenance / refresh schedule.
- Sensitivity sweeps over refresh cadence, publication velocity, and CTR shifts.
- A greedy optimal-refresh allocator over a fixed budget.

## Why this exists

This repo is the computational companion to
[Compounding Advantage: Content Moats in SEO](https://productphilosophy.com/articles/compounding-advantage-content-moats-seo).
The essay argues that companies misprice content by expensing it quarterly
instead of capitalising it with a depreciation curve. The code here is the
machinery for doing the accounting correctly.

## Install

```bash
git clone https://github.com/benovamurat/content-decay-npv.git
cd content-decay-npv
python -m venv .venv
source .venv/bin/activate
pip install -e .[dev]
```

## Quickstart

```python
from content_decay_npv import (
    Article, Portfolio, MaintenanceSchedule,
    fit_best, generate_article_traffic,
)

# 1. Synthetic traffic histories for 10 articles over 24 months.
df = generate_article_traffic(n_articles=10, months=24, seed=11)

# 2. Fit a decay model per article.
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

# 3. Value the portfolio at a 12% annual discount rate over 60 months.
portfolio = Portfolio(articles=articles, discount_rate=0.12, horizon_months=60)
print(f"Total NPV: ${portfolio.total_npv:,.0f}")
print(portfolio.irr_by_article.sort_values(ascending=False).head())

# 4. What changes with an annual $500 refresh?
schedule = MaintenanceSchedule(cadence_months=12, cost=500.0, lift_factor=1.3, recover_months=6)
maintained = portfolio.with_maintenance(schedule)
print(f"Total NPV with refresh: ${maintained.total_npv:,.0f}")
```

Or run the two end-to-end scripts:

```bash
python examples/quickstart.py
python examples/refresh_allocator.py
```

## Method

### Decay models

A decay model maps months-since-peak to expected traffic. Three families
are supported; `fit_best` tries all three and returns the lowest-AIC fit.

**Exponential decay**

$$T(t) = T_\text{peak} \cdot e^{-\lambda t}, \quad t_{1/2} = \frac{\ln 2}{\lambda}$$

Natural for news- and trend-adjacent content, which drops quickly and
never recovers. `lam` is the per-month decay constant.

**Power-law decay**

$$T(t) = T_\text{peak} \cdot (1 + t)^{-\alpha}$$

Better for evergreen content where the tail stays meaningful for years.
`alpha` controls the tail heaviness.

**Hybrid decay**

$$T(t) = T_\text{peak} \bigl( w \cdot e^{-\lambda t} + (1 - w) \cdot (1 + t)^{-\alpha} \bigr), \quad w \in [0, 1]$$

A mixture for articles that have both a fast-fading news component and a
durable evergreen component. `w` is the share of traffic on the
exponential arm.

Each model is fitted with SciPy non-linear least squares. Model selection
uses Gaussian-residual AIC with penalties of `k = 2` for the two-parameter
models and `k = 4` for the hybrid.

### NPV

The net present value of an article over a horizon of `H` months is

$$\text{NPV} = -C_0 + \sum_{t=1}^{H} \frac{V_t - M_t}{(1 + r)^t},$$

with

$$V_t = T(t) \cdot \pi_c \cdot v_c,$$

where `C0` is the upfront writing cost, `pi_c` is the session-to-conversion
rate, `v_c` is revenue per conversion, `M_t` is scheduled maintenance in
month `t`, and `r` is the monthly discount rate (converted from an annual
rate via `r_month = (1 + r_year)^(1/12) - 1`). Discounting begins at
`t = 1`.

### Content IRR

The content IRR is the annual rate `r*` at which the NPV of the traffic
stream, net of maintenance, exactly equals the writing cost:

$$C_0 = \sum_{t=1}^{H} \frac{V_t - M_t}{(1 + r^*)^t}.$$

The solver uses bisection on the monthly rate over a conservative range
(annualised `[-0.99, 5.0]`). If the undiscounted stream never recovers the
cost, the solver returns `None`.

### Maintenance

A `MaintenanceSchedule` is parameterised by

- `cadence_months`: months between refreshes
- `cost`: cost per refresh event
- `lift_factor`: multiplicative lift applied to traffic after each refresh
- `recover_months`: number of months the lift persists before the curve
  returns to its decayed trajectory

This is a deliberately minimal proxy for refresh-driven rank recovery. In
practice the lift is keyword- and domain-specific.

### Refresh allocator

`optimal_refresh(portfolio, budget, cost_per_refresh, lift_factor)` scores
every article by the incremental NPV it would gain from a single refresh
event, sorts by incremental NPV, and greedily fills the budget. Greedy is
optimal when every item has identical cost (the problem collapses to
top-k).

## API

```
content_decay_npv
├── decay            ExponentialDecay, PowerLawDecay, HybridDecay, fit_best
├── npv              article_npv, article_irr, monthly_discount_rate
├── portfolio        Article, Portfolio, MaintenanceSchedule
├── allocator        optimal_refresh, RefreshPlan
├── sensitivity      sweep_refresh_cadence, sweep_new_articles_per_month, sweep_ctr_shift
├── plots            plot_decay_fit, plot_portfolio_trajectory
└── data             generate_article_traffic
```

## Worked example: a 10-article portfolio, with and without maintenance

Running `python examples/quickstart.py` on the bundled synthetic generator
(seed=11) produces roughly the following shape (numbers vary by seed and by
which archetypes get drawn):

```
Portfolio size:               10
Total NPV (no maintenance):   $31,058

Top-3 articles by content IRR (annual):
  trend-007            322.2%
  trend-003            295.9%
  news-010             234.4%

Total NPV (annual $500 refresh): $18,660  (delta = $-12,398)
```

Two points worth noting here:

1. The highest-IRR articles are short-half-life trend and news pieces.
   Their IRR is high because the upfront cost is low and the first few
   months of cash flow easily clear it. IRR is not the whole story.
2. Applying a uniform annual refresh across a portfolio dominated by
   fast-decaying content destroys NPV -- maintenance only pays where the
   underlying asset has enough durable traffic to recover. This is
   exactly why the companion essay argues against one-size-fits-all
   maintenance, and why `optimal_refresh` is per-article.

Run `python examples/refresh_allocator.py` to see the allocator applied to
a 25-article portfolio with a $5,000 refresh budget; the incremental NPV
is typically 3-5x the spend when the mix of evergreen and comparison
content is heavier.

## Limitations

- **Decay stationarity.** The models assume the underlying depreciation
  curve is stable. Algorithm updates, intent shifts and competitor entry
  all break this. For high-stakes use, refit on a rolling window.
- **Attribution error.** `conversion_rate` and `revenue_per_conversion`
  are treated as article-level constants. In reality both are functions
  of query mix, funnel position and attribution model. A 2x attribution
  error swings NPV by roughly 2x.
- **Discount-rate sensitivity.** NPV is highly sensitive to `r`. A move
  from 10% to 15% annual can knock 15-20% off a long-horizon NPV.
  Sensitivity sweeps over `r` are strongly recommended before any
  investment decision.
- **Independent articles.** The base model values each article in
  isolation. The portfolio effect (topical authority, internal link
  equity) is not modelled; the headline argument from the companion
  essay is that this understates durable content by a material factor.
- **No competitive dynamics.** The model does not react to competitor
  content. In winner-takes-most keyword clusters, a competitor's well-timed
  refresh can collapse your decay curve overnight.
- **Synthetic defaults.** The bundled generator is for demonstration.
  Replace it with your own Search Console or analytics export as soon as
  you have data.

## References

- Damodaran, A. (2012). *Investment Valuation: Tools and Techniques for
  Determining the Value of Any Asset* (3rd ed.). Wiley. Chapters on
  intangible asset valuation.
- Teece, D. J., Pisano, G., & Shuen, A. (1997). Dynamic capabilities and
  strategic management. *Strategic Management Journal*, 18(7), 509-533.
- Gupta, S., & Lehmann, D. R. (2003). Customers as assets. *Journal of
  Interactive Marketing*, 17(1), 9-24.
- Rogers, E. M. (2003). *Diffusion of Innovations* (5th ed.). Free Press.
- Ahrefs (2023). *Content Decay Study: How Long Do Pages Maintain
  Rankings?* Analysis of 2 million pages tracked over 5 years.

```bibtex
@book{damodaran2012investment,
  title     = {Investment Valuation: Tools and Techniques for Determining the Value of Any Asset},
  author    = {Damodaran, Aswath},
  edition   = {3},
  year      = {2012},
  publisher = {Wiley}
}

@article{teece1997dynamic,
  title     = {Dynamic capabilities and strategic management},
  author    = {Teece, David J. and Pisano, Gary and Shuen, Amy},
  journal   = {Strategic Management Journal},
  volume    = {18},
  number    = {7},
  pages     = {509--533},
  year      = {1997}
}

@article{gupta2003customers,
  title     = {Customers as assets},
  author    = {Gupta, Sunil and Lehmann, Donald R.},
  journal   = {Journal of Interactive Marketing},
  volume    = {17},
  number    = {1},
  pages     = {9--24},
  year      = {2003}
}

@book{rogers2003diffusion,
  title     = {Diffusion of Innovations},
  author    = {Rogers, Everett M.},
  edition   = {5},
  year      = {2003},
  publisher = {Free Press}
}

@misc{ahrefs2023decay,
  title        = {Content Decay Study: How Long Do Pages Maintain Rankings?},
  author       = {{Ahrefs}},
  year         = {2023},
  howpublished = {Ahrefs Research}
}
```

## License

MIT - see [LICENSE](./LICENSE). Copyright 2026 Murat Ova.
