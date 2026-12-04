# Retail Demand Forecasting

**Store forecasting, promotions and competition** · Retail / Operations

[![ci](https://github.com/ayman-stat/powerbi-retail-network/actions/workflows/ci.yml/badge.svg)](https://github.com/ayman-stat/powerbi-retail-network/actions/workflows/ci.yml) · [Research notebooks](ds/README.md) · [Model card](ds/model_card.md) · [Architecture](docs/architecture.md) · [Case study](https://mohamedaymanstat.vercel.app/case-studies/retail-network-performance) · [Portfolio](https://mohamedaymanstat.vercel.app) · [CV](https://mohamedaymanstat.vercel.app/resume.pdf)

**Business question:** How much will each store sell over the next six weeks, and how are promotions and new competitors associated with sales?

| Dataset / evidence | Scale or validation | Headline result |
| :--- | :--- | :--- |
| 1,115 stores | 1,017,209 store-days | 7.9% holdout MAPE vs 11.0% for a naive rule |

**Recommendation:** Retain the published gradient-boosting champion: the tuned challenger does not improve the holdout. Forecast intervals need further calibration.

> **Evidence type: public data.** Rossmann Store Sales (Kaggle, 2015): 1,115 stores, Jan 2013 - Jul 2015. Promotion and competitor effects are observational estimates, not randomised ones. Results are historical analyses or offline simulations unless explicitly identified as randomized experimental estimates. No client or employer data is used, and no deployment is claimed.

[![Network overview — report preview](docs/img/01-network-overview.png)](docs/img/01-network-overview.png)

**Explore:** [Key findings](#key-findings) · [Research workflow](#research-workflow) · [Research evidence](#research-evidence) · [Dashboard gallery](#dashboard-gallery) · [Reproduce the report](#reproduce-the-report) · [Engineering checks](#engineering-checks)

## Decision context

Support staffing, promotion and network planning with store-level forecasts and observational effect estimates.

**Evidence boundary:** Weekday matching and fixed effects reduce confounding but do not establish randomization. Difference-in-differences relies on parallel trends, no anticipation and limited spillovers.

**Release gate:** Validate forecast coverage across stores and seasons; check promotion economics, pre-trends and sensitivity to concurrent changes before operational decisions.

This is an independent public-data case study, not a deployed client system. See the [architecture and reproducibility guide](docs/architecture.md) and the [model card](ds/model_card.md).

## Key findings

- 2015 sales are up 3.3% like-for-like, driven by bigger baskets; like-for-like footfall is flat (-0.4%).
- Promotions are associated with 39% higher daily sales (weekday-matched): about half from more shoppers, half from bigger baskets. The loyalty promotion shows no lift.
- A nearby competitor opening is associated with an estimated 7% decline in sales (difference in differences); one in three loses 10% or more.
- Footfall swings 30% across the week: staff to the peak, not the average.
- The forecast cuts error by 28% vs a naive baseline (an 8-week median by store, weekday and promotion): 7.9% vs 11.0% MAPE on six unseen weeks.

## Semantic model and business intelligence

- A slide-in filter panel per page (button + display-only bookmarks) with page-specific slicers, a Clear all button and a filter breadcrumb.
- Like-for-like sales and footfall in DAX (same stores, same months).
- Weekday-matched promotion uplift, decomposed into traffic and ticket.

## Machine learning

- Forecast: gradient boosting on log sales with 27 features (calendar, promotions, holidays and distance to them, store encodings from the training window only).
- Backtest: trained to 18 Jun 2015, tested on 19 Jun - 31 Jul 2015 (the Kaggle horizon); RMSPE 0.110 vs 0.148 for the baseline.
- Competition: difference-in-differences event study on 131 competitor openings.

## Research workflow

Three notebooks reproduce the report's forecast and causal numbers exactly, then test them harder ([ds/README](ds/README.md), [model card](ds/model_card.md)):

- [01 · EDA and time series](ds/notebooks/01_eda_time_series.ipynb): data audit, seasonality (weekday, payday, Christmas), STL and autocorrelation.
- [02 · Forecast model](ds/notebooks/02_forecast_model.ipynb): a four-fold rolling-origin backtest. The published model beats every baseline in every fold (MAPE 7.7-8.2% vs 10.3-12.2%) and a tuned LightGBM challenger does not beat it. Also covers error analysis, P10-P90 intervals, SHAP and staff-hours.
- [03 · Causal effects](ds/notebooks/03_causal_effects.ipynb):
  - Promotions: +39% (95% CI +37% to +41%) with fixed effects and week-clustered errors.
  - Competitor openings: −7.9% (95% CI −9.8% to −6.0%) in an event study with flat pre-trends, placebo tests and a distance dose-response.

## Research evidence

| Rolling forecast evaluation | Competitor event study |
| :---: | :---: |
| [![Rolling forecast evaluation](ds/figures/02-backtest.png)](ds/figures/02-backtest.png) | [![Competitor event study](ds/figures/03-competitor-event-study.png)](ds/figures/03-competitor-event-study.png) |

## Dashboard gallery

| Page | Preview |
|---|---|
| 1. Network overview | <img src="docs/img/01-network-overview.png" width="420"> |
| 2. Store league table | <img src="docs/img/02-store-league-table.png" width="420"> |
| 3. Promotions | <img src="docs/img/03-promotions.png" width="420"> |
| 4. Competition | <img src="docs/img/04-competition.png" width="420"> |
| 5. Calendar & staffing | <img src="docs/img/05-calendar-staffing.png" width="420"> |
| 6. Sales forecast | <img src="docs/img/06-sales-forecast.png" width="420"> |
| 7. About & method | <img src="docs/img/07-about-method.png" width="420"> |
| Filter panel (open) | <img src="docs/img/08-filter-panel.png" width="420"> |

## Design

- Identity: **Retail**: warm white, orange and charcoal, underline-tab navigation, soft card shadows, and a slide-in filter panel on every page.
- Every page states its finding as the title, names its source in the footer and uses readable field names.
- Value-driven colour (gradients) on bars, conditional formatting in tables, numbers right-aligned under right-aligned headers.
- Each report in this portfolio has its own visual identity; see the other repos linked below.

## Data

- [Rossmann Store Sales (Kaggle competition, 2015)](https://www.kaggle.com/competitions/rossmann-store-sales): 1,017,209 daily store records, Jan 2013 - Jul 2015; store-to-state map from entron/entity-embedding-rossmann. Licence: Kaggle competition rules.

The source licence does not allow redistribution, so `data/` is not committed. To rebuild it, download the source files into `.raw/` as described at the top of `etl/build_data.py`, then run the ETL.

## Reproduce the report

1. Open `RetailNetwork.pbip` in Power BI Desktop (October 2026 or later; PBIR and DAX user-defined functions).
2. Build the data (step below), set the `DataSource` parameter to `Local` and `LocalDataFolder` to this repo's `data\` folder, then refresh.
3. To rebuild everything from source:

```bash
pip install pandas numpy scikit-learn scipy openpyxl xlrd pyarrow
python etl/build_data.py      # source data -> data/*.csv (and models, where relevant)
python build/model.py         # writes the TMDL semantic model
python build/report.py        # writes the PBIR report
```

The report and model are generated from code (`build/`, using a shared design toolkit), so every visual, measure and page is reviewable in a diff.

## Engineering checks

```bash
python -m pip install -r requirements-ci.txt
ruff check ds tests
pytest -q
```

These synthetic-data checks do not regenerate the datasets, execute all research notebooks, or validate the Power BI report in Desktop. For the full data-science workflow, follow [ds/README.md](ds/README.md).

## Limitations

- 180 stores have no data for Jul - Dec 2014 (a gap in the source); like-for-like compares only store-months present in both years.
- Competition data records only the nearest competitor.

## Related case studies

- [Olist Marketplace Performance](https://github.com/ayman-stat/powerbi-olist-marketplace): E-commerce / marketplace
- [Retail Bank Campaign Strategy](https://github.com/ayman-stat/powerbi-bank-campaign-strategy): Banking / direct marketing
- [CVM Command Centre: retention, churn and offer experiments](https://github.com/ayman-stat/powerbi-cvm-experiments): CVM / retention / experimentation
- [Card Portfolio & Risk](https://github.com/ayman-stat/powerbi-card-portfolio-risk): Payments / cards / credit risk
- [Telecom Churn & Subscriber Value](https://github.com/ayman-stat/powerbi-telecom-churn-value): Telecom / CVM

---
## Work with me

Mohamed Ayman, Senior Data Scientist: customer analytics, experimentation and applied statistics. Open to senior roles (remote, or relocating to KSA, UAE or Qatar), part-time contracts and scoped projects.

[Hire me](https://mohamedaymanstat.vercel.app/hire) · [Consulting services](https://mohamedaymanstat.vercel.app/services) · [Case study](https://mohamedaymanstat.vercel.app/case-studies/retail-network-performance) · [Portfolio](https://mohamedaymanstat.vercel.app) · [CV (PDF)](https://mohamedaymanstat.vercel.app/resume.pdf) · [LinkedIn](https://www.linkedin.com/in/mohamed-ghareb/) · [GitHub](https://github.com/ayman-stat)
