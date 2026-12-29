# Demand Forecasting & Inventory Optimisation

**Status:** MVP built locally, not yet uploaded. Project 10 of 10 data projects.
Synthetic data (seed 42).

Forecasts daily demand for 20 SKUs, backtests two models honestly on a
28-day holdout, then converts the winning forecast into reorder points and
order quantities with safety stock.

## Architecture
```
generate_demand()      -> 20 SKUs x 365 days (trend + weekly seasonality
                          + promo spikes on ~3% of days + noise)
backtest()             -> last 28 days held out; seasonal-naive vs
                          trend+day-of-week regression (numpy least squares)
reorder_plan()         -> per-SKU winning model forecasts next 28 days;
                          reorder point = 7-day lead-time demand
                          + safety stock (z=1.65, ~95% service level);
                          order qty = 14 days of forecast demand
main()                 -> dashboard.html, forecast.csv, reorder_plan.csv,
                          inventory.db
```

## Results (synthetic, seed 42)
- **7,300 SKU-days**; 200 promo days injected
- 28-day backtest: seasonal-naive **MAE 9.49 / MAPE 14.03%** vs regression
  **MAE 6.92 / MAPE 9.83%** — regression wins for **19/20 SKUs**
- Reorder plan: **13/20 SKUs** at/below reorder point, total order quantity
  **12,750 units**; the other 7 need no order
- Data-quality checks: **7/7 PASS**; tests: **5/5 pass**

## Run it
```bash
pip install pandas numpy pytest
python src/pipeline.py
pytest -q
open output/dashboard.html
```

## Design decisions
- A naive baseline is mandatory: the regression only earns its place by
  beating seasonal-naive on a true holdout it never saw.
- Promo is excluded from forecast features — future promos are unknown at
  forecast time, so including it would leak.
- Per-SKU model selection by backtest MAE, not one model forced on all SKUs.
- Safety stock scales with demand variability (sigma x sqrt(lead time)),
  so volatile SKUs carry more buffer than stable ones.

## 60-second interview explanation
"Twenty synthetic SKUs with a year of daily demand — trend, weekly
seasonality and promo spikes. I hold out the last 28 days and backtest two
forecasters: seasonal-naive, which repeats last week, and a trend plus
day-of-week regression. Regression wins on 19 of 20 SKUs, cutting MAPE from
14% to under 10%. Then each SKU's winning model forecasts the next month,
and I turn that into inventory decisions: reorder point is lead-time demand
plus safety stock at a 95% service level, and 13 SKUs need reordering now."

## Roadmap
- [x] EDA-ready data, baseline + regression, backtest, reorder logic, dashboard
- [ ] Upload to GitHub; scikit-learn/XGBoost + holiday effects (per scaffold)
- [ ] Rolling-origin backtest, service-level simulation, Streamlit app

## Honesty note
Scaffolded with AI assistance; built and explained incrementally by visma rai.
Data is synthetic and labelled as such; metrics above are from the seed-42 run.
