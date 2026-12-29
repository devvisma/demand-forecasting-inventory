"""Demand Forecasting & Inventory Optimisation MVP (synthetic data, seed 42).

Simulates 365 days of daily demand for 20 SKUs (trend + weekly seasonality +
promo spikes + noise). Backtests two forecasters on the last 28 days —
seasonal-naive (same weekday last week) vs trend+day-of-week linear regression
(numpy least squares, no ML library needed) — then turns the better model's
forecast into reorder points and order quantities with safety stock.

Outputs: output/dashboard.html, output/data_quality_report.md,
output/forecast.csv, output/reorder_plan.csv, SQLite output/inventory.db.
"""
import os
import random
import sqlite3
from datetime import date, timedelta

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
START, DAYS, SKUS, HOLDOUT, LEAD_TIME = date(2026, 1, 1), 365, 20, 28, 7
CATEGORIES = ["Electronics", "Apparel", "Grocery", "Home", "Beauty"]


def generate_demand(seed=42):
    rng = random.Random(seed); np_rng = np.random.default_rng(seed)
    rows = []
    for s in range(SKUS):
        base, trend = rng.uniform(18, 90), rng.uniform(-0.015, 0.06)
        weekly = [rng.uniform(0.75, 1.35) for _ in range(7)]
        for d in range(DAYS):
            day = START + timedelta(days=d)
            promo = 1.7 if rng.random() < 0.03 else 1.0
            demand = max(0, round((base + trend * d) * weekly[day.weekday()] * promo
                                  + np_rng.normal(0, base * 0.12)))
            rows.append(dict(date=day, sku=f"SKU-{s+1:02d}",
                             category=CATEGORIES[s % len(CATEGORIES)],
                             demand=int(demand), promo=int(promo > 1)))
    df = pd.DataFrame(rows); df["date"] = pd.to_datetime(df["date"])
    return df


def seasonal_naive(train, horizon=HOLDOUT):
    last_week = train.tail(7)["demand"].to_numpy(dtype=float)
    return np.tile(last_week, int(np.ceil(horizon / 7)))[:horizon]


def regression_forecast(train, horizon=HOLDOUT):
    """Trend + day-of-week dummies via least squares; promo excluded (unknown ahead)."""
    t = np.arange(len(train), dtype=float)
    dow = train["date"].dt.weekday.to_numpy()
    X = np.column_stack([np.ones(len(train)), t] +
                        [(dow == k).astype(float) for k in range(1, 7)])
    coef, *_ = np.linalg.lstsq(X, train["demand"].to_numpy(dtype=float), rcond=None)
    future_dates = pd.date_range(train["date"].max() + timedelta(days=1), periods=horizon)
    tf = np.arange(len(train), len(train) + horizon, dtype=float)
    dowf = future_dates.weekday.to_numpy()
    Xf = np.column_stack([np.ones(horizon), tf] +
                         [(dowf == k).astype(float) for k in range(1, 7)])
    return np.maximum(0, Xf @ coef), future_dates


def backtest(df):
    rows = []
    for sku, g in df.groupby("sku"):
        g = g.sort_values("date")
        train, test = g.iloc[:-HOLDOUT], g.iloc[-HOLDOUT:]
        actual = test["demand"].to_numpy(dtype=float)
        for name, pred in [("seasonal_naive", seasonal_naive(train)),
                           ("trend_dow_regression", regression_forecast(train)[0])]:
            rows.append(dict(sku=sku, model=name,
                             mae=float(np.mean(np.abs(actual - pred))),
                             mape=float(np.mean(np.abs(actual - pred) / np.maximum(actual, 1)) * 100)))
    return pd.DataFrame(rows)


def reorder_plan(df, bt):
    """Forecast next 28d with each SKU's better model; reorder point = lead-time
    demand + safety stock (z=1.65, ~95% service level); order qty = 14d demand."""
    best = bt.loc[bt.groupby("sku")["mae"].idxmin()].set_index("sku")["model"].to_dict()
    rng = random.Random(7)
    rows, forecasts = [], []
    for sku, g in df.groupby("sku"):
        g = g.sort_values("date")
        if best[sku] == "seasonal_naive":
            pred = seasonal_naive(g); dates = pd.date_range(g["date"].max() + timedelta(days=1), periods=HOLDOUT)
        else:
            pred, dates = regression_forecast(g)
        daily, sigma = float(np.mean(pred)), float(g["demand"].tail(90).std())
        lead_demand = daily * LEAD_TIME
        safety = 1.65 * sigma * np.sqrt(LEAD_TIME)
        stock = int(rng.uniform(0.3, 2.2) * lead_demand)  # synthetic current stock
        reorder_point = lead_demand + safety
        rows.append(dict(sku=sku, category=g["category"].iloc[0], model=best[sku],
                         forecast_daily=round(daily, 1), current_stock=stock,
                         reorder_point=round(reorder_point),
                         order_qty=int(round(daily * 14)) if stock <= reorder_point else 0,
                         status="REORDER" if stock <= reorder_point else "OK"))
        forecasts += [dict(sku=sku, date=d.date(), forecast=round(float(p), 1))
                      for d, p in zip(dates, pred)]
    return pd.DataFrame(rows), pd.DataFrame(forecasts)


def run_pipeline(write=True):
    df = generate_demand()
    bt = backtest(df)
    plan, forecast = reorder_plan(df, bt)
    summary = bt.groupby("model")[["mae", "mape"]].mean().round(2)
    metrics = dict(rows=len(df), skus=SKUS, days=DAYS, holdout=HOLDOUT,
                   promo_days=int(df["promo"].sum()),
                   naive_mae=float(summary.loc["seasonal_naive", "mae"]),
                   naive_mape=float(summary.loc["seasonal_naive", "mape"]),
                   regression_mae=float(summary.loc["trend_dow_regression", "mae"]),
                   regression_mape=float(summary.loc["trend_dow_regression", "mape"]),
                   regression_wins=int((plan["model"] == "trend_dow_regression").sum()),
                   reorder_skus=int((plan["status"] == "REORDER").sum()),
                   total_order_qty=int(plan["order_qty"].sum()))
    checks = {
        "complete_sku_days": len(df) == SKUS * DAYS and not df["demand"].isna().any(),
        "demand_non_negative": bool((df["demand"] >= 0).all()),
        "backtest_all_skus_both_models": len(bt) == SKUS * 2,
        "forecast_rows_complete": len(forecast) == SKUS * HOLDOUT,
        "forecasts_non_negative": bool((forecast["forecast"] >= 0).all()),
        "reorder_logic_consistent": bool(((plan["status"] == "REORDER") ==
                                          (plan["current_stock"] <= plan["reorder_point"])).all()),
        "order_qty_only_when_reorder": bool((plan.loc[plan["status"] == "OK", "order_qty"] == 0).all()),
    }
    if write:
        out = os.path.join(ROOT, "output"); os.makedirs(out, exist_ok=True)
        forecast.to_csv(os.path.join(out, "forecast.csv"), index=False)
        plan.to_csv(os.path.join(out, "reorder_plan.csv"), index=False)
        with sqlite3.connect(os.path.join(out, "inventory.db")) as con:
            plan.to_sql("reorder_plan", con, if_exists="replace", index=False)
            bt.to_sql("backtest", con, if_exists="replace", index=False)
        with open(os.path.join(out, "data_quality_report.md"), "w") as f:
            f.write("# Data quality report (synthetic, seed 42)\n\n")
            for k, v in metrics.items(): f.write(f"- {k}: {v}\n")
            f.write("\n## Checks\n")
            for k, v in checks.items(): f.write(f"- [{'PASS' if v else 'FAIL'}] {k}\n")
        rows = "".join(f"<tr><td>{r.sku}</td><td>{r.category}</td><td>{r.model}</td>"
                       f"<td>{r.forecast_daily}</td><td>{r.current_stock}</td>"
                       f"<td>{r.reorder_point}</td><td>{r.order_qty}</td><td>{r.status}</td></tr>"
                       for r in plan.itertuples())
        with open(os.path.join(out, "dashboard.html"), "w") as f:
            f.write(f"""<!doctype html><html><head><meta charset='utf-8'>
<title>Demand Forecasting & Inventory</title><style>body{{font-family:system-ui;margin:2rem;background:#0f172a;color:#e2e8f0}}
table{{border-collapse:collapse}}td,th{{border:1px solid #334155;padding:.4rem .7rem}}</style></head><body>
<h1>Demand Forecasting &amp; Inventory Optimisation</h1>
<p>Synthetic data (seed 42): {SKUS} SKUs × {DAYS} days. 28-day backtest —
seasonal-naive MAE {metrics['naive_mae']} (MAPE {metrics['naive_mape']}%) vs
trend+day-of-week regression MAE {metrics['regression_mae']} (MAPE {metrics['regression_mape']}%).
SKUs to reorder now: {metrics['reorder_skus']}/{SKUS}.</p>
<table><tr><th>SKU</th><th>Category</th><th>Model</th><th>Forecast/day</th><th>Stock</th><th>Reorder point</th><th>Order qty</th><th>Status</th></tr>{rows}</table>
</body></html>""")
    return dict(demand=df, backtest=bt, plan=plan, forecast=forecast,
                metrics=metrics, checks=checks)


if __name__ == "__main__":
    r = run_pipeline()
    print(r["metrics"]); print(r["checks"])
    print(r["plan"].to_string(index=False))
