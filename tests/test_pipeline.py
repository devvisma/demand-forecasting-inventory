import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from pipeline import generate_demand, run_pipeline, seasonal_naive  # noqa: E402

RESULT = run_pipeline()


def test_generation_deterministic():
    assert generate_demand().equals(generate_demand())
    assert len(RESULT["demand"]) == 20 * 365


def test_seasonal_naive_repeats_last_week():
    g = RESULT["demand"].query("sku == 'SKU-01'").sort_values("date")
    pred = seasonal_naive(g)
    assert len(pred) == 28
    assert list(pred[:7]) == list(g.tail(7)["demand"].astype(float))


def test_backtest_regression_beats_naive():
    m = RESULT["metrics"]
    assert len(RESULT["backtest"]) == 40  # 20 SKUs x 2 models
    assert m["regression_mae"] < m["naive_mae"]
    assert m["regression_mape"] < m["naive_mape"]


def test_forecast_and_reorder_plan():
    plan, forecast = RESULT["plan"], RESULT["forecast"]
    assert len(plan) == 20 and len(forecast) == 20 * 28
    assert (forecast["forecast"] >= 0).all()
    reorder = plan[plan["status"] == "REORDER"]
    assert (reorder["current_stock"] <= reorder["reorder_point"]).all()
    assert (reorder["order_qty"] > 0).all()
    assert (plan.loc[plan["status"] == "OK", "order_qty"] == 0).all()


def test_quality_checks():
    assert all(RESULT["checks"].values())
