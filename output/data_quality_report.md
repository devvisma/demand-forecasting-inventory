# Data quality report (synthetic, seed 42)

- rows: 7300
- skus: 20
- days: 365
- holdout: 28
- promo_days: 200
- naive_mae: 9.49
- naive_mape: 14.03
- regression_mae: 6.92
- regression_mape: 9.83
- regression_wins: 19
- reorder_skus: 13
- total_order_qty: 12750

## Checks
- [PASS] complete_sku_days
- [PASS] demand_non_negative
- [PASS] backtest_all_skus_both_models
- [PASS] forecast_rows_complete
- [PASS] forecasts_non_negative
- [PASS] reorder_logic_consistent
- [PASS] order_qty_only_when_reorder
