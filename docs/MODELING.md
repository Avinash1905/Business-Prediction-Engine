# Modeling Guide

## Time-Series Forecasting

- **Simple Exponential Smoothing (`ets`)**: Best for level-stationary series without strong trend or seasonality. Controlled by smoothing parameter `alpha ∈ (0, 1)`.
- **Holt Linear Trend (`holt`)**: Tracks both level (`alpha`) and additive slope (`beta`). Preferred for steady upward or downward revenue trajectories.
- **Seasonal Naive (`seasonal_naive`)**: Repeats the last observed cycle of length `season_length`. Strong baseline for periodic weekly/quarterly patterns.
- **Moving Average (`moving_average`)**: Smooth rolling baseline resilient to isolated spikes.
- **Prediction Intervals**: Computed using residual standard deviation scaled by `z * σ * sqrt(h)` across forecast step `h`, ensuring interval width grows with uncertainty horizon.

## Business & Unit-Economics Metrics

- **Retention Curve**: `S(t) = (1 - c)^t` for constant monthly churn rate `c`.
- **Discounted CLV**: `(ARPU × gross_margin) / (churn_rate + discount_rate)`.
- **Net Revenue Retention (NRR)**: `(start_mrr + expansion - contraction - churn) / start_mrr`.
- **Economic Order Quantity (EOQ)**: `sqrt(2 × D × S / H)`, balancing annual ordering cost and holding cost.

## Simulation & Decisioning

- **Monte Carlo Scenarios**: Multiplicative monthly growth drawn from `N(growth_mean, growth_std)` net of `churn_rate`, seeded for reproducibility.
- **Drift Detection**:
  - `PSI < 0.10`: Stable (`none`)
  - `0.10 <= PSI < 0.20`: Moderate shift (`moderate`)
  - `PSI >= 0.20`: Significant drift (`high`) — investigate upstream data pipelines or schedule retraining.
  - Pair PSI with the two-sample **KS statistic** to detect localized CDF divergence independent of histogram binning.

## Validation Best Practices

- Always preserve temporal ordering and use point-in-time lookups when joining historical features to avoid target leakage.
- Track both discrimination (`ROC-AUC`) and probability calibration (`Brier score`, `ECE`) for churn/propensity classifiers.
- Compare candidate models against `naive` and `seasonal_naive` baselines before promoting to `production`.
