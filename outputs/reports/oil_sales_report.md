## Oil Sales Data Analysis and Prediction System

### Overview
This report summarizes data cleaning, EDA, modeling, and insights for the edible oils sales dataset (2022–2023).

### Data Cleaning Summary
CSV summary saved at: `cleaning_summary.csv`

Cleaning Strategy:
- Standardized categorical text (strip, lowercase)
- Numeric conversion for year/month/price/size/value/volume
- Fixed negatives -> NaN then imputed (numeric median, categorical mode)
- IQR-based outlier capping
- Dropped duplicates

### EDA Plots

- value_sales_by_city: ![](../plots/value_sales_by_city.png)
- value_sales_by_brand: ![](../plots/value_sales_by_brand.png)
- value_sales_by_manufacturer: ![](../plots/value_sales_by_manufacturer.png)
- value_sales_by_class: ![](../plots/value_sales_by_class.png)
- value_sales_by_year: ![](../plots/value_sales_by_year.png)
- value_sales_by_month: ![](../plots/value_sales_by_month.png)
- correlation_matrix: ![](../plots/correlation_matrix.png)
- top5_brands: ![](../plots/top5_brands.png)
- bottom5_brands: ![](../plots/bottom5_brands.png)
- top5_skus: ![](../plots/top5_skus.png)
- bottom5_skus: ![](../plots/bottom5_skus.png)
- temporal_value_sales: ![](../plots/temporal_value_sales.png)

### Price Spike Summary
If available, see `price_spikes_summary.csv` for month-over-month average price spikes (|pct_change| ≥ 50%) at SKU/brand level.

| sku | year | month | average_price | pct_change | is_spike |
|---|---|---|---|---|---|
| HILAL VEGETABLE 0.2L PLUS | 2022 | 10 | 81.0 | 6.363636363636363 | 1 |
| BAYTNA CANOLA 10L FAMILY PACK | 2023 | 4 | 140.0 | 6.0 | 1 |
| SABAYA CANOLA 0.5L ECO | 2022 | 9 | 71.0 | 5.454545454545454 | 1 |
| RAWABI CANOLA 0.5L | 2023 | 1 | 81.0 | 4.92538405267008 | 1 |
| NAJMA SUNFLOWER 0.2L | 2022 | 11 | 61.0 | 4.545454545454546 | 1 |
| NOUR VEGETABLE 0.2L FAMILY PACK | 2024 | 10 | 61.0 | 4.545454545454546 | 1 |
| HILAL CANOLA 0.5L ECO | 2024 | 8 | 61.0 | 4.213675213675214 | 1 |
| RIMAL SUNFLOWER 1L FAMILY PACK | 2024 | 4 | 101.0 | 4.05 | 1 |
| SABAYA COCONUT 0.6L TWIN PACK | 2024 | 9 | 101.0 | 4.05 | 1 |
| SABAYA VEGETABLE 4.5L TWIN PACK | 2024 | 9 | 101.0 | 4.05 | 1 |

### EDA Summary Metrics
| Metric | Value |
|---|---|
| total_value_sales | 1099679.75 |
| avg_value_sales | 549.839875 |
| total_volume_sales | 19007.7 |
| avg_volume_sales | 9.50385 |

### Regression Models

- linear_regression:

| Metric | Value |
|---|---|
| rmse | 185.7118389069123 |
| mae | 139.04573774202782 |
| r2 | 0.8705600535950742 |

- random_forest_regressor:

| Metric | Value |
|---|---|
| rmse | 37.456803563363216 |
| mae | 14.581407874999982 |
| r2 | 0.9947343671964641 |

**Best Regression**: random_forest_regressor (by rmse: 37.456803563363216)

### Classification Models

- logistic_regression:

| Metric | Value |
|---|---|
| accuracy | 0.935 |
| precision | 0.9583333333333334 |
| recall | 0.9108910891089109 |
| f1 | 0.934010152284264 |

- random_forest_classifier:

| Metric | Value |
|---|---|
| accuracy | 0.9475 |
| precision | 0.9458128078817734 |
| recall | 0.9504950495049505 |
| f1 | 0.9481481481481482 |

**Best Classification**: random_forest_classifier (by f1: 0.9481481481481482)

### Time-based Evaluation

Holdout month: 2024-12-01

Holdout (Regression):
| Metric | Value |
|---|---|
| rmse | 97.59844021284952 |
| mae | 27.87263706896554 |
| r2 | 0.9698304411060075 |

TimeSeriesSplit CV (Regression):
Fold 1:
| Metric | Value |
|---|---|
| rmse | 51.493997928593274 |
| mae | 28.411782799999997 |
| r2 | 0.9902375740944661 |

Fold 2:
| Metric | Value |
|---|---|
| rmse | 59.601602076315295 |
| mae | 22.55866560000002 |
| r2 | 0.987311852475169 |

Fold 3:
| Metric | Value |
|---|---|
| rmse | 42.60028203388103 |
| mae | 15.520464599999983 |
| r2 | 0.9935637033843643 |


### Model Selection Rationale
Regression: selected random_forest_regressor for lowest RMSE. Classification: selected random_forest_classifier for highest F1.

### Business Insights

1. **Observation**: Brand 'gulf gold' leads total value sales.
   - Evidence: gulf gold total value_sales ≈ 127,004.
   - Recommended action: Prioritize inventory and promotions for top brand; expand distribution in strong cities.
2. **Observation**: City performance varies significantly (best: al baha).
   - Evidence: Top city al baha vs. bottom city al ahsa gap suggests allocation opportunity.
   - Recommended action: Reallocate marketing spend and stock towards top cities; test targeted campaigns in low cities.
3. **Observation**: Seasonal spikes detected in specific months.
   - Evidence: Peak observed around 2022-12.
   - Recommended action: Increase stock and promotional intensity 4–6 weeks before peak months.
4. **Observation**: Defined 'High Sales' as at/above median value_sales.
   - Evidence: Median split threshold ≈ 368.
   - Recommended action: Use this threshold for short-term targeting; refine with time-series models next.

### Next Steps
- Consider time-series forecasting (Prophet, SARIMAX) for monthly demand.
- Explore price elasticity modeling per city/brand.
- Add store-level features and promotions for uplift modeling.
 
### Assumptions & Data Limitations
- All-missing columns are dropped; if business-critical (e.g., size/price bracket), enrich data upstream.
- Median threshold used for High/Low classification; different thresholds change class balance.
- IQR capping and non-negativity floors may attenuate extreme outliers.
- Time-based evaluation uses last month as holdout; seasonality beyond observed range is not guaranteed.
