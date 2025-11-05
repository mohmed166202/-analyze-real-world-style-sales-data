# Oil Sales Data Analysis and Prediction System

A modular Python pipeline for cleaning, analyzing, modeling, and reporting on edible oil sales data (2022–2023). Built for reproducibility, clarity, and review by data/ML teams.

## Highlights
- Robust preprocessing with transparent audit trail (cleaning summary CSV)
- EDA with saved plots and a dashboard-like Markdown report
- Baseline ML for both value and volume prediction, plus high/low classification
- Time-based validation (last-month holdout + TimeSeriesSplit CV)
- Price spike detection (Top 10 spikes embedded in report)
- Insights and recommendations for business stakeholders

## Repository Structure
```
D:\\Marktir
├─ data/
│  └─ oil_sales_assignment_dataset.csv
├─ models/                     # Saved trained models (.joblib)
├─ outputs/
│  ├─ plots/                   # EDA charts
│  └─ reports/
│     ├─ oil_sales_report.md   # Primary report
│     ├─ oil_sales_report.pdf  # PDF (if reportlab available)
│     ├─ oil_sales_report.html # HTML fallback (always generated)
│     ├─ cleaning_summary.csv  # Detailed cleaning audit
│     └─ price_spikes_summary.csv  # MoM price spike summary
├─ src/
│  ├─ __init__.py
│  ├─ data_processing.py       # Loading, cleaning, and summary
│  ├─ eda.py                   # EDA metrics, plots, spike detection
│  ├─ modeling.py              # Regression (value, volume) & classification
│  ├─ insights.py              # Business insights generation
│  └─ report.py                # Report assembly (MD + PDF/HTML)
└─ main.py                     # Orchestrates the full pipeline
```

## Quickstart
1) Create and activate a Python 3.10+ environment.

2) Install dependencies:
```bash
pip install -U pandas numpy seaborn matplotlib scikit-learn joblib reportlab
```
Note: `reportlab` is optional; without it you still get Markdown + HTML reports.

3) Place the dataset at `data/oil_sales_assignment_dataset.csv`.

4) Run the pipeline:
```bash
python main.py
```

5) Review outputs:
- Report: `outputs/reports/oil_sales_report.md` (HTML and PDF if available)
- Cleaning audit: `outputs/reports/cleaning_summary.csv`
- Price spikes: `outputs/reports/price_spikes_summary.csv`
- Plots: `outputs/plots/`
- Models: `models/`

## What the Pipeline Does
### 1) Data Loading & Preprocessing (`src/data_processing.py`)
- Standardizes categorical text (trim, lowercase)
- Converts numeric-like fields (year, month, price, size, value_sales, volume_sales, price_bracket)
- Handles negatives (set to NaN → imputed), clamps `month` to 1–12
- Imputes missing values (numeric: mean/median; categorical: mode)
- Caps outliers via IQR; hard-floors price/value/volume at 0
- Drops exact duplicates and fully-missing columns
- Produces a detailed `cleaning_summary.csv` with:
  - dtype changes, missing before/after
  - imputed_fraction per column
  - outlier bounds and clipped_fraction
  - dropped_all_missing features

### 2) EDA & Visualization (`src/eda.py`)
- Aggregations and charts by city, brand, manufacturer, class, year, month
- Top/Bottom 5 by brand and SKU
- Correlation heatmap and temporal trend line
- Price vs value sales scatter (if price available)
- Price spike detection (MoM) at SKU level (fallback to brand) with configurable threshold (default 50%)

### 3) Modeling (`src/modeling.py`)
- Feature preprocessing via pipelines (OHE + imputation)
- Targets:
  - Value regression: LinearRegression, RandomForestRegressor
  - Volume regression: LinearRegression, RandomForestRegressor
  - Classification (High vs Low): LogisticRegression, RandomForestClassifier (median threshold)
- Train/test split (80/20) with metrics:
  - Regression: RMSE, MAE, R²
  - Classification: Accuracy, Precision, Recall, F1
- Best models chosen by metric (RMSE for regression, F1 for classification) and saved to `models/`
- Time-based evaluation (if year/month present):
  - Last-month holdout regression metrics
  - TimeSeriesSplit(3) CV regression metrics

### 4) Insights (`src/insights.py`)
- 3–5 concise, actionable insights: top brand, city allocation, seasonality, thresholding, and price–sales relation

### 5) Reporting (`src/report.py`)
- Assembles a Markdown report with:
  - Cleaning strategy and links to the cleaning audit
  - EDA metrics and all plots (embedded)
  - Top 10 price spikes table (inline)
  - Model metrics (value regression, volume regression, classification)
  - Time-based evaluation block
  - Model selection rationale
  - Business insights
  - Assumptions & Data Limitations
- Exports PDF (if `reportlab` installed) and always writes an HTML fallback

## Review Notes for Teams
- Reproducibility: All steps are orchestrated by `main.py`; outputs are written deterministically with a fixed random seed for splits.
- Traceability: `cleaning_summary.csv` and `price_spikes_summary.csv` provide a transparent audit trail for data modifications and anomaly flags.
- Modularity: Each stage is encapsulated in a dedicated module for easy testing and iteration.
- Extensibility: Swap encoders, add target encoders, or extend models (e.g., GradientBoosting, XGBoost) with minimal changes.
- Time-aware validation: Includes a last-month holdout and TSCV for better generalization checks.

## Assumptions & Limitations
- Fully-missing columns are dropped. If business-critical (e.g., size/price bracket), enrich upstream.
- High/Low classification uses the median threshold; a business-specific threshold may be preferable.
- IQR capping and non-negativity floors stabilize training but may reduce the influence of true extremes.
- Time-based evaluation uses the latest observed month; behavior beyond observed seasonality is not guaranteed.

## Next Steps (Optional Enhancements)
- Add SKU/city-wise price elasticity models and uplift modeling for promotions
- Introduce time-series forecasting (Prophet, SARIMAX) and hierarchical reconciliation (city → brand → SKU)
- Add SHAP-based explainability for model interpretability
- Build a Streamlit dashboard to interactively explore trends and predictions

## Troubleshooting
- PDF not generated: Install `reportlab` or use the generated `.html`/`.md` reports.
- Warnings about all-missing columns: They are dropped automatically and documented in `cleaning_summary.csv`.
- Convergence warnings: Already mitigated by higher max_iter in logistic regression; can switch solvers or scale features if needed.

## License
Internal/assignment use. Adapt as required for production.


