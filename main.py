"""Main runner for Oil Sales Data Analysis and Prediction System.

This script orchestrates:
- Data loading and preprocessing
- Exploratory Data Analysis (EDA) and plot generation
- Machine learning (regression and classification) training and evaluation
- Business insights generation
- Markdown report creation

Outputs are stored under `outputs/plots/`, `models/`, and `outputs/reports/`.
"""

from __future__ import annotations

import os
from typing import Dict, Any

from src.data_processing import load_dataset, clean_dataset, build_cleaning_summary
from src.eda import run_eda_and_save_plots, eda_metrics_summary, detect_price_spikes
from src.modeling import train_and_evaluate_models
from src.insights import generate_business_insights
from src.report import generate_markdown_report


DATA_PATH = os.path.join("data", "oil_sales_assignment_dataset.csv")
PLOTS_DIR = os.path.join("outputs", "plots")
REPORTS_DIR = os.path.join("outputs", "reports")
MODELS_DIR = os.path.join("models")


def ensure_directories() -> None:
    for d in [PLOTS_DIR, REPORTS_DIR, MODELS_DIR]:
        os.makedirs(d, exist_ok=True)


def main() -> None:
    ensure_directories()

    # Step 1: Data Loading & Preprocessing
    raw_df = load_dataset(DATA_PATH)
    cleaned_df, cleaning_artifacts = clean_dataset(raw_df)
    cleaning_summary_df = build_cleaning_summary(cleaning_artifacts)
    cleaning_summary_path = os.path.join(REPORTS_DIR, "cleaning_summary.csv")
    cleaning_summary_df.to_csv(cleaning_summary_path, index=False)

    # Step 2: EDA
    eda_outputs = run_eda_and_save_plots(cleaned_df, PLOTS_DIR)
    # Price spike detection summary
    spikes_csv = os.path.join(REPORTS_DIR, "price_spikes_summary.csv")
    spikes_path = detect_price_spikes(cleaned_df, spikes_csv, group_key="sku", price_col="average_price", threshold=0.5)
    eda_summary = eda_metrics_summary(cleaned_df)

    # Step 3: Machine Learning Models
    modeling_results = train_and_evaluate_models(cleaned_df, MODELS_DIR, PLOTS_DIR)

    # Step 4: Business Insights
    insights = generate_business_insights(cleaned_df, modeling_results)

    # Step 5: Report Generation
    report_path = os.path.join(REPORTS_DIR, "oil_sales_report.md")
    generate_markdown_report(
        report_path=report_path,
        cleaning_summary_path=cleaning_summary_path,
        eda_outputs=eda_outputs,
        eda_summary=eda_summary,
        modeling_results=modeling_results,
        insights=insights,
        plots_dir=PLOTS_DIR,
        spikes_csv_path=spikes_path,
    )

    print("Pipeline completed. Report:", report_path)


if __name__ == "__main__":
    main()


