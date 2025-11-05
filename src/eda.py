"""Exploratory Data Analysis utilities and plot generation."""

from __future__ import annotations

import os
from typing import Dict, Any, List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def _save_plot(path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def eda_metrics_summary(df: pd.DataFrame) -> Dict[str, Any]:
    """Compute key EDA metrics for dashboard-like summary."""
    summary: Dict[str, Any] = {}
    if "value_sales" in df.columns:
        summary["total_value_sales"] = float(df["value_sales"].sum())
        summary["avg_value_sales"] = float(df["value_sales"].mean())
    if "volume_sales" in df.columns:
        summary["total_volume_sales"] = float(df["volume_sales"].sum())
        summary["avg_volume_sales"] = float(df["volume_sales"].mean())
    return summary


def detect_price_spikes(df: pd.DataFrame, out_csv: str, group_key: str = "sku", price_col: str = "average_price", threshold: float = 0.5) -> str:
    """Detect month-over-month price spikes per group.

    A spike is flagged when |pct_change| >= threshold (default 50%).
    Saves a CSV with columns: group, year, month, price, pct_change, is_spike.
    Returns path to the saved CSV.
    """
    if price_col not in df.columns or "year" not in df.columns or "month" not in df.columns:
        return ""
    if group_key not in df.columns:
        # fallback to brand if sku not present
        if "brand" in df.columns:
            group_key = "brand"
        else:
            return ""

    tmp = df.copy()
    tmp = tmp[[group_key, "year", "month", price_col]].dropna()
    if tmp.empty:
        return ""
    tmp["date"] = pd.to_datetime(dict(year=tmp["year"].astype(int), month=tmp["month"].astype(int), day=1))
    agg = tmp.groupby([group_key, "date"], as_index=False)[price_col].mean()
    agg = agg.sort_values([group_key, "date"])  # ensure correct order
    agg["pct_change"] = agg.groupby(group_key)[price_col].pct_change()
    agg["is_spike"] = (agg["pct_change"].abs() >= threshold).astype(int)
    # Expand back to year/month columns
    agg["year"] = agg["date"].dt.year
    agg["month"] = agg["date"].dt.month

    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    agg[[group_key, "year", "month", price_col, "pct_change", "is_spike"]].to_csv(out_csv, index=False)
    return out_csv


def _group_plot(df: pd.DataFrame, group_col: str, value_col: str, title: str, out_path: str, top_n: int | None = 20) -> None:
    if group_col not in df.columns or value_col not in df.columns:
        return
    agg = (
        df.groupby(group_col, dropna=False)[value_col]
        .sum()
        .sort_values(ascending=False)
    )
    if top_n:
        agg = agg.head(top_n)
    plt.figure(figsize=(10, 6))
    sns.barplot(x=agg.values, y=agg.index, orient="h")
    plt.title(title)
    plt.xlabel(f"Total {value_col}")
    plt.ylabel(group_col)
    _save_plot(out_path)


def run_eda_and_save_plots(df: pd.DataFrame, plots_dir: str) -> Dict[str, str]:
    """Generate and save EDA plots; return dictionary of plot paths by name."""
    outputs: Dict[str, str] = {}

    # Trends by city/brand/manufacturer/class
    for col in ["city", "brand", "manufacturer", "product_class", "class"]:
        if col in df.columns and "value_sales" in df.columns:
            out = os.path.join(plots_dir, f"value_sales_by_{col}.png")
            _group_plot(df, col, "value_sales", f"Value Sales by {col.title()}", out)
            outputs[f"value_sales_by_{col}"] = out

    # Year & Month trends
    if "year" in df.columns and "value_sales" in df.columns:
        out = os.path.join(plots_dir, "value_sales_by_year.png")
        _group_plot(df, "year", "value_sales", "Value Sales by Year", out, top_n=None)
        outputs["value_sales_by_year"] = out
    if "month" in df.columns and "value_sales" in df.columns:
        out = os.path.join(plots_dir, "value_sales_by_month.png")
        _group_plot(df, "month", "value_sales", "Value Sales by Month", out, top_n=None)
        outputs["value_sales_by_month"] = out

    # Price vs Sales relationship
    if "price" in df.columns and "value_sales" in df.columns:
        plt.figure(figsize=(8, 6))
        sns.scatterplot(data=df, x="price", y="value_sales", alpha=0.4)
        plt.title("Price vs Value Sales")
        out = os.path.join(plots_dir, "price_vs_value_sales.png")
        _save_plot(out)
        outputs["price_vs_value_sales"] = out

    # Correlation matrix for numerical variables
    num_df = df.select_dtypes(include=[np.number])
    if not num_df.empty:
        corr = num_df.corr(numeric_only=True)
        plt.figure(figsize=(10, 8))
        sns.heatmap(corr, annot=False, cmap="coolwarm", center=0)
        plt.title("Correlation Matrix (Numeric)")
        out = os.path.join(plots_dir, "correlation_matrix.png")
        _save_plot(out)
        outputs["correlation_matrix"] = out

    # Top 5 and bottom 5 products by value_sales (by brand if available)
    if "brand" in df.columns and "value_sales" in df.columns:
        prod_sales = df.groupby("brand")["value_sales"].sum().sort_values(ascending=False)
        top5 = prod_sales.head(5)
        bottom5 = prod_sales.tail(5)
        for name, series in [("top5_brands", top5), ("bottom5_brands", bottom5)]:
            plt.figure(figsize=(8, 4))
            sns.barplot(x=series.values, y=series.index, orient="h")
            plt.title(name.replace("_", " ").title())
            out = os.path.join(plots_dir, f"{name}.png")
            _save_plot(out)
            outputs[name] = out

    # SKU-level top/bottom if sku exists
    if "sku" in df.columns and "value_sales" in df.columns:
        sku_sales = df.groupby("sku")["value_sales"].sum().sort_values(ascending=False)
        top5s = sku_sales.head(5)
        bottom5s = sku_sales.tail(5)
        for name, series in [("top5_skus", top5s), ("bottom5_skus", bottom5s)]:
            plt.figure(figsize=(8, 4))
            sns.barplot(x=series.values, y=series.index, orient="h")
            plt.title(name.replace("_", " ").title())
            out = os.path.join(plots_dir, f"{name}.png")
            _save_plot(out)
            outputs[name] = out

    # Seasonal or temporal patterns: if year & month exist
    if {"year", "month", "value_sales"}.issubset(df.columns):
        ts = df.groupby(["year", "month"]) ["value_sales"].sum().reset_index()
        ts["date"] = pd.to_datetime(dict(year=ts["year"].astype(int), month=ts["month"].astype(int), day=1))
        plt.figure(figsize=(10, 4))
        sns.lineplot(data=ts.sort_values("date"), x="date", y="value_sales", marker="o")
        plt.title("Temporal Pattern of Value Sales")
        out = os.path.join(plots_dir, "temporal_value_sales.png")
        _save_plot(out)
        outputs["temporal_value_sales"] = out

    return outputs


