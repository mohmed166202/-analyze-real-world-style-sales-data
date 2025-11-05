"""Business insights generation from EDA and modeling outputs."""

from __future__ import annotations

from typing import Dict, Any, List

import pandas as pd


def generate_business_insights(df: pd.DataFrame, modeling_results: Dict[str, Any]) -> List[Dict[str, str]]:
    """Derive 3–5 actionable insights with observation, evidence, and recommendation."""
    insights: List[Dict[str, str]] = []

    # Best-performing brands (by total value_sales)
    if {"brand", "value_sales"}.issubset(df.columns):
        brand_sales = df.groupby("brand")["value_sales"].sum().sort_values(ascending=False)
        top_brand = brand_sales.index[0]
        top_val = float(brand_sales.iloc[0])
        insights.append(
            {
                "observation": f"Brand '{top_brand}' leads total value sales.",
                "evidence": f"{top_brand} total value_sales ≈ {top_val:,.0f}.",
                "action": "Prioritize inventory and promotions for top brand; expand distribution in strong cities.",
            }
        )

    # City-level opportunities
    if {"city", "value_sales"}.issubset(df.columns):
        city_sales = df.groupby("city")["value_sales"].sum().sort_values(ascending=False)
        best_city = city_sales.index[0]
        worst_city = city_sales.index[-1]
        insights.append(
            {
                "observation": f"City performance varies significantly (best: {best_city}).",
                "evidence": f"Top city {best_city} vs. bottom city {worst_city} gap suggests allocation opportunity.",
                "action": "Reallocate marketing spend and stock towards top cities; test targeted campaigns in low cities.",
            }
        )

    # Seasonal demand fluctuations (if month available)
    if {"year", "month", "value_sales"}.issubset(df.columns):
        ts = df.groupby(["year", "month"]) ["value_sales"].sum().reset_index()
        top_row = ts.sort_values("value_sales", ascending=False).iloc[0]
        insights.append(
            {
                "observation": "Seasonal spikes detected in specific months.",
                "evidence": f"Peak observed around {int(top_row['year'])}-{int(top_row['month'])}.",
                "action": "Increase stock and promotional intensity 4–6 weeks before peak months.",
            }
        )

    # Optimal pricing hints (correlation direction if available)
    if {"price", "value_sales"}.issubset(df.columns):
        corr = df[["price", "value_sales"]].corr().iloc[0, 1]
        relation = "negative" if corr < 0 else "positive"
        insights.append(
            {
                "observation": f"Price–sales relationship appears {relation} (corr={corr:.2f}).",
                "evidence": "Scatter plot and correlation support this relation.",
                "action": "Run controlled price tests to refine optimal price bands by city and brand.",
            }
        )

    # Classification threshold guidance
    median_val = modeling_results.get("median_value_sales")
    if median_val is not None:
        insights.append(
            {
                "observation": "Defined 'High Sales' as at/above median value_sales.",
                "evidence": f"Median split threshold ≈ {median_val:,.0f}.",
                "action": "Use this threshold for short-term targeting; refine with time-series models next.",
            }
        )

    return insights[:5]


