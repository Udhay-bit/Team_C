"""
Analysis Layer: Financial Data Analysis, Product Performance Analysis,
and Business Trend Analysis.
"""

from typing import Dict, Any
import pandas as pd


def calculate_financial_kpis(df: pd.DataFrame) -> Dict[str, float]:
    """Calculate key financial performance indicators."""
    if df.empty:
        return {
            "total_sales": 0.0,
            "total_revenue": 0.0,
            "total_expenses": 0.0,
            "total_profit": 0.0,
            "profit_margin_pct": 0.0,
            "avg_order_revenue": 0.0,
        }

    total_sales = float(df["sales"].sum())
    total_revenue = float(df["revenue"].sum())
    total_expenses = float(df["expenses"].sum())
    total_profit = float(df["profit"].sum())
    profit_margin_pct = (total_profit / total_revenue * 100.0) if total_revenue > 0 else 0.0
    avg_order_revenue = float(df["revenue"].mean())

    return {
        "total_sales": total_sales,
        "total_revenue": total_revenue,
        "total_expenses": total_expenses,
        "total_profit": total_profit,
        "profit_margin_pct": profit_margin_pct,
        "avg_order_revenue": avg_order_revenue,
    }


def analyze_product_performance(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate sales, revenue, expenses, and profit by product."""
    if df.empty:
        return pd.DataFrame(columns=["product", "sales", "revenue", "expenses", "profit", "profit_margin_pct"])

    grouped = (
        df.groupby("product", as_index=False)[["sales", "revenue", "expenses", "profit"]]
        .sum()
        .sort_values("revenue", ascending=False)
        .reset_index(drop=True)
    )
    grouped["profit_margin_pct"] = grouped.apply(
        lambda r: (r["profit"] / r["revenue"] * 100.0) if r["revenue"] > 0 else 0.0,
        axis=1,
    )
    return grouped


def analyze_monthly_trends(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate sales, revenue, expenses, and profit by month."""
    if df.empty:
        return pd.DataFrame(columns=["month", "sales", "revenue", "expenses", "profit"])

    temp = df.copy()
    temp["month"] = pd.to_datetime(temp["date"]).dt.to_period("M").dt.to_timestamp()
    monthly = (
        temp.groupby("month", as_index=False)[["sales", "revenue", "expenses", "profit"]]
        .sum()
        .sort_values("month")
        .reset_index(drop=True)
    )
    monthly["sales_mom_pct"] = monthly["sales"].pct_change().fillna(0.0) * 100.0
    return monthly


def analyze_yearly_trends(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate sales, revenue, expenses, and profit by year."""
    if df.empty:
        return pd.DataFrame(columns=["year", "sales", "revenue", "expenses", "profit"])

    temp = df.copy()
    temp["year"] = pd.to_datetime(temp["date"]).dt.year
    yearly = (
        temp.groupby("year", as_index=False)[["sales", "revenue", "expenses", "profit"]]
        .sum()
        .sort_values("year")
        .reset_index(drop=True)
    )
    return yearly
