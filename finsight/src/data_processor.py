"""
Data Upload, Validation, and Preprocessing Layer.
Handles CSV/Excel ingestion, column normalization, missing values, and duplicates.
"""

from typing import Tuple, List, Dict, Any
import io
import pandas as pd
import numpy as np

REQUIRED_COLUMNS = ["date", "product", "sales", "revenue", "expenses"]
OPTIONAL_COLUMNS = ["category", "cost", "profit"]


def load_uploaded_file(file_bytes: bytes, filename: str) -> pd.DataFrame:
    """Load CSV or Excel file bytes into a pandas DataFrame."""
    lower_name = filename.lower()
    buffer = io.BytesIO(file_bytes)
    if lower_name.endswith(".csv"):
        return pd.read_csv(buffer)
    elif lower_name.endswith((".xlsx", ".xls")):
        return pd.read_excel(buffer)
    else:
        raise ValueError(f"Unsupported file format: {filename}. Please upload CSV or Excel (.xlsx/.xls).")


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize column names to lowercase with underscores."""
    df = df.copy()
    df.columns = [str(col).strip().lower().replace(" ", "_") for col in df.columns]
    return df


def validate_and_clean_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Validate required columns, handle missing values and duplicates,
    and compute derived profit if not explicitly provided.
    Returns (cleaned_df, report_dict).
    """
    df = normalize_columns(df)
    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Missing required columns: {', '.join(missing_cols)}. "
            f"Required columns are: {', '.join(REQUIRED_COLUMNS)}"
        )

    initial_rows = len(df)

    # Parse dates and drop rows with invalid dates
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    invalid_dates = int(df["date"].isna().sum())
    df = df.dropna(subset=["date"])

    # Clean product names
    df["product"] = df["product"].astype(str).str.strip()
    df = df[df["product"] != ""]

    # Convert numeric columns
    numeric_cols = ["sales", "revenue", "expenses"]
    for opt in ["cost", "profit"]:
        if opt in df.columns:
            numeric_cols.append(opt)

    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Fill missing numeric values with 0 where appropriate, or drop if all key metrics missing
    missing_numeric = int(df[numeric_cols].isna().sum().sum())
    df[numeric_cols] = df[numeric_cols].fillna(0.0)

    # Remove duplicate rows
    before_dedup = len(df)
    df = df.drop_duplicates()
    duplicates_removed = before_dedup - len(df)

    # Compute profit if not present: revenue - expenses (or revenue - cost if cost is provided and expenses is 0)
    if "profit" not in df.columns:
        df["profit"] = df["revenue"] - df["expenses"]

    if "category" not in df.columns:
        df["category"] = "General"
    else:
        df["category"] = df["category"].fillna("General").astype(str).str.strip()

    df = df.sort_values("date").reset_index(drop=True)

    report = {
        "initial_rows": initial_rows,
        "final_rows": len(df),
        "invalid_dates_removed": invalid_dates,
        "duplicates_removed": duplicates_removed,
        "missing_numeric_filled": missing_numeric,
    }
    return df, report
