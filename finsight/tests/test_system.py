import math
import os
import tempfile
import pandas as pd

from src.sample_data import generate_sample_data
from src.data_processor import validate_and_clean_data
from src.database import save_records, load_records
from src.analyzer import (
    calculate_financial_kpis,
    analyze_product_performance,
    analyze_monthly_trends,
)
from src.forecaster import train_and_forecast


def test_data_validation_and_cleaning():
    raw = generate_sample_data()
    # Inject a duplicate and an invalid date
    dup_row = raw.iloc[[0]].copy()
    bad_row = raw.iloc[[1]].copy()
    bad_row["date"] = "not-a-date"
    dirty = pd.concat([raw, dup_row, bad_row], ignore_index=True)

    cleaned, report = validate_and_clean_data(dirty)
    assert report["duplicates_removed"] == 1
    assert report["invalid_dates_removed"] == 1
    assert "profit" in cleaned.columns
    assert len(cleaned) == len(raw)


def test_sqlite_roundtrip():
    raw = generate_sample_data()
    cleaned, _ = validate_and_clean_data(raw)

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "test.db")
        saved_count = save_records(cleaned, db_path=db_path)
        assert saved_count == len(cleaned)

        loaded = load_records(db_path=db_path)
        assert len(loaded) == len(cleaned)
        assert set(cleaned.columns).issubset(set(loaded.columns))


def test_financial_and_product_analysis():
    raw = generate_sample_data()
    cleaned, _ = validate_and_clean_data(raw)

    kpis = calculate_financial_kpis(cleaned)
    assert kpis["total_revenue"] > 0
    assert math.isclose(
        kpis["total_profit"],
        kpis["total_revenue"] - kpis["total_expenses"],
        rel_tol=1e-4,
    )

    prod_df = analyze_product_performance(cleaned)
    assert len(prod_df) == 5
    assert prod_df["revenue"].is_monotonic_decreasing

    monthly = analyze_monthly_trends(cleaned)
    assert len(monthly) == 24


def test_ml_sales_forecasting():
    raw = generate_sample_data()
    cleaned, _ = validate_and_clean_data(raw)

    result = train_and_forecast(cleaned, horizon=6, target_col="sales")
    assert result["best_model"] in {"Linear Regression", "Random Forest", "Gradient Boosting"}
    assert len(result["metrics"]) == 3
    assert set(["MAE", "RMSE", "MAPE (%)"]).issubset(result["metrics"].columns)
    assert len(result["forecast"]) == 6
    assert (result["forecast"]["predicted_sales"] >= 0).all()
