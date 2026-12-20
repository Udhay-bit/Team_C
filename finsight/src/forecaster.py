"""
Machine Learning Layer: Sales Forecasting using Scikit-learn.
Prepares time-series features, trains & evaluates candidate models (MAE, RMSE, MAPE),
selects the best model, and forecasts future sales.
"""

from typing import Dict, Any, Tuple, List
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


FEATURE_COLS = [
    "time_idx",
    "month_num",
    "quarter",
    "sin_month",
    "cos_month",
    "lag_1",
    "lag_2",
    "lag_3",
    "rolling_mean_3",
]


def _compute_mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Mean Absolute Percentage Error, guarding against zero actuals."""
    mask = y_true != 0
    if not np.any(mask):
        return 0.0
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100.0)


def prepare_monthly_series(df: pd.DataFrame, target_col: str = "sales") -> pd.DataFrame:
    """Aggregate raw records into a continuous monthly time series."""
    temp = df.copy()
    temp["month"] = pd.to_datetime(temp["date"]).dt.to_period("M").dt.to_timestamp()
    monthly = (
        temp.groupby("month", as_index=False)[target_col]
        .sum()
        .sort_values("month")
        .reset_index(drop=True)
    )
    return monthly


def _build_features(series_df: pd.DataFrame, target_col: str = "sales") -> pd.DataFrame:
    """Create calendar, trend, lag, and rolling features for forecasting."""
    feat = series_df.copy()
    feat["time_idx"] = np.arange(len(feat), dtype=float)
    feat["month_num"] = feat["month"].dt.month.astype(float)
    feat["quarter"] = feat["month"].dt.quarter.astype(float)
    feat["sin_month"] = np.sin(2 * np.pi * feat["month_num"] / 12.0)
    feat["cos_month"] = np.cos(2 * np.pi * feat["month_num"] / 12.0)
    feat["lag_1"] = feat[target_col].shift(1)
    feat["lag_2"] = feat[target_col].shift(2)
    feat["lag_3"] = feat[target_col].shift(3)
    feat["rolling_mean_3"] = feat[target_col].shift(1).rolling(window=3, min_periods=1).mean()
    return feat


def train_and_forecast(
    df: pd.DataFrame,
    horizon: int = 6,
    target_col: str = "sales",
) -> Dict[str, Any]:
    """
    Train candidate Scikit-learn models on historical monthly data,
    evaluate on a chronological holdout split, and forecast `horizon` future months.
    """
    monthly = prepare_monthly_series(df, target_col=target_col)
    if len(monthly) < 8:
        raise ValueError(
            f"At least 8 months of historical data are required for forecasting (found {len(monthly)})."
        )

    feat_df = _build_features(monthly, target_col=target_col).dropna().reset_index(drop=True)
    if len(feat_df) < 5:
        raise ValueError("Insufficient data after feature engineering for train/test evaluation.")

    test_size = max(2, int(len(feat_df) * 0.2))
    train_df = feat_df.iloc[:-test_size]
    test_df = feat_df.iloc[-test_size:]

    X_train, y_train = train_df[FEATURE_COLS], train_df[target_col].values
    X_test, y_test = test_df[FEATURE_COLS], test_df[target_col].values

    candidates = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=150, random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=150, random_state=42),
    }

    metrics_list: List[Dict[str, Any]] = []
    best_name = None
    best_rmse = float("inf")
    best_test_preds = None

    for name, model in candidates.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        mae = float(mean_absolute_error(y_test, preds))
        rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
        mape = _compute_mape(y_test, preds)
        metrics_list.append({"model": name, "MAE": mae, "RMSE": rmse, "MAPE (%)": mape})
        if rmse < best_rmse:
            best_rmse = rmse
            best_name = name
            best_test_preds = preds

    # Refit best model on full engineered dataset for future forecasting
    final_model = candidates[best_name]
    final_model.fit(feat_df[FEATURE_COLS], feat_df[target_col].values)

    # Iterative multi-step forecast
    history = monthly[[ "month", target_col ]].copy()
    last_time_idx = float(len(monthly) - 1)
    future_rows = []

    for step in range(1, horizon + 1):
        next_month = history["month"].iloc[-1] + pd.DateOffset(months=1)
        t_idx = last_time_idx + step
        m_num = float(next_month.month)
        q_num = float(next_month.quarter)
        lag_1 = float(history[target_col].iloc[-1])
        lag_2 = float(history[target_col].iloc[-2])
        lag_3 = float(history[target_col].iloc[-3])
        roll_3 = float(history[target_col].iloc[-3:].mean())

        X_next = pd.DataFrame(
            [{
                "time_idx": t_idx,
                "month_num": m_num,
                "quarter": q_num,
                "sin_month": np.sin(2 * np.pi * m_num / 12.0),
                "cos_month": np.cos(2 * np.pi * m_num / 12.0),
                "lag_1": lag_1,
                "lag_2": lag_2,
                "lag_3": lag_3,
                "rolling_mean_3": roll_3,
            }]
        )
        pred_val = max(0.0, float(final_model.predict(X_next)[0]))
        future_rows.append({"month": next_month, f"predicted_{target_col}": pred_val})
        history = pd.concat(
            [history, pd.DataFrame([{"month": next_month, target_col: pred_val}])],
            ignore_index=True,
        )

    eval_df = test_df[["month", target_col]].copy()
    eval_df[f"predicted_{target_col}"] = best_test_preds

    return {
        "best_model": best_name,
        "metrics": pd.DataFrame(metrics_list).sort_values("RMSE").reset_index(drop=True),
        "evaluation": eval_df.reset_index(drop=True),
        "forecast": pd.DataFrame(future_rows),
        "historical": monthly,
    }
