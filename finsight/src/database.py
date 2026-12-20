"""
Database Layer using SQLite.
Stores and retrieves cleaned business financial records using SQL.
"""

import os
import sqlite3
import pandas as pd

DEFAULT_DB_PATH = os.path.join("data", "business_finance.db")
TABLE_NAME = "financial_records"


def get_connection(db_path: str = DEFAULT_DB_PATH) -> sqlite3.Connection:
    """Create a SQLite connection, ensuring parent directory exists."""
    parent = os.path.dirname(db_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    return sqlite3.connect(db_path)


def save_records(df: pd.DataFrame, db_path: str = DEFAULT_DB_PATH, replace: bool = True) -> int:
    """Save cleaned DataFrame to SQLite database. Returns number of rows saved."""
    df_to_save = df.copy()
    df_to_save["date"] = pd.to_datetime(df_to_save["date"]).dt.strftime("%Y-%m-%d")

    with get_connection(db_path) as conn:
        if_exists = "replace" if replace else "append"
        df_to_save.to_sql(TABLE_NAME, conn, if_exists=if_exists, index=False)
    return len(df_to_save)


def load_records(db_path: str = DEFAULT_DB_PATH) -> pd.DataFrame:
    """Retrieve all financial records from SQLite database."""
    if not os.path.exists(db_path):
        return pd.DataFrame()

    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name=?;",
            (TABLE_NAME,),
        )
        if cursor.fetchone() is None:
            return pd.DataFrame()

        df = pd.read_sql_query(f"SELECT * FROM {TABLE_NAME} ORDER BY date ASC", conn)
        if not df.empty and "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"])
        return df
