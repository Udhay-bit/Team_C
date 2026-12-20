# FinSight: Business Financial Performance & Sales Forecasting

Streamlit dashboard + scikit-learn forecasting over a SQLite-backed ledger.

## Run
    pip install -r requirements.txt
    streamlit run app.py
    pytest            # 4 tests

## Layout
    app.py                  Presentation layer (Streamlit UI, adapts src/ output to UI column names)
    src/data_processor.py   Upload, validation, cleaning (CSV/Excel)
    src/database.py         SQLite storage  -> data/business_finance.db
    src/analyzer.py         KPIs, product, monthly and yearly analysis
    src/forecaster.py       Linear Regression / Random Forest / Gradient Boosting, best by RMSE
    src/sample_data.py      24-month demo dataset
    .streamlit/config.toml  Theme
    tests/test_system.py    Tests for validation, DB round-trip, analysis, forecasting

Flow: Upload -> validate/clean -> SQLite -> analysis -> forecast -> dashboard.
On start the app loads the saved SQLite dataset if present, otherwise the sample data.
