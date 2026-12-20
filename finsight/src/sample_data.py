"""
Generates a realistic 24-month sample business financial dataset
for demonstration and testing.
"""

import numpy as np
import pandas as pd


def generate_sample_data(seed: int = 42) -> pd.DataFrame:
    """Create 24 months of product-level sales, revenue, and expenses."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start="2025-01-01", periods=24, freq="MS")
    products = [
        ("Cloud Analytics Pro", "Software", 120.0, 45.0),
        ("Enterprise CRM Suite", "Software", 200.0, 80.0),
        ("Smart POS Terminal", "Hardware", 350.0, 210.0),
        ("Wireless Barcode Scanner", "Hardware", 85.0, 52.0),
        ("Consulting Retainer", "Services", 500.0, 180.0),
    ]

    rows = []
    for i, dt in enumerate(dates):
        seasonal = 1.0 + 0.18 * np.sin(2 * np.pi * dt.month / 12.0)
        trend = 1.0 + 0.015 * i
        for prod_name, cat, unit_price, unit_cost in products:
            base_units = rng.integers(25, 75)
            units = max(5, int(base_units * seasonal * trend))
            revenue = round(units * unit_price * rng.uniform(0.95, 1.05), 2)
            expenses = round(units * unit_cost * rng.uniform(0.95, 1.08), 2)
            rows.append(
                {
                    "date": dt.strftime("%Y-%m-%d"),
                    "product": prod_name,
                    "category": cat,
                    "sales": units,
                    "revenue": revenue,
                    "expenses": expenses,
                }
            )
    return pd.DataFrame(rows)
