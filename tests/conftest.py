import pytest
import pandas as pd
import numpy as np


@pytest.fixture
def sample_hypotheses():
    """Returns a sample DataFrame for RICE/ICE prioritization."""
    data = {
        "hypothesis": [f"H{i}" for i in range(5)],
        "reach": [10, 5, 3, 2, 8],
        "impact": [7, 5, 2, 10, 3],
        "confidence": [8, 4, 2, 8, 7],
        "effort": [5, 10, 3, 6, 3],
    }
    return pd.DataFrame(data)


@pytest.fixture
def sample_orders():
    """Returns a sample DataFrame of orders."""
    np.random.seed(42)  # For reproducibility
    n = 100
    data = {
        "transaction_id": range(n),
        "visitor_id": np.random.randint(1000, 1050, n),  # Some repeat visitors
        "date": np.random.choice(pd.date_range(start="2024-01-01", periods=10), n),
        "revenue": np.random.uniform(10, 100, n).round(2),
        "group": np.random.choice(["A", "B"], n),
    }
    df = pd.DataFrame(data)
    df["group"] = df["group"].astype("category")
    return df.sort_values("date")


@pytest.fixture
def sample_visits():
    """Returns a sample DataFrame of daily visits."""
    dates = pd.date_range(start="2024-01-01", periods=10)
    # 2 groups * 10 days = 20 rows
    data = {
        "date": np.tile(dates, 2),
        "group": ["A"] * 10 + ["B"] * 10,
        "visits": [100] * 10 + [120] * 10,  # Constant visits for simplicity
    }
    df = pd.DataFrame(data)
    df["group"] = df["group"].astype("category")
    return df
