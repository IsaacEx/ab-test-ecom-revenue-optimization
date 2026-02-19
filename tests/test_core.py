import pytest
import pandas as pd
import numpy as np
import sys
from pathlib import Path

# Ensure src is in path
sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.prioritization import calculate_rice, calculate_ice
from src.statistical_tests import (
    mannwhitney_test,
    detect_anomalous_users,
    prepare_conversion_samples,
    build_cumulative_data,
)

# ── Prioritization Tests ─────────────────────────────────────────────────────


def test_calculate_rice_sorting(sample_hypotheses):
    """Verify RICE calculation sorts correctly."""
    result = calculate_rice(sample_hypotheses)
    # RICE = (Reach * Impact * Confidence) / Effort
    # Ensure "rice" column exists
    assert "rice" in result.columns
    # Ensure descending sort
    assert result["rice"].is_monotonic_decreasing
    # Spot check highest value (H0: 10*7*8/5 = 112)
    # But wait, sample_hypotheses data:
    # H0: R=10, I=7, C=8, E=5 -> 112.0
    # H1: R=5, I=5, C=4, E=10 -> 10.0
    # ...
    assert result.iloc[0]["hypothesis"] == "H0"
    assert result.iloc[0]["rice"] == 112.0


def test_calculate_ice_sorting(sample_hypotheses):
    """Verify ICE calculation sorts correctly."""
    result = calculate_ice(sample_hypotheses)
    # ICE = (Impact * Confidence) / Effort
    # H3: I=10, C=8, E=6 -> 13.33 (approx)
    # H0: I=7, C=8, E=5 -> 11.2
    assert "ice" in result.columns
    assert result["ice"].is_monotonic_decreasing


# ── Statistical Tests ────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "group_a, group_b, expected_significant",
    [
        (pd.Series([10, 10, 10, 10]), pd.Series([10, 10, 10, 10]), False),  # Identical
        (
            pd.Series([1, 1, 1, 1]),
            pd.Series([100, 100, 100, 100]),
            True,
        ),  # Obvious difference
        (
            pd.Series(np.random.normal(10, 1, 100)),
            pd.Series(np.random.normal(10, 1, 100)),
            False,
        ),  # Same dist
    ],
)
def test_mannwhitney_test_scenarios(group_a, group_b, expected_significant):
    """Test Mann-Whitney U wrapper with various distributions."""
    result = mannwhitney_test(group_a, group_b, alpha=0.05)
    assert result.is_significant == expected_significant
    assert isinstance(result.p_value, float)
    assert 0 <= result.p_value <= 1


def test_detect_anomalous_users(sample_orders):
    """Test outlier detection logic."""
    # Inject an anomaly
    anomalous_user = 9999
    sample_orders.loc[0, "visitor_id"] = anomalous_user
    sample_orders.loc[0, "revenue"] = 10000.0  # Huge revenue

    # Run detection with lower threshold
    anomalies = detect_anomalous_users(sample_orders, revenue_threshold=5000)

    assert anomalous_user in anomalies.values


def test_prepare_conversion_samples(sample_orders, sample_visits):
    """Test that conversion samples match visitor counts."""
    # Ensure visitor types match sample_visits (int vs str)
    # In src, visits['visits'] is count.

    sample_a, sample_b = prepare_conversion_samples(sample_orders, sample_visits)

    # Calculate expected lengths
    total_visits_a = sample_visits[sample_visits["group"] == "A"]["visits"].sum()
    total_visits_b = sample_visits[sample_visits["group"] == "B"]["visits"].sum()

    assert len(sample_a) == total_visits_a
    assert len(sample_b) == total_visits_b

    # Check that mean conversion is within reasonable bounds (0 to 1)
    assert 0 <= sample_a.mean() <= 1
    assert 0 <= sample_b.mean() <= 1


def test_build_cumulative_data(sample_orders, sample_visits):
    """Test cumulative data construction."""
    cumulative = build_cumulative_data(sample_orders, sample_visits)

    assert "revenue" in cumulative.columns
    assert "visits" in cumulative.columns
    assert "orders" in cumulative.columns

    # Check monotonic property for cumulative columns
    for group in ["A", "B"]:
        group_data = cumulative[cumulative["group"] == group]
        assert group_data["revenue"].is_monotonic_increasing
        assert group_data["orders"].is_monotonic_increasing
