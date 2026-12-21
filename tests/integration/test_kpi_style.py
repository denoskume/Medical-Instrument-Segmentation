"""Semantic color checks for gains in both dashboard views."""
import pytest
from app.components import kpi_value_class


@pytest.mark.parametrize("label,value,expected", [
    ("Improvement", "+26.11 pts", " mis-gain-positive"),
    ("Dice gain", "+37.57 pts", " mis-gain-positive"),
    ("Improvement", "-1.50 pts", " mis-gain-negative"),
    ("Improvement", "+0.00 pts", ""),
    ("Improvement", "N/A", ""),
    ("ML Dice", "84.87%", ""),
    ("Classical Dice", "58.76%", ""),
    ("ML IoU", "78.14%", ""),
])
def test_gain_color(label, value, expected):
    """Check the visual treatment of changes in Dice."""
    assert kpi_value_class(label, value) == expected
