"""Check that table captions are descriptive and notes use actual values."""
import pandas as pd

from app.table_style import table_title, table_note


def test_table_titles():
    """Verify human-readable headings for exported tables."""
    assert table_title("operator_benchmark") == "Operator Timing and Numerical Equivalence"
    assert table_title("data_audit") == "Image and Annotation Quality Audit"
    assert table_title("frame_metrics") == "Frame-Level Segmentation Metrics"


def test_equivalence_note_tracks_results():
    """Ensure the equivalence message responds to measured differences."""
    table = pd.DataFrame({"exact_match": [True, False], "max_abs_error": [0., .25]})
    assert "1 of the 2" in table_note(table, "operator_benchmark")
    assert "0.25" in table_note(table, "operator_benchmark")
    assert table_note(pd.DataFrame(), "operator_benchmark") is None


def test_span_note_uses_measured_counts():
    """Derive the filtering explanation from observed pixel counts."""
    table = pd.DataFrame({"span_px": [0, 22], "false_positive_pixels": [100, 25]})
    assert "75.0%" in table_note(table, "component_span")
    assert "100 to 25" in table_note(table, "component_span")
