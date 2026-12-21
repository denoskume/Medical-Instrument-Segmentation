"""Verify the six routes and reference-frame metric handling."""
from pathlib import Path
import pytest

streamlit = pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest
from app.frame_tools import frame_metrics
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

@pytest.mark.parametrize("route", ["overview", "dataset", "processing", "segmentation", "analytics", "benchmark"])
def test_workspace_page(route):
    """Ensure each route loads directly without a second navigation widget."""
    app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=60)
    app.query_params["view"] = route
    app.run()
    assert not app.exception
    assert len(app.radio) == 0
    assert not any(widget.label == "Results source" for widget in app.selectbox)
    expected_charts = {"overview": 1, "dataset": 0, "processing": 2, "segmentation": 0, "analytics": 3, "benchmark": 1}
    assert len(app.get("plotly_chart")) >= expected_charts[route]
    if route == "dataset":
        assert app.selectbox(key="mis2_dataset_frame").value == 201
        app.selectbox(key="mis2_dataset_frame").set_value(231).run()
        assert not app.exception
    if route == "benchmark":
        assert app.selectbox(key="mis2_benchmark_frame").value == 201
    if route == "segmentation":
        assert app.selectbox(key="mis2_segmentation_frame").value == 231
        app.selectbox(key="mis2_segmentation_frame").set_value(201).run()
        assert not app.exception
        assert app.query_params["frame"] == ["201"] or app.query_params["frame"] == "201"

@pytest.mark.parametrize("route", [None, "unknown"])
def test_default_overview(route):
    """Check that the landing view presents the overview and its KPI context."""
    app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=60)
    if route is not None:
        app.query_params["view"] = route
    app.run()
    assert not app.exception
    assert len(app.selectbox) == 0
    assert len(app.get("plotly_chart")) == 1
    assert any("KPIs are calculated across" in caption.value for caption in app.caption)


def test_segmentation_exact_metrics():
    """Verify rounded frame scores and the unavailable reference comparison."""
    app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=60)
    app.query_params["view"] = "segmentation"
    app.run()
    assert not app.exception
    assert app.selectbox(key="mis2_segmentation_frame").value == 231
    tables = {"frame_comparison": pd.read_csv(ROOT / "outputs/tables/frame_comparison.csv")}
    assert frame_metrics(tables, 231, False) == ("46.73%", "88.89%", "+42.17 pts")
    assert frame_metrics(tables, 201, True) == ("N/A", "93.19%", "N/A")


def test_legacy_recorded_source_cannot_disable_images():
    """Keep images available when an old session retains the source setting."""
    app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=60)
    app.session_state["mis_workstation_source_v3"] = "Recorded acquisition results"
    app.query_params["view"] = "dataset"
    app.run()
    assert not app.exception
    assert app.selectbox(key="mis2_dataset_frame").value == 201
    assert not any(widget.label == "Results source" for widget in app.selectbox)
    assert not app.info

def make_app(view):
    """Start the requested Streamlit view and fail on an application exception."""
    app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=60)
    app.query_params["view"] = view
    app.run()
    assert not app.exception
    return app

def test_frame_controls():
    """Check the last-frame boundary and previous-frame navigation."""
    app = make_app("segmentation")
    selector = "mis2_segmentation_frame"
    app.selectbox(key=selector).set_value(291).run()
    assert not app.exception
    assert app.button(key="mis2_next_frame").disabled
    app.button(key="mis2_prev_frame").click().run()
    assert not app.exception
    assert app.selectbox(key=selector).value == 281


def test_compare_link():
    """Open the segmentation view from the overview and verify its selected frame."""
    app = make_app("overview")
    app.button(key="mis2_compare_frames").click().run()
    assert not app.exception
    assert app.selectbox(key="mis2_segmentation_frame").value == 231


def test_single_dashboard_architecture():
    """Prevent reintroduction of obsolete dashboard entry points and styles."""
    assert not (ROOT / "app_v2").exists()
    assert not (ROOT / "streamlit_app_v2.py").exists()
    assert not (ROOT / "app/workstation.css").exists()
    assert (ROOT / "app/dashboard.css").is_file()
    for path in (ROOT / "app").rglob("*.py"):
        assert "app_v2" not in path.read_text(encoding="utf-8"), path
