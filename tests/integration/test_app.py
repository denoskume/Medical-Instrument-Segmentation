"""Verify the six routes and reference-frame metric handling."""
from pathlib import Path
import pytest

streamlit = pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest
from app.views.segmentation import frame_metrics
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

@pytest.mark.parametrize("route", ["overview", "dataset", "processing", "segmentation", "analytics", "benchmark"])
def test_workspace_page(route):
    app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=60)
    app.query_params["view"] = route
    app.run()
    assert not app.exception
    assert len(app.radio) == 0
    assert not any(widget.label == "Results source" for widget in app.selectbox)
    if route == "dataset":
        assert app.selectbox(key="dataset_frame").value == 201
        app.selectbox(key="dataset_frame").set_value(231).run()
        assert not app.exception
    if route == "benchmark":
        assert app.selectbox(key="benchmark_frame").value == 201
    if route == "segmentation":
        assert app.selectbox(key="mis_exact_frame").value == 231
        app.selectbox(key="mis_exact_frame").set_value(201).run()
        assert not app.exception
        assert app.query_params["frame"] == ["201"] or app.query_params["frame"] == "201"

@pytest.mark.parametrize("route", [None, "unknown"])
def test_default_overview(route):
    app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=60)
    if route is not None:
        app.query_params["view"] = route
    app.run()
    assert not app.exception
    assert len(app.selectbox) == 0
    assert len(app.get("plotly_chart")) == 1
    assert any("KPIs are calculated across" in caption.value for caption in app.caption)


def test_segmentation_exact_metrics():
    app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=60)
    app.query_params["view"] = "segmentation"
    app.run()
    assert not app.exception
    assert app.selectbox(key="mis_exact_frame").value == 231
    tables = {"frame_comparison": pd.read_csv(ROOT / "outputs/tables/frame_comparison.csv")}
    assert frame_metrics(tables, 231, False) == ("46.73%", "88.89%", "+42.17 pts")
    assert frame_metrics(tables, 201, True) == ("N/A", "93.19%", "N/A")


def test_legacy_recorded_source_cannot_disable_images():
    app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=60)
    app.session_state["mis_workstation_source_v3"] = "Recorded acquisition results"
    app.query_params["view"] = "dataset"
    app.run()
    assert not app.exception
    assert app.selectbox(key="dataset_frame").value == 201
    assert not any(widget.label == "Results source" for widget in app.selectbox)
    assert not app.info
