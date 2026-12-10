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
    assert all(app.button(key=f"mis_route_{name}") for name in ("overview", "dataset", "processing", "segmentation", "analytics", "benchmark"))
    if route == "segmentation" and app.session_state["mis_workstation_source_v3"] == "Processed acquisition":
        assert app.selectbox(key="mis_exact_frame").value == 231
        app.selectbox(key="mis_exact_frame").set_value(201).run()
        assert not app.exception
        assert app.query_params["frame"] == ["201"] or app.query_params["frame"] == "201"
    app.selectbox(key="mis_workstation_source_v3").set_value("Recorded acquisition results").run()
    assert not app.exception

def test_navigation_keeps_session_and_frame():
    app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=60).run()
    if app.session_state["mis_workstation_source_v3"] == "Processed acquisition":
        app.selectbox(key="mis_exact_frame").set_value(241).run()
    app.button(key="mis_route_overview").click().run()
    assert not app.exception
    assert any(h.value == "Overview" for h in app.header)
    app.button(key="mis_route_segmentation").click().run()
    assert not app.exception
    assert any(h.value == "Segmentation" for h in app.header)
    if app.session_state["mis_workstation_source_v3"] == "Processed acquisition":
        assert app.selectbox(key="mis_exact_frame").value == 241


def test_default_workstation_and_exact_metrics():
    app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=60).run()
    assert not app.exception
    assert any(h.value == "Segmentation" for h in app.header)
    tables = {"frame_comparison": pd.read_csv(ROOT / "outputs/tables/frame_comparison.csv")}
    assert frame_metrics(tables, 231, False) == ("46.73%", "88.89%", "+42.17 pts")
    assert frame_metrics(tables, 201, True) == ("N/A", "93.19%", "N/A")
