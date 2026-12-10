"""Exercise every application page against the recorded acquisition results."""

from pathlib import Path

import pytest

streamlit = pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest


@pytest.mark.parametrize("page", [
    "Overview", "Dataset", "Processing", "Segmentation", "Analytics", "Benchmark",
])
def test_workspace_page(page):
    app_path = Path(__file__).resolve().parents[2] / "streamlit_app.py"
    app = AppTest.from_file(str(app_path), default_timeout=60).run()
    assert app.session_state["mis_workspace_page"] == "Segmentation"
    assert len(app.radio) == 0
    app.button(key=f"nav_{page}").click().run()
    assert app.session_state["mis_workspace_page"] == page
    assert not app.exception
    if page == "Segmentation" and app.session_state["mis_workspace_source"] == "Processed acquisition":
        assert len(app.get("imgs")) >= 4 or len(app.get("image")) >= 4 or len(app.metric) == 3
        assert [metric.label for metric in app.metric] == ["Classical Dice", "ML Dice", "Improvement"]
        app.selectbox(key="segmentation_frame").set_value(201).run()
        assert not app.exception
        assert app.metric[0].value == "N/A"
        assert app.metric[2].value == "N/A"
    app.selectbox(key="mis_workspace_source").set_value("Recorded acquisition results").run()
    assert not app.exception
