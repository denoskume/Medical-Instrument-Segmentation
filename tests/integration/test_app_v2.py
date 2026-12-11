"""Smoke tests for all six prototype-aligned V2 routes and frame controls."""
from pathlib import Path
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[2]


def make_app(view):
    app = AppTest.from_file(str(ROOT / "streamlit_app_v2.py"), default_timeout=60)
    app.query_params["view"] = view
    app.run()
    assert not app.exception
    return app


@pytest.mark.parametrize("view", ["overview", "dataset", "processing", "segmentation", "analytics", "benchmark"])
def test_v2_route(view):
    app = make_app(view)
    expected_charts = {"overview": 1, "dataset": 0, "processing": 2, "segmentation": 0,
                       "analytics": 3, "benchmark": 1}
    assert len(app.get("plotly_chart")) >= expected_charts[view]


def test_v2_frame_controls():
    app = make_app("segmentation")
    selector = "mis2_segmentation_frame"
    app.selectbox(key=selector).set_value(291).run()
    assert not app.exception
    assert app.button(key="mis2_next_frame").disabled
    app.button(key="mis2_prev_frame").click().run()
    assert not app.exception
    assert app.selectbox(key=selector).value == 281


def test_v2_compare_link():
    app = make_app("overview")
    app.button(key="mis2_compare_frames").click().run()
    assert not app.exception
    assert app.selectbox(key="mis2_segmentation_frame").value == 231
