"""Exercise every application page against the recorded acquisition results."""

from pathlib import Path

import pytest

streamlit = pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest


@pytest.mark.parametrize("page", [
    "Overview", "Dataset Explorer", "Image Processing", "Instrument Segmentation",
    "Performance Analytics", "Technical Benchmark",
])
def test_workspace_page(page):
    app_path = Path(__file__).resolve().parents[2] / "streamlit_app.py"
    app = AppTest.from_file(str(app_path), default_timeout=60).run()
    app.sidebar.radio[0].set_value(page).run()
    assert not app.exception
