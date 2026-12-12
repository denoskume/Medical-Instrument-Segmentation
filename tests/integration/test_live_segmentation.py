"""Exercise the actual pipeline on a synthetic annotated acquisition."""
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from streamlit.testing.v1 import AppTest
from fluoroscopy.live import execute_acquisition

ROOT = Path(__file__).resolve().parents[2]


def test_live_view():
    app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=60)
    app.query_params["view"] = "live segmentation"
    app.run()
    assert not app.exception
    app.radio(key="mis_live_workspace").set_value("Annotated acquisition study").run()
    assert not app.exception
    assert app.button(key="mis_live_run").disabled is False


def test_live_pipeline():
    stages = []
    result = execute_acquisition((ROOT / "tests/fixtures/acquisition.zip").read_bytes(),
                                 progress=stages.append)
    assert len(stages) == 5
    assert len(result["metrics"]) == 6
    assert result["arrays"]["probabilities"].shape == result["arrays"]["predicted"].shape
    assert np.isin(result["arrays"]["predicted"], [0, 1]).all()
    assert result["metrics"].Dice.between(0, 1).all()
    with ZipFile(BytesIO(result["archive"])) as archive:
        assert len([name for name in archive.namelist() if name.startswith("masks/")]) == 6
        assert "tables/frame_metrics.csv" in archive.namelist()
