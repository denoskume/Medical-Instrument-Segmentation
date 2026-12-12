"""Exercise the actual dashboard prediction with and without a reference mask."""
from io import BytesIO
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from PIL import Image
from streamlit.testing.v1 import AppTest
from fluoroscopy.config import DEFAULT_ARCHIVE
from fluoroscopy.learning.spatial import load_spatial_model
from fluoroscopy.data.loader import discover_frame_numbers, load_fluoroscopy_sequence

ROOT = Path(__file__).resolve().parents[1]


def upload(payload, name):
    stream = BytesIO(payload)
    stream.name = name
    stream.getvalue()
    return stream


def main():
    """Verify a saved model, direct image inference and reference independence."""
    model, metadata = load_spatial_model()
    assert model.n_features_in_ == 23
    assert metadata["training_images"] >= 10
    numbers = discover_frame_numbers(DEFAULT_ARCHIVE)
    with ZipFile(DEFAULT_ARCHIVE) as archive:
        image = archive.read(f"catheter/frame_{numbers[-1]}.png")
    _, masks = load_fluoroscopy_sequence(DEFAULT_ARCHIVE,numbers)
    buffer = BytesIO()
    Image.fromarray(masks[-1].astype(np.uint8)*255).save(buffer,format="PNG")
    reference = buffer.getvalue()
    state = {"reference":False}
    def uploader(*args, **kwargs):
        if kwargs.get("key") == "mis_spatial_images":
            return [upload(image,"sample.png")]
        if kwargs.get("key") == "mis_spatial_reference" and state["reference"]:
            return upload(reference,"reference.png")
        return None
    with patch("streamlit.file_uploader",side_effect=uploader):
        app = AppTest.from_file(str(ROOT/"streamlit_app.py"), default_timeout=120)
        app.query_params["view"] = "live segmentation"
        app.run()
        assert not app.exception
        app.button(key="mis_spatial_run").click().run()
        assert not app.exception, app.exception
        assert not app.error, [item.value for item in app.error]
        first = app.session_state["mis_spatial_result"][0]
        assert first["truth"] is None
        assert first["mask"].shape == first["image"].shape == first["score"].shape
        assert first["mask"].any()
        state["reference"] = True
        app.run()
        app.button(key="mis_spatial_run").click().run()
        assert not app.exception, app.exception
        assert not app.error, [item.value for item in app.error]
        second = app.session_state["mis_spatial_result"][0]
        np.testing.assert_array_equal(first["mask"],second["mask"])
        np.testing.assert_array_equal(first["score"],second["score"])
        np.testing.assert_array_equal(second["truth"],masks[-1])
        print("PASS: new image inference and reference-mask independence")


if __name__ == "__main__":
    main()
