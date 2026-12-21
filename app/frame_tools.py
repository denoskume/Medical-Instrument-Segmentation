"""Lossless display encoding and exact frame metrics shared by dashboard views."""
import base64
from io import BytesIO

import numpy as np
from PIL import Image
import streamlit as st


@st.cache_data(show_spinner=False)
def image_uri(view):
    """Encode the displayed grayscale array without cropping or distortion."""
    output = BytesIO()
    pixels = np.rint(np.clip(view, 0, 1) * 255).astype(np.uint8)
    Image.fromarray(pixels).save(output, format="PNG")
    return "data:image/png;base64," + base64.b64encode(output.getvalue()).decode("ascii")


def frame_metrics(tables, frame, reference):
    """Format classical Dice, learned Dice and point gain, marking reference comparisons unavailable."""
    comparison = tables.get("frame_comparison")
    rows = comparison.loc[comparison["frame"] == frame] if comparison is not None else []
    if len(rows) == 0:
        return ("N/A", "N/A", "N/A")
    record = rows.iloc[0]
    baseline, learned = record["baseline_dice"], record["new_dice"]
    return ("N/A" if reference else f"{baseline:.2%}", f"{learned:.2%}",
            "N/A" if reference else f"{100 * (learned - baseline):+.2f} pts")
