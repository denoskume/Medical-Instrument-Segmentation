"""Inspect model predictions, classical masks and pixel-level errors."""

import cv2
import streamlit as st

from app.components import pick_frame, display_table
from fluoroscopy.evaluation.analysis import error_overlay, geometry


def render(arrays, tables):
    """Compare the selected frame, annotation and both predictions, including the lossless binary-mask download."""
    st.header("Instrument Segmentation")
    if arrays is None:
        st.info("Image and mask overlays require a locally processed acquisition.")
        if "frame_comparison" in tables:
            display_table(tables["frame_comparison"], "segmentation_comparison")
        return
    frame_index, frame_number = pick_frame(arrays, "segmentation_frame")
    image = arrays["frames"][frame_index]
    target = arrays["manual"][frame_index]
    prediction = arrays["predicted"][frame_index]
    baseline = arrays["baseline"][frame_index]
    panels = [("Acquired image", image), ("Classical baseline", (1 - baseline).astype(float)),
              ("Prediction", (1 - prediction).astype(float)), ("Annotation", (1 - target).astype(float))]
    for column, (label, view) in zip(st.columns(4), panels):
        column.image(view, caption=label, clamp=True, width="stretch")
    st.image(error_overlay(image, target, prediction),
             caption="Green: correct detection · Orange: false positives · Blue: missed foreground", width=400)
    with st.expander("Projected instrument geometry (pixels)"):
        st.json(geometry(prediction))
    if "frame_metrics" in tables:
        frame_metrics = tables["frame_metrics"]
        st.dataframe(frame_metrics.loc[frame_metrics["frame"] == frame_number], hide_index=True)
    success, encoded_mask = cv2.imencode(".png", prediction)
    if success:
        st.download_button("Download binary mask (0 = instrument, 1 = background)",
                           encoded_mask.tobytes(), f"mask_{frame_number}.png", "image/png")
