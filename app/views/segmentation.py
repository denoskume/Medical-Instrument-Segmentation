"""Inspect the recorded image, masks and segmentation performance."""
import cv2
import streamlit as st

from app.components import pick_frame, display_table
from fluoroscopy.evaluation.analysis import error_overlay, geometry


def render(arrays, tables):
    """Display aligned images, exact frame metrics and the recorded mask export."""
    if arrays is None:
        st.header("Segmentation")
        st.info("Select Processed acquisition under Results source to explore images.")
        if "frame_comparison" in tables:
            display_table(tables["frame_comparison"], "segmentation_comparison")
        return

    heading, selector = st.columns([4, 1], vertical_alignment="center")
    heading.header("Segmentation")
    with selector:
        frame_index, frame_number = pick_frame(arrays, "segmentation_frame", default=231, compact=True)
    image = arrays["frames"][frame_index]
    target = arrays["manual"][frame_index]
    prediction = arrays["predicted"][frame_index]
    baseline = arrays["baseline"][frame_index]
    reference_frame = int(arrays["numbers"][0])

    with st.container(key="mis_viewports"):
        for row in [
            [("Original image", image), ("Reference mask", (1 - target).astype(float))],
            [("Classical segmentation", (1 - baseline).astype(float)),
             ("Extra Trees + tracing", (1 - prediction).astype(float))],
        ]:
            for column, (label, view) in zip(st.columns(2), row):
                column.markdown(label)
                if label == "Classical segmentation" and frame_number == reference_frame:
                    column.image(view, clamp=True, width="stretch")
                    column.caption("Background reference — not evaluated")
                else:
                    column.image(view, clamp=True, width="stretch")

    with st.container(key="mis_seg_metrics"):
        classical, learned, improvement = st.columns(3)
        comparison = tables.get("frame_comparison")
        if comparison is not None:
            selected = comparison.loc[comparison["frame"] == frame_number]
        else:
            selected = None
        if selected is not None and not selected.empty:
            record = selected.iloc[0]
            is_reference = frame_number == reference_frame
            classical.metric("Classical Dice", "N/A" if is_reference else f'{record["baseline_dice"]:.2%}')
            learned.metric("ML Dice", f'{record["new_dice"]:.2%}')
            improvement.metric("Improvement", "N/A" if is_reference else
                               f'{100 * (record["new_dice"] - record["baseline_dice"]):+.2f} pts')

    with st.expander("Error overlay"):
        st.image(error_overlay(image, target, prediction), width=400,
                 caption="Green: correct · Orange: false positives · Blue: missed foreground")
    with st.expander("Frame metrics and geometry"):
        if "frame_metrics" in tables:
            frame_metrics = tables["frame_metrics"]
            display_table(frame_metrics.loc[frame_metrics["frame"] == frame_number], "segmentation_frame_metrics")
        st.json(geometry(prediction))
    success, encoded_mask = cv2.imencode(".png", prediction)
    if success:
        st.download_button("Download mask (PNG)", encoded_mask.tobytes(),
                           f"mask_{frame_number}.png", "image/png",
                           help="0 = instrument, 1 = background")
