"""Segmentation: real frames, metrics, and native navigation in the prototype layout."""
import cv2
import numpy as np
import streamlit as st
from app.frame_tools import frame_metrics
from fluoroscopy.evaluation.analysis import error_overlay, geometry
from app.components import display_table
from app.observations import segmentation_observation
from app.ui import cards, facts, frames_grid, frame_selector, panel_title, note, learned_structure


def render(arrays, tables):
    """Show aligned masks, per-frame scores and the prediction download.

    Parameters
    ----------
    arrays : dict, optional
        Review arrays indexed in acquisition order, if available.
    tables : dict
        Named result tables for the current acquisition.

    Returns
    -------
    tuple or None
        Image, reference, prediction and frame ID when review data exists.
    """
    if arrays is None:
        st.info("Processed acquisition unavailable. Recorded metrics are available below.")
        if "frame_comparison" in tables:
            display_table(tables["frame_comparison"], "segmentation_comparison")
        return None
    try:
        requested = int(st.query_params.get("frame", "231"))
    except ValueError:
        requested = 231
    key = "mis2_segmentation_frame"
    i, number, numbers = frame_selector(arrays, key, requested)
    if st.query_params.get("frame") != str(number):
        st.query_params["frame"] = str(number)
    st.session_state["mis_frame"] = number
    image, target = arrays["frames"][i], arrays["manual"][i]
    baseline, prediction = arrays["baseline"][i], arrays["predicted"][i]
    classical, learned, gain = frame_metrics(tables, number, i == 0)
    cards([("Classical Dice", classical, "Selected frame"), ("ML Dice", learned, "Selected frame"),
           ("Improvement", gain, "ML vs classical")])
    left, right = st.columns([2.1, 1], gap="small")
    with left, st.container(border=True, key="mis2_seg_comparison"):
        panel_title("Frame comparison", f"Frame {number}")
        frames_grid([("Original image", image), ("Reference mask", 1-target),
                     ("Classical Approach", 1-baseline), ("ML-based Approach", 1-prediction)], number, compact=True)
    with right:
        with st.container(border=True, key="mis2_seg_performance"):
            panel_title("Frame performance")
            metrics = tables.get("frame_metrics")
            selected = metrics.loc[metrics["frame"] == number] if metrics is not None else None
            row = selected.iloc[0] if selected is not None and not selected.empty else {}
            iou = row.get("IoU")
            structural = learned_structure(tables)
            selected_structure = structural.loc[structural["frame"] == number] if structural is not None else None
            cldice = selected_structure.iloc[0].get("clDice") if selected_structure is not None and not selected_structure.empty else None
            facts([("ML IoU", f"{iou:.2%}" if iou is not None else "N/A"),
                   ("ML clDice", f"{cldice:.2%}" if cldice is not None and np.isfinite(cldice) else "N/A"),
                   ("Reference pixels", f"{np.count_nonzero(target == 0):,}"),
                   ("False positives (ML)", f"{np.count_nonzero((prediction == 0) & (target != 0)):,}"),
                   ("Missed pixels (ML)", f"{np.count_nonzero((prediction != 0) & (target == 0)):,}")])
            note(segmentation_observation(tables, number, i == 0))
        with st.container(border=True, key="mis2_seg_controls"):
            panel_title("Frame controls")
            def move(index):
                """Keep the selected frame ID synchronized between session state and the URL."""
                st.session_state[key] = numbers[index]
                st.query_params["frame"] = str(numbers[index])
            prev, nxt = st.columns(2)
            prev.button("← Previous", key="mis2_prev_frame", disabled=i == 0, on_click=move, args=(max(0, i-1),), width="stretch")
            nxt.button("Next →", key="mis2_next_frame", disabled=i == len(numbers)-1, on_click=move, args=(min(len(numbers)-1, i+1),), width="stretch")
            ok, encoded = cv2.imencode(".png", prediction)
            if ok:
                st.download_button("Download mask (PNG)", encoded.tobytes(), f"mask_{number}.png", "image/png",
                                   icon=":material/download:", key="mis2_frame_download",
                                   help="Binary PNG: 0 = instrument, 1 = background")
    return image, target, prediction, number


def render_details(details, tables):
    """Preserve the error overlay and exact metrics; export lives in Frame
    controls.

    Parameters
    ----------
    details : tuple
        Selected image, target, prediction and frame number.
    tables : dict
        Named result tables for the current acquisition.
    """
    image, target, prediction, number = details
    st.image(error_overlay(image, target, prediction), width=400,
             caption="Green: correct · Orange: false positives · Blue: missed foreground")
    if "frame_metrics" in tables:
        rows = tables["frame_metrics"]
        display_table(rows.loc[rows["frame"] == number], "segmentation_frame_metrics")
    st.markdown("**Selected mask geometry**")
    st.json(geometry(prediction))
    st.caption("Geometry is reported in pixels, not physical units.")
