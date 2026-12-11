"""Segmentation: real frames, metrics, and native navigation in the prototype layout."""
import cv2
import numpy as np
import streamlit as st
from app.views.segmentation import frame_metrics, render_details
from app.components import display_table
from app.observations import segmentation_observation
from app_v2.ui import cards, facts, frames_grid, frame_selector, panel_title, note


def render(arrays, tables):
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
    cards([("Classical Dice", classical, "Selected frame", "◎"), ("ML Dice", learned, "Selected frame", "◎"),
           ("Improvement", gain, "ML vs classical", "↗")])
    left, right = st.columns([2.1, 1], gap="medium")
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
            iou, psnr = row.get("IoU"), row.get("PSNR (dB)")
            facts([("ML IoU", f"{iou:.2%}" if iou is not None else "N/A"),
                   ("ML PSNR", f"{psnr:.2f} dB" if psnr is not None else "N/A"),
                   ("Reference pixels", f"{np.count_nonzero(target == 0):,}"),
                   ("False positives (ML)", f"{np.count_nonzero((prediction == 0) & (target != 0)):,}"),
                   ("Missed pixels (ML)", f"{np.count_nonzero((prediction != 0) & (target == 0)):,}")])
            note(segmentation_observation(tables, number, i == 0))
        with st.container(border=True, key="mis2_seg_controls"):
            panel_title("Frame controls")
            def move(index):
                st.session_state[key] = numbers[index]
                st.query_params["frame"] = str(numbers[index])
            prev, nxt = st.columns(2)
            prev.button("← Previous", key="mis2_prev_frame", disabled=i == 0, on_click=move, args=(max(0, i-1),), width="stretch")
            nxt.button("Next →", key="mis2_next_frame", disabled=i == len(numbers)-1, on_click=move, args=(min(len(numbers)-1, i+1),), width="stretch")
            ok, encoded = cv2.imencode(".png", prediction)
            if ok:
                st.download_button("Download mask (PNG)", encoded.tobytes(), f"mask_{number}.png", "image/png",
                                   icon=":material/download:", key="mis2_frame_download")
            st.html(f'<div class="mis2-info">All performance values refer to Frame {number}.</div>')
    return image, target, prediction, number
