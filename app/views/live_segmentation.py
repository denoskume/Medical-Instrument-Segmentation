"""Live segmentation: execute and inspect an annotated acquisition."""
from hashlib import sha256
from threading import Lock

import cv2
import streamlit as st

from app.ui import cards
from app.views import spatial_inference
from fluoroscopy.config import DEFAULT_ARCHIVE
from fluoroscopy.live import execute_acquisition, MAX_ARCHIVE_BYTES


@st.cache_resource
def pipeline_lock():
    """Serialize memory-intensive runs and Matplotlib access on this server."""
    return Lock()


def render(arrays, tables) -> None:
    """Execute the existing scientific pipeline on an explicitly selected source."""
    st.title("Live Segmentation")
    mode = st.radio("Workspace", ["New image inference", "Annotated acquisition study"],
                    horizontal=True, key="mis_live_workspace")
    if mode == "New image inference":
        spatial_inference.render()
        return
    render_acquisition()


def render_acquisition() -> None:
    """Preserve the complete annotated acquisition workflow."""
    st.caption("On-demand annotated acquisition study · Extra Trees + beam search")
    source = st.selectbox("Data source", ["Reference acquisition", "Upload annotated acquisition"],
                          key="mis_live_source")
    upload = None
    if source == "Upload annotated acquisition":
        st.warning("Use de-identified research data only. Do not upload patient identifiers or clinical records.")
        upload = st.file_uploader("Annotated acquisition ZIP", type=["zip"], key="mis_live_zip")
        st.caption("6–10 frames, 32–512 pixels per axis, 8-bit grayscale PNG frames with paired TIFF tracings; catheter/frame_N.png, N_GuideWire.tiff and N_MicroCath.tiff.")
    else:
        st.caption("Recompute the ten-frame reference acquisition from its source archive.")
    backend = st.selectbox("Processing backend", ["opencv", "reference"],
                           format_func=lambda value: "OpenCV" if value == "opencv" else "SciPy / NumPy",
                           key="mis_live_backend")
    st.caption("Training uses guarded temporal folds and supplied annotations. This is retrospective evaluation, not a clinical tool or a pretrained single-image predictor.")
    signature = (source, backend, sha256(upload.getvalue()).hexdigest() if upload else
                 (DEFAULT_ARCHIVE.stat().st_mtime_ns if DEFAULT_ARCHIVE.is_file() else None))
    if st.session_state.get("mis_live_signature") != signature:
        st.session_state.pop("mis_live_result", None)
    if st.button("Run pipeline", key="mis_live_run", type="primary",
                 disabled=upload is None if source != "Reference acquisition" else not DEFAULT_ARCHIVE.is_file()):
        st.session_state.pop("mis_live_result", None)
        try:
            if upload is not None and upload.size > MAX_ARCHIVE_BYTES:
                raise ValueError("ZIP exceeds 24 MiB.")
            with st.status("Preparing acquisition", expanded=True) as status:
                payload = upload.getvalue() if upload is not None else DEFAULT_ARCHIVE.read_bytes()
                bar = st.progress(0.0, text="Validating acquisition")

                def stage(title):
                    st.write(title)
                    bar.progress(min(int(title.split(" / ")[0]) / 6, 1.0), text=title)

                with pipeline_lock():
                    result = execute_acquisition(payload, backend, stage)
                bar.progress(1.0, text="All processing stages complete")
                st.session_state["mis_live_result"] = result
                st.session_state["mis_live_signature"] = signature
                status.update(label="Segmentation complete", state="complete", expanded=False)
        except Exception as error:
            st.error(f"Pipeline could not complete: {error}")
    result = st.session_state.get("mis_live_result")
    if result is None:
        st.info("Select an annotated acquisition and run the complete pipeline.")
        return
    review, metrics = result["arrays"], result["metrics"]
    cards([("Mean Dice", f"{metrics.Dice.mean():.2%}", "Computed on all frames"),
           ("Mean IoU", f"{metrics.IoU.mean():.2%}", "Computed on all frames"),
           ("Runtime", f'{result["elapsed"]:.2f} s', "Execution and export")])
    numbers = list(map(int, review["numbers"]))
    number = st.selectbox("Review frame", numbers, key="mis_live_frame")
    index = numbers.index(number)
    panels = [("Input image", review["frames"][index]),
              ("Held-out instrument probability", review["probabilities"][index]),
              ("Manual reference mask", 1-review["manual"][index]),
              ("Predicted mask", 1-review["predicted"][index])]
    for pair in (panels[:2], panels[2:]):
        left, right = st.columns(2)
        for column, (title, image) in zip((left, right), pair):
            with column:
                st.image(image, caption=title, clamp=True, width="stretch")
    st.subheader("Computed per-frame performance")
    st.dataframe(metrics, hide_index=True, width="stretch")
    st.subheader("Classical and ML-based approaches")
    st.line_chart(result["comparison"].set_index("frame")[["baseline_dice", "new_dice"]].iloc[1:])
    st.caption("The initial reference frame is excluded from paired motion-based comparison.")
    ok, encoded = cv2.imencode(".png", review["predicted"][index])
    if ok:
        st.download_button("Download selected mask", encoded.tobytes(),
                           f"mask_{number}.png", "image/png", key="mis_live_mask")
    st.download_button("Download masks and metrics", result["archive"], "segmentation_run.zip",
                       "application/zip", key="mis_live_export")
