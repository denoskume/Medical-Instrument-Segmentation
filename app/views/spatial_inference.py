"""Interactive prediction of new fluoroscopic images, with optional evaluation."""
from hashlib import sha256
from io import BytesIO
from time import perf_counter
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, UnidentifiedImageError

from app.ui import cards
from fluoroscopy.data.spatial_inputs import decode_image, decode_mask
from fluoroscopy.evaluation.metrics import measure_mask_errors
from fluoroscopy.evaluation.structural_metrics import measure_structure
from fluoroscopy.learning.spatial import load_spatial_model, normalize_image, predict_image, MODEL_DIR


@st.cache_resource(show_spinner=False)
def model_resource(checksum: str):
    """Reuse the verified, immutable estimator across inference sessions."""
    return load_spatial_model()


def png_bytes(array: np.ndarray) -> bytes:
    """Encode a lossless export in the original image geometry."""
    buffer = BytesIO()
    Image.fromarray(array).save(buffer, format="PNG")
    return buffer.getvalue()


def render() -> None:
    """Accept new images and generate masks without fitting any model."""
    st.caption("Single-image and batch inference · Extra Trees · 23 appearance features")
    st.warning("Research prototype. Use only de-identified fluoroscopic images. "
               "The initial model is trained on one acquisition; external generalization is not validated. "
               "Not for diagnosis or clinical decisions.")
    if not (MODEL_DIR / "manifest.json").is_file() or not (MODEL_DIR / "model.joblib").is_file():
        st.info("The trained model artifact is not available in this deployment.")
        return
    uploads = st.file_uploader("Fluoroscopic images", type=["png", "tiff", "tif", "jpg", "jpeg"],
                               accept_multiple_files=True, key="mis_spatial_images")
    st.caption("1–8 grayscale images · 32–1024 pixels per axis · 12 MiB per file.")
    reference = None
    polarity = "white"
    if len(uploads) == 1:
        reference = st.file_uploader("Ground truth mask (optional)", type=["png", "tiff", "tif"],
                                     key="mis_spatial_reference")
        if reference is not None:
            polarity = st.radio("Instrument pixels in reference mask", ["white", "black"],
                                horizontal=True, key="mis_spatial_polarity")
    threshold = st.slider("Segmentation threshold", .1, .9, .5, .05, key="mis_spatial_threshold")
    signature = (tuple((u.name, sha256(u.getvalue()).hexdigest()) for u in uploads), threshold,
                 sha256(reference.getvalue()).hexdigest() if reference else None, polarity)
    if st.session_state.get("mis_spatial_signature") != signature:
        st.session_state.pop("mis_spatial_result", None)
    if st.button("Run segmentation", type="primary", key="mis_spatial_run",
                 disabled=not 1 <= len(uploads) <= 8):
        st.session_state.pop("mis_spatial_result", None)
        try:
            images = [decode_image(u.getvalue()) for u in uploads]
            truth = decode_mask(reference.getvalue(), images[0].shape, polarity) if reference else None
            checksum = sha256((MODEL_DIR / "manifest.json").read_bytes()).hexdigest()
            with st.spinner("Loading the trained model"):
                model, metadata = model_resource(checksum)
            progress = st.progress(0, text="Segmenting images")
            results = []
            for index, (upload, image) in enumerate(zip(uploads, images)):
                start = perf_counter()
                score, mask = predict_image(model, image, threshold)
                elapsed = perf_counter() - start
                results.append(dict(name=upload.name, image=image, score=score,
                                    mask=mask, seconds=elapsed, truth=truth))
                progress.progress((index+1)/len(images), text=f"{index+1}/{len(images)} images")
            st.session_state["mis_spatial_result"] = results
            st.session_state["mis_spatial_signature"] = signature
            st.session_state["mis_spatial_model"] = metadata
        except (ValueError, OSError, UnidentifiedImageError) as error:
            st.error(str(error))
    results = st.session_state.get("mis_spatial_result")
    if results is None:
        return
    metadata = st.session_state["mis_spatial_model"]
    st.caption(f"Model: {metadata['scope']} · {metadata['training_images']} training images")
    index = st.selectbox("Review image", range(len(results)), format_func=lambda i: results[i]["name"],
                         key="mis_spatial_review")
    result = results[index]
    mask, image, score = result["mask"], result["image"], result["score"]
    gray = normalize_image(image).astype(np.uint8)
    overlay = np.repeat(gray[..., None], 3, axis=2)
    overlay[mask] = (overlay[mask].astype(float)*.35 + np.array([40, 220, 160])*.65).astype(np.uint8)
    cards([("Images", len(results), "Processed"), ("Foreground pixels", f"{mask.sum():,}", "Predicted"),
           ("Foreground area", f"{mask.mean():.2%}", "Image fraction"),
           ("Inference time", f"{result['seconds']:.2f} s", "Selected image")])
    panels = [("Input image", gray), ("Instrument score", score),
              ("Predicted mask", mask.astype(np.uint8)*255), ("Segmentation overlay", overlay)]
    for pair in (panels[:2], panels[2:]):
        left, right = st.columns(2)
        for column, (title, data) in zip((left,right), pair):
            with column:
                with st.container(border=True):
                    st.markdown(f"**{title}**")
                    st.image(data, clamp=True, width="stretch")
    st.caption("Scores are classifier outputs, not calibrated clinical confidence. White pixels denote predicted instruments.")
    if result["truth"] is not None:
        target = result["truth"]
        p, t = (~mask).astype(np.uint8), (~target).astype(np.uint8)
        metrics = {**measure_mask_errors(p,t), **measure_structure(p,t)}
        st.subheader("Reference-mask evaluation")
        cards([(name, f"{metrics[name]:.2%}", "Foreground overlap") for name in ("Dice","IoU","clDice")])
        left, right = st.columns(2)
        left.image(target.astype(np.uint8)*255, caption="Ground truth mask", width="stretch")
        error = np.zeros((*mask.shape,3), dtype=np.uint8)
        error[mask & target] = [40,180,120]
        error[mask & ~target] = [220,70,70]
        error[~mask & target] = [60,130,220]
        right.image(error, caption="Agreement (green) · false positives (red) · misses (blue)", width="stretch")
        st.dataframe(pd.DataFrame([metrics]), hide_index=True, width="stretch")
    else:
        st.caption("Dice, IoU and other reference metrics require an optional ground truth mask.")
    packed = BytesIO()
    with ZipFile(packed,"w",compression=ZIP_DEFLATED) as archive:
        for i, row in enumerate(results,1):
            archive.writestr(f"mask_{i:02d}.png",png_bytes(row["mask"].astype(np.uint8)*255))
        archive.writestr("summary.csv",pd.DataFrame([{"image":row["name"],"seconds":row["seconds"],
                       "foreground_pixels":int(row["mask"].sum())} for row in results]).to_csv(index=False))
    st.download_button("Download predicted mask",png_bytes(mask.astype(np.uint8)*255),
                       "predicted_mask.png","image/png",key="mis_spatial_mask")
    st.download_button("Download batch results",packed.getvalue(),"segmentation_results.zip",
                       "application/zip",key="mis_spatial_batch")
