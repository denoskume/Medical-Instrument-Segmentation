"""MIS V2 — isolated dashboard preview, using the stable scientific views."""
import json
from html import escape
import pandas as pd
import streamlit as st

from app.components import ROOT, read_run
from app.views import analytics, benchmark, dataset, processing, segmentation
from app_v2 import overview

st.set_page_config(page_title="Medical Instrument Segmentation | V2 Preview", page_icon="🔬", layout="wide", initial_sidebar_state="expanded")
st.html("<style>" + (ROOT / "app" / "workstation.css").read_text(encoding="utf-8") + "\n" + (ROOT / "app_v2" / "dashboard.css").read_text(encoding="utf-8") + "</style>")

reference_tables = {
    "frame_metrics": "recorded_frame_metrics.csv",
    "sequence_metrics": "recorded_sequence_metrics.csv",
    "frame_comparison": "recorded_comparison.csv",
    "trial_metrics": "recorded_trial_metrics.csv",
    "span_analysis": "recorded_span_analysis.csv",
}
tables = {name: pd.read_csv(ROOT / "reference" / filename)
          for name, filename in reference_tables.items()}
arrays = None
local_results = ROOT / "outputs"
status_file = local_results / "reports" / "run_status.json"
run_complete = status_file.is_file() and json.loads(status_file.read_text(encoding="utf-8")).get("state") == "complete"
if run_complete and (local_results / "arrays" / "review_arrays.npz").is_file():
    # Always load the completed acquisition; obsolete UI selections cannot hide images.
    array_file = local_results / "arrays" / "review_arrays.npz"
    feature_table = local_results / "experiments/features/feature_summary.csv"
    timestamps = (array_file.stat().st_mtime_ns,
                  feature_table.stat().st_mtime_ns if feature_table.is_file() else 0)
    arrays, tables = read_run(str(local_results), timestamps)

pages = {
    "Overview": overview, "Dataset": dataset, "Processing": processing,
    "Segmentation": segmentation, "Analytics": analytics, "Benchmark": benchmark,
}
# URL-based navigation does not inherit obsolete widget state on deployment.
slugs = {page.lower(): page for page in pages}
selected_page = slugs.get(st.query_params.get("view", "overview"), "Overview")
# The stable views still own all scientific rendering. Only the shell is new.
NAV_ICONS = {
    "Overview": ":material/dashboard:",
    "Dataset": ":material/database:",
    "Processing": ":material/tune:",
    "Segmentation": ":material/crop_free:",
    "Analytics": ":material/monitoring:",
    "Benchmark": ":material/speed:",
}


def navigate(page):
    """Update the view without opening a new tab or losing the selected frame."""
    params = {"view": page.lower()}
    frame = st.query_params.get("frame", "")
    if arrays is not None and frame.isdigit():
        params["frame"] = frame
    st.query_params.from_dict(params)


with st.sidebar:
    st.html('<div class="mis2-brand"><div class="mis2-mark">MIS</div><div><strong>Medical Instrument<br>Segmentation</strong><small>Research workstation</small></div></div>'
            '<div class="mis2-nav-label">Workspace</div>')
    with st.container(key="mis2_navigation", gap=None):
        for page in pages:
            st.button(page, key=f"mis2_nav_{page.lower()}",
                      icon=NAV_ICONS[page], width="stretch",
                      type="primary" if page == selected_page else "secondary",
                      on_click=navigate, args=(page,))
    st.html('<div class="mis2-foot"><b>Retrospective study</b><div>Centrale Nantes · V2 preview</div>'
            '<a href="https://github.com/denoskume/Medical-Instrument-Segmentation" target="_blank" rel="noopener noreferrer">Project repository ↗</a></div>')

subtitles = {
    "Overview": "Recorded segmentation performance and comparison of approaches.",
    "Dataset": "Fluoroscopic images, reference masks and dataset quality.",
    "Processing": "Preprocessing and classical segmentation experiments.",
    "Segmentation": "Frame-by-frame comparison of both approaches.",
    "Analytics": "Detailed metrics and method comparisons.",
    "Benchmark": "Execution times and numerical equivalence.",
}
status = "Completed local acquisition" if arrays is not None else "Recorded acquisition"
header = (
    '<div class="mis2-topbar"><span>Workspace &nbsp;/&nbsp; <strong>' + escape(selected_page) + '</strong></span>'
    '<span class="mis2-status"><i></i>' + escape(status) + ' <b>V2 preview</b></span></div>'
    '<div class="mis2-page-head"><h1>' + escape(selected_page) + '</h1><p>' + escape(subtitles[selected_page]) + '</p></div>'
)

details = None
with st.container(key="mis2_shell", gap=None):
    st.html(header)
    with st.container(key="mis_exact_body", gap="medium"):
        if selected_page == "Overview" and st.query_params.get("demo") == "1":
            st.markdown("### Application Demo")
            st.video(str(ROOT / "outputs" / "video" / "demo.mp4"),
                     format="video/mp4", loop=False, autoplay=False)
        details = pages[selected_page].render(arrays, tables)

# Utility controls stay outside the reference workstation frame.
if selected_page == "Segmentation" and details is not None:
    with st.expander("Frame details & export"):
        segmentation.render_details(details, tables)
