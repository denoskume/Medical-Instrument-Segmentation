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
icons = {
    "Overview": '<rect x="3" y="3" width="7" height="7" rx="1"/><rect x="14" y="3" width="7" height="7" rx="1"/><rect x="3" y="14" width="7" height="7" rx="1"/><rect x="14" y="14" width="7" height="7" rx="1"/>',
    "Dataset": '<ellipse cx="12" cy="5" rx="8" ry="3"/><path d="M4 5v14c0 4 16 4 16 0V5M4 12c0 4 16 4 16 0"/>',
    "Processing": '<path d="M4 6h16M4 12h16M4 18h16"/><circle cx="8" cy="6" r="2" fill="white"/><circle cx="16" cy="12" r="2" fill="white"/><circle cx="10" cy="18" r="2" fill="white"/>',
    "Segmentation": '<path d="M9 3H3v6m12-6h6v6M3 15v6h6m12-6v6h-6"/><path d="M8 16l8-8"/>',
    "Analytics": '<path d="M3 3v18h18M7 16l4-5 4 2 5-7"/>',
    "Benchmark": '<path d="M4 19a9 9 0 1 1 16 0M12 13l4-4"/><circle cx="12" cy="13" r="1"/>',
}
def icon(page):
    return '<svg viewBox="0 0 24 24" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">' + icons[page] + '</svg>'

links = []
for page in pages:
    active = page == selected_page
    state = ' class="mis2-active" aria-current="page"' if active else ""
    href = f"?view={page.lower()}"
    if arrays is not None and "frame" in st.query_params:
        frame = st.query_params.get("frame", "")
        if frame.isdigit():
            href += f"&amp;frame={frame}"
    links.append(f'<a href="{href}" target="_self"{state}>{icon(page)}<span>{escape(page)}</span></a>')

with st.sidebar:
    st.html('<div class="mis2-brand"><div class="mis2-mark">MIS</div><div><strong>Medical Instrument<br>Segmentation</strong><small>Research workstation</small></div></div>'
            '<div class="mis2-nav-label">Workspace</div><nav class="mis2-nav" aria-label="Workspace">' + "".join(links) + '</nav>')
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
