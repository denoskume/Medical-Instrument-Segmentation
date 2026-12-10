"""MIS — image analysis workstation."""
import json
from html import escape
import pandas as pd
import streamlit as st

from app.components import ROOT, read_run
from app.views import analytics, benchmark, dataset, overview, processing, segmentation

st.set_page_config(page_title="Medical Instrument Segmentation (MIS)", page_icon="🔬", layout="wide")
st.html("<style>" + (ROOT / "app" / "workstation.css").read_text(encoding="utf-8") + "</style>")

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
available_runs = ["Recorded acquisition results"]
status_file = local_results / "reports" / "run_status.json"
run_complete = status_file.is_file() and json.loads(status_file.read_text(encoding="utf-8")).get("state") == "complete"
if run_complete and (local_results / "arrays" / "review_arrays.npz").is_file():
    available_runs.insert(0, "Processed acquisition")
source_key = "mis_workstation_source_v3"
if st.session_state.get(source_key) not in available_runs:
    st.session_state[source_key] = available_runs[0]
if st.session_state[source_key] == "Processed acquisition":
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
selected_page = slugs.get(st.query_params.get("view", "segmentation"), "Segmentation")
links = []
for page in pages:
    active = page == selected_page
    state = ' class="mis-active" aria-current="page"' if active else ""
    href = f"?view={page.lower()}"
    if arrays is not None and "frame" in st.query_params:
        frame = st.query_params.get("frame", "")
        if frame.isdigit():
            href += f"&amp;frame={frame}"
    links.append(f'<a href="{href}" target="_self"{state}>{escape(page)}</a>')
header = (
    '<header class="mis-header"><div class="mis-topbar">'
    '<strong>MIS | Medical Instrument Segmentation</strong><span>v1.0.0</span>'
    '</div><nav class="mis-nav" aria-label="Workspace">' + "".join(links) + '</nav></header>'
)

details = None
with st.container(key="mis_exact_shell", gap=None):
    st.html(header)
    with st.container(key="mis_exact_body", gap="small"):
        details = pages[selected_page].render(arrays, tables)

# Utility controls stay outside the reference workstation frame.
if selected_page == "Segmentation" and details is not None:
    with st.expander("Frame details & export"):
        segmentation.render_details(details, tables)
with st.expander("Results source"):
    st.selectbox("Results source", available_runs, key=source_key, label_visibility="collapsed")
st.caption("Research use only · Denos Kume & Oluwole Shokunbi")
