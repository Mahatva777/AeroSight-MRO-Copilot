import streamlit as st
import json
import os
import sys

# Ensure src/ is importable
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.decision_engine import get_recommendation
from src.predict import _load_resources, _demo_unit

# ── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(page_title="AeroSight MRO Copilot", layout="wide")

st.title("AeroSight Edge AI Secure MRO Copilot")
st.markdown("Combines RUL prediction, maintenance record trust scoring, and RAG-based manual retrieval for explainable decision support.")

# ── Load initial resources to get available units ────────────────────────────
# We need to know available units. Let's load the maintenance logs to find them.
ROOT = os.path.dirname(os.path.abspath(__file__))
MAINTENANCE_LOGS_PATH = os.path.join(ROOT, "data", "maintenance_logs.json")

@st.cache_data
def load_units():
    with open(MAINTENANCE_LOGS_PATH, "r") as f:
        logs = json.load(f)
    return sorted([record["unit_id"] for record in logs])

available_units = load_units()

# For the demo, we want the default unit to be 42 (if it exists)
default_index = available_units.index(42) if 42 in available_units else 0

# ── Sidebar / Controls ───────────────────────────────────────────────────────
st.sidebar.header("Controls")
selected_unit = st.sidebar.selectbox("Select Engine Unit", available_units, index=default_index)

# ── Run Engine ───────────────────────────────────────────────────────────────
with st.spinner(f"Analyzing Unit {selected_unit}..."):
    try:
        # Note: predict_rul might fail if it's not the demo unit due to how it's written (hardcoded to demo unit).
        # Let's check predict.py behavior:
        # `if unit_id == _demo_unit["unit_number"]:`... else `raise ValueError`.
        # To make the dashboard robust, we might need to handle this exception, or just let it fail gracefully.
        audit_trail = get_recommendation(selected_unit)
    except Exception as e:
        st.error(f"Error processing unit {selected_unit}: {e}")
        st.stop()

# ── Display Metrics ──────────────────────────────────────────────────────────
col1, col2, col3 = st.columns(3)

health = audit_trail["engine_health_status"]
health_color = "red" if health == "Critical" else "orange" if health == "Warning" else "green"

with col1:
    st.markdown(f"### Engine Health")
    st.markdown(f"<h2 style='color: {health_color};'>{health}</h2>", unsafe_allow_html=True)

with col2:
    st.metric("Predicted RUL (cycles)", audit_trail["predicted_rul"])

with col3:
    trust = audit_trail["trust_score"]
    trust_color = "red" if trust < 60 else "green"
    st.markdown(f"### Record Trust Score")
    st.markdown(f"<h2 style='color: {trust_color};'>{trust}/100</h2>", unsafe_allow_html=True)

st.markdown("---")

# ── Maintenance Log Panel ────────────────────────────────────────────────────
st.header("Maintenance Record")
from src.trust_check import _get_record
try:
    record = _get_record(selected_unit)
    with st.expander("View Raw Maintenance Log", expanded=True):
        st.json(record)
except Exception:
    st.warning("No maintenance record found.")
    
st.markdown("---")

# ── Recommendation Panels ────────────────────────────────────────────────────
st.header("Decision Support")
st.info(f"**Recommendation:** {audit_trail['recommendation']}")

col_issues, col_manual = st.columns(2)

with col_issues:
    st.subheader("Detected Issues")
    if audit_trail["issues"]:
        for issue in audit_trail["issues"]:
            st.error(issue)
    else:
        st.success("No maintenance record issues detected.")

with col_manual:
    st.subheader("Relevant Manual Section")
    st.markdown(f"**{audit_trail['retrieved_section_title']}**")
    st.write(audit_trail["retrieved_section_text"])
    if audit_trail["retrieval_similarity_score"] > 0:
         st.caption(f"Similarity Score: {audit_trail['retrieval_similarity_score']}")

# ── Degradation Plot ─────────────────────────────────────────────────────────
st.markdown("---")
st.header("RUL Degradation Plot")
plot_path = os.path.join(ROOT, "outputs", "rul_degradation_plot.png")
if os.path.exists(plot_path) and selected_unit == 42:
    st.image(plot_path, use_container_width=True)
else:
    st.info("Degradation plot is only available for the demo unit (42) in this PoC.")

# ── Audit Trail ──────────────────────────────────────────────────────────────
st.markdown("---")
with st.expander("View Full Audit Trail (JSON)"):
    st.json(audit_trail)
