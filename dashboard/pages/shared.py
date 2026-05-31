"""
Shared data-loading helpers for all dashboard pages.
Uses Streamlit's session_state to cache data so it only loads once.
"""

import streamlit as st
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import numpy as np
from src import config
from src.data_loader import load_dataset_1, load_dataset_2, merge_si_data


@st.cache_data(show_spinner=False)
def get_dataset1_raw():
    """Load and merge Dataset 1 (cached)."""
    ds = load_dataset_1()
    data = ds["data"]
    si   = ds["si"]
    return merge_si_data(data, si)


@st.cache_data(show_spinner=False)
def get_dataset2_raw():
    """Load and merge Dataset 2 (cached)."""
    ds = load_dataset_2()
    data = ds["data"]
    si   = ds["si"]
    return merge_si_data(data, si)


def load_data_with_spinner():
    """Load both datasets showing a spinner; store in session_state."""
    if "data1_raw" not in st.session_state:
        with st.spinner("📂 Loading Dataset 1 from Excel… (first load takes ~10 seconds)"):
            st.session_state["data1_raw"] = get_dataset1_raw()
    if "data2_raw" not in st.session_state:
        with st.spinner("📂 Loading Dataset 2 from Excel…"):
            st.session_state["data2_raw"] = get_dataset2_raw()


def get_processed_data():
    """Return preprocessed data; run pipeline if not done yet."""
    if "data1_processed" not in st.session_state:
        from src.preprocessing import run_preprocessing_pipeline
        raw = st.session_state.get("data1_raw")
        if raw is None:
            return None, None
        with st.spinner("⚙️ Running preprocessing pipeline…"):
            processed, report = run_preprocessing_pipeline(raw)
            st.session_state["data1_processed"] = processed
            st.session_state["preprocessing_report"] = report
    return (
        st.session_state["data1_processed"],
        st.session_state.get("preprocessing_report"),
    )


def get_engineered_data():
    """Return feature-engineered data."""
    if "data1_engineered" not in st.session_state:
        from src.feature_engineering import run_feature_engineering
        processed = st.session_state.get("data1_processed")
        if processed is None:
            return None, None
        with st.spinner("🔬 Running feature engineering…"):
            eng, report = run_feature_engineering(processed)
            st.session_state["data1_engineered"] = eng
            st.session_state["feature_report"] = report
    return (
        st.session_state["data1_engineered"],
        st.session_state.get("feature_report"),
    )


def section_header(title: str, subtitle: str = ""):
    """Render a consistent section header."""
    st.markdown(f"""
    <div style='margin-bottom: 1.5rem;'>
        <h1 style='margin-bottom: 0.2rem; font-size: 1.9rem;'>{title}</h1>
        <p style='color: #64748b !important; font-size: 0.9rem; margin: 0;'>{subtitle}</p>
        <hr style='margin-top: 0.8rem; border-color: #334155;'>
    </div>
    """, unsafe_allow_html=True)


def metric_row(metrics: list):
    """Render a row of metric cards. metrics = list of (label, value, delta, help)."""
    cols = st.columns(len(metrics))
    for col, (label, value, delta, help_text) in zip(cols, metrics):
        col.metric(label=label, value=value, delta=delta, help=help_text)


def no_data_warning():
    st.warning("⚠️ Data not loaded yet. Please go to **📂 Data Explorer** first and click **Load Data**.")
