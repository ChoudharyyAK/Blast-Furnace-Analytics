"""
Blast Furnace Data Preprocessing & Analytics Dashboard
=======================================================
Main entry point for the Streamlit multi-page application.
Run with:  streamlit run dashboard/app.py
"""

import sys
import os
from pathlib import Path

# ── Make src/ importable ────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

# ── Page configuration (must be first Streamlit call) ───────────────────────
st.set_page_config(
    page_title="Blast Furnace Analytics",
    page_icon="🔥",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "Get Help": None,
        "Report a bug": None,
        "About": "Blast Furnace Data Preprocessing & Analytics Dashboard",
    },
)

# ── Custom global CSS ────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Fonts ── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* ── Dark sidebar ── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f172a 0%, #1e293b 100%);
    border-right: 1px solid #334155;
}
[data-testid="stSidebar"] * {
    color: #e2e8f0 !important;
}
[data-testid="stSidebar"] .stRadio > label {
    font-weight: 500;
    letter-spacing: 0.02em;
}

/* ── Main background ── */
[data-testid="stAppViewContainer"] {
    background: #0f172a;
}
[data-testid="stMain"] {
    background: #0f172a;
}

/* ── Metric cards ── */
[data-testid="stMetric"] {
    background: linear-gradient(135deg, #1e293b, #0f172a);
    border: 1px solid #334155;
    border-radius: 12px;
    padding: 16px 20px;
}
[data-testid="stMetricLabel"] { color: #94a3b8 !important; font-size: 0.8rem !important; }
[data-testid="stMetricValue"] { color: #f1f5f9 !important; font-size: 1.6rem !important; font-weight: 700 !important; }
[data-testid="stMetricDelta"] { font-size: 0.8rem !important; }

/* ── Headings ── */
h1 { color: #f8fafc !important; font-weight: 700 !important; }
h2 { color: #e2e8f0 !important; font-weight: 600 !important; }
h3 { color: #cbd5e1 !important; font-weight: 500 !important; }
p, li, label { color: #94a3b8 !important; }

/* ── DataFrames ── */
[data-testid="stDataFrame"] { border-radius: 10px; overflow: hidden; }

/* ── Buttons ── */
.stButton > button {
    background: linear-gradient(135deg, #3b82f6, #6366f1);
    color: white !important;
    border: none;
    border-radius: 8px;
    font-weight: 600;
    padding: 0.5rem 1.5rem;
    transition: all 0.2s ease;
}
.stButton > button:hover {
    transform: translateY(-1px);
    box-shadow: 0 4px 15px rgba(59, 130, 246, 0.4);
}

/* ── Selectbox / Multiselect ── */
[data-testid="stSelectbox"] div, [data-testid="stMultiSelect"] div {
    border-radius: 8px;
}

/* ── Dividers ── */
hr { border-color: #334155 !important; }

/* ── Info / Warning / Success boxes ── */
[data-testid="stAlert"] {
    border-radius: 10px;
    border-left-width: 4px;
}

/* ── Tabs ── */
[data-testid="stTabs"] [data-baseweb="tab-list"] {
    background: #1e293b;
    border-radius: 10px;
    padding: 4px;
    gap: 4px;
}
[data-testid="stTabs"] [data-baseweb="tab"] {
    border-radius: 7px;
    color: #94a3b8 !important;
    font-weight: 500;
}
[data-testid="stTabs"] [aria-selected="true"] {
    background: linear-gradient(135deg, #3b82f6, #6366f1) !important;
    color: white !important;
}

/* ── Plotly charts background ── */
.js-plotly-plot .plotly .bg { fill: transparent !important; }

/* ── Sidebar logo area ── */
.sidebar-logo {
    text-align: center;
    padding: 1.5rem 0 1rem 0;
    border-bottom: 1px solid #334155;
    margin-bottom: 1.5rem;
}
.sidebar-logo h2 {
    font-size: 1.1rem !important;
    font-weight: 700 !important;
    color: #f8fafc !important;
    margin: 0.3rem 0 0 0;
}
.sidebar-logo p {
    font-size: 0.75rem !important;
    color: #64748b !important;
    margin: 0;
}

/* ── Hide Streamlit default pages menu ── */
[data-testid="stSidebarNav"] { display: none !important; }

/* ── Glow cards ── */
.glow-card {
    background: linear-gradient(135deg, #1e293b, #0f172a);
    border: 1px solid #334155;
    border-radius: 14px;
    padding: 1.5rem;
    margin-bottom: 1rem;
    transition: border-color 0.2s ease;
}
.glow-card:hover { border-color: #3b82f6; }
</style>
""", unsafe_allow_html=True)

# ── Import and render page ───────────────────────────────────────────────────
from dashboard.pages import (
    page_home,
    page_data_explorer,
    page_eda,
    page_preprocessing,
    page_feature_engineering,
    page_visualizations,
)

# ── Sidebar Navigation ───────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div class="sidebar-logo">
        <div style="font-size:2.5rem;">🔥</div>
        <h2>Blast Furnace<br>Analytics</h2>
        <p>Data Preprocessing & Insights</p>
    </div>
    """, unsafe_allow_html=True)

    page = st.radio(
        "Navigate",
        options=[
            "🏠  Home",
            "📂  Data Explorer",
            "🔍  EDA",
            "⚙️  Preprocessing",
            "🔬  Feature Engineering",
            "📈  Visualizations",
        ],
        label_visibility="collapsed",
    )

    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown("""
    <div style='padding: 0.5rem 0; font-size: 0.75rem; color: #475569 !important;'>
        <b style='color:#64748b !important;'>Dataset Info</b><br>
        📊 29,602 hourly records<br>
        📅 1,233 days of operation<br>
        🌡️ 28 sensor variables<br>
        🏭 2 blast furnace datasets
    </div>
    """, unsafe_allow_html=True)

# ── Render selected page ─────────────────────────────────────────────────────
PAGES = {
    "🏠  Home":                page_home.render,
    "📂  Data Explorer":       page_data_explorer.render,
    "🔍  EDA":                 page_eda.render,
    "⚙️  Preprocessing":       page_preprocessing.render,
    "🔬  Feature Engineering": page_feature_engineering.render,
    "📈  Visualizations":      page_visualizations.render,
}

PAGES[page]()
