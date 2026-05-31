"""Home page — landing screen for the Blast Furnace Analytics Dashboard."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from src import config


def render():
    # ── Hero ────────────────────────────────────────────────────────────────
    st.markdown("""
    <div style="
        background: linear-gradient(135deg, #1e3a5f 0%, #0f172a 60%, #1a0a2e 100%);
        border: 1px solid #334155;
        border-radius: 20px;
        padding: 3rem 2rem;
        text-align: center;
        margin-bottom: 2rem;
        position: relative;
        overflow: hidden;
    ">
        <div style="font-size: 4rem; margin-bottom: 0.5rem;">🔥</div>
        <h1 style="
            font-size: 2.4rem;
            font-weight: 800;
            background: linear-gradient(90deg, #60a5fa, #a78bfa, #f472b6);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
            margin: 0 0 0.8rem 0;
        ">Blast Furnace Analytics Dashboard</h1>
        <p style="font-size: 1.05rem; color: #94a3b8 !important; max-width: 650px; margin: 0 auto;">
            An intelligent pipeline for industrial sensor data —
            cleaning, exploratory analysis, and operational insights
            from <b style="color:#60a5fa;">29,602 hourly observations</b> across
            <b style="color:#a78bfa;">28 process variables</b>.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # ── Key Stats ────────────────────────────────────────────────────────────
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("📊 Total Records",   "29,602",    help="Hourly sensor readings in Dataset 1")
    c2.metric("🌡️ Variables",       "28",         help="Process sensor variables")
    c3.metric("📅 Time Span",       "1,233 days", help="Approx. 3.4 years of continuous operation")
    c4.metric("🏭 Datasets",        "2",          help="Dataset 1 (large) + Dataset 2 (with state labels)")
    c5.metric("✅ Data Quality",    "100 / 100",  help="After preprocessing pipeline")

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Feature Cards ───────────────────────────────────────────────────────
    st.markdown("### 🗺️ What This Dashboard Does", unsafe_allow_html=True)

    cols = st.columns(2)
    cards = [
        ("📂", "Data Explorer",
         "Load both Excel datasets, preview raw rows, inspect data types, "
         "and view the variable reference guide with units and descriptions."),
        ("🔍", "Exploratory Analysis",
         "Dive into distributions, interactive time-series plots, correlation "
         "heatmaps, outlier detection, and hourly/monthly temporal patterns."),
        ("⚙️", "Preprocessing Pipeline",
         "Remove duplicates, enforce physical constraints, interpolate missing "
         "values, and cap outliers — with full before/after comparison charts."),
        ("🔬", "Feature Engineering",
         "Generate 177 derived features: thermal efficiency, permeability index, "
         "gas utilisation ratio, peripheral temp uniformity, and work-shift flags."),
    ]

    for i, (icon, title, desc) in enumerate(cards):
        with cols[i % 2]:
            st.markdown(f"""
            <div style="
                background: linear-gradient(135deg, #1e293b, #0f172a);
                border: 1px solid #334155;
                border-radius: 14px;
                padding: 1.4rem 1.6rem;
                margin-bottom: 1rem;
                transition: border-color 0.2s;
            ">
                <div style="font-size: 1.8rem; margin-bottom: 0.4rem;">{icon}</div>
                <h3 style="color: #e2e8f0 !important; margin: 0 0 0.5rem 0;
                           font-size: 1rem; font-weight: 600;">{title}</h3>
                <p style="color: #64748b !important; font-size: 0.85rem; margin: 0; line-height: 1.6;">
                    {desc}
                </p>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Two Charts side by side ─────────────────────────────────────────────
    left, right = st.columns(2)

    # Variable category breakdown
    with left:
        st.markdown("#### Variable Categories")
        cats = {}
        for sym, info in config.VARIABLE_INFO.items():
            if sym == "dt":
                continue
            cat = info["category"].replace("_", " ").title()
            cats[cat] = cats.get(cat, 0) + 1

        cat_df = pd.DataFrame(
            list(cats.items()), columns=["Category", "Count"]
        ).sort_values("Count", ascending=False)

        fig_pie = px.pie(
            cat_df, values="Count", names="Category",
            color_discrete_sequence=config.COLOR_PALETTE["categorical"],
            hole=0.45,
        )
        fig_pie.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(30,41,59,1)",
            margin=dict(l=10, r=10, t=30, b=10),
            legend=dict(font=dict(color="#94a3b8"), bgcolor="rgba(0,0,0,0)"),
            font_color="#94a3b8",
            height=300,
        )
        fig_pie.update_traces(textfont_color="#f1f5f9")
        st.plotly_chart(fig_pie, use_container_width=True)

    # Temperature variable layout
    with right:
        st.markdown("#### Sensor Variable Groups")
        groups = {
            "Flow (2)": 2,
            "Pressure (6)": 6,
            "Top Gas Temp (4)": 4,
            "Peripheral Temp (10)": 10,
            "Gas Composition (2)": 2,
            "Process (2)": 2,
            "Time (1)": 1,
        }
        g_df = pd.DataFrame(list(groups.items()), columns=["Group", "Count"])

        fig_bar = px.bar(
            g_df, x="Count", y="Group", orientation="h",
            color="Count",
            color_continuous_scale=["#1d4ed8", "#7c3aed", "#db2777"],
        )
        fig_bar.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(30,41,59,1)",
            coloraxis_showscale=False,
            margin=dict(l=10, r=10, t=30, b=10),
            yaxis=dict(color="#94a3b8"),
            xaxis=dict(color="#94a3b8"),
            font_color="#94a3b8",
            height=300,
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Quick Start ─────────────────────────────────────────────────────────
    st.markdown("### 🚀 Quick Start Guide")
    steps = [
        ("1", "📂 Data Explorer",       "Click **Load Both Datasets** to load the Excel files into memory."),
        ("2", "🔍 EDA",                 "Explore distributions, time-series charts, correlations, and outliers."),
        ("3", "⚙️ Preprocessing",       "Configure and run the cleaning pipeline, then compare before/after."),
        ("4", "🔬 Feature Engineering", "Select feature sets and generate derived process indicators."),
        ("5", "📈 Visualizations",       "Use the interactive explorer, radar charts, and trend analysis."),
    ]

    step_cols = st.columns(len(steps))
    for col, (num, title, desc) in zip(step_cols, steps):
        col.markdown(f"""
        <div style="
            background: #1e293b;
            border: 1px solid #334155;
            border-top: 3px solid #3b82f6;
            border-radius: 10px;
            padding: 1rem;
            text-align: center;
            height: 150px;
        ">
            <div style="font-size: 1.5rem; font-weight: 800; color: #3b82f6;">{num}</div>
            <div style="font-size: 0.8rem; font-weight: 600; color: #e2e8f0 !important;
                        margin: 0.2rem 0 0.5rem;">{title}</div>
            <div style="font-size: 0.75rem; color: #64748b !important; line-height: 1.5;">{desc}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Pipeline Architecture ────────────────────────────────────────────────
    with st.expander("🏗️ Project Architecture & Module Overview"):
        arch_cols = st.columns(3)
        modules = [
            ("⚙️ config.py",              "Central configuration — paths, variable metadata, physical constraints, plot settings"),
            ("🔧 utils.py",               "Utilities — logging, timing decorator, formatting, data I/O helpers"),
            ("📂 data_loader.py",         "Excel loading, Si merge (merge_asof), dataset combination and validation"),
            ("🔍 data_understanding.py",  "EDA engine — profiling, statistics, missing values, outliers, correlations"),
            ("🧹 preprocessing.py",       "Cleaning pipeline — duplicates, missing values, outliers, normalisation"),
            ("🔬 feature_engineering.py", "177 derived features — temperature, pressure, gas, temporal aggregates"),
            ("📊 visualization.py",       "12+ plot functions — static (matplotlib) and interactive (plotly)"),
            ("📓 blast_furnace_analysis.ipynb", "Jupyter notebook — full 10-section analysis workflow"),
            ("🌐 dashboard/app.py",       "This Streamlit dashboard — multi-page interactive web application"),
        ]
        for i, (name, desc) in enumerate(modules):
            with arch_cols[i % 3]:
                st.markdown(f"""
                <div style="background:#1e293b; border:1px solid #334155; border-radius:8px;
                            padding:0.8rem; margin-bottom:0.8rem;">
                    <b style="color:#60a5fa; font-size:0.8rem;">{name}</b><br>
                    <span style="color:#64748b; font-size:0.75rem;">{desc}</span>
                </div>
                """, unsafe_allow_html=True)

    # ── Footer ───────────────────────────────────────────────────────────────
    st.markdown("""
    <hr style="border-color: #1e293b; margin-top: 2rem;">
    <div style="text-align: center; padding: 1rem 0; color: #334155 !important; font-size: 0.8rem;">
        🔥 Blast Furnace Analytics Dashboard &nbsp;|&nbsp;
        Built with Python, Streamlit & Plotly &nbsp;|&nbsp;
        Dataset: Mendeley Process Sensor Dataset
    </div>
    """, unsafe_allow_html=True)
