"""Data Explorer page for Blast Furnace dashboard."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st
import pandas as pd
import plotly.express as px
from dashboard.pages.shared import load_data_with_spinner, section_header, no_data_warning
from src import config
from src.data_understanding import compute_summary_statistics, analyze_missing_values

def render():
    section_header('📂 Data Explorer', 'Load, preview, and understand the raw blast furnace datasets')

    # Data Loading
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        if st.button('🚀 Load Both Datasets', use_container_width=True):
            load_data_with_spinner()
            st.success('✅ Data loaded successfully! (Data is cached in memory for fast page switching)')

    if 'data1_raw' not in st.session_state:
        no_data_warning()
        return

    data1 = st.session_state['data1_raw']
    data2 = st.session_state['data2_raw']

    # Tabs
    tab1, tab2, tab3 = st.tabs(['Dataset 1 — Large', 'Dataset 2 — With State Labels', 'Variable Reference'])

    # Tab 1: Dataset 1
    with tab1:
        st.markdown('### Dataset 1 Overview')
        c1, c2, c3, c4 = st.columns(4)
        c1.metric('Rows', f"{len(data1):,}")
        c2.metric('Columns', f"{len(data1.columns)}")
        c3.metric('Date Start', str(data1['dt'].min().date()) if 'dt' in data1.columns else str(data1.index.min().date()))
        c4.metric('Date End', str(data1['dt'].max().date()) if 'dt' in data1.columns else str(data1.index.max().date()))

        st.markdown('#### Raw Data Preview (First 50 Rows)')
        st.dataframe(data1.head(50), use_container_width=True)

        with st.expander('📊 Compute Summary Statistics'):
            if st.button('Run Statistics on Dataset 1'):
                with st.spinner('Computing...'):
                    stats = compute_summary_statistics(data1)
                    st.dataframe(stats.style.background_gradient(subset=['missing_pct'], cmap='Reds'), use_container_width=True)

        st.markdown('#### Missing Values by Column')
        missing = analyze_missing_values(data1)
        miss_df = pd.DataFrame({'Column': missing['columns_with_missing'], 'Count': [missing['missing_counts'][c] for c in missing['columns_with_missing']]}).sort_values('Count')
        if not miss_df.empty:
            fig = px.bar(miss_df, x='Count', y='Column', orientation='h', title='Missing Value Counts')
            fig.update_layout(template='plotly_dark', paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(30,41,59,1)', height=400)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.success("No missing values found in Dataset 1!")

    # Tab 2: Dataset 2
    with tab2:
        st.markdown('### Dataset 2 Overview')
        c1, c2, c3, c4 = st.columns(4)
        c1.metric('Rows', f"{len(data2):,}")
        c2.metric('Columns', f"{len(data2.columns)}")
        c3.metric('Date Start', str(data2['dt'].min().date()) if 'dt' in data2.columns else str(data2.index.min().date()))
        c4.metric('Date End', str(data2['dt'].max().date()) if 'dt' in data2.columns else str(data2.index.max().date()))

        st.markdown('#### Raw Data Preview (First 50 Rows)')
        st.dataframe(data2.head(50), use_container_width=True)
        
        if 'State of blast furnace' in data2.columns:
            st.markdown('#### State of Blast Furnace')
            state_counts = data2['State of blast furnace'].value_counts().reset_index()
            state_counts.columns = ['State', 'Count']
            fig_state = px.pie(state_counts, values='Count', names='State', hole=0.4, title='Distribution of Furnace States')
            fig_state.update_layout(template='plotly_dark', paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(30,41,59,1)')
            st.plotly_chart(fig_state, use_container_width=True)

    # Tab 3: Variable Reference
    with tab3:
        st.markdown('### Variable Dictionary')
        var_list = []
        for sym, info in config.VARIABLE_INFO.items():
            if sym == 'dt': continue
            var_list.append({
                'Symbol': sym,
                'Name': info['name'],
                'Category': info['category'].replace('_', ' ').title(),
                'Unit': info['unit'],
                'Description': info['description']
            })
        var_df = pd.DataFrame(var_list)
        st.dataframe(var_df, use_container_width=True, hide_index=True)
