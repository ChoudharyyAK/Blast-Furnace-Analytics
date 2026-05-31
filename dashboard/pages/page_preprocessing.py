"""Preprocessing page for Blast Furnace dashboard."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from dashboard.pages.shared import section_header, no_data_warning, load_data_with_spinner
from src import config
from src.preprocessing import run_preprocessing_pipeline, get_preprocessing_summary
from src.data_understanding import check_data_quality

def render():
    section_header('⚙️ Data Preprocessing', 'Clean and prepare blast furnace sensor data for analysis')

    if 'data1_raw' not in st.session_state:
        no_data_warning()
        return

    data = st.session_state['data1_raw']

    col1, col2 = st.columns([1, 2])

    with col1:
        st.markdown('### Pipeline Settings')
        with st.expander('Preprocessing Steps', expanded=True):
            st.markdown('Select steps to execute:')
            do_dedup = st.checkbox('Remove Duplicate Rows', value=True)
            do_phys = st.checkbox('Validate Physical Constraints', value=True)
            do_miss = st.checkbox('Handle Missing Values', value=True)
            do_out = st.checkbox('Handle Outliers', value=True)

        with st.expander('Missing Value Settings'):
            miss_strategy = st.selectbox('Strategy', ['interpolate', 'ffill', 'bfill', 'mean', 'median'])
            miss_limit = st.number_input('Interpolation Limit', 1, 10, 3)

        with st.expander('Outlier Settings'):
            out_method = st.selectbox('Method', ['iqr', 'zscore'])
            out_action = st.selectbox('Action', ['cap', 'remove', 'replace_median', 'flag'])
            out_thresh = st.slider('Threshold', 1.0, 3.0, 1.5, 0.25)

        if st.button('▶️ Run Preprocessing Pipeline', use_container_width=True, type='primary'):
            steps = []
            if do_dedup: steps.append('remove_duplicates')
            if do_phys: steps.append('validate_constraints')
            if do_miss: steps.append('handle_missing')
            if do_out: steps.append('handle_outliers')

            with st.spinner('Running full preprocessing pipeline...'):
                processed, report = run_preprocessing_pipeline(data, steps=steps)
                st.session_state['data1_processed'] = processed
                st.session_state['preprocessing_report'] = report
                st.success('Pipeline complete!')

    with col2:
        if 'data1_processed' in st.session_state:
            processed = st.session_state['data1_processed']
            report = st.session_state['preprocessing_report']

            tab1, tab2, tab3 = st.tabs(['📋 Pipeline Report', '🔄 Before vs After', '💾 Preview & Export'])

            with tab1:
                st.markdown('### Execution Summary')
                c1, c2, c3 = st.columns(3)
                c1.metric('Rows', f"{len(processed):,}", delta=len(processed)-len(data))
                c2.metric('Missing Values', f"{report.get('final_missing', 0):,}", delta=report.get('final_missing', 0)-report.get('initial_missing', 0), delta_color='inverse')
                c3.metric('Outliers Handled', f"{report.get('outliers_handled', 0):,}")
                
                st.markdown('#### Detailed Report')
                st.code(get_preprocessing_summary(report))

            with tab2:
                st.markdown('### Before vs After Comparison')
                num_cols = [c for c in processed.select_dtypes(include='number').columns if c != 'Si']
                compare_var = st.selectbox('Select Variable to Compare', num_cols)
                
                if compare_var:
                    fig = make_subplots(rows=2, cols=2, subplot_titles=('Original Time Series', 'Processed Time Series', 'Original Distribution', 'Processed Distribution'))
                    
                    x_idx = data.index if isinstance(data.index, pd.DatetimeIndex) else data['dt']
                    x_idx_proc = processed.index if isinstance(processed.index, pd.DatetimeIndex) else processed['dt']

                    fig.add_trace(go.Scatter(x=x_idx, y=data[compare_var], mode='lines', line=dict(color='#ef4444', width=1)), row=1, col=1)
                    fig.add_trace(go.Scatter(x=x_idx_proc, y=processed[compare_var], mode='lines', line=dict(color='#10b981', width=1)), row=1, col=2)
                    
                    fig.add_trace(go.Histogram(x=data[compare_var], marker_color='#ef4444'), row=2, col=1)
                    fig.add_trace(go.Histogram(x=processed[compare_var], marker_color='#10b981'), row=2, col=2)
                    
                    fig.update_layout(template='plotly_dark', paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(30,41,59,1)', height=600, showlegend=False)
                    st.plotly_chart(fig, use_container_width=True)

            with tab3:
                st.markdown('### Processed Data Preview')
                st.dataframe(processed.head(100), use_container_width=True)
                
                csv = processed.to_csv().encode('utf-8')
                st.download_button('💾 Download Processed CSV', data=csv, file_name='blast_furnace_processed.csv', mime='text/csv')
        else:
            st.info("👈 Configure settings and click 'Run Preprocessing Pipeline' to see results here.")
