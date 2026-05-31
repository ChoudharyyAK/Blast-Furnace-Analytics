"""EDA page for Blast Furnace dashboard."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from dashboard.pages.shared import section_header, no_data_warning
from src import config
from src.data_understanding import detect_outliers, compute_correlation_matrix, analyze_temporal_patterns

def render():
    section_header('🔍 Exploratory Data Analysis', 'Visualize distributions, correlations, outliers and temporal patterns')

    if 'data1_raw' not in st.session_state:
        no_data_warning()
        return

    data = st.session_state['data1_raw']

    tab1, tab2, tab3, tab4, tab5 = st.tabs(['📊 Distributions', '📈 Time Series', '🔥 Correlations', '⚠️ Outliers', '⏱️ Temporal Patterns'])

    # Tab 1: Distributions
    with tab1:
        st.markdown('### Variable Distributions')
        num_cols = data.select_dtypes(include='number').columns.tolist()
        num_cols = [c for c in num_cols if c != 'Si'] # Si has too many NaNs initially for good histograms
        selected_vars = st.multiselect('Select Variables', num_cols, default=['Fb', 'Ph', 'Th', 'CO2'] if 'Fb' in num_cols else num_cols[:4])
        
        for var in selected_vars:
            fig = make_subplots(rows=1, cols=2, subplot_titles=(f'{var} Histogram', f'{var} Box Plot'), column_widths=[0.7, 0.3])
            fig.add_trace(go.Histogram(x=data[var], name='Hist', marker_color='#3b82f6'), row=1, col=1)
            fig.add_trace(go.Box(y=data[var], name='Box', marker_color='#8b5cf6'), row=1, col=2)
            fig.update_layout(template='plotly_dark', paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(30,41,59,1)', height=350, showlegend=False)
            st.plotly_chart(fig, use_container_width=True)

    # Tab 2: Time Series
    with tab2:
        st.markdown('### Time Series Trends')
        ts_vars = st.multiselect('Select Variables for Time Series', num_cols, default=['Fb', 'Th'] if 'Fb' in num_cols else num_cols[:2])
        if ts_vars:
            # Create subplots
            fig = make_subplots(rows=len(ts_vars), cols=1, shared_xaxes=True, vertical_spacing=0.05, subplot_titles=ts_vars)
            for i, var in enumerate(ts_vars):
                color = config.COLOR_PALETTE['categorical'][i % len(config.COLOR_PALETTE['categorical'])]
                # Use index if it's datetime, else 'dt'
                x_data = data.index if isinstance(data.index, pd.DatetimeIndex) else data['dt']
                fig.add_trace(go.Scatter(x=x_data, y=data[var], mode='lines', name=var, line=dict(color=color, width=1)), row=i+1, col=1)
            
            fig.update_layout(template='plotly_dark', paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(30,41,59,1)', height=200*len(ts_vars), showlegend=False)
            fig.update_xaxes(rangeslider=dict(visible=True), row=len(ts_vars), col=1)
            st.plotly_chart(fig, use_container_width=True)

    # Tab 3: Correlations
    with tab3:
        st.markdown('### Correlation Heatmap')
        corr_vars = st.multiselect('Select Variables to Correlate', num_cols, default=[c for c in num_cols if c not in ['year', 'month', 'day', 'hour']])
        method = st.selectbox('Correlation Method', ['pearson', 'spearman'])
        
        if len(corr_vars) > 1:
            with st.spinner('Computing correlation...'):
                corr_matrix = data[corr_vars].corr(method=method)
                fig = px.imshow(corr_matrix, text_auto='.2f', aspect='auto', color_continuous_scale='RdBu_r', zmin=-1, zmax=1)
                fig.update_layout(template='plotly_dark', paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(30,41,59,1)', height=600)
                st.plotly_chart(fig, use_container_width=True)

    # Tab 4: Outliers
    with tab4:
        st.markdown('### Outlier Detection (IQR Method)')
        threshold = st.slider('IQR Multiplier Threshold', 1.0, 3.0, 1.5, 0.25)
        if st.button('Detect Outliers'):
            with st.spinner('Detecting...'):
                outliers = detect_outliers(data, method='iqr', threshold=threshold)
                st.metric('Total Outlier Data Points', f"{outliers['total_outliers']:,}")
                
                out_df = outliers['summary']
                out_df = out_df[out_df['outlier_count'] > 0].sort_values('outlier_count', ascending=False)
                
                fig = px.bar(out_df, x='outlier_count', y=out_df.index, orientation='h', title='Outliers per Variable')
                fig.update_layout(template='plotly_dark', paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(30,41,59,1)', height=400)
                st.plotly_chart(fig, use_container_width=True)
                
                st.dataframe(out_df, use_container_width=True)

    # Tab 5: Temporal Patterns
    with tab5:
        st.markdown('### Temporal Patterns')
        
        if 'temporal_analyzed' not in st.session_state:
            st.session_state['temporal_analyzed'] = False
            
        if st.button('Analyze Temporal Patterns'):
            st.session_state['temporal_analyzed'] = True
            
        if st.session_state['temporal_analyzed']:
            with st.spinner('Analyzing time structure...'):
                temporal = analyze_temporal_patterns(data)
                
                st.markdown('#### Hourly Averages')
                hourly = temporal['hourly_means']
                var_to_plot = st.selectbox('Select Variable for Hourly Pattern', [c for c in hourly.columns if c != 'Si'])
                if var_to_plot:
                    fig = px.line(hourly, x=hourly.index, y=var_to_plot, title=f'Average {var_to_plot} by Hour of Day', markers=True)
                    fig.update_layout(template='plotly_dark', paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(30,41,59,1)', xaxis_title='Hour (0-23)')
                    st.plotly_chart(fig, use_container_width=True)
                
                
                # st.info(f"Detected {len(temporal['irregular_gaps'])} irregular time gaps in the dataset sequence.")
