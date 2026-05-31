"""Feature Engineering page for Blast Furnace dashboard."""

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
from dashboard.pages.shared import section_header, no_data_warning, get_processed_data
from src import config
from src.feature_engineering import run_feature_engineering

def render():
    section_header('🔬 Feature Engineering', 'Generate derived features from blast furnace sensor data')

    data, _ = get_processed_data()
    if data is None:
        if 'data1_raw' in st.session_state:
            data = st.session_state['data1_raw']
            st.info('Using raw data. For best results, run preprocessing first.')
        else:
            no_data_warning()
            return

    st.markdown('### Feature Generation Settings')
    c1, c2, c3, c4 = st.columns(4)
    do_temp = c1.checkbox('🌡️ Temperature Aggregates', value=True)
    do_roc = c1.checkbox('📊 Rate of Change', value=True)
    do_pres = c2.checkbox('⚙️ Pressure Features', value=True)
    do_temp_feat = c2.checkbox('⏱️ Temporal Features', value=True)
    do_gas = c3.checkbox('🔥 Gas Features', value=True)
    do_roll = c3.checkbox('📉 Rolling Statistics', value=False)
    do_lag = c4.checkbox('⏪ Lag Features', value=False)

    if st.button('✨ Generate Features', type='primary'):
        sets = []
        if do_temp: sets.append('temperature_aggregates')
        if do_pres: sets.append('pressure_features')
        if do_gas: sets.append('gas_features')
        if do_temp_feat: sets.append('temporal_features')
        if do_roc: sets.append('rate_of_change')
        if do_roll: sets.append('rolling_statistics')
        if do_lag: sets.append('lag_features')
        
        with st.spinner('Generating features...'):
            eng, report = run_feature_engineering(data, feature_sets=sets)
            st.session_state['data1_engineered'] = eng
            st.session_state['feature_report'] = report
            st.success(f"Generated {report['new_features_count']} new features!")

    if 'data1_engineered' in st.session_state:
        eng = st.session_state['data1_engineered']
        report = st.session_state['feature_report']

        tab1, tab2, tab3, tab4 = st.tabs(['📊 Feature Summary', '🌡️ Temp Insights', '⚙️ Process Indicators', '💾 Download'])

        with tab1:
            st.markdown('### Engineering Summary')
            c1, c2, c3 = st.columns(3)
            c1.metric('Original Columns', report['original_columns'])
            c2.metric('New Features', report['new_features_count'])
            c3.metric('Total Columns', report['total_columns'])
            
            st.markdown('#### Generated Features List')
            st.write(report['feature_names'])

        with tab2:
            st.markdown('### Temperature Insights')
            if 'thermal_efficiency_proxy' in eng.columns:
                fig = px.line(eng, x=eng.index if isinstance(eng.index, pd.DatetimeIndex) else eng['dt'], y='thermal_efficiency_proxy', title='Thermal Efficiency Proxy')
                fig.update_layout(template='plotly_dark', paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(30,41,59,1)')
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.warning("Generate 'Temperature Aggregates' to see these insights.")

        with tab3:
            st.markdown('### Key Process Indicators')
            cols_to_plot = [c for c in ['permeability_index', 'gas_utilization_index', 'CO2_H2_ratio'] if c in eng.columns]
            if cols_to_plot:
                fig = make_subplots(rows=len(cols_to_plot), cols=1, shared_xaxes=True, subplot_titles=cols_to_plot)
                x_val = eng.index if isinstance(eng.index, pd.DatetimeIndex) else eng['dt']
                for i, c in enumerate(cols_to_plot):
                    fig.add_trace(go.Scatter(x=x_val, y=eng[c], line=dict(color='#3b82f6', width=1)), row=i+1, col=1)
                fig.update_layout(template='plotly_dark', paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(30,41,59,1)', height=250*len(cols_to_plot), showlegend=False)
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.warning("Generate 'Pressure Features' and 'Gas Features' to see these insights.")

        with tab4:
            st.markdown('### Data Export')
            st.dataframe(eng.head(100), use_container_width=True)
            csv = eng.to_csv().encode('utf-8')
            st.download_button('💾 Download Engineered Dataset CSV', data=csv, file_name='blast_furnace_engineered.csv', mime='text/csv')
