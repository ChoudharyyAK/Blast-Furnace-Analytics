"""Visualizations page for Blast Furnace dashboard."""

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
from dashboard.pages.shared import section_header, no_data_warning
from src import config

def render():
    section_header('📈 Visualizations', 'Interactive charts for deep process understanding')

    if 'data1_raw' not in st.session_state:
        no_data_warning()
        return

    # Prefer processed data, fallback to raw
    data = st.session_state.get('data1_processed', st.session_state['data1_raw'])
    
    # Ensure dt is properly set as an index or column for time filtering
    if 'dt' in data.columns:
        data = data.copy()
        data['dt'] = pd.to_datetime(data['dt'])
        data.set_index('dt', inplace=True)
    elif not isinstance(data.index, pd.DatetimeIndex):
        st.warning("Data lacks datetime index or 'dt' column, some visualisations may not work optimally.")

    tab1, tab2, tab3 = st.tabs(['🌡️ Temp Radar', '📉 Interactive Explorer', '📊 Summary Heatmap'])

    with tab1:
        st.markdown('### Peripheral Temperature Profile (Tp1-Tp10)')
        if all(v in data.columns for v in config.PERIPHERAL_TEMP_VARS):
            if isinstance(data.index, pd.DatetimeIndex):
                dates = data.index.date
                selected_date = st.date_input('Select Date', dates.min(), min_value=dates.min(), max_value=dates.max())
                daily_data = data[data.index.date == selected_date]
                if not daily_data.empty:
                    mean_vals = daily_data[config.PERIPHERAL_TEMP_VARS].mean().values
                    
                    fig = go.Figure()
                    fig.add_trace(go.Scatterpolar(
                        r=list(mean_vals) + [mean_vals[0]],
                        theta=config.PERIPHERAL_TEMP_VARS + [config.PERIPHERAL_TEMP_VARS[0]],
                        fill='toself',
                        name='Daily Mean Profile',
                        line_color='#3b82f6'
                    ))
                    fig.update_layout(
                        template='plotly_dark', paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(30,41,59,1)',
                        polar=dict(radialaxis=dict(visible=True)),
                        showlegend=False
                    )
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.warning("No data for selected date.")
            else:
                 st.warning("Requires datetime index.")
        else:
            st.warning("Peripheral temperature variables (Tp1-Tp10) not found in dataset.")

    with tab2:
        st.markdown('### Multi-Variable Interactive Explorer')
        num_cols = data.select_dtypes(include='number').columns.tolist()
        
        c1, c2, c3 = st.columns(3)
        x_var = c1.selectbox('X-axis Variable', num_cols, index=num_cols.index('Fb') if 'Fb' in num_cols else 0)
        y_var = c2.selectbox('Y-axis Variable', num_cols, index=num_cols.index('Th') if 'Th' in num_cols else 1)
        c_var = c3.selectbox('Color By (Optional)', ['None'] + num_cols)
        
        color_kw = {} if c_var == 'None' else {'color': c_var}
        fig = px.scatter(data.sample(n=min(5000, len(data))), x=x_var, y=y_var, **color_kw, title=f'{y_var} vs {x_var}')
        fig.update_layout(template='plotly_dark', paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(30,41,59,1)')
        st.plotly_chart(fig, use_container_width=True)

    with tab3:
        st.markdown('### Summary Statistics Heatmap')
        stats = data.describe().T[['mean', 'std', 'min', '50%', 'max']]
        # Standardise for color scale to make sense
        stats_norm = (stats - stats.mean()) / stats.std()
        
        fig = px.imshow(stats_norm, text_auto='.2f', aspect='auto', color_continuous_scale='Viridis', title='Standardised Summary Statistics')
        fig.update_layout(template='plotly_dark', paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(30,41,59,1)', height=600)
        st.plotly_chart(fig, use_container_width=True)
