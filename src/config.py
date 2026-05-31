"""Configuration module for the Blast Furnace Data Preprocessing & Analytics project.

This module centralizes all configuration constants including file paths,
variable definitions, processing parameters, and visualization settings.
All other modules import from this configuration to ensure consistency.
"""

from pathlib import Path
import logging


# Directory Paths
PROJECT_ROOT = Path(r"c:\Users\akshi\OneDrive\Desktop\Blast Furnace Project")
DATA_DIR = PROJECT_ROOT / "Process data collected by blast-furnace sensors"
SRC_DIR = PROJECT_ROOT / "src"
OUTPUT_DIR = PROJECT_ROOT / "output"
PLOTS_DIR = OUTPUT_DIR / "plots"
PROCESSED_DATA_DIR = OUTPUT_DIR / "processed_data"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
DASHBOARD_DIR = PROJECT_ROOT / "dashboard"
LOG_DIR = OUTPUT_DIR / "logs"

# Create output directories if they don't exist
for _dir in [OUTPUT_DIR, PLOTS_DIR, PROCESSED_DATA_DIR, 
             LOG_DIR, NOTEBOOKS_DIR, DASHBOARD_DIR]:
    _dir.mkdir(parents=True, exist_ok=True)


# Data File Paths
DATASET_1_PATH = DATA_DIR / "1_blast_furnace_data_first_dataset.xlsx"
DATASET_2_PATH = DATA_DIR / "2_blast_furnace_data_second_dataset.xlsx"
ATTRIBUTE_INFO_PATH = DATA_DIR / "3_attribute_information.txt"


# Variable Metadata — Complete information for all 29 variables
VARIABLE_INFO = {
    'Fb':   {'name': 'Blast Flowrate',          'description': 'Blast flowrate',                    'unit': 'm³/min',    'category': 'flow'},
    'Ph':   {'name': 'Hot Blast Pressure',       'description': 'Hot blast pressure',                'unit': 'kgf/cm²',   'category': 'pressure'},
    'Pc':   {'name': 'Cold Blast Pressure',      'description': 'Cold blast pressure',               'unit': 'kgf/cm²',   'category': 'pressure'},
    'Tc':   {'name': 'Cold Blast Temperature',   'description': 'Cold-blast temperature',            'unit': '°C',        'category': 'temperature'},
    'Fo':   {'name': 'Oxygen Flowrate',          'description': 'Blast oxygen flowrate',             'unit': 'm³/h',      'category': 'flow'},
    'dP':   {'name': 'Total Pressure Diff',      'description': 'Total gas pressure difference',     'unit': 'kgf/cm²',   'category': 'pressure'},
    'dPu':  {'name': 'Upper Pressure Diff',      'description': 'Upper gas pressure difference',     'unit': 'kgf/cm²',   'category': 'pressure'},
    'dPl':  {'name': 'Lower Pressure Diff',      'description': 'Lower gas pressure difference',     'unit': 'kgf/cm²',   'category': 'pressure'},
    'Pt':   {'name': 'Top Gas Pressure',         'description': 'Top gas pressure',                  'unit': 'kgf/cm²',   'category': 'pressure'},
    'Th':   {'name': 'Hot Blast Temperature',    'description': 'Hot-blast temperature',             'unit': '°C',        'category': 'temperature'},
    'CO2':  {'name': 'Top Gas CO₂',              'description': 'CO2 content of top gas',            'unit': '%',         'category': 'gas_composition'},
    'H2':   {'name': 'Top Gas H₂',               'description': 'H2 content of top gas',             'unit': '%',         'category': 'gas_composition'},
    'Tt1':  {'name': 'Top Gas Temp 1',           'description': 'Top gas temperature (sensor 1)',    'unit': '°C',        'category': 'temperature'},
    'Tt2':  {'name': 'Top Gas Temp 2',           'description': 'Top gas temperature (sensor 2)',    'unit': '°C',        'category': 'temperature'},
    'Tt3':  {'name': 'Top Gas Temp 3',           'description': 'Top gas temperature (sensor 3)',    'unit': '°C',        'category': 'temperature'},
    'Tt4':  {'name': 'Top Gas Temp 4',           'description': 'Top gas temperature (sensor 4)',    'unit': '°C',        'category': 'temperature'},
    'Tp1':  {'name': 'Peripheral Temp 1',        'description': 'Peripheral gas temperature (pos 1)','unit': '°C',        'category': 'temperature'},
    'Tp2':  {'name': 'Peripheral Temp 2',        'description': 'Peripheral gas temperature (pos 2)','unit': '°C',        'category': 'temperature'},
    'Tp3':  {'name': 'Peripheral Temp 3',        'description': 'Peripheral gas temperature (pos 3)','unit': '°C',        'category': 'temperature'},
    'Tp4':  {'name': 'Peripheral Temp 4',        'description': 'Peripheral gas temperature (pos 4)','unit': '°C',        'category': 'temperature'},
    'Tp5':  {'name': 'Peripheral Temp 5',        'description': 'Peripheral gas temperature (pos 5)','unit': '°C',        'category': 'temperature'},
    'Tp6':  {'name': 'Peripheral Temp 6',        'description': 'Peripheral gas temperature (pos 6)','unit': '°C',        'category': 'temperature'},
    'Tp7':  {'name': 'Peripheral Temp 7',        'description': 'Peripheral gas temperature (pos 7)','unit': '°C',        'category': 'temperature'},
    'Tp8':  {'name': 'Peripheral Temp 8',        'description': 'Peripheral gas temperature (pos 8)','unit': '°C',        'category': 'temperature'},
    'Tp9':  {'name': 'Peripheral Temp 9',        'description': 'Peripheral gas temperature (pos 9)','unit': '°C',        'category': 'temperature'},
    'Tp10': {'name': 'Peripheral Temp 10',       'description': 'Peripheral gas temperature (pos 10)','unit': '°C',       'category': 'temperature'},
    'R':    {'name': 'Ore-to-Coke Ratio',        'description': 'Ore-to-coke ratio',                'unit': '-',         'category': 'process'},
    'Si':   {'name': 'Silicon Content',           'description': 'Si content in hot metal',           'unit': '%',         'category': 'process'},
    'dt':   {'name': 'Date & Time',              'description': 'Date and time of measurement',      'unit': '-',         'category': 'time'},
}


# Variable Groupings
FLOW_VARS = ['Fb', 'Fo']
PRESSURE_VARS = ['Ph', 'Pc', 'dP', 'dPu', 'dPl', 'Pt']
TEMPERATURE_VARS = (['Tc', 'Th'] + 
                    [f'Tt{i}' for i in range(1, 5)] + 
                    [f'Tp{i}' for i in range(1, 11)])
TOP_GAS_TEMP_VARS = ['Tt1', 'Tt2', 'Tt3', 'Tt4']
PERIPHERAL_TEMP_VARS = [f'Tp{i}' for i in range(1, 11)]
GAS_COMPOSITION_VARS = ['CO2', 'H2']
PROCESS_VARS = ['R', 'Si']

# All numeric sensor variables (excluding dt)
ALL_SENSOR_VARS = (FLOW_VARS + PRESSURE_VARS + TEMPERATURE_VARS + 
                   GAS_COMPOSITION_VARS + PROCESS_VARS)
# Remove duplicates while preserving order
ALL_SENSOR_VARS = list(dict.fromkeys(ALL_SENSOR_VARS))

# Key process variables for focused analysis / lag features
KEY_PROCESS_VARS = ['Fb', 'Ph', 'Th', 'CO2', 'H2', 'R', 'dP']


# Preprocessing Constants
OUTLIER_IQR_MULTIPLIER = 1.5
OUTLIER_ZSCORE_THRESHOLD = 3.0
MISSING_VALUE_THRESHOLD = 0.3      # 30% — columns with more missing values may be dropped
ROLLING_WINDOW_SIZES = [3, 6, 12, 24]
LAG_VALUES = [1, 2, 3, 6, 12, 24]
SMOOTHING_WINDOW = 5
INTERPOLATION_LIMIT = 3            # Max consecutive NaNs to interpolate


# Physical Constraints — Valid sensor ranges (min, max)
PHYSICAL_CONSTRAINTS = {
    # Flow variables
    'Fb':   {'min': 0,   'max': 10000},    # m³/min
    'Fo':   {'min': 0,   'max': 50000},    # m³/h
    # Pressure variables (kgf/cm²)
    'Ph':   {'min': 0,   'max': 10},
    'Pc':   {'min': 0,   'max': 10},
    'dP':   {'min': 0,   'max': 5},
    'dPu':  {'min': 0,   'max': 5},
    'dPl':  {'min': 0,   'max': 5},
    'Pt':   {'min': 0,   'max': 5},
    # Temperature variables (°C)
    'Tc':   {'min': 0,   'max': 500},
    'Th':   {'min': 500, 'max': 1500},
    'Tt1':  {'min': 0,   'max': 1000},
    'Tt2':  {'min': 0,   'max': 1000},
    'Tt3':  {'min': 0,   'max': 1000},
    'Tt4':  {'min': 0,   'max': 1000},
    'Tp1':  {'min': 0,   'max': 1000},
    'Tp2':  {'min': 0,   'max': 1000},
    'Tp3':  {'min': 0,   'max': 1000},
    'Tp4':  {'min': 0,   'max': 1000},
    'Tp5':  {'min': 0,   'max': 1000},
    'Tp6':  {'min': 0,   'max': 1000},
    'Tp7':  {'min': 0,   'max': 1000},
    'Tp8':  {'min': 0,   'max': 1000},
    'Tp9':  {'min': 0,   'max': 1000},
    'Tp10': {'min': 0,   'max': 1000},
    # Gas composition (%)
    'CO2':  {'min': 0,   'max': 100},
    'H2':   {'min': 0,   'max': 100},
    # Process variables
    'R':    {'min': 0,   'max': 10},       # ratio
    'Si':   {'min': 0,   'max': 5},        # %
}


# Visualization Settings
FIGURE_SIZE = (14, 8)
DPI = 150
FONT_SIZE = 11

COLOR_PALETTE = {
    'primary':    '#1f77b4',
    'secondary':  '#ff7f0e',
    'accent':     '#2ca02c',
    'background': '#f8f9fa',
    'text':       '#2c3e50',
    'success':    '#27ae60',
    'warning':    '#f39c12',
    'danger':     '#e74c3c',
    'info':       '#17becf',
    'categorical': [
        '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd',
        '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf',
    ],
}


# Logging Configuration
LOG_LEVEL = 'INFO'
LOG_FORMAT = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
LOG_FILE = LOG_DIR / 'blast_furnace.log'
