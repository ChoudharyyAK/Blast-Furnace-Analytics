"""Data loading module for the Blast Furnace project.

Handles reading Excel datasets, parsing datetime columns, merging Si
measurements from irregular intervals, combining multiple datasets,
and validating loaded data against the expected schema.
"""

import pandas as pd
import numpy as np
import logging
from pathlib import Path

from src import config
from src.utils import timer_decorator, validate_dataframe, dataframe_memory_usage

logger = logging.getLogger(__name__)


# Core Loading Functions

@timer_decorator
def load_dataset(file_path, sheet_name='data'):
    """Load a specific sheet from a blast-furnace Excel file.

    Args:
        file_path: Path to the .xlsx file.
        sheet_name: Sheet to load — 'data', 'symbol', or 'si'.

    Returns:
        pd.DataFrame with DatetimeIndex (for 'data' and 'si' sheets)
        or plain DataFrame (for 'symbol' sheet).

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the sheet is not found in the file.
    """
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {file_path}")

    logger.info(f"Loading sheet '{sheet_name}' from {file_path.name}")

    try:
        df = pd.read_excel(file_path, sheet_name=sheet_name, engine='openpyxl')
    except ValueError as e:
        raise ValueError(f"Sheet '{sheet_name}' not found in {file_path.name}: {e}")

    # Parse datetime and set as index for data / si sheets
    if sheet_name in ('data', 'si') and 'dt' in df.columns:
        df['dt'] = pd.to_datetime(df['dt'], errors='coerce')
        df.set_index('dt', inplace=True)
        df.sort_index(inplace=True)
        logger.info(f"  Date range: {df.index.min()} → {df.index.max()}")

    # Ensure numeric columns are actually numeric (except known text cols)
    text_cols = {'State of blast furnace'}
    if sheet_name in ('data', 'si'):
        for col in df.columns:
            if col not in text_cols:
                df[col] = pd.to_numeric(df[col], errors='coerce')

    logger.info(f"  Shape: {df.shape}  |  Memory: {dataframe_memory_usage(df)}")
    return df


@timer_decorator
def load_all_sheets(file_path):
    """Load all sheets (data, symbol, si) from a dataset file.

    Args:
        file_path: Path to the .xlsx file.

    Returns:
        dict: {'data': DataFrame, 'symbol': DataFrame, 'si': DataFrame}
    """
    file_path = Path(file_path)
    logger.info(f"Loading all sheets from {file_path.name}")

    result = {}
    # Actual sheet names in the blast-furnace Excel files
    sheet_map = {'data': 'data', 'symbol': 'symbols', 'si': 'Si'}
    for key, sheet in sheet_map.items():
        try:
            result[key] = load_dataset(file_path, sheet_name=sheet)
        except ValueError:
            logger.warning(f"Sheet '{sheet}' not found in {file_path.name}")
            result[key] = pd.DataFrame()

    return result


def load_dataset_1():
    """Load the first (large) blast furnace dataset.

    Returns:
        dict with keys 'data', 'symbol', 'si' mapping to DataFrames.
    """
    return load_all_sheets(config.DATASET_1_PATH)


def load_dataset_2():
    """Load the second (small) blast furnace dataset with state labels.

    Returns:
        dict with keys 'data', 'symbol', 'si' mapping to DataFrames.
    """
    return load_all_sheets(config.DATASET_2_PATH)


def load_attribute_info():
    """Load and parse the attribute information text file.

    Returns:
        dict mapping variable symbol → description string.
        Example: {'Fb': 'Blast flowrate, m3/min', ...}
    """
    path = config.ATTRIBUTE_INFO_PATH
    attr_dict = {}

    try:
        # with open(path, 'r', encoding='utf-8') as f:
        with open(path, 'r', encoding='latin-1') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split('\t', maxsplit=1)
                if len(parts) == 2:
                    symbol, description = parts
                    attr_dict[symbol.strip()] = description.strip()
    except FileNotFoundError:
        logger.warning(f"Attribute info file not found: {path}")
    except Exception as e:
        logger.error(f"Error reading attribute info: {e}")

    logger.info(f"Loaded {len(attr_dict)} attribute descriptions")
    return attr_dict

# Merging & Combining

@timer_decorator
def merge_si_data(data_df, si_df):
    """Merge Si measurements with the main hourly data.

    Si is measured at irregular intervals (every 1-3 hours). We use
    ``pd.merge_asof`` to assign each hourly row the nearest Si reading
    within a ±1-hour tolerance window.

    Args:
        data_df: Main data (DatetimeIndex, hourly).
        si_df: Si measurements (DatetimeIndex, irregular).

    Returns:
        pd.DataFrame: Main data with 'Si' column added/updated.
    """
    # Handle empty Si DataFrame
    if si_df is None or si_df.empty:
        logger.warning("Si DataFrame is empty — returning data without Si")
        result = data_df.copy()
        if 'Si' not in result.columns:
            result['Si'] = np.nan
        return result

    # Work with copies to avoid mutating originals
    main = data_df.copy()
    si = si_df.copy()

    # Ensure we have proper datetime columns for merge_asof
    if 'dt' not in main.columns:
        main = main.reset_index()
    if 'dt' not in si.columns:
        si = si.reset_index()

    main['dt'] = pd.to_datetime(main['dt'])
    si['dt'] = pd.to_datetime(si['dt'])

    main.sort_values('dt', inplace=True)
    si.sort_values('dt', inplace=True)

    # Drop any existing Si column in main to avoid duplicates
    if 'Si' in main.columns:
        main.drop(columns=['Si'], inplace=True)

    # Keep only Si (and optionally State) from the si sheet
    si_cols = ['dt', 'Si']
    if 'State of blast furnace' in si.columns:
        si_cols.append('State of blast furnace')
    si_merge = si[si_cols].dropna(subset=['Si'])

    # Merge using nearest match within 1-hour tolerance
    merged = pd.merge_asof(
        main, si_merge,
        on='dt',
        tolerance=pd.Timedelta('1h'),
        direction='nearest',
        suffixes=('', '_si')
    )

    # Restore DatetimeIndex
    merged.set_index('dt', inplace=True)

    # Handle duplicate State column if both sides had it
    if 'State of blast furnace_si' in merged.columns:
        if 'State of blast furnace' not in merged.columns:
            merged.rename(columns={'State of blast furnace_si': 'State of blast furnace'}, inplace=True)
        else:
            # Fill main's NaN with si's values
            merged['State of blast furnace'] = merged['State of blast furnace'].fillna(
                merged['State of blast furnace_si']
            )
            merged.drop(columns=['State of blast furnace_si'], inplace=True)

    logger.info(f"Merged Si data: {merged['Si'].notna().sum()} of {len(merged)} rows have Si values")
    return merged


@timer_decorator
def combine_datasets(df1, df2, source_labels=('Dataset_1', 'Dataset_2')):
    """Combine two blast-furnace datasets with a source indicator column.

    Handles the structural difference that Dataset 2 may have a
    'State of blast furnace' column that Dataset 1 lacks.

    Args:
        df1: First dataset DataFrame (DatetimeIndex).
        df2: Second dataset DataFrame (DatetimeIndex).
        source_labels: Tuple of (label_for_df1, label_for_df2).

    Returns:
        pd.DataFrame: Combined dataset sorted by datetime, with 'source' column.
    """
    d1 = df1.copy()
    d2 = df2.copy()

    d1['source'] = source_labels[0]
    d2['source'] = source_labels[1]

    # Add missing columns to each so concat works cleanly
    if 'State of blast furnace' in d2.columns and 'State of blast furnace' not in d1.columns:
        d1['State of blast furnace'] = np.nan
    if 'State of blast furnace' in d1.columns and 'State of blast furnace' not in d2.columns:
        d2['State of blast furnace'] = np.nan

    combined = pd.concat([d1, d2], axis=0)
    combined.sort_index(inplace=True)

    logger.info(
        f"Combined datasets: {len(d1)} + {len(d2)} = {len(combined)} rows  |  "
        f"Date range: {combined.index.min()} → {combined.index.max()}"
    )
    return combined

# Data Summaries & Validation
def get_data_summary(df):
    """Generate a quick summary of a loaded dataset.

    Args:
        df: DataFrame (typically with DatetimeIndex).

    Returns:
        dict with keys: 'shape', 'columns', 'dtypes', 'date_range',
        'memory_usage', 'missing_count', 'missing_percentage',
        'numeric_columns', 'non_numeric_columns'.
    """
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    non_numeric = df.select_dtypes(exclude=[np.number]).columns.tolist()

    date_range = None
    if isinstance(df.index, pd.DatetimeIndex):
        date_range = (str(df.index.min()), str(df.index.max()))

    missing = df.isnull().sum()

    return {
        'shape': df.shape,
        'columns': df.columns.tolist(),
        'dtypes': df.dtypes.value_counts().to_dict(),
        'date_range': date_range,
        'memory_usage': dataframe_memory_usage(df),
        'missing_count': missing.to_dict(),
        'missing_percentage': (missing / len(df) * 100).round(2).to_dict(),
        'numeric_columns': numeric_cols,
        'non_numeric_columns': non_numeric,
    }


def validate_loaded_data(df, dataset_name='dataset'):
    """Validate loaded data against the expected blast-furnace schema.

    Checks:
        - Expected sensor columns are present.
        - Index is DatetimeIndex.
        - Numeric columns are actually numeric.
        - No completely empty columns.

    Args:
        df: Loaded DataFrame.
        dataset_name: Name for logging.

    Returns:
        tuple: (is_valid: bool, issues: list[str])
    """
    issues = []

    # Check DataFrame basics
    is_valid, basic_issues = validate_dataframe(df)
    issues.extend(basic_issues)
    if not is_valid:
        return False, issues

    # Check DatetimeIndex
    if not isinstance(df.index, pd.DatetimeIndex):
        issues.append("Index is not DatetimeIndex (expected 'dt' as datetime index)")

    # Check expected columns
    expected_numeric = [v for v in config.ALL_SENSOR_VARS if v != 'Si']  # Si may or may not be present
    available_cols = set(df.columns.tolist())
    missing_cols = [c for c in expected_numeric if c not in available_cols]
    if missing_cols:
        issues.append(f"Missing expected columns: {missing_cols}")

    # Check that numeric columns are indeed numeric
    for col in df.select_dtypes(include=[np.number]).columns:
        pass  # Already numeric — good

    non_numeric_sensor = []
    for col in available_cols:
        if col in config.ALL_SENSOR_VARS and not pd.api.types.is_numeric_dtype(df[col]):
            non_numeric_sensor.append(col)
    if non_numeric_sensor:
        issues.append(f"Columns expected numeric but aren't: {non_numeric_sensor}")

    # Check for completely empty columns
    empty_cols = [col for col in df.columns if df[col].isna().all()]
    if empty_cols:
        issues.append(f"Completely empty columns: {empty_cols}")

    is_valid = len(issues) == 0
    status = "PASSED" if is_valid else f"FAILED ({len(issues)} issues)"
    logger.info(f"Validation for '{dataset_name}': {status}")
    for issue in issues:
        logger.warning(f"  ⚠ {issue}")

    return is_valid, issues
