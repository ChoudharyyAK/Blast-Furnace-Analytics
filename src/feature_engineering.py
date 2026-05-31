"""Feature engineering module for blast furnace industrial time series data.

Provides functions to generate derived features from preprocessed sensor data,
including rolling statistics, rate-of-change indicators, lagged values,
temperature aggregates, pressure ratios, gas composition metrics, and
temporal (calendar) features.

Typical usage::

    from src.feature_engineering import run_feature_engineering
    engineered_df, report = run_feature_engineering(preprocessed_df)
"""

import pandas as pd
import numpy as np
import logging
from typing import Dict, List, Optional, Tuple

from src import config
from src.utils import timer_decorator

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _validate_columns(df: pd.DataFrame, columns: List[str]) -> List[str]:
    """Return only those column names that actually exist in *df*.

    Args:
        df: Source DataFrame.
        columns: Desired column names.

    Returns:
        Filtered list containing only columns present in *df*.
    """
    valid = [c for c in columns if c in df.columns]
    missing = set(columns) - set(valid)
    if missing:
        logger.warning(f"Columns not found in DataFrame, skipping: {missing}")
    return valid



# Rolling Statistics

@timer_decorator
def compute_rolling_statistics(
    df: pd.DataFrame,
    windows: Optional[List[int]] = None,
    columns: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Compute rolling-window statistics for selected columns.

    For every (column, window) combination the function appends:

    * ``{col}_rolling_mean_{window}``
    * ``{col}_rolling_std_{window}``

    For temperature columns (those in ``config.TEMPERATURE_VARS``) it also
    appends:

    * ``{col}_rolling_min_{window}``
    * ``{col}_rolling_max_{window}``

    Args:
        df: Input DataFrame with a ``DatetimeIndex``.
        windows: Window sizes in number of rows.  Defaults to
            ``config.ROLLING_WINDOW_SIZES`` ([3, 6, 12, 24]).
        columns: Columns to process.  Defaults to all numeric columns.

    Returns:
        A copy of *df* augmented with the new rolling-statistic columns.
    """
    if windows is None:
        windows = config.ROLLING_WINDOW_SIZES

    if columns is None:
        columns = df.select_dtypes(include=[np.number]).columns.tolist()
    else:
        columns = _validate_columns(df, columns)

    result = df.copy()
    temperature_set = set(config.TEMPERATURE_VARS)
    new_cols_count = 0

    for col in columns:
        for w in windows:
            rolling = result[col].rolling(window=w, min_periods=1)

            result[f"{col}_rolling_mean_{w}"] = rolling.mean()
            result[f"{col}_rolling_std_{w}"] = rolling.std()
            new_cols_count += 2

            # Add min/max only for temperature columns to limit column explosion
            if col in temperature_set:
                result[f"{col}_rolling_min_{w}"] = rolling.min()
                result[f"{col}_rolling_max_{w}"] = rolling.max()
                new_cols_count += 2

    logger.info(
        f"Added {new_cols_count} rolling-statistic columns "
        f"({len(columns)} vars × {len(windows)} windows)"
    )
    return result



# Rate of Change

@timer_decorator
def compute_rate_of_change(
    df: pd.DataFrame,
    columns: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Compute first-difference and percentage-change features.

    For each selected column the function appends:

    * ``{col}_diff`` – first difference (x_t − x_{t−1}).
    * ``{col}_pct_change`` – percentage change.
    * ``{col}_abs_change`` – absolute value of the first difference.

    Args:
        df: Input DataFrame with a ``DatetimeIndex``.
        columns: Columns to process.  Defaults to all numeric columns.

    Returns:
        A copy of *df* augmented with rate-of-change columns.
    """
    if columns is None:
        columns = df.select_dtypes(include=[np.number]).columns.tolist()
    else:
        columns = _validate_columns(df, columns)

    result = df.copy()

    for col in columns:
        diff = result[col].diff()
        result[f"{col}_diff"] = diff
        result[f"{col}_pct_change"] = result[col].pct_change()
        result[f"{col}_abs_change"] = diff.abs()

    logger.info(f"Added {len(columns) * 3} rate-of-change columns")
    return result



# Lag Features

@timer_decorator
def compute_lag_features(
    df: pd.DataFrame,
    lags: Optional[List[int]] = None,
    columns: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Create lagged copies of key process variables.

    By default only the variables listed in ``config.KEY_PROCESS_VARS``
    (Fb, Ph, Th, CO2, H2, R, dP) are lagged to keep the feature count
    manageable.

    Args:
        df: Input DataFrame with a ``DatetimeIndex``.
        lags: Lag values (number of rows).  Defaults to
            ``config.LAG_VALUES`` ([1, 2, 3, 6, 12, 24]).
        columns: Columns to lag.  Defaults to ``config.KEY_PROCESS_VARS``.

    Returns:
        A copy of *df* augmented with ``{col}_lag_{n}`` columns.
    """
    if lags is None:
        lags = config.LAG_VALUES

    if columns is None:
        columns = _validate_columns(df, config.KEY_PROCESS_VARS)
    else:
        columns = _validate_columns(df, columns)

    result = df.copy()
    new_cols_count = 0

    for col in columns:
        for lag in lags:
            result[f"{col}_lag_{lag}"] = result[col].shift(lag)
            new_cols_count += 1

    logger.info(
        f"Added {new_cols_count} lag features "
        f"({len(columns)} vars × {len(lags)} lags)"
    )
    return result



# Temperature Aggregates

@timer_decorator
def compute_temperature_aggregates(df: pd.DataFrame) -> pd.DataFrame:
    """Compute aggregate temperature features from sensor groups.

    New columns:

    * **Top gas temps** (Tt1–Tt4): ``Tt_mean``, ``Tt_std``, ``Tt_range``.
    * **Peripheral temps** (Tp1–Tp10): ``Tp_mean``, ``Tp_std``,
      ``Tp_range``, ``Tp_uniformity``, ``Tp_max_min_ratio``.
    * **Cross-zone**: ``temp_gradient``, ``thermal_efficiency_proxy``.

    ``Tp_uniformity`` is defined as *1 − CV* where *CV* = std / mean
    (coefficient of variation).  A value close to 1 indicates uniform
    peripheral temperatures.

    ``thermal_efficiency_proxy`` is *(Th − Tt_mean) / Th*, representing
    how much of the hot-blast energy is consumed before gas exits.

    Args:
        df: Input DataFrame containing at least some of the expected
            temperature columns.

    Returns:
        A copy of *df* augmented with the aggregate temperature columns.
    """
    result = df.copy()

    # Top gas temperatures (Tt1–Tt4) 
    tt_cols = _validate_columns(df, config.TOP_GAS_TEMP_VARS)
    if tt_cols:
        tt_data = result[tt_cols]
        result["Tt_mean"] = tt_data.mean(axis=1)
        result["Tt_std"] = tt_data.std(axis=1)
        result["Tt_range"] = tt_data.max(axis=1) - tt_data.min(axis=1)
        logger.info("Computed top-gas temperature aggregates (Tt_mean/std/range)")
    else:
        logger.warning("No top-gas temperature columns found – skipping Tt aggregates")

    # Peripheral temperatures (Tp1–Tp10) 
    tp_cols = _validate_columns(df, config.PERIPHERAL_TEMP_VARS)
    if tp_cols:
        tp_data = result[tp_cols]
        tp_mean = tp_data.mean(axis=1)
        tp_std = tp_data.std(axis=1)

        result["Tp_mean"] = tp_mean
        result["Tp_std"] = tp_std
        result["Tp_range"] = tp_data.max(axis=1) - tp_data.min(axis=1)

        # Uniformity index: 1 - coefficient of variation (avoid division by zero)
        cv = tp_std / tp_mean.replace(0, np.nan)
        result["Tp_uniformity"] = 1 - cv

        # Max / Min ratio (guard against zero min)
        tp_min = tp_data.min(axis=1).replace(0, np.nan)
        result["Tp_max_min_ratio"] = tp_data.max(axis=1) / tp_min

        logger.info("Computed peripheral temperature aggregates")
    else:
        logger.warning("No peripheral temperature columns found – skipping Tp aggregates")

    # Cross-zone features
    if "Th" in result.columns and "Tt_mean" in result.columns:
        result["temp_gradient"] = result["Th"] - result["Tt_mean"]
        th_safe = result["Th"].replace(0, np.nan)
        result["thermal_efficiency_proxy"] = (
            (result["Th"] - result["Tt_mean"]) / th_safe
        )
        logger.info("Computed cross-zone temperature features")
    else:
        logger.warning("Cannot compute cross-zone features (Th or Tt_mean missing)")

    return result


# Pressure Features
@timer_decorator
def compute_pressure_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute pressure-derived process indicators.

    New columns:

    * ``pressure_drop_ratio`` – dP / Ph  (pressure drop efficiency).
    * ``upper_lower_dp_ratio`` – dPu / dPl  (gas distribution indicator).
    * ``blast_pressure_diff`` – Ph − Pc  (pressure utilisation).
    * ``permeability_index`` – Fb / dP  (furnace permeability proxy).

    Division-by-zero is handled by replacing zero denominators with
    ``NaN`` before dividing.

    Args:
        df: Input DataFrame.

    Returns:
        A copy of *df* augmented with the pressure feature columns.
    """
    result = df.copy()
    new_features: List[str] = []

    # pressure_drop_ratio = dP / Ph
    if {"dP", "Ph"}.issubset(result.columns):
        result["pressure_drop_ratio"] = (
            result["dP"] / result["Ph"].replace(0, np.nan)
        )
        new_features.append("pressure_drop_ratio")

    # upper_lower_dp_ratio = dPu / dPl
    if {"dPu", "dPl"}.issubset(result.columns):
        result["upper_lower_dp_ratio"] = (
            result["dPu"] / result["dPl"].replace(0, np.nan)
        )
        new_features.append("upper_lower_dp_ratio")

    # blast_pressure_diff = Ph - Pc
    if {"Ph", "Pc"}.issubset(result.columns):
        result["blast_pressure_diff"] = result["Ph"] - result["Pc"]
        new_features.append("blast_pressure_diff")

    # permeability_index = Fb / dP
    if {"Fb", "dP"}.issubset(result.columns):
        result["permeability_index"] = (
            result["Fb"] / result["dP"].replace(0, np.nan)
        )
        new_features.append("permeability_index")

    logger.info(f"Added {len(new_features)} pressure features: {new_features}")
    return result



# Temporal Features

@timer_decorator
def extract_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extract calendar / time-based features from the DatetimeIndex.

    New columns:

    * ``hour`` – hour of day (0–23).
    * ``day_of_week`` – weekday number (0 = Monday).
    * ``month`` – month number (1–12).
    * ``is_weekend`` – boolean weekend flag.
    * ``shift`` – work shift: 1 (morning 06:00–13:59), 2 (afternoon
      14:00–21:59), 3 (night 22:00–05:59).
    * ``day_of_year`` – ordinal day (1–366).
    * ``week_of_year`` – ISO week number.

    Args:
        df: Input DataFrame whose index is a ``DatetimeIndex``.

    Returns:
        A copy of *df* augmented with the temporal columns.

    Raises:
        TypeError: If the DataFrame index is not a ``DatetimeIndex``.
    """
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError(
            f"Expected DatetimeIndex, got {type(df.index).__name__}. "
            "Set the datetime column as the index before calling this function."
        )

    result = df.copy()
    idx = result.index

    result["hour"] = idx.hour
    result["day_of_week"] = idx.dayofweek
    result["month"] = idx.month
    result["is_weekend"] = idx.dayofweek >= 5
    result["day_of_year"] = idx.dayofyear
    result["week_of_year"] = idx.isocalendar().week.values.astype(int)

    # Work shift: 1 = morning (06–13), 2 = afternoon (14–21), 3 = night (22–05)
    hour = idx.hour
    shift = pd.Series(3, index=result.index, dtype=int)  # default = night
    shift[(hour >= 6) & (hour < 14)] = 1   # morning
    shift[(hour >= 14) & (hour < 22)] = 2  # afternoon
    result["shift"] = shift

    logger.info("Added 8 temporal features (hour, day_of_week, month, "
                "is_weekend, shift, day_of_year, week_of_year)")
    return result



# Gas Features
@timer_decorator
def compute_gas_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute gas-composition-derived features.

    New columns:

    * ``CO2_H2_ratio`` – CO2 / H2.
    * ``gas_utilization_index`` – CO2 / (CO2 + H2), a proxy for the
      degree of indirect reduction.
    * ``total_gas_indicator`` – CO2 + H2, giving a sense of total
      top-gas reactive-species concentration.

    Args:
        df: Input DataFrame containing ``CO2`` and ``H2`` columns.

    Returns:
        A copy of *df* augmented with gas feature columns.
    """
    result = df.copy()
    new_features: List[str] = []

    if {"CO2", "H2"}.issubset(result.columns):
        h2_safe = result["H2"].replace(0, np.nan)
        result["CO2_H2_ratio"] = result["CO2"] / h2_safe
        new_features.append("CO2_H2_ratio")

        total = result["CO2"] + result["H2"]
        total_safe = total.replace(0, np.nan)
        result["gas_utilization_index"] = result["CO2"] / total_safe
        new_features.append("gas_utilization_index")

        result["total_gas_indicator"] = total
        new_features.append("total_gas_indicator")

        logger.info(f"Added {len(new_features)} gas features: {new_features}")
    else:
        logger.warning("CO2 and/or H2 columns missing – skipping gas features")

    return result


# Pipeline Orchestrator

# Mapping of feature-set name → callable
_FEATURE_SET_REGISTRY: Dict[str, callable] = {
    "temperature_aggregates": compute_temperature_aggregates,
    "pressure_features": compute_pressure_features,
    "gas_features": compute_gas_features,
    "temporal_features": extract_temporal_features,
    "rolling_statistics": compute_rolling_statistics,
    "rate_of_change": compute_rate_of_change,
    "lag_features": compute_lag_features,
}

# Default feature sets (the ones that don't explode column count)
_DEFAULT_FEATURE_SETS = [
    "temperature_aggregates",
    "pressure_features",
    "gas_features",
    "temporal_features",
    "rate_of_change",
]


@timer_decorator
def run_feature_engineering(
    df: pd.DataFrame,
    feature_sets: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, Dict]:
    """Run the complete feature engineering pipeline.

    Applies a sequence of feature-generation functions to *df*.  By
    default the computationally cheaper sets are included; the
    ``rolling_statistics`` and ``lag_features`` sets are *excluded*
    because they can create hundreds of new columns.

    Args:
        df: Preprocessed DataFrame with a ``DatetimeIndex``.
        feature_sets: Feature sets to generate.  Valid names:
            ``'temperature_aggregates'``, ``'pressure_features'``,
            ``'gas_features'``, ``'temporal_features'``,
            ``'rolling_statistics'``, ``'rate_of_change'``,
            ``'lag_features'``.
            Defaults to all *except* ``'rolling_statistics'`` and
            ``'lag_features'``.

    Returns:
        A tuple of ``(engineered_df, feature_report)`` where
        *feature_report* is a dict containing:

        * ``new_features_count`` – number of columns added.
        * ``feature_names`` – list of new column names.
        * ``feature_sets_applied`` – list of applied set names.
        * ``original_columns`` – number of columns in the input.
        * ``total_columns`` – number of columns in the output.
    """
    if feature_sets is None:
        feature_sets = list(_DEFAULT_FEATURE_SETS)

    # Validate requested feature sets
    unknown = set(feature_sets) - set(_FEATURE_SET_REGISTRY)
    if unknown:
        raise ValueError(
            f"Unknown feature sets: {unknown}. "
            f"Valid options: {list(_FEATURE_SET_REGISTRY)}"
        )

    original_columns = set(df.columns)
    result = df.copy()
    applied: List[str] = []

    for name in feature_sets:
        try:
            logger.info(f"Applying feature set: {name}")
            func = _FEATURE_SET_REGISTRY[name]
            result = func(result)
            applied.append(name)
        except Exception:
            logger.exception(f"Error in feature set '{name}' – skipping")

    new_columns = [c for c in result.columns if c not in original_columns]

    feature_report: Dict = {
        "new_features_count": len(new_columns),
        "feature_names": new_columns,
        "feature_sets_applied": applied,
        "original_columns": len(original_columns),
        "total_columns": len(result.columns),
    }

    logger.info(
        f"Feature engineering complete: {feature_report['new_features_count']} "
        f"new features added ({feature_report['original_columns']} → "
        f"{feature_report['total_columns']} columns)"
    )

    return result, feature_report
