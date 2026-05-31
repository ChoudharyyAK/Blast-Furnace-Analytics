"""Data preprocessing pipeline for Blast Furnace sensor data.

Provides functions for handling missing values, removing duplicates,
treating outliers, normalising data, smoothing noisy signals,
resampling time-series, validating physical constraints, and running
a configurable end-to-end preprocessing pipeline.
"""

import pandas as pd
import numpy as np
from scipy import stats
from sklearn.preprocessing import MinMaxScaler, StandardScaler, RobustScaler
import logging

from src import config
from src.utils import timer_decorator

logger = logging.getLogger(__name__)


# Missing Values
@timer_decorator
def handle_missing_values(df, strategy='interpolate', **kwargs):
    """Handle missing values using the specified strategy.

    Args:
        df: Input DataFrame.
        strategy: One of 'interpolate' (linear, best for time-series),
                  'ffill', 'bfill', 'mean', 'median', 'drop'.
        **kwargs: Extra args passed to the underlying pandas method
                  (e.g., ``limit`` for ffill/bfill).

    Returns:
        tuple: (cleaned_df, report_dict)
    """
    result = df.copy()
    before_missing = int(result.isnull().sum().sum())

    numeric_cols = result.select_dtypes(include=[np.number]).columns

    if strategy == 'interpolate':
        limit = kwargs.get('limit', config.INTERPOLATION_LIMIT)
        result[numeric_cols] = result[numeric_cols].interpolate(
            method='linear', limit=limit, limit_direction='both'
        )
        # Fill any remaining edge NaNs with ffill then bfill
        result[numeric_cols] = result[numeric_cols].ffill().bfill()

    elif strategy == 'ffill':
        limit = kwargs.get('limit', None)
        result[numeric_cols] = result[numeric_cols].ffill(limit=limit)

    elif strategy == 'bfill':
        limit = kwargs.get('limit', None)
        result[numeric_cols] = result[numeric_cols].bfill(limit=limit)

    elif strategy == 'mean':
        for col in numeric_cols:
            result[col] = result[col].fillna(result[col].mean())

    elif strategy == 'median':
        for col in numeric_cols:
            result[col] = result[col].fillna(result[col].median())

    elif strategy == 'drop':
        result = result.dropna(subset=numeric_cols)

    else:
        raise ValueError(
            f"Unknown strategy '{strategy}'. "
            "Use 'interpolate', 'ffill', 'bfill', 'mean', 'median', or 'drop'."
        )

    after_missing = int(result.isnull().sum().sum())
    filled = before_missing - after_missing

    report = {
        'strategy': strategy,
        'before_missing': before_missing,
        'after_missing': after_missing,
        'filled_count': filled,
        'rows_before': len(df),
        'rows_after': len(result),
    }

    logger.info(f"Missing values handled ({strategy}): {before_missing} → {after_missing}  ({filled} filled)")
    return result, report



# Duplicate Removal
@timer_decorator
def remove_duplicates(df, subset=None, keep='first'):
    """Remove duplicate rows from the DataFrame.

    Args:
        df: Input DataFrame.
        subset: Columns to consider for identifying duplicates (None = all).
        keep: Which duplicate to keep: 'first', 'last', or False (drop all).

    Returns:
        tuple: (cleaned_df, report_dict)
    """
    rows_before = len(df)
    n_dups = int(df.duplicated(subset=subset, keep=keep).sum())

    result = df[~df.duplicated(subset=subset, keep=keep)].copy()

    # Also check for duplicate index (timestamps)
    dup_idx = 0
    if isinstance(result.index, pd.DatetimeIndex):
        dup_idx = int(result.index.duplicated(keep=keep).sum())
        if dup_idx > 0:
            result = result[~result.index.duplicated(keep=keep)]

    report = {
        'duplicates_found': n_dups,
        'duplicate_timestamps': dup_idx,
        'duplicates_removed': n_dups + dup_idx,
        'rows_before': rows_before,
        'rows_after': len(result),
    }

    logger.info(f"Duplicates removed: {n_dups} row duplicates + {dup_idx} timestamp duplicates")
    return result, report



# Outlier Handling
@timer_decorator
def handle_outliers(df, method='iqr', action='cap', threshold=1.5, columns=None):
    """Detect and handle outliers in numeric columns.

    Args:
        df: Input DataFrame.
        method: Detection method — 'iqr' or 'zscore'.
        action: Treatment action:
            'cap'            – Winsorise (clip to bounds). Recommended.
            'remove'         – Drop outlier rows entirely.
            'replace_mean'   – Replace outliers with column mean.
            'replace_median' – Replace outliers with column median.
            'flag'           – Add boolean flag columns only; keep original values.
        threshold: IQR multiplier or Z-score threshold.
        columns: List of columns to process. None = all numeric.

    Returns:
        tuple: (processed_df, report_dict)
    """
    result = df.copy()
    num_df = result.select_dtypes(include=[np.number])
    cols = columns if columns else num_df.columns.tolist()

    outliers_per_col = {}
    bounds_dict = {}
    total_treated = 0
    rows_to_drop = set()

    for col in cols:
        if col not in result.columns:
            continue

        series = result[col].dropna()
        if len(series) < 4:
            continue

        # Compute bounds
        if method == 'iqr':
            q1 = series.quantile(0.25)
            q3 = series.quantile(0.75)
            iqr = q3 - q1
            lower = q1 - threshold * iqr
            upper = q3 + threshold * iqr
        elif method == 'zscore':
            mean = series.mean()
            std = series.std()
            lower = mean - threshold * std
            upper = mean + threshold * std
        else:
            raise ValueError(f"Unknown method '{method}'. Use 'iqr' or 'zscore'.")

        outlier_mask = (result[col] < lower) | (result[col] > upper)
        n_outliers = int(outlier_mask.sum())
        outliers_per_col[col] = n_outliers
        bounds_dict[col] = {'lower': round(float(lower), 4), 'upper': round(float(upper), 4)}

        if n_outliers == 0:
            continue

        total_treated += n_outliers

        if action == 'cap':
            result[col] = result[col].clip(lower=lower, upper=upper)
        elif action == 'remove':
            rows_to_drop.update(result.index[outlier_mask].tolist())
        elif action == 'replace_mean':
            col_mean = result[col].mean()
            result.loc[outlier_mask, col] = col_mean
        elif action == 'replace_median':
            col_median = result[col].median()
            result.loc[outlier_mask, col] = col_median
        elif action == 'flag':
            result[f'{col}_outlier'] = outlier_mask.astype(int)
        else:
            raise ValueError(
                f"Unknown action '{action}'. "
                "Use 'cap', 'remove', 'replace_mean', 'replace_median', or 'flag'."
            )

    # Handle row removal for 'remove' action
    if action == 'remove' and rows_to_drop:
        result = result.drop(index=list(rows_to_drop))

    report = {
        'method': method,
        'action': action,
        'threshold': threshold,
        'columns_processed': len(cols),
        'outliers_per_column': outliers_per_col,
        'total_outliers_treated': total_treated,
        'bounds': bounds_dict,
        'rows_before': len(df),
        'rows_after': len(result),
    }

    logger.info(f"Outlier treatment ({method}/{action}, t={threshold}): {total_treated} outliers treated across {len(cols)} columns")
    return result, report



# Normalisation / Scaling

@timer_decorator
def normalize_data(df, method='minmax', columns=None):
    """Normalise/scale numeric columns.

    Args:
        df: Input DataFrame.
        method: 'minmax' (0-1), 'zscore' (standard), 'robust' (IQR-based).
        columns: Columns to normalise. None = all numeric.

    Returns:
        tuple: (normalised_df, scaler_object, columns_normalised)
    """
    result = df.copy()
    num_cols = columns if columns else result.select_dtypes(include=[np.number]).columns.tolist()

    scalers = {'minmax': MinMaxScaler, 'zscore': StandardScaler, 'robust': RobustScaler}
    if method not in scalers:
        raise ValueError(f"Unknown method '{method}'. Use 'minmax', 'zscore', or 'robust'.")

    scaler = scalers[method]()

    # Fit-transform only on non-NaN rows
    valid_mask = result[num_cols].notna().all(axis=1)
    if valid_mask.sum() > 0:
        result.loc[valid_mask, num_cols] = scaler.fit_transform(result.loc[valid_mask, num_cols])

    logger.info(f"Normalisation ({method}): {len(num_cols)} columns scaled")
    return result, scaler, num_cols



# Smoothing

@timer_decorator
def smooth_data(df, window=5, method='rolling_mean', columns=None):
    """Smooth noisy sensor data using rolling or exponential methods.

    Args:
        df: Input DataFrame.
        window: Window size for rolling operations.
        method: 'rolling_mean', 'rolling_median', or 'ewm'.
        columns: Columns to smooth. None = all numeric.

    Returns:
        tuple: (smoothed_df, report_dict)
    """
    result = df.copy()
    num_cols = columns if columns else result.select_dtypes(include=[np.number]).columns.tolist()

    for col in num_cols:
        if col not in result.columns:
            continue

        if method == 'rolling_mean':
            result[col] = result[col].rolling(window=window, center=True, min_periods=1).mean()
        elif method == 'rolling_median':
            result[col] = result[col].rolling(window=window, center=True, min_periods=1).median()
        elif method == 'ewm':
            result[col] = result[col].ewm(span=window, min_periods=1).mean()
        else:
            raise ValueError(f"Unknown method '{method}'. Use 'rolling_mean', 'rolling_median', or 'ewm'.")

    report = {
        'method': method,
        'window': window,
        'columns_smoothed': len(num_cols),
    }

    logger.info(f"Smoothing ({method}, window={window}): {len(num_cols)} columns smoothed")
    return result, report



# Resampling

@timer_decorator
def resample_data(df, freq='1h', agg_func='mean'):
    """Resample time-series data to a different frequency.

    Args:
        df: Input DataFrame with DatetimeIndex.
        freq: Target frequency string (e.g., '1h', '30min', '1D').
        agg_func: Aggregation function — 'mean', 'median', 'sum', 'first', 'last'.

    Returns:
        tuple: (resampled_df, report_dict)
    """
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("DataFrame must have a DatetimeIndex for resampling.")

    rows_before = len(df)

    # Separate numeric and non-numeric columns
    num_cols = df.select_dtypes(include=[np.number]).columns
    non_num_cols = df.select_dtypes(exclude=[np.number]).columns

    # Resample numeric
    agg_map = {'mean': 'mean', 'median': 'median', 'sum': 'sum', 'first': 'first', 'last': 'last'}
    if agg_func not in agg_map:
        raise ValueError(f"Unknown agg_func '{agg_func}'.")

    result = df[num_cols].resample(freq).agg(agg_map[agg_func])

    # For non-numeric, take the first value
    if len(non_num_cols) > 0:
        non_num_resampled = df[non_num_cols].resample(freq).first()
        result = pd.concat([result, non_num_resampled], axis=1)

    report = {
        'original_freq': pd.infer_freq(df.index) or 'unknown',
        'target_freq': freq,
        'agg_func': agg_func,
        'rows_before': rows_before,
        'rows_after': len(result),
    }

    logger.info(f"Resampled to {freq} ({agg_func}): {rows_before} → {len(result)} rows")
    return result, report



# Physical Constraint Validation

@timer_decorator
def validate_physical_constraints(df, constraints=None):
    """Validate and fix values that violate physical constraints.

    Values outside the valid range are clipped to the boundary.

    Args:
        df: Input DataFrame.
        constraints: Dict of {column: {'min': val, 'max': val}}.
                     Defaults to config.PHYSICAL_CONSTRAINTS.

    Returns:
        tuple: (validated_df, report_dict)
    """
    result = df.copy()
    if constraints is None:
        constraints = config.PHYSICAL_CONSTRAINTS

    violations_per_col = {}
    total_violations = 0
    details = []

    for col, bounds in constraints.items():
        if col not in result.columns:
            continue

        lo, hi = bounds['min'], bounds['max']
        below = (result[col] < lo).sum()
        above = (result[col] > hi).sum()
        n_viol = int(below + above)

        if n_viol > 0:
            violations_per_col[col] = n_viol
            total_violations += n_viol
            details.append(f"{col}: {n_viol} violations (below {lo}: {int(below)}, above {hi}: {int(above)})")
            result[col] = result[col].clip(lower=lo, upper=hi)

    report = {
        'violations_per_column': violations_per_col,
        'total_violations': total_violations,
        'action_taken': 'clipped_to_bounds',
        'details': details,
        'columns_checked': len(constraints),
    }

    logger.info(f"Physical validation: {total_violations} violations clipped across {len(violations_per_col)} columns")
    return result, report



# End-to-End Pipeline

@timer_decorator
def run_preprocessing_pipeline(df, steps=None):
    """Run the complete preprocessing pipeline.

    Default steps (in order):
        1. remove_duplicates
        2. validate_physical_constraints
        3. handle_missing_values   (linear interpolation)
        4. handle_outliers         (IQR capping)

    Args:
        df: Raw input DataFrame.
        steps: List of step names to run, or None for all defaults.

    Returns:
        tuple: (processed_df, pipeline_report)
    """
    default_steps = [
        'remove_duplicates',
        'validate_physical_constraints',
        'handle_missing_values',
        'handle_outliers',
    ]
    steps_to_run = steps if steps else default_steps

    pipeline_report = {
        'steps_executed': [],
        'step_reports': {},
    }

    processed = df.copy()
    logger.info(f"Starting preprocessing pipeline with steps: {steps_to_run}")

    for step_name in steps_to_run:
        logger.info(f"Pipeline step: {step_name}")

        if step_name == 'remove_duplicates':
            processed, report = remove_duplicates(processed)

        elif step_name == 'validate_physical_constraints':
            processed, report = validate_physical_constraints(processed)

        elif step_name == 'handle_missing_values':
            processed, report = handle_missing_values(processed, strategy='interpolate')

        elif step_name == 'handle_outliers':
            processed, report = handle_outliers(
                processed, method='iqr', action='cap',
                threshold=config.OUTLIER_IQR_MULTIPLIER
            )

        elif step_name == 'smooth_data':
            processed, report = smooth_data(
                processed, window=config.SMOOTHING_WINDOW
            )

        elif step_name == 'normalize_data':
            processed, _, _ = normalize_data(processed, method='minmax')
            report = {'method': 'minmax'}

        else:
            logger.warning(f"Unknown pipeline step: {step_name} — skipping")
            continue

        pipeline_report['steps_executed'].append(step_name)
        pipeline_report['step_reports'][step_name] = report

    pipeline_report['initial_shape'] = df.shape
    pipeline_report['final_shape'] = processed.shape
    pipeline_report['initial_missing'] = int(df.isnull().sum().sum())
    pipeline_report['final_missing'] = int(processed.isnull().sum().sum())

    logger.info(
        f"Pipeline complete: {df.shape} → {processed.shape}  |  "
        f"Missing: {pipeline_report['initial_missing']} → {pipeline_report['final_missing']}"
    )
    return processed, pipeline_report


def get_preprocessing_summary(pipeline_report):
    """Generate a human-readable summary of preprocessing results.

    Args:
        pipeline_report: Report dict from ``run_preprocessing_pipeline``.

    Returns:
        str: Formatted text summary.
    """
    lines = [
        "=" * 70,
        "  PREPROCESSING PIPELINE SUMMARY",
        "=" * 70,
        f"  Steps executed: {', '.join(pipeline_report.get('steps_executed', []))}",
        f"  Shape:   {pipeline_report.get('initial_shape')} → {pipeline_report.get('final_shape')}",
        f"  Missing: {pipeline_report.get('initial_missing')} → {pipeline_report.get('final_missing')}",
        "-" * 70,
    ]

    for step_name, report in pipeline_report.get('step_reports', {}).items():
        lines.append(f"\n  [{step_name}]")
        for key, value in report.items():
            if isinstance(value, dict) and len(value) > 5:
                lines.append(f"    {key}: ({len(value)} items)")
            elif isinstance(value, list) and len(value) > 5:
                lines.append(f"    {key}: ({len(value)} items)")
            else:
                lines.append(f"    {key}: {value}")

    lines.append("\n" + "=" * 70)
    return "\n".join(lines)
