"""Exploratory Data Analysis and Data Profiling module.

Provides comprehensive functions for understanding blast furnace sensor
data: profiling, summary statistics, missing value analysis, outlier
detection, temporal pattern analysis, correlation analysis, distribution
testing, data quality scoring, and dataset comparison.
"""

import pandas as pd
import numpy as np
from scipy import stats
import logging
import warnings

from src import config
from src.utils import timer_decorator

logger = logging.getLogger(__name__)


# Data Profiling

@timer_decorator
def generate_data_profile(df):
    """Generate a comprehensive profile of the dataset.

    Args:
        df: DataFrame (expected to have DatetimeIndex).

    Returns:
        dict with keys: shape, dtypes, memory_usage, date_range,
        duration_days, sampling_frequency, columns, numeric_columns,
        categorical_columns, head, tail.
    """
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()

    profile = {
        'shape': df.shape,
        'dtypes': df.dtypes.value_counts().to_dict(),
        'memory_usage_mb': round(df.memory_usage(deep=True).sum() / (1024 ** 2), 2),
        'columns': df.columns.tolist(),
        'numeric_columns': numeric_cols,
        'categorical_columns': cat_cols,
        'head': df.head(),
        'tail': df.tail(),
    }

    # Datetime-aware fields
    if isinstance(df.index, pd.DatetimeIndex):
        profile['date_range'] = (df.index.min(), df.index.max())
        profile['duration_days'] = (df.index.max() - df.index.min()).days
        freq = pd.infer_freq(df.index)
        profile['sampling_frequency'] = freq if freq else 'irregular / not detected'
    else:
        profile['date_range'] = None
        profile['duration_days'] = None
        profile['sampling_frequency'] = None

    logger.info(
        f"Profile: {profile['shape'][0]} rows × {profile['shape'][1]} cols  |  "
        f"{profile['memory_usage_mb']} MB  |  "
        f"{len(numeric_cols)} numeric, {len(cat_cols)} categorical"
    )
    return profile


# Summary Statistics

@timer_decorator
def compute_summary_statistics(df, numeric_only=True):
    """Compute extended descriptive statistics for each numeric column.

    Includes standard pandas describe() stats plus: range, IQR, skewness,
    kurtosis, coefficient of variation, and missing-value counts.

    Args:
        df: DataFrame.
        numeric_only: If True (default), only numeric columns are analysed.

    Returns:
        pd.DataFrame with one row per statistic and one column per variable.
    """
    num_df = df.select_dtypes(include=[np.number]) if numeric_only else df

    desc = num_df.describe().T  # transpose so columns become rows

    # Add extra statistics
    desc['range'] = desc['max'] - desc['min']
    desc['iqr'] = desc['75%'] - desc['25%']

    skew_vals = {}
    kurt_vals = {}
    cv_vals = {}
    for col in num_df.columns:
        clean = num_df[col].dropna()
        if len(clean) > 2:
            skew_vals[col] = float(stats.skew(clean, nan_policy='omit'))
            kurt_vals[col] = float(stats.kurtosis(clean, nan_policy='omit'))
        else:
            skew_vals[col] = np.nan
            kurt_vals[col] = np.nan
        if desc.loc[col, 'mean'] != 0:
            cv_vals[col] = (desc.loc[col, 'std'] / abs(desc.loc[col, 'mean'])) * 100
        else:
            cv_vals[col] = np.nan

    desc['skewness'] = pd.Series(skew_vals)
    desc['kurtosis'] = pd.Series(kurt_vals)
    desc['cv_percent'] = pd.Series(cv_vals)
    desc['missing_count'] = num_df.isnull().sum()
    desc['missing_pct'] = (num_df.isnull().sum() / len(num_df) * 100).round(2)

    logger.info(f"Summary statistics computed for {len(desc)} variables")
    return desc


# Missing Value Analysis


@timer_decorator
def analyze_missing_values(df):
    """Comprehensive missing-value analysis.

    Args:
        df: DataFrame.

    Returns:
        dict with keys: missing_counts, missing_percentages, total_missing,
        total_cells, overall_missing_pct, columns_with_missing,
        columns_without_missing, missing_patterns, consecutive_missing.
    """
    missing_counts = df.isnull().sum()
    total_cells = df.shape[0] * df.shape[1]
    total_missing = int(missing_counts.sum())

    # Consecutive missing per column
    consecutive = {}
    for col in df.columns:
        if missing_counts[col] > 0:
            is_null = df[col].isnull()
            groups = (~is_null).cumsum()
            # Length of each consecutive-null run
            runs = is_null.groupby(groups).sum()
            consecutive[col] = int(runs.max()) if len(runs) > 0 else 0
        else:
            consecutive[col] = 0

    # Missing patterns — which columns tend to be missing together
    missing_matrix = df.isnull().astype(int)
    pattern_df = missing_matrix.drop_duplicates()
    pattern_counts = missing_matrix.groupby(list(missing_matrix.columns)).size().reset_index(name='count')
    pattern_counts = pattern_counts.sort_values('count', ascending=False).head(20)

    cols_with = [c for c in df.columns if missing_counts[c] > 0]
    cols_without = [c for c in df.columns if missing_counts[c] == 0]

    result = {
        'missing_counts': missing_counts,
        'missing_percentages': (missing_counts / len(df) * 100).round(2),
        'total_missing': total_missing,
        'total_cells': total_cells,
        'overall_missing_pct': round(total_missing / total_cells * 100, 2) if total_cells > 0 else 0,
        'columns_with_missing': cols_with,
        'columns_without_missing': cols_without,
        'missing_patterns': pattern_counts,
        'consecutive_missing': consecutive,
    }

    logger.info(
        f"Missing values: {total_missing}/{total_cells} cells ({result['overall_missing_pct']}%)  |  "
        f"{len(cols_with)} columns affected"
    )
    return result


# Outlier Detection

@timer_decorator
def detect_outliers(df, method='iqr', threshold=1.5):
    """Detect outliers in numeric columns using IQR or Z-score method.

    Args:
        df: DataFrame.
        method: 'iqr' or 'zscore'.
        threshold: IQR multiplier (default 1.5) or Z-score threshold (default 3).

    Returns:
        dict with keys: outlier_counts, outlier_percentages, outlier_bounds,
        outlier_indices, total_outliers, summary (DataFrame).
    """
    num_df = df.select_dtypes(include=[np.number])
    n_rows = len(num_df)

    counts = {}
    bounds = {}
    indices = {}

    for col in num_df.columns:
        series = num_df[col].dropna()
        if len(series) == 0:
            counts[col] = 0
            bounds[col] = (np.nan, np.nan)
            indices[col] = pd.Index([])
            continue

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
            raise ValueError(f"Unknown method: {method}. Use 'iqr' or 'zscore'.")

        outlier_mask = (num_df[col] < lower) | (num_df[col] > upper)
        counts[col] = int(outlier_mask.sum())
        bounds[col] = (round(float(lower), 4), round(float(upper), 4))
        indices[col] = num_df.index[outlier_mask]

    total = sum(counts.values())
    percentages = {k: round(v / n_rows * 100, 2) if n_rows > 0 else 0 for k, v in counts.items()}

    # Build summary DataFrame
    summary_data = []
    for col in num_df.columns:
        summary_data.append({
            'variable': col,
            'outlier_count': counts[col],
            'outlier_pct': percentages[col],
            'lower_bound': bounds[col][0],
            'upper_bound': bounds[col][1],
        })
    summary_df = pd.DataFrame(summary_data).set_index('variable')

    logger.info(f"Outlier detection ({method}, threshold={threshold}): {total} total outliers across {len(num_df.columns)} variables")
    return {
        'outlier_counts': pd.Series(counts),
        'outlier_percentages': pd.Series(percentages),
        'outlier_bounds': bounds,
        'outlier_indices': indices,
        'total_outliers': total,
        'summary': summary_df,
    }



# Temporal Pattern Analysis
@timer_decorator
def analyze_temporal_patterns(df):
    """Analyse time-based patterns in the data.

    Args:
        df: DataFrame with DatetimeIndex.

    Returns:
        dict with keys: hourly_means, daily_means, monthly_means,
        time_gaps, irregular_gaps, records_per_day.
    """
    num_df = df.select_dtypes(include=[np.number])

    # Hourly, daily, monthly mean profiles
    hourly = num_df.groupby(num_df.index.hour).mean()
    hourly.index.name = 'hour'

    daily = num_df.resample('D').mean()
    monthly = num_df.resample('ME').mean()

    # Time gaps
    time_diffs = pd.Series(df.index).diff().dropna()
    expected_gap = pd.Timedelta('1h')
    irregular = time_diffs[time_diffs != expected_gap]

    # Records per day
    records_per_day = df.resample('D').size()
    records_per_day.name = 'record_count'

    logger.info(
        f"Temporal analysis: {len(irregular)} irregular gaps out of {len(time_diffs)} intervals  |  "
        f"Avg records/day: {records_per_day.mean():.1f}"
    )
    return {
        'hourly_means': hourly,
        'daily_means': daily,
        'monthly_means': monthly,
        'time_gaps': time_diffs,
        'irregular_gaps': irregular,
        'records_per_day': records_per_day,
    }


# Correlation Analysis
@timer_decorator
def compute_correlation_matrix(df, method='pearson'):
    """Compute correlation matrix with significance testing.

    Args:
        df: DataFrame.
        method: 'pearson', 'spearman', or 'kendall'.

    Returns:
        dict with keys: correlation_matrix, p_values, significant_correlations,
        top_positive, top_negative.
    """
    num_df = df.select_dtypes(include=[np.number])
    corr_matrix = num_df.corr(method=method)

    # Compute p-values pairwise
    cols = num_df.columns
    n = len(cols)
    p_values = pd.DataFrame(np.ones((n, n)), index=cols, columns=cols)

    for i in range(n):
        for j in range(i + 1, n):
            clean = num_df[[cols[i], cols[j]]].dropna()
            if len(clean) < 3:
                p_values.iloc[i, j] = 1.0
                p_values.iloc[j, i] = 1.0
                continue
            if method == 'pearson':
                _, p = stats.pearsonr(clean.iloc[:, 0], clean.iloc[:, 1])
            elif method == 'spearman':
                _, p = stats.spearmanr(clean.iloc[:, 0], clean.iloc[:, 1])
            else:
                _, p = stats.kendalltau(clean.iloc[:, 0], clean.iloc[:, 1])
            p_values.iloc[i, j] = p
            p_values.iloc[j, i] = p

    # Extract significant correlations (|r| > 0.7, p < 0.05)
    significant = []
    for i in range(n):
        for j in range(i + 1, n):
            r = corr_matrix.iloc[i, j]
            p = p_values.iloc[i, j]
            if abs(r) > 0.7 and p < 0.05:
                significant.append((cols[i], cols[j], round(r, 4), round(p, 6)))

    significant.sort(key=lambda x: abs(x[2]), reverse=True)

    # Top positive and negative
    pair_corrs = []
    for i in range(n):
        for j in range(i + 1, n):
            pair_corrs.append((cols[i], cols[j], corr_matrix.iloc[i, j]))

    pair_corrs_sorted = sorted(pair_corrs, key=lambda x: x[2], reverse=True)
    top_pos = pair_corrs_sorted[:10]
    top_neg = pair_corrs_sorted[-10:][::-1]

    logger.info(f"Correlation ({method}): {len(significant)} significant pairs (|r|>0.7, p<0.05)")
    return {
        'correlation_matrix': corr_matrix,
        'p_values': p_values,
        'significant_correlations': significant,
        'top_positive': top_pos,
        'top_negative': top_neg,
    }



# Distribution Analysis
@timer_decorator
def analyze_distributions(df):
    """Analyse distributions of all numeric variables.

    Uses D'Agostino's K-squared test for large samples (n > 5000)
    or Shapiro-Wilk for smaller samples.

    Args:
        df: DataFrame.

    Returns:
        dict with keys: normality_tests (DataFrame), skewness (Series),
        kurtosis (Series), distribution_types (dict).
    """
    num_df = df.select_dtypes(include=[np.number])

    test_results = []
    dist_types = {}

    for col in num_df.columns:
        clean = num_df[col].dropna()
        if len(clean) < 8:
            test_results.append({
                'variable': col, 'test': 'insufficient_data',
                'statistic': np.nan, 'p_value': np.nan, 'is_normal': False
            })
            dist_types[col] = 'insufficient_data'
            continue

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                if len(clean) > 5000:
                    stat_val, p_val = stats.normaltest(clean)
                    test_name = "D'Agostino K²"
                else:
                    sample = clean.sample(min(len(clean), 5000), random_state=42)
                    stat_val, p_val = stats.shapiro(sample)
                    test_name = 'Shapiro-Wilk'
            except Exception:
                stat_val, p_val = np.nan, np.nan
                test_name = 'error'

        is_normal = p_val > 0.05 if not np.isnan(p_val) else False

        test_results.append({
            'variable': col,
            'test': test_name,
            'statistic': round(float(stat_val), 4) if not np.isnan(stat_val) else np.nan,
            'p_value': round(float(p_val), 6) if not np.isnan(p_val) else np.nan,
            'is_normal': is_normal,
        })

        # Classify distribution type
        skew = float(stats.skew(clean, nan_policy='omit'))
        kurt = float(stats.kurtosis(clean, nan_policy='omit'))

        if is_normal:
            dist_types[col] = 'approximately_normal'
        elif skew > 1:
            dist_types[col] = 'right_skewed'
        elif skew < -1:
            dist_types[col] = 'left_skewed'
        elif kurt > 3:
            dist_types[col] = 'heavy_tailed'
        else:
            dist_types[col] = 'non_normal'

    normality_df = pd.DataFrame(test_results).set_index('variable')

    skewness = num_df.apply(lambda x: stats.skew(x.dropna()) if len(x.dropna()) > 2 else np.nan)
    kurtosis_vals = num_df.apply(lambda x: stats.kurtosis(x.dropna()) if len(x.dropna()) > 2 else np.nan)

    logger.info(f"Distribution analysis: {normality_df['is_normal'].sum()} of {len(normality_df)} variables are approximately normal")
    return {
        'normality_tests': normality_df,
        'skewness': skewness,
        'kurtosis': kurtosis_vals,
        'distribution_types': dist_types,
    }


# Data Quality Assessment
@timer_decorator
def check_data_quality(df):
    """Comprehensive data quality assessment with scoring.

    Evaluates completeness, validity, consistency, and uniqueness
    to produce an overall quality score (0-100).

    Args:
        df: DataFrame.

    Returns:
        dict with keys: duplicate_rows, duplicate_timestamps,
        constant_columns, near_zero_variance, infinite_values,
        negative_values, physical_violations, data_quality_score,
        issues_summary.
    """
    issues = []
    num_df = df.select_dtypes(include=[np.number])

    # Duplicates 
    dup_rows = int(df.duplicated().sum())
    if dup_rows > 0:
        issues.append(f"{dup_rows} duplicate rows found")

    dup_ts = 0
    if isinstance(df.index, pd.DatetimeIndex):
        dup_ts = int(df.index.duplicated().sum())
        if dup_ts > 0:
            issues.append(f"{dup_ts} duplicate timestamps found")

    # Constant / near-zero variance columns
    constant_cols = [col for col in num_df.columns if num_df[col].nunique() <= 1]
    if constant_cols:
        issues.append(f"Constant columns: {constant_cols}")

    nzv_cols = []
    for col in num_df.columns:
        if col not in constant_cols:
            cv = num_df[col].std() / abs(num_df[col].mean()) if num_df[col].mean() != 0 else 0
            if cv < 0.01:
                nzv_cols.append(col)
    if nzv_cols:
        issues.append(f"Near-zero variance columns: {nzv_cols}")

    # Infinite values
    inf_counts = {}
    for col in num_df.columns:
        n_inf = int(np.isinf(num_df[col]).sum())
        if n_inf > 0:
            inf_counts[col] = n_inf
    if inf_counts:
        issues.append(f"Infinite values in {len(inf_counts)} columns")

    # Negative values where physically impossible
    positive_vars = (config.FLOW_VARS + config.PRESSURE_VARS +
                     config.GAS_COMPOSITION_VARS + ['R', 'Si'])
    neg_counts = {}
    for col in positive_vars:
        if col in num_df.columns:
            n_neg = int((num_df[col] < 0).sum())
            if n_neg > 0:
                neg_counts[col] = n_neg
    if neg_counts:
        issues.append(f"Negative values in physically-positive variables: {neg_counts}")

    # Physical constraint violations 
    violations = {}
    for col, bounds in config.PHYSICAL_CONSTRAINTS.items():
        if col in num_df.columns:
            lo, hi = bounds['min'], bounds['max']
            n_viol = int(((num_df[col] < lo) | (num_df[col] > hi)).sum())
            if n_viol > 0:
                violations[col] = n_viol
    if violations:
        total_v = sum(violations.values())
        issues.append(f"Physical constraint violations in {len(violations)} columns ({total_v} total)")

    # Quality Score (0-100) 
    n_cells = df.shape[0] * df.shape[1]
    n_missing = int(df.isnull().sum().sum())
    completeness = (1 - n_missing / n_cells) * 100 if n_cells > 0 else 100

    total_violations = sum(violations.values()) if violations else 0
    n_numeric_cells = num_df.shape[0] * num_df.shape[1]
    validity = (1 - total_violations / n_numeric_cells) * 100 if n_numeric_cells > 0 else 100

    consistency = 100.0
    if dup_rows > 0:
        consistency -= min(20, dup_rows / len(df) * 100)
    if dup_ts > 0:
        consistency -= min(20, dup_ts / len(df) * 100)
    if constant_cols:
        consistency -= min(10, len(constant_cols) * 2)
    consistency = max(0, consistency)

    score = round(0.4 * completeness + 0.35 * validity + 0.25 * consistency, 1)

    logger.info(f"Data quality score: {score}/100  |  {len(issues)} issues found")
    return {
        'duplicate_rows': dup_rows,
        'duplicate_timestamps': dup_ts,
        'constant_columns': constant_cols,
        'near_zero_variance': nzv_cols,
        'infinite_values': inf_counts,
        'negative_values': neg_counts,
        'physical_violations': violations,
        'data_quality_score': score,
        'completeness_score': round(completeness, 1),
        'validity_score': round(validity, 1),
        'consistency_score': round(consistency, 1),
        'issues_summary': issues,
    }


# Dataset Comparison
@timer_decorator
def compare_datasets(df1, df2, name1='Dataset 1', name2='Dataset 2'):
    """Statistical comparison between two blast-furnace datasets.

    Args:
        df1, df2: DataFrames to compare.
        name1, name2: Labels for reporting.

    Returns:
        dict with keys: shape_comparison, date_range_comparison,
        stats_comparison, distribution_tests, common_columns, unique_columns.
    """
    cols1 = set(df1.columns)
    cols2 = set(df2.columns)
    common = sorted(cols1 & cols2)
    unique = {name1: sorted(cols1 - cols2), name2: sorted(cols2 - cols1)}

    # Shape comparison
    shapes = {name1: df1.shape, name2: df2.shape}

    # Date range
    date_ranges = {}
    for name, df in [(name1, df1), (name2, df2)]:
        if isinstance(df.index, pd.DatetimeIndex):
            date_ranges[name] = (str(df.index.min()), str(df.index.max()))
        else:
            date_ranges[name] = None

    # Numeric common columns statistics comparison
    num_common = [c for c in common if pd.api.types.is_numeric_dtype(df1[c])
                  and pd.api.types.is_numeric_dtype(df2[c])]

    stats_rows = []
    for col in num_common:
        stats_rows.append({
            'variable': col,
            f'{name1}_mean': round(df1[col].mean(), 4),
            f'{name2}_mean': round(df2[col].mean(), 4),
            f'{name1}_std': round(df1[col].std(), 4),
            f'{name2}_std': round(df2[col].std(), 4),
            'mean_diff_pct': round(abs(df1[col].mean() - df2[col].mean()) /
                                    max(abs(df1[col].mean()), 1e-10) * 100, 2),
        })
    stats_df = pd.DataFrame(stats_rows).set_index('variable') if stats_rows else pd.DataFrame()

    # KS test for distributional similarity
    ks_results = {}
    for col in num_common:
        clean1 = df1[col].dropna()
        clean2 = df2[col].dropna()
        if len(clean1) > 1 and len(clean2) > 1:
            stat_val, p_val = stats.ks_2samp(clean1, clean2)
            ks_results[col] = {
                'ks_statistic': round(stat_val, 4),
                'p_value': round(p_val, 6),
                'same_distribution': p_val > 0.05,
            }

    logger.info(
        f"Dataset comparison: {name1} {shapes[name1]} vs {name2} {shapes[name2]}  |  "
        f"{len(common)} common columns, {len(unique[name1])}+{len(unique[name2])} unique"
    )
    return {
        'shape_comparison': shapes,
        'date_range_comparison': date_ranges,
        'stats_comparison': stats_df,
        'distribution_tests': ks_results,
        'common_columns': common,
        'unique_columns': unique,
    }
