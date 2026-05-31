import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend — must be set before pyplot import
import matplotlib.pyplot as plt  # noqa: E402
import seaborn as sns  # noqa: E402
import plotly.express as px  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
from plotly.subplots import make_subplots  # noqa: E402
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

from src import config
from src.utils import get_variable_display_name, get_variable_unit

logger = logging.getLogger(__name__)


# Global style
sns.set_theme(style="whitegrid", palette="husl")
plt.rcParams.update(
    {
        "figure.figsize": config.FIGURE_SIZE,
        "figure.dpi": config.DPI,
        "font.size": config.FONT_SIZE,
        "axes.titlesize": 14,
        "axes.labelsize": 12,
    }
)


# Helpers

def _label(var: str) -> str:
    """Build a y-axis label like 'Hot Blast Temperature (°C)'."""
    unit = get_variable_unit(var)
    name = get_variable_display_name(var)
    return f"{name} ({unit})" if unit else name


def save_plot(
    fig: plt.Figure,
    filename: str,
    dpi: Optional[int] = None,
) -> Path:
    """Save a matplotlib figure to the plots directory.

    Args:
        fig: Matplotlib figure to save.
        filename: File name (e.g. ``'correlation_heatmap.png'``).
        dpi: Dots per inch.  Defaults to ``config.DPI``.

    Returns:
        Absolute ``Path`` to the saved image.
    """
    save_path = config.PLOTS_DIR / filename
    fig.savefig(save_path, dpi=dpi or config.DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    logger.info(f"Plot saved: {save_path}")
    return save_path



# Time Series

def plot_time_series(
    df: pd.DataFrame,
    variables: List[str],
    title: str = "Time Series Plot",
    save: bool = True,
) -> Optional[Path]:
    """Plot time series for selected variables in a multi-panel figure.

    Each variable is drawn on its own subplot so that different y-scales
    do not distort the view.  At most 4 variables are shown per figure;
    if more are requested they are split across multiple figures.

    Args:
        df: DataFrame with ``DatetimeIndex``.
        variables: Column names to plot.
        title: Super-title for the figure.
        save: If ``True``, persist the figure to disk.

    Returns:
        Path to the saved plot (or ``None`` if *save* is ``False``).
    """
    variables = [v for v in variables if v in df.columns]
    if not variables:
        logger.warning("No valid variables to plot")
        return None

    max_per_fig = 4
    saved_paths: List[Path] = []

    for chunk_idx in range(0, len(variables), max_per_fig):
        chunk = variables[chunk_idx : chunk_idx + max_per_fig]
        n = len(chunk)
        fig, axes = plt.subplots(n, 1, figsize=(config.FIGURE_SIZE[0], 3.5 * n), sharex=True)
        if n == 1:
            axes = [axes]

        colors = config.COLOR_PALETTE["categorical"]

        for i, var in enumerate(chunk):
            ax = axes[i]
            ax.plot(df.index, df[var], color=colors[i % len(colors)], linewidth=0.8, alpha=0.9)
            ax.set_ylabel(_label(var))
            ax.set_title(get_variable_display_name(var), fontsize=12, fontweight="bold")
            ax.grid(True, alpha=0.3)

        axes[-1].set_xlabel("Time")
        fig.suptitle(title, fontsize=15, fontweight="bold", y=1.01)
        fig.tight_layout()

        if save:
            suffix = f"_part{chunk_idx // max_per_fig + 1}" if len(variables) > max_per_fig else ""
            fname = f"time_series{'_' + '_'.join(chunk)}{suffix}.png"
            path = save_plot(fig, fname)
            saved_paths.append(path)
        else:
            plt.close(fig)

    return saved_paths[0] if saved_paths else None



# Correlation Heatmap

def plot_correlation_heatmap(
    df: pd.DataFrame,
    variables: Optional[List[str]] = None,
    method: str = "pearson",
    title: str = "Correlation Heatmap",
    save: bool = True,
) -> Optional[Path]:
    """Plot an annotated correlation heatmap with the upper triangle masked.

    Args:
        df: Input DataFrame.
        variables: Subset of columns.  Defaults to all numeric columns.
        method: Correlation method (``'pearson'``, ``'spearman'``, or
            ``'kendall'``).
        title: Figure title.
        save: Persist the figure.

    Returns:
        Path to the saved plot.
    """
    if variables is None:
        numeric_df = df.select_dtypes(include=[np.number])
    else:
        variables = [v for v in variables if v in df.columns]
        numeric_df = df[variables]

    if numeric_df.empty:
        logger.warning("No numeric data for correlation heatmap")
        return None

    corr = numeric_df.corr(method=method)

    # Mask the upper triangle
    mask = np.triu(np.ones_like(corr, dtype=bool))

    n_vars = len(corr.columns)
    size = max(10, n_vars * 0.55)
    fig, ax = plt.subplots(figsize=(size, size * 0.85))

    annot_size = max(6, 11 - n_vars // 5)  # shrink font for large matrices
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.7, "label": f"{method.title()} Correlation"},
        annot_kws={"size": annot_size},
        ax=ax,
    )
    ax.set_title(title, fontsize=15, fontweight="bold", pad=15)
    fig.tight_layout()

    if save:
        return save_plot(fig, "correlation_heatmap.png")
    plt.close(fig)
    return None


# Missing Values

def plot_missing_values(
    df: pd.DataFrame,
    title: str = "Missing Value Analysis",
    save: bool = True,
) -> Optional[Path]:
    """Create a two-panel missing-value visualisation.

    * **Panel 1** – horizontal bar chart of missing-value percentages per
      column.
    * **Panel 2** – matrix view where each row is a time step and white
      cells denote missing values (inspired by ``missingno``).

    Args:
        df: Input DataFrame.
        title: Figure super-title.
        save: Persist the figure.

    Returns:
        Path to the saved plot.
    """
    missing_pct = (df.isnull().sum() / len(df) * 100).sort_values(ascending=True)
    # Only show columns that have *some* missing data in Panel 1
    missing_pct_nonzero = missing_pct[missing_pct > 0]

    fig, axes = plt.subplots(1, 2, figsize=(config.FIGURE_SIZE[0] + 4, config.FIGURE_SIZE[1]))

    # --- Panel 1: bar chart -------------------------------------------------
    ax1 = axes[0]
    if missing_pct_nonzero.empty:
        ax1.text(
            0.5, 0.5, "No missing values!", transform=ax1.transAxes,
            ha="center", va="center", fontsize=14, color="green",
        )
        ax1.set_title("Missing Value Percentage", fontsize=13, fontweight="bold")
    else:
        colors = [
            config.COLOR_PALETTE["danger"] if v > 20
            else config.COLOR_PALETTE["warning"] if v > 5
            else config.COLOR_PALETTE["primary"]
            for v in missing_pct_nonzero.values
        ]
        ax1.barh(missing_pct_nonzero.index, missing_pct_nonzero.values, color=colors)
        ax1.set_xlabel("Missing (%)")
        ax1.set_title("Missing Value Percentage", fontsize=13, fontweight="bold")
        # Annotate values
        for idx, val in enumerate(missing_pct_nonzero.values):
            ax1.text(val + 0.3, idx, f"{val:.1f}%", va="center", fontsize=9)

    # Panel 2: matrix view
    ax2 = axes[1]
    # Sub-sample rows for readability (max 200 rows)
    sample_step = max(1, len(df) // 200)
    sampled = df.iloc[::sample_step]
    nullity = sampled.notnull().astype(int).values  # 1 = present, 0 = missing

    ax2.imshow(
        nullity,
        aspect="auto",
        cmap=matplotlib.colors.ListedColormap(["white", config.COLOR_PALETTE["primary"]]),
        interpolation="nearest",
    )
    ax2.set_xticks(range(len(df.columns)))
    ax2.set_xticklabels(df.columns, rotation=90, fontsize=7)
    ax2.set_ylabel("Row index (sampled)")
    ax2.set_title("Data Presence Matrix", fontsize=13, fontweight="bold")

    fig.suptitle(title, fontsize=15, fontweight="bold", y=1.02)
    fig.tight_layout()

    if save:
        return save_plot(fig, "missing_values.png")
    plt.close(fig)
    return None


# Distributions

def plot_distributions(
    df: pd.DataFrame,
    variables: Optional[List[str]] = None,
    title: str = "Distribution Analysis",
    save: bool = True,
) -> Optional[Path]:
    """Plot histogram+KDE and box plot for each variable in a grid.

    For every variable two vertically stacked sub-axes are created:

    * **Top**: histogram with a KDE overlay.
    * **Bottom**: horizontal box plot.

    Args:
        df: Input DataFrame.
        variables: Columns to plot.  Defaults to all numeric.
        title: Figure super-title.
        save: Persist the figure.

    Returns:
        Path to the saved plot.
    """
    if variables is None:
        variables = df.select_dtypes(include=[np.number]).columns.tolist()
    else:
        variables = [v for v in variables if v in df.columns]

    if not variables:
        logger.warning("No valid variables for distribution plot")
        return None

    n_vars = len(variables)
    n_cols = min(4, n_vars)
    n_rows = int(np.ceil(n_vars / n_cols))

    fig, axes = plt.subplots(
        n_rows * 2, n_cols,
        figsize=(4 * n_cols, 4 * n_rows),
        gridspec_kw={"height_ratios": [3, 1] * n_rows},
    )
    # Ensure 2-D array
    if n_rows * 2 == 1 and n_cols == 1:
        axes = np.array([[axes]])
    elif n_rows * 2 == 1 or n_cols == 1:
        axes = axes.reshape(n_rows * 2, n_cols)

    colors = config.COLOR_PALETTE["categorical"]

    for idx, var in enumerate(variables):
        row_pair = (idx // n_cols) * 2
        col = idx % n_cols
        ax_hist = axes[row_pair, col]
        ax_box = axes[row_pair + 1, col]
        color = colors[idx % len(colors)]

        data = df[var].dropna()
        if data.empty:
            ax_hist.text(0.5, 0.5, "No data", transform=ax_hist.transAxes, ha="center")
            ax_box.set_visible(False)
            continue

        # Histogram + KDE
        ax_hist.hist(data, bins=50, density=True, alpha=0.6, color=color, edgecolor="white")
        try:
            data.plot.kde(ax=ax_hist, color="black", linewidth=1.2)
        except Exception:
            pass  # KDE can fail if variance is zero
        ax_hist.set_title(get_variable_display_name(var), fontsize=11, fontweight="bold")
        ax_hist.set_ylabel("Density")
        ax_hist.tick_params(labelbottom=False)

        # Box plot
        ax_box.boxplot(data, vert=False, widths=0.6,
                       boxprops=dict(color=color),
                       medianprops=dict(color="black"),
                       flierprops=dict(marker=".", markersize=2, alpha=0.4))
        unit = get_variable_unit(var)
        ax_box.set_xlabel(f"{var} ({unit})" if unit else var)

    # Hide empty cells
    for idx in range(n_vars, n_rows * n_cols):
        row_pair = (idx // n_cols) * 2
        col = idx % n_cols
        axes[row_pair, col].set_visible(False)
        axes[row_pair + 1, col].set_visible(False)

    fig.suptitle(title, fontsize=15, fontweight="bold", y=1.01)
    fig.tight_layout()

    if save:
        return save_plot(fig, "distributions.png")
    plt.close(fig)
    return None


# Outlier Analysis

def plot_outlier_analysis(
    df: pd.DataFrame,
    variables: Optional[List[str]] = None,
    title: str = "Outlier Analysis",
    save: bool = True,
) -> Optional[Path]:
    """Create box plots with IQR-bound annotations for outlier detection.

    Args:
        df: Input DataFrame.
        variables: Columns to plot.  Defaults to all numeric columns.
        title: Figure title.
        save: Persist the figure.

    Returns:
        Path to the saved plot.
    """
    if variables is None:
        variables = df.select_dtypes(include=[np.number]).columns.tolist()
    else:
        variables = [v for v in variables if v in df.columns]

    if not variables:
        logger.warning("No valid variables for outlier analysis")
        return None

    n_vars = len(variables)
    n_cols = min(5, n_vars)
    n_rows = int(np.ceil(n_vars / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.5 * n_cols, 4 * n_rows))
    if n_rows == 1 and n_cols == 1:
        axes = np.array([[axes]])
    elif n_rows == 1 or n_cols == 1:
        axes = np.atleast_2d(axes)
        if n_rows == 1:
            axes = axes.reshape(1, -1)

    colors = config.COLOR_PALETTE["categorical"]

    for idx, var in enumerate(variables):
        r, c = divmod(idx, n_cols)
        ax = axes[r, c]
        data = df[var].dropna()
        if data.empty:
            ax.text(0.5, 0.5, "No data", transform=ax.transAxes, ha="center")
            continue

        color = colors[idx % len(colors)]
        bp = ax.boxplot(
            data, vert=True, widths=0.5, patch_artist=True,
            boxprops=dict(facecolor=color, alpha=0.5),
            medianprops=dict(color="black", linewidth=1.5),
            flierprops=dict(marker="o", markersize=3, alpha=0.4),
        )

        # Annotate IQR bounds
        q1, q3 = data.quantile(0.25), data.quantile(0.75)
        iqr = q3 - q1
        lower_bound = q1 - config.OUTLIER_IQR_MULTIPLIER * iqr
        upper_bound = q3 + config.OUTLIER_IQR_MULTIPLIER * iqr
        n_outliers = int(((data < lower_bound) | (data > upper_bound)).sum())

        ax.axhline(lower_bound, color="red", linestyle="--", linewidth=0.8, alpha=0.6)
        ax.axhline(upper_bound, color="red", linestyle="--", linewidth=0.8, alpha=0.6)
        ax.set_title(f"{var}\n({n_outliers} outliers)", fontsize=10, fontweight="bold")
        unit = get_variable_unit(var)
        ax.set_ylabel(f"({unit})" if unit else "")
        ax.tick_params(labelbottom=False)

    # Hide unused subplots
    for idx in range(n_vars, n_rows * n_cols):
        r, c = divmod(idx, n_cols)
        axes[r, c].set_visible(False)

    fig.suptitle(title, fontsize=15, fontweight="bold", y=1.02)
    fig.tight_layout()

    if save:
        return save_plot(fig, "outlier_analysis.png")
    plt.close(fig)
    return None



# Pair Plot

def plot_pairplot(
    df: pd.DataFrame,
    variables: List[str],
    title: str = "Pair Plot",
    save: bool = True,
) -> Optional[Path]:
    """Create a scatter-matrix (pair plot) for selected variables.

    Uses seaborn ``pairplot`` with KDE on the diagonal.

    Args:
        df: Input DataFrame.
        variables: Columns to include.  Recommend ≤ 6 for readability.
        title: Figure title.
        save: Persist the figure.

    Returns:
        Path to the saved plot.
    """
    variables = [v for v in variables if v in df.columns]
    if len(variables) < 2:
        logger.warning("Need at least 2 variables for pair plot")
        return None

    # Sub-sample for speed when the dataset is large
    sample = df[variables].dropna()
    if len(sample) > 5000:
        sample = sample.sample(n=5000, random_state=42)

    g = sns.pairplot(
        sample,
        diag_kind="kde",
        plot_kws={"alpha": 0.4, "s": 10, "edgecolor": "none"},
        diag_kws={"fill": True},
    )
    g.figure.suptitle(title, fontsize=15, fontweight="bold", y=1.02)

    if save:
        path = config.PLOTS_DIR / "pairplot.png"
        g.figure.savefig(path, dpi=config.DPI, bbox_inches="tight", facecolor="white")
        plt.close(g.figure)
        logger.info(f"Plot saved: {path}")
        return path
    plt.close(g.figure)
    return None



# Temperature Profile (Radar Chart)

def plot_temperature_profile(
    df: pd.DataFrame,
    timestamp: Optional[str] = None,
    save: bool = True,
) -> Optional[Path]:
    """Plot peripheral temperature profile as a radar (polar) chart.

    Shows Tp1–Tp10 values around the furnace periphery.  If no
    *timestamp* is given the mean values are used.

    Args:
        df: Input DataFrame with peripheral temperature columns.
        timestamp: ISO-format timestamp string to select a row.
            If ``None``, the column-wise mean is used.
        save: Persist the figure.

    Returns:
        Path to the saved plot.
    """
    tp_cols = [c for c in config.PERIPHERAL_TEMP_VARS if c in df.columns]
    if not tp_cols:
        logger.warning("No peripheral temperature columns found")
        return None

    if timestamp is not None:
        try:
            row = df.loc[timestamp, tp_cols]
            if isinstance(row, pd.DataFrame):
                row = row.iloc[0]
            values = row.values.astype(float)
            subtitle = f"at {timestamp}"
        except KeyError:
            logger.warning(f"Timestamp {timestamp} not found – using mean values")
            values = df[tp_cols].mean().values
            subtitle = "(mean values)"
    else:
        values = df[tp_cols].mean().values
        subtitle = "(mean values)"

    # Close the radar polygon by appending the first value
    angles = np.linspace(0, 2 * np.pi, len(tp_cols), endpoint=False).tolist()
    values_closed = np.concatenate([values, [values[0]]])
    angles_closed = angles + [angles[0]]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw={"projection": "polar"})
    ax.plot(angles_closed, values_closed, "o-", linewidth=2,
            color=config.COLOR_PALETTE["primary"])
    ax.fill(angles_closed, values_closed, alpha=0.25,
            color=config.COLOR_PALETTE["primary"])

    ax.set_xticks(angles)
    ax.set_xticklabels(tp_cols, fontsize=11)
    ax.set_title(f"Peripheral Temperature Profile {subtitle}",
                 fontsize=14, fontweight="bold", pad=20)
    fig.tight_layout()

    if save:
        return save_plot(fig, "temperature_profile_radar.png")
    plt.close(fig)
    return None


# Trend Decomposition

def plot_trend_decomposition(
    df: pd.DataFrame,
    variable: str,
    period: int = 24,
    save: bool = True,
) -> Optional[Path]:
    """Decompose a time series into trend, seasonal and residual components.

    Uses ``statsmodels.tsa.seasonal.seasonal_decompose`` (additive model)
    and renders a four-panel plot: observed, trend, seasonal, residual.

    Args:
        df: Input DataFrame with ``DatetimeIndex``.
        variable: Column name to decompose.
        period: Seasonal period (number of observations per cycle).
            Defaults to 24 (hourly data, daily seasonality).
        save: Persist the figure.

    Returns:
        Path to the saved plot.
    """
    from statsmodels.tsa.seasonal import seasonal_decompose

    if variable not in df.columns:
        logger.warning(f"Variable '{variable}' not in DataFrame")
        return None

    series = df[variable].dropna()
    if len(series) < 2 * period:
        logger.warning(
            f"Not enough data for decomposition (need ≥ {2 * period} rows, "
            f"have {len(series)})"
        )
        return None

    decomposition = seasonal_decompose(series, model="additive", period=period)

    fig, axes = plt.subplots(4, 1, figsize=(config.FIGURE_SIZE[0], 12), sharex=True)
    components = [
        ("Observed", decomposition.observed),
        ("Trend", decomposition.trend),
        ("Seasonal", decomposition.seasonal),
        ("Residual", decomposition.resid),
    ]
    colors = [
        config.COLOR_PALETTE["primary"],
        config.COLOR_PALETTE["secondary"],
        config.COLOR_PALETTE["accent"],
        config.COLOR_PALETTE["danger"],
    ]

    for ax, (label, data), color in zip(axes, components, colors):
        ax.plot(data.index, data.values, color=color, linewidth=0.8)
        ax.set_ylabel(label, fontsize=12, fontweight="bold")
        ax.grid(True, alpha=0.3)

    disp_name = get_variable_display_name(variable)
    fig.suptitle(
        f"Seasonal Decomposition – {disp_name} (period={period})",
        fontsize=15, fontweight="bold", y=1.01,
    )
    axes[-1].set_xlabel("Time")
    fig.tight_layout()

    if save:
        return save_plot(fig, f"trend_decomposition_{variable}.png")
    plt.close(fig)
    return None


# Before / After Comparison

def plot_before_after(
    before_df: pd.DataFrame,
    after_df: pd.DataFrame,
    variable: str,
    title: Optional[str] = None,
    save: bool = True,
) -> Optional[Path]:
    """Show before-vs-after preprocessing comparison in a 2×2 grid.

    * Top-left: Before time series
    * Top-right: After time series
    * Bottom-left: Before distribution (histogram + KDE)
    * Bottom-right: After distribution (histogram + KDE)

    Args:
        before_df: DataFrame before preprocessing.
        after_df: DataFrame after preprocessing.
        variable: Column to compare.
        title: Figure super-title.  Defaults to
            ``'Before vs After: {display_name}'``.
        save: Persist the figure.

    Returns:
        Path to the saved plot.
    """
    if variable not in before_df.columns or variable not in after_df.columns:
        logger.warning(f"Variable '{variable}' missing from one of the DataFrames")
        return None

    disp = get_variable_display_name(variable)
    if title is None:
        title = f"Before vs After: {disp}"

    fig, axes = plt.subplots(2, 2, figsize=(config.FIGURE_SIZE[0], 10))
    c_before = config.COLOR_PALETTE["danger"]
    c_after = config.COLOR_PALETTE["accent"]

    # Top row: time series
    for ax, data, label, color in [
        (axes[0, 0], before_df[variable], "Before", c_before),
        (axes[0, 1], after_df[variable], "After", c_after),
    ]:
        ax.plot(data.index, data.values, color=color, linewidth=0.6, alpha=0.8)
        ax.set_title(f"{label} – Time Series", fontsize=12, fontweight="bold")
        ax.set_ylabel(_label(variable))
        ax.grid(True, alpha=0.3)

    # Bottom row: distributions 
    for ax, data, label, color in [
        (axes[1, 0], before_df[variable].dropna(), "Before", c_before),
        (axes[1, 1], after_df[variable].dropna(), "After", c_after),
    ]:
        if data.empty:
            ax.text(0.5, 0.5, "No data", transform=ax.transAxes, ha="center")
            continue
        ax.hist(data, bins=50, density=True, alpha=0.6, color=color, edgecolor="white")
        try:
            data.plot.kde(ax=ax, color="black", linewidth=1.2)
        except Exception:
            pass
        ax.set_title(f"{label} – Distribution", fontsize=12, fontweight="bold")
        ax.set_xlabel(_label(variable))
        ax.set_ylabel("Density")
        # Add statistics annotation
        stats_text = (
            f"n={len(data)}\n"
            f"μ={data.mean():.2f}\n"
            f"σ={data.std():.2f}\n"
            f"NaN={data.isna().sum()}"
        )
        ax.text(
            0.97, 0.95, stats_text, transform=ax.transAxes,
            va="top", ha="right", fontsize=9,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8),
        )

    fig.suptitle(title, fontsize=15, fontweight="bold", y=1.02)
    fig.tight_layout()

    if save:
        return save_plot(fig, f"before_after_{variable}.png")
    plt.close(fig)
    return None



# Data Quality Dashboard

def plot_data_quality_dashboard(
    quality_report: Dict,
    title: str = "Data Quality Dashboard",
    save: bool = True,
) -> Optional[Path]:
    """Create a multi-panel data-quality summary figure.

    Expected keys in *quality_report*:

    * ``overall_score`` (float, 0–100)
    * ``missing_summary`` (dict mapping column → missing %)
    * ``outlier_summary`` (dict mapping column → outlier count)
    * ``constraint_violations`` (dict mapping column → violation count)

    The dashboard has four panels:

    1. Overall quality score (large coloured number).
    2. Top-N missing-value columns (horizontal bar).
    3. Top-N outlier columns (horizontal bar).
    4. Constraint violations (horizontal bar).

    Args:
        quality_report: Dictionary produced by a quality-check module.
        title: Figure super-title.
        save: Persist the figure.

    Returns:
        Path to the saved plot.
    """
    fig, axes = plt.subplots(2, 2, figsize=(config.FIGURE_SIZE[0], 10))

    # Panel 1: Overall quality score 
    ax = axes[0, 0]
    score = quality_report.get("overall_score", 0)
    color = (
        config.COLOR_PALETTE["accent"] if score >= 80
        else config.COLOR_PALETTE["warning"] if score >= 60
        else config.COLOR_PALETTE["danger"]
    )
    ax.text(
        0.5, 0.5, f"{score:.1f}%", transform=ax.transAxes,
        ha="center", va="center", fontsize=52, fontweight="bold", color=color,
    )
    ax.text(
        0.5, 0.18, "Overall Quality Score", transform=ax.transAxes,
        ha="center", va="center", fontsize=13,
    )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Panel 2: Missing value summary 
    ax = axes[0, 1]
    missing = quality_report.get("missing_summary", {})
    if missing:
        sorted_items = sorted(missing.items(), key=lambda x: x[1], reverse=True)[:15]
        names, vals = zip(*sorted_items)
        bar_colors = [
            config.COLOR_PALETTE["danger"] if v > 20
            else config.COLOR_PALETTE["warning"] if v > 5
            else config.COLOR_PALETTE["primary"]
            for v in vals
        ]
        ax.barh(names, vals, color=bar_colors)
        ax.set_xlabel("Missing (%)")
        ax.invert_yaxis()
    else:
        ax.text(0.5, 0.5, "No missing data ✓", transform=ax.transAxes,
                ha="center", va="center", fontsize=14, color="green")
    ax.set_title("Missing Values (top 15)", fontsize=12, fontweight="bold")

    # Panel 3: Outlier summary     ax = axes[1, 0]
    outliers = quality_report.get("outlier_summary", {})
    if outliers:
        sorted_items = sorted(outliers.items(), key=lambda x: x[1], reverse=True)[:15]
        names, vals = zip(*sorted_items)
        ax.barh(names, vals, color=config.COLOR_PALETTE["secondary"])
        ax.set_xlabel("Outlier Count")
        ax.invert_yaxis()
    else:
        ax.text(0.5, 0.5, "No outliers detected ✓", transform=ax.transAxes,
                ha="center", va="center", fontsize=14, color="green")
    ax.set_title("Outliers (top 15)", fontsize=12, fontweight="bold")

    # Panel 4: Constraint violations
    ax = axes[1, 1]
    violations = quality_report.get("constraint_violations", {})
    if violations:
        sorted_items = sorted(violations.items(), key=lambda x: x[1], reverse=True)[:15]
        names, vals = zip(*sorted_items)
        ax.barh(names, vals, color=config.COLOR_PALETTE["danger"])
        ax.set_xlabel("Violation Count")
        ax.invert_yaxis()
    else:
        ax.text(0.5, 0.5, "No violations ✓", transform=ax.transAxes,
                ha="center", va="center", fontsize=14, color="green")
    ax.set_title("Physical Constraint Violations (top 15)", fontsize=12, fontweight="bold")

    fig.suptitle(title, fontsize=15, fontweight="bold", y=1.02)
    fig.tight_layout()

    if save:
        return save_plot(fig, "data_quality_dashboard.png")
    plt.close(fig)
    return None


# Interactive Time Series (Plotly)

def plot_interactive_time_series(
    df: pd.DataFrame,
    variables: List[str],
    title: str = "Interactive Time Series",
) -> go.Figure:
    """Create an interactive Plotly time series with a range slider.

    Each variable is plotted on its own row of subplots so y-scales are
    independent.  A shared x-axis range slider at the bottom allows
    zooming.

    Args:
        df: Input DataFrame with ``DatetimeIndex``.
        variables: Column names to plot.
        title: Figure title.

    Returns:
        ``plotly.graph_objects.Figure`` ready to ``.show()`` or
        ``.write_html()``.
    """
    variables = [v for v in variables if v in df.columns]
    if not variables:
        logger.warning("No valid variables for interactive plot")
        return go.Figure()

    n = len(variables)
    fig = make_subplots(
        rows=n, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        subplot_titles=[get_variable_display_name(v) for v in variables],
    )

    colors = config.COLOR_PALETTE["categorical"]

    for i, var in enumerate(variables, start=1):
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df[var],
                mode="lines",
                name=get_variable_display_name(var),
                line=dict(color=colors[(i - 1) % len(colors)], width=1),
                hovertemplate=(
                    f"<b>{var}</b><br>"
                    "Time: %{x}<br>"
                    f"Value: %{{y:.2f}} {get_variable_unit(var)}<extra></extra>"
                ),
            ),
            row=i, col=1,
        )
        unit = get_variable_unit(var)
        fig.update_yaxes(title_text=f"{var} ({unit})" if unit else var, row=i, col=1)

    fig.update_xaxes(
        rangeslider_visible=True,
        rangeslider_thickness=0.05,
        row=n, col=1,
    )

    fig.update_layout(
        title=dict(text=title, font=dict(size=18)),
        height=280 * n,
        showlegend=False,
        template="plotly_white",
        hovermode="x unified",
    )

    logger.info(f"Created interactive time series with {n} variables")
    return fig



# Dataset Comparison

def plot_dataset_comparison(
    df1: pd.DataFrame,
    df2: pd.DataFrame,
    variables: List[str],
    name1: str = "Dataset 1",
    name2: str = "Dataset 2",
    save: bool = True,
) -> Optional[Path]:
    """Overlay distributions from two datasets for side-by-side comparison.

    For each variable, a histogram from each dataset is plotted on the
    same axes with transparency so overlapping regions are visible.

    Args:
        df1: First DataFrame.
        df2: Second DataFrame.
        variables: Columns to compare.
        name1: Label for the first dataset.
        name2: Label for the second dataset.
        save: Persist the figure.

    Returns:
        Path to the saved plot.
    """
    variables = [v for v in variables if v in df1.columns and v in df2.columns]
    if not variables:
        logger.warning("No common variables for dataset comparison")
        return None

    n_vars = len(variables)
    n_cols = min(4, n_vars)
    n_rows = int(np.ceil(n_vars / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.5 * n_cols, 4 * n_rows))
    if n_rows == 1 and n_cols == 1:
        axes = np.array([[axes]])
    elif n_rows == 1 or n_cols == 1:
        axes = np.atleast_2d(axes)
        if n_rows == 1:
            axes = axes.reshape(1, -1)

    c1 = config.COLOR_PALETTE["primary"]
    c2 = config.COLOR_PALETTE["secondary"]

    for idx, var in enumerate(variables):
        r, c = divmod(idx, n_cols)
        ax = axes[r, c]

        d1 = df1[var].dropna()
        d2 = df2[var].dropna()

        # Determine shared bin edges
        all_vals = pd.concat([d1, d2])
        bins = np.linspace(all_vals.min(), all_vals.max(), 51)

        ax.hist(d1, bins=bins, density=True, alpha=0.5, color=c1, label=name1, edgecolor="white")
        ax.hist(d2, bins=bins, density=True, alpha=0.5, color=c2, label=name2, edgecolor="white")
        ax.set_title(get_variable_display_name(var), fontsize=11, fontweight="bold")
        unit = get_variable_unit(var)
        ax.set_xlabel(f"({unit})" if unit else "")
        ax.set_ylabel("Density")
        ax.legend(fontsize=8)

    # Hide unused subplots
    for idx in range(n_vars, n_rows * n_cols):
        r, c = divmod(idx, n_cols)
        axes[r, c].set_visible(False)

    fig.suptitle(
        f"Dataset Comparison: {name1} vs {name2}",
        fontsize=15, fontweight="bold", y=1.02,
    )
    fig.tight_layout()

    if save:
        return save_plot(fig, "dataset_comparison.png")
    plt.close(fig)
    return None
