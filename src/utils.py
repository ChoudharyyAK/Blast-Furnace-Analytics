"""Utility functions for the Blast Furnace Data Preprocessing & Analytics project.

Provides common helper functions including timing decorators, variable metadata
lookups, data I/O helpers, formatting utilities, and DataFrame validation.
"""

import time
import functools
import logging
from pathlib import Path
from typing import Optional, List, Tuple, Dict, Any

import pandas as pd
import numpy as np

from src import config

logger = logging.getLogger(__name__)


# Logging Setup
def setup_logging(log_file: Optional[str] = None, level: Optional[str] = None) -> logging.Logger:
    """Configure project-wide logging with console and optional file output.

    Args:
        log_file: Path to log file. Defaults to config.LOG_FILE.
        level: Logging level string ('DEBUG', 'INFO', etc.). Defaults to config.LOG_LEVEL.

    Returns:
        Configured root logger instance.
    """
    log_level = getattr(logging, level or config.LOG_LEVEL)
    
    # Configure root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(log_level)
    
    # Remove existing handlers to avoid duplicates
    root_logger.handlers.clear()
    
    formatter = logging.Formatter(config.LOG_FORMAT)
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(log_level)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)
    
    # File handler
    file_path = Path(log_file) if log_file else config.LOG_FILE
    try:
        file_handler = logging.FileHandler(file_path, mode='a', encoding='utf-8')
        file_handler.setLevel(log_level)
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)
    except (OSError, PermissionError) as e:
        root_logger.warning(f"Could not create log file at {file_path}: {e}")
    
    return root_logger


# Timing Decorator
def timer_decorator(func):
    """Decorator that logs the execution time of a function.

    Args:
        func: The function to wrap.

    Returns:
        Wrapped function that logs elapsed time on completion.
    """
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        logger.info(f"Starting '{func.__name__}' ...")
        result = func(*args, **kwargs)
        elapsed = time.perf_counter() - start
        logger.info(f"Completed '{func.__name__}' in {elapsed:.2f}s")
        return result
    return wrapper



# Variable Metadata Lookups
def get_variable_display_name(symbol: str) -> str:
    """Get human-readable display name for a variable symbol.

    Args:
        symbol: Variable code (e.g., 'Fb', 'Th').

    Returns:
        Display name string (e.g., 'Blast Flowrate'). Falls back to symbol itself.
    """
    info = config.VARIABLE_INFO.get(symbol)
    return info['name'] if info else symbol


def get_variable_unit(symbol: str) -> str:
    """Get the measurement unit for a variable symbol.

    Args:
        symbol: Variable code (e.g., 'Fb', 'Th').

    Returns:
        Unit string (e.g., 'm³/min', '°C'). Returns '' if not found.
    """
    info = config.VARIABLE_INFO.get(symbol)
    return info['unit'] if info else ''


def get_variable_description(symbol: str) -> str:
    """Get the full description for a variable symbol.

    Args:
        symbol: Variable code.

    Returns:
        Description string.
    """
    info = config.VARIABLE_INFO.get(symbol)
    return info['description'] if info else symbol


def get_variable_category(symbol: str) -> str:
    """Get the category for a variable symbol.

    Args:
        symbol: Variable code.

    Returns:
        Category string ('flow', 'pressure', 'temperature', etc.).
    """
    info = config.VARIABLE_INFO.get(symbol)
    return info['category'] if info else 'unknown'


def get_variables_by_category(category: str) -> List[str]:
    """Get list of variable symbols belonging to a category.

    Args:
        category: One of 'flow', 'pressure', 'temperature', 'gas_composition', 'process', 'time'.

    Returns:
        List of variable symbols in that category.
    """
    return [sym for sym, info in config.VARIABLE_INFO.items() 
            if info['category'] == category]


def get_variable_label(symbol: str) -> str:
    """Get a formatted label with name and unit for plot axes.

    Args:
        symbol: Variable code.

    Returns:
        Formatted string like 'Blast Flowrate (m³/min)'.
    """
    name = get_variable_display_name(symbol)
    unit = get_variable_unit(symbol)
    if unit and unit != '-':
        return f"{name} ({unit})"
    return name


# Formatting Utilities
def format_number(value: float, decimals: int = 2) -> str:
    """Format a number for display with comma separators.

    Args:
        value: Numeric value to format.
        decimals: Number of decimal places.

    Returns:
        Formatted string (e.g., '1,234.56').
    """
    if pd.isna(value):
        return 'N/A'
    return f"{value:,.{decimals}f}"


def format_percentage(value: float, decimals: int = 1) -> str:
    """Format a value as a percentage string.

    Args:
        value: Value to format (already as percentage, not fraction).
        decimals: Number of decimal places.

    Returns:
        Formatted string (e.g., '12.3%').
    """
    if pd.isna(value):
        return 'N/A'
    return f"{value:.{decimals}f}%"


def print_section_header(title: str, char: str = '=', width: int = 80) -> None:
    """Print a formatted section header for console output.

    Args:
        title: Section title text.
        char: Character to use for the border line.
        width: Total width of the header line.
    """
    print(f"\n{char * width}")
    print(f"  {title}")
    print(f"{char * width}\n")


# DataFrame Utilities
def dataframe_memory_usage(df: pd.DataFrame) -> str:
    """Get memory usage of a DataFrame in human-readable format.

    Args:
        df: Input DataFrame.

    Returns:
        Human-readable memory string (e.g., '45.2 MB').
    """
    mem_bytes = df.memory_usage(deep=True).sum()
    if mem_bytes < 1024:
        return f"{mem_bytes} B"
    elif mem_bytes < 1024 ** 2:
        return f"{mem_bytes / 1024:.1f} KB"
    elif mem_bytes < 1024 ** 3:
        return f"{mem_bytes / (1024 ** 2):.1f} MB"
    else:
        return f"{mem_bytes / (1024 ** 3):.2f} GB"


def validate_dataframe(df: pd.DataFrame, 
                        required_columns: Optional[List[str]] = None) -> Tuple[bool, List[str]]:
    """Validate that a DataFrame meets basic requirements.

    Args:
        df: DataFrame to validate.
        required_columns: List of column names that must be present.

    Returns:
        Tuple of (is_valid, list_of_issues). is_valid is True if no issues found.
    """
    issues = []
    
    if df is None:
        issues.append("DataFrame is None")
        return False, issues
    
    if not isinstance(df, pd.DataFrame):
        issues.append(f"Expected DataFrame, got {type(df).__name__}")
        return False, issues
    
    if df.empty:
        issues.append("DataFrame is empty (0 rows)")
    
    if len(df.columns) == 0:
        issues.append("DataFrame has no columns")
    
    if required_columns:
        # Check both columns and index name
        available = set(df.columns.tolist())
        if df.index.name:
            available.add(df.index.name)
        
        missing = set(required_columns) - available
        if missing:
            issues.append(f"Missing required columns: {sorted(missing)}")
    
    is_valid = len(issues) == 0
    return is_valid, issues



# Data I/O
def save_processed_data(df: pd.DataFrame, 
                         filename: str, 
                         output_dir: Optional[Path] = None,
                         formats: Tuple[str, ...] = ('csv', 'xlsx')) -> List[Path]:
    """Save processed DataFrame to specified formats.

    Args:
        df: DataFrame to save.
        filename: Base filename without extension.
        output_dir: Output directory. Defaults to config.PROCESSED_DATA_DIR.
        formats: Tuple of formats to save ('csv', 'xlsx').

    Returns:
        List of paths to saved files.
    """
    out_dir = Path(output_dir) if output_dir else config.PROCESSED_DATA_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    
    saved_paths = []
    
    for fmt in formats:
        file_path = out_dir / f"{filename}.{fmt}"
        try:
            if fmt == 'csv':
                df.to_csv(file_path, index=True)
            elif fmt == 'xlsx':
                df.to_excel(file_path, index=True, engine='openpyxl')
            else:
                logger.warning(f"Unsupported format: {fmt}")
                continue
            
            saved_paths.append(file_path)
            logger.info(f"Saved {fmt.upper()}: {file_path}")
        except Exception as e:
            logger.error(f"Error saving {fmt}: {e}")
    
    return saved_paths


def generate_report(results_dict: Dict[str, Any], title: str = "Analysis Report") -> str:
    """Generate a formatted text report from a results dictionary.

    Args:
        results_dict: Dictionary of results to format.
        title: Report title.

    Returns:
        Formatted multi-line report string.
    """
    lines = []
    lines.append("=" * 80)
    lines.append(f"  {title}")
    lines.append("=" * 80)
    
    for key, value in results_dict.items():
        if isinstance(value, pd.DataFrame):
            lines.append(f"\n--- {key} ---")
            lines.append(value.to_string())
        elif isinstance(value, pd.Series):
            lines.append(f"\n--- {key} ---")
            lines.append(value.to_string())
        elif isinstance(value, dict):
            lines.append(f"\n--- {key} ---")
            for k, v in value.items():
                lines.append(f"  {k}: {v}")
        elif isinstance(value, (list, tuple)):
            lines.append(f"\n{key}: {', '.join(str(v) for v in value)}")
        else:
            lines.append(f"{key}: {value}")
    
    lines.append("\n" + "=" * 80)
    return "\n".join(lines)
