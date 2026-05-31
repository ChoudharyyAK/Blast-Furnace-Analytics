"""Blast Furnace Data Preprocessing & Analytics — Source Package.

This package provides modular tools for loading, analyzing, preprocessing,
and visualizing blast furnace sensor data.

Modules:
    config              – Central configuration (paths, constants, metadata)
    utils               – Utility functions (logging, formatting, I/O)
    data_loader         – Data loading and merging
    data_understanding  – EDA and data profiling
    preprocessing       – Data cleaning pipeline
    feature_engineering – Feature creation for time-series analysis
    visualization       – Static and interactive plotting
"""

__all__ = [
    'config',
    'utils',
    'data_loader',
    'data_understanding',
    'preprocessing',
    'feature_engineering',
    'visualization',
]
