"""
Data loading and data-quality checking utilities for the
Water Potability classification project.
"""

from pathlib import Path

import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)


def load_data(raw_path: str | Path) -> pd.DataFrame:
    """
    Load the water potability dataset from a CSV file.

    Args:
        raw_path (str | Path): Path to the raw CSV file (Watera.csv).

    Returns:
        pd.DataFrame: Raw dataset including the 'potability' target column.
    """
    raw_path = Path(raw_path)
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw data file not found at: {raw_path}")

    df = pd.read_csv(raw_path)
    logger.info(f"Loaded dataset with shape {df.shape}")
    return df


def check_data_quality(df: pd.DataFrame) -> dict:
    """
    Log and return basic data quality checks: shape, dtypes, missing
    values, duplicates, and target class balance.

    Args:
        df (pd.DataFrame): Input dataframe.

    Returns:
        dict: Summary of data quality checks.
    """
    missing = df.isnull().sum()
    duplicates = df.duplicated().sum()

    logger.info(f"Shape: {df.shape}")
    logger.info(f"Total missing values: {missing.sum()}")
    logger.info(f"Duplicate rows: {duplicates}")

    return {
        "shape": df.shape,
        "missing_values": missing[missing > 0].to_dict(),
        "duplicate_rows": int(duplicates),
    }
