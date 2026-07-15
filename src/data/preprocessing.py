"""
Preprocessing utilities for the Water Potability classification project:
missing-value imputation, outlier clipping (IQR), and feature scaling.
"""

from pathlib import Path

import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.utils.logger import get_logger

logger = get_logger(__name__)


def fill_missing_values(df: pd.DataFrame, strategy: str = "mean") -> pd.DataFrame:
    """
    Fill missing values in all numeric columns using the given strategy.

    Args:
        df (pd.DataFrame): Input dataframe.
        strategy (str): Currently supports "mean".

    Returns:
        pd.DataFrame: Dataframe with missing numeric values imputed.
    """
    df = df.copy()
    numeric_cols = df.select_dtypes(include="number").columns

    for col in numeric_cols:
        if df[col].isnull().any():
            if strategy == "mean":
                fill_value = df[col].mean()
            else:
                raise ValueError(f"Unsupported missing_value_strategy: {strategy}")
            df[col] = df[col].fillna(fill_value)
            logger.info(f"Filled missing values in '{col}' with {strategy}={fill_value:.4f}")

    return df


def handle_outliers_iqr(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """
    Clip outliers in the given numeric columns using the IQR method.

    Args:
        df (pd.DataFrame): Input dataframe.
        columns (list[str]): Columns to clip.

    Returns:
        pd.DataFrame: Dataframe with outliers clipped to [Q1-1.5*IQR, Q3+1.5*IQR].
    """
    df = df.copy()

    for col in columns:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        df[col] = df[col].clip(lower, upper)

    logger.info(f"Clipped outliers (IQR method) in columns: {columns}")
    return df


def scale_features(X: pd.DataFrame, scaler: StandardScaler | None = None):
    """
    Standardize numeric features using StandardScaler.

    Args:
        X (pd.DataFrame): Feature matrix.
        scaler (StandardScaler, optional): A pre-fitted scaler. If None,
            a new scaler is fit on X.

    Returns:
        tuple[pd.DataFrame, StandardScaler]: Scaled feature matrix and fitted scaler.
    """
    if scaler is None:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
    else:
        X_scaled = scaler.transform(X)

    X_scaled_df = pd.DataFrame(X_scaled, columns=X.columns, index=X.index)
    return X_scaled_df, scaler


def save_processed_data(df: pd.DataFrame, save_path: str | Path) -> None:
    """
    Save the processed dataframe to disk.

    Args:
        df (pd.DataFrame): Processed dataframe.
        save_path (str | Path): Destination CSV path.
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(save_path, index=False)
    logger.info(f"Processed data saved to {save_path}")
