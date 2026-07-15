"""
Exploratory Data Analysis (EDA) plotting utilities for the
Water Potability dataset.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.utils.logger import get_logger

logger = get_logger(__name__)


def _resolve_save_path(save_path: str | Path | None) -> Path | None:
    if save_path is None:
        return None
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    return save_path


def plot_feature_distribution(df: pd.DataFrame, column: str, bins: int = 30, save_path: str | Path = None) -> None:
    """
    Plot a histogram for a single numeric feature.
    """
    plt.figure(figsize=(8, 5))
    plt.hist(df[column], bins=bins, edgecolor="black")
    plt.title(f"{column} Distribution")
    plt.xlabel(column)
    plt.ylabel("Frequency")

    save_path = _resolve_save_path(save_path)
    if save_path:
        plt.savefig(save_path, bbox_inches="tight", dpi=150)
        logger.info(f"Saved figure to {save_path}")
    plt.show()
    plt.close()


def plot_boxplot(df: pd.DataFrame, column: str, save_path: str | Path = None) -> None:
    """
    Plot a boxplot for a single numeric feature to visualize outliers.
    """
    plt.figure(figsize=(8, 5))
    sns.boxplot(x=df[column])
    plt.title(f"{column} Boxplot")

    save_path = _resolve_save_path(save_path)
    if save_path:
        plt.savefig(save_path, bbox_inches="tight", dpi=150)
        logger.info(f"Saved figure to {save_path}")
    plt.show()
    plt.close()


def plot_class_balance(df: pd.DataFrame, column: str = "potability", save_path: str | Path = None) -> None:
    """
    Plot a countplot showing the balance between classes.
    """
    plt.figure(figsize=(8, 5))
    sns.countplot(x=column, data=df)
    plt.title(f"{column.capitalize()} Class Balance")

    save_path = _resolve_save_path(save_path)
    if save_path:
        plt.savefig(save_path, bbox_inches="tight", dpi=150)
        logger.info(f"Saved figure to {save_path}")
    plt.show()
    plt.close()


def plot_correlation_heatmap(df: pd.DataFrame, save_path: str | Path = None) -> None:
    """
    Plot a correlation heatmap for all numeric columns.
    """
    plt.figure(figsize=(12, 10))
    corr = df.select_dtypes(include="number").corr()
    sns.heatmap(corr, cmap="coolwarm", annot=True, fmt=".2f")
    plt.title("Feature Correlation Heatmap")

    save_path = _resolve_save_path(save_path)
    if save_path:
        plt.savefig(save_path, bbox_inches="tight", dpi=150)
        logger.info(f"Saved figure to {save_path}")
    plt.show()
    plt.close()
