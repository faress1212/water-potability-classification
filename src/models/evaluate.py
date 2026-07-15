"""
Detailed evaluation utilities: confusion matrix and classification report.
"""

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.utils.logger import get_logger

logger = get_logger(__name__)


def print_detailed_report(model, X_test, y_test) -> dict:
    """
    Compute, log, and return the confusion matrix and classification metrics
    for a fitted model.

    Returns:
        dict: Confusion matrix and key classification metrics.
    """
    y_pred = model.predict(X_test)

    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred)

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
    }

    logger.info("Confusion Matrix:\n%s", cm)
    logger.info("Classification Report:\n%s", report)
    logger.info("Metrics: %s", metrics)

    return {
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
        "metrics": metrics,
    }
