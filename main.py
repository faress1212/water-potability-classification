"""
End-to-end entry point for the Water Potability classification project.

Run with:
    python main.py
"""

from src.pipeline.pipeline import run_pipeline
from src.utils.logger import get_logger

logger = get_logger(__name__)


def main():
    summary = run_pipeline()

    print("\n=== Model accuracy comparison ===")
    for name, accuracy in summary["results"].items():
        print(f"{name}: {accuracy:.4f}")

    print(f"\nBest model: {summary['best_model_name']}")
    print("\n=== Detailed metrics (best model) ===")
    for metric, value in summary["detailed_report"]["metrics"].items():
        print(f"{metric}: {value:.4f}")


if __name__ == "__main__":
    main()
