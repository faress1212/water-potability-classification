"""
End-to-end pipeline orchestrator for the Water Potability classification
project. Wires together data loading, preprocessing (missing values +
outliers), scaling, training, evaluation, model persistence, and
(optionally) MLflow tracking.
"""

from pathlib import Path

from src.data.load_data import check_data_quality, load_data
from src.data.preprocessing import (
    fill_missing_values,
    handle_outliers_iqr,
    save_processed_data,
    scale_features,
)
from src.models.evaluate import print_detailed_report
from src.models.save_load import save_model
from src.models.train_models import get_models, split_data, train_and_evaluate
from src.utils.config_loader import load_config, resolve_path
from src.utils.logger import get_logger

logger = get_logger(__name__)


def run_pipeline(config_path: str | Path = None) -> dict:
    """
    Run the full training pipeline end to end.

    Returns:
        dict: Summary containing model results, best model name, and
              detailed evaluation of the best model.
    """
    config = load_config(config_path) if config_path else load_config()

    data_cfg = config["data"]
    prep_cfg = config["preprocessing"]
    model_cfg = config["models"]
    mlflow_cfg = config.get("mlflow", {})

    # 1. Load & inspect data
    raw_path = resolve_path(data_cfg["raw_dir"]) / data_cfg["raw_filename"]
    df = load_data(raw_path)
    check_data_quality(df)

    # 2. Preprocessing: missing values + outliers
    df = fill_missing_values(df, strategy=prep_cfg.get("missing_value_strategy", "mean"))

    if prep_cfg.get("outlier_method") == "iqr":
        df = handle_outliers_iqr(df, columns=prep_cfg["outlier_columns"])

    processed_path = resolve_path(data_cfg["processed_dir"]) / data_cfg["processed_filename"]
    save_processed_data(df, processed_path)

    # 3. Train / test split
    target_col = data_cfg["target_column"]
    X = df.drop(columns=[target_col])
    y = df[target_col]

    if prep_cfg.get("scale_features", True):
        X, scaler = scale_features(X)
        save_model(scaler, resolve_path(model_cfg["save_dir"]) / model_cfg["scaler_filename"])

    X_train, X_test, y_train, y_test = split_data(
        X, y, test_size=prep_cfg["test_size"], random_state=config["project"]["random_state"]
    )

    # 4. Train & evaluate candidate models
    models = get_models(model_cfg.get("hyperparameters"))

    use_mlflow = mlflow_cfg.get("enabled", False)
    if use_mlflow:
        import mlflow

        tracking_uri = mlflow_cfg["tracking_uri"]
        if tracking_uri.startswith("sqlite:///") and not tracking_uri.startswith("sqlite:////"):
            db_relative = tracking_uri.replace("sqlite:///", "", 1)
            db_path = resolve_path(db_relative)
            db_path.parent.mkdir(parents=True, exist_ok=True)
            tracking_uri = f"sqlite:///{db_path}"

        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(mlflow_cfg["experiment_name"])

    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        accuracy = model.score(X_test, y_test)
        results[name] = accuracy
        logger.info(f"{name}: accuracy={accuracy:.4f}")

        if use_mlflow:
            with mlflow.start_run(run_name=name):
                mlflow.log_params({"model": name})
                mlflow.log_metric("accuracy", accuracy)

    # 5. Detailed report for the best-performing model
    best_model_name = max(results, key=results.get)
    best_model = models[best_model_name]
    logger.info(f"Best model: {best_model_name}")

    detailed_report = print_detailed_report(best_model, X_test, y_test)

    # 6. Persist the best model
    save_model(best_model, resolve_path(model_cfg["save_dir"]) / model_cfg["best_model_filename"])

    return {
        "results": results,
        "best_model_name": best_model_name,
        "detailed_report": detailed_report,
    }
