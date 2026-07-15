# Water Potability Classification

A complete Machine Learning project for classifying drinking water as **Potable** or **Not Potable** using the chemical and physical properties of water.

The project is based on an original Naive Bayes notebook and has been refactored into a clean, modular, and scalable project structure.

## Project Structure

```text
water-potability-classification/
├── config/
│   └── config.yaml              # Project settings (paths, hyperparameters, model configuration)
├── data/
│   ├── raw/Watera.csv           # Raw dataset (100k samples)
│   ├── processed/               # Processed dataset after preprocessing
│   └── README.md
├── notebooks/
│   └── naive_bayes_water_potability.ipynb   # Interactive notebook (EDA + model comparison)
├── src/
│   ├── data/                    # load_data.py, preprocessing.py
│   ├── models/                  # train_models.py, evaluate.py, save_load.py
│   ├── visualization/           # eda.py
│   ├── pipeline/                # pipeline.py - orchestrates the complete workflow
│   └── utils/                   # config_loader.py, logger.py
├── models/                      # Saved models (.pkl)
├── mlruns/                      # MLflow experiment tracking
├── reports/figures/             # Saved visualizations
├── main.py
├── Makefile
├── requirements.txt
└── .gitignore
```

## Installation

```bash
make install

# Or

pip install -r requirements.txt
```

## Running the Project

```bash
make run

# Or

python main.py
```

The pipeline automatically performs the following steps:

1. Loads the `Watera.csv` dataset and checks its quality (missing values and duplicates).
2. Handles missing values by replacing them with the column mean.
3. Detects and removes outliers using the **Interquartile Range (IQR)** method.
4. Saves the cleaned dataset to `data/processed/`.
5. Scales the numerical features and saves the fitted scaler.
6. Trains and compares four machine learning models:
   - Naive Bayes
   - Logistic Regression
   - Decision Tree
   - Random Forest
7. Logs experiment results with **MLflow** (optional and configurable through `config.yaml`).
8. Generates a detailed evaluation report for the best-performing model, including:
   - Confusion Matrix
   - Precision
   - Recall
   - F1-Score
9. Saves the best model as `models/best_model.pkl`.

## Notebook

For interactive data exploration and step-by-step experimentation:

```bash
make notebook
```

## MLflow Dashboard

Launch the MLflow interface with:

```bash
make mlflow-ui
```

## Configuration

All project settings—including train/test split, outlier detection parameters, model hyperparameters, and MLflow options—can be configured in:

```text
config/config.yaml
```

## Class Imbalance

The dataset is highly imbalanced, with approximately **92% Non-Potable** samples and **8% Potable** samples.

Because of this imbalance, **Accuracy** alone may provide a misleading assessment of model performance. Therefore, the project also reports:

- **Precision**
- **Recall**
- **F1-Score**
- **Confusion Matrix**

to provide a more comprehensive evaluation.

Possible future improvements include applying techniques such as **SMOTE** or using `class_weight='balanced'` to better handle the class imbalance.