.PHONY: install run notebook mlflow-ui clean

install:
	pip install -r requirements.txt

run:
	python main.py

notebook:
	jupyter notebook notebooks/

mlflow-ui:
	mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
