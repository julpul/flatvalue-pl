.DEFAULT_GOAL := help
.PHONY: help install lint format test data data_smoke batches release baseline train retrain up down

RUN := uv run

help: ## Show available targets
	@grep -E '^[a-z_-]+:.*## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*## "} {printf "  %-10s %s\n", $$1, $$2}'

install: ## Create .venv from uv.lock (all extras) and install git hooks
	uv sync --locked --all-extras
	$(RUN) pre-commit install

lint: ## ruff + black --check + pylint (fails below 8.0)
	$(RUN) ruff check .
	$(RUN) black --check .
	$(RUN) pylint src --fail-under=8

format: ## Auto-fix: ruff --fix + black
	$(RUN) ruff check --fix .
	$(RUN) black .

test: ## Run pytest with coverage
	$(RUN) pytest --cov

data: ## Download raw data to data/raw/ (needs Kaggle token in .env)
	$(RUN) python -m flatvalue.data.download

batches: ## Split features.parquet into data/batches/YYYY-MM.parquet + manifest.json
	$(RUN) python -m flatvalue.data.split

release: ## Copy one batch to data/incoming/ as new data: make release BATCH=2024-02
	@test -n "$(BATCH)" || { echo "Usage: make release BATCH=YYYY-MM"; exit 2; }
	$(RUN) python -m flatvalue.data.split --release $(BATCH)

baseline: ## AutoML baseline (PyCaret): compare models, log run `baseline` to MLflow
	$(RUN) python -m flatvalue.model.train_baseline

train: ## Train LightGBM + Optuna and log the run to MLflow
	$(RUN) python -m flatvalue.model.train

data_smoke: ## Print the first rows of data/processed/features.parquet
	$(RUN) python -c "import pandas as pd; print(pd.read_parquet('data/processed/features.parquet').head(3).T)"

retrain: ## Run the retraining pipeline for one batch: make retrain BATCH=2024-01
	@test -n "$(BATCH)" || { echo "Usage: make retrain BATCH=YYYY-MM"; exit 2; }
	$(RUN) python -m flatvalue.pipeline.retrain --batch $(BATCH)

up: ## Start mlflow + api + ui with Docker Compose
	docker compose up --build

down: ## Stop the stack (MLflow data stays in the volume)
	docker compose down
