PY ?= python3
VENV := .venv
BIN := $(VENV)/bin

.PHONY: install test lint results clean

$(BIN)/python:
	$(PY) -m venv $(VENV)
	$(BIN)/pip install --upgrade pip

install: $(BIN)/python ## Install the package with test tools
	$(BIN)/pip install -e '.[dev]'

test: ## Run the test suite
	$(BIN)/pytest

lint: ## Lint and format check
	$(BIN)/ruff check src tests examples
	$(BIN)/ruff format --check src tests examples

results: ## Regenerate everything in results/ (about a minute in total)
	$(BIN)/python examples/closed_loop_suite.py
	$(BIN)/python examples/stats_calibration.py
	$(BIN)/python examples/demo_quality_check.py

clean:
	rm -rf .pytest_cache .ruff_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
