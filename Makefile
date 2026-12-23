PYTHON ?= python3
PIP ?= $(PYTHON) -m pip

.PHONY: help install dev lint format typecheck test test-unit cov build clean

help:
	@echo "Business Prediction Engine (bpe) developer targets:"
	@echo "  install    Install package in editable mode"
	@echo "  dev        Install package with development dependencies"
	@echo "  lint       Run ruff linter across src and tests"
	@echo "  format     Format code with ruff"
	@echo "  typecheck  Run mypy static type analysis"
	@echo "  test       Run full pytest suite"
	@echo "  test-unit  Run fast unit tests only"
	@echo "  cov        Run pytest with coverage report"
	@echo "  build      Build sdist and wheel distributions"
	@echo "  clean      Remove build, cache, and coverage artifacts"

install:
	$(PIP) install -e .

dev:
	$(PIP) install -e ".[dev]"

lint:
	ruff check src tests

format:
	ruff format src tests
	ruff check --fix src tests

typecheck:
	mypy src

test:
	pytest

test-unit:
	pytest -m unit

cov:
	pytest --cov=bpe --cov-report=term-missing --cov-report=xml

build:
	$(PYTHON) -m build

clean:
	rm -rf build dist .pytest_cache .mypy_cache .ruff_cache htmlcov coverage.xml .coverage
	find . -type d -name "*.egg-info" -exec rm -rf {} +
	find . -type d -name "__pycache__" -exec rm -rf {} +
