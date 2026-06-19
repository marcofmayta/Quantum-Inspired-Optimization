.PHONY: help install install-dev format lint test type-check security clean build

help:
	@echo "QUBO Malware Feature Selection - Available commands"
	@echo ""
	@echo "Setup:"
	@echo "  make install          Install project dependencies"
	@echo "  make install-dev      Install development dependencies"
	@echo ""
	@echo "Code Quality:"
	@echo "  make format           Format code with Black and isort"
	@echo "  make lint             Run Flake8 linter"
	@echo "  make type-check       Run mypy type checker"
	@echo "  make quality          Run all quality checks (lint + type-check)"
	@echo ""
	@echo "Testing:"
	@echo "  make test             Run tests with pytest"
	@echo "  make test-cov         Run tests with coverage report"
	@echo ""
	@echo "Security:"
	@echo "  make security         Run security checks (bandit, safety)"
	@echo ""
	@echo "Building:"
	@echo "  make build            Build package distribution"
	@echo "  make clean            Clean build artifacts"
	@echo ""
	@echo "Running:"
	@echo "  make run              Run main pipeline"
	@echo "  make notebook         Start Jupyter notebook"
	@echo ""

install:
	pip install -r requirements.txt

install-dev:
	pip install -r requirements.txt
	pip install -r requirements-dev.txt

format:
	@echo "Formatting code with Black..."
	black src/ main.py tests/ --line-length=100
	@echo "Sorting imports with isort..."
	isort src/ main.py tests/ --profile=black --line-length=100

lint:
	@echo "Running Flake8..."
	flake8 src/ main.py tests/ --max-line-length=100

type-check:
	@echo "Running mypy..."
	mypy src/ main.py --ignore-missing-imports --no-error-summary

quality: lint type-check
	@echo "All quality checks passed!"

test:
	@echo "Running tests..."
	pytest tests/ -v

test-cov:
	@echo "Running tests with coverage..."
	pytest tests/ -v --cov=src --cov-report=html --cov-report=term-missing
	@echo "Coverage report generated in htmlcov/index.html"

security:
	@echo "Running Bandit security check..."
	bandit -r src/ -f json -o bandit-report.json
	@echo "Checking dependencies vulnerabilities..."
	safety check

clean:
	@echo "Cleaning build artifacts..."
	rm -rf build/ dist/ *.egg-info .eggs/
	rm -rf .pytest_cache .mypy_cache .coverage htmlcov/
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	@echo "Clean complete!"

build: clean
	@echo "Building package..."
	python -m build

run:
	@echo "Running main pipeline..."
	python main.py

notebook:
	@echo "Starting Jupyter notebook..."
	jupyter notebook notebooks/01_demo.ipynb

pre-commit-install:
	pre-commit install

pre-commit-run:
	pre-commit run --all-files

all: clean install-dev format lint test
	@echo "All checks passed successfully!"
