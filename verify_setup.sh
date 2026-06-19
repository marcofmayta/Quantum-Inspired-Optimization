#!/bin/bash

# Project Setup Verification Script

echo "================================================"
echo "QUBO Malware Feature Selection"
echo "Setup Verification"
echo "================================================"
echo ""

# Check Python version
echo "✓ Python version:"
python --version
echo ""

# Check virtual environment
if [[ "$VIRTUAL_ENV" != "" ]]; then
    echo "✓ Virtual environment: $(basename $VIRTUAL_ENV)"
else
    echo "⚠ Virtual environment: Not activated (recommended to activate)"
fi
echo ""

# Check dependencies
echo "✓ Checking dependencies..."
python -c "import numpy; print(f'  - numpy {numpy.__version__}')"
python -c "import pandas; print(f'  - pandas {pandas.__version__}')"
python -c "import sklearn; print(f'  - scikit-learn {sklearn.__version__}')"
python -c "import matplotlib; print(f'  - matplotlib {matplotlib.__version__}')"
python -c "import xgboost; print(f'  - xgboost {xgboost.__version__}')" 2>/dev/null || echo "  - xgboost: not installed (optional)"
echo ""

# Check development tools
echo "✓ Checking development tools..."
black --version 2>/dev/null || echo "  - black: not installed"
isort --version 2>/dev/null || echo "  - isort: not installed"
flake8 --version 2>/dev/null | head -1 || echo "  - flake8: not installed"
mypy --version 2>/dev/null || echo "  - mypy: not installed"
pytest --version 2>/dev/null || echo "  - pytest: not installed"
echo ""

# Check project structure
echo "✓ Checking project structure..."
dirs=(
    "src"
    "notebooks"
    "data/raw"
    "data/processed"
    "outputs/metrics"
    "outputs/figures"
    "paper"
    "tests"
    ".github/workflows"
)

for dir in "${dirs[@]}"; do
    if [ -d "$dir" ]; then
        echo "  ✓ $dir"
    else
        echo "  ✗ $dir (missing)"
    fi
done
echo ""

# Check main files
echo "✓ Checking main files..."
files=(
    "main.py"
    "README.md"
    "requirements.txt"
    "requirements-dev.txt"
    "pyproject.toml"
    "setup.py"
    ".gitignore"
    ".flake8"
    ".bandit"
    ".pre-commit-config.yaml"
    "CONTRIBUTING.md"
    "CHANGELOG.md"
    "QUICKSTART.md"
    "Makefile"
)

for file in "${files[@]}"; do
    if [ -f "$file" ]; then
        echo "  ✓ $file"
    else
        echo "  ✗ $file (missing)"
    fi
done
echo ""

# Check GitHub workflows
echo "✓ Checking GitHub workflows..."
workflows=(
    ".github/workflows/ci.yml"
    ".github/workflows/publish.yml"
    ".github/dependabot.yml"
)

for workflow in "${workflows[@]}"; do
    if [ -f "$workflow" ]; then
        echo "  ✓ $workflow"
    else
        echo "  ✗ $workflow (missing)"
    fi
done
echo ""

echo "================================================"
echo "Setup verification complete!"
echo "================================================"
echo ""
echo "Next steps:"
echo "1. Install development tools: pip install -r requirements-dev.txt"
echo "2. Setup pre-commit hooks: pre-commit install"
echo "3. Run tests: pytest tests/ -v"
echo "4. See QUICKSTART.md for more commands"
echo ""
