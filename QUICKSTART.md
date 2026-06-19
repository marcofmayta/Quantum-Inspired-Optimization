"""Quick setup and development guide for QUBO malware feature selection."""

# Quick Setup Guide

## 1. Clone and Install

```bash
git clone https://github.com/your-org/qubo-malware-feature-selection.git
cd qubo-malware-feature-selection
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## 2. Setup Pre-commit Hooks (Recommended)

```bash
pip install pre-commit
pre-commit install
```

This ensures code quality checks run automatically on every commit.

## 3. Run Development Commands

Using Make (if installed):

```bash
make help           # Show all available commands
make format         # Format code
make lint           # Check code quality
make test           # Run tests
make test-cov       # Run tests with coverage
```

Without Make, use pip directly:

```bash
# Install dev dependencies
pip install -r requirements-dev.txt

# Format and check
black src/ main.py
isort src/ main.py
flake8 src/ main.py
mypy src/ main.py

# Run tests
pytest tests/ -v --cov=src
```

## 4. Code Quality Tools Included

| Tool | Purpose | Config |
|------|---------|--------|
| **Black** | Code formatter | pyproject.toml |
| **isort** | Import sorter | pyproject.toml |
| **Flake8** | Linter | .flake8 |
| **mypy** | Type checker | pyproject.toml |
| **pytest** | Test runner | pyproject.toml |
| **bandit** | Security scanner | .bandit |
| **pre-commit** | Git hooks | .pre-commit-config.yaml |

## 5. Run the Pipeline

```bash
# Run complete pipeline
python main.py

# Or using Make
make run

# Run in Jupyter
jupyter notebook notebooks/01_demo.ipynb
```

## 6. GitHub Actions CI/CD

The project includes automated workflows:

- **CI Pipeline** (`.github/workflows/ci.yml`):
  - Code quality checks (Black, isort, Flake8, mypy)
  - Security scans (Bandit, Safety)
  - Test execution with coverage
  - Runs on: Python 3.8, 3.9, 3.10, 3.11

- **Release Publishing** (`.github/workflows/publish.yml`):
  - Automatic PyPI publishing
  - Triggered on GitHub releases

- **Dependency Management** (`.github/dependabot.yml`):
  - Automated dependency updates
  - Weekly check for new versions

## 7. Project Files Structure

**Configuration Files:**
```
.gitignore                  # Git ignore rules
.flake8                     # Flake8 linter config
.bandit                     # Bandit security config
.pre-commit-config.yaml     # Pre-commit hooks
pyproject.toml              # Tool configurations (Black, isort, mypy, pytest)
setup.py                    # Package installation
```

**GitHub Workflows:**
```
.github/workflows/ci.yml        # Continuous Integration
.github/workflows/publish.yml    # Release publishing
.github/dependabot.yml          # Dependency updates
```

**Development:**
```
requirements.txt            # Production dependencies
requirements-dev.txt        # Development dependencies
Makefile                    # Common commands
tests/                      # Test suite
CONTRIBUTING.md             # Contribution guidelines
CHANGELOG.md                # Version history
```

## 8. Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for:
- Code style guidelines
- Testing requirements
- Pull request process
- Issue reporting

## 9. Type Hints

All functions include type hints for better IDE support:

```python
def my_function(x: np.ndarray, y: pd.Series) -> Dict[str, float]:
    """Function with type hints."""
    pass
```

Run type checking:
```bash
mypy src/ main.py
```

## 10. Testing

Write tests in `tests/` directory:

```python
def test_my_feature() -> None:
    """Test description."""
    # Arrange
    # Act
    # Assert
```

Run tests:
```bash
pytest tests/ -v              # Verbose
pytest tests/ --cov=src       # With coverage
```

---

**For full documentation, see:**
- [README.md](README.md) - Project overview
- [CONTRIBUTING.md](CONTRIBUTING.md) - Contribution guidelines
- [paper/draft.md](paper/draft.md) - Academic paper
