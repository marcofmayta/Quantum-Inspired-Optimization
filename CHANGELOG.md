# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2026-06-19

### Added

- Initial release of QUBO-based malware feature selection project
- Core modules:
  - `data_loader.py`: Dataset loading and synthetic generation
  - `preprocessing.py`: Data preprocessing and standardization
  - `train_baseline.py`: Baseline model training (LR, RF, XGBoost)
  - `qubo_builder.py`: QUBO matrix construction
  - `qubo_solver.py`: Greedy and Simulated Annealing solvers
  - `evaluate.py`: Model evaluation and comparison
  - `utils.py`: Visualization utilities

- Main pipeline script (`main.py`)
- Interactive Jupyter notebook (`notebooks/01_demo.ipynb`)
- Comprehensive documentation:
  - README.md with installation and usage instructions
  - paper/draft.md with academic paper structure
  - CONTRIBUTING.md with contribution guidelines

- Development and testing infrastructure:
  - `.gitignore` for version control
  - `pyproject.toml` with project configuration
  - `requirements.txt` and `requirements-dev.txt`
  - `.pre-commit-config.yaml` for git hooks
  - `.flake8` and `.bandit` configuration files
  - GitHub Actions CI/CD pipeline
  - Makefile for common commands
  - pytest-based test suite

- Code quality tools:
  - Black for code formatting
  - isort for import sorting
  - Flake8 for linting
  - mypy for type checking
  - pytest for testing
  - bandit for security scanning

### Features

- **QUBO Formulation**: Combines importance, redundancy, and size terms
- **Multiple Solvers**: Greedy and Simulated Annealing implementations
- **Multiple Classifiers**: Logistic Regression, Random Forest, XGBoost
- **Comprehensive Metrics**: Accuracy, Precision, Recall, F1, ROC-AUC, MCC
- **Visualization**: Confusion matrices, feature importance, metrics comparison
- **Reproducibility**: Fixed random seeds, stratified splitting
- **Documentation**: Full docstrings and type hints

### Technical Details

- Python 3.8+ support
- Modular architecture for extensibility
- Quantum-ready QUBO formulation (compatible with D-Wave, IBM Quantum)
- Production-ready code with error handling

## Future Releases

### Planned for v1.1.0

- [ ] Real malware dataset integration (EMBER)
- [ ] Comparison with other feature selection methods (RFE, LASSO)
- [ ] GPU acceleration for large-scale problems
- [ ] Extended documentation and tutorials

### Planned for v2.0.0

- [ ] D-Wave quantum annealer integration
- [ ] IBM Quantum integration
- [ ] Multiclass malware classification
- [ ] Online learning capabilities
- [ ] PyPI package distribution

---

**Maintainers**: ML & Cybersecurity Research Team
**License**: MIT
