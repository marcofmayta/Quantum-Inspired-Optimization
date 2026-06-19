# Contributing to QUBO Malware Feature Selection

Thank you for your interest in contributing! This document provides guidelines and instructions for contributing to the project.

## Code of Conduct

- Be respectful and inclusive
- Focus on constructive feedback
- Respect diverse perspectives and experiences

## Getting Started

### 1. Fork and Clone

```bash
git clone https://github.com/your-username/qubo-malware-feature-selection.git
cd qubo-malware-feature-selection
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install Development Dependencies

```bash
pip install -r requirements.txt
pip install -r requirements-dev.txt
```

### 4. Setup Pre-commit Hooks

```bash
pre-commit install
```

## Development Workflow

### Code Style

We enforce code quality through:

- **Black**: Code formatting (line length: 100)
- **isort**: Import organization
- **Flake8**: Linting
- **mypy**: Type checking

### Format Your Code

```bash
# Format with Black
black src/ main.py

# Sort imports
isort src/ main.py

# Check linting
flake8 src/ main.py

# Type check
mypy src/ main.py
```

### Run Tests

```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=src --cov-report=html
```

### Git Workflow

1. **Create a feature branch**:
   ```bash
   git checkout -b feature/your-feature-name
   ```

2. **Make your changes**:
   - Keep commits atomic and well-documented
   - Follow the code style guidelines
   - Add tests for new functionality

3. **Pre-commit checks**:
   ```bash
   # This runs automatically on git commit
   # Fix any issues before pushing
   ```

4. **Push and create Pull Request**:
   ```bash
   git push origin feature/your-feature-name
   ```

## Pull Request Guidelines

1. **PR Title**: Be descriptive and use present tense
   - ✅ Good: "Add QUBO solver for feature selection"
   - ❌ Bad: "fixed stuff"

2. **PR Description**: Include:
   - Motivation for the change
   - What was changed and why
   - Testing performed
   - Related issues/PRs

3. **Commits**: Keep history clean
   - One feature per branch
   - Meaningful commit messages
   - Squash if necessary

4. **Documentation**: 
   - Update docstrings
   - Update README if needed
   - Add type hints

## Testing

### Writing Tests

- Place tests in `tests/` directory
- Name files as `test_*.py`
- Use descriptive test names
- Include docstrings

Example:

```python
def test_qubo_formulation_creates_valid_matrix() -> None:
    # Arrange
    selector = create_qubo_selector(X, importance)
    
    # Act
    Q, c, offset = selector.Q, selector.c, selector.offset
    
    # Assert
    assert Q.shape == (n_features, n_features)
    assert c.shape == (n_features,)
```

### Test Coverage

- Aim for >80% coverage
- Critical paths should be fully covered
- Report coverage with PR

## Documentation

### Docstrings

Use Google-style docstrings:

```python
def my_function(param1: str, param2: int) -> bool:
    """
    Brief description of what the function does.
    
    Longer description if needed. Can span multiple lines
    and provide more context.
    
    Parameters
    ----------
    param1 : str
        Description of param1.
    param2 : int
        Description of param2.
    
    Returns
    -------
    bool
        Description of return value.
    
    Raises
    ------
    ValueError
        When specific condition occurs.
    
    Examples
    --------
    >>> result = my_function("example", 42)
    >>> print(result)
    True
    """
    pass
```

## Reporting Issues

When reporting bugs:

1. **Title**: Concise description
2. **Environment**: Python version, OS, packages
3. **Reproduction Steps**: Minimal reproducible example
4. **Expected vs Actual**: What should happen vs what does
5. **Error Messages**: Full traceback if applicable

## Feature Requests

When proposing features:

1. **Motivation**: Why is this needed?
2. **Use Cases**: How would it be used?
3. **Implementation Ideas**: How could it work?
4. **Alternatives**: What else could address this?

## Project Structure Reference

```
src/
├── data_loader.py         # Data loading logic
├── preprocessing.py       # Data preprocessing
├── train_baseline.py      # Baseline models
├── qubo_builder.py        # QUBO formulation
├── qubo_solver.py         # QUBO solvers
├── evaluate.py            # Evaluation metrics
└── utils.py              # Utilities

tests/
├── test_data_preprocessing.py
├── test_qubo_builder.py
└── ...

notebooks/
└── 01_demo.ipynb          # Main demo
```

## CI/CD

Our project uses GitHub Actions:

- **Code Quality**: Black, isort, Flake8, mypy
- **Tests**: pytest with coverage
- **Security**: Bandit, Safety
- **Building**: Package building and artifact storage

All PRs must pass CI checks before merging.

## Questions?

- Check existing issues and discussions
- Ask in PR comments
- Open a discussion for general questions

## License

By contributing, you agree that your contributions will be licensed under the MIT License.

---

**Thank you for contributing!** 🎉
