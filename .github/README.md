# GitHub Configuration

This directory contains GitHub-specific configuration files.

## Workflows

### CI/CD Pipeline (`workflows/ci.yml`)

Automated testing and code quality checks on every push and pull request.

**Features:**
- Multi-version Python testing (3.8, 3.9, 3.10, 3.11)
- Code formatting checks (Black, isort)
- Linting (Flake8)
- Type checking (mypy)
- Security scanning (Bandit, Safety)
- Test execution with coverage reporting
- Artifact storage

**Triggers:**
- Push to `main` or `develop` branches
- Pull requests to `main` or `develop`

**Status Checks:**
- ✅ Code Quality
- ✅ Security Scan
- ✅ Build and Package

### Release Publishing (`workflows/publish.yml`)

Automatically publish packages to PyPI on GitHub releases.

**Features:**
- Package building
- PyPI upload
- Automatic versioning

**Triggers:**
- GitHub release creation
- Manual workflow dispatch

## Dependency Management (`dependabot.yml`)

Automated dependency updates through Dependabot.

**Features:**
- Weekly dependency checks
- Separate PRs for each update
- Automatic labeling

**Configured for:**
- Python dependencies (pip)
- GitHub Actions

## Usage

### View Workflow Results

1. Go to **Actions** tab in GitHub repository
2. Select workflow run
3. View logs for each job

### Local Testing

Run workflows locally (optional):

```bash
# Install act (run GitHub Actions locally)
brew install act

# Run CI workflow
act push -j code-quality
```

## Creating New Workflows

To add new workflows:

1. Create `.yml` file in `workflows/` directory
2. Define triggers (`on:`)
3. Define jobs and steps
4. Use existing GitHub Actions or custom scripts

Example:

```yaml
name: My Workflow
on: [push, pull_request]
jobs:
  my-job:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v3
      - name: Run command
        run: echo "Hello World"
```

## Secrets and Variables

For sensitive data:

1. Go to **Settings** → **Secrets and variables**
2. Add secrets (e.g., `PYPI_API_TOKEN`)
3. Reference in workflows: `${{ secrets.SECRET_NAME }}`

## Resources

- [GitHub Actions Documentation](https://docs.github.com/en/actions)
- [Dependabot Documentation](https://docs.github.com/en/code-security/dependabot)
- [Actions Marketplace](https://github.com/marketplace?type=actions)
