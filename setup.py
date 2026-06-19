"""Setup configuration for QUBO malware feature selection package."""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="qubo-malware-feature-selection",
    version="1.0.0",
    author="Marco Mayta",
    author_email="marcofmayta@gmail.com",
    description="QUBO-based Feature Selection for Malware Classification",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/your-org/qubo-malware-feature-selection",
    packages=find_packages(include=["src", "src.*"]),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Security",
    ],
    python_requires=">=3.8",
    install_requires=requirements,
    extras_require={
        "dev": [
            "black>=21.0.0",
            "flake8>=3.9.0",
            "flake8-docstrings>=1.6.0",
            "isort>=5.9.0",
            "mypy>=0.900",
            "pytest>=6.0.0",
            "pytest-cov>=2.12.0",
            "bandit>=1.7.0",
        ],
        "test": [
            "pytest>=6.0.0",
            "pytest-cov>=2.12.0",
        ],
        "docs": [
            "sphinx>=4.0.0",
            "sphinx-rtd-theme>=1.0.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "qubo-malware=main:main",
        ],
    },
)
