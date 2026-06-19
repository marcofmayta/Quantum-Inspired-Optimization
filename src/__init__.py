"""
QUBO Malware Feature Selection package.

A comprehensive pipeline for binary malware classification using
Quadratic Unconstrained Binary Optimization (QUBO) for feature selection.
"""

__version__ = "1.0.0"
__author__ = "Marco Mayta"

# Package initialization - imports handled at module level
# to avoid circular dependencies and relative import issues

__all__ = [
    'data_loader',
    'preprocessing',
    'train_baseline',
    'qubo_builder',
    'qubo_solver',
    'evaluate',
    'utils'
]
