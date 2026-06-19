"""
QUBO builder module for feature selection in malware classification.

This module constructs a Quadratic Unconstrained Binary Optimization (QUBO) problem
for optimal feature selection based on feature importance and correlation.
"""

import numpy as np
import pandas as pd
from typing import Tuple, Dict, Optional


class QUBOFeatureSelector:
    """
    Build and solve QUBO problems for feature selection.
    
    The QUBO formulation:
        minimize: -alpha * importance + beta * redundancy + gamma * num_features
    
    Where:
        - x_i ∈ {0,1} indicates whether feature i is selected
        - importance: sum of feature importances for selected features
        - redundancy: correlation-based penalty for selected features
        - num_features: penalty for selecting too many features
    """
    
    def __init__(
        self,
        feature_names: list,
        feature_importance: np.ndarray,
        correlation_matrix: np.ndarray,
        alpha: float = 1.0,
        beta: float = 0.1,
        gamma: float = 0.05,
        target_num_features: Optional[int] = None
    ):
        """
        Initialize QUBO feature selector.
        
        Parameters
        ----------
        feature_names : list
            Names of all features.
        feature_importance : np.ndarray
            Importance score for each feature.
        correlation_matrix : np.ndarray
            Pairwise correlation matrix between features.
        alpha : float
            Weight for importance term (higher = prefer important features).
        beta : float
            Weight for redundancy term (higher = penalize correlated features).
        gamma : float
            Weight for size term (higher = prefer fewer features).
        target_num_features : Optional[int]
            Target number of features. If None, no specific target.
        """
        self.feature_names = feature_names
        self.n_features = len(feature_names)
        self.feature_importance = np.array(feature_importance)
        self.correlation_matrix = np.array(correlation_matrix)
        
        # Normalize importance scores
        if self.feature_importance.max() > 0:
            self.feature_importance = (self.feature_importance / 
                                       self.feature_importance.max())
        
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.target_num_features = target_num_features
        
        # Will be populated when building QUBO
        self.Q = None
        self.c = None
        self.offset = 0.0
    
    def build_qubo(self) -> Tuple[np.ndarray, np.ndarray, float]:
        """
        Build the QUBO matrix and linear term.
        
        The QUBO formulation uses:
        E(x) = x^T Q x + c^T x + offset
        
        Returns
        -------
        Tuple[np.ndarray, np.ndarray, float]
            Q matrix (quadratic terms), c vector (linear terms), offset
        """
        # Initialize Q matrix and linear term
        Q = np.zeros((self.n_features, self.n_features))
        c = np.zeros(self.n_features)
        
        # Linear term: importance (negative because we maximize)
        c = -self.alpha * self.feature_importance
        
        # Add size penalty (gamma term for diagonal)
        np.fill_diagonal(Q, self.gamma)
        
        # Quadratic term: correlation-based redundancy penalty
        # Penalize selecting features that are highly correlated
        for i in range(self.n_features):
            for j in range(i + 1, self.n_features):
                # Correlation penalty: high correlation = high penalty
                correlation_penalty = self.beta * np.abs(self.correlation_matrix[i, j])
                Q[i, j] = correlation_penalty
                Q[j, i] = correlation_penalty
        
        # Store for later use
        self.Q = Q
        self.c = c
        self.offset = 0.0
        
        print(f"QUBO built successfully:")
        print(f"  Number of features: {self.n_features}")
        print(f"  Alpha (importance weight): {self.alpha}")
        print(f"  Beta (redundancy weight): {self.beta}")
        print(f"  Gamma (size weight): {self.gamma}")
        
        return Q, c, self.offset
    
    def evaluate_solution(self, x: np.ndarray) -> float:
        """
        Evaluate the objective value for a given solution.
        
        Parameters
        ----------
        x : np.ndarray
            Binary vector where x_i = 1 means feature i is selected.
        
        Returns
        -------
        float
            Objective value.
        """
        if self.Q is None or self.c is None:
            raise ValueError("QUBO not built. Call build_qubo() first.")
        
        x = np.array(x, dtype=float)
        energy = x.T @ self.Q @ x + self.c.T @ x + self.offset
        return float(energy)
    
    def get_selected_features(self, x: np.ndarray) -> list:
        """
        Get names of selected features from a solution.
        
        Parameters
        ----------
        x : np.ndarray
            Binary vector.
        
        Returns
        -------
        list
            Names of selected features.
        """
        selected_indices = np.where(x > 0.5)[0]
        return [self.feature_names[i] for i in selected_indices]
    
    def get_qubo_info(self) -> Dict:
        """Get information about the QUBO problem."""
        if self.Q is None:
            return {"status": "QUBO not built"}
        
        return {
            "n_features": self.n_features,
            "alpha": self.alpha,
            "beta": self.beta,
            "gamma": self.gamma,
            "q_matrix_shape": self.Q.shape,
            "c_vector_shape": self.c.shape,
            "target_features": self.target_num_features
        }


def compute_feature_correlation(X: pd.DataFrame) -> np.ndarray:
    """
    Compute pairwise correlation matrix between features.
    
    Parameters
    ----------
    X : pd.DataFrame
        Feature matrix.
    
    Returns
    -------
    np.ndarray
        Correlation matrix.
    """
    correlation = X.corr().values
    # Handle NaN values that might appear in correlation matrix
    correlation = np.nan_to_num(correlation, nan=0.0)
    return correlation


def normalize_importance(importance: np.ndarray) -> np.ndarray:
    """
    Normalize feature importance to [0, 1] range.
    
    Parameters
    ----------
    importance : np.ndarray
        Feature importance values.
    
    Returns
    -------
    np.ndarray
        Normalized importance values.
    """
    max_val = importance.max()
    if max_val > 0:
        return importance / max_val
    return importance


def create_qubo_selector(
    X_train: pd.DataFrame,
    feature_importance: np.ndarray,
    alpha: float = 1.0,
    beta: float = 0.1,
    gamma: float = 0.05,
    target_num_features: Optional[int] = None
) -> QUBOFeatureSelector:
    """
    Create a QUBO feature selector from training data and importance scores.
    
    Parameters
    ----------
    X_train : pd.DataFrame
        Training features.
    feature_importance : np.ndarray
        Feature importance scores.
    alpha : float
        Weight for importance term.
    beta : float
        Weight for redundancy term.
    gamma : float
        Weight for size term.
    target_num_features : Optional[int]
        Target number of features.
    
    Returns
    -------
    QUBOFeatureSelector
        Initialized QUBO selector.
    """
    correlation_matrix = compute_feature_correlation(X_train)
    
    selector = QUBOFeatureSelector(
        feature_names=list(X_train.columns),
        feature_importance=feature_importance,
        correlation_matrix=correlation_matrix,
        alpha=alpha,
        beta=beta,
        gamma=gamma,
        target_num_features=target_num_features
    )
    
    selector.build_qubo()
    return selector
