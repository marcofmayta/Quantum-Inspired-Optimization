"""
Baseline training module for QUBO malware feature selection project.

This module trains baseline classifiers on all available features.
Supports: Logistic Regression, Random Forest, and XGBoost (if available).
"""

import pandas as pd
import numpy as np
import time
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, matthews_corrcoef,
    confusion_matrix, classification_report
)
from typing import Dict, Tuple, Optional, List


# Try to import XGBoost
try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False


class BaselineClassifier:
    """Wrapper for baseline classifiers with unified interface."""
    
    def __init__(self, model_name: str = "random_forest", random_state: int = 42):
        """
        Initialize baseline classifier.
        
        Parameters
        ----------
        model_name : str
            Model to use: "logistic_regression", "random_forest", or "xgboost".
        random_state : int
            Random seed for reproducibility.
        """
        self.model_name = model_name
        self.random_state = random_state
        self.model = None
        self.training_time = None
        self.feature_names = None
        
        if model_name == "logistic_regression":
            self.model = LogisticRegression(
                random_state=random_state,
                max_iter=1000,
                n_jobs=-1
            )
        elif model_name == "random_forest":
            self.model = RandomForestClassifier(
                n_estimators=100,
                random_state=random_state,
                n_jobs=-1,
                verbose=0
            )
        elif model_name == "xgboost":
            if not XGBOOST_AVAILABLE:
                raise ImportError("XGBoost not installed. Use pip install xgboost")
            self.model = xgb.XGBClassifier(
                n_estimators=100,
                random_state=random_state,
                verbosity=0,
                n_jobs=-1
            )
        else:
            raise ValueError(f"Unknown model: {model_name}")
    
    def train(self, X_train: pd.DataFrame, y_train: pd.Series) -> None:
        """
        Train the model.
        
        Parameters
        ----------
        X_train : pd.DataFrame
            Training features.
        y_train : pd.Series
            Training labels.
        """
        print(f"Training {self.model_name} on {X_train.shape[1]} features...")
        self.feature_names = X_train.columns.tolist()
        
        start_time = time.time()
        self.model.fit(X_train, y_train)
        self.training_time = time.time() - start_time
        
        print(f"Training completed in {self.training_time:.4f} seconds")
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Make predictions."""
        return self.model.predict(X)
    
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Get prediction probabilities."""
        if not hasattr(self.model, 'predict_proba'):
            raise AttributeError(f"{self.model_name} does not support predict_proba")
        return self.model.predict_proba(X)
    
    def get_feature_importance(self) -> pd.Series:
        """
        Get feature importance scores.
        
        Returns
        -------
        pd.Series
            Feature importance values indexed by feature names.
        """
        if self.model_name == "logistic_regression":
            # Use absolute coefficients as importance
            importance = np.abs(self.model.coef_[0])
        elif self.model_name == "random_forest":
            importance = self.model.feature_importances_
        elif self.model_name == "xgboost":
            importance = self.model.feature_importances_
        else:
            raise ValueError(f"Unknown model: {self.model_name}")
        
        return pd.Series(importance, index=self.feature_names)


def train_baseline_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    models: Optional[List[str]] = None,
    random_state: int = 42
) -> Dict[str, BaselineClassifier]:
    """
    Train multiple baseline classifiers.
    
    Parameters
    ----------
    X_train : pd.DataFrame
        Training features.
    y_train : pd.Series
        Training labels.
    models : Optional[List[str]]
        List of model names. If None, uses default set.
    random_state : int
        Random seed.
    
    Returns
    -------
    Dict[str, BaselineClassifier]
        Dictionary of trained classifiers.
    """
    if models is None:
        models = ["logistic_regression", "random_forest"]
        if XGBOOST_AVAILABLE:
            models.append("xgboost")
    
    trained_models = {}
    for model_name in models:
        try:
            print(f"\n--- Training {model_name} ---")
            classifier = BaselineClassifier(model_name, random_state)
            classifier.train(X_train, y_train)
            trained_models[model_name] = classifier
        except Exception as e:
            print(f"Error training {model_name}: {e}")
    
    return trained_models


def evaluate_classifier(
    classifier: BaselineClassifier,
    X_test: pd.DataFrame,
    y_test: pd.Series
) -> Dict[str, float]:
    """
    Evaluate classifier on test set.
    
    Parameters
    ----------
    classifier : BaselineClassifier
        Trained classifier.
    X_test : pd.DataFrame
        Test features.
    y_test : pd.Series
        Test labels.
    
    Returns
    -------
    Dict[str, float]
        Dictionary of evaluation metrics.
    """
    y_pred = classifier.predict(X_test)
    y_proba = classifier.predict_proba(X_test)[:, 1]
    
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1_score": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_proba),
        "mcc": matthews_corrcoef(y_test, y_pred)
    }
    
    return metrics


def evaluate_multiple_classifiers(
    classifiers: Dict[str, BaselineClassifier],
    X_test: pd.DataFrame,
    y_test: pd.Series
) -> pd.DataFrame:
    """
    Evaluate multiple classifiers and return comparison.
    
    Parameters
    ----------
    classifiers : Dict[str, BaselineClassifier]
        Dictionary of trained classifiers.
    X_test : pd.DataFrame
        Test features.
    y_test : pd.Series
        Test labels.
    
    Returns
    -------
    pd.DataFrame
        Evaluation metrics for all classifiers.
    """
    results = {}
    
    for model_name, classifier in classifiers.items():
        print(f"\nEvaluating {model_name}...")
        metrics = evaluate_classifier(classifier, X_test, y_test)
        results[model_name] = metrics
    
    return pd.DataFrame(results).T


def get_baseline_feature_importance(
    classifiers: Dict[str, BaselineClassifier]
) -> pd.DataFrame:
    """
    Get feature importance from trained classifiers.
    
    Parameters
    ----------
    classifiers : Dict[str, BaselineClassifier]
        Dictionary of trained classifiers.
    
    Returns
    -------
    pd.DataFrame
        Feature importance scores from different models.
    """
    importance_dict = {}
    
    for model_name, classifier in classifiers.items():
        try:
            importance = classifier.get_feature_importance()
            importance_dict[model_name] = importance
        except Exception as e:
            print(f"Could not get feature importance from {model_name}: {e}")
    
    return pd.DataFrame(importance_dict)


def get_confusion_matrices(
    classifiers: Dict[str, BaselineClassifier],
    X_test: pd.DataFrame,
    y_test: pd.Series
) -> Dict[str, np.ndarray]:
    """
    Get confusion matrices for all classifiers.
    
    Parameters
    ----------
    classifiers : Dict[str, BaselineClassifier]
        Dictionary of trained classifiers.
    X_test : pd.DataFrame
        Test features.
    y_test : pd.Series
        Test labels.
    
    Returns
    -------
    Dict[str, np.ndarray]
        Confusion matrices indexed by model name.
    """
    matrices = {}
    
    for model_name, classifier in classifiers.items():
        y_pred = classifier.predict(X_test)
        matrices[model_name] = confusion_matrix(y_test, y_pred)
    
    return matrices
