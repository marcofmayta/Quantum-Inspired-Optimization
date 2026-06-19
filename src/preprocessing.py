"""
Data preprocessing module for QUBO malware feature selection project.

This module handles data normalization, standardization, and train-test splitting.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split
from typing import Tuple, Optional


def standardize_features(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    method: str = "standard"
) -> Tuple[pd.DataFrame, pd.DataFrame, object]:
    """
    Standardize or normalize features using training data statistics.
    
    Parameters
    ----------
    X_train : pd.DataFrame
        Training features.
    X_test : pd.DataFrame
        Test features.
    method : str
        Normalization method: "standard" or "minmax".
    
    Returns
    -------
    Tuple[pd.DataFrame, pd.DataFrame, object]
        Standardized train features, test features, and scaler object.
    
    Raises
    ------
    ValueError
        If method is not recognized.
    """
    if method == "standard":
        scaler = StandardScaler()
    elif method == "minmax":
        scaler = MinMaxScaler()
    else:
        raise ValueError(f"Unknown scaling method: {method}")
    
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    X_train_scaled = pd.DataFrame(X_train_scaled, columns=X_train.columns, index=X_train.index)
    X_test_scaled = pd.DataFrame(X_test_scaled, columns=X_test.columns, index=X_test.index)
    
    print(f"Features scaled using {method} scaling")
    print(f"Train shape: {X_train_scaled.shape}, Test shape: {X_test_scaled.shape}")
    
    return X_train_scaled, X_test_scaled, scaler


def split_dataset(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
    stratify: bool = True
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Split dataset into training and testing sets with stratification.
    
    Parameters
    ----------
    X : pd.DataFrame
        Features.
    y : pd.Series
        Target variable.
    test_size : float
        Proportion of data for test set (0-1).
    random_state : int
        Random seed for reproducibility.
    stratify : bool
        Whether to use stratified split (maintains class distribution).
    
    Returns
    -------
    Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]
        X_train, X_test, y_train, y_test
    """
    stratify_param = y if stratify else None
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_param
    )
    
    print(f"Dataset split:")
    print(f"  Train: {X_train.shape[0]} samples ({X_train.shape[1]} features)")
    print(f"  Test: {X_test.shape[0]} samples ({X_test.shape[1]} features)")
    
    if stratify:
        print(f"Train class distribution: {dict(zip(*np.unique(y_train, return_counts=True)))}")
        print(f"Test class distribution: {dict(zip(*np.unique(y_test, return_counts=True)))}")
    
    return X_train, X_test, y_train, y_test


def handle_missing_values(
    X: pd.DataFrame,
    method: str = "drop"
) -> pd.DataFrame:
    """
    Handle missing values in the dataset.
    
    Parameters
    ----------
    X : pd.DataFrame
        Features with potential missing values.
    method : str
        Method to handle missing values: "drop" or "mean".
    
    Returns
    -------
    pd.DataFrame
        Dataset with missing values handled.
    """
    missing_count = X.isnull().sum().sum()
    
    if missing_count == 0:
        print("No missing values found")
        return X
    
    print(f"Found {missing_count} missing values")
    
    if method == "drop":
        X_clean = X.dropna()
        print(f"Dropped rows with missing values. Remaining: {X_clean.shape[0]} samples")
    elif method == "mean":
        X_clean = X.fillna(X.mean())
        print("Filled missing values with mean")
    else:
        raise ValueError(f"Unknown method: {method}")
    
    return X_clean


def remove_constant_features(X: pd.DataFrame) -> Tuple[pd.DataFrame, list]:
    """
    Remove features with zero variance (constant values).
    
    Parameters
    ----------
    X : pd.DataFrame
        Features.
    
    Returns
    -------
    Tuple[pd.DataFrame, list]
        Features without constant features and list of removed feature names.
    """
    constant_features = X.columns[X.var() == 0].tolist()
    
    if constant_features:
        print(f"Removing {len(constant_features)} constant features: {constant_features}")
        X_clean = X.drop(columns=constant_features)
    else:
        print("No constant features found")
        X_clean = X.copy()
    
    return X_clean, constant_features


def get_preprocessing_info(X_train: pd.DataFrame, X_test: pd.DataFrame) -> dict:
    """
    Get statistics about preprocessed data.
    
    Parameters
    ----------
    X_train : pd.DataFrame
        Training features.
    X_test : pd.DataFrame
        Test features.
    
    Returns
    -------
    dict
        Preprocessing statistics.
    """
    return {
        "train_shape": X_train.shape,
        "test_shape": X_test.shape,
        "train_mean": X_train.mean().mean(),
        "train_std": X_train.std().mean(),
        "test_mean": X_test.mean().mean(),
        "test_std": X_test.std().mean()
    }
