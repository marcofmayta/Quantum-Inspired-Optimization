"""
Data loading module for QUBO malware feature selection project.

This module handles loading and creating datasets for the malware classification task.
It supports both loading from CSV files and generating synthetic datasets.
"""

import os
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from typing import Tuple, Optional


def load_or_create_dataset(
    raw_data_path: str = "data/raw/malware.csv",
    n_samples: int = 1000,
    n_features: int = 40,
    n_informative: int = 20,
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Load dataset from CSV file or generate synthetic dataset if file doesn't exist.
    
    Parameters
    ----------
    raw_data_path : str
        Path to the CSV file containing the malware dataset.
    n_samples : int
        Number of samples for synthetic dataset generation.
    n_features : int
        Number of features for synthetic dataset.
    n_informative : int
        Number of informative features for synthetic dataset.
    random_state : int
        Random seed for reproducibility.
    
    Returns
    -------
    Tuple[pd.DataFrame, pd.Series]
        Features dataframe and target series.
    
    Raises
    ------
    FileNotFoundError
        If CSV file is corrupted or unreadable.
    """
    np.random.seed(random_state)
    
    if os.path.exists(raw_data_path):
        print(f"Loading dataset from {raw_data_path}...")
        try:
            df = pd.read_csv(raw_data_path)
            
            # Assume last column is the target variable
            if 'label' in df.columns:
                y = df['label']
                X = df.drop(columns=['label'])
            else:
                y = df.iloc[:, -1]
                X = df.iloc[:, :-1]
            
            print(f"Dataset loaded successfully: {X.shape[0]} samples, {X.shape[1]} features")
            return X, y
        
        except Exception as e:
            raise FileNotFoundError(f"Error reading CSV file: {e}")
    
    else:
        print(f"CSV file not found at {raw_data_path}")
        print(f"Generating synthetic malware dataset: {n_samples} samples, {n_features} features...")
        
        X_array, y_array = make_classification(
            n_samples=n_samples,
            n_features=n_features,
            n_informative=n_informative,
            n_redundant=max(0, n_features - n_informative - 5),
            n_repeated=0,
            n_classes=2,
            random_state=random_state,
            shuffle=False
        )
        
        # Create feature names
        feature_names = [f"feature_{i}" for i in range(n_features)]
        
        # Convert to DataFrame
        X = pd.DataFrame(X_array, columns=feature_names)
        y = pd.Series(y_array, name='label')
        
        print(f"Synthetic dataset created: {X.shape[0]} samples, {X.shape[1]} features")
        print(f"Class distribution: {np.bincount(y_array)}")
        
        return X, y


def save_dataset(
    X: pd.DataFrame,
    y: pd.Series,
    save_path: str = "data/raw/malware.csv"
) -> None:
    """
    Save dataset to CSV file.
    
    Parameters
    ----------
    X : pd.DataFrame
        Features dataframe.
    y : pd.Series
        Target series.
    save_path : str
        Path where to save the dataset.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    df = X.copy()
    df['label'] = y
    df.to_csv(save_path, index=False)
    print(f"Dataset saved to {save_path}")


def get_dataset_info(X: pd.DataFrame, y: pd.Series) -> dict:
    """
    Get basic statistical information about the dataset.
    
    Parameters
    ----------
    X : pd.DataFrame
        Features dataframe.
    y : pd.Series
        Target series.
    
    Returns
    -------
    dict
        Dictionary containing dataset statistics.
    """
    return {
        "n_samples": X.shape[0],
        "n_features": X.shape[1],
        "feature_names": list(X.columns),
        "n_classes": len(np.unique(y)),
        "class_distribution": dict(zip(*np.unique(y, return_counts=True))),
        "feature_dtypes": X.dtypes.to_dict(),
        "missing_values": X.isnull().sum().sum()
    }
