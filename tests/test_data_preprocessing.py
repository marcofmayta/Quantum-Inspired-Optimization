import sys
import os
import pytest
import numpy as np
import pandas as pd

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from data_loader import load_or_create_dataset, get_dataset_info
from preprocessing import split_dataset, standardize_features


class TestDataLoading:
    """Test cases for data loading functionality."""

    def test_synthetic_dataset_generation(self) -> None:
        """Test synthetic dataset generation."""
        X, y = load_or_create_dataset(
            raw_data_path="/tmp/nonexistent_path_12345.csv",
            n_samples=100,
            n_features=20,
            n_informative=10,
            random_state=42
        )
        
        assert X.shape[0] == 100
        assert X.shape[1] == 20
        assert len(y) == 100
        assert set(np.unique(y)) == {0, 1}

    def test_dataset_info(self) -> None:
        """Test dataset information extraction."""
        X, y = load_or_create_dataset(
            raw_data_path="/tmp/nonexistent_path_12345.csv",
            n_samples=50,
            n_features=10,
            random_state=42
        )
        
        info = get_dataset_info(X, y)
        
        assert info['n_samples'] == 50
        assert info['n_features'] == 10
        assert info['n_classes'] == 2
        assert info['missing_values'] == 0


class TestPreprocessing:
    """Test cases for preprocessing functionality."""

    def test_train_test_split(self) -> None:
        """Test train-test split with stratification."""
        X, y = load_or_create_dataset(
            raw_data_path="/tmp/nonexistent_path_12345.csv",
            n_samples=100,
            n_features=20,
            random_state=42
        )
        
        X_train, X_test, y_train, y_test = split_dataset(
            X, y, test_size=0.2, stratify=True
        )
        
        assert X_train.shape[0] == 80
        assert X_test.shape[0] == 20
        assert len(y_train) == 80
        assert len(y_test) == 20

    def test_feature_standardization(self) -> None:
        """Test feature standardization."""
        X, y = load_or_create_dataset(
            raw_data_path="/tmp/nonexistent_path_12345.csv",
            n_samples=100,
            n_features=20,
            random_state=42
        )
        
        X_train, X_test, _ = split_dataset(X, y, test_size=0.2)
        X_train_scaled, X_test_scaled, scaler = standardize_features(
            X_train, X_test, method="standard"
        )
        
        # Check standardization
        assert np.abs(X_train_scaled.mean().mean()) < 0.1
        assert np.abs(X_train_scaled.std().mean() - 1.0) < 0.1
        assert X_train_scaled.shape == X_train.shape
        assert X_test_scaled.shape == X_test.shape
