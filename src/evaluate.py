"""
Evaluation module for comparing baseline and QUBO-optimized models.

This module provides utilities for comparing model performance and feature selections.
"""

import pandas as pd
import numpy as np
from typing import Dict, Tuple
import os


class ModelComparator:
    """Compare performance of models trained with different feature sets."""
    
    def __init__(self, output_dir: str = "outputs"):
        """
        Initialize comparator.
        
        Parameters
        ----------
        output_dir : str
            Directory to save comparison results.
        """
        self.output_dir = output_dir
        self.baseline_metrics = None
        self.qubo_metrics = None
        self.comparison_df = None
    
    def add_baseline_metrics(self, metrics_dict: Dict[str, float]) -> None:
        """
        Add baseline model metrics.
        
        Parameters
        ----------
        metrics_dict : Dict[str, float]
            Dictionary of metric names and values.
        """
        self.baseline_metrics = metrics_dict.copy()
    
    def add_qubo_metrics(self, metrics_dict: Dict[str, float]) -> None:
        """
        Add QUBO-optimized model metrics.
        
        Parameters
        ----------
        metrics_dict : Dict[str, float]
            Dictionary of metric names and values.
        """
        self.qubo_metrics = metrics_dict.copy()
    
    def create_comparison(self) -> pd.DataFrame:
        """
        Create comparison dataframe.
        
        Returns
        -------
        pd.DataFrame
            Comparison table with baseline and QUBO metrics.
        """
        if self.baseline_metrics is None or self.qubo_metrics is None:
            raise ValueError("Both baseline and QUBO metrics must be set")
        
        comparison_data = {
            "Baseline": self.baseline_metrics,
            "QUBO": self.qubo_metrics
        }
        
        self.comparison_df = pd.DataFrame(comparison_data)
        
        # Add difference column
        self.comparison_df["Difference"] = (
            self.comparison_df["QUBO"] - self.comparison_df["Baseline"]
        )
        
        # Add percent change column
        self.comparison_df["% Change"] = (
            (self.comparison_df["Difference"] / self.comparison_df["Baseline"] * 100)
            .replace([np.inf, -np.inf], 0)
        )
        
        return self.comparison_df
    
    def save_comparison(self, filename: str = "metrics_comparison.csv") -> None:
        """
        Save comparison to CSV file.
        
        Parameters
        ----------
        filename : str
            Output filename.
        """
        if self.comparison_df is None:
            self.create_comparison()
        
        filepath = os.path.join(self.output_dir, "metrics", filename)
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        self.comparison_df.to_csv(filepath)
        print(f"Comparison saved to {filepath}")
    
    def print_comparison(self) -> None:
        """Print comparison in a readable format."""
        if self.comparison_df is None:
            self.create_comparison()
        
        print("\n" + "="*70)
        print("MODEL PERFORMANCE COMPARISON")
        print("="*70)
        print(self.comparison_df.round(4).to_string())
        print("="*70)


def compute_feature_reduction(
    n_baseline_features: int,
    n_selected_features: int
) -> Dict[str, float]:
    """
    Compute feature reduction statistics.
    
    Parameters
    ----------
    n_baseline_features : int
        Number of features in baseline model.
    n_selected_features : int
        Number of features in QUBO model.
    
    Returns
    -------
    Dict[str, float]
        Reduction statistics.
    """
    reduction = n_baseline_features - n_selected_features
    reduction_percent = (reduction / n_baseline_features) * 100
    
    return {
        "baseline_features": n_baseline_features,
        "selected_features": n_selected_features,
        "features_removed": reduction,
        "reduction_percent": reduction_percent
    }


def create_performance_summary(
    baseline_metrics: Dict,
    qubo_metrics: Dict,
    baseline_features: int,
    selected_features: int,
    baseline_time: float,
    qubo_time: float
) -> pd.DataFrame:
    """
    Create comprehensive performance summary.
    
    Parameters
    ----------
    baseline_metrics : Dict
        Baseline model metrics.
    qubo_metrics : Dict
        QUBO-optimized model metrics.
    baseline_features : int
        Number of baseline features.
    selected_features : int
        Number of selected features.
    baseline_time : float
        Baseline training time.
    qubo_time : float
        QUBO-optimized training time.
    
    Returns
    -------
    pd.DataFrame
        Comprehensive summary table.
    """
    summary_data = {
        "Metric": [
            "Number of Features",
            "Training Time (s)",
            "Accuracy",
            "Precision",
            "Recall",
            "F1-Score",
            "ROC-AUC",
            "MCC"
        ],
        "Baseline": [
            baseline_features,
            baseline_time,
            baseline_metrics.get("accuracy", 0),
            baseline_metrics.get("precision", 0),
            baseline_metrics.get("recall", 0),
            baseline_metrics.get("f1_score", 0),
            baseline_metrics.get("roc_auc", 0),
            baseline_metrics.get("mcc", 0)
        ],
        "QUBO": [
            selected_features,
            qubo_time,
            qubo_metrics.get("accuracy", 0),
            qubo_metrics.get("precision", 0),
            qubo_metrics.get("recall", 0),
            qubo_metrics.get("f1_score", 0),
            qubo_metrics.get("roc_auc", 0),
            qubo_metrics.get("mcc", 0)
        ]
    }
    
    summary_df = pd.DataFrame(summary_data)
    
    # Calculate improvements
    improvements = []
    for i in range(1, len(summary_data["Baseline"])):
        if summary_data["Baseline"][i] != 0:
            improvement = (
                (summary_data["QUBO"][i] - summary_data["Baseline"][i]) /
                abs(summary_data["Baseline"][i]) * 100
            )
        else:
            improvement = 0
        improvements.append(improvement)
    
    improvements.insert(0, -((selected_features / baseline_features - 1) * 100))
    summary_df["Improvement (%)"] = improvements
    
    return summary_df


def save_selected_features(
    selected_feature_names: list,
    output_dir: str = "outputs",
    filename: str = "selected_features.csv"
) -> None:
    """
    Save selected features to CSV file.
    
    Parameters
    ----------
    selected_feature_names : list
        List of selected feature names.
    output_dir : str
        Output directory.
    filename : str
        Output filename.
    """
    filepath = os.path.join(output_dir, "selected_features", filename)
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    df = pd.DataFrame({
        "feature_index": list(range(len(selected_feature_names))),
        "feature_name": selected_feature_names
    })
    
    df.to_csv(filepath, index=False)
    print(f"Selected features saved to {filepath}")


def save_all_metrics(
    baseline_metrics: pd.DataFrame,
    qubo_metrics: pd.DataFrame,
    output_dir: str = "outputs"
) -> None:
    """
    Save all metrics to CSV files.
    
    Parameters
    ----------
    baseline_metrics : pd.DataFrame
        Baseline model metrics.
    qubo_metrics : pd.DataFrame
        QUBO-optimized model metrics.
    output_dir : str
        Output directory.
    """
    metrics_dir = os.path.join(output_dir, "metrics")
    os.makedirs(metrics_dir, exist_ok=True)
    
    baseline_metrics.to_csv(os.path.join(metrics_dir, "baseline_metrics.csv"))
    qubo_metrics.to_csv(os.path.join(metrics_dir, "qubo_metrics.csv"))
    
    print(f"Baseline metrics saved to {os.path.join(metrics_dir, 'baseline_metrics.csv')}")
    print(f"QUBO metrics saved to {os.path.join(metrics_dir, 'qubo_metrics.csv')}")


def get_model_efficiency(
    n_features: int,
    training_time: float,
    accuracy: float
) -> float:
    """
    Compute model efficiency score.
    
    Parameters
    ----------
    n_features : int
        Number of features.
    training_time : float
        Training time in seconds.
    accuracy : float
        Model accuracy.
    
    Returns
    -------
    float
        Efficiency score (higher is better).
    """
    # Efficiency = accuracy per feature per second
    if n_features > 0 and training_time > 0:
        efficiency = accuracy / (n_features * training_time)
    else:
        efficiency = 0
    
    return efficiency
