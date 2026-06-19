"""
Utility functions for QUBO malware feature selection project.

This module provides helper functions for visualization and analysis.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Dict, Optional
import seaborn as sns


# Set style for plots
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 10


def plot_confusion_matrix(
    confusion_matrix: np.ndarray,
    title: str,
    output_path: Optional[str] = None
) -> None:
    """
    Plot confusion matrix as heatmap.
    
    Parameters
    ----------
    confusion_matrix : np.ndarray
        Confusion matrix (2x2 for binary classification).
    title : str
        Plot title.
    output_path : Optional[str]
        Path to save the figure. If None, displays instead.
    """
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        confusion_matrix,
        annot=True,
        fmt='d',
        cmap='Blues',
        cbar_kws={'label': 'Count'},
        xticklabels=['Negative', 'Positive'],
        yticklabels=['Negative', 'Positive']
    )
    plt.title(title, fontsize=14, fontweight='bold')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    
    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Figure saved to {output_path}")
    else:
        plt.show()
    
    plt.close()


def plot_metrics_comparison(
    metrics_comparison: pd.DataFrame,
    output_path: Optional[str] = None
) -> None:
    """
    Plot comparison of metrics between baseline and QUBO models.
    
    Parameters
    ----------
    metrics_comparison : pd.DataFrame
        DataFrame with Baseline and QUBO metrics columns.
    output_path : Optional[str]
        Path to save the figure.
    """
    metrics_to_plot = metrics_comparison.index.tolist()
    
    x = np.arange(len(metrics_to_plot))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    bars1 = ax.bar(
        x - width/2,
        metrics_comparison['Baseline'],
        width,
        label='Baseline (All Features)',
        color='steelblue',
        alpha=0.8
    )
    bars2 = ax.bar(
        x + width/2,
        metrics_comparison['QUBO'],
        width,
        label='QUBO (Selected Features)',
        color='coral',
        alpha=0.8
    )
    
    # Add value labels on bars
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width()/2.,
                height,
                f'{height:.3f}',
                ha='center',
                va='bottom',
                fontsize=9
            )
    
    ax.set_xlabel('Metrics', fontweight='bold')
    ax.set_ylabel('Score', fontweight='bold')
    ax.set_title('Model Performance Comparison: Baseline vs QUBO', 
                 fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_to_plot, rotation=45, ha='right')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    
    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Figure saved to {output_path}")
    else:
        plt.show()
    
    plt.close()


def plot_feature_importance(
    feature_importance: pd.Series,
    top_n: int = 20,
    output_path: Optional[str] = None,
    title: str = "Feature Importance (Top 20)"
) -> None:
    """
    Plot feature importance scores.
    
    Parameters
    ----------
    feature_importance : pd.Series
        Feature importance values indexed by feature names.
    top_n : int
        Number of top features to display.
    output_path : Optional[str]
        Path to save the figure.
    title : str
        Plot title.
    """
    # Sort and get top features
    top_features = feature_importance.nlargest(top_n)
    
    plt.figure(figsize=(10, 6))
    bars = plt.barh(range(len(top_features)), top_features.values, color='steelblue', alpha=0.8)
    
    # Add value labels
    for i, (feature, value) in enumerate(top_features.items()):
        plt.text(value, i, f' {value:.4f}', va='center', fontsize=9)
    
    plt.yticks(range(len(top_features)), top_features.index)
    plt.xlabel('Importance Score', fontweight='bold')
    plt.title(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Figure saved to {output_path}")
    else:
        plt.show()
    
    plt.close()


def plot_feature_selection_comparison(
    selected_features_mask: np.ndarray,
    feature_names: list,
    output_path: Optional[str] = None
) -> None:
    """
    Visualize which features were selected by QUBO.
    
    Parameters
    ----------
    selected_features_mask : np.ndarray
        Binary mask indicating selected features.
    feature_names : list
        List of all feature names.
    output_path : Optional[str]
        Path to save the figure.
    """
    selected_status = ["Selected" if x else "Not Selected" for x in selected_features_mask]
    colors = ["green" if x else "lightgray" for x in selected_features_mask]
    
    plt.figure(figsize=(14, 8))
    bars = plt.bar(range(len(feature_names)), selected_features_mask, color=colors, alpha=0.7)
    
    plt.xticks(range(len(feature_names)), feature_names, rotation=90, fontsize=9)
    plt.ylabel('Selected (1) / Not Selected (0)', fontweight='bold')
    plt.title('QUBO Feature Selection Results', fontsize=14, fontweight='bold')
    plt.ylim([0, 1.1])
    plt.grid(axis='y', alpha=0.3)
    
    # Add legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='green', alpha=0.7, label='Selected'),
        Patch(facecolor='lightgray', alpha=0.7, label='Not Selected')
    ]
    plt.legend(handles=legend_elements, loc='upper right')
    
    plt.tight_layout()
    
    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Figure saved to {output_path}")
    else:
        plt.show()
    
    plt.close()


def create_summary_report(
    comparison_df: pd.DataFrame,
    reduction_stats: Dict,
    output_path: Optional[str] = None
) -> str:
    """
    Create a text summary report of the analysis.
    
    Parameters
    ----------
    comparison_df : pd.DataFrame
        Metrics comparison dataframe.
    reduction_stats : Dict
        Feature reduction statistics.
    output_path : Optional[str]
        Path to save the report.
    
    Returns
    -------
    str
        Report text.
    """
    report = "\n" + "="*70 + "\n"
    report += "QUBO MALWARE FEATURE SELECTION - ANALYSIS REPORT\n"
    report += "="*70 + "\n\n"
    
    # Feature reduction
    report += "FEATURE REDUCTION:\n"
    report += "-" * 70 + "\n"
    report += f"Baseline Features: {reduction_stats['baseline_features']}\n"
    report += f"Selected Features: {reduction_stats['selected_features']}\n"
    report += f"Features Removed: {reduction_stats['features_removed']}\n"
    report += f"Reduction: {reduction_stats['reduction_percent']:.2f}%\n\n"
    
    # Performance metrics
    report += "PERFORMANCE METRICS:\n"
    report += "-" * 70 + "\n"
    report += comparison_df.round(4).to_string()
    report += "\n\n"
    
    # Summary
    report += "SUMMARY:\n"
    report += "-" * 70 + "\n"
    
    f1_change = comparison_df.loc['f1_score', 'Difference']
    if f1_change >= 0:
        report += f"✓ F1-Score: Improved by {abs(f1_change):.4f}\n"
    else:
        report += f"✗ F1-Score: Decreased by {abs(f1_change):.4f}\n"
    
    acc_change = comparison_df.loc['accuracy', 'Difference']
    if acc_change >= 0:
        report += f"✓ Accuracy: Improved by {abs(acc_change):.4f}\n"
    else:
        report += f"✗ Accuracy: Decreased by {abs(acc_change):.4f}\n"
    
    report += f"✓ Feature Reduction: {reduction_stats['reduction_percent']:.2f}%\n"
    
    report += "\n" + "="*70 + "\n"
    
    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(report)
        print(f"Report saved to {output_path}")
    
    return report


def setup_directories(output_dir: str = "outputs") -> None:
    """
    Create necessary output directories.
    
    Parameters
    ----------
    output_dir : str
        Base output directory.
    """
    subdirs = [
        os.path.join(output_dir, "metrics"),
        os.path.join(output_dir, "figures"),
        os.path.join(output_dir, "selected_features")
    ]
    
    for subdir in subdirs:
        os.makedirs(subdir, exist_ok=True)
    
    print(f"Output directories created in {output_dir}")
