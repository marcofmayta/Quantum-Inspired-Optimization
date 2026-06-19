"""
Main pipeline script for QUBO malware feature selection.

This script executes the complete pipeline from data loading through
model evaluation and results visualization.

Usage:
    python main.py [--config config.yaml]
"""

import os
import sys
import argparse
import logging
import time
import numpy as np
import pandas as pd

# Add project root to path
sys.path.insert(0, os.path.dirname(__file__))

from src.data_loader import load_or_create_dataset, save_dataset, get_dataset_info
from src.preprocessing import (
    split_dataset, standardize_features, handle_missing_values,
    remove_constant_features
)
from src.train_baseline import (
    train_baseline_models, evaluate_multiple_classifiers,
    get_baseline_feature_importance, get_confusion_matrices
)
from src.qubo_builder import create_qubo_selector, compute_feature_correlation
from src.qubo_solver import solve_qubo
from src.evaluate import (
    ModelComparator, compute_feature_reduction,
    create_performance_summary, save_selected_features, save_all_metrics
)
from src.utils import (
    plot_confusion_matrix, plot_metrics_comparison,
    plot_feature_importance, plot_feature_selection_comparison,
    create_summary_report, setup_directories
)


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class QUBOMalwareFeatureSelectionPipeline:
    """Complete pipeline for QUBO-based malware feature selection."""
    
    def __init__(
        self,
        data_path: str = "data/raw/malware.csv",
        output_dir: str = "outputs",
        random_state: int = 42
    ):
        """
        Initialize pipeline.
        
        Parameters
        ----------
        data_path : str
            Path to malware dataset.
        output_dir : str
            Output directory for results.
        random_state : int
            Random seed for reproducibility.
        """
        self.data_path = data_path
        self.output_dir = output_dir
        self.random_state = random_state
        
        # Data containers
        self.X = None
        self.y = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        
        # Models
        self.baseline_models = None
        self.baseline_metrics = None
        self.qubo_model = None
        
        # Feature selection
        self.selected_features_mask = None
        self.selected_features = None
        
        # Results
        self.qubo_metrics = None
        
        # Setup
        setup_directories(output_dir)
        logger.info("Pipeline initialized")
    
    def load_data(self) -> None:
        """Load or generate dataset."""
        logger.info("="*70)
        logger.info("STEP 1: LOADING DATA")
        logger.info("="*70)
        
        self.X, self.y = load_or_create_dataset(
            raw_data_path=self.data_path,
            n_samples=1000,
            n_features=40,
            n_informative=20,
            random_state=self.random_state
        )
        
        dataset_info = get_dataset_info(self.X, self.y)
        logger.info(f"Dataset info: {dataset_info}")
    
    def preprocess_data(self) -> None:
        """Preprocess and split data."""
        logger.info("\n" + "="*70)
        logger.info("STEP 2: DATA PREPROCESSING")
        logger.info("="*70)
        
        # Handle missing values
        self.X = handle_missing_values(self.X, method="drop")
        self.y = self.y.loc[self.X.index]
        
        # Remove constant features
        self.X, constant_features = remove_constant_features(self.X)
        
        # Split dataset
        self.X_train, self.X_test, self.y_train, self.y_test = split_dataset(
            self.X, self.y,
            test_size=0.2,
            random_state=self.random_state,
            stratify=True
        )
        
        # Standardize features
        self.X_train, self.X_test, scaler = standardize_features(
            self.X_train, self.X_test,
            method="standard"
        )
        
        logger.info("Data preprocessing completed")
    
    def train_baseline(self) -> None:
        """Train baseline models on all features."""
        logger.info("\n" + "="*70)
        logger.info("STEP 3: TRAINING BASELINE MODELS")
        logger.info("="*70)
        
        self.baseline_models = train_baseline_models(
            self.X_train, self.y_train,
            random_state=self.random_state
        )
        
        # Evaluate baseline models
        baseline_eval = evaluate_multiple_classifiers(
            self.baseline_models, self.X_test, self.y_test
        )
        
        logger.info("\nBaseline Metrics:")
        logger.info("\n" + baseline_eval.to_string())
        
        # Use random forest as reference for feature importance
        if 'random_forest' in self.baseline_models:
            self.baseline_metrics = baseline_eval.loc['random_forest'].to_dict()
            rf_importance = self.baseline_models['random_forest'].get_feature_importance()
        else:
            self.baseline_metrics = baseline_eval.iloc[0].to_dict()
            rf_importance = self.baseline_models[list(self.baseline_models.keys())[0]
                                                  ].get_feature_importance()
        
        # Save baseline metrics
        save_all_metrics(pd.DataFrame([self.baseline_metrics]),
                        pd.DataFrame([self.baseline_metrics]))
        
        # Plot baseline confusion matrix
        confusion_matrices = get_confusion_matrices(
            self.baseline_models, self.X_test, self.y_test
        )
        
        plot_confusion_matrix(
            confusion_matrices['random_forest' if 'random_forest' in self.baseline_models 
                               else list(self.baseline_models.keys())[0]],
            title="Baseline Model - Confusion Matrix",
            output_path=os.path.join(self.output_dir, "figures", "confusion_matrix_baseline.png")
        )
        
        # Plot feature importance
        plot_feature_importance(
            rf_importance,
            top_n=20,
            output_path=os.path.join(self.output_dir, "figures", "feature_importance.png"),
            title="Random Forest Feature Importance (Top 20)"
        )
        
        logger.info("Baseline training completed")
    
    def build_and_solve_qubo(self) -> None:
        """Build QUBO problem and solve for feature selection."""
        logger.info("\n" + "="*70)
        logger.info("STEP 4: QUBO FEATURE SELECTION")
        logger.info("="*70)
        
        # Use feature importance from Random Forest
        if 'random_forest' in self.baseline_models:
            rf_importance = self.baseline_models['random_forest'].get_feature_importance()
        else:
            rf_importance = self.baseline_models[list(self.baseline_models.keys())[0]
                                                  ].get_feature_importance()
        
        feature_importance_values = rf_importance.values
        
        logger.info(f"Creating QUBO selector with {len(self.X_train.columns)} features")
        
        # Create QUBO selector
        qubo_selector = create_qubo_selector(
            self.X_train,
            feature_importance_values,
            alpha=1.0,  # Importance weight
            beta=0.1,   # Redundancy weight
            gamma=0.05, # Size weight
            target_num_features=15  # Target ~15 features
        )
        
        # Solve QUBO using both methods
        logger.info("\n--- Solving with Greedy Method ---")
        greedy_solution, greedy_results = solve_qubo(
            qubo_selector,
            method="greedy"
        )
        
        logger.info("\n--- Solving with Simulated Annealing ---")
        sa_solution, sa_results = solve_qubo(
            qubo_selector,
            method="simulated_annealing",
            initial_temperature=100.0,
            cooling_rate=0.95,
            min_temperature=0.001
        )
        
        # Use solution with better energy
        if greedy_results['energy'] <= sa_results['energy']:
            logger.info("\nGreedy solution is better, using it")
            self.selected_features_mask = greedy_solution
            selected_features_list = greedy_results['selected_features']
        else:
            logger.info("\nSimulated Annealing solution is better, using it")
            self.selected_features_mask = sa_solution
            selected_features_list = sa_results['selected_features']
        
        self.selected_features = selected_features_list
        
        logger.info(f"Selected {len(self.selected_features)} features")
        logger.info(f"Selected features: {self.selected_features}")
        
        # Plot feature selection
        plot_feature_selection_comparison(
            self.selected_features_mask,
            self.X_train.columns.tolist(),
            output_path=os.path.join(self.output_dir, "figures", "feature_selection.png")
        )
        
        # Save selected features
        save_selected_features(
            self.selected_features,
            output_dir=self.output_dir,
            filename="selected_features.csv"
        )
    
    def train_qubo_model(self) -> None:
        """Train models using selected features."""
        logger.info("\n" + "="*70)
        logger.info("STEP 5: TRAINING QUBO-SELECTED MODEL")
        logger.info("="*70)
        
        # Filter to selected features
        X_train_selected = self.X_train[self.selected_features]
        X_test_selected = self.X_test[self.selected_features]
        
        logger.info(f"Training with {len(self.selected_features)} selected features")
        
        # Train models
        qubo_models = train_baseline_models(
            X_train_selected, self.y_train,
            random_state=self.random_state
        )
        
        # Evaluate on test set using Random Forest model
        if 'random_forest' in qubo_models:
            qubo_eval = evaluate_multiple_classifiers(
                qubo_models, X_test_selected, self.y_test
            )
            self.qubo_metrics = qubo_eval.loc['random_forest'].to_dict()
            qubo_model = qubo_models['random_forest']
        else:
            qubo_eval = evaluate_multiple_classifiers(
                qubo_models, X_test_selected, self.y_test
            )
            self.qubo_metrics = qubo_eval.iloc[0].to_dict()
            qubo_model = qubo_models[list(qubo_models.keys())[0]]
        
        logger.info("\nQUBO-Selected Metrics:")
        logger.info("\n" + qubo_eval.to_string())
        
        # Plot QUBO confusion matrix
        qubo_confusion_matrices = get_confusion_matrices(
            qubo_models, X_test_selected, self.y_test
        )
        
        plot_confusion_matrix(
            qubo_confusion_matrices['random_forest' if 'random_forest' in qubo_models
                                    else list(qubo_models.keys())[0]],
            title="QUBO-Selected Model - Confusion Matrix",
            output_path=os.path.join(self.output_dir, "figures", "confusion_matrix_qubo.png")
        )
        
        logger.info("QUBO model training completed")
    
    def compare_results(self) -> None:
        """Compare baseline and QUBO results."""
        logger.info("\n" + "="*70)
        logger.info("STEP 6: RESULTS COMPARISON")
        logger.info("="*70)
        
        # Create comparator
        comparator = ModelComparator(self.output_dir)
        comparator.add_baseline_metrics(self.baseline_metrics)
        comparator.add_qubo_metrics(self.qubo_metrics)
        comparison_df = comparator.create_comparison()
        
        comparator.print_comparison()
        comparator.save_comparison()
        
        # Feature reduction stats
        reduction_stats = compute_feature_reduction(
            len(self.X_train.columns),
            len(self.selected_features)
        )
        
        logger.info("\nFeature Reduction:")
        logger.info(f"  Baseline features: {reduction_stats['baseline_features']}")
        logger.info(f"  Selected features: {reduction_stats['selected_features']}")
        logger.info(f"  Reduction: {reduction_stats['reduction_percent']:.2f}%")
        
        # Plot metrics comparison
        plot_metrics_comparison(
            comparison_df,
            output_path=os.path.join(self.output_dir, "figures", "metrics_comparison.png")
        )
        
        # Create summary report
        report = create_summary_report(
            comparison_df,
            reduction_stats,
            output_path=os.path.join(self.output_dir, "report.txt")
        )
        
        logger.info("\n" + report)
    
    def run(self) -> None:
        """Execute the complete pipeline."""
        start_time = time.time()
        
        try:
            self.load_data()
            self.preprocess_data()
            self.train_baseline()
            self.build_and_solve_qubo()
            self.train_qubo_model()
            self.compare_results()
            
            elapsed_time = time.time() - start_time
            logger.info("\n" + "="*70)
            logger.info(f"PIPELINE COMPLETED SUCCESSFULLY in {elapsed_time:.2f} seconds")
            logger.info("="*70)
            
        except Exception as e:
            logger.error(f"Pipeline failed with error: {e}", exc_info=True)
            raise


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="QUBO Malware Feature Selection Pipeline"
    )
    parser.add_argument(
        '--data-path',
        type=str,
        default='data/raw/malware.csv',
        help='Path to malware dataset'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default='outputs',
        help='Output directory for results'
    )
    parser.add_argument(
        '--random-state',
        type=int,
        default=42,
        help='Random seed for reproducibility'
    )
    
    args = parser.parse_args()
    
    # Run pipeline
    pipeline = QUBOMalwareFeatureSelectionPipeline(
        data_path=args.data_path,
        output_dir=args.output_dir,
        random_state=args.random_state
    )
    
    pipeline.run()


if __name__ == "__main__":
    main()
