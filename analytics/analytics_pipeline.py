"""
Main Analytics Pipeline Orchestration
Coordinates data profiling, EDA, feature engineering, and modeling.
"""

import argparse
import sys
from data_profiler import DataProfiler
from feature_engineering import FeatureEngineer
from model_builder import ModelBuilder
from eda_visualization import EDAVisualizer


def run_analytics_pipeline(profile: bool = True, eda: bool = True, features: bool = True, model: bool = True):
    """
    Run the complete analytics pipeline.
    
    Args:
        profile: Whether to run data profiling
        eda: Whether to run EDA and visualization
        features: Whether to run feature engineering
        model: Whether to run model building
    """
    print("=== Starting Zepto Analytics Pipeline ===\n")
    
    # Step 1: Data Profiling
    if profile:
        print("Step 1: Data Profiling...")
        profiler = DataProfiler()
        data = profiler.load_data()
        
        if data and 'products' in data:
            profiler.profile_products(data['products'])
            profiler.profile_users(data.get('users', pd.DataFrame()))
            profiler.save_profiles()
            profiler.print_summary()
    else:
        print("Step 1: Skipping profiling")
    
    # Step 2: EDA and Visualization
    if eda:
        print("\nStep 2: EDA and Visualization...")
        visualizer = EDAVisualizer()
        data = visualizer.load_data()
        
        if data:
            report = visualizer.generate_eda_report(data)
            visualizer.print_key_insights(report)
    else:
        print("Step 2: Skipping EDA")
    
    # Step 3: Feature Engineering
    if features:
        print("\nStep 3: Feature Engineering...")
        engineer = FeatureEngineer()
        products_df, users_df = engineer.load_data()
        
        if products_df is not None:
            modeling_data = engineer.prepare_modeling_dataset(products_df, target_type='price_category')
            print(f"Features created: {len(modeling_data['feature_names'])}")
    else:
        print("Step 3: Skipping feature engineering")
    
    # Step 4: Model Building
    if model:
        print("\nStep 4: Model Building and Evaluation...")
        builder = ModelBuilder()
        
        # Load engineered features
        engineer = FeatureEngineer()
        products_df, _ = engineer.load_data()
        modeling_data = engineer.prepare_modeling_dataset(products_df, target_type='price_category')
        
        X = modeling_data['X']
        y = modeling_data['y']
        
        # Split data
        X_train, X_test, y_train, y_test = builder.split_data(X, y)
        
        # Train models
        builder.build_random_forest(X_train, y_train)
        builder.build_gradient_boosting(X_train, y_train)
        builder.build_logistic_regression(X_train, y_train)
        builder.build_decision_tree(X_train, y_train)
        
        # Compare and evaluate
        comparison = builder.compare_models(X_test, y_test)
        
        # Tune best model
        builder.tune_best_model(X_train, y_train, X_test, y_test)
        
        # Save results
        builder.save_models()
        builder.save_performance()
        comparison.to_csv('model_comparison.csv', index=False)
        
    else:
        print("Step 4: Skipping model building")
    
    print("\n=== Analytics Pipeline Complete ===")
    return True


def main():
    """Main entry point with command-line arguments."""
    import pandas as pd
    
    parser = argparse.ArgumentParser(description='Zepto Analytics Pipeline')
    parser.add_argument('--skip-profile', action='store_true', help='Skip data profiling')
    parser.add_argument('--skip-eda', action='store_true', help='Skip EDA and visualization')
    parser.add_argument('--skip-features', action='store_true', help='Skip feature engineering')
    parser.add_argument('--skip-model', action='store_true', help='Skip model building')
    
    args = parser.parse_args()
    
    success = run_analytics_pipeline(
        profile=not args.skip_profile,
        eda=not args.skip_eda,
        features=not args.skip_features,
        model=not args.skip_model
    )
    
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
