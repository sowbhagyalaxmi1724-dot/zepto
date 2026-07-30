"""
Model Builder Module for Analytics Pipeline
Builds and trains machine learning models for prediction.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib
import json
from typing import Dict, List, Tuple


class ModelBuilder:
    """Builds and trains predictive models."""
    
    def __init__(self, random_state: int = 42, verbose: bool = True):
        self.random_state = random_state
        self.models = {}
        self.best_model = None
        self.model_performance = {}
        self.verbose = verbose
    
    def split_data(self, X: pd.DataFrame, y: pd.Series, test_size: float = 0.2) -> Tuple:
        """
        Split data into train and test sets.
        
        Args:
            X: Feature matrix
            y: Target vector
            test_size: Proportion of data for testing
            
        Returns:
            Tuple of (X_train, X_test, y_train, y_test)
        """
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=self.random_state, stratify=y
        )
        
        print(f"Train set: {X_train.shape[0]} samples")
        print(f"Test set: {X_test.shape[0]} samples")
        
        return X_train, X_test, y_train, y_test
    
    def build_random_forest(self, X_train: pd.DataFrame, y_train: pd.Series) -> Dict:
        """Build and train Random Forest classifier."""
        model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            min_samples_split=5,
            random_state=self.random_state
        )
        
        model.fit(X_train, y_train)
        
        # Feature importance
        feature_importance = dict(zip(X_train.columns, model.feature_importances_))
        
        self.models['random_forest'] = {
            'model': model,
            'feature_importance': feature_importance
        }
        
        print("Random Forest model trained")
        return feature_importance
    
    def build_gradient_boosting(self, X_train: pd.DataFrame, y_train: pd.Series) -> Dict:
        """Build and train Gradient Boosting classifier."""
        model = GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=5,
            random_state=self.random_state
        )
        
        model.fit(X_train, y_train)
        
        feature_importance = dict(zip(X_train.columns, model.feature_importances_))
        
        self.models['gradient_boosting'] = {
            'model': model,
            'feature_importance': feature_importance
        }
        
        print("Gradient Boosting model trained")
        return feature_importance
    
    def build_logistic_regression(self, X_train: pd.DataFrame, y_train: pd.Series) -> Dict:
        """Build and train Logistic Regression classifier."""
        model = LogisticRegression(
            max_iter=1000,
            random_state=self.random_state,
            solver='liblinear'
        )
        
        model.fit(X_train, y_train)
        
        feature_importance = dict(zip(X_train.columns, np.abs(model.coef_[0])))
        
        self.models['logistic_regression'] = {
            'model': model,
            'feature_importance': feature_importance
        }
        
        print("Logistic Regression model trained")
        return feature_importance
    
    def build_decision_tree(self, X_train: pd.DataFrame, y_train: pd.Series) -> Dict:
        """Build and train Decision Tree classifier."""
        model = DecisionTreeClassifier(
            max_depth=10,
            min_samples_split=5,
            random_state=self.random_state
        )
        
        model.fit(X_train, y_train)
        
        feature_importance = dict(zip(X_train.columns, model.feature_importances_))
        
        self.models['decision_tree'] = {
            'model': model,
            'feature_importance': feature_importance
        }
        
        print("Decision Tree model trained")
        return feature_importance
    
    def evaluate_model(self, model_name: str, X_test: pd.DataFrame, y_test: pd.Series) -> Dict:
        """
        Evaluate a trained model on test data.
        
        Args:
            model_name: Name of the model to evaluate
            X_test: Test features
            y_test: Test target
            
        Returns:
            Dictionary with evaluation metrics
        """
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not found")
        
        model = self.models[model_name]['model']
        y_pred = model.predict(X_test)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        
        # Cross-validation scores
        cv_scores = cross_val_score(model, X_test, y_test, cv=5)
        
        evaluation = {
            'accuracy': float(accuracy),
            'cv_mean': float(cv_scores.mean()),
            'cv_std': float(cv_scores.std()),
            'classification_report': classification_report(y_test, y_pred, output_dict=True)
        }
        
        self.model_performance[model_name] = evaluation
        
        print(f"{model_name} - Accuracy: {accuracy:.4f}, CV: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
        
        return evaluation
    
    def compare_models(self, X_test: pd.DataFrame, y_test: pd.Series) -> pd.DataFrame:
        """
        Compare all trained models.
        
        Returns:
            DataFrame with model comparison
        """
        comparison_data = []
        
        for model_name in self.models.keys():
            metrics = self.evaluate_model(model_name, X_test, y_test)
            comparison_data.append({
                'Model': model_name,
                'Accuracy': metrics['accuracy'],
                'CV_Mean': metrics['cv_mean'],
                'CV_Std': metrics['cv_std']
            })
        
        comparison_df = pd.DataFrame(comparison_data)
        comparison_df = comparison_df.sort_values('Accuracy', ascending=False)
        
        print("\n=== Model Comparison ===")
        print(comparison_df.to_string(index=False))
        
        # Select best model
        self.best_model = comparison_df.iloc[0]['Model']
        print(f"\nBest Model: {self.best_model}")
        
        return comparison_df
    
    def tune_best_model(self, X_train: pd.DataFrame, y_train: pd.Series, X_test: pd.DataFrame, y_test: pd.Series) -> Dict:
        """
        Perform hyperparameter tuning on the best model.
        
        Returns:
            Dictionary with tuning results
        """
        if not self.best_model:
            raise ValueError("No best model selected. Run compare_models first.")
        
        print(f"\nTuning {self.best_model}...")
        
        if self.best_model == 'random_forest':
            model = RandomForestClassifier(random_state=self.random_state)
            param_grid = {
                'n_estimators': [50, 100, 200],
                'max_depth': [5, 10, 15],
                'min_samples_split': [2, 5, 10]
            }
        elif self.best_model == 'gradient_boosting':
            model = GradientBoostingClassifier(random_state=self.random_state)
            param_grid = {
                'n_estimators': [50, 100, 200],
                'learning_rate': [0.01, 0.1, 0.2],
                'max_depth': [3, 5, 7]
            }
        else:
            print(f"Tuning not implemented for {self.best_model}")
            return {}
        
        grid_search = GridSearchCV(
            model, param_grid, cv=5, scoring='accuracy', n_jobs=-1
        )
        grid_search.fit(X_train, y_train)
        
        best_params = grid_search.best_params_
        best_score = grid_search.best_score_
        
        # Update best model
        self.models[f'{self.best_model}_tuned'] = {
            'model': grid_search.best_estimator_,
            'feature_importance': dict(zip(X_train.columns, grid_search.best_estimator_.feature_importances_))
        }
        
        # Evaluate tuned model
        y_pred = grid_search.best_estimator_.predict(X_test)
        tuned_accuracy = accuracy_score(y_test, y_pred)
        
        tuning_results = {
            'best_params': best_params,
            'best_cv_score': float(best_score),
            'test_accuracy': float(tuned_accuracy)
        }
        
        print(f"Best Parameters: {best_params}")
        print(f"Best CV Score: {best_score:.4f}")
        print(f"Test Accuracy: {tuned_accuracy:.4f}")
        
        return tuning_results
    
    def save_models(self, output_dir: str = "."):
        """Save trained models to disk."""
        for model_name, model_data in self.models.items():
            model_path = f"{output_dir}/{model_name}.joblib"
            joblib.dump(model_data['model'], model_path)
            print(f"Saved {model_name} to {model_path}")
    
    def save_performance(self, output_file: str = "model_performance.json"):
        """Save model performance metrics to JSON."""
        # Convert numpy types to Python types for JSON serialization
        serializable_performance = {}
        for model_name, metrics in self.model_performance.items():
            serializable_performance[model_name] = {
                'accuracy': float(metrics['accuracy']),
                'cv_mean': float(metrics['cv_mean']),
                'cv_std': float(metrics['cv_std']),
                'classification_report': metrics['classification_report']
            }
        
        with open(output_file, 'w') as f:
            json.dump(serializable_performance, f, indent=2)
        
        print(f"Model performance saved to {output_file}")


def main():
    """Main execution function."""
    # Load engineered features
    from feature_engineering import FeatureEngineer
    
    engineer = FeatureEngineer()
    products_df, _ = engineer.load_data()
    modeling_data = engineer.prepare_modeling_dataset(products_df, target_type='price_category')
    
    X = modeling_data['X']
    y = modeling_data['y']
    
    # Build models
    builder = ModelBuilder()
    X_train, X_test, y_train, y_test = builder.split_data(X, y)
    
    # Train multiple models
    builder.build_random_forest(X_train, y_train)
    builder.build_gradient_boosting(X_train, y_train)
    builder.build_logistic_regression(X_train, y_train)
    builder.build_decision_tree(X_train, y_train)
    
    # Compare models
    comparison = builder.compare_models(X_test, y_test)
    
    # Tune best model
    tuning_results = builder.tune_best_model(X_train, y_train, X_test, y_test)
    
    # Save results
    builder.save_models()
    builder.save_performance()
    
    comparison.to_csv('model_comparison.csv', index=False)
    
    print("\nModel building complete.")


if __name__ == "__main__":
    main()
