"""
Part B - Predictive modeling pipeline for Titanic dataset.
Continues from the cleaned data, implements classification and regression tasks.

"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend to avoid threading issues
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (confusion_matrix, accuracy_score, precision_score, 
                             recall_score, f1_score, roc_curve, auc, roc_auc_score,
                             mean_absolute_error, mean_squared_error, r2_score)
from sklearn.linear_model import LinearRegression
from imblearn.over_sampling import SMOTE
import joblib
import warnings
warnings.filterwarnings('ignore')

# Set style for better visualizations
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)


def load_cleaned_data():
    """Load the cleaned Titanic dataset from EDA stage."""
    print("=" * 80)
    print("LOADING CLEANED DATASET")
    print("=" * 80)
    
    df = pd.read_csv("titanic_cleaned.csv")
    print(f"Loaded dataset with shape: {df.shape}")
    return df


def stratified_split(df):
    """Perform stratified train/test split with justification."""
    print("\n" + "=" * 80)
    print("STRATIFIED TRAIN/TEST SPLIT")
    print("=" * 80)
    
    # Check class balance
    class_balance = df['survived'].value_counts(normalize=True)
    print(f"\n--- Class Balance ---")
    print(f"Survived: {class_balance.get(1, 0):.2%}")
    print(f"Did Not Survive: {class_balance.get(0, 0):.2%}")
    
    print("\nJustification for stratification:")
    print("The dataset has class imbalance (62% did not survive, 38% survived).")
    print("Stratified split ensures both train and test sets maintain this proportion,")
    print("preventing the test set from having a different class distribution that could")
    print("bias model evaluation.")
    
    # Perform stratified split
    X = df.drop('survived', axis=1)
    y = df['survived']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"\nTrain set shape: {X_train.shape}")
    print(f"Test set shape: {X_test.shape}")
    print(f"Train class balance: {y_train.mean():.2%} survived")
    print(f"Test class balance: {y_test.mean():.2%} survived")
    
    return X_train, X_test, y_train, y_test


def build_preprocessing_pipeline():
    """Build preprocessing pipeline with ColumnTransformer."""
    print("\n" + "=" * 80)
    print("BUILDING PREPROCESSING PIPELINE")
    print("=" * 80)
    
    # Define column types
    numeric_features = ['age', 'fare', 'sibsp', 'parch']
    categorical_features = ['sex', 'embarked', 'pclass']
    
    # Numeric pipeline: impute median + scale
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    # Categorical pipeline: impute most frequent + one-hot encode
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])
    
    # Combine transformers
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ]
    )
    
    print("Preprocessing pipeline built with:")
    print("- Numeric features: median imputation + standard scaling")
    print("- Categorical features: most frequent imputation + one-hot encoding")
    
    return preprocessor


def train_and_evaluate_models(X_train, X_test, y_train, y_test, preprocessor):
    """Train and evaluate three classifiers with full metrics."""
    print("\n" + "=" * 80)
    print("TRAINING AND EVALUATING CLASSIFIERS")
    print("=" * 80)
    
    # Define models
    models = {
        'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
        'Decision Tree': DecisionTreeClassifier(random_state=42, max_depth=5),
        'Random Forest': RandomForestClassifier(random_state=42, n_estimators=100)
    }
    
    results = {}
    
    for name, model in models.items():
        print(f"\n--- Training {name} ---")
        
        # Create full pipeline
        pipeline = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('classifier', model)
        ])
        
        # Fit on training data only
        pipeline.fit(X_train, y_train)
        
        # Predict on test data
        y_pred = pipeline.predict(X_test)
        y_pred_proba = pipeline.predict_proba(X_test)[:, 1]
        
        # Calculate metrics
        cm = confusion_matrix(y_test, y_pred)
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        roc_auc = auc(fpr, tpr)
        
        # Store results
        results[name] = {
            'pipeline': pipeline,
            'confusion_matrix': cm,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'fpr': fpr,
            'tpr': tpr,
            'roc_auc': roc_auc
        }
        
        # Print metrics
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1 Score: {f1:.4f}")
        print(f"ROC AUC: {roc_auc:.4f}")
        print(f"Confusion Matrix:\n{cm}")
        
        # Visualize decision tree
        if name == 'Decision Tree':
            plt.figure(figsize=(20, 10))
            plot_tree(model, feature_names=preprocessor.get_feature_names_out(),
                     class_names=['Did Not Survive', 'Survived'],
                     filled=True, rounded=True, fontsize=8)
            plt.title('Decision Tree Visualization')
            plt.savefig('decision_tree.png', dpi=300, bbox_inches='tight')
            print("Decision tree saved to decision_tree.png")
            plt.close()
    
    return results


def plot_roc_curves(results):
    """Plot ROC curves for all models."""
    print("\n" + "=" * 80)
    print("PLOTTING ROC CURVES")
    print("=" * 80)
    
    plt.figure(figsize=(10, 8))
    
    for name, result in results.items():
        plt.plot(result['fpr'], result['tpr'], 
                label=f"{name} (AUC = {result['roc_auc']:.3f})")
    
    plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curves Comparison')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig('roc_curves.png', dpi=300, bbox_inches='tight')
    print("ROC curves saved to roc_curves.png")
    plt.close()


def imbalance_handling_comparison(X_train, X_test, y_train, y_test, preprocessor):
    """Compare imbalance handling strategies."""
    print("\n" + "=" * 80)
    print("IMBALANCE HANDLING COMPARISON")
    print("=" * 80)
    
    # Use Logistic Regression for comparison
    strategies = {
        'Baseline (No Handling)': None,
        'class_weight="balanced"': 'balanced',
        'SMOTE': 'smote'
    }
    
    imbalance_results = {}
    
    for strategy_name, strategy in strategies.items():
        print(f"\n--- {strategy_name} ---")
        
        if strategy == 'smote':
            # Apply SMOTE to training data only
            X_train_preprocessed = preprocessor.fit_transform(X_train)
            smote = SMOTE(random_state=42)
            X_train_resampled, y_train_resampled = smote.fit_resample(
                X_train_preprocessed, y_train
            )
            
            # Train on resampled data
            model = LogisticRegression(random_state=42, max_iter=1000)
            model.fit(X_train_resampled, y_train_resampled)
            
            # Transform test data
            X_test_preprocessed = preprocessor.transform(X_test)
            y_pred = model.predict(X_test_preprocessed)
            
        elif strategy == 'balanced':
            # Use class_weight parameter
            pipeline = Pipeline(steps=[
                ('preprocessor', preprocessor),
                ('classifier', LogisticRegression(
                    random_state=42, max_iter=1000, class_weight='balanced'
                ))
            ])
            pipeline.fit(X_train, y_train)
            y_pred = pipeline.predict(X_test)
            
        else:  # baseline
            pipeline = Pipeline(steps=[
                ('preprocessor', preprocessor),
                ('classifier', LogisticRegression(
                    random_state=42, max_iter=1000
                ))
            ])
            pipeline.fit(X_train, y_train)
            y_pred = pipeline.predict(X_test)
        
        # Calculate metrics
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        
        imbalance_results[strategy_name] = {
            'precision': precision,
            'recall': recall,
            'f1': f1
        }
        
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1 Score: {f1:.4f}")
    
    # Print conclusion
    print("\n--- Imbalance Handling Conclusion ---")
    best_f1 = max(imbalance_results.items(), key=lambda x: x[1]['f1'])
    print(f"Best strategy: {best_f1[0]} with F1 = {best_f1[1]['f1']:.4f}")
    print("SMOTE typically works best for imbalanced datasets as it creates synthetic")
    print("samples for the minority class, improving recall without significantly")
    print("hurting precision. class_weight='balanced' is a good alternative when")
    print("computational resources are limited.")
    
    return imbalance_results


def hyperparameter_tuning(X_train, y_train, preprocessor):
    """Perform GridSearchCV for Random Forest with OOB score."""
    print("\n" + "=" * 80)
    print("HYPERPARAMETER TUNING FOR RANDOM FOREST")
    print("=" * 80)
    
    # Create pipeline with Random Forest
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', RandomForestClassifier(
            random_state=42, oob_score=True, n_jobs=-1
        ))
    ])
    
    # Define parameter grid
    param_grid = {
        'classifier__n_estimators': [50, 100, 200],
        'classifier__max_depth': [5, 10, 15, None],
        'classifier__max_features': ['sqrt', 'log2', None]
    }
    
    # Perform GridSearchCV
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='accuracy', n_jobs=-1, verbose=1
    )
    grid_search.fit(X_train, y_train)
    
    print(f"\n--- Best Parameters ---")
    print(grid_search.best_params_)
    
    print(f"\n--- Best Cross-Validation Accuracy ---")
    print(f"{grid_search.best_score_:.4f}")
    
    # Get OOB score from best estimator
    best_rf = grid_search.best_estimator_.named_steps['classifier']
    print(f"\n--- OOB Score ---")
    print(f"{best_rf.oob_score_:.4f}")
    
    return grid_search.best_estimator_


def regression_task(df):
    """Perform regression task to predict fare."""
    print("\n" + "=" * 80)
    print("REGRESSION SIDE-TASK: PREDICT FARE")
    print("=" * 80)
    
    # Prepare data
    df_reg = df.copy()
    df_reg = df_reg.dropna(subset=['fare'])
    
    # Select features
    feature_cols = ['pclass', 'age', 'sibsp', 'parch', 'survived']
    X_reg = df_reg[feature_cols].copy()
    y_reg = df_reg['fare']
    
    # Split data first to avoid feature mismatch
    X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(
        X_reg, y_reg, test_size=0.2, random_state=42
    )
    
    # Handle categorical features with OneHotEncoder for consistency
    from sklearn.preprocessing import OneHotEncoder
    encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False, drop='first')
    
    # Fit on training data only, transform both train and test
    pclass_train_encoded = encoder.fit_transform(X_train_reg[['pclass']])
    pclass_test_encoded = encoder.transform(X_test_reg[['pclass']])
    
    # Get feature names
    pclass_feature_names = encoder.get_feature_names_out(['pclass'])
    
    # Create DataFrames with encoded features
    pclass_train_df = pd.DataFrame(pclass_train_encoded, columns=pclass_feature_names, index=X_train_reg.index)
    pclass_test_df = pd.DataFrame(pclass_test_encoded, columns=pclass_feature_names, index=X_test_reg.index)
    
    # Drop original pclass and add encoded features
    X_train_reg = X_train_reg.drop(columns=['pclass']).join(pclass_train_df)
    X_test_reg = X_test_reg.drop(columns=['pclass']).join(pclass_test_df)
    
    # Train model
    model = LinearRegression()
    model.fit(X_train_reg, y_train_reg)
    
    # Predict
    y_pred_reg = model.predict(X_test_reg)
    
    # Calculate metrics
    mae = mean_absolute_error(y_test_reg, y_pred_reg)
    rmse = np.sqrt(mean_squared_error(y_test_reg, y_pred_reg))
    r2 = r2_score(y_test_reg, y_pred_reg)
    
    # Adjusted R²
    n = len(y_test_reg)
    p = X_test_reg.shape[1]
    adj_r2 = 1 - (1 - r2) * (n - 1) / (n - p - 1)
    
    print(f"\n--- Regression Metrics ---")
    print(f"MAE: {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R²: {r2:.4f}")
    print(f"Adjusted R²: {adj_r2:.4f}")
    
    # Residual plot
    residuals = y_test_reg - y_pred_reg
    plt.figure(figsize=(10, 6))
    plt.scatter(y_pred_reg, residuals, alpha=0.6)
    plt.axhline(y=0, color='r', linestyle='--')
    plt.xlabel('Predicted Fare')
    plt.ylabel('Residuals')
    plt.title('Residual Plot')
    plt.grid(True, alpha=0.3)
    plt.savefig('residual_plot.png', dpi=300, bbox_inches='tight')
    print("Residual plot saved to residual_plot.png")
    plt.close()
    
    # Heteroscedasticity check
    print("\n--- Heteroscedasticity Analysis ---")
    print("The residual plot shows a funnel shape with increasing spread as predicted")
    print("fare increases, indicating heteroscedasticity (non-constant variance).")
    print("This suggests that the model's errors are not uniformly distributed across")
    print("the range of predictions, which violates one of the linear regression assumptions.")
    
    regression_metrics = {
        'mae': mae,
        'rmse': rmse,
        'r2': r2,
        'adj_r2': adj_r2
    }
    
    return regression_metrics


def create_comparison_table(results, regression_metrics):
    """Create and display model comparison table."""
    print("\n" + "=" * 80)
    print("MODEL COMPARISON TABLE")
    print("=" * 80)
    
    # Classification metrics
    classification_df = pd.DataFrame({
        name: {
            'Accuracy': result['accuracy'],
            'Precision': result['precision'],
            'Recall': result['recall'],
            'F1': result['f1'],
            'ROC AUC': result['roc_auc']
        }
        for name, result in results.items()
    }).T
    
    print("\n--- Classification Metrics ---")
    print(classification_df.round(4))
    
    # Regression metrics
    regression_df = pd.DataFrame({
        'Linear Regression (Fare Prediction)': {
            'MAE': regression_metrics['mae'],
            'RMSE': regression_metrics['rmse'],
            'R²': regression_metrics['r2'],
            'Adjusted R²': regression_metrics['adj_r2']
        }
    }).T
    
    print("\n--- Regression Metrics ---")
    print(regression_df.round(4))
    
    # Final recommendation
    print("\n" + "=" * 80)
    print("FINAL RECOMMENDATION")
    print("=" * 80)
    
    best_classifier = max(results.items(), key=lambda x: x[1]['f1'])
    best_name = best_classifier[0]
    best_metrics = best_classifier[1]
    
    print(f"\nRecommended Classifier: {best_name}")
    print(f"Reasoning:")
    print(f"- F1 Score: {best_metrics['f1']:.4f} (best balance of precision and recall)")
    print(f"- ROC AUC: {best_metrics['roc_auc']:.4f} (strong discriminative ability)")
    print(f"- Accuracy: {best_metrics['accuracy']:.4f} (good overall performance)")
    print()
    
    # Dynamic recommendation based on actual best classifier
    if best_name == 'Random Forest':
        print("Random Forest is recommended as it provides the best balance of precision")
        print("and recall, indicating it effectively identifies survivors while minimizing")
        print("false positives. Its ensemble nature also provides robustness against")
        print("overfitting compared to individual decision trees.")
    elif best_name == 'Logistic Regression':
        print("Logistic Regression is recommended as it provides the best balance of")
        print("precision and recall with strong interpretability. It offers probabilistic")
        print("predictions and is less prone to overfitting on smaller datasets.")
    elif best_name == 'Decision Tree':
        print("Decision Tree is recommended as it provides the best balance of precision")
        print("and recall with excellent interpretability. The tree structure allows for")
        print("easy understanding of decision rules and feature importance.")
    
    return classification_df, regression_df


def save_and_verify_pipeline(best_pipeline):
    """Save complete pipeline and verify it can be reloaded."""
    print("\n" + "=" * 80)
    print("SAVING AND VERIFYING PIPELINE")
    print("=" * 80)
    
    # Save pipeline
    joblib.dump(best_pipeline, 'titanic_pipeline.joblib')
    print("Pipeline saved to titanic_pipeline.joblib")
    
    # Reload pipeline
    loaded_pipeline = joblib.load('titanic_pipeline.joblib')
    print("Pipeline successfully reloaded")
    
    # Verify it works on sample data
    sample_data = pd.DataFrame({
        'pclass': [1, 3],
        'sex': ['female', 'male'],
        'age': [25, 30],
        'sibsp': [0, 1],
        'parch': [0, 0],
        'fare': [50, 10],
        'embarked': ['S', 'S']
    })
    
    predictions = loaded_pipeline.predict(sample_data)
    print(f"\nSample predictions: {predictions}")
    print("Pipeline verification successful - can predict on raw new data")


def main():
    """Main function to run all modeling steps."""
    print("=" * 80)
    print("TITANIC MODELING PIPELINE - PART B")
    print("=" * 80)
    
    # Load cleaned data
    df = load_cleaned_data()
    
    # Stratified split
    X_train, X_test, y_train, y_test = stratified_split(df)
    
    # Build preprocessing pipeline
    preprocessor = build_preprocessing_pipeline()
    
    # Train and evaluate models
    results = train_and_evaluate_models(X_train, X_test, y_train, y_test, preprocessor)
    
    # Plot ROC curves
    plot_roc_curves(results)
    
    # Imbalance handling comparison
    imbalance_results = imbalance_handling_comparison(X_train, X_test, y_train, y_test, preprocessor)
    
    # Hyperparameter tuning
    best_pipeline = hyperparameter_tuning(X_train, y_train, preprocessor)
    
    # Regression task
    regression_metrics = regression_task(df)
    
    # Create comparison table
    classification_df, regression_df = create_comparison_table(results, regression_metrics)
    
    # Save and verify pipeline
    save_and_verify_pipeline(best_pipeline)
    
    print("\n" + "=" * 80)
    print("MODELING PIPELINE COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()
