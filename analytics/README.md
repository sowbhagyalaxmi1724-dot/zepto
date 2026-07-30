# Analytics Module

## Overview
This module implements an end-to-end analytics pipeline that profiles customer-style data, performs exploratory data analysis, engineers features, builds predictive models, and evaluates model performance. It demonstrates the complete machine learning workflow from data understanding to model deployment.

## Design Decisions

### Data Source
- **Choice**: Uses data from the data_pipeline module (SQLite database)
- **Rationale**: Leverages cleaned, structured data from the data engineering pipeline, demonstrating integration between modules

### Analysis Approach
- **Profiling**: Comprehensive statistical analysis of all features
- **EDA**: Visual exploration of distributions, correlations, and patterns
- **Feature Engineering**: Domain-specific feature creation for predictive power
- **Modeling**: Multiple algorithms compared with hyperparameter tuning
- **Evaluation**: Cross-validation and test set evaluation for robust assessment

### Technology Stack
- **pandas/numpy**: Data manipulation and numerical computing
- **scikit-learn**: Machine learning algorithms and evaluation metrics
- **matplotlib/seaborn**: Data visualization
- **SQLAlchemy**: Database connectivity

### Modeling Strategy
- **Task Type**: Binary classification (high vs low price products)
- **Algorithms**: Random Forest, Gradient Boosting, Logistic Regression, Decision Tree
- **Evaluation**: Accuracy, cross-validation, classification report
- **Feature Selection**: Based on importance scores from tree-based models

## Components

### data_profiler.py
- Loads data from SQLite database
- Generates comprehensive statistical profiles
- Analyzes numeric and categorical features
- Identifies missing values and data quality issues
- Performs correlation analysis
- Saves profiles to JSON for documentation

### feature_engineering.py
- Creates domain-specific features (price categories, rating tiers, popularity scores)
- Encodes categorical variables
- Scales numeric features
- Handles missing values
- Prepares datasets for modeling

### model_builder.py
- Trains multiple machine learning algorithms
- Performs hyperparameter tuning with GridSearchCV
- Evaluates models using cross-validation
- Compares model performance
- Selects best model based on test accuracy
- Saves trained models and performance metrics

### eda_visualization.py
- Creates comprehensive visualizations
- Analyzes price distributions and patterns
- Examines category distributions
- Explores rating patterns and correlations
- Generates correlation heatmaps
- Analyzes user demographics and patterns
- Saves all visualizations as PNG files

### analytics_pipeline.py
- Orchestrates the complete analytics workflow
- Allows running individual pipeline steps
- Command-line interface for flexibility
- Integrates all components end-to-end

## Setup

```bash
cd analytics
pip install -r requirements.txt
```

**Note**: Ensure the data_pipeline module has been run first to create the database.

## Usage

### Run complete analytics pipeline
```bash
python analytics_pipeline.py
```

### Run individual components
```bash
# Data profiling
python data_profiler.py

# Feature engineering
python feature_engineering.py

# Model building
python model_builder.py

# EDA and visualization
python eda_visualization.py
```

### Skip specific steps
```bash
python analytics_pipeline.py --skip-profile   # Skip profiling
python analytics_pipeline.py --skip-eda       # Skip EDA
python analytics_pipeline.py --skip-features  # Skip feature engineering
python analytics_pipeline.py --skip-model     # Skip model building
```

## Output Files

### Data Files
- `engineered_products.csv` - Products with engineered features
- `engineered_users.csv` - Users with engineered features

### Analysis Files
- `data_profiles.json` - Comprehensive data profiling results
- `eda_report.json` - EDA statistics and insights
- `model_performance.json` - Model evaluation metrics
- `model_comparison.csv` - Model comparison table

### Visualization Files
- `price_distribution.png` - Price distribution analysis
- `category_distribution.png` - Category distribution analysis
- `rating_analysis.png` - Rating pattern analysis
- `correlation_matrix.png` - Feature correlation heatmap
- `user_analysis.png` - User demographic analysis

### Model Files
- `random_forest.joblib` - Trained Random Forest model
- `gradient_boosting.joblib` - Trained Gradient Boosting model
- `logistic_regression.joblib` - Trained Logistic Regression model
- `decision_tree.joblib` - Trained Decision Tree model
- `random_forest_tuned.joblib` - Tuned Random Forest model (if selected)

## Feature Engineering Details

### Created Features
- **price_category**: Categorical price bucket (low, medium, high, premium)
- **rating_tier**: Categorical rating bucket (poor, fair, good, excellent)
- **popularity_score**: Log-transformed rating count
- **category_popularity**: Frequency-based category encoding
- **price_per_rating**: Value metric (price divided by rating)
- **description_length**: Text feature (character count)
- **title_word_count**: Text feature (word count)

### Target Variable
- **price_category_binary**: Binary classification (1 if price > median, else 0)
- Alternative targets available: rating_tier (multi-class), popularity (regression)

## Modeling Results

### Model Comparison
The pipeline trains and compares multiple algorithms:
- Random Forest: Ensemble of decision trees with bagging
- Gradient Boosting: Sequential ensemble with error correction
- Logistic Regression: Linear probabilistic classifier
- Decision Tree: Single tree-based classifier

### Evaluation Metrics
- **Accuracy**: Overall classification accuracy
- **Cross-Validation**: 5-fold CV for robustness
- **Classification Report**: Precision, recall, F1-score per class
- **Feature Importance**: Most predictive features identified

### Hyperparameter Tuning
- GridSearchCV for best model hyperparameter optimization
- Parameters tuned: n_estimators, max_depth, learning_rate, min_samples_split
- 5-fold cross-validation for parameter selection

## Key Insights from EDA

### Products Analysis
- Price distribution typically right-skewed
- Certain categories command higher prices
- Rating and price may show correlation patterns
- Category popularity varies significantly

### User Analysis
- Email domain distribution shows user patterns
- Geographic distribution of users
- Username and name length distributions
- Email format validation rates

### Correlations
- Price and rating relationships
- Feature interdependencies
- Potential multicollinearity issues

## Integration with Data Pipeline

This module directly consumes data from the data_pipeline module:
- Reads from `../data_pipeline/zepto_data.db`
- Uses cleaned and structured data
- Demonstrates end-to-end data flow

## Design Philosophy

- **Modularity**: Each component can run independently
- **Reproducibility**: All intermediate results saved
- **Documentation**: Comprehensive JSON reports and visualizations
- **Flexibility**: Command-line arguments for pipeline control
- **Integration**: Seamless connection with data_pipeline module
