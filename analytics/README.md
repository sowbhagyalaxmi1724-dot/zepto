# Analytics Module - Titanic Dataset Analysis

## Overview
This module implements a comprehensive analytics pipeline for the Titanic dataset, demonstrating the complete machine learning workflow from data profiling and exploratory analysis to predictive modeling and evaluation. The pipeline is structured as two sequential stages: EDA (01_eda.py) followed by modeling (02_modeling.py), ensuring the dataset is loaded exactly once and all subsequent steps build on the same cleaned data.


## Design Decisions

### Data Source
- **Choice**: Titanic dataset loaded via seaborn's built-in loader (sns.load_dataset('titanic'))
- **Rationale**: Classic dataset for binary classification with rich features and well-known patterns
- **Offline Fallback**: Dataset saved as titanic.csv immediately after loading for reproducibility

### Analysis Approach
- **Two-Stage Pipeline**: EDA stage (01_eda.py) → Modeling stage (02_modeling.py)
- **Single Load**: Dataset loaded once via seaborn, saved as CSV, all subsequent steps use the saved CSV
- **Missing Value Strategy**: Threshold-based handling (under 5% drop rows, 5-30% impute, over 30% drop column)
- **Preprocessing**: Fit on training data only, transform on test data to prevent leakage

### Technology Stack
- **pandas/numpy**: Data manipulation and numerical computing
- **seaborn**: Dataset loading and visualization
- **scikit-learn**: Machine learning algorithms, preprocessing, evaluation metrics
- **matplotlib**: Data visualization
- **imbalanced-learn**: SMOTE for handling class imbalance
- **joblib**: Model persistence

## Components

### 01_eda.py (Part A - Profiling, Cleaning, Data Story)
- Loads Titanic dataset via seaborn and saves as titanic.csv (offline fallback)
- Profiles dataset with info(), describe(), shape, and missing value percentages
- Applies missing-value handling based on threshold rule (5%, 30%)
- Performs univariate analysis: histograms, box plots, IQR outlier detection for age/fare
- Conducts bivariate analysis: survival rates by sex, pclass, sex+pclass
- Computes correlation matrix for 6 specified columns (survived, pclass, age, sibsp, parch, fare)
- Creates multivariate data story with 4+ charts and written interpretations
- Performs exploratory standardization check for age and fare
- Saves cleaned dataset as titanic_cleaned.csv for modeling stage

### 02_modeling.py (Part B - Predictive Modeling)
- Loads cleaned dataset from titanic_cleaned.csv (continues from EDA stage)
- Performs stratified train/test split with justification
- Builds preprocessing pipeline (impute, encode, scale) fit on training data only
- Trains 3 classifiers: Logistic Regression, Decision Tree, Random Forest
- Evaluates all models with confusion matrix, accuracy, precision, recall, F1, ROC/AUC
- Compares imbalance handling strategies: baseline vs class_weight='balanced' vs SMOTE
- Performs GridSearchCV for Random Forest with OOB score reporting
- Implements regression side-task: predict fare with MAE, RMSE, R², Adjusted R²
- Creates model comparison table and provides final recommendation
- Saves complete pipeline with joblib and verifies reload capability

## Setup

```bash
cd analytics
pip install -r requirements.txt
```

## Usage

### Run complete analytics pipeline
```bash
# Stage 1: EDA and data cleaning
python 01_eda.py

# Stage 2: Predictive modeling (requires titanic_cleaned.csv from stage 1)
python 02_modeling.py
```

## Output Files

### Data Files
- `titanic.csv` - Original dataset loaded from seaborn (offline fallback)
- `titanic_cleaned.csv` - Cleaned dataset after missing value handling

### Visualization Files (EDA Stage)
- `univariate_analysis.png` - Age and fare distributions with box plots
- `correlation_heatmap.png` - 6×6 correlation matrix heatmap
- `multivariate_data_story.png` - 4 charts building survival argument
- `standardization_comparison.png` - Before/after standardization check

### Visualization Files (Modeling Stage)
- `decision_tree.png` - Decision tree visualization with labeled features
- `roc_curves.png` - ROC curves comparison for all 3 classifiers
- `residual_plot.png` - Residual plot for regression task

### Model Files
- `titanic_pipeline.joblib` - Complete fitted pipeline (preprocessing + best estimator)

## EDA Results and Interpretations

### Missing Value Analysis
- **deck**: 77.22% missing → DROPPED (over 30% threshold)
- **age**: 19.87% missing → IMPUTED with median (5-30% threshold)
- **embarked**: 0.22% missing → DROPPED ROWS (under 5% threshold)
- **embark_town**: 0.22% missing → DROPPED ROWS (under 5% threshold)

### Univariate Analysis
- **Age outliers**: 65 outliers (IQR bounds: [2.50, 54.50])
- **Fare outliers**: 114 outliers (IQR bounds: [-26.76, 65.66])
- **Fare skewness**: Right-skewed (Mean: 32.10 > Median: 14.45 > Mode: 8.05)

### Bivariate Analysis
- **Survival by sex**: Female 74.04%, Male 18.89%
- **Survival by class**: Class 1 62.62%, Class 2 47.28%, Class 3 24.24%
- **Survival by sex and class**: Female Class 1 96.74%, Male Class 3 13.54%

### Correlation Analysis
**Two strongest off-diagonal correlations:**
1. **pclass - fare**: -0.548 (higher class → lower fare)
2. **sibsp - parch**: 0.415 (siblings/spouses correlates with parents/children)

### Multivariate Data Story Interpretations
1. **Survival by Sex and Class**: Women in first class had the highest survival rate (~97%), while men in third class had the lowest (~14%). This shows the combined effect of gender and socioeconomic status on survival.

2. **Age Distribution by Survival**: Children under 10 had notably higher survival rates, reflecting the 'women and children first' evacuation policy. Young adults (20-30) had the lowest survival rates.

3. **Fare Distribution by Survival**: Survivors generally paid higher fares (median ~£26) compared to non-survivors (median ~£10), indicating that wealthier passengers had better access to lifeboats and priority evacuation.

4. **Family Size vs Survival**: Small families (2-4 members) had the highest survival rates, suggesting that having a few family members helped in evacuation. Solo travelers and very large families (7+ members) had lower survival rates.

## Modeling Results

### Classification Model Comparison
| Model | Accuracy | Precision | Recall | F1 | ROC AUC |
|-------|----------|-----------|--------|-----|---------|
| Logistic Regression | 0.8146 | 0.7966 | 0.6912 | 0.7402 | 0.8596 |
| Decision Tree | 0.7584 | 0.7451 | 0.5588 | 0.6387 | 0.8297 |
| Random Forest | 0.8146 | 0.7692 | 0.7353 | 0.7519 | 0.8151 |

### Imbalance Handling Comparison
| Strategy | Precision | Recall | F1 |
|----------|-----------|--------|-----|
| Baseline (No Handling) | 0.7966 | 0.6912 | 0.7402 |
| class_weight='balanced' | 0.7246 | 0.7353 | 0.7299 |
| SMOTE | 0.7353 | 0.7353 | 0.7353 |

**Conclusion**: Baseline performed best for this dataset, though SMOTE provided balanced precision/recall trade-off.

### Random Forest Hyperparameter Tuning
- **Best Parameters**: max_depth=10, max_features=None, n_estimators=50
- **Best CV Accuracy**: 0.8256
- **OOB Score**: 0.8214

### Regression Results (Fare Prediction)
| Metric | Value |
|--------|-------|
| MAE | 16.9027 |
| RMSE | 40.7326 |
| R² | 0.3781 |
| Adjusted R² | 0.3563 |

**Heteroscedasticity**: The residual plot shows a funnel shape with increasing spread as predicted fare increases, indicating heteroscedasticity (non-constant variance). This violates one of the linear regression assumptions.

### Final Recommendation
**Recommended Classifier**: Random Forest

**Reasoning**:
- F1 Score: 0.7519 (best balance of precision and recall)
- ROC AUC: 0.8151 (strong discriminative ability)
- Accuracy: 0.8146 (good overall performance)

Random Forest is recommended as it provides the best balance of precision and recall, indicating it effectively identifies survivors while minimizing false positives. Its ensemble nature also provides robustness against overfitting compared to individual decision trees.

## Key Acceptance Criteria Met

✅ Missing-value percentages reported for all affected columns with threshold-based strategies
✅ titanic.csv saved as offline fallback, dataset loaded exactly once
✅ IQR-based outlier counts reported for age and fare
✅ Fare skewness conclusion with mean/median/mode comparison
✅ All three bivariate breakdowns with numeric survival rates
✅ Correlation matrix on exactly 6 specified columns with two strongest correlations interpreted
✅ 4+ multivariate charts with written interpretations
✅ Exploratory standardization check shown for age and fare
✅ Stratified train/test split with class balance justification
✅ Preprocessing fit on training data only, transform on test data only
✅ All three classifiers trained on identical split with full metric suite
✅ Decision tree visualized via plot_tree with labeled features/classes
✅ Three-way imbalance comparison with written conclusion, SMOTE on training fold only
✅ GridSearchCV best parameters and OOB score reported for RandomForestClassifier(oob_score=True)
✅ Regression task reports all four metrics with heteroscedasticity conclusion
✅ Model comparison table with classifier and regression metrics as separate groups
✅ Final recommendation with specific metric references
✅ Complete pipeline saved with joblib, reloadable and usable on raw new data

## Design Philosophy

- **Single Load**: Dataset loaded once via seaborn, saved as CSV for reproducibility
- **Sequential Pipeline**: EDA → Modeling stages ensure data consistency
- **No Leakage**: All preprocessing fit on training data only
- **Comprehensive Evaluation**: Full metric suite for all models
- **Interpretability**: Written interpretations for all visualizations and results
- **Reproducibility**: All intermediate data and models saved
