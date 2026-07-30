"""
Data Profiler Module for Analytics Pipeline
Performs comprehensive data profiling and statistical analysis.
"""

import pandas as pd
import numpy as np
from sqlalchemy import create_engine
from typing import Dict, List
import json


class DataProfiler:
    """Profiles and analyzes customer-style data."""
    
    def __init__(self, db_path: str = "../data_pipeline/zepto_data.db"):
        self.engine = create_engine(f'sqlite:///{db_path}')
        self.profiles = {}
    
    def load_data(self) -> Dict[str, pd.DataFrame]:
        """Load data from database into DataFrames."""
        data = {}
        
        try:
            data['products'] = pd.read_sql("SELECT * FROM products", self.engine)
            data['users'] = pd.read_sql("SELECT * FROM users", self.engine)
            data['categories'] = pd.read_sql("SELECT * FROM categories", self.engine)
            
            print(f"Loaded {len(data['products'])} products")
            print(f"Loaded {len(data['users'])} users")
            print(f"Loaded {len(data['categories'])} categories")
            
        except Exception as e:
            print(f"Error loading data: {e}")
        
        return data
    
    def profile_products(self, df: pd.DataFrame) -> Dict:
        """
        Generate comprehensive profile for products data.
        
        Returns:
            Dictionary with profiling statistics
        """
        profile = {
            'basic_stats': {
                'total_records': len(df),
                'total_columns': len(df.columns),
                'memory_usage_mb': df.memory_usage(deep=True).sum() / 1024 / 1024
            },
            'numeric_stats': {},
            'categorical_stats': {},
            'missing_values': {},
            'data_quality': {}
        }
        
        # Numeric columns analysis
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            profile['numeric_stats'][col] = {
                'count': df[col].count(),
                'mean': float(df[col].mean()) if df[col].count() > 0 else None,
                'std': float(df[col].std()) if df[col].count() > 0 else None,
                'min': float(df[col].min()) if df[col].count() > 0 else None,
                'max': float(df[col].max()) if df[col].count() > 0 else None,
                'median': float(df[col].median()) if df[col].count() > 0 else None,
                'q25': float(df[col].quantile(0.25)) if df[col].count() > 0 else None,
                'q75': float(df[col].quantile(0.75)) if df[col].count() > 0 else None
            }
        
        # Categorical columns analysis
        categorical_cols = df.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            unique_count = df[col].nunique()
            profile['categorical_stats'][col] = {
                'unique_values': int(unique_count),
                'most_common': df[col].value_counts().head(5).to_dict() if unique_count > 0 else {}
            }
        
        # Missing values analysis
        for col in df.columns:
            missing_count = df[col].isnull().sum()
            profile['missing_values'][col] = {
                'missing_count': int(missing_count),
                'missing_percentage': float(missing_count / len(df) * 100)
            }
        
        # Data quality metrics
        profile['data_quality'] = {
            'duplicate_rows': int(df.duplicated().sum()),
            'completeness_score': float((1 - df.isnull().sum().sum() / (len(df) * len(df.columns))) * 100)
        }
        
        self.profiles['products'] = profile
        return profile
    
    def profile_users(self, df: pd.DataFrame) -> Dict:
        """Generate comprehensive profile for users data."""
        profile = {
            'basic_stats': {
                'total_records': len(df),
                'total_columns': len(df.columns),
                'memory_usage_mb': df.memory_usage(deep=True).sum() / 1024 / 1024
            },
            'numeric_stats': {},
            'categorical_stats': {},
            'missing_values': {},
            'data_quality': {}
        }
        
        # Numeric columns
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            profile['numeric_stats'][col] = {
                'count': int(df[col].count()),
                'mean': float(df[col].mean()) if df[col].count() > 0 else None,
                'std': float(df[col].std()) if df[col].count() > 0 else None,
                'min': float(df[col].min()) if df[col].count() > 0 else None,
                'max': float(df[col].max()) if df[col].count() > 0 else None
            }
        
        # Categorical columns
        categorical_cols = df.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            unique_count = df[col].nunique()
            profile['categorical_stats'][col] = {
                'unique_values': int(unique_count),
                'most_common': df[col].value_counts().head(3).to_dict() if unique_count > 0 else {}
            }
        
        # Missing values
        for col in df.columns:
            missing_count = df[col].isnull().sum()
            profile['missing_values'][col] = {
                'missing_count': int(missing_count),
                'missing_percentage': float(missing_count / len(df) * 100)
            }
        
        # Data quality
        profile['data_quality'] = {
            'duplicate_rows': int(df.duplicated().sum()),
            'completeness_score': float((1 - df.isnull().sum().sum() / (len(df) * len(df.columns))) * 100)
        }
        
        self.profiles['users'] = profile
        return profile
    
    def generate_correlation_analysis(self, df: pd.DataFrame) -> Dict:
        """Generate correlation analysis for numeric columns."""
        numeric_df = df.select_dtypes(include=[np.number])
        
        if len(numeric_df.columns) < 2:
            return {'message': 'Insufficient numeric columns for correlation analysis'}
        
        correlation_matrix = numeric_df.corr()
        
        # Find high correlations
        high_correlations = []
        for i in range(len(correlation_matrix.columns)):
            for j in range(i + 1, len(correlation_matrix.columns)):
                corr_value = correlation_matrix.iloc[i, j]
                if abs(corr_value) > 0.5:  # Threshold for high correlation
                    high_correlations.append({
                        'feature_1': correlation_matrix.columns[i],
                        'feature_2': correlation_matrix.columns[j],
                        'correlation': float(corr_value)
                    })
        
        return {
            'correlation_matrix': correlation_matrix.to_dict(),
            'high_correlations': high_correlations
        }
    
    def save_profiles(self, output_file: str = "data_profiles.json"):
        """Save profiling results to JSON file."""
        with open(output_file, 'w') as f:
            json.dump(self.profiles, f, indent=2)
        print(f"Profiles saved to {output_file}")
    
    def print_summary(self):
        """Print a summary of profiling results."""
        print("\n=== Data Profiling Summary ===")
        
        for table_name, profile in self.profiles.items():
            print(f"\n{table_name.upper()} Table:")
            print(f"  Total Records: {profile['basic_stats']['total_records']}")
            print(f"  Total Columns: {profile['basic_stats']['total_columns']}")
            print(f"  Completeness Score: {profile['data_quality']['completeness_score']:.2f}%")
            print(f"  Duplicate Rows: {profile['data_quality']['duplicate_rows']}")


def main():
    """Main execution function."""
    profiler = DataProfiler()
    
    # Load data
    data = profiler.load_data()
    
    if not data:
        print("No data loaded. Ensure database exists.")
        return
    
    # Profile products
    if 'products' in data:
        print("\nProfiling products...")
        profiler.profile_products(data['products'])
        
        # Correlation analysis for products
        corr_analysis = profiler.generate_correlation_analysis(data['products'])
        profiler.profiles['products']['correlation_analysis'] = corr_analysis
    
    # Profile users
    if 'users' in data:
        print("\nProfiling users...")
        profiler.profile_users(data['users'])
        
        # Correlation analysis for users
        corr_analysis = profiler.generate_correlation_analysis(data['users'])
        profiler.profiles['users']['correlation_analysis'] = corr_analysis
    
    # Save profiles
    profiler.save_profiles()
    
    # Print summary
    profiler.print_summary()


if __name__ == "__main__":
    main()
