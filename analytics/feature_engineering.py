"""
Feature Engineering Module for Analytics Pipeline
Creates and transforms features for machine learning models.
"""

import pandas as pd
import numpy as np
from typing import Dict, List
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sqlalchemy import create_engine


class FeatureEngineer:
    """Engineers features for predictive modeling."""
    
    def __init__(self, db_path: str = "../data_pipeline/zepto_data.db"):
        self.engine = create_engine(f'sqlite:///{db_path}')
        self.scalers = {}
        self.encoders = {}
    
    def load_data(self) -> pd.DataFrame:
        """Load and merge data for feature engineering."""
        products = pd.read_sql("SELECT * FROM products", self.engine)
        users = pd.read_sql("SELECT * FROM users", self.engine)
        
        print(f"Loaded {len(products)} products and {len(users)} users")
        
        return products, users
    
    def create_product_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create engineered features for products.
        
        Features created:
        - Price category (low, medium, high)
        - Rating tier (based on rating_rate)
        - Popularity score (based on rating_count)
        - Category popularity
        - Price per rating (value metric)
        """
        df = df.copy()
        
        # Price category
        df['price_category'] = pd.cut(
            df['price'],
            bins=[0, 20, 50, 100, float('inf')],
            labels=['low', 'medium', 'high', 'premium']
        )
        
        # Rating tier
        df['rating_tier'] = pd.cut(
            df['rating_rate'],
            bins=[0, 2, 3, 4, 5],
            labels=['poor', 'fair', 'good', 'excellent']
        )
        
        # Popularity score (normalized rating count)
        df['popularity_score'] = np.log1p(df['rating_count'])
        
        # Category encoding (frequency-based)
        category_counts = df['category'].value_counts()
        df['category_popularity'] = df['category'].map(category_counts)
        
        # Price per rating (value metric)
        df['price_per_rating'] = np.where(
            df['rating_rate'] > 0,
            df['price'] / df['rating_rate'],
            df['price']
        )
        
        # Description length (text feature)
        df['description_length'] = df['description'].str.len()
        
        # Title word count
        df['title_word_count'] = df['title'].str.split().str.len()
        
        print(f"Created product features. Shape: {df.shape}")
        return df
    
    def create_user_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create engineered features for users.
        
        Features created:
        - Email domain
        - Username length
        - Has valid email
        - City category
        - Geolocation features
        """
        df = df.copy()
        
        # Email domain
        df['email_domain'] = df['email'].str.split('@').str[1]
        
        # Username length
        df['username_length'] = df['username'].str.len()
        
        # Name length
        df['name_length'] = df['name'].str.len()
        
        # City category (if available)
        if 'addr_city' in df.columns:
            df['has_city'] = df['addr_city'].notna().astype(int)
        
        # Geolocation distance from origin (0,0)
        if 'addr_geolocation_lat' in df.columns and 'addr_geolocation_long' in df.columns:
            df['geo_distance'] = np.sqrt(
                df['addr_geolocation_lat']**2 + df['addr_geolocation_long']**2
            )
        
        print(f"Created user features. Shape: {df.shape}")
        return df
    
    def encode_categorical_features(self, df: pd.DataFrame, categorical_cols: List[str]) -> pd.DataFrame:
        """
        Encode categorical features using label encoding.
        
        Args:
            df: DataFrame with categorical columns
            categorical_cols: List of categorical column names
            
        Returns:
            DataFrame with encoded features
        """
        df = df.copy()
        
        for col in categorical_cols:
            if col in df.columns:
                # Fill missing values
                df[col] = df[col].fillna('unknown')
                
                # Create and fit encoder
                le = LabelEncoder()
                df[f'{col}_encoded'] = le.fit_transform(df[col].astype(str))
                
                # Store encoder for later use
                self.encoders[col] = le
        
        print(f"Encoded {len(categorical_cols)} categorical features")
        return df
    
    def scale_numeric_features(self, df: pd.DataFrame, numeric_cols: List[str]) -> pd.DataFrame:
        """
        Scale numeric features using StandardScaler.
        
        Args:
            df: DataFrame with numeric columns
            numeric_cols: List of numeric column names
            
        Returns:
            DataFrame with scaled features
        """
        df = df.copy()
        
        for col in numeric_cols:
            if col in df.columns:
                # Fill missing values with median
                median_val = df[col].median()
                df[col] = df[col].fillna(median_val)
                
                # Create and fit scaler
                scaler = StandardScaler()
                df[f'{col}_scaled'] = scaler.fit_transform(df[[col]])
                
                # Store scaler for later use
                self.scalers[col] = scaler
        
        print(f"Scaled {len(numeric_cols)} numeric features")
        return df
    
    def create_target_variable(self, df: pd.DataFrame, target_type: str = 'price_category') -> pd.Series:
        """
        Create target variable for supervised learning.
        
        Args:
            df: DataFrame with features
            target_type: Type of target variable to create
            
        Returns:
            Series with target values
        """
        if target_type == 'price_category':
            # Binary classification: high price vs low price
            median_price = df['price'].median()
            return (df['price'] > median_price).astype(int)
        
        elif target_type == 'rating_tier':
            # Multi-class classification based on rating
            return pd.cut(
                df['rating_rate'],
                bins=[0, 2, 3, 4, 5],
                labels=[0, 1, 2, 3]
            ).astype(int)
        
        elif target_type == 'popularity':
            # Regression: predict rating count
            return df['rating_count']
        
        else:
            raise ValueError(f"Unknown target type: {target_type}")
    
    def prepare_modeling_dataset(self, products_df: pd.DataFrame, target_type: str = 'price_category') -> Dict:
        """
        Prepare complete dataset for modeling.
        
        Args:
            products_df: Products DataFrame
            target_type: Type of target variable
            
        Returns:
            Dictionary with X (features) and y (target)
        """
        # Create features
        df = self.create_product_features(products_df)
        
        # Select feature columns
        feature_cols = [
            'price', 'rating_rate', 'rating_count',
            'popularity_score', 'category_popularity',
            'price_per_rating', 'description_length', 'title_word_count'
        ]
        
        # Ensure all feature columns exist
        available_features = [col for col in feature_cols if col in df.columns]
        
        X = df[available_features].copy()
        
        # Handle missing values
        X = X.fillna(X.median())
        
        # Create target
        y = self.create_target_variable(df, target_type)
        
        print(f"Prepared modeling dataset: {X.shape[0]} samples, {X.shape[1]} features")
        print(f"Target distribution: {y.value_counts().to_dict()}")
        
        return {'X': X, 'y': y, 'feature_names': available_features}


def main():
    """Main execution function."""
    engineer = FeatureEngineer()
    
    # Load data
    products_df, users_df = engineer.load_data()
    
    # Create product features
    products_with_features = engineer.create_product_features(products_df)
    
    # Create user features
    users_with_features = engineer.create_user_features(users_df)
    
    # Encode categorical features
    cat_cols = ['price_category', 'rating_tier', 'category']
    products_encoded = engineer.encode_categorical_features(products_with_features, cat_cols)
    
    # Scale numeric features
    num_cols = ['price', 'rating_rate', 'rating_count', 'popularity_score']
    products_scaled = engineer.scale_numeric_features(products_encoded, num_cols)
    
    # Prepare modeling dataset
    modeling_data = engineer.prepare_modeling_dataset(products_df, target_type='price_category')
    
    # Save engineered features
    products_with_features.to_csv('engineered_products.csv', index=False)
    users_with_features.to_csv('engineered_users.csv', index=False)
    
    print("\nFeature engineering complete. Files saved.")
    
    return modeling_data


if __name__ == "__main__":
    main()
