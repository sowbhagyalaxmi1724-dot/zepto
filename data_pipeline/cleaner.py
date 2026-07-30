"""
Data Cleaner Module for Zepto Data Pipeline
Cleans and transforms raw scraped data into structured format.
"""

import pandas as pd
import json
import re
from typing import Dict, List
import numpy as np


class DataCleaner:
    """Cleans and validates scraped data."""
    
    def __init__(self):
        self.cleaning_stats = {
            'products_processed': 0,
            'products_cleaned': 0,
            'users_processed': 0,
            'users_cleaned': 0
        }
    
    def clean_products(self, raw_products: List[Dict]) -> pd.DataFrame:
        """
        Clean product data by handling missing values, standardizing formats,
        and validating data types.
        
        Args:
            raw_products: List of raw product dictionaries
            
        Returns:
            Cleaned pandas DataFrame
        """
        self.cleaning_stats['products_processed'] = len(raw_products)
        
        # Convert to DataFrame
        df = pd.DataFrame(raw_products)
        
        # Standardize column names
        df.columns = df.columns.str.lower().str.replace(' ', '_')
        
        # Handle missing values
        df['title'] = df['title'].fillna('Unknown Product')
        df['price'] = df['price'].fillna(0.0)
        df['description'] = df['description'].fillna('No description available')
        df['category'] = df['category'].fillna('uncategorized')
        df['image'] = df['image'].fillna('')
        
        # Clean text fields
        df['title'] = df['title'].str.strip()
        df['description'] = df['description'].str.strip()
        df['category'] = df['category'].str.strip().str.lower()
        
        # Validate numeric fields
        df['price'] = pd.to_numeric(df['price'], errors='coerce').fillna(0.0)
        df['rating_rate'] = pd.to_numeric(df.get('rating_rate', 0), errors='coerce').fillna(0.0)
        df['rating_count'] = pd.to_numeric(df.get('rating_count', 0), errors='coerce').fillna(0).astype(int)
        
        # Remove duplicates
        initial_count = len(df)
        df = df.drop_duplicates(subset=['id', 'title'])
        duplicates_removed = initial_count - len(df)
        
        # Add metadata
        df['cleaned_at'] = pd.Timestamp.now()
        
        self.cleaning_stats['products_cleaned'] = len(df)
        
        print(f"Cleaned {len(df)} products (removed {duplicates_removed} duplicates)")
        print(f"Price range: ${df['price'].min():.2f} - ${df['price'].max():.2f}")
        print(f"Categories: {df['category'].nunique()} unique")
        
        return df
    
    def clean_users(self, raw_users: List[Dict]) -> pd.DataFrame:
        """
        Clean user data by standardizing formats and validating fields.
        
        Args:
            raw_users: List of raw user dictionaries
            
        Returns:
            Cleaned pandas DataFrame
        """
        self.cleaning_stats['users_processed'] = len(raw_users)
        
        # Convert to DataFrame
        df = pd.DataFrame(raw_users)
        
        # Standardize column names
        df.columns = df.columns.str.lower().str.replace(' ', '_')
        
        # Handle nested structures
        if 'address' in df.columns:
            address_df = pd.json_normalize(df['address'])
            address_df.columns = [f'addr_{col}' for col in address_df.columns]
            df = pd.concat([df.drop('address', axis=1), address_df], axis=1)
        
        # Handle missing values
        df['name'] = df.get('name', {}).apply(lambda x: x.get('firstname', '') + ' ' + x.get('lastname', '') if isinstance(x, dict) else str(x))
        df['email'] = df['email'].fillna('unknown@example.com').str.lower().str.strip()
        df['username'] = df['username'].fillna('unknown_user').str.strip()
        df['phone'] = df['phone'].fillna('000-000-0000')
        
        # Validate email format
        email_pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
        df['email_valid'] = df['email'].str.match(email_pattern, na=False)
        
        # Add metadata
        df['cleaned_at'] = pd.Timestamp.now()
        
        self.cleaning_stats['users_cleaned'] = len(df)
        
        print(f"Cleaned {len(df)} users")
        print(f"Valid emails: {df['email_valid'].sum()}/{len(df)}")
        
        return df
    
    def get_cleaning_report(self) -> Dict:
        """Generate cleaning statistics report."""
        return self.cleaning_stats


def main():
    """Main execution function."""
    # Load raw data
    try:
        with open('raw_products.json', 'r') as f:
            raw_products = json.load(f)
    except FileNotFoundError:
        print("No raw products found. Run scraper.py first.")
        return
    
    try:
        with open('raw_users.json', 'r') as f:
            raw_users = json.load(f)
    except FileNotFoundError:
        raw_users = []
    
    # Clean data
    cleaner = DataCleaner()
    
    if raw_products:
        products_df = cleaner.clean_products(raw_products)
        products_df.to_csv('clean_products.csv', index=False)
        print("Cleaned products saved to clean_products.csv")
    
    if raw_users:
        users_df = cleaner.clean_users(raw_users)
        users_df.to_csv('clean_users.csv', index=False)
        print("Cleaned users saved to clean_users.csv")
    
    # Print cleaning report
    report = cleaner.get_cleaning_report()
    print("\n=== Cleaning Report ===")
    print(f"Products: {report['products_processed']} processed, {report['products_cleaned']} cleaned")
    print(f"Users: {report['users_processed']} processed, {report['users_cleaned']} cleaned")


if __name__ == "__main__":
    main()
