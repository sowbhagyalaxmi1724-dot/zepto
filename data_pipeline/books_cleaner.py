"""
Books Cleaner Module for Zepto Data Pipeline
Cleans and transforms raw scraped book data into structured format.
"""

import pandas as pd
import json
from typing import Dict, List
import numpy as np

# Fixed exchange rate as per project requirements
GBP_TO_INR_RATE = 105.50


class BooksCleaner:
    """Cleans and validates scraped book data."""
    
    def __init__(self):
        self.cleaning_stats = {
            'books_processed': 0,
            'books_cleaned': 0,
            'categories_processed': 0
        }
    
    def clean_books(self, raw_books: List[Dict]) -> pd.DataFrame:
        """
        Clean book data by handling missing values, standardizing formats,
        and validating data types.
        
        Args:
            raw_books: List of raw book dictionaries
            
        Returns:
            Cleaned pandas DataFrame
        """
        self.cleaning_stats['books_processed'] = len(raw_books)
        
        # Convert to DataFrame
        df = pd.DataFrame(raw_books)
        
        # Standardize column names
        df.columns = df.columns.str.lower().str.replace(' ', '_')
        
        # Handle missing values
        df['title'] = df['title'].fillna('Unknown Book')
        df['category'] = df['category'].fillna('uncategorized')
        df['product_url'] = df['product_url'].fillna('')
        
        # Validate and clean numeric fields
        df['price_gbp'] = pd.to_numeric(df['price_gbp'], errors='coerce').fillna(0.0)
        df['rating'] = pd.to_numeric(df['rating'], errors='coerce').fillna(0).astype(int)
        
        # Ensure rating is within 1-5 range
        df['rating'] = df['rating'].clip(0, 5)
        
        # Validate boolean field
        df['in_stock'] = df['in_stock'].fillna(False).astype(bool)
        
        # Recalculate price_inr to ensure consistency with fixed rate
        df['price_inr'] = (df['price_gbp'] * GBP_TO_INR_RATE).round(2)
        
        # Clean text fields
        df['title'] = df['title'].str.strip()
        df['category'] = df['category'].str.strip().str.lower()
        
        # Remove duplicates based on title and category
        initial_count = len(df)
        df = df.drop_duplicates(subset=['title', 'category'])
        duplicates_removed = initial_count - len(df)
        
        # Add metadata
        df['cleaned_at'] = pd.Timestamp.now()
        
        self.cleaning_stats['books_cleaned'] = len(df)
        
        print(f"Cleaned {len(df)} books (removed {duplicates_removed} duplicates)")
        print(f"Price range (GBP): £{df['price_gbp'].min():.2f} - £{df['price_gbp'].max():.2f}")
        print(f"Price range (INR): ₹{df['price_inr'].min():.2f} - ₹{df['price_inr'].max():.2f}")
        print(f"Categories: {df['category'].nunique()} unique")
        print(f"Average rating: {df['rating'].mean():.2f}")
        print(f"Books in stock: {df['in_stock'].sum()}/{len(df)}")
        
        return df
    
    def clean_categories(self, raw_categories: List[str]) -> pd.DataFrame:
        """
        Clean category data.
        
        Args:
            raw_categories: List of category names
            
        Returns:
            Cleaned pandas DataFrame
        """
        self.cleaning_stats['categories_processed'] = len(raw_categories)
        
        # Convert to DataFrame
        df = pd.DataFrame({'name': raw_categories})
        
        # Standardize category names
        df['name'] = df['name'].str.strip().str.lower()
        
        # Remove duplicates
        df = df.drop_duplicates()
        
        # Add metadata
        df['created_at'] = pd.Timestamp.now()
        
        print(f"Cleaned {len(df)} categories")
        
        return df
    
    def get_cleaning_report(self) -> Dict:
        """Generate cleaning statistics report."""
        return self.cleaning_stats


def main():
    """Main execution function."""
    # Load raw data
    try:
        with open('raw_books.json', 'r') as f:
            raw_books = json.load(f)
    except FileNotFoundError:
        print("No raw books found. Run books_scraper.py first.")
        return
    
    try:
        with open('raw_categories.json', 'r') as f:
            raw_categories = json.load(f)
    except FileNotFoundError:
        raw_categories = []
    
    # Clean data
    cleaner = BooksCleaner()
    
    if raw_books:
        books_df = cleaner.clean_books(raw_books)
        books_df.to_csv('clean_books.csv', index=False)
        print("Cleaned books saved to clean_books.csv")
    
    if raw_categories:
        categories_df = cleaner.clean_categories(raw_categories)
        categories_df.to_csv('clean_categories.csv', index=False)
        print("Cleaned categories saved to clean_categories.csv")
    
    # Print cleaning report
    report = cleaner.get_cleaning_report()
    print("\n=== Cleaning Report ===")
    print(f"Books: {report['books_processed']} processed, {report['books_cleaned']} cleaned")
    print(f"Categories: {report['categories_processed']} processed")


if __name__ == "__main__":
    main()
