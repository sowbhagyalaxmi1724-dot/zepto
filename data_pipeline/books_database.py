"""
Books Database Module for Zepto Data Pipeline
Creates relational database schema with two-table PK/FK design for books data.
Uses SQLite for simplicity (no external database required).
"""

import sqlite3
import pandas as pd
from typing import Optional
from datetime import datetime

# Fixed exchange rate as per project requirements
GBP_TO_INR_RATE = 105.50


class BooksDatabaseManager:
    """Manages SQLite database operations for the books data pipeline."""
    
    def __init__(self, db_path: str = "books_data.db"):
        self.db_path = db_path
        self.conn = None
    
    def connect(self):
        """Establish database connection."""
        self.conn = sqlite3.connect(self.db_path)
        return self.conn
    
    def close(self):
        """Close database connection."""
        if self.conn:
            self.conn.close()
    
    def create_schema(self):
        """
        Create two-table relational schema with proper PK/FK constraints.
        
        Schema Design:
        - categories table (parent) with PK id
        - books table (child) with FK category_id referencing categories.id
        """
        cursor = self.conn.cursor()
        
        # Drop existing tables to ensure clean schema
        cursor.execute("DROP TABLE IF EXISTS books")
        cursor.execute("DROP TABLE IF EXISTS categories")
        
        # Categories table (parent)
        cursor.execute("""
            CREATE TABLE categories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT UNIQUE NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        
        # Books table (child with FK)
        cursor.execute("""
            CREATE TABLE books (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                price_gbp REAL NOT NULL,
                rating INTEGER NOT NULL CHECK(rating >= 0 AND rating <= 5),
                in_stock BOOLEAN NOT NULL DEFAULT 0,
                price_inr REAL NOT NULL,
                category_id INTEGER NOT NULL,
                product_url TEXT,
                cleaned_at TIMESTAMP,
                FOREIGN KEY (category_id) REFERENCES categories(id) ON DELETE CASCADE,
                UNIQUE(title, category_id)
            )
        """)
        
        # Create indexes for performance
        cursor.execute("CREATE INDEX idx_books_category ON books(category_id)")
        cursor.execute("CREATE INDEX idx_books_rating ON books(rating)")
        cursor.execute("CREATE INDEX idx_books_price ON books(price_gbp)")
        cursor.execute("CREATE INDEX idx_books_stock ON books(in_stock)")
        
        self.conn.commit()
        print("Database schema created successfully")
        print("Schema: Two-table design with PK/FK relationship (categories -> books)")
    
    def insert_categories(self, df: pd.DataFrame) -> int:
        """
        Insert category data into database.
        
        Args:
            df: Cleaned categories DataFrame
            
        Returns:
            Number of rows inserted
        """
        cursor = self.conn.cursor()
        
        # Insert data using SQL to preserve schema with id column
        for _, row in df.iterrows():
            cursor.execute(
                "INSERT INTO categories (name, created_at) VALUES (?, ?)",
                (row['name'], row['created_at'])
            )
        
        self.conn.commit()
        print(f"Inserted {len(df)} categories into database")
        return len(df)
    
    def insert_books(self, df: pd.DataFrame) -> int:
        """
        Insert book data into database with FK mapping.
        
        Args:
            df: Cleaned books DataFrame
            
        Returns:
            Number of rows inserted
        """
        cursor = self.conn.cursor()
        
        # First, get category_id mapping
        cursor.execute("SELECT id, name FROM categories")
        category_map = {row[1]: row[0] for row in cursor.fetchall()}
        
        # Map category names to IDs and insert using SQL
        inserted_count = 0
        for _, row in df.iterrows():
            category_id = category_map.get(row['category'])
            if category_id is None:
                print(f"Warning: Category '{row['category']}' not found in database, skipping book")
                continue
            
            cursor.execute(
                """INSERT INTO books (title, price_gbp, rating, in_stock, price_inr, 
                   category_id, product_url, cleaned_at) 
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (row['title'], row['price_gbp'], row['rating'], row['in_stock'],
                 row['price_inr'], category_id, row['product_url'], row['cleaned_at'])
            )
            inserted_count += 1
        
        self.conn.commit()
        print(f"Inserted {inserted_count} books into database")
        return inserted_count
    
    def get_data_summary(self) -> dict:
        """Get summary statistics of stored data."""
        cursor = self.conn.cursor()
        
        summary = {}
        
        # Book counts
        cursor.execute("SELECT COUNT(*) FROM books")
        summary['total_books'] = cursor.fetchone()[0]
        
        cursor.execute("SELECT COUNT(DISTINCT category_id) FROM books")
        summary['unique_categories'] = cursor.fetchone()[0]
        
        cursor.execute("SELECT AVG(price_gbp), MIN(price_gbp), MAX(price_gbp) FROM books")
        row = cursor.fetchone()
        summary['price_stats'] = {
            'avg_gbp': row[0],
            'min_gbp': row[1],
            'max_gbp': row[2]
        }
        
        cursor.execute("SELECT AVG(price_inr), MIN(price_inr), MAX(price_inr) FROM books")
        row = cursor.fetchone()
        summary['price_inr_stats'] = {
            'avg_inr': row[0],
            'min_inr': row[1],
            'max_inr': row[2]
        }
        
        cursor.execute("SELECT AVG(rating), MIN(rating), MAX(rating) FROM books")
        row = cursor.fetchone()
        summary['rating_stats'] = {
            'avg': row[0],
            'min': row[1],
            'max': row[2]
        }
        
        cursor.execute("SELECT COUNT(*) FROM books WHERE in_stock = 1")
        summary['in_stock_count'] = cursor.fetchone()[0]
        
        return summary
    
    def execute_query(self, query: str) -> pd.DataFrame:
        """Execute custom SQL query and return as DataFrame."""
        return pd.read_sql_query(query, self.conn)


def main():
    """Main execution function."""
    db = BooksDatabaseManager()
    db.connect()
    
    try:
        # Create schema
        db.create_schema()
        
        # Load cleaned data
        books_df = pd.read_csv('clean_books.csv')
        categories_df = pd.read_csv('clean_categories.csv')
        
        # Insert data (categories first for FK constraint)
        db.insert_categories(categories_df)
        db.insert_books(books_df)
        
        # Print summary
        summary = db.get_data_summary()
        print("\n=== Database Summary ===")
        print(f"Total Books: {summary['total_books']}")
        print(f"Unique Categories: {summary['unique_categories']}")
        print(f"Price Range (GBP): £{summary['price_stats']['min_gbp']:.2f} - £{summary['price_stats']['max_gbp']:.2f}")
        print(f"Average Price (GBP): £{summary['price_stats']['avg_gbp']:.2f}")
        print(f"Price Range (INR): ₹{summary['price_inr_stats']['min_inr']:.2f} - ₹{summary['price_inr_stats']['max_inr']:.2f}")
        print(f"Average Price (INR): ₹{summary['price_inr_stats']['avg_inr']:.2f}")
        print(f"Rating Range: {summary['rating_stats']['min']:.0f} - {summary['rating_stats']['max']:.0f}")
        print(f"Average Rating: {summary['rating_stats']['avg']:.2f}")
        print(f"Books In Stock: {summary['in_stock_count']}/{summary['total_books']}")
        print(f"\nExchange Rate Used: 1 GBP = {GBP_TO_INR_RATE} INR (fixed)")
        
    finally:
        db.close()


if __name__ == "__main__":
    main()
