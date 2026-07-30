"""
Database Module for Zepto Data Pipeline
Creates relational database schema and stores cleaned data.
Uses SQLite for simplicity (no external database required).
"""

import sqlite3
import pandas as pd
from typing import Optional
from datetime import datetime


class DatabaseManager:
    """Manages SQLite database operations for the data pipeline."""
    
    def __init__(self, db_path: str = "zepto_data.db"):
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
        """Create relational database schema with proper constraints and indexes."""
        cursor = self.conn.cursor()
        
        # Products table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS products (
                id INTEGER PRIMARY KEY,
                title TEXT NOT NULL,
                price REAL NOT NULL,
                description TEXT,
                category TEXT NOT NULL,
                image TEXT,
                rating_rate REAL DEFAULT 0,
                rating_count INTEGER DEFAULT 0,
                cleaned_at TIMESTAMP,
                UNIQUE(id, title)
            )
        """)
        
        # Users table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY,
                username TEXT UNIQUE NOT NULL,
                email TEXT NOT NULL,
                name TEXT,
                phone TEXT,
                addr_city TEXT,
                addr_street TEXT,
                addr_number TEXT,
                addr_zipcode TEXT,
                addr_geolocation_lat REAL,
                addr_geolocation_long REAL,
                email_valid BOOLEAN DEFAULT 0,
                cleaned_at TIMESTAMP
            )
        """)
        
        # Categories table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS categories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT UNIQUE NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        
        # Create indexes for performance
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_products_category ON products(category)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_products_price ON products(price)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_users_email ON users(email)")
        
        self.conn.commit()
        print("Database schema created successfully")
    
    def insert_products(self, df: pd.DataFrame) -> int:
        """
        Insert cleaned product data into database.
        
        Args:
            df: Cleaned products DataFrame
            
        Returns:
            Number of rows inserted
        """
        # Select only relevant columns
        columns = ['id', 'title', 'price', 'description', 'category', 'image', 
                   'rating_rate', 'rating_count', 'cleaned_at']
        df_to_insert = df[columns].copy()
        
        # Convert to SQL and insert
        rows_inserted = df_to_insert.to_sql(
            'products', 
            self.conn, 
            if_exists='replace', 
            index=False
        )
        
        print(f"Inserted {len(df_to_insert)} products into database")
        return len(df_to_insert)
    
    def insert_users(self, df: pd.DataFrame) -> int:
        """
        Insert cleaned user data into database.
        
        Args:
            df: Cleaned users DataFrame
            
        Returns:
            Number of rows inserted
        """
        # Select and rename columns
        column_mapping = {
            'addr_geolocation_lat': 'addr_geolocation_lat',
            'addr_geolocation_long': 'addr_geolocation_long'
        }
        
        # Get available columns
        available_cols = [col for col in df.columns if col in column_mapping or col in df.columns]
        df_to_insert = df[available_cols].copy()
        
        rows_inserted = df_to_insert.to_sql(
            'users',
            self.conn,
            if_exists='replace',
            index=False
        )
        
        print(f"Inserted {len(df_to_insert)} users into database")
        return len(df_to_insert)
    
    def insert_categories(self, categories: list) -> int:
        """Insert categories into database."""
        cursor = self.conn.cursor()
        inserted = 0
        
        for cat in categories:
            try:
                cursor.execute(
                    "INSERT OR IGNORE INTO categories (name, created_at) VALUES (?, ?)",
                    (cat, datetime.now())
                )
                if cursor.rowcount > 0:
                    inserted += 1
            except sqlite3.Error as e:
                print(f"Error inserting category {cat}: {e}")
        
        self.conn.commit()
        print(f"Inserted {inserted} categories into database")
        return inserted
    
    def get_data_summary(self) -> dict:
        """Get summary statistics of stored data."""
        cursor = self.conn.cursor()
        
        summary = {}
        
        # Product counts
        cursor.execute("SELECT COUNT(*) FROM products")
        summary['total_products'] = cursor.fetchone()[0]
        
        cursor.execute("SELECT COUNT(DISTINCT category) FROM products")
        summary['unique_categories'] = cursor.fetchone()[0]
        
        cursor.execute("SELECT AVG(price), MIN(price), MAX(price) FROM products")
        row = cursor.fetchone()
        summary['price_stats'] = {
            'avg': row[0],
            'min': row[1],
            'max': row[2]
        }
        
        # User counts
        cursor.execute("SELECT COUNT(*) FROM users")
        summary['total_users'] = cursor.fetchone()[0]
        
        return summary
    
    def execute_query(self, query: str) -> pd.DataFrame:
        """Execute custom SQL query and return as DataFrame."""
        return pd.read_sql_query(query, self.conn)


def main():
    """Main execution function."""
    db = DatabaseManager()
    db.connect()
    
    try:
        # Create schema
        db.create_schema()
        
        # Load cleaned data
        products_df = pd.read_csv('clean_products.csv')
        
        try:
            users_df = pd.read_csv('clean_users.csv')
        except FileNotFoundError:
            users_df = None
        
        # Insert data
        db.insert_products(products_df)
        
        if users_df is not None:
            db.insert_users(users_df)
        
        # Print summary
        summary = db.get_data_summary()
        print("\n=== Database Summary ===")
        print(f"Total Products: {summary['total_products']}")
        print(f"Unique Categories: {summary['unique_categories']}")
        print(f"Price Range: ${summary['price_stats']['min']:.2f} - ${summary['price_stats']['max']:.2f}")
        print(f"Average Price: ${summary['price_stats']['avg']:.2f}")
        print(f"Total Users: {summary['total_users']}")
        
    finally:
        db.close()


if __name__ == "__main__":
    main()
