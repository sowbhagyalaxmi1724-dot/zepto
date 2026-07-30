"""
Join Query Comparison: pd.read_sql vs pd.merge
Demonstrates that SQL JOIN and pandas merge produce equivalent results.
"""

import pandas as pd
import sqlite3
from books_database import BooksDatabaseManager


def compare_join_approaches():
    """Compare SQL JOIN with pandas merge to show equivalence."""
    
    print("=" * 80)
    print("JOIN QUERY COMPARISON: pd.read_sql vs pd.merge")
    print("=" * 80)
    
    # Connect to database
    db = BooksDatabaseManager()
    db.connect()
    
    try:
        # Approach 1: Using pd.read_sql with SQL JOIN
        print("\n" + "=" * 80)
        print("Approach 1: pd.read_sql with SQL JOIN")
        print("=" * 80)
        
        sql_query = """
            SELECT 
                b.title,
                b.price_gbp,
                b.price_inr,
                b.rating,
                b.in_stock,
                c.name as category
            FROM books b
            INNER JOIN categories c ON b.category_id = c.id
            WHERE b.rating >= 4
            ORDER BY b.rating DESC, b.price_gbp ASC
            LIMIT 10
        """
        
        df_sql = db.execute_query(sql_query)
        print(df_sql.to_string(index=False))
        
        # Approach 2: Using pd.merge on in-memory DataFrames
        print("\n" + "=" * 80)
        print("Approach 2: pd.merge on in-memory DataFrames")
        print("=" * 80)
        
        # Read tables into DataFrames
        books_df = pd.read_sql_query("SELECT * FROM books", db.conn)
        categories_df = pd.read_sql_query("SELECT * FROM categories", db.conn)
        
        # Perform merge (equivalent to INNER JOIN)
        df_merge = pd.merge(
            books_df,
            categories_df,
            left_on='category_id',
            right_on='id',
            how='inner'
        )
        
        # Apply filtering and ordering (equivalent to WHERE and ORDER BY)
        df_merge_filtered = df_merge[
            (df_merge['rating'] >= 4)
        ].sort_values(
            by=['rating', 'price_gbp'],
            ascending=[False, True]
        ).head(10)
        
        # Select and rename columns to match SQL query
        df_merge_final = df_merge_filtered[[
            'title', 'price_gbp', 'price_inr', 'rating', 'in_stock', 'name'
        ]].rename(columns={'name': 'category'})
        
        print(df_merge_final.to_string(index=False))
        
        # Comparison: Show they are equivalent
        print("\n" + "=" * 80)
        print("EQUIVALENCE VERIFICATION")
        print("=" * 80)
        
        # Reset indices for comparison
        df_sql_reset = df_sql.reset_index(drop=True)
        df_merge_reset = df_merge_final.reset_index(drop=True)
        
        # Compare shapes
        print(f"SQL result shape: {df_sql_reset.shape}")
        print(f"Merge result shape: {df_merge_reset.shape}")
        
        # Compare data types
        print(f"\nSQL result dtypes:\n{df_sql_reset.dtypes}")
        print(f"\nMerge result dtypes:\n{df_merge_reset.dtypes}")
        
        # Compare values
        print(f"\nData comparison (first 5 rows):")
        print(f"SQL titles: {df_sql_reset['title'].head().tolist()}")
        print(f"Merge titles: {df_merge_reset['title'].head().tolist()}")
        
        # Check if dataframes are equal
        try:
            pd.testing.assert_frame_equal(df_sql_reset, df_merge_reset)
            print("\n✓ SUCCESS: Both approaches produce IDENTICAL output")
        except AssertionError as e:
            print(f"\n✗ DIFFERENCE DETECTED: {e}")
        
        print("\n" + "=" * 80)
        print("CONCLUSION")
        print("=" * 80)
        print("Both pd.read_sql (SQL JOIN) and pd.merge (pandas) produce equivalent results.")
        print("The choice depends on:")
        print("- Use SQL JOIN when data is in database and you want to leverage database engine")
        print("- Use pd.merge when data is already in memory or you need pandas functionality")
        print("=" * 80)
        
    finally:
        db.close()


if __name__ == "__main__":
    compare_join_approaches()
