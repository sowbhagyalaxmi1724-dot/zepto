"""
SQL Queries for Books Data Pipeline
Demonstrates various SQL clauses and JOIN operations on the books database.
"""

import pandas as pd
import sqlite3
from books_database import BooksDatabaseManager


def run_all_queries():
    """Execute all SQL queries and display results."""
    db = BooksDatabaseManager()
    db.connect()
    
    try:
        print("=" * 80)
        print("SQL QUERIES DEMONSTRATION")
        print("=" * 80)
        
        # Query 1: SELECT with WHERE, ORDER BY, LIMIT
        print("\n" + "=" * 80)
        print("Query 1: SELECT with WHERE, ORDER BY, LIMIT")
        print("Description: Top 10 highest-rated books")
        print("=" * 80)
        query1 = """
            SELECT b.title, b.rating, b.price_gbp, c.name as category
            FROM books b
            JOIN categories c ON b.category_id = c.id
            WHERE b.rating > 0
            ORDER BY b.rating DESC, b.title ASC
            LIMIT 10
        """
        result1 = db.execute_query(query1)
        print(result1.to_string(index=False))
        
        # Query 2: SELECT with GROUP BY, HAVING, COUNT
        print("\n" + "=" * 80)
        print("Query 2: SELECT with GROUP BY, HAVING, COUNT")
        print("Description: Categories with more than 30 books")
        print("=" * 80)
        query2 = """
            SELECT c.name as category, COUNT(b.id) as book_count
            FROM categories c
            LEFT JOIN books b ON c.id = b.category_id
            GROUP BY c.id, c.name
            HAVING COUNT(b.id) > 30
            ORDER BY book_count DESC
        """
        result2 = db.execute_query(query2)
        print(result2.to_string(index=False))
        
        # Query 3: SELECT with AGGREGATE functions (AVG, MIN, MAX)
        print("\n" + "=" * 80)
        print("Query 3: SELECT with AGGREGATE functions")
        print("Description: Price statistics per category")
        print("=" * 80)
        query3 = """
            SELECT 
                c.name as category,
                COUNT(b.id) as total_books,
                AVG(b.price_gbp) as avg_price_gbp,
                MIN(b.price_gbp) as min_price_gbp,
                MAX(b.price_gbp) as max_price_gbp,
                AVG(b.price_inr) as avg_price_inr
            FROM categories c
            LEFT JOIN books b ON c.id = b.category_id
            GROUP BY c.id, c.name
            ORDER BY avg_price_gbp DESC
        """
        result3 = db.execute_query(query3)
        print(result3.to_string(index=False))
        
        # Query 4: SELECT with DISTINCT and CASE
        print("\n" + "=" * 80)
        print("Query 4: SELECT with DISTINCT and CASE")
        print("Description: Books by rating category")
        print("=" * 80)
        query4 = """
            SELECT 
                CASE 
                    WHEN rating >= 4 THEN 'Excellent'
                    WHEN rating >= 3 THEN 'Good'
                    WHEN rating >= 2 THEN 'Average'
                    ELSE 'Poor'
                END as rating_category,
                COUNT(*) as book_count,
                AVG(price_gbp) as avg_price
            FROM books
            GROUP BY rating_category
            ORDER BY 
                CASE rating_category
                    WHEN 'Excellent' THEN 1
                    WHEN 'Good' THEN 2
                    WHEN 'Average' THEN 3
                    ELSE 4
                END
        """
        result4 = db.execute_query(query4)
        print(result4.to_string(index=False))
        
        # Query 5: SELECT with JOIN and multiple conditions
        print("\n" + "=" * 80)
        print("Query 5: SELECT with JOIN and multiple conditions")
        print("Description: Books in stock with price > £30, ordered by rating")
        print("=" * 80)
        query5 = """
            SELECT 
                b.title,
                b.price_gbp,
                b.price_inr,
                b.rating,
                c.name as category
            FROM books b
            INNER JOIN categories c ON b.category_id = c.id
            WHERE b.in_stock = 1 
                AND b.price_gbp > 30
            ORDER BY b.rating DESC, b.price_gbp ASC
            LIMIT 15
        """
        result5 = db.execute_query(query5)
        print(result5.to_string(index=False))
        
        # Query 6: SELECT with subquery
        print("\n" + "=" * 80)
        print("Query 6: SELECT with subquery")
        print("Description: Books with price above average")
        print("=" * 80)
        query6 = """
            SELECT 
                b.title,
                b.price_gbp,
                b.price_inr,
                c.name as category,
                (SELECT AVG(price_gbp) FROM books) as avg_price_all_books
            FROM books b
            JOIN categories c ON b.category_id = c.id
            WHERE b.price_gbp > (SELECT AVG(price_gbp) FROM books)
            ORDER BY b.price_gbp DESC
            LIMIT 10
        """
        result6 = db.execute_query(query6)
        print(result6.to_string(index=False))
        
        print("\n" + "=" * 80)
        print("ALL QUERIES COMPLETED SUCCESSFULLY")
        print("=" * 80)
        
    finally:
        db.close()


if __name__ == "__main__":
    run_all_queries()
