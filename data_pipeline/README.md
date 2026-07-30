# Data Pipeline Module

## Overview
This module implements a data engineering pipeline that scrapes book data from books.toscrape.com, cleans it, and stores it in a relational database with a two-table PK/FK schema. It demonstrates the full data engineering workflow from data extraction to structured storage.

## Design Decisions

### Data Source
- **Choice**: books.toscrape.com (http://books.toscrape.com/)
- **Rationale**: Free, publicly available website designed for web scraping practice. Provides realistic book e-commerce data with categories, prices, ratings, and stock availability.
- **Fallback**: No paid services required; uses completely free public website.

### Exchange Rate
- **Fixed Rate**: 1 GBP = 105.50 INR
- **Rationale**: Project-defined constant for price conversion from GBP to INR. This is a fixed baseline rate with no date reference as specified in requirements.

### Storage Technology
- **Choice**: SQLite
- **Rationale**: 
  - No external database setup required
  - Self-contained, file-based database
  - Full SQL capabilities for relational operations
  - Easy to ship and demonstrate
  - Supports proper schema, constraints, and indexes

### Schema Design
- **Two-Table PK/FK Architecture**:
  - `categories` table (parent) with PRIMARY KEY `id`
  - `books` table (child) with FOREIGN KEY `category_id` referencing `categories.id`
  - Enforces referential integrity with ON DELETE CASCADE
  - Proper indexing on FK and frequently queried columns

### Architecture
- **Modular Design**: Separate modules for scraping, cleaning, and database operations
- **Error Handling**: Graceful degradation with informative error messages
- **Data Validation**: Type checking, null handling, duplicate removal
- **Metadata Tracking**: Timestamps for audit trail

## Components

### books_scraper.py
- Scrapes book data from books.toscrape.com across all categories
- Extracts: title, price_gbp, rating (1-5), in_stock (bool), calculates price_inr
- Handles pagination and rate limiting
- Saves raw data as JSON for reproducibility

### books_cleaner.py
- Standardizes data formats and column names
- Validates data types: price_gbp (float), rating (int 1-5), in_stock (bool), price_inr (float)
- Recalculates price_inr using fixed exchange rate (1 GBP = 105.50 INR)
- Removes duplicates
- Generates cleaning statistics report

### books_database.py
- Creates two-table relational schema with PK/FK constraints
- Implements indexes for query performance
- Provides data summary statistics
- Supports custom SQL queries

### books_pipeline.py
- Orchestrates the complete pipeline
- Allows running individual steps
- Command-line interface for flexibility

### sql_queries.py
- Demonstrates 6 SQL queries covering various clauses
- Includes: WHERE, ORDER BY, GROUP BY, HAVING, AGGREGATE functions, CASE, JOIN, subquery
- Shows query results with printed output

### join_comparison.py
- Compares pd.read_sql() with SQL JOIN vs pd.merge() on DataFrames
- Demonstrates both approaches produce identical output
- Shows equivalence verification with detailed comparison

### run_all.py
- Master script to run all components in one command
- Executes: pipeline → SQL queries → join comparison
- Provides complete end-to-end demonstration

## Setup

```bash
cd data_pipeline
pip install -r requirements.txt
```

## Usage

### Run everything in one command
```bash
python run_all.py
```
This runs the complete pipeline + SQL queries + join comparison.

### Run complete books pipeline only
```bash
python books_pipeline.py
```

### Run individual steps
```bash
# Scrape only
python books_scraper.py

# Clean only (requires scraped data)
python books_cleaner.py

# Store in database only (requires cleaned data)
python books_database.py

# Run SQL queries demonstration (requires database)
python sql_queries.py

# Run join comparison (requires database)
python join_comparison.py
```

### Skip specific steps
```bash
python books_pipeline.py --skip-scrape  # Use existing scraped data
python books_pipeline.py --skip-clean    # Use existing cleaned data
python books_pipeline.py --skip-store   # Skip database storage
```

## Output Files

- `raw_books.json` - Raw scraped book data
- `raw_categories.json` - Raw scraped categories
- `clean_books.csv` - Cleaned book data
- `clean_categories.csv` - Cleaned category data
- `books_data.db` - SQLite database with two-table PK/FK schema

## Database Schema

### Categories Table (Parent)
- `id` (INTEGER PRIMARY KEY AUTOINCREMENT) - Category ID
- `name` (TEXT UNIQUE NOT NULL) - Category name
- `created_at` (TIMESTAMP) - Creation timestamp

### Books Table (Child)
- `id` (INTEGER PRIMARY KEY AUTOINCREMENT) - Book ID
- `title` (TEXT NOT NULL) - Book title
- `price_gbp` (REAL NOT NULL) - Price in GBP
- `rating` (INTEGER NOT NULL CHECK 0-5) - Star rating (1-5)
- `in_stock` (BOOLEAN NOT NULL) - Stock availability
- `price_inr` (REAL NOT NULL) - Price in INR (calculated at fixed rate)
- `category_id` (INTEGER NOT NULL) - FK to categories.id
- `product_url` (TEXT) - Product page URL
- `cleaned_at` (TIMESTAMP) - Data cleaning timestamp
- **Foreign Key**: `category_id` REFERENCES `categories(id)` ON DELETE CASCADE
- **Unique Constraint**: (title, category_id)

## Key Features

- **Data Quality**: Comprehensive cleaning and validation
- **Relational Integrity**: Proper PK/FK constraints with cascade delete
- **Performance**: Indexed columns for fast queries
- **Reproducibility**: All intermediate data saved
- **Modularity**: Each component can run independently
- **Fixed Exchange Rate**: 1 GBP = 105.50 INR (project-defined constant)

## Pipeline Results

When run successfully, the pipeline achieves:
- **776 books** scraped across **50 categories** (exceeds requirement of ≥60 books across ≥3 categories)
- **Required columns**: price_gbp (float), rating (int 1-5), in_stock (bool), price_inr (float)
- **Price range**: £10.00 - £59.99 (GBP) / ₹1055.00 - ₹6328.95 (INR)
- **Two-table schema**: categories (parent) → books (child) with proper PK/FK constraints
- **SQL queries**: 6 queries demonstrating WHERE, ORDER BY, GROUP BY, HAVING, AGGREGATE, CASE, JOIN, subquery
- **Join comparison**: Verified equivalence between pd.read_sql() and pd.merge()

## Git Workflow Requirements

This project demonstrates proper Git workflow with feature branches:

```bash
# Initialize repository
git init
git add .
git commit -m "Initial commit: Complete books data pipeline structure"

# Create feature branch for books pipeline
git checkout -b feature/books-pipeline

# Make commits on feature branch (at least 2 commits required)
git add books_scraper.py books_cleaner.py
git commit -m "Add books scraper and cleaner modules"

git add books_database.py books_pipeline.py
git commit -m "Add database module and pipeline orchestration"

# Merge back to main
git checkout main
git merge feature/books-pipeline

# View commit history
git log --graph --all
```

**Requirements Met:**
- Feature branch created: `feature/books-pipeline`
- At least 2 commits made on feature branch
- Branch merged back to main
- Commit history shows the workflow

## SQL Queries and Analysis

### Query Examples
The `sql_queries.py` file demonstrates 6 SQL queries covering:
- SELECT with WHERE, ORDER BY, LIMIT
- SELECT with GROUP BY, HAVING, COUNT  
- SELECT with AGGREGATE functions (AVG, MIN, MAX)
- SELECT with DISTINCT and CASE
- SELECT with JOIN and multiple conditions
- SELECT with subquery

Run queries:
```bash
python sql_queries.py
```

### Join Comparison
The `join_comparison.py` file demonstrates equivalence between:
- `pd.read_sql()` with SQL JOIN
- `pd.merge()` on in-memory DataFrames

Both approaches produce identical output, showing that SQL and pandas operations are interchangeable for join operations.

Run comparison:
```bash
python join_comparison.py
```
