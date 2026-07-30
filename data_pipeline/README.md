# Data Pipeline Module

## Overview
This module implements a data engineering pipeline that scrapes raw e-commerce data, cleans it, and stores it in a relational database. It demonstrates the full data engineering workflow from data extraction to structured storage.

## Design Decisions

### Data Source
- **Choice**: FakeStoreAPI (https://fakestoreapi.com)
- **Rationale**: Free, publicly available API that requires no authentication. Provides realistic e-commerce data (products, users, categories) similar to what Zepto would work with.
- **Fallback**: No paid services required; uses completely free public API.

### Storage Technology
- **Choice**: SQLite
- **Rationale**: 
  - No external database setup required
  - Self-contained, file-based database
  - Full SQL capabilities for relational operations
  - Easy to ship and demonstrate
  - Supports proper schema, constraints, and indexes

### Architecture
- **Modular Design**: Separate modules for scraping, cleaning, and database operations
- **Error Handling**: Graceful degradation with informative error messages
- **Data Validation**: Type checking, null handling, duplicate removal
- **Metadata Tracking**: Timestamps for audit trail

## Components

### scraper.py
- Scrapes product, category, and user data from FakeStoreAPI
- Handles rate limiting and error recovery
- Saves raw data as JSON for reproducibility

### cleaner.py
- Standardizes data formats and column names
- Handles missing values with appropriate defaults
- Validates data types and constraints
- Removes duplicates
- Generates cleaning statistics report

### database.py
- Creates relational schema with proper constraints
- Implements indexes for query performance
- Provides data summary statistics
- Supports custom SQL queries

### pipeline.py
- Orchestrates the complete pipeline
- Allows running individual steps
- Command-line interface for flexibility

## Setup

```bash
cd data_pipeline
pip install -r requirements.txt
```

## Usage

### Run complete pipeline
```bash
python pipeline.py
```

### Run individual steps
```bash
# Scrape only
python scraper.py

# Clean only (requires scraped data)
python cleaner.py

# Store in database only (requires cleaned data)
python database.py
```

### Skip specific steps
```bash
python pipeline.py --skip-scrape  # Use existing scraped data
python pipeline.py --skip-clean    # Use existing cleaned data
python pipeline.py --skip-store   # Skip database storage
```

## Output Files

- `raw_products.json` - Raw scraped product data
- `raw_categories.json` - Raw scraped categories
- `raw_users.json` - Raw scraped user data
- `clean_products.csv` - Cleaned product data
- `clean_users.csv` - Cleaned user data
- `zepto_data.db` - SQLite database with relational schema

## Database Schema

### Products Table
- `id` (INTEGER PRIMARY KEY) - Unique product identifier
- `title` (TEXT NOT NULL) - Product name
- `price` (REAL NOT NULL) - Product price
- `description` (TEXT) - Product description
- `category` (TEXT NOT NULL) - Product category
- `image` (TEXT) - Product image URL
- `rating_rate` (REAL) - Average rating
- `rating_count` (INTEGER) - Number of ratings
- `cleaned_at` (TIMESTAMP) - Data cleaning timestamp

### Users Table
- `id` (INTEGER PRIMARY KEY) - Unique user identifier
- `username` (TEXT UNIQUE NOT NULL) - Username
- `email` (TEXT NOT NULL) - User email
- `name` (TEXT) - Full name
- `phone` (TEXT) - Phone number
- Address fields (city, street, number, zipcode, geolocation)
- `email_valid` (BOOLEAN) - Email format validation
- `cleaned_at` (TIMESTAMP) - Data cleaning timestamp

### Categories Table
- `id` (INTEGER PRIMARY KEY AUTOINCREMENT) - Category ID
- `name` (TEXT UNIQUE NOT NULL) - Category name
- `created_at` (TIMESTAMP) - Creation timestamp

## Key Features

- **Data Quality**: Comprehensive cleaning and validation
- **Relational Integrity**: Proper foreign keys and constraints
- **Performance**: Indexed columns for fast queries
- **Reproducibility**: All intermediate data saved
- **Modularity**: Each component can run independently
