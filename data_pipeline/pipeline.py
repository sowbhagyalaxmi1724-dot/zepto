"""
Main Pipeline Orchestration for Zepto Data Pipeline
Coordinates scraping, cleaning, and database storage.
"""

import argparse
import os
import sys
from scraper import ProductScraper
from cleaner import DataCleaner
from database import DatabaseManager


def run_pipeline(scrape: bool = True, clean: bool = True, store: bool = True):
    """
    Run the complete data pipeline.
    
    Args:
        scrape: Whether to run the scraper
        clean: Whether to run the cleaner
        store: Whether to store in database
    """
    print("=== Starting Zepto Data Pipeline ===\n")
    
    # Step 1: Scraping
    if scrape:
        print("Step 1: Scraping raw data...")
        scraper = ProductScraper()
        products, categories, users = scraper.main()
        
        if not products:
            print("ERROR: No products scraped. Exiting.")
            return False
    else:
        print("Step 1: Skipping scraping (using existing data)")
    
    # Step 2: Cleaning
    if clean:
        print("\nStep 2: Cleaning data...")
        cleaner = DataCleaner()
        cleaner.main()
    else:
        print("Step 2: Skipping cleaning")
    
    # Step 3: Database Storage
    if store:
        print("\nStep 3: Storing in database...")
        db = DatabaseManager()
        db.connect()
        try:
            db.create_schema()
            db.main()
        finally:
            db.close()
    else:
        print("Step 3: Skipping database storage")
    
    print("\n=== Pipeline Complete ===")
    return True


def main():
    """Main entry point with command-line arguments."""
    parser = argparse.ArgumentParser(description='Zepto Data Pipeline')
    parser.add_argument('--skip-scrape', action='store_true', help='Skip scraping step')
    parser.add_argument('--skip-clean', action='store_true', help='Skip cleaning step')
    parser.add_argument('--skip-store', action='store_true', help='Skip database storage')
    
    args = parser.parse_args()
    
    success = run_pipeline(
        scrape=not args.skip_scrape,
        clean=not args.skip_clean,
        store=not args.skip_store
    )
    
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
