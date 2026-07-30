"""
Master script to run the complete books data pipeline in one command.
Includes scraping, cleaning, database storage, SQL queries, and join comparison.
"""

import sys
import subprocess
import os


def run_all():
    """Run all components of the books data pipeline."""
    print("=" * 80)
    print("RUNNING COMPLETE BOOKS DATA PIPELINE")
    print("=" * 80)
    
    # Ensure we're in the data_pipeline directory
    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(script_dir)
    
    try:
        # Step 1: Run main pipeline
        print("\n" + "=" * 80)
        print("Step 1: Running main data pipeline (scrape, clean, store)")
        print("=" * 80)
        result1 = subprocess.run([sys.executable, "books_pipeline.py"], 
                                capture_output=False, text=True)
        if result1.returncode != 0:
            print("ERROR: Main pipeline failed")
            return False
        
        # Step 2: Run SQL queries
        print("\n" + "=" * 80)
        print("Step 2: Running SQL queries demonstration")
        print("=" * 80)
        result2 = subprocess.run([sys.executable, "sql_queries.py"], 
                                capture_output=False, text=True)
        if result2.returncode != 0:
            print("ERROR: SQL queries failed")
            return False
        
        # Step 3: Run join comparison
        print("\n" + "=" * 80)
        print("Step 3: Running join comparison (pd.read_sql vs pd.merge)")
        print("=" * 80)
        result3 = subprocess.run([sys.executable, "join_comparison.py"], 
                                capture_output=False, text=True)
        if result3.returncode != 0:
            print("ERROR: Join comparison failed")
            return False
        
        print("\n" + "=" * 80)
        print("ALL STEPS COMPLETED SUCCESSFULLY")
        print("=" * 80)
        return True
        
    except Exception as e:
        print(f"ERROR: {e}")
        return False


if __name__ == "__main__":
    success = run_all()
    sys.exit(0 if success else 1)
