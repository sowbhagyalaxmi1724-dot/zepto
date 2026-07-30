"""
Data Scraper Module for Zepto Data Pipeline
Scrapes e-commerce product data from a public website for analysis.
Uses a publicly available dataset/API for demonstration purposes.
"""

import requests
import json
import time
from typing import List, Dict
import pandas as pd


class ProductScraper:
    """Scrapes product data from e-commerce sources."""
    
    def __init__(self, base_url: str = "https://fakestoreapi.com"):
        self.base_url = base_url
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        })
    
    def scrape_products(self, limit: int = 20) -> List[Dict]:
        """
        Scrape product data from FakeStoreAPI (free, no auth required).
        
        Args:
            limit: Number of products to scrape
            
        Returns:
            List of product dictionaries
        """
        try:
            response = self.session.get(f"{self.base_url}/products")
            response.raise_for_status()
            products = response.json()
            
            # Limit results as specified
            products = products[:limit]
            
            # Add metadata about the scrape
            print(f"Successfully scraped {len(products)} products from {self.base_url}")
            print(f"Scrape timestamp: {time.strftime('%Y-%m-%d %H:%M:%S')}")
            
            return products
            
        except requests.RequestException as e:
            print(f"Error scraping products: {e}")
            return []
    
    def scrape_categories(self) -> List[str]:
        """Scrape available product categories."""
        try:
            response = self.session.get(f"{self.base_url}/products/categories")
            response.raise_for_status()
            categories = response.json()
            print(f"Found {len(categories)} categories")
            return categories
        except requests.RequestException as e:
            print(f"Error scraping categories: {e}")
            return []
    
    def scrape_users(self, limit: int = 10) -> List[Dict]:
        """Scrape user data for customer analysis."""
        try:
            response = self.session.get(f"{self.base_url}/users")
            response.raise_for_status()
            users = response.json()
            users = users[:limit]
            print(f"Successfully scraped {len(users)} users")
            return users
        except requests.RequestException as e:
            print(f"Error scraping users: {e}")
            return []


def main():
    """Main execution function."""
    scraper = ProductScraper()
    
    # Scrape products
    products = scraper.scrape_products(limit=20)
    
    # Scrape categories
    categories = scraper.scrape_categories()
    
    # Scrape users
    users = scraper.scrape_users(limit=10)
    
    # Save raw data
    if products:
        with open('raw_products.json', 'w') as f:
            json.dump(products, f, indent=2)
    
    if categories:
        with open('raw_categories.json', 'w') as f:
            json.dump(categories, f, indent=2)
    
    if users:
        with open('raw_users.json', 'w') as f:
            json.dump(users, f, indent=2)
    
    print("Raw data saved to JSON files")
    
    return products, categories, users


if __name__ == "__main__":
    main()
