"""
Books Scraper Module for Zepto Data Pipeline
Scrapes book data from books.toscrape.com with required schema.
"""

import requests
from bs4 import BeautifulSoup
import json
import time
from typing import List, Dict
import re
import urllib3

# Suppress SSL warnings for demo purposes
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# Fixed exchange rate as per project requirements
GBP_TO_INR_RATE = 105.50


class BooksScraper:
    """Scrapes book data from books.toscrape.com."""
    
    def __init__(self, base_url: str = "https://books.toscrape.com"):
        self.base_url = base_url
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        })
    
    def parse_rating(self, rating_text: str) -> int:
        """Convert star rating text to integer (1-5)."""
        rating_map = {
            'One': 1,
            'Two': 2,
            'Three': 3,
            'Four': 4,
            'Five': 5
        }
        return rating_map.get(rating_text, 0)
    
    def parse_price(self, price_text: str) -> float:
        """Parse price from text like '£51.77' or 'Â£51.77'."""
        # Remove £ symbol and encoding artifacts, then convert to float
        price = price_text.replace('£', '').replace('Â', '').strip()
        return float(price)
    
    def parse_stock(self, stock_text: str) -> bool:
        """Parse stock availability to boolean."""
        return 'In stock' in stock_text
    
    def scrape_category_page(self, category_url: str) -> List[Dict]:
        """Scrape all books from a category page."""
        books = []
        page_url = category_url
        
        while page_url:
            try:
                response = self.session.get(page_url, verify=False, timeout=10)
                response.raise_for_status()
                soup = BeautifulSoup(response.text, 'html.parser')
                
                # Find all book products
                book_elements = soup.find_all('article', class_='product_pod')
                
                for book in book_elements:
                    try:
                        # Extract book details
                        title = book.h3.a['title']
                        price_text = book.find('p', class_='price_color').text
                        price_gbp = self.parse_price(price_text)
                        
                        # Rating
                        rating_class = book.find('p', class_='star-rating')['class']
                        rating = self.parse_rating(rating_class[1])
                        
                        # Stock availability
                        stock_text = book.find('p', class_='instock availability').text.strip()
                        in_stock = self.parse_stock(stock_text)
                        
                        # Calculate price_inr using fixed rate
                        price_inr = round(price_gbp * GBP_TO_INR_RATE, 2)
                        
                        # Extract product URL for detailed info
                        product_url = self.base_url + '/catalogue/' + book.h3.a['href'].replace('../../../catalogue/', '')
                        
                        book_data = {
                            'title': title,
                            'price_gbp': price_gbp,
                            'rating': rating,
                            'in_stock': in_stock,
                            'price_inr': price_inr,
                            'product_url': product_url
                        }
                        books.append(book_data)
                        
                    except Exception as e:
                        print(f"Error parsing book: {e}")
                        continue
                
                # Check for next page
                next_button = soup.find('li', class_='next')
                if next_button:
                    next_link = next_button.a['href']
                    if 'catalogue' in next_link:
                        page_url = self.base_url + '/' + next_link
                    else:
                        page_url = category_url.rsplit('/', 1)[0] + '/' + next_link
                else:
                    page_url = None
                    
                time.sleep(1)  # Rate limiting
                
            except Exception as e:
                print(f"Error scraping page {page_url}: {e}")
                break
        
        return books
    
    def scrape_all_categories(self, max_books_per_category: int = 50) -> Dict[str, List[Dict]]:
        """Scrape books from all categories."""
        try:
            response = self.session.get(self.base_url, verify=False, timeout=10)
            response.raise_for_status()
            soup = BeautifulSoup(response.text, 'html.parser')
            
            # Find category links
            category_links = soup.find('div', class_='side_categories').find_all('a')
            
            all_books = {}
            
            for link in category_links[1:]:  # Skip "Books" parent category
                category_name = link.text.strip()
                category_url = self.base_url + '/' + link['href']
                
                print(f"Scraping category: {category_name}")
                books = self.scrape_category_page(category_url)
                
                # Limit books per category
                if len(books) > max_books_per_category:
                    books = books[:max_books_per_category]
                
                all_books[category_name] = books
                print(f"  Found {len(books)} books")
                
                time.sleep(1)  # Rate limiting between categories
            
            return all_books
            
        except Exception as e:
            print(f"Error scraping categories: {e}")
            return {}


def main():
    """Main execution function."""
    scraper = BooksScraper()
    
    # Scrape all categories
    all_books = scraper.scrape_all_categories(max_books_per_category=50)
    
    # Flatten books data with category info
    flat_books = []
    categories = []
    
    for category, books in all_books.items():
        categories.append(category)
        for book in books:
            book['category'] = category
            flat_books.append(book)
    
    # Save raw data
    with open('raw_books.json', 'w') as f:
        json.dump(flat_books, f, indent=2)
    
    with open('raw_categories.json', 'w') as f:
        json.dump(categories, f, indent=2)
    
    print(f"\nTotal books scraped: {len(flat_books)}")
    print(f"Total categories: {len(categories)}")
    print("Raw data saved to JSON files")
    
    return flat_books, categories


if __name__ == "__main__":
    main()
