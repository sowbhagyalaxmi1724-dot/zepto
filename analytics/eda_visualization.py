"""
EDA and Visualization Module for Analytics Pipeline
Performs exploratory data analysis and creates visualizations.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sqlalchemy import create_engine
import json
from typing import Dict, List


class EDAVisualizer:
    """Performs exploratory data analysis and creates visualizations."""
    
    def __init__(self, db_path: str = "../data_pipeline/zepto_data.db"):
        self.engine = create_engine(f'sqlite:///{db_path}')
        plt.style.use('seaborn-v0_8-darkgrid')
        sns.set_palette("husl")
    
    def load_data(self) -> Dict[str, pd.DataFrame]:
        """Load data from database."""
        data = {}
        
        try:
            data['products'] = pd.read_sql("SELECT * FROM products", self.engine)
            data['users'] = pd.read_sql("SELECT * FROM users", self.engine)
            print(f"Loaded {len(data['products'])} products and {len(data['users'])} users")
        except Exception as e:
            print(f"Error loading data: {e}")
        
        return data
    
    def analyze_price_distribution(self, df: pd.DataFrame, save_path: str = "price_distribution.png"):
        """Analyze and visualize price distribution."""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Histogram
        axes[0, 0].hist(df['price'], bins=20, edgecolor='black', alpha=0.7)
        axes[0, 0].set_title('Price Distribution')
        axes[0, 0].set_xlabel('Price ($)')
        axes[0, 0].set_ylabel('Frequency')
        
        # Box plot
        axes[0, 1].boxplot(df['price'])
        axes[0, 1].set_title('Price Box Plot')
        axes[0, 1].set_ylabel('Price ($)')
        
        # Price by category
        category_prices = df.groupby('category')['price'].mean().sort_values(ascending=False)
        axes[1, 0].bar(range(len(category_prices)), category_prices.values)
        axes[1, 0].set_title('Average Price by Category')
        axes[1, 0].set_xlabel('Category')
        axes[1, 0].set_ylabel('Average Price ($)')
        axes[1, 0].set_xticks(range(len(category_prices)))
        axes[1, 0].set_xticklabels(category_prices.index, rotation=45, ha='right')
        
        # Price vs Rating
        axes[1, 1].scatter(df['price'], df['rating_rate'], alpha=0.6)
        axes[1, 1].set_title('Price vs Rating')
        axes[1, 1].set_xlabel('Price ($)')
        axes[1, 1].set_ylabel('Rating Rate')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        # Statistical summary
        stats = {
            'mean': float(df['price'].mean()),
            'median': float(df['price'].median()),
            'std': float(df['price'].std()),
            'min': float(df['price'].min()),
            'max': float(df['price'].max()),
            'q25': float(df['price'].quantile(0.25)),
            'q75': float(df['price'].quantile(0.75))
        }
        
        print(f"Price statistics saved to {save_path}")
        return stats
    
    def analyze_category_distribution(self, df: pd.DataFrame, save_path: str = "category_distribution.png"):
        """Analyze and visualize category distribution."""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Category count
        category_counts = df['category'].value_counts()
        axes[0].bar(range(len(category_counts)), category_counts.values)
        axes[0].set_title('Product Count by Category')
        axes[0].set_xlabel('Category')
        axes[0].set_ylabel('Count')
        axes[0].set_xticks(range(len(category_counts)))
        axes[0].set_xticklabels(category_counts.index, rotation=45, ha='right')
        
        # Category pie chart
        axes[1].pie(category_counts.values, labels=category_counts.index, autopct='%1.1f%%')
        axes[1].set_title('Category Distribution')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        stats = {
            'unique_categories': int(df['category'].nunique()),
            'category_counts': category_counts.to_dict()
        }
        
        print(f"Category analysis saved to {save_path}")
        return stats
    
    def analyze_rating_patterns(self, df: pd.DataFrame, save_path: str = "rating_analysis.png"):
        """Analyze and visualize rating patterns."""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Rating distribution
        axes[0, 0].hist(df['rating_rate'], bins=20, edgecolor='black', alpha=0.7)
        axes[0, 0].set_title('Rating Distribution')
        axes[0, 0].set_xlabel('Rating Rate')
        axes[0, 0].set_ylabel('Frequency')
        
        # Rating count distribution
        axes[0, 1].hist(df['rating_count'], bins=20, edgecolor='black', alpha=0.7)
        axes[0, 1].set_title('Rating Count Distribution')
        axes[0, 1].set_xlabel('Rating Count')
        axes[0, 1].set_ylabel('Frequency')
        
        # Rating by category
        category_ratings = df.groupby('category')['rating_rate'].mean().sort_values(ascending=False)
        axes[1, 0].bar(range(len(category_ratings)), category_ratings.values)
        axes[1, 0].set_title('Average Rating by Category')
        axes[1, 0].set_xlabel('Category')
        axes[1, 0].set_ylabel('Average Rating')
        axes[1, 0].set_xticks(range(len(category_ratings)))
        axes[1, 0].set_xticklabels(category_ratings.index, rotation=45, ha='right')
        
        # Price vs Rating with category hue
        for category in df['category'].unique():
            subset = df[df['category'] == category]
            axes[1, 1].scatter(subset['price'], subset['rating_rate'], label=category, alpha=0.6)
        axes[1, 1].set_title('Price vs Rating by Category')
        axes[1, 1].set_xlabel('Price ($)')
        axes[1, 1].set_ylabel('Rating Rate')
        axes[1, 1].legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        stats = {
            'avg_rating': float(df['rating_rate'].mean()),
            'avg_rating_count': float(df['rating_count'].mean()),
            'category_avg_ratings': category_ratings.to_dict()
        }
        
        print(f"Rating analysis saved to {save_path}")
        return stats
    
    def analyze_correlation_matrix(self, df: pd.DataFrame, save_path: str = "correlation_matrix.png"):
        """Analyze and visualize correlation matrix."""
        # Select numeric columns
        numeric_df = df.select_dtypes(include=[np.number])
        
        if len(numeric_df.columns) < 2:
            print("Insufficient numeric columns for correlation analysis")
            return {}
        
        # Calculate correlation matrix
        correlation_matrix = numeric_df.corr()
        
        # Create heatmap
        plt.figure(figsize=(10, 8))
        sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0,
                    square=True, linewidths=1, cbar_kws={"shrink": 0.8})
        plt.title('Feature Correlation Matrix')
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Correlation matrix saved to {save_path}")
        return correlation_matrix.to_dict()
    
    def analyze_user_patterns(self, df: pd.DataFrame, save_path: str = "user_analysis.png"):
        """Analyze and visualize user patterns."""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Email domain distribution
        if 'email_domain' in df.columns:
            domain_counts = df['email_domain'].value_counts().head(10)
            axes[0, 0].bar(range(len(domain_counts)), domain_counts.values)
            axes[0, 0].set_title('Email Domain Distribution (Top 10)')
            axes[0, 0].set_xlabel('Domain')
            axes[0, 0].set_ylabel('Count')
            axes[0, 0].set_xticks(range(len(domain_counts)))
            axes[0, 0].set_xticklabels(domain_counts.index, rotation=45, ha='right')
        else:
            axes[0, 0].text(0.5, 0.5, 'Email domain data not available', 
                           ha='center', va='center', transform=axes[0, 0].transAxes)
        
        # Username length distribution
        if 'username_length' in df.columns:
            axes[0, 1].hist(df['username_length'], bins=15, edgecolor='black', alpha=0.7)
            axes[0, 1].set_title('Username Length Distribution')
            axes[0, 1].set_xlabel('Length')
            axes[0, 1].set_ylabel('Frequency')
        else:
            axes[0, 1].text(0.5, 0.5, 'Username length data not available',
                           ha='center', va='center', transform=axes[0, 1].transAxes)
        
        # City distribution
        if 'addr_city' in df.columns:
            city_counts = df['addr_city'].value_counts().head(10)
            axes[1, 0].bar(range(len(city_counts)), city_counts.values)
            axes[1, 0].set_title('User Distribution by City (Top 10)')
            axes[1, 0].set_xlabel('City')
            axes[1, 0].set_ylabel('Count')
            axes[1, 0].set_xticks(range(len(city_counts)))
            axes[1, 0].set_xticklabels(city_counts.index, rotation=45, ha='right')
        else:
            axes[1, 0].text(0.5, 0.5, 'City data not available',
                           ha='center', va='center', transform=axes[1, 0].transAxes)
        
        # Email validity
        if 'email_valid' in df.columns:
            email_validity = df['email_valid'].value_counts()
            axes[1, 1].pie(email_validity.values, labels=['Valid', 'Invalid'], autopct='%1.1f%%')
            axes[1, 1].set_title('Email Validity Distribution')
        else:
            axes[1, 1].text(0.5, 0.5, 'Email validity data not available',
                           ha='center', va='center', transform=axes[1, 1].transAxes)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"User analysis saved to {save_path}")
        return {}
    
    def generate_eda_report(self, data: Dict[str, pd.DataFrame], output_file: str = "eda_report.json"):
        """Generate comprehensive EDA report."""
        report = {
            'products': {},
            'users': {}
        }
        
        if 'products' in data:
            products_df = data['products']
            report['products']['price_stats'] = self.analyze_price_distribution(products_df)
            report['products']['category_stats'] = self.analyze_category_distribution(products_df)
            report['products']['rating_stats'] = self.analyze_rating_patterns(products_df)
            report['products']['correlation'] = self.analyze_correlation_matrix(products_df)
        
        if 'users' in data:
            users_df = data['users']
            # Add basic user features first
            from feature_engineering import FeatureEngineer
            engineer = FeatureEngineer()
            users_with_features = engineer.create_user_features(users_df)
            report['users']['user_patterns'] = self.analyze_user_patterns(users_with_features)
        
        # Save report
        with open(output_file, 'w') as f:
            json.dump(report, f, indent=2)
        
        print(f"EDA report saved to {output_file}")
        return report
    
    def print_key_insights(self, report: Dict):
        """Print key insights from EDA."""
        print("\n=== Key EDA Insights ===")
        
        if 'products' in report:
            print("\nProducts:")
            print(f"  Average Price: ${report['products']['price_stats']['mean']:.2f}")
            print(f"  Price Range: ${report['products']['price_stats']['min']:.2f} - ${report['products']['price_stats']['max']:.2f}")
            print(f"  Unique Categories: {report['products']['category_stats']['unique_categories']}")
            print(f"  Average Rating: {report['products']['rating_stats']['avg_rating']:.2f}")
            
            # Top category
            category_counts = report['products']['category_stats']['category_counts']
            top_category = max(category_counts.items(), key=lambda x: x[1])
            print(f"  Top Category: {top_category[0]} ({top_category[1]} products)")


def main():
    """Main execution function."""
    visualizer = EDAVisualizer()
    
    # Load data
    data = visualizer.load_data()
    
    if not data:
        print("No data loaded. Ensure database exists.")
        return
    
    # Generate EDA report
    report = visualizer.generate_eda_report(data)
    
    # Print insights
    visualizer.print_key_insights(report)
    
    print("\nEDA and visualization complete.")


if __name__ == "__main__":
    main()
