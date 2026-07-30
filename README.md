# Zepto Data & AI Platform

## Overview
This is a comprehensive end-to-end AI/ML platform built for Zepto's analytics guild. It demonstrates the full stack of an AI/ML engineer's capabilities: data engineering, analytics, and GenAI-powered support. The platform consists of three interconnected modules that tell one coherent story of transforming raw data into actionable insights and intelligent services.

**Total Marks: 100**
- Data Pipeline Module: 25 marks
- Analytics Module: 50 marks
- Support Assistant Module: 25 marks

## Project Structure
```
zepto-ai-platform/
├── data_pipeline/          # Books data engineering pipeline
│   ├── books_scraper.py    # Web scraping module for books.toscrape.com
│   ├── books_cleaner.py    # Data cleaning and validation
│   ├── books_database.py   # Relational database storage (PK/FK schema)
│   ├── books_pipeline.py   # Pipeline orchestration
│   ├── sql_queries.py      # SQL queries demonstration
│   ├── join_comparison.py  # pd.read_sql vs pd.merge comparison
│   ├── run_all.py          # Master script to run all components
│   ├── requirements.txt    # Python dependencies
│   └── README.md          # Module documentation
├── analytics/              # Analytics and ML pipeline
│   ├── data_profiler.py    # Statistical data profiling
│   ├── feature_engineering.py  # Feature creation and transformation
│   ├── model_builder.py    # ML model training and evaluation
│   ├── eda_visualization.py # Exploratory data analysis
│   ├── analytics_pipeline.py  # Pipeline orchestration
│   ├── requirements.txt    # Python dependencies
│   └── README.md          # Module documentation
├── support_assistant/      # GenAI support assistant
│   ├── documents/         # Policy documents (Markdown)
│   ├── document_processor.py  # Document ingestion and chunking
│   ├── embedding_store.py # Vector embeddings and FAISS index
│   ├── qa_system.py       # RAG-based Q&A system
│   ├── requirements.txt   # Python dependencies
│   └── README.md         # Module documentation
└── README.md             # This file
```

## Module Overview

### 1. Data Pipeline Module (`/data_pipeline`)
**Purpose**: Transform raw scraped book data into a clean relational store with two-table PK/FK schema.

**Key Features**:
- Scrapes book data from books.toscrape.com (free, no authentication)
- Extracts: title, price_gbp, rating (1-5), in_stock (bool), price_inr (calculated)
- Cleans and validates data with comprehensive quality checks
- Stores data in SQLite database with two-table PK/FK schema (categories → books)
- Modular design with separate scraping, cleaning, and storage components

**Design Decisions**:
- **Data Source**: books.toscrape.com (http://books.toscrape.com/) - free public website designed for web scraping practice
- **Exchange Rate**: Fixed rate 1 GBP = 105.50 INR (project-defined constant with no date reference)
- **Storage**: SQLite - self-contained, no external database setup required
- **Schema**: Two-table PK/FK architecture with categories (parent) and books (child) tables
- **Architecture**: Modular components that can run independently
- **Data Quality**: Comprehensive validation, duplicate removal, null handling, type checking

**Run Instructions**:
```bash
cd data_pipeline
pip install -r requirements.txt
python books_pipeline.py  # Run complete books pipeline
# OR run everything in one command:
python run_all.py  # Runs pipeline + SQL queries + join comparison
```

### 2. Analytics Module (`/analytics`)
**Purpose**: Profile and model customer-style data end-to-end.

**Key Features**:
- Comprehensive data profiling with statistical analysis
- Exploratory data analysis with visualizations
- Feature engineering for predictive modeling
- Multiple ML algorithms (Random Forest, Gradient Boosting, Logistic Regression, Decision Tree)
- Hyperparameter tuning with GridSearchCV
- Robust evaluation with cross-validation

**Design Decisions**:
- **Data Source**: Consumes data from data_pipeline SQLite database
- **Modeling Task**: Binary classification (high vs low price prediction)
- **Algorithms**: Diverse set to compare different approaches
- **Evaluation**: Accuracy, cross-validation, and comprehensive metrics
- **Visualization**: matplotlib/seaborn for publication-ready plots

**Run Instructions**:
```bash
cd analytics
pip install -r requirements.txt
# Note: Ensure data_pipeline has been run first
python analytics_pipeline.py  # Run complete analytics pipeline
```

### 3. Support Assistant Module (`/support_assistant`)
**Purpose**: GenAI support assistant answering policy questions using RAG.

**Key Features**:
- RAG (Retrieval-Augmented Generation) architecture
- Policy documents stored in human-readable Markdown
- Semantic search with sentence-transformers embeddings
- Fast vector similarity search with FAISS
- Grounded answers with source attribution
- Interactive Q&A interface

**Design Decisions**:
- **Architecture**: RAG for accurate, grounded answers (no hallucination)
- **Embeddings**: all-MiniLM-L6-v2 - fast, free, high-quality model
- **Vector Store**: FAISS IndexFlatIP for efficient cosine similarity search
- **Documents**: Markdown format for readability and version control
- **Chunking**: 500-character chunks with 50-character overlap for context preservation
- **No API Costs**: Uses only free, open-source tools

**Run Instructions**:
```bash
cd support_assistant
pip install -r requirements.txt
python qa_system.py  # Build system and run demo questions
python qa_system.py --interactive  # Interactive Q&A mode
```

## Setup Instructions

### Prerequisites
- Python 3.8 or higher
- pip package manager
- Git (for version control)

### Installation

#### Option 1: Install all dependencies at once
```bash
pip install -r data_pipeline/requirements.txt
pip install -r analytics/requirements.txt
pip install -r support_assistant/requirements.txt
```

#### Option 2: Install per module (recommended)
Each module has its own requirements.txt in its directory. Install dependencies as you work through each module.

### Running the Complete Platform

```bash
# 1. Run data pipeline (creates database)
cd data_pipeline
pip install -r requirements.txt
python books_pipeline.py

# 2. Run analytics pipeline (uses data from step 1)
cd ../analytics
pip install -r requirements.txt
python analytics_pipeline.py

# 3. Run support assistant (independent module)
cd ../support_assistant
pip install -r requirements.txt
python qa_system.py
```

## Design Decisions Summary

### Cross-Module Integration
The modules are designed to work together as one coherent platform:
- **Data Pipeline** creates the foundational data store
- **Analytics** consumes data from the pipeline for ML modeling
- **Support Assistant** is independent but demonstrates GenAI capabilities

### Technology Stack
All modules use free, open-source tools:
- **Data Pipeline**: requests, BeautifulSoup, pandas, SQLAlchemy, SQLite
- **Analytics**: pandas, scikit-learn, matplotlib, seaborn, XGBoost, LightGBM
- **Support Assistant**: sentence-transformers, FAISS, numpy

### No Paid Services
Every external service used has a free path:
- books.toscrape.com: Completely free website for web scraping practice, no authentication required
- sentence-transformers: Open-source, Apache 2.0 licensed
- FAISS: Open-source, MIT licensed
- All other libraries: Open-source with permissive licenses

### Data Flow Architecture
```
Raw Data (Web/API)
    ↓
Data Pipeline → Clean Relational Store (SQLite)
    ↓
Analytics → Profiling, EDA, Feature Engineering, ML Models
    ↓
Support Assistant (Independent) → RAG-based Policy Q&A
```

## Key Features by Module

### Data Pipeline
- **Scraping**: Robust web scraping from books.toscrape.com with error handling
- **Cleaning**: Comprehensive data validation and quality checks
- **Storage**: Two-table PK/FK relational database with proper schema and indexes
- **SQL Queries**: 6 queries demonstrating various SQL clauses and JOIN operations
- **Join Comparison**: Demonstrates equivalence between pd.read_sql() and pd.merge()
- **Reproducibility**: All intermediate data saved
- **Modularity**: Each component can run independently

### Analytics
- **Profiling**: Statistical analysis of all features
- **EDA**: Comprehensive visualizations and insights
- **Feature Engineering**: Domain-specific feature creation
- **Modeling**: Multiple algorithms with hyperparameter tuning
- **Evaluation**: Robust cross-validation and test set evaluation

### Support Assistant
- **RAG Architecture**: Grounded answers from actual documents
- **Semantic Search**: High-quality embeddings for relevance
- **Fast Retrieval**: Sub-millisecond search with FAISS
- **Source Attribution**: All answers cite source documents
- **Interactive**: Real-time question answering

## Output Files

### Data Pipeline Outputs
- `data_pipeline/raw_books.json` - Raw scraped book data
- `data_pipeline/raw_categories.json` - Raw scraped categories
- `data_pipeline/clean_books.csv` - Cleaned book data
- `data_pipeline/clean_categories.csv` - Cleaned category data
- `data_pipeline/books_data.db` - SQLite database with two-table PK/FK schema

### Analytics Outputs
- `analytics/data_profiles.json` - Profiling statistics
- `analytics/eda_report.json` - EDA insights
- `analytics/engineered_*.csv` - Engineered features
- `analytics/model_*.joblib` - Trained models
- `analytics/model_performance.json` - Evaluation metrics
- `analytics/model_comparison.csv` - Model comparison
- `analytics/*.png` - Visualization plots

### Support Assistant Outputs
- `support_assistant/chunks.json` - Document chunks
- `support_assistant/embeddings.npy` - Vector embeddings
- `support_assistant/faiss_index.bin` - FAISS index

## Git Workflow

This project demonstrates proper Git workflow with feature branches:

```bash
# Initialize repository
git init
git add .
git commit -m "Initial commit: Complete project structure"

# Create feature branch for books pipeline
git checkout -b feature/books-pipeline

# Make commits on feature branch (at least 2 commits required)
git add data_pipeline/books_scraper.py data_pipeline/books_cleaner.py
git commit -m "Add books scraper and cleaner modules"

git add data_pipeline/books_database.py data_pipeline/books_pipeline.py
git commit -m "Add database module and pipeline orchestration"

git add data_pipeline/sql_queries.py data_pipeline/join_comparison.py
git commit -m "Add SQL queries and join comparison"

# Merge back to main
git checkout main
git merge feature/books-pipeline

# View commit history
git log --graph --all
```

## Academic Integrity

All code, analysis, and written interpretations in this project are original work. Standard library/framework documentation was used as reference, but all reasoning and implementation is authored independently.

## Module-Specific Documentation

Each module has its own comprehensive README:
- `data_pipeline/README.md` - Data pipeline details and API
- `analytics/README.md` - Analytics methodology and results
- `support_assistant/README.md` - RAG architecture and usage

## License

This project is submitted for academic evaluation. All code is original work using permissively licensed open-source libraries.

## Contact

For questions about this project, please refer to the module-specific README files or the assignment documentation.
