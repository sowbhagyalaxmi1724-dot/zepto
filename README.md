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
├── analytics/              # Titanic dataset analytics pipeline
│   ├── 01_eda.py          # EDA and data cleaning (Part A)
│   ├── 02_modeling.py     # Predictive modeling (Part B)
│   ├── titanic.csv        # Original dataset (offline fallback)
│   ├── titanic_cleaned.csv # Cleaned dataset
│   ├── titanic_pipeline.joblib # Saved complete pipeline
│   ├── *.png              # Visualization plots
│   ├── requirements.txt    # Python dependencies
│   └── README.md          # Module documentation
├── support_assistant/      # GenAI support assistant
│   ├── docs/              # Policy documents (TXT files - 8 documents)
│   ├── document_processor.py  # Document ingestion, chunking, embedding, ChromaDB storage
│   ├── prompt_template.py # Structured prompt template with role-context-task-format-length
│   ├── rag_graph.py       # LangGraph implementation with MOCK_LLM toggle
│   ├── main.py            # FastAPI application with POST /ask endpoint
│   ├── chroma_db/         # ChromaDB vector database (persistent storage)
│   ├── Dockerfile         # Container configuration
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
**Purpose**: Comprehensive Titanic dataset analysis with EDA and predictive modeling.

**Key Features**:
- Two-stage pipeline: EDA (01_eda.py) → Modeling (02_modeling.py)
- Single dataset load via seaborn with offline CSV fallback
- Threshold-based missing value handling (5%, 30% rules)
- Univariate/bivariate/multivariate analysis with written interpretations
- Three classifiers: Logistic Regression, Decision Tree, Random Forest
- Full evaluation suite: confusion matrix, accuracy, precision, recall, F1, ROC/AUC
- Imbalance handling comparison: baseline vs class_weight vs SMOTE
- GridSearchCV hyperparameter tuning with OOB score
- Regression side-task: fare prediction with heteroscedasticity analysis
- Complete pipeline persistence with joblib

**Design Decisions**:
- **Data Source**: Titanic dataset via seaborn (sns.load_dataset('titanic'))
- **Pipeline Structure**: Sequential stages ensure data consistency (single load)
- **Missing Value Strategy**: Under 5% drop rows, 5-30% impute, over 30% drop column
- **Preprocessing**: Fit on training data only, transform on test data (no leakage)
- **Algorithms**: Logistic Regression, Decision Tree, Random Forest for comparison
- **Evaluation**: Comprehensive metrics with written interpretations

**Run Instructions**:
```bash
cd analytics
pip install -r requirements.txt
# Stage 1: EDA and data cleaning
python 01_eda.py
# Stage 2: Predictive modeling
python 02_modeling.py
```

### 3. Support Assistant Module (`/support_assistant`)
**Purpose**: GenAI support assistant answering policy questions using RAG with LangGraph orchestration.

**Key Features**:
- RAG (Retrieval-Augmented Generation) architecture with LangGraph
- 8 Zepto policy documents (delivery, returns, membership, tracking, cancellation, damaged items, gift cards, support hours)
- LangGraph StateGraph with 3 nodes: classify_intent, retrieve_and_answer, direct_answer
- MOCK_LLM toggle: deterministic mock mode (graded baseline) + optional real LLM extension
- ChromaDB for vector storage (persistent)
- sentence-transformers (all-MiniLM-L6-v2) for embeddings
- FastAPI REST API with POST /ask endpoint
- Pydantic-validated JSON responses (answer/sources/confidence)
- Docker containerization support

**Design Decisions**:
- **Architecture**: LangGraph for orchestration, ChromaDB for vector storage, FastAPI for serving
- **MOCK_LLM Toggle**: Default (MOCK_LLM=1) uses keyword heuristic and canned answers - fully deterministic and offline (graded baseline)
- **Embeddings**: all-MiniLM-L6-v2 - fast, free, high-quality model (384 dimensions)
- **Vector Store**: ChromaDB persistent client for efficient cosine similarity search
- **Documents**: TXT format with exact specified content (8 documents)
- **Chunking**: 500-character chunks with 50-character overlap
- **Prompt Template**: Structured role-context-task-format-length skeleton with negative constraint and few-shot examples
- **No API Costs**: Uses only free, open-source tools for graded baseline

**Run Instructions**:
```bash
cd support_assistant
pip install -r requirements.txt
python document_processor.py  # Build vector database (first time only)
uvicorn main:app --host 0.0.0.0 --port 7860  # Run FastAPI server
```

**Docker Deployment**:
```bash
cd support_assistant
docker build -t zepto-support-assistant .
docker run -p 7860:7860 zepto-support-assistant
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

# 2. Run analytics pipeline (independent Titanic analysis)
cd ../analytics
pip install -r requirements.txt
python 01_eda.py
python 02_modeling.py

# 3. Run support assistant (independent module)
cd ../support_assistant
pip install -r requirements.txt
python document_processor.py  # Build vector database (first time only)
uvicorn main:app --host 0.0.0.0 --port 7860  # Run FastAPI server
```

## Design Decisions Summary

### Cross-Module Integration
The modules demonstrate different AI/ML capabilities:
- **Data Pipeline** demonstrates data engineering with web scraping and relational storage
- **Analytics** demonstrates end-to-end ML workflow with Titanic dataset analysis
- **Support Assistant** demonstrates GenAI capabilities with RAG architecture

### Technology Stack
All modules use free, open-source tools:
- **Data Pipeline**: requests, BeautifulSoup, pandas, SQLAlchemy, SQLite
- **Analytics**: pandas, scikit-learn, matplotlib, seaborn, imbalanced-learn, joblib
- **Support Assistant**: FastAPI, Uvicorn, Pydantic, sentence-transformers, ChromaDB

### No Paid Services
Every external service used has a free path:
- books.toscrape.com: Completely free website for web scraping practice, no authentication required
- sentence-transformers: Open-source, Apache 2.0 licensed
- ChromaDB: Open-source, Apache 2.0 licensed
- All other libraries: Open-source with permissive licenses

### Data Flow Architecture
```
Data Pipeline: Web Scraping → Cleaning → Relational Storage (SQLite)
    ↓
Analytics: Titanic Dataset → EDA → Modeling → Evaluation (Independent)
    ↓
Support Assistant: RAG Architecture → Vector Search → Q&A (Independent)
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
- **EDA**: Univariate/bivariate/multivariate analysis with written interpretations
- **Missing Value Handling**: Threshold-based strategy (5%, 30% rules)
- **Modeling**: Three classifiers with full evaluation suite
- **Imbalance Handling**: Baseline vs class_weight vs SMOTE comparison
- **Hyperparameter Tuning**: GridSearchCV with OOB score
- **Regression**: Fare prediction with heteroscedasticity analysis
- **Pipeline Persistence**: Complete pipeline saved with joblib

### Support Assistant
- **LangGraph Orchestration**: 3-node graph (classify_intent, retrieve_and_answer, direct_answer)
- **MOCK_LLM Toggle**: Deterministic mock mode (graded baseline) + optional real LLM extension
- **ChromaDB Storage**: Persistent vector database for embeddings
- **Semantic Search**: High-quality embeddings with all-MiniLM-L6-v2
- **FastAPI REST API**: POST /ask endpoint with Pydantic validation
- **Structured Prompt**: Role-context-task-format-length skeleton with negative constraint and few-shot examples
- **Docker Support**: Containerized deployment ready
- **Source Attribution**: All answers cite chunk/document IDs

## Output Files

### Data Pipeline Outputs
- `data_pipeline/raw_books.json` - Raw scraped book data
- `data_pipeline/raw_categories.json` - Raw scraped categories
- `data_pipeline/clean_books.csv` - Cleaned book data
- `data_pipeline/clean_categories.csv` - Cleaned category data
- `data_pipeline/books_data.db` - SQLite database with two-table PK/FK schema

### Analytics Outputs
- `analytics/titanic.csv` - Original dataset (offline fallback)
- `analytics/titanic_cleaned.csv` - Cleaned dataset
- `analytics/titanic_pipeline.joblib` - Complete fitted pipeline
- `analytics/univariate_analysis.png` - Age and fare distributions
- `analytics/correlation_heatmap.png` - 6×6 correlation matrix
- `analytics/multivariate_data_story.png` - 4 survival analysis charts
- `analytics/standardization_comparison.png` - Before/after standardization
- `analytics/decision_tree.png` - Decision tree visualization
- `analytics/roc_curves.png` - ROC curves comparison
- `analytics/residual_plot.png` - Regression residual plot

### Support Assistant Outputs
- `support_assistant/docs/doc_01.txt` through `docs/doc_08.txt` - 8 Zepto policy documents
- `support_assistant/chroma_db/` - ChromaDB persistent vector database
- `support_assistant/Dockerfile` - Container configuration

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
## GitHub Publishing\n\nThis repository now includes a feature branch workflow with explicit commits and merge history for demonstration purposes.\n
