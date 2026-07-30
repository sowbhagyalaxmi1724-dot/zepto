# Support Assistant Module

## Overview
This module implements a GenAI-powered support assistant that answers policy questions using Retrieval-Augmented Generation (RAG). It demonstrates how to build a grounded question-answering system that retrieves relevant information from Zepto's policy documents.

## Design Decisions

### RAG Architecture
- **Choice**: Retrieval-Augmented Generation with sentence-transformers
- **Rationale**: 
  - Provides accurate, grounded answers from actual policy documents
  - No hallucination risk compared to pure generation
  - Free, open-source models (no API costs)
  - Efficient for document-based Q&A

### Technology Stack
- **sentence-transformers**: Free, open-source embedding models
- **FAISS**: Efficient vector similarity search (Facebook AI library)
- **all-MiniLM-L6-v2**: Fast, high-quality embedding model (384 dimensions)
- **Markdown**: Policy documents stored in human-readable format

### Document Strategy
- **Choice**: Markdown files for policy documents
- **Rationale**: 
  - Easy to read and edit
  - Preserves formatting and structure
  - Can be version controlled
  - Simple to parse and chunk

### Chunking Strategy
- **Chunk Size**: 500 characters with 50-character overlap
- **Rationale**: 
  - Preserves context while allowing granular retrieval
  - Overlap ensures no information loss at boundaries
  - Good balance between specificity and comprehensiveness

## Components

### document_processor.py
- Loads markdown policy documents from documents directory
- Splits documents into chunks with overlap
- Cleans chunks by removing empty content
- Saves chunks to JSON for reproducibility
- Provides chunk statistics and summaries

### embedding_store.py
- Creates embeddings using sentence-transformers
- Builds FAISS index for fast similarity search
- Saves and loads embeddings and index
- Performs similarity search for queries
- Uses cosine similarity (normalized embeddings)

### qa_system.py
- Orchestrates the complete RAG pipeline
- Provides question-answering interface
- Combines retrieval with answer generation
- Supports batch processing of queries
- Interactive mode for real-time Q&A

### documents/
Contains Zepto policy documents:
- **return_policy.md**: Product return policies and procedures
- **delivery_policy.md**: Delivery timeframes, fees, and standards
- **payment_policy.md**: Payment methods, security, and refunds
- **privacy_policy.md**: Data collection, usage, and protection

## Setup

```bash
cd support_assistant
pip install -r requirements.txt
```

## Usage

### Build the RAG system (first time)
```bash
python document_processor.py  # Process documents into chunks
python embedding_store.py     # Create embeddings and build index
```

Or use the QA system to build everything:
```bash
python qa_system.py
```

### Run demo questions
```bash
python qa_system.py
```

### Interactive mode
```bash
python qa_system.py --interactive
```

Then ask questions like:
- "What is the return policy?"
- "How long does delivery take?"
- "What payment methods are accepted?"
- "How is my data protected?"

### Use in Python code
```python
from qa_system import QASystem

# Initialize system
qa = QASystem(load_existing=True)

# Answer a question
result = qa.answer_question("What is the return policy?")
print(result['answer'])
print(result['sources'])

# Get system info
info = qa.get_system_info()
print(info)
```

## Output Files

### Data Files
- `chunks.json` - Processed document chunks with metadata
- `embeddings.npy` - Numpy array of chunk embeddings
- `faiss_index.bin` - FAISS vector index for fast search

## Architecture Diagram

```
Documents (Markdown)
    ↓
Document Processor
    ↓
Chunks (JSON)
    ↓
Embedding Store (sentence-transformers)
    ↓
Embeddings (numpy) + FAISS Index
    ↓
QA System
    ↓
User Query → Embedding → Search → Retrieve → Answer
```

## Key Features

- **Grounded Answers**: All answers based on actual policy documents
- **Fast Retrieval**: FAISS enables sub-millisecond search
- **Scalable**: Can handle thousands of documents
- **No API Costs**: Uses free, open-source models
- **Interactive**: Real-time question answering
- **Batch Processing**: Answer multiple questions efficiently

## Retrieval Process

1. **Query Encoding**: User question encoded to embedding
2. **Similarity Search**: FAISS finds most similar chunks
3. **Context Assembly**: Top-k chunks combined as context
4. **Answer Generation**: Relevant excerpt extracted from context
5. **Source Attribution**: Original documents cited

## Embedding Model

**Model**: all-MiniLM-L6-v2
- **Dimension**: 384
- **Speed**: Fast inference suitable for real-time
- **Quality**: Good performance on semantic similarity tasks
- **Size**: Small (~80MB) - easy to ship
- **License**: Apache 2.0 (free for commercial use)

## FAISS Index

**Type**: IndexFlatIP (Inner Product)
- **Similarity**: Cosine similarity (with normalized embeddings)
- **Accuracy**: Exact search (no approximation)
- **Speed**: Optimized for similarity search
- **Memory**: Efficient storage of vectors

## Chunking Strategy

- **Size**: 500 characters per chunk
- **Overlap**: 50 characters between chunks
- **Method**: Header-aware splitting to preserve structure
- **Cleaning**: Removes empty chunks and excessive whitespace

## Answer Generation

Uses extraction-based approach:
1. Retrieve top-k most relevant chunks
2. Extract most relevant sentence based on keyword overlap
3. Combine with source attribution
4. Provide additional source information

## Advantages of This Approach

- **No Hallucination**: Answers grounded in actual documents
- **Updatable**: Easy to add new policy documents
- **Transparent**: Source attribution for verification
- **Cost-Free**: No API calls or paid services
- **Fast**: Sub-second response times
- **Accurate**: High-quality retrieval with semantic search

## Limitations

- **Extraction-based**: Answers are excerpts, not generated text
- **Context Window**: Limited by chunk size
- **Complex Queries**: May struggle with multi-part questions
- **No Reasoning**: Pure retrieval, no logical inference

## Future Enhancements

- Add more policy documents
- Implement hybrid search (keyword + semantic)
- Add answer generation with LLM (optional)
- Implement conversation memory
- Add confidence scoring
- Support multiple languages

## Integration

This module is self-contained and does not depend on the other modules. It can run independently as a standalone policy Q&A system.

## Free Service Note

This module uses only free, open-source tools:
- sentence-transformers: Apache 2.0 licensed
- FAISS: MIT licensed
- No API keys or paid services required
