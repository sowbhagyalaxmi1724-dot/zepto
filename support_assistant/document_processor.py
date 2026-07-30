"""
Document Processor: Loads, chunks, embeds, and stores documents in ChromaDB.
"""

import os
from typing import List, Dict
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings


class DocumentProcessor:
    """Process documents for RAG pipeline."""
    
    def __init__(self, docs_dir: str = "docs", chunk_size: int = 500, chunk_overlap: int = 50):
        self.docs_dir = docs_dir
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        self.chroma_client = chromadb.PersistentClient(path="./chroma_db")
        self.collection = None
        
    def load_documents(self) -> List[Dict[str, str]]:
        """Load all documents from the docs directory."""
        documents = []
        for i in range(1, 9):
            doc_path = os.path.join(self.docs_dir, f"doc_{i:02d}.txt")
            if os.path.exists(doc_path):
                with open(doc_path, 'r', encoding='utf-8') as f:
                    content = f.read().strip()
                    documents.append({
                        'id': f"doc_{i:02d}",
                        'content': content
                    })
        return documents
    
    def chunk_document(self, doc: Dict[str, str]) -> List[Dict[str, str]]:
        """Chunk a single document with overlap."""
        content = doc['content']
        chunks = []
        start = 0
        chunk_id = 0
        
        while start < len(content):
            end = start + self.chunk_size
            chunk_content = content[start:end]
            
            chunks.append({
                'chunk_id': f"{doc['id']}_chunk_{chunk_id:03d}",
                'doc_id': doc['id'],
                'content': chunk_content
            })
            
            start = end - self.chunk_overlap
            chunk_id += 1
            
        return chunks
    
    def chunk_all_documents(self, documents: List[Dict[str, str]]) -> List[Dict[str, str]]:
        """Chunk all documents."""
        all_chunks = []
        for doc in documents:
            chunks = self.chunk_document(doc)
            all_chunks.extend(chunks)
        return all_chunks
    
    def embed_chunks(self, chunks: List[Dict[str, str]]) -> List[List[float]]:
        """Embed chunks using sentence-transformers."""
        texts = [chunk['content'] for chunk in chunks]
        embeddings = self.model.encode(texts, show_progress_bar=True)
        return embeddings.tolist()
    
    def store_in_chromadb(self, chunks: List[Dict[str, str]], embeddings: List[List[float]]):
        """Store chunks and embeddings in ChromaDB."""
        # Delete existing collection if it exists
        try:
            self.chroma_client.delete_collection("zepto_policies")
        except:
            pass
        
        # Create new collection
        self.collection = self.chroma_client.create_collection(
            name="zepto_policies",
            metadata={"description": "Zepto policy documents"}
        )
        
        # Prepare data for ChromaDB
        ids = [chunk['chunk_id'] for chunk in chunks]
        documents = [chunk['content'] for chunk in chunks]
        metadatas = [{'doc_id': chunk['doc_id']} for chunk in chunks]
        
        # Add to collection
        self.collection.add(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
            embeddings=embeddings
        )
        
        print(f"Stored {len(chunks)} chunks in ChromaDB collection 'zepto_policies'")
    
    def process_and_store(self):
        """Complete pipeline: load, chunk, embed, store."""
        print("=" * 80)
        print("DOCUMENT PROCESSING PIPELINE")
        print("=" * 80)
        
        # Load documents
        print("\nLoading documents...")
        documents = self.load_documents()
        print(f"Loaded {len(documents)} documents")
        
        # Chunk documents
        print("\nChunking documents...")
        chunks = self.chunk_all_documents(documents)
        print(f"Created {len(chunks)} chunks")
        
        # Embed chunks
        print("\nEmbedding chunks with all-MiniLM-L6-v2...")
        embeddings = self.embed_chunks(chunks)
        print(f"Generated {len(embeddings)} embeddings (dimension: {len(embeddings[0])})")
        
        # Store in ChromaDB
        print("\nStoring in ChromaDB...")
        self.store_in_chromadb(chunks, embeddings)
        
        print("\n" + "=" * 80)
        print("PROCESSING COMPLETE")
        print("=" * 80)
        
        return chunks, embeddings
    
    def query_chromadb(self, query_text: str, n_results: int = 3) -> List[Dict]:
        """Query ChromaDB for similar chunks."""
        if self.collection is None:
            self.collection = self.chroma_client.get_collection("zepto_policies")
        
        # Embed query
        query_embedding = self.model.encode([query_text]).tolist()
        
        # Query ChromaDB
        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=n_results
        )
        
        # Format results
        formatted_results = []
        for i in range(len(results['ids'][0])):
            formatted_results.append({
                'chunk_id': results['ids'][0][i],
                'content': results['documents'][0][i],
                'metadata': results['metadatas'][0][i],
                'distance': results['distances'][0][i]
            })
        
        return formatted_results


if __name__ == "__main__":
    processor = DocumentProcessor()
    processor.process_and_store()
    
    # Test query
    print("\n" + "=" * 80)
    print("TEST QUERY")
    print("=" * 80)
    test_query = "What is the delivery policy?"
    results = processor.query_chromadb(test_query, n_results=3)
    print(f"\nQuery: {test_query}")
    print(f"\nTop {len(results)} results:")
    for i, result in enumerate(results, 1):
        print(f"\n{i}. Chunk ID: {result['chunk_id']}")
        print(f"   Document: {result['metadata']['doc_id']}")
        print(f"   Distance: {result['distance']:.4f}")
        print(f"   Content: {result['content'][:200]}...")
