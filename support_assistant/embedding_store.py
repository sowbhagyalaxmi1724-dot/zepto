"""
Embedding Store Module for Support Assistant
Creates and stores embeddings for document chunks using sentence-transformers.
"""

import numpy as np
import json
from typing import List, Dict
from sentence_transformers import SentenceTransformer
import faiss


class EmbeddingStore:
    """Manages embeddings and vector storage for RAG system."""
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """
        Initialize embedding store.
        
        Args:
            model_name: Name of sentence-transformers model to use
                        all-MiniLM-L6-v2 is free, fast, and good quality
        """
        print(f"Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name)
        self.embeddings = None
        self.index = None
        self.chunks = []
    
    def create_embeddings(self, chunks: List[Dict]) -> np.ndarray:
        """
        Create embeddings for document chunks.
        
        Args:
            chunks: List of chunk dictionaries
            
        Returns:
            Numpy array of embeddings
        """
        if not chunks:
            raise ValueError("No chunks provided for embedding")
        
        # Extract text content from chunks
        texts = [chunk['content'] for chunk in chunks]
        self.chunks = chunks
        
        print(f"Creating embeddings for {len(texts)} chunks...")
        embeddings = self.model.encode(
            texts,
            show_progress_bar=True,
            batch_size=32,
            normalize_embeddings=True
        )
        
        self.embeddings = np.array(embeddings).astype('float32')
        print(f"Created embeddings with shape: {self.embeddings.shape}")
        
        return self.embeddings
    
    def build_faiss_index(self) -> faiss.Index:
        """
        Build FAISS index for fast similarity search.
        
        Returns:
            FAISS index object
        """
        if self.embeddings is None:
            raise ValueError("No embeddings available. Create embeddings first.")
        
        dimension = self.embeddings.shape[1]
        
        # Use IndexFlatIP for inner product (cosine similarity with normalized embeddings)
        self.index = faiss.IndexFlatIP(dimension)
        self.index.add(self.embeddings)
        
        print(f"Built FAISS index with {self.index.ntotal} vectors")
        return self.index
    
    def save_embeddings(self, embeddings_file: str = "embeddings.npy"):
        """Save embeddings to numpy file."""
        if self.embeddings is None:
            raise ValueError("No embeddings to save")
        
        np.save(embeddings_file, self.embeddings)
        print(f"Embeddings saved to {embeddings_file}")
    
    def load_embeddings(self, embeddings_file: str = "embeddings.npy") -> np.ndarray:
        """Load embeddings from numpy file."""
        self.embeddings = np.load(embeddings_file)
        print(f"Loaded embeddings with shape: {self.embeddings.shape}")
        return self.embeddings
    
    def save_index(self, index_file: str = "faiss_index.bin"):
        """Save FAISS index to file."""
        if self.index is None:
            raise ValueError("No index to save")
        
        faiss.write_index(self.index, index_file)
        print(f"FAISS index saved to {index_file}")
    
    def load_index(self, index_file: str = "faiss_index.bin") -> faiss.Index:
        """Load FAISS index from file."""
        self.index = faiss.read_index(index_file)
        print(f"Loaded FAISS index with {self.index.ntotal} vectors")
        return self.index
    
    def search(self, query: str, k: int = 5) -> List[Dict]:
        """
        Search for similar chunks to query.
        
        Args:
            query: Search query text
            k: Number of results to return
            
        Returns:
            List of dictionaries with chunk info and similarity scores
        """
        if self.index is None:
            raise ValueError("Index not built. Call build_faiss_index first.")
        
        # Create query embedding
        query_embedding = self.model.encode(
            [query],
            normalize_embeddings=True
        ).astype('float32')
        
        # Search index
        similarities, indices = self.index.search(query_embedding, k)
        
        # Prepare results
        results = []
        for i in range(k):
            chunk_idx = indices[0][i]
            similarity = similarities[0][i]
            
            if chunk_idx >= 0 and chunk_idx < len(self.chunks):
                result = {
                    'chunk': self.chunks[chunk_idx],
                    'similarity_score': float(similarity),
                    'rank': i + 1
                }
                results.append(result)
        
        return results
    
    def get_embedding_stats(self) -> Dict:
        """Get statistics about embeddings."""
        if self.embeddings is None:
            return {}
        
        return {
            'num_embeddings': len(self.embeddings),
            'embedding_dimension': self.embeddings.shape[1],
            'mean_norm': float(np.mean(np.linalg.norm(self.embeddings, axis=1))),
            'min_value': float(np.min(self.embeddings)),
            'max_value': float(np.max(self.embeddings))
        }


def main():
    """Main execution function."""
    from document_processor import DocumentProcessor
    
    # Load chunks
    processor = DocumentProcessor()
    processor.load_chunks()
    
    if not processor.chunks:
        print("No chunks found. Run document_processor.py first.")
        return
    
    # Create embeddings
    store = EmbeddingStore()
    embeddings = store.create_embeddings(processor.chunks)
    
    # Build index
    store.build_faiss_index()
    
    # Save artifacts
    store.save_embeddings()
    store.save_index()
    
    # Print stats
    stats = store.get_embedding_stats()
    print("\n=== Embedding Statistics ===")
    print(f"Number of embeddings: {stats['num_embeddings']}")
    print(f"Embedding dimension: {stats['embedding_dimension']}")
    print(f"Mean norm: {stats['mean_norm']:.4f}")
    
    # Test search
    print("\n=== Test Search ===")
    test_query = "What is the return policy?"
    results = store.search(test_query, k=3)
    
    for result in results:
        print(f"\nRank {result['rank']} (Score: {result['similarity_score']:.4f})")
        print(f"Source: {result['chunk']['document_title']}")
        print(f"Content: {result['chunk']['content'][:200]}...")


if __name__ == "__main__":
    main()
