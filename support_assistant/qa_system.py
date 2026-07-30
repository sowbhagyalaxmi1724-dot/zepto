"""
QA System Module for Support Assistant
Provides question-answering interface using RAG.
"""

import json
from typing import List, Dict
from document_processor import DocumentProcessor
from embedding_store import EmbeddingStore


class QASystem:
    """Question-Answering system using RAG."""
    
    def __init__(self, load_existing: bool = True):
        """
        Initialize QA system.
        
        Args:
            load_existing: Whether to load existing embeddings and index
        """
        self.processor = DocumentProcessor()
        self.embedding_store = EmbeddingStore()
        self.loaded = False
        
        if load_existing:
            self.load_system()
    
    def load_system(self):
        """Load processed chunks, embeddings, and index."""
        try:
            # Load chunks
            self.processor.load_chunks()
            
            # Load embeddings
            self.embedding_store.load_embeddings()
            
            # Load index
            self.embedding_store.load_index()
            
            # Set chunks in embedding store
            self.embedding_store.chunks = self.processor.chunks
            
            self.loaded = True
            print("QA system loaded successfully")
            
        except FileNotFoundError as e:
            print(f"Could not load system: {e}")
            print("Run build_system() first to create embeddings and index")
            self.loaded = False
    
    def build_system(self, documents_dir: str = "documents"):
        """
        Build the complete RAG system from documents.
        
        Args:
            documents_dir: Directory containing policy documents
        """
        print("Building QA system from documents...")
        
        # Process documents
        self.processor.documents_dir = documents_dir
        self.processor.load_documents()
        self.processor.chunk_documents(chunk_size=500, chunk_overlap=50)
        self.processor.clean_chunks()
        self.processor.save_chunks()
        
        # Create embeddings
        self.embedding_store.create_embeddings(self.processor.chunks)
        self.embedding_store.build_faiss_index()
        
        # Save artifacts
        self.embedding_store.save_embeddings()
        self.embedding_store.save_index()
        
        self.loaded = True
        print("QA system built successfully")
    
    def answer_question(self, query: str, top_k: int = 3) -> Dict:
        """
        Answer a question using RAG.
        
        Args:
            query: User's question
            top_k: Number of relevant chunks to retrieve
            
        Returns:
            Dictionary with answer and sources
        """
        if not self.loaded:
            return {
                'error': 'System not loaded. Run build_system() or load_existing=True',
                'query': query
            }
        
        # Search for relevant chunks
        results = self.embedding_store.search(query, k=top_k)
        
        # Build answer from retrieved context
        answer = self._build_answer(query, results)
        
        return {
            'query': query,
            'answer': answer,
            'sources': [
                {
                    'document': r['chunk']['document_title'],
                    'similarity': r['similarity_score'],
                    'excerpt': r['chunk']['content'][:200] + '...'
                }
                for r in results
            ],
            'num_sources': len(results)
        }
    
    def _build_answer(self, query: str, results: List[Dict]) -> str:
        """
        Build an answer from retrieved chunks.
        
        Args:
            query: Original question
            results: Retrieved chunks with similarity scores
            
        Returns:
            Formatted answer string
        """
        if not results:
            return "I couldn't find relevant information to answer your question in the policy documents."
        
        # Combine relevant contexts
        contexts = [r['chunk']['content'] for r in results]
        combined_context = "\n\n".join(contexts)
        
        # Extract key information (simple extraction-based approach)
        answer_parts = []
        
        # Add a summary based on the most relevant chunk
        top_chunk = results[0]['chunk']
        answer_parts.append(f"Based on {top_chunk['document_title']}:")
        
        # Add relevant excerpt from top chunk
        excerpt = self._extract_relevant_excerpt(query, top_chunk['content'])
        answer_parts.append(excerpt)
        
        # If we have multiple sources, mention them
        if len(results) > 1:
            other_sources = [r['chunk']['document_title'] for r in results[1:]]
            answer_parts.append(f"\n\nAdditional information available from: {', '.join(other_sources)}")
        
        return "\n".join(answer_parts)
    
    def _extract_relevant_excerpt(self, query: str, content: str, max_length: int = 300) -> str:
        """
        Extract the most relevant excerpt from content.
        
        Args:
            query: Search query
            content: Document content
            max_length: Maximum length of excerpt
            
        Returns:
            Relevant excerpt
        """
        # Simple keyword matching for relevance
        query_words = set(query.lower().split())
        sentences = content.split('. ')
        
        # Score sentences by keyword overlap
        scored_sentences = []
        for sentence in sentences:
            sentence_words = set(sentence.lower().split())
            overlap = len(query_words & sentence_words)
            scored_sentences.append((overlap, sentence))
        
        # Sort by overlap score
        scored_sentences.sort(key=lambda x: x[0], reverse=True)
        
        # Get best sentence
        if scored_sentences and scored_sentences[0][0] > 0:
            best_sentence = scored_sentences[0][1]
            if len(best_sentence) > max_length:
                best_sentence = best_sentence[:max_length] + "..."
            return best_sentence
        
        # Fallback: return first sentence
        first_sentence = sentences[0] if sentences else content
        if len(first_sentence) > max_length:
            first_sentence = first_sentence[:max_length] + "..."
        return first_sentence
    
    def batch_answer(self, queries: List[str]) -> List[Dict]:
        """
        Answer multiple questions in batch.
        
        Args:
            queries: List of questions
            
        Returns:
            List of answer dictionaries
        """
        return [self.answer_question(q) for q in queries]
    
    def get_system_info(self) -> Dict:
        """Get information about the loaded system."""
        if not self.loaded:
            return {'status': 'not_loaded'}
        
        return {
            'status': 'loaded',
            'num_documents': len(self.processor.documents),
            'num_chunks': len(self.processor.chunks),
            'embedding_dimension': self.embedding_store.embeddings.shape[1],
            'documents': [doc['title'] for doc in self.processor.documents]
        }


def main():
    """Main execution function with interactive mode."""
    import sys
    
    print("=== Zepto Support Assistant ===")
    print("RAG-based Question Answering System\n")
    
    # Initialize system
    qa = QASystem(load_existing=True)
    
    if not qa.loaded:
        print("Building system from documents...")
        qa.build_system()
    
    # Print system info
    info = qa.get_system_info()
    print(f"System loaded with {info['num_documents']} documents")
    print(f"Total chunks: {info['num_chunks']}")
    print(f"Documents: {', '.join(info['documents'])}")
    print()
    
    # Interactive mode
    if len(sys.argv) > 1 and sys.argv[1] == "--interactive":
        print("Enter your questions (type 'quit' to exit):\n")
        
        while True:
            query = input("Your question: ").strip()
            
            if query.lower() in ['quit', 'exit', 'q']:
                print("Goodbye!")
                break
            
            if not query:
                continue
            
            # Get answer
            result = qa.answer_question(query, top_k=3)
            
            # Display answer
            print(f"\n{result['answer']}\n")
            print(f"Sources: {result['num_sources']}")
            for i, source in enumerate(result['sources'], 1):
                print(f"  {i}. {source['document']} (relevance: {source['similarity']:.2f})")
            print()
    
    else:
        # Demo questions
        demo_questions = [
            "What is the return policy?",
            "How long does delivery take?",
            "What payment methods are accepted?",
            "How is my data protected?"
        ]
        
        print("=== Demo Questions ===\n")
        
        for question in demo_questions:
            result = qa.answer_question(question, top_k=2)
            print(f"Q: {question}")
            print(f"A: {result['answer']}")
            print(f"Sources: {', '.join([s['document'] for s in result['sources']])}")
            print()


if __name__ == "__main__":
    main()
