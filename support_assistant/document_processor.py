"""
Document Processor Module for Support Assistant
Ingests and chunks policy documents for RAG system.
"""

import os
import re
from typing import List, Dict
from pathlib import Path


class DocumentProcessor:
    """Processes and chunks policy documents for RAG."""
    
    def __init__(self, documents_dir: str = "documents"):
        self.documents_dir = documents_dir
        self.documents = []
        self.chunks = []
    
    def load_documents(self) -> List[Dict]:
        """
        Load all markdown documents from the documents directory.
        
        Returns:
            List of document dictionaries with metadata
        """
        documents = []
        doc_path = Path(self.documents_dir)
        
        if not doc_path.exists():
            print(f"Documents directory {self.documents_dir} not found")
            return documents
        
        for file_path in doc_path.glob("*.md"):
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            documents.append({
                'filename': file_path.name,
                'title': self._extract_title(content),
                'content': content,
                'path': str(file_path)
            })
        
        self.documents = documents
        print(f"Loaded {len(documents)} documents from {self.documents_dir}")
        return documents
    
    def _extract_title(self, content: str) -> str:
        """Extract the title from markdown content."""
        first_line = content.split('\n')[0]
        if first_line.startswith('#'):
            return first_line.lstrip('#').strip()
        return "Untitled Document"
    
    def chunk_documents(self, chunk_size: int = 500, chunk_overlap: int = 50) -> List[Dict]:
        """
        Split documents into chunks for embedding and retrieval.
        
        Args:
            chunk_size: Maximum characters per chunk
            chunk_overlap: Number of characters to overlap between chunks
            
        Returns:
            List of chunk dictionaries
        """
        chunks = []
        
        for doc in self.documents:
            doc_chunks = self._chunk_text(doc['content'], chunk_size, chunk_overlap)
            
            for i, chunk_text in enumerate(doc_chunks):
                chunks.append({
                    'chunk_id': f"{doc['filename']}_{i}",
                    'document_title': doc['title'],
                    'document_source': doc['filename'],
                    'chunk_index': i,
                    'content': chunk_text,
                    'metadata': {
                        'filename': doc['filename'],
                        'title': doc['title'],
                        'chunk_index': i
                    }
                })
        
        self.chunks = chunks
        print(f"Created {len(chunks)} chunks from {len(self.documents)} documents")
        return chunks
    
    def _chunk_text(self, text: str, chunk_size: int, chunk_overlap: int) -> List[str]:
        """
        Split text into chunks with overlap.
        
        Args:
            text: Text to chunk
            chunk_size: Maximum characters per chunk
            chunk_overlap: Number of characters to overlap
            
        Returns:
            List of text chunks
        """
        # Split by headers first to preserve document structure
        sections = re.split(r'\n#{1,3}\s+', text)
        
        chunks = []
        current_chunk = ""
        
        for section in sections:
            # If section is small enough, add to current chunk
            if len(current_chunk) + len(section) <= chunk_size:
                current_chunk += section + "\n\n"
            else:
                # Save current chunk if it exists
                if current_chunk:
                    chunks.append(current_chunk.strip())
                
                # If section is larger than chunk_size, split it
                if len(section) > chunk_size:
                    sub_chunks = self._split_large_text(section, chunk_size, chunk_overlap)
                    chunks.extend(sub_chunks)
                    current_chunk = ""
                else:
                    current_chunk = section + "\n\n"
        
        # Add final chunk
        if current_chunk:
            chunks.append(current_chunk.strip())
        
        return chunks
    
    def _split_large_text(self, text: str, chunk_size: int, chunk_overlap: int) -> List[str]:
        """Split large text into overlapping chunks."""
        chunks = []
        start = 0
        
        while start < len(text):
            end = start + chunk_size
            chunk = text[start:end]
            chunks.append(chunk)
            start = end - chunk_overlap
        
        return chunks
    
    def clean_chunks(self) -> List[Dict]:
        """Clean chunks by removing empty content and excessive whitespace."""
        cleaned_chunks = []
        
        for chunk in self.chunks:
            # Remove excessive whitespace
            content = re.sub(r'\s+', ' ', chunk['content']).strip()
            
            # Filter out very short chunks
            if len(content) > 50:  # Minimum 50 characters
                chunk['content'] = content
                cleaned_chunks.append(chunk)
        
        self.chunks = cleaned_chunks
        print(f"Cleaned to {len(cleaned_chunks)} valid chunks")
        return cleaned_chunks
    
    def save_chunks(self, output_file: str = "chunks.json"):
        """Save chunks to JSON file."""
        import json
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(self.chunks, f, indent=2)
        
        print(f"Chunks saved to {output_file}")
    
    def load_chunks(self, input_file: str = "chunks.json") -> List[Dict]:
        """Load chunks from JSON file."""
        import json
        
        with open(input_file, 'r', encoding='utf-8') as f:
            self.chunks = json.load(f)
        
        print(f"Loaded {len(self.chunks)} chunks from {input_file}")
        return self.chunks
    
    def get_chunk_summary(self) -> Dict:
        """Get summary statistics about chunks."""
        if not self.chunks:
            return {}
        
        chunk_lengths = [len(chunk['content']) for chunk in self.chunks]
        
        return {
            'total_chunks': len(self.chunks),
            'total_documents': len(self.documents),
            'avg_chunk_length': sum(chunk_lengths) / len(chunk_lengths),
            'min_chunk_length': min(chunk_lengths),
            'max_chunk_length': max(chunk_lengths),
            'documents': [doc['title'] for doc in self.documents]
        }


def main():
    """Main execution function."""
    processor = DocumentProcessor()
    
    # Load documents
    processor.load_documents()
    
    if not processor.documents:
        print("No documents found to process")
        return
    
    # Chunk documents
    processor.chunk_documents(chunk_size=500, chunk_overlap=50)
    
    # Clean chunks
    processor.clean_chunks()
    
    # Save chunks
    processor.save_chunks()
    
    # Print summary
    summary = processor.get_chunk_summary()
    print("\n=== Chunk Summary ===")
    print(f"Total Documents: {summary['total_documents']}")
    print(f"Total Chunks: {summary['total_chunks']}")
    print(f"Average Chunk Length: {summary['avg_chunk_length']:.0f} characters")
    print(f"Documents: {', '.join(summary['documents'])}")


if __name__ == "__main__":
    main()
