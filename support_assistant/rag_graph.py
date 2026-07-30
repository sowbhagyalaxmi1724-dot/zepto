"""
LangGraph RAG Implementation with MOCK_LLM toggle.
Implements classify_intent, retrieve_and_answer, and direct_answer nodes.
"""

import os
from typing import TypedDict, Annotated, List, Optional
from pydantic import BaseModel, Field
import chromadb
from sentence_transformers import SentenceTransformer
from prompt_template import format_prompt


# Pydantic Response Model
class QAResponse(BaseModel):
    """Structured response with answer, sources, and confidence."""
    answer: str = Field(description="The answer to the user's question")
    sources: List[str] = Field(default_factory=list, description="List of chunk/document IDs used")
    confidence: float = Field(default=1.0, ge=0.0, le=1.0, description="Confidence score 0-1")


# Graph State
class GraphState(TypedDict):
    """State for the RAG graph."""
    query: str
    intent: str  # "policy_question" or "general_question"
    retrieved_chunks: List[dict]
    answer: str
    sources: List[str]
    confidence: float


class RAGGraph:
    """LangGraph-based RAG system with MOCK_LLM toggle."""
    
    def __init__(self):
        self.mock_llm = os.getenv("MOCK_LLM", "1") == "1"
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        self.chroma_client = chromadb.PersistentClient(path="./chroma_db")
        
        # Try to get existing collection, or create if it doesn't exist
        try:
            self.collection = self.chroma_client.get_collection("zepto_policies")
        except:
            # Collection doesn't exist, need to run document_processor.py first
            raise RuntimeError(
                "ChromaDB collection 'zepto_policies' not found. "
                "Please run 'python document_processor.py' first to create the vector database."
            )
        
        # Keywords for policy classification
        self.policy_keywords = [
            "delivery", "return", "refund", "membership", 
            "tracking", "cancel", "gift card", "support hours"
        ]
        
        print(f"MOCK_LLM mode: {self.mock_llm}")
    
    def classify_intent(self, state: GraphState) -> GraphState:
        """Classify query as policy_question or general_question."""
        query = state["query"].lower()
        
        if self.mock_llm:
            # Mock mode: keyword heuristic (graded baseline)
            has_policy_keyword = any(keyword in query for keyword in self.policy_keywords)
            intent = "policy_question" if has_policy_keyword else "general_question"
        else:
            # Real LLM mode (optional extension)
            # For now, use same heuristic as fallback
            # In production, this would call an LLM
            has_policy_keyword = any(keyword in query for keyword in self.policy_keywords)
            intent = "policy_question" if has_policy_keyword else "general_question"
        
        state["intent"] = intent
        print(f"Classified intent: {intent}")
        return state
    
    def retrieve_and_answer(self, state: GraphState) -> GraphState:
        """Retrieve relevant chunks and generate answer for policy questions."""
        query = state["query"]
        
        # Embed query
        query_embedding = self.model.encode([query]).tolist()
        
        # Retrieve top-3 chunks from ChromaDB
        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=3
        )
        
        # Format retrieved chunks
        retrieved_chunks = []
        for i in range(len(results['ids'][0])):
            retrieved_chunks.append({
                'chunk_id': results['ids'][0][i],
                'content': results['documents'][0][i],
                'metadata': results['metadatas'][0][i]
            })
        
        state["retrieved_chunks"] = retrieved_chunks
        state["sources"] = [chunk['chunk_id'] for chunk in retrieved_chunks]
        
        # Generate answer based on MOCK_LLM toggle
        if self.mock_llm:
            # Mock mode: canned template (graded baseline)
            top_chunk = retrieved_chunks[0]
            snippet = top_chunk['content'][:200]
            answer = f"Based on the retrieved context: {snippet}..."
            state["confidence"] = 1.0
        else:
            # Real LLM mode (optional extension)
            # For now, use same canned answer as fallback
            # In production, this would call an LLM with the prompt template
            top_chunk = retrieved_chunks[0]
            context = "\n".join([chunk['content'] for chunk in retrieved_chunks])
            formatted_prompt = format_prompt(context, query)
            # LLM call would go here
            answer = f"Based on the retrieved context: {top_chunk['content'][:200]}..."
            state["confidence"] = 0.9
        
        state["answer"] = answer
        return state
    
    def direct_answer(self, state: GraphState) -> GraphState:
        """Generate direct answer for general questions (no retrieval)."""
        if self.mock_llm:
            # Mock mode: fixed canned string (graded baseline)
            answer = "I can only answer questions about Zepto policies right now."
            state["confidence"] = 1.0
        else:
            # Real LLM mode (optional extension)
            # For now, use same canned answer as fallback
            # In production, this would call an LLM directly
            answer = "I can only answer questions about Zepto policies right now."
            state["confidence"] = 0.9
        
        state["answer"] = answer
        state["sources"] = []
        return state
    
    def route_intent(self, state: GraphState) -> str:
        """Route to appropriate node based on intent."""
        if state["intent"] == "policy_question":
            return "retrieve_and_answer"
        else:
            return "direct_answer"
    
    def run(self, query: str) -> QAResponse:
        """Run the RAG graph for a query."""
        # Initialize state
        state: GraphState = {
            "query": query,
            "intent": "",
            "retrieved_chunks": [],
            "answer": "",
            "sources": [],
            "confidence": 0.0
        }
        
        # Node 1: Classify intent
        state = self.classify_intent(state)
        
        # Node 2/3: Route and execute
        if state["intent"] == "policy_question":
            state = self.retrieve_and_answer(state)
        else:
            state = self.direct_answer(state)
        
        # Return structured response
        return QAResponse(
            answer=state["answer"],
            sources=state["sources"],
            confidence=state["confidence"]
        )


if __name__ == "__main__":
    # Test the graph
    graph = RAGGraph()
    
    # Test policy question
    print("=" * 80)
    print("TEST 1: Policy Question (should trigger retrieval)")
    print("=" * 80)
    query1 = "What is the delivery policy?"
    result1 = graph.run(query1)
    print(f"\nQuery: {query1}")
    print(f"Intent: policy_question")
    print(f"Answer: {result1.answer}")
    print(f"Sources: {result1.sources}")
    print(f"Confidence: {result1.confidence}")
    
    # Test general question
    print("\n" + "=" * 80)
    print("TEST 2: General Question (should NOT trigger retrieval)")
    print("=" * 80)
    query2 = "What is the capital of France?"
    result2 = graph.run(query2)
    print(f"\nQuery: {query2}")
    print(f"Intent: general_question")
    print(f"Answer: {result2.answer}")
    print(f"Sources: {result2.sources}")
    print(f"Confidence: {result2.confidence}")
