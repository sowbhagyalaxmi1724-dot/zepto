"""
FastAPI application for Support Assistant RAG system.
POST /ask endpoint with Pydantic request/response models.
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import List
import os
from rag_graph import RAGGraph, QAResponse


# Request Model
class QueryRequest(BaseModel):
    query: str = Field(..., description="User's question", min_length=1)


# Response Model (same as QAResponse but for API)
class QueryResponse(BaseModel):
    answer: str = Field(..., description="The answer to the user's question")
    sources: List[str] = Field(default_factory=list, description="List of chunk/document IDs used")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score 0-1")


# Initialize FastAPI app
app = FastAPI(
    title="Zepto Support Assistant",
    description="RAG-based customer support Q&A system",
    version="1.0.0"
)

# Initialize RAG graph
rag_graph = RAGGraph()


@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "message": "Zepto Support Assistant API",
        "endpoints": {
            "/ask": "POST endpoint for asking questions",
            "/health": "GET endpoint for health check"
        },
        "mock_llm": os.getenv("MOCK_LLM", "1") == "1"
    }


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {"status": "healthy"}


@app.post("/ask", response_model=QueryResponse)
async def ask_question(request: QueryRequest):
    """
    Ask a question about Zepto policies.
    
    - **query**: User's question (required)
    
    Returns:
    - **answer**: The answer to the question
    - **sources**: List of chunk/document IDs used for retrieval
    - **confidence**: Confidence score (0-1)
    """
    try:
        # Run RAG graph
        result: QAResponse = rag_graph.run(request.query)
        
        # Convert to API response
        return QueryResponse(
            answer=result.answer,
            sources=result.sources,
            confidence=result.confidence
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=7860)
