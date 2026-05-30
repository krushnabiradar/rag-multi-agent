from typing import TypedDict, List, Dict, Any, Optional

class RAGState(TypedDict):
    """The state definition for the LangGraph multi-agent RAG workflow."""
    
    # Inputs
    query: str                            # The raw input query from the user
    chat_history: List[Dict[str, Any]]     # Previous conversation history turns
    api_key: str                          # The Gemini API Key
    
    # Intermediate steps
    current_question: str                 # Contextualized query (handles follow-ups)
    query_analysis: Dict[str, Any]        # Intent analysis: search terms, source decisions (web vs docs)
    retrieved_docs: List[Dict[str, Any]]   # Raw chunks retrieved from Vector DB and Web search
    reranked_docs: List[Dict[str, Any]]    # Ranked and filtered document chunks
    generation: str                       # The raw draft answer from the Generator Agent
    citations: List[Dict[str, Any]]       # Extracted document/web citations
    
    # Final output
    final_response: str                   # Clean markdown response with citation markers
    
    # Trace tracking
    agent_trace: List[Dict[str, Any]]     # Execution step-by-step logs for UI visualization
    next_node: str                        # The next routing node for the orchestrator
