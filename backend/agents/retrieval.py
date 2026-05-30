import logging
from datetime import datetime
from typing import Dict, Any, List
from backend.mcp_client import mcp_client
from backend.agents.state import RAGState

logger = logging.getLogger("retrieval_agent")

async def retrieval_node(state: RAGState) -> Dict[str, Any]:
    """Node that handles retrieving information from vector db and/or web search."""
    analysis = state.get("query_analysis", {})
    api_key = state.get("api_key", "")
    
    intent = analysis.get("intent", "document_search")
    doc_query = analysis.get("search_query", "")
    web_query = analysis.get("web_query", "")
    
    agent_trace = state.get("agent_trace", [])
    trace_entry = {
        "agent": "Retrieval Agent",
        "message": f"Starting retrieval. Intent: '{intent}'",
        "timestamp": datetime.now().isoformat()
    }
    
    retrieved_docs = []
    
    # 1. Document retrieval from Vector DB MCP Server
    if intent in ["document_search", "hybrid"] and doc_query:
        try:
            trace_entry["message"] += f" | Querying Vector DB for: '{doc_query}'"
            response = await mcp_client.search_vector_db(
                query=doc_query, 
                top_k=8, # fetch a few extra for re-ranking
                api_key=api_key,
                use_hybrid=True
            )
            
            chunks = response.get("results", [])
            for chunk in chunks:
                meta = chunk.get("metadata", {})
                retrieved_docs.append({
                    "content": chunk.get("content", ""),
                    "source": meta.get("source", "unknown"),
                    "page": meta.get("page_number", 1),
                    "type": "document",
                    "hybrid_score": chunk.get("hybrid_score", 0.0),
                    "dense_similarity": chunk.get("dense_similarity", None)
                })
                
            trace_entry["message"] += f" (Found {len(chunks)} chunks)"
        except Exception as e:
            logger.error(f"Retrieval Agent Vector DB error: {str(e)}")
            trace_entry["message"] += f" (Vector DB failed: {str(e)})"
            
    # 2. Web search retrieval from Web Search MCP Server
    if intent in ["web_search", "hybrid"] and web_query:
        try:
            trace_entry["message"] += f" | Querying Web Search for: '{web_query}'"
            response = await mcp_client.search_web(
                query=web_query,
                max_results=5
            )
            
            web_results = response.get("results", [])
            for r in web_results:
                retrieved_docs.append({
                    "content": r.get("snippet", ""),
                    "source": r.get("url", ""),
                    "title": r.get("title", ""),
                    "type": "web"
                })
                
            trace_entry["message"] += f" (Found {len(web_results)} web links)"
        except Exception as e:
            logger.error(f"Retrieval Agent Web Search error: {str(e)}")
            trace_entry["message"] += f" (Web Search failed: {str(e)})"
            
    # If conversational or no results found, log it
    if not retrieved_docs:
        trace_entry["message"] += " | No external content retrieved."
        
    return {
        "retrieved_docs": retrieved_docs,
        "agent_trace": agent_trace + [trace_entry],
        "next_node": "reranking"
    }
