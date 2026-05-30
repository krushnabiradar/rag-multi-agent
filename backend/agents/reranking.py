import json
import logging
from datetime import datetime
from typing import Dict, Any, List
from langchain_google_genai import ChatGoogleGenerativeAI
from backend.agents.state import RAGState

logger = logging.getLogger("reranking_agent")

SYSTEM_PROMPT = """You are an expert Re-ranking Agent. Your task is to evaluate the relevance of retrieved document chunks and web snippets to the user's current question.

For each item in the provided list of search results, assign a relevance score between 0.0 (completely irrelevant) and 10.0 (highly relevant, contains the direct answer).

Provide a brief one-sentence reason for each score.

Return your response ONLY as a valid JSON array of objects matching this schema:
[
  {
    "index": int,
    "relevance_score": float,
    "reason": "explanation of relevance"
  }
]
Do not wrap it in markdown code blocks or add any other text. Return raw JSON only."""

async def reranking_node(state: RAGState) -> Dict[str, Any]:
    """Node that scores and filters retrieved documents based on relevance to the query."""
    question = state.get("current_question", "")
    docs = state.get("retrieved_docs", [])
    api_key = state.get("api_key", "")
    
    agent_trace = state.get("agent_trace", [])
    trace_entry = {
        "agent": "Re-ranking Agent",
        "message": f"Starting re-ranking on {len(docs)} documents.",
        "timestamp": datetime.now().isoformat()
    }
    
    if not docs:
        trace_entry["message"] += " No documents to re-rank."
        return {
            "reranked_docs": [],
            "agent_trace": agent_trace + [trace_entry],
            "next_node": "generation"
        }
        
    if not api_key:
        # Fallback: keep all documents, limit to top 5, maintain original search score ordering
        sorted_docs = docs[:5]
        trace_entry["message"] += " No API key provided. Using default retrieval ordering (limited to top 5)."
        return {
            "reranked_docs": sorted_docs,
            "agent_trace": agent_trace + [trace_entry],
            "next_node": "generation"
        }
        
    try:
        # Format the documents for the LLM prompt
        formatted_docs = ""
        for idx, doc in enumerate(docs):
            source_info = f"Source: {doc['source']}"
            if doc.get('type') == 'document':
                source_info += f" (Page {doc.get('page', 1)})"
            else:
                source_info += f" (Web: {doc.get('title', 'Link')})"
                
            formatted_docs += f"--- Result [{idx}] ---\n{source_info}\nContent: {doc['content']}\n\n"
            
        user_prompt = f"User's Question: '{question}'\n\nSearch Results to Rank:\n{formatted_docs}"
        
        # Call Gemini LLM
        llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            google_api_key=api_key,
            temperature=0.0
        )
        
        response = await llm.ainvoke([
            ("system", SYSTEM_PROMPT),
            ("user", user_prompt)
        ])
        
        # Parse JSON output
        content_text = response.content.strip()
        if content_text.startswith("```json"):
            content_text = content_text[7:]
        if content_text.endswith("```"):
            content_text = content_text[:-3]
        content_text = content_text.strip()
        
        ranks = json.loads(content_text)
        
        # Map scores back to the original documents
        ranked_docs = []
        for item in ranks:
            idx = item.get("index")
            score = item.get("relevance_score", 0.0)
            reason = item.get("reason", "")
            
            if 0 <= idx < len(docs):
                doc_copy = docs[idx].copy()
                doc_copy["relevance_score"] = score
                doc_copy["relevance_reason"] = reason
                ranked_docs.append(doc_copy)
                
        # Sort documents by relevance score descending
        ranked_docs = sorted(ranked_docs, key=lambda x: x.get("relevance_score", 0.0), reverse=True)
        
        # Filter: Keep only those with relevance_score >= 3.0, and limit to top 5
        filtered_docs = [d for d in ranked_docs if d.get("relevance_score", 0.0) >= 3.0][:5]
        
        # If filtering emptied the list, keep at least the top 2 original documents to avoid empty context
        if not filtered_docs:
            filtered_docs = ranked_docs[:2]
            
        trace_entry["message"] += f" Re-ranked. Kept {len(filtered_docs)} relevant chunks out of {len(docs)}."
        
        return {
            "reranked_docs": filtered_docs,
            "agent_trace": agent_trace + [trace_entry],
            "next_node": "generation"
        }
        
    except Exception as e:
        logger.error(f"Re-ranking Agent error: {str(e)}")
        # Fallback to top 5 original docs
        fallback_docs = docs[:5]
        trace_entry["message"] += f" Gemini API error during ranking: {str(e)}. Fallback to default ordering."
        return {
            "reranked_docs": fallback_docs,
            "agent_trace": agent_trace + [trace_entry],
            "next_node": "generation"
        }
