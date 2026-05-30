import json
import logging
from datetime import datetime
from typing import Dict, Any
from langchain_google_genai import ChatGoogleGenerativeAI
from backend.agents.state import RAGState

logger = logging.getLogger("query_analysis_agent")

SYSTEM_PROMPT = """You are an advanced Query Analysis Agent. Your job is to analyze the user's input, take into account the conversation history, and determine the search intent.

Perform the following tasks:
1. **Re-write Query**: If the user's query is a follow-up or references previous messages, re-write it as a clear, standalone, self-contained question. If it's already standalone, keep it as is.
2. **Determine Intent**: Classify the intent into one of the following:
   - "document_search": The user is asking about the uploaded documents/knowledge base.
   - "web_search": The user is asking about recent news, current events, or general info not in the documents.
   - "hybrid": The user's query could benefit from both local document knowledge and live web search.
   - "conversation": The query is simple greeting, chit-chat, or feedback (e.g. "hello", "thanks", "wow") and does NOT require any database search or web search.
3. **Extract Search Queries**: Create optimized search queries for:
   - Vector database retrieval (focus on key nouns/concepts).
   - Web search engines (focus on search keywords, excluding filler words).

Return your response ONLY as a valid JSON object matching this schema:
{
  "current_question": "the standalone re-written question",
  "intent": "document_search" | "web_search" | "hybrid" | "conversation",
  "search_query": "optimized keyword string for local docs, or empty",
  "web_query": "optimized keyword string for web, or empty",
  "explanation": "brief description of why you chose this intent"
}
Do not wrap it in markdown code blocks or add any other text. Return raw JSON only."""

async def query_analysis_node(state: RAGState) -> Dict[str, Any]:
    """Node that analyzes the user's query and history."""
    query = state.get("query", "")
    history = state.get("chat_history", [])
    api_key = state.get("api_key", "")
    
    agent_trace = state.get("agent_trace", [])
    trace_entry = {
        "agent": "Query Analysis Agent",
        "message": f"Analyzing query: '{query}'",
        "timestamp": datetime.now().isoformat()
    }
    
    # Check if API Key is configured
    if not api_key:
        # Fallback to standard local RAG flow if no api_key
        fallback_analysis = {
            "current_question": query,
            "intent": "document_search",
            "search_query": query,
            "web_query": "",
            "explanation": "No Gemini API key provided. Falling back to local document search by default."
        }
        trace_entry["message"] = "No API key provided. Using rule-based fallback (local document search)."
        return {
            "current_question": query,
            "query_analysis": fallback_analysis,
            "agent_trace": agent_trace + [trace_entry],
            "next_node": "retrieval"
        }
        
    try:
        # Construct chat message history string for the model
        history_str = ""
        for turn in history[-5:]: # Look at last 5 messages for context
            role = turn.get("role", "user")
            content = turn.get("content", "")
            history_str += f"{role.upper()}: {content}\n"
            
        user_prompt = f"Conversation History:\n{history_str or 'None'}\n\nUser's Query: '{query}'"
        
        # Initialize Gemini LLM
        # We specify the api_key parameter directly to support dynamic keys
        llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            google_api_key=api_key,
            temperature=0.0
        )
        
        # Invoke LLM
        response = await llm.ainvoke([
            ("system", SYSTEM_PROMPT),
            ("user", user_prompt)
        ])
        
        # Parse JSON output
        content_text = response.content.strip()
        
        # Strip markdown json code block wrapper if present
        if content_text.startswith("```json"):
            content_text = content_text[7:]
        if content_text.endswith("```"):
            content_text = content_text[:-3]
        content_text = content_text.strip()
        
        analysis = json.loads(content_text)
        current_question = analysis.get("current_question", query)
        intent = analysis.get("intent", "document_search")
        
        trace_entry["message"] = f"Query parsed. Intent: '{intent}'. Standalone question: '{current_question}'"
        
        # Route to retrieval (or generation if conversation)
        next_node = "retrieval"
        if intent == "conversation":
            next_node = "generation"
            
        return {
            "current_question": current_question,
            "query_analysis": analysis,
            "agent_trace": agent_trace + [trace_entry],
            "next_node": next_node
        }
        
    except Exception as e:
        logger.error(f"Query Analysis Agent error: {str(e)}")
        # Fallback in case of API failure
        fallback_analysis = {
            "current_question": query,
            "intent": "document_search",
            "search_query": query,
            "web_query": "",
            "explanation": f"Gemini LLM analysis failed: {str(e)}. Falling back to default document search."
        }
        trace_entry["message"] = f"Gemini API error: {str(e)}. Falling back to default document search."
        return {
            "current_question": query,
            "query_analysis": fallback_analysis,
            "agent_trace": agent_trace + [trace_entry],
            "next_node": "retrieval"
        }
