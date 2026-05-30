import logging
from datetime import datetime
from typing import Dict, Any
from langchain_google_genai import ChatGoogleGenerativeAI
from backend.agents.state import RAGState

logger = logging.getLogger("generation_agent")

SYSTEM_PROMPT = """You are a highly analytical Generation Agent. Your job is to draft a comprehensive, structured, and factually accurate answer to the user's question based ONLY on the provided context (retrieved document chunks and web search results) and conversation history.

Guidelines:
1. **Factuality**: Do not assume, extrapolate, or hallucinate. Base every assertion strictly on the provided context. If the context does not contain enough information to answer the question, state that clearly.
2. **Draft Citations**: Whenever you state a fact from a source, you MUST append a draft citation marker in the format:
   - For documents: `[Source: <filename>, Page: <page_number>]`
   - For web search results: `[Source: <url>]`
   Example: "The system runs on a multi-agent workflow using LangGraph [Source: report.pdf, Page: 4]."
3. **Structure**: Use clear headings, bullet points, or lists to make the answer easy to read.
4. **Tone**: Objective, academic, and direct. Avoid conversational fluff.
5. **No Key Fallback**: If no documents or web search results are available, but the intent was conversational, answer the query politely based on general knowledge, without adding citation markers."""

async def generation_node(state: RAGState) -> Dict[str, Any]:
    """Node that generates a draft answer with draft citations based on the re-ranked context."""
    question = state.get("current_question", "")
    docs = state.get("reranked_docs", [])
    history = state.get("chat_history", [])
    api_key = state.get("api_key", "")
    analysis = state.get("query_analysis", {}) or {}
    intent = analysis.get("intent", "document_search")
    
    agent_trace = state.get("agent_trace", [])
    trace_entry = {
        "agent": "Generation Agent",
        "message": "Generating draft response...",
        "timestamp": datetime.now().isoformat()
    }
    
    if not api_key:
        # Fallback: without Gemini, we write a simple static response summarizing retrieved docs
        trace_entry["message"] = "No API key available for LLM. Providing text summary of retrieved documents."
        if docs:
            summary = "### Source Documents Summary (No API Key)\n\n"
            for idx, doc in enumerate(docs):
                source = doc["source"]
                if doc["type"] == "document":
                    summary += f"**{source} (Page {doc['page']})**:\n> {doc['content'][:250]}...\n\n"
                else:
                    summary += f"**{doc.get('title', 'Web Page')} ({source})**:\n> {doc['content'][:250]}...\n\n"
            summary += "\n*Note: Please configure your Gemini API Key in Settings to get high-quality synthesized answers.*"
            return {
                "generation": summary,
                "agent_trace": agent_trace + [trace_entry],
                "next_node": "citation"
            }
        else:
            return {
                "generation": "No documents found and no API key configured. Please configure your Gemini API key and upload documents.",
                "agent_trace": agent_trace + [trace_entry],
                "next_node": "citation"
            }
            
    try:
        # Construct history string
        history_str = ""
        for turn in history[-5:]:
            role = turn.get("role", "user")
            content = turn.get("content", "")
            history_str += f"{role.upper()}: {content}\n"
            
        # Format the context documents for the LLM
        formatted_context = ""
        if docs:
            for idx, doc in enumerate(docs):
                source_info = f"Source: {doc['source']}"
                if doc.get('type') == 'document':
                    source_info += f", Page: {doc.get('page', 1)}"
                else:
                    source_info += f", Web Title: {doc.get('title', 'Web Link')}"
                    
                formatted_context += f"--- Context [{idx}] ---\n{source_info}\nContent: {doc['content']}\n\n"
        else:
            formatted_context = "No relevant document chunks or web search results were found for this query."
            
        user_prompt = f"Conversation History:\n{history_str or 'None'}\n\nContext:\n{formatted_context}\n\nQuestion: '{question}'"
        
        # Call Gemini LLM
        llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            google_api_key=api_key,
            temperature=0.2
        )
        
        response = await llm.ainvoke([
            ("system", SYSTEM_PROMPT),
            ("user", user_prompt)
        ])
        
        draft = response.content.strip()
        trace_entry["message"] = "Generated draft answer. Sending to Citation Agent for polishing."
        
        return {
            "generation": draft,
            "agent_trace": agent_trace + [trace_entry],
            "next_node": "citation"
        }
        
    except Exception as e:
        logger.error(f"Generation Agent error: {str(e)}")
        # Fallback summary on API error
        error_msg = f"Failed to generate response using Gemini LLM due to an error: {str(e)}.\n\n"
        if docs:
            error_msg += "Here is the raw retrieved content instead:\n\n"
            for d in docs:
                error_msg += f"- **{d['source']}**: {d['content'][:200]}...\n"
        return {
            "generation": error_msg,
            "agent_trace": agent_trace + [trace_entry],
            "next_node": "citation"
        }
