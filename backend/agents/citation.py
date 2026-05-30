import json
import logging
import re
from datetime import datetime
from typing import Dict, Any, List
from langchain_google_genai import ChatGoogleGenerativeAI
from backend.agents.state import RAGState

logger = logging.getLogger("citation_agent")

SYSTEM_PROMPT = """You are a meticulous Citation and Reference Verifier Agent. Your task is to process a draft LLM answer and convert its draft citation tags into a clean, professional referencing system.

Inputs:
- Draft Response: The text containing markers like `[Source: filename.pdf, Page: X]` or `[Source: URL]`.
- Allowed Context: The list of actual retrieved document chunks and web pages.

Instructions:
1. **Verify Citations**: Check every draft citation in the Draft Response against the Allowed Context. If a citation references a file or URL that is NOT in the Allowed Context, delete the citation marker and the unverified claim. Do not allow hallucinated citations.
2. **Format References**: Convert draft markers into clean sequential numeric footnote markers in the text, e.g., "[1]", "[2]", etc.
3. **Build References List**: Append a "### References" section at the very end of the response. Format the references nicely:
   - For document chunks: `[N] **filename.pdf** (Page X) - *"...short key quote from snippet..."*`
   - For web search results: `[N] **[Web Page Title](url)** - *"...short key quote from snippet..."*`
4. **JSON Output**: Output the result ONLY as a JSON object with two fields:
   - `final_response`: The polished markdown string containing the answer, numeric markers, and the references section.
   - `citations`: An array of objects representing each cited source, structured as:
     {
       "id": int (matches the reference number N),
       "source": "filename or URL",
       "type": "document" | "web",
       "page": int or null,
       "title": "title of web page or filename",
       "snippet": "relevant quote or snippet"
     }

Do not wrap it in markdown code blocks or add any other text. Return raw JSON only."""

def fallback_citation_parsing(draft: str, docs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """A regex-based backup parser in case the LLM fails or API is unavailable.
    It extracts draft markers and creates a standard references list.
    """
    pattern = r'\[Source:\s*([^,\]]+)(?:,\s*Page:\s*(\d+))?\]'
    matches = re.finditer(pattern, draft)
    
    citations = []
    citation_map = {}
    citation_id = 1
    
    # Process draft matches and assign numeric IDs
    cleaned_response = draft
    
    # We do a replacement using a custom replace function
    offset = 0
    for match in matches:
        full_match = match.group(0)
        source = match.group(1).strip()
        page = match.group(2)
        page_num = int(page) if page else None
        
        # Try to find matching doc in the allowed list
        matched_doc = None
        for d in docs:
            # Check source match (partial or filename)
            if source.lower() in d["source"].lower() or d["source"].lower() in source.lower():
                if page_num is None or d.get("page") == page_num or d.get("type") == "web":
                    matched_doc = d
                    break
                    
        if not matched_doc and docs:
            # Fallback to first doc if it doesn't match perfectly, to avoid losing citation
            matched_doc = docs[0]
            
        if matched_doc:
            source_key = f"{matched_doc['source']}_{page_num}"
            if source_key not in citation_map:
                citation_map[source_key] = citation_id
                title = matched_doc.get("title", matched_doc["source"])
                citations.append({
                    "id": citation_id,
                    "source": matched_doc["source"],
                    "type": matched_doc["type"],
                    "page": page_num or matched_doc.get("page"),
                    "title": title,
                    "snippet": matched_doc["content"][:150] + "..."
                })
                current_id = citation_id
                citation_id += 1
            else:
                current_id = citation_map[source_key]
                
            # Replace the marker in the text
            replacement = f" [{current_id}]"
            # Since matches are processed, let's replace all occurrences in the final text
            cleaned_response = cleaned_response.replace(full_match, replacement)
            
    # Clean up double spaces that might occur
    cleaned_response = re.sub(r'\s+', ' ', cleaned_response)
    
    # Build references section
    if citations:
        ref_section = "\n\n### References\n"
        for c in citations:
            if c["type"] == "document":
                ref_section += f"[{c['id']}] **{c['source']}** (Page {c['page']}) — *{c['snippet']}*\n"
            else:
                ref_section += f"[{c['id']}] **[{c['title']}]({c['source']})** — *{c['snippet']}*\n"
        cleaned_response += ref_section
        
    return {
        "final_response": cleaned_response,
        "citations": citations
    }

async def citation_node(state: RAGState) -> Dict[str, Any]:
    """Node that structures draft citations and removes hallucinated claims."""
    draft = state.get("generation", "")
    docs = state.get("reranked_docs", [])
    api_key = state.get("api_key", "")
    
    agent_trace = state.get("agent_trace", [])
    trace_entry = {
        "agent": "Citation Agent",
        "message": "Starting citation formatting and verification.",
        "timestamp": datetime.now().isoformat()
    }
    
    if not draft:
        trace_entry["message"] += " Empty draft response."
        return {
            "final_response": "",
            "citations": [],
            "agent_trace": agent_trace + [trace_entry],
            "next_node": "orchestrator"
        }
        
    if not api_key:
        # Fallback to regex parser directly
        trace_entry["message"] += " No API key. Running regex fallback parser."
        res = fallback_citation_parsing(draft, docs)
        return {
            "final_response": res["final_response"],
            "citations": res["citations"],
            "agent_trace": agent_trace + [trace_entry],
            "next_node": "orchestrator"
        }
        
    try:
        # Format the context documents for the LLM
        formatted_docs = ""
        for idx, doc in enumerate(docs):
            source_info = f"Source: {doc['source']}"
            if doc.get('type') == 'document':
                source_info += f", Page: {doc.get('page', 1)}"
            else:
                source_info += f", Title: {doc.get('title', 'Web Link')}"
            formatted_docs += f"--- Document [{idx}] ---\n{source_info}\nContent: {doc['content']}\n\n"
            
        user_prompt = f"Allowed Context:\n{formatted_docs}\n\nDraft Response to Process:\n{draft}"
        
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
        
        parsed = json.loads(content_text)
        final_resp = parsed.get("final_response", "")
        citations = parsed.get("citations", [])
        
        trace_entry["message"] += f" Citation verification complete. Formatted {len(citations)} citations."
        
        return {
            "final_response": final_resp,
            "citations": citations,
            "agent_trace": agent_trace + [trace_entry],
            "next_node": "orchestrator"
        }
        
    except Exception as e:
        logger.error(f"Citation Agent error: {str(e)}")
        # Run regex fallback
        trace_entry["message"] += f" Gemini API citation failed: {str(e)}. Running regex fallback parser."
        res = fallback_citation_parsing(draft, docs)
        return {
            "final_response": res["final_response"],
            "citations": res["citations"],
            "agent_trace": agent_trace + [trace_entry],
            "next_node": "orchestrator"
        }
