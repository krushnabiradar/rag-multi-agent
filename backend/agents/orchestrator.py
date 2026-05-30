import logging
from datetime import datetime
from typing import Dict, Any
from backend.agents.state import RAGState

logger = logging.getLogger("orchestrator_agent")

async def orchestrator_start_node(state: RAGState) -> Dict[str, Any]:
    """Starting Orchestrator node. Initializes trace and sets the next routing node."""
    query = state.get("query", "")
    agent_trace = state.get("agent_trace", []) or []
    
    trace_entry = {
        "agent": "Orchestrator Agent",
        "message": f"Received user query: '{query}'. Initiating multi-agent RAG workflow.",
        "timestamp": datetime.now().isoformat()
    }
    
    return {
        "agent_trace": agent_trace + [trace_entry],
        "next_node": "query_analysis"
    }

async def orchestrator_end_node(state: RAGState) -> Dict[str, Any]:
    """Ending Orchestrator node. Logs final completion trace and returns final output."""
    agent_trace = state.get("agent_trace", []) or []
    citations = state.get("citations", []) or []
    
    trace_entry = {
        "agent": "Orchestrator Agent",
        "message": f"Multi-agent workflow complete. Synthesized answer generated with {len(citations)} verified references.",
        "timestamp": datetime.now().isoformat()
    }
    
    return {
        "agent_trace": agent_trace + [trace_entry],
        "next_node": "end"
    }
