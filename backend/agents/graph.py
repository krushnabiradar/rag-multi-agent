import logging
from langgraph.graph import StateGraph, END
from backend.agents.state import RAGState
from backend.agents.orchestrator import orchestrator_start_node, orchestrator_end_node
from backend.agents.query_analysis import query_analysis_node
from backend.agents.retrieval import retrieval_node
from backend.agents.reranking import reranking_node
from backend.agents.generation import generation_node
from backend.agents.citation import citation_node

logger = logging.getLogger("agent_graph")

# Initialize graph workflow
workflow = StateGraph(RAGState)

# Register nodes
workflow.add_node("start", orchestrator_start_node)
workflow.add_node("query_analysis", query_analysis_node)
workflow.add_node("retrieval", retrieval_node)
workflow.add_node("reranking", reranking_node)
workflow.add_node("generation", generation_node)
workflow.add_node("citation", citation_node)
workflow.add_node("end", orchestrator_end_node)

# Set Entry Point
workflow.set_entry_point("start")

# Define Transitions
workflow.add_edge("start", "query_analysis")

# Query Analysis conditional routing: conversational queries skip retrieval/reranking
def route_query_analysis(state: RAGState) -> str:
    return state.get("next_node", "retrieval")

workflow.add_conditional_edges(
    "query_analysis",
    route_query_analysis,
    {
        "retrieval": "retrieval",
        "generation": "generation"
    }
)

workflow.add_edge("retrieval", "reranking")
workflow.add_edge("reranking", "generation")
workflow.add_edge("generation", "citation")
workflow.add_edge("citation", "end")
workflow.add_edge("end", END)

# Compile the runnable graph
agent_graph = workflow.compile()
