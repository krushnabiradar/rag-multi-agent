import json
from typing import List, Dict, Any
from mcp.server.fastmcp import FastMCP

# Try loading DuckDuckGo search library
try:
    from duckduckgo_search import DDGS
    HAS_DDG = True
except ImportError:
    HAS_DDG = False

mcp = FastMCP("Web Search Server")

@mcp.tool()
def search_web(query: str, max_results: int = 5) -> str:
    """Performs a web search using DuckDuckGo and returns the results as a JSON string.
    
    Args:
        query (str): The search query.
        max_results (int, optional): Maximum number of search results to return. Defaults to 5.
    """
    if not query:
        return json.dumps({"error": "Empty search query."})
        
    if not HAS_DDG:
        return json.dumps({"error": "duckduckgo-search is not installed in the environment."})
        
    try:
        results = []
        with DDGS() as ddgs:
            ddg_results = ddgs.text(query, max_results=max_results)
            for r in ddg_results:
                results.append({
                    "title": r.get("title", ""),
                    "url": r.get("href", ""),
                    "snippet": r.get("body", "")
                })
        return json.dumps({
            "status": "success",
            "query": query,
            "results": results
        })
    except Exception as e:
        return json.dumps({
            "status": "error",
            "message": f"Web search failed: {str(e)}",
            "results": []  # Return empty results list so retriever can handle it gracefully
        })

if __name__ == "__main__":
    mcp.run()
