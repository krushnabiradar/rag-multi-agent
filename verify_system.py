import os
import asyncio
import json
from dotenv import load_dotenv

# Load .env variables
load_dotenv()

# Import backend modules
from backend.mcp_client import mcp_client
from backend.agents.graph import agent_graph
from backend import database

async def main():
    print("=== Testing MCP Client & Servers ===")
    
    # 1. Test Web Search MCP
    print("\n1. Testing Web Search MCP Server...")
    try:
        web_res = await mcp_client.search_web("latest news on Mars exploration", max_results=2)
        print("Web Search Result:")
        print(json.dumps(web_res, indent=2)[:300] + "...\n")
    except Exception as e:
        print(f"Web Search Failed: {e}")
        
    # 2. Test Document Processing MCP
    print("\n2. Testing Document Processing MCP Server...")
    sample_doc = "data/sample_documents/solar_system.txt"
    try:
        parsed_res = await mcp_client.parse_document(sample_doc)
        print(f"Doc Processing Success: {parsed_res.get('status')}")
        print(f"Chunks Count: {parsed_res.get('chunks_count')}")
        chunks = parsed_res.get("chunks", [])
        if chunks:
            print("First Chunk Content Preview:")
            print(json.dumps(chunks[0], indent=2)[:300] + "...\n")
    except Exception as e:
        print(f"Doc Processing Failed: {e}")
        return

    # 3. Test Vector DB MCP
    print("\n3. Testing Vector DB MCP Server...")
    try:
        # Clear DB first
        clear_res = await mcp_client.clear_vector_db()
        print(f"Clear DB: {clear_res}")
        
        # Add chunks
        api_key = os.environ.get("GEMINI_API_KEY", "")
        add_res = await mcp_client.add_chunks_to_vector_db(json.dumps(chunks), api_key=api_key)
        print(f"Add Chunks Result: {add_res}")
        
        # Search chunks
        search_res = await mcp_client.search_vector_db("Mercury", top_k=2, api_key=api_key)
        print("Vector DB Search Result:")
        print(json.dumps(search_res, indent=2)[:500] + "...\n")
    except Exception as e:
        print(f"Vector DB Failed: {e}")
        return

    # 4. Test LangGraph Agent Workflow
    print("\n4. Testing LangGraph Stateful Workflow...")
    query = "Compare Mercury and Venus based on their temperatures and moons."
    initial_state = {
        "query": query,
        "chat_history": [],
        "api_key": api_key,
        "agent_trace": [],
        "current_question": query,
        "query_analysis": {},
        "retrieved_docs": [],
        "reranked_docs": [],
        "generation": "",
        "citations": [],
        "final_response": "",
        "next_node": "start"
    }
    
    try:
        print(f"Sending query to graph: '{query}'")
        final_state = await agent_graph.ainvoke(initial_state)
        
        print("\nAgent Execution Traces:")
        for trace in final_state.get("agent_trace", []):
            print(f"[{trace['agent']}] {trace['message']}")
            
        print("\n=== Final Agent Response ===")
        print(final_state.get("final_response"))
        
        print("\n=== Citations ===")
        print(json.dumps(final_state.get("citations"), indent=2))
        
    except Exception as e:
        print(f"LangGraph Workflow Failed: {e}")

if __name__ == "__main__":
    asyncio.run(main())
