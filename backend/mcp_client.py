import sys
import os
import json
import logging
from typing import Dict, Any, Optional
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

logger = logging.getLogger("mcp_client")
logging.basicConfig(level=logging.INFO)

# Get the path to the root directory
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

class MCPClientManager:
    """Manages connections to standalone MCP servers and executes tool calls."""
    
    def __init__(self):
        self.python_exe = sys.executable
        
    def _get_server_params(self, server_script: str) -> StdioServerParameters:
        """Helper to create server parameters using the current virtual environment's Python interpreter."""
        script_path = os.path.join(ROOT_DIR, "mcp_servers", server_script)
        
        # Pass the current system environment so dependencies (like numpy or google-generativeai) are resolved correctly
        env = os.environ.copy()
        # Set python path to root directory
        env["PYTHONPATH"] = ROOT_DIR + os.pathsep + env.get("PYTHONPATH", "")
        
        return StdioServerParameters(
            command=self.python_exe,
            args=[script_path],
            env=env
        )

    async def call_tool(self, server_script: str, tool_name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Connects to an MCP server, calls a tool, and returns the result."""
        params = self._get_server_params(server_script)
        
        try:
            async with stdio_client(params) as (read, write):
                async with ClientSession(read, write) as session:
                    # Initialize session
                    await session.initialize()
                    
                    # Execute tool call
                    result = await session.call_tool(tool_name, arguments)
                    
                    # Process result
                    # The result is typically a CallToolResult which contains a list of content blocks
                    if hasattr(result, 'content') and result.content:
                        # Extract text from content block
                        text_content = result.content[0].text
                        try:
                            # Try parsing as JSON if the server returned JSON
                            return json.loads(text_content)
                        except json.JSONDecodeError:
                            return {"status": "success", "content": text_content}
                    else:
                        return {"status": "error", "message": "No content returned from tool"}
                        
        except Exception as e:
            logger.error(f"Error calling tool {tool_name} on {server_script}: {str(e)}")
            return {"status": "error", "message": f"MCP communication failure: {str(e)}"}

    # Convenience wrappers for specific servers

    async def parse_document(self, file_path: str, chunk_size: int = 800, overlap: int = 150) -> Dict[str, Any]:
        """Calls Document Processing MCP server to parse and chunk a file."""
        return await self.call_tool(
            "doc_processing.py", 
            "parse_document", 
            {"file_path": file_path, "chunk_size": chunk_size, "overlap": overlap}
        )

    async def add_chunks_to_vector_db(self, chunks_json: str, api_key: str = "") -> Dict[str, Any]:
        """Calls Vector Database MCP server to index text chunks."""
        return await self.call_tool(
            "vector_db.py", 
            "add_chunks", 
            {"chunks_json": chunks_json, "api_key": api_key}
        )

    async def search_vector_db(self, query: str, top_k: int = 5, api_key: str = "", use_hybrid: bool = True) -> Dict[str, Any]:
        """Calls Vector Database MCP server to retrieve relevant document chunks."""
        return await self.call_tool(
            "vector_db.py", 
            "search_chunks", 
            {"query": query, "top_k": top_k, "api_key": api_key, "use_hybrid": use_hybrid}
        )

    async def clear_vector_db(self) -> Dict[str, Any]:
        """Calls Vector Database MCP server to delete all stored index chunks."""
        return await self.call_tool(
            "vector_db.py", 
            "clear_database", 
            {}
        )

    async def delete_document_from_vector_db(self, filename: str) -> Dict[str, Any]:
        """Calls Vector Database MCP server to delete chunks associated with a specific file."""
        return await self.call_tool(
            "vector_db.py", 
            "delete_document_chunks", 
            {"filename": filename}
        )

    async def search_web(self, query: str, max_results: int = 5) -> Dict[str, Any]:
        """Calls Web Search MCP server to run a live DuckDuckGo query."""
        return await self.call_tool(
            "web_search.py", 
            "search_web", 
            {"query": query, "max_results": max_results}
        )

# Global client manager instance
mcp_client = MCPClientManager()
