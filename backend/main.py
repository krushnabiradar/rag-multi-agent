import os
import json
import logging
import shutil
from typing import Optional, List
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, BackgroundTasks, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

# Import local helpers
from backend import config, database
from backend.mcp_client import mcp_client
from backend.agents.graph import agent_graph

logger = logging.getLogger("backend_main")
logging.basicConfig(level=logging.INFO)

app = FastAPI(title="Advanced Document Q&A RAG System API")

# Configure CORS so our frontend can access it
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Pydantic Schemas ---
class SettingsSchema(BaseModel):
    api_key: str
    model_name: Optional[str] = "gemini-2.5-flash"

class ChatRequestSchema(BaseModel):
    conversation_id: str
    message: str

# --- Settings Endpoints ---
@app.get("/api/settings")
async def get_settings():
    return {
        "api_key": config.get_gemini_api_key(),
        "model_name": config.get_model_name(),
        "has_api_key": bool(config.get_gemini_api_key())
    }

@app.post("/api/settings")
async def update_settings(settings: SettingsSchema):
    config.set_gemini_api_key(settings.api_key)
    if settings.model_name:
        config.set_model_name(settings.model_name)
    return {"status": "success", "message": "Settings updated successfully."}

# --- Document Processing Background Task ---
async def process_document_task(did: str, file_path: str, filename: str):
    try:
        # 1. Parse and chunk document using Document Processing MCP
        logger.info(f"Background processing started for {filename}")
        parsed_res = await mcp_client.parse_document(file_path=file_path)
        
        if parsed_res.get("status") != "success":
            err = parsed_res.get("error", "Unknown document processing error")
            database.update_document_status(did, "error", error_message=err)
            logger.error(f"Error parsing document {filename}: {err}")
            return
            
        chunks = parsed_res.get("chunks", [])
        chunks_count = len(chunks)
        
        # 2. Add chunks to Vector Database MCP
        # Send raw chunks as a JSON string to Vector DB
        chunks_json = json.dumps(chunks)
        api_key = config.get_gemini_api_key()
        
        add_res = await mcp_client.add_chunks_to_vector_db(chunks_json=chunks_json, api_key=api_key)
        
        if add_res.get("status") != "success":
            err = add_res.get("message", "Unknown vector database indexing error")
            database.update_document_status(did, "error", error_message=err)
            logger.error(f"Error indexing document {filename}: {err}")
            return
            
        # 3. Update database status to completed
        database.update_document_status(did, "completed", chunks_count=chunks_count)
        logger.info(f"Background processing complete for {filename}. Indexed {chunks_count} chunks.")
        
    except Exception as e:
        logger.exception(f"Unhandled exception during document processing of {filename}")
        database.update_document_status(did, "error", error_message=str(e))

# --- Document Management Endpoints ---
@app.get("/api/documents")
async def get_documents():
    return database.get_documents()

@app.post("/api/upload")
async def upload_document(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    # Validate file extension
    filename = file.filename
    ext = os.path.splitext(filename)[1].lower()
    if ext not in [".txt", ".md", ".pdf"]:
        raise HTTPException(status_code=400, detail="Unsupported file format. Use .txt, .md, or .pdf")
        
    # Save the file locally
    uploads_dir = config.get_uploads_dir()
    os.makedirs(uploads_dir, exist_ok=True)
    local_file_path = os.path.join(uploads_dir, filename)
    
    try:
        with open(local_file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to save file: {str(e)}")
        
    # Get file size
    file_size = os.path.getsize(local_file_path)
    
    # Save to SQLite as processing
    did = database.add_document(filename, local_file_path, file_size)
    
    # Run parsing and vector database indexing in background task
    background_tasks.add_task(process_document_task, did, local_file_path, filename)
    
    return {
        "status": "success",
        "document_id": did,
        "message": f"File '{filename}' uploaded successfully. Processing in background."
    }

@app.delete("/api/documents/clear")
async def clear_all_documents():
    docs = database.get_documents()
    deleted_count = 0
    for doc in docs:
        file_path = database.delete_document(doc["id"])
        if file_path:
            filename = os.path.basename(file_path)
            if os.path.exists(file_path):
                try:
                    os.remove(file_path)
                except Exception:
                    pass
            try:
                await mcp_client.delete_document_from_vector_db(filename)
            except Exception:
                pass
            deleted_count += 1
            
    try:
        await mcp_client.clear_vector_db()
    except Exception as e:
        logger.error(f"Error clearing vector store database: {e}")
        
    return {"status": "success", "message": f"Cleared {deleted_count} documents and reset the vector store."}

@app.delete("/api/documents/{did}")
async def delete_document(did: str):
    # Remove from DB and get file path
    file_path = database.delete_document(did)
    if not file_path:
        raise HTTPException(status_code=404, detail="Document not found.")
        
    # Remove local file
    filename = os.path.basename(file_path)
    if os.path.exists(file_path):
        try:
            os.remove(file_path)
        except Exception:
            pass # Keep going if file deletion fails
            
    # Delete chunks from Vector DB MCP
    try:
        await mcp_client.delete_document_from_vector_db(filename)
    except Exception as e:
        logger.error(f"Error removing chunks for {filename} from vector store: {e}")
        
    return {"status": "success", "message": f"Document '{filename}' deleted successfully."}

# --- Conversation Endpoints ---
@app.get("/api/conversations")
async def list_conversations():
    return database.get_conversations()

@app.post("/api/conversations")
async def start_conversation(body: dict = None):
    title = (body or {}).get("title", "New Chat")
    cid = database.create_conversation(title)
    return {"conversation_id": cid, "title": title}

@app.get("/api/conversations/{cid}/messages")
async def get_conversation_messages(cid: str):
    return database.get_messages(cid)

@app.delete("/api/conversations/{cid}")
async def remove_conversation(cid: str):
    success = database.delete_conversation(cid)
    if not success:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return {"status": "success", "message": "Conversation deleted."}

# --- Multi-Agent Chat Endpoint (Streaming SSE) ---
@app.post("/api/chat")
async def chat_interaction(request: ChatRequestSchema):
    cid = request.conversation_id
    user_query = request.message
    
    # Verify conversation exists
    # If not, create it
    conversations = database.get_conversations()
    if not any(c["id"] == cid for c in conversations):
        # Create conversation with custom ID
        conn = database.get_db_connection()
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO conversations (id, title, created_at) VALUES (?, ?, ?)",
            (cid, "Chat Thread", database.datetime.now().isoformat())
        )
        conn.commit()
        conn.close()
        
    # Add user message to DB
    database.add_message(cid, "user", user_query)
    
    # Retrieve chat history for LangGraph context
    history_messages = database.get_messages(cid)
    # Convert DB messages to basic context dictionary format (excluding current user query)
    chat_history_list = []
    for msg in history_messages[:-1]: # exclude the latest user query
        chat_history_list.append({
            "role": msg["role"],
            "content": msg["content"]
        })
        
    api_key = config.get_gemini_api_key()
    
    # Define async generator for streaming
    async def chat_stream_generator():
        # Define initial state for LangGraph
        initial_state = {
            "query": user_query,
            "chat_history": chat_history_list,
            "api_key": api_key,
            "agent_trace": [],
            "current_question": user_query,
            "query_analysis": {},
            "retrieved_docs": [],
            "reranked_docs": [],
            "generation": "",
            "citations": [],
            "final_response": "",
            "next_node": "start"
        }
        
        final_response = ""
        citations = []
        agent_trace = []
        
        try:
            # Execute LangGraph stream
            async for output in agent_graph.astream(initial_state):
                # output is a dictionary keyed by node name, e.g. {"query_analysis": {...}}
                for node_name, state_update in output.items():
                    # Update local trackers
                    if "agent_trace" in state_update:
                        agent_trace = state_update["agent_trace"]
                        
                    # Extract the latest log message
                    latest_msg = ""
                    if agent_trace:
                        latest_msg = agent_trace[-1]["message"]
                        
                    # Send step progress event to the client
                    yield f"data: {json.dumps({'type': 'step', 'node': node_name, 'message': latest_msg, 'trace': agent_trace})}\n\n"
                    
                    # Store final properties when they appear
                    if "final_response" in state_update and state_update["final_response"]:
                        final_response = state_update["final_response"]
                    if "citations" in state_update and state_update["citations"]:
                        citations = state_update["citations"]
                        
            # If for some reason final_response was not set in updates, fall back
            if not final_response and agent_trace:
                # Retrieve full state at the end
                final_state = await agent_graph.aget_state(config=None) # type: ignore
                # Note: config is needed or we can retrieve it from the final node outputs
                
            # If no response was synthesized (e.g. key missing fallback occurred inside nodes)
            if not final_response:
                # Check the last state values
                # We can fallback to using whatever was stored in generation or default text
                pass
                
            # Save Assistant Response to database
            # If final response is empty, use default message
            if not final_response:
                final_response = "No response generated. Please make sure your Gemini API Key is configured."
                
            database.add_message(cid, "assistant", final_response, agent_trace=agent_trace)
            
            # Send final response event to the client
            yield f"data: {json.dumps({'type': 'final', 'response': final_response, 'citations': citations, 'trace': agent_trace})}\n\n"
            
        except Exception as e:
            logger.exception("Error in LangGraph flow execution")
            err_trace = agent_trace + [{
                "agent": "System",
                "message": f"Graph execution failed: {str(e)}",
                "timestamp": database.datetime.now().isoformat()
            }]
            database.add_message(cid, "assistant", f"An error occurred: {str(e)}", agent_trace=err_trace)
            yield f"data: {json.dumps({'type': 'error', 'message': str(e), 'trace': err_trace})}\n\n"
            
    return StreamingResponse(chat_stream_generator(), media_type="text/event-stream")

from fastapi.staticfiles import StaticFiles

# Serve frontend single-page app
if os.path.exists("frontend"):
    app.mount("/", StaticFiles(directory="frontend", html=True), name="frontend")
