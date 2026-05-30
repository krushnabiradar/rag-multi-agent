import os
import sqlite3
import uuid
import json
from datetime import datetime
from typing import List, Dict, Any, Optional

DB_DIR = "data"
DB_PATH = os.path.join(DB_DIR, "app_data.db")

os.makedirs(DB_DIR, exist_ok=True)

def get_db_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_db_connection()
    cursor = conn.cursor()
    
    # Conversations table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS conversations (
            id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
    """)
    
    # Messages table (includes agent_trace for agent logs)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS messages (
            id TEXT PRIMARY KEY,
            conversation_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            agent_trace TEXT,
            timestamp TEXT NOT NULL,
            FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
        )
    """)
    
    # Documents table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS documents (
            id TEXT PRIMARY KEY,
            filename TEXT NOT NULL,
            file_path TEXT NOT NULL,
            file_size INTEGER NOT NULL,
            upload_time TEXT NOT NULL,
            chunks_count INTEGER DEFAULT 0,
            status TEXT NOT NULL,
            error_message TEXT
        )
    """)
    
    conn.commit()
    conn.close()

# Initialize Database
init_db()

# --- Conversation APIs ---

def create_conversation(title: str = "New Chat") -> str:
    cid = str(uuid.uuid4())
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO conversations (id, title, created_at) VALUES (?, ?, ?)",
        (cid, title, datetime.now().isoformat())
    )
    conn.commit()
    conn.close()
    return cid

def get_conversations() -> List[Dict[str, Any]]:
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM conversations ORDER BY created_at DESC")
    rows = cursor.fetchall()
    conn.close()
    return [dict(r) for r in rows]

def delete_conversation(cid: str) -> bool:
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM conversations WHERE id = ?", (cid,))
    conn.commit()
    rows_affected = cursor.rowcount
    conn.close()
    return rows_affected > 0

def add_message(cid: str, role: str, content: str, agent_trace: Optional[Dict[str, Any]] = None) -> str:
    mid = str(uuid.uuid4())
    conn = get_db_connection()
    cursor = conn.cursor()
    
    # Update conversation title if this is the first user message
    if role == "user":
        cursor.execute("SELECT COUNT(*) as count FROM messages WHERE conversation_id = ?", (cid,))
        count = cursor.fetchone()["count"]
        if count == 0:
            # Set title to first 30 chars of query
            title = content[:30] + "..." if len(content) > 30 else content
            cursor.execute("UPDATE conversations SET title = ? WHERE id = ?", (title, cid))
            
    trace_str = json.dumps(agent_trace) if agent_trace else None
    cursor.execute("""
        INSERT INTO messages (id, conversation_id, role, content, agent_trace, timestamp)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (mid, cid, role, content, trace_str, datetime.now().isoformat()))
    conn.commit()
    conn.close()
    return mid

def get_messages(cid: str) -> List[Dict[str, Any]]:
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM messages WHERE conversation_id = ? ORDER BY timestamp ASC", (cid,))
    rows = cursor.fetchall()
    conn.close()
    
    messages = []
    for r in rows:
        m = dict(r)
        if m["agent_trace"]:
            m["agent_trace"] = json.loads(m["agent_trace"])
        messages.append(m)
    return messages

# --- Document APIs ---

def add_document(filename: str, file_path: str, file_size: int) -> str:
    did = str(uuid.uuid4())
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO documents (id, filename, file_path, file_size, upload_time, status)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (did, filename, file_path, file_size, datetime.now().isoformat(), "processing"))
    conn.commit()
    conn.close()
    return did

def update_document_status(did: str, status: str, chunks_count: int = 0, error_message: str = None):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("""
        UPDATE documents 
        SET status = ?, chunks_count = ?, error_message = ? 
        WHERE id = ?
    """, (status, chunks_count, error_message, did))
    conn.commit()
    conn.close()

def get_documents() -> List[Dict[str, Any]]:
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM documents ORDER BY upload_time DESC")
    rows = cursor.fetchall()
    conn.close()
    return [dict(r) for r in rows]

def get_document_by_id(did: str) -> Optional[Dict[str, Any]]:
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM documents WHERE id = ?", (did,))
    row = cursor.fetchone()
    conn.close()
    return dict(row) if row else None

def get_document_by_filename(filename: str) -> Optional[Dict[str, Any]]:
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM documents WHERE filename = ?", (filename,))
    row = cursor.fetchone()
    conn.close()
    return dict(row) if row else None

def delete_document(did: str) -> Optional[str]:
    """Deletes the document entry from DB and returns the filepath so it can be deleted from disk."""
    doc = get_document_by_id(did)
    if not doc:
        return None
        
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM documents WHERE id = ?", (did,))
    conn.commit()
    conn.close()
    return doc["file_path"]
