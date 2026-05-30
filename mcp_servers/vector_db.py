import os
import json
import sqlite3
import numpy as np
import math
from datetime import datetime
from typing import List, Dict, Any, Tuple
from mcp.server.fastmcp import FastMCP

# Try loading google-generativeai for embeddings
try:
    import google.generativeai as genai
    HAS_GENAI = True
except ImportError:
    HAS_GENAI = False

mcp = FastMCP("Vector Database Server")

DB_DIR = "data"
DB_PATH = os.path.join(DB_DIR, "vector_store.db")

# Initialize database directory
os.makedirs(DB_DIR, exist_ok=True)

def get_db_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_db_connection()
    cursor = conn.cursor()
    # Create chunks table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS chunks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            content TEXT NOT NULL,
            source TEXT NOT NULL,
            page_number INTEGER,
            chunk_index INTEGER,
            timestamp TEXT
        )
    """)
    # Create embeddings table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS embeddings (
            chunk_id INTEGER PRIMARY KEY,
            embedding BLOB NOT NULL,
            FOREIGN KEY (chunk_id) REFERENCES chunks(id) ON DELETE CASCADE
        )
    """)
    conn.commit()
    conn.close()

# Initialize DB on import
init_db()

# --- TF-IDF Sparse Search Implementation ---
def tokenize(text: str) -> List[str]:
    """Basic tokenizer."""
    return re_tokenize(text.lower())

def re_tokenize(text: str) -> List[str]:
    # Match words of length 2 or more
    return re.findall(r'\b\w{2,}\b', text)

import re

class SimpleBM25:
    """A lightweight BM25 implementation for sparse keyword search."""
    def __init__(self, corpus: List[Dict[str, Any]], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.corpus = corpus
        self.doc_len = []
        self.avg_doc_len = 0.0
        self.doc_freqs = {}
        self.idf = {}
        self.doc_word_counts = []
        self.build_index()

    def build_index(self):
        if not self.corpus:
            return
            
        num_docs = len(self.corpus)
        total_len = 0
        
        for doc in self.corpus:
            words = tokenize(doc['content'])
            self.doc_len.append(len(words))
            total_len += len(words)
            
            # Word counts for this doc
            word_counts = {}
            for w in words:
                word_counts[w] = word_counts.get(w, 0) + 1
            self.doc_word_counts.append(word_counts)
            
            # Document frequency
            for w in set(words):
                self.doc_freqs[w] = self.doc_freqs.get(w, 0) + 1
                
        self.avg_doc_len = total_len / num_docs if num_docs > 0 else 0
        
        # Calculate IDF
        for word, freq in self.doc_freqs.items():
            # BM25 IDF formula
            self.idf[word] = math.log((num_docs - freq + 0.5) / (freq + 0.5) + 1.0)

    def score(self, query: str) -> List[Tuple[int, float]]:
        query_words = tokenize(query)
        scores = []
        
        for idx in range(len(self.corpus)):
            score = 0.0
            word_counts = self.doc_word_counts[idx]
            d_len = self.doc_len[idx]
            
            for word in query_words:
                if word not in self.idf:
                    continue
                tf = word_counts.get(word, 0)
                # BM25 TF shaping
                numerator = tf * (self.k1 + 1)
                denominator = tf + self.k1 * (1 - self.b + self.b * (d_len / self.avg_doc_len))
                score += self.idf[word] * (numerator / denominator)
                
            scores.append((idx, score))
            
        return scores

# --- Dense Embeddings Utility ---
def get_embedding(text: str, api_key: str) -> List[float]:
    """Calls Gemini API to generate an embedding."""
    if not HAS_GENAI:
        raise ImportError("google-generativeai is not installed")
    
    genai.configure(api_key=api_key)
    # Use text-embedding-004
    result = genai.embed_content(
        model="models/text-embedding-004",
        content=text,
        task_type="retrieval_document"
    )
    return result['embedding']

# --- MCP Tool: Clear Database ---
@mcp.tool()
def clear_database() -> str:
    """Clears all chunks and embeddings in the vector database."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM embeddings")
    cursor.execute("DELETE FROM chunks")
    conn.commit()
    conn.close()
    return json.dumps({"status": "success", "message": "Vector database cleared."})

# --- MCP Tool: Delete Document ---
@mcp.tool()
def delete_document_chunks(filename: str) -> str:
    """Deletes all chunks belonging to a specific file."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM chunks WHERE source = ?", (filename,))
    conn.commit()
    conn.close()
    return json.dumps({"status": "success", "message": f"Deleted chunks for {filename}"})

# --- MCP Tool: Add Chunks ---
@mcp.tool()
def add_chunks(chunks_json: str, api_key: str = "") -> str:
    """Adds processed document chunks to the database. Computes embeddings if api_key is provided.
    
    Args:
        chunks_json (str): JSON string containing a list of chunk dictionaries:
                           [{"content": "...", "metadata": {"source": "...", "page_number": 1, "chunk_index": 0}}]
        api_key (str, optional): Google Gemini API key to compute dense embeddings.
    """
    try:
        data = json.loads(chunks_json)
        chunks = data.get("chunks", []) if isinstance(data, dict) else data
    except Exception as e:
        return json.dumps({"status": "error", "message": f"Invalid JSON chunks data: {str(e)}"})

    if not chunks:
        return json.dumps({"status": "success", "added": 0, "message": "No chunks provided"})

    conn = get_db_connection()
    cursor = conn.cursor()
    added_count = 0
    embedding_errors = 0

    for chunk in chunks:
        content = chunk.get("content", "")
        meta = chunk.get("metadata", {})
        source = meta.get("source", "unknown")
        page_num = meta.get("page_number", 1)
        chunk_idx = meta.get("chunk_index", 0)
        timestamp = meta.get("timestamp", datetime.now().isoformat())

        if not content.strip():
            continue

        # Save chunk text and metadata
        cursor.execute("""
            INSERT INTO chunks (content, source, page_number, chunk_index, timestamp)
            VALUES (?, ?, ?, ?, ?)
        """, (content, source, page_num, chunk_idx, timestamp))
        
        chunk_id = cursor.lastrowid

        # Compute and store embedding if key is provided and SDK is available
        if api_key and HAS_GENAI:
            try:
                emb = get_embedding(content, api_key)
                # Store vector as raw bytes (float32 array)
                emb_array = np.array(emb, dtype=np.float32)
                emb_blob = emb_array.tobytes()
                cursor.execute("""
                    INSERT INTO embeddings (chunk_id, embedding)
                    VALUES (?, ?)
                """, (chunk_id, emb_blob))
            except Exception as e:
                # Log embedding error, but keep chunk text
                embedding_errors += 1

        added_count += 1

    conn.commit()
    conn.close()
    
    msg = f"Successfully added {added_count} chunks."
    if embedding_errors > 0:
        msg += f" Failed to generate embeddings for {embedding_errors} chunks (stored text only)."
    elif api_key and HAS_GENAI:
        msg += " Generated and stored dense embeddings for all chunks."
    else:
        msg += " Stored text only (no API key provided)."

    return json.dumps({"status": "success", "added": added_count, "message": msg})

# --- MCP Tool: Hybrid Search ---
@mcp.tool()
def search_chunks(query: str, top_k: int = 5, api_key: str = "", use_hybrid: bool = True) -> str:
    """Searches for chunks relevant to the query. Uses sparse keyword search, dense vector search, or hybrid combination.
    
    Args:
        query (str): The search query text.
        top_k (int, optional): The number of chunks to return. Defaults to 5.
        api_key (str, optional): Google Gemini API key for dense embedding calculation.
        use_hybrid (bool, optional): Whether to use hybrid blending (BM25 + cosine similarity) when embeddings exist.
    """
    conn = get_db_connection()
    cursor = conn.cursor()
    
    # Retrieve all chunks
    cursor.execute("SELECT id, content, source, page_number, chunk_index FROM chunks")
    rows = cursor.fetchall()
    
    if not rows:
        conn.close()
        return json.dumps({"results": []})
        
    corpus = [{"id": r["id"], "content": r["content"], "source": r["source"], "page_number": r["page_number"], "chunk_index": r["chunk_index"]} for r in rows]
    
    # 1. Sparse Search (BM25)
    bm25 = SimpleBM25(corpus)
    sparse_scores = bm25.score(query)
    # Sort sparse scores descending
    sparse_ranked = sorted(sparse_scores, key=lambda x: x[1], reverse=True)
    
    # Mapping chunk DB id to rank in sparse search (0-indexed)
    sparse_ranks = {corpus[idx]["id"]: rank for rank, (idx, score) in enumerate(sparse_ranked) if score > 0}
    
    # 2. Dense Search (Embeddings)
    dense_ranks = {}
    dense_scores = {}
    dense_available = False
    
    if api_key and HAS_GENAI and use_hybrid:
        try:
            query_emb = get_embedding(query, api_key)
            query_vector = np.array(query_emb, dtype=np.float32)
            
            # Fetch all stored embeddings
            cursor.execute("SELECT chunk_id, embedding FROM embeddings")
            emb_rows = cursor.fetchall()
            
            if emb_rows:
                dense_results = []
                for emb_row in emb_rows:
                    cid = emb_row["chunk_id"]
                    emb_bytes = emb_row["embedding"]
                    chunk_vector = np.frombuffer(emb_bytes, dtype=np.float32)
                    
                    # Cosine similarity
                    dot_prod = np.dot(query_vector, chunk_vector)
                    q_norm = np.linalg.norm(query_vector)
                    c_norm = np.linalg.norm(chunk_vector)
                    
                    similarity = float(dot_prod / (q_norm * c_norm)) if q_norm > 0 and c_norm > 0 else 0.0
                    dense_results.append((cid, similarity))
                
                # Rank dense results
                dense_ranked = sorted(dense_results, key=lambda x: x[1], reverse=True)
                dense_ranks = {cid: rank for rank, (cid, sim) in enumerate(dense_ranked)}
                dense_scores = {cid: sim for cid, sim in dense_ranked}
                dense_available = True
        except Exception as e:
            # Fall back to sparse search only
            dense_available = False
            
    conn.close()
    
    # 3. Hybrid Search Blending using Reciprocal Rank Fusion (RRF)
    # RRF Score = sum(1 / (k + rank))
    rrf_k = 60
    hybrid_scores = []
    
    for doc in corpus:
        cid = doc["id"]
        score = 0.0
        
        # Sparse contribution
        if cid in sparse_ranks:
            score += 1.0 / (rrf_k + sparse_ranks[cid])
            
        # Dense contribution
        if dense_available and cid in dense_ranks:
            score += 1.0 / (rrf_k + dense_ranks[cid])
            
        # If neither matches, score remains 0.0
        if score > 0.0:
            hybrid_scores.append((doc, score, dense_scores.get(cid, 0.0)))
            
    # Sort results
    if hybrid_scores:
        hybrid_ranked = sorted(hybrid_scores, key=lambda x: x[1], reverse=True)
    else:
        # If no terms matched in sparse, and dense was unavailable or didn't run, fall back to returning first few chunks
        hybrid_ranked = [(doc, 0.0, 0.0) for doc in corpus[:top_k]]
        
    # Format top_k output
    results = []
    for doc, rank_score, dense_sim in hybrid_ranked[:top_k]:
        results.append({
            "content": doc["content"],
            "metadata": {
                "source": doc["source"],
                "page_number": doc["page_number"],
                "chunk_index": doc["chunk_index"]
            },
            "hybrid_score": float(rank_score),
            "dense_similarity": float(dense_sim) if dense_available else None
        })
        
    return json.dumps({"results": results, "dense_searched": dense_available})

if __name__ == "__main__":
    mcp.run()
