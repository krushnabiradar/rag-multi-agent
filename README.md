# Advanced Document Q&A RAG System with Multi-Agent Architecture

A sophisticated Retrieval-Augmented Generation (RAG) system with a coordinated multi-agent orchestrator built on **LangGraph** and integrating **Model Context Protocol (MCP)** servers for document parsing, hybrid vector database search, and real-time web querying. The dashboard is a premium, single-page application built using vanilla HTML, CSS, and JavaScript.

---

## 🪐 Key Features

1. **Multi-Agent Orchestration**: Stateful agent workflow powered by LangGraph featuring:
   - **Orchestrator Agent**: Manages initial parameters, traces progress, and terminates execution.
   - **Query Analysis Agent**: Restructures follow-up questions into standalone queries and determines retrieval intent.
   - **Retrieval Agent**: Communicates with local Vector DB and Web Search MCP servers.
   - **Re-ranking Agent**: Leverages Gemini LLM to filter context based on relevance.
   - **Generation Agent**: Synthesizes structured markdown draft responses.
   - **Citation Agent**: Verifies facts against source chunks and generates interactive footnotes.
2. **Standardized MCP Servers**: Three independent stdio JSON-RPC servers:
   - **Document Processor**: Loads and chunks files (.txt, .md, .pdf), preserving page boundaries and metadata, with soft PyTesseract OCR image fallback.
   - **Vector Database**: Houses persistent SQLite document vectors. Implements **Hybrid Search** (dense Gemini embeddings + custom sparse BM25) fused via Reciprocal Rank Fusion (RRF).
   - **Web Search**: Integrates DuckDuckGo API for fetching real-time online search summaries.
3. **Conversational Memory**: Full history tracking stored in SQLite, enabling follow-up questions with context awareness.
4. **Premium UI Dashboard**: A dark-themed glassmorphism interface featuring:
   - Real-time **Agent Execution Graph** (visual flashing glow representing the active node).
   - Dynamic **Timeline Logs** detailing agent reasoning steps.
   - Drag & drop document upload hub with active status indicators (processing, completed, error).
   - Interactive chat window with rendered markdown and **clickable footnote citation tooltips**.
   - Custom configurations modal (Dynamic API key setting & model selection).

---

## 🏛️ System Architecture

```mermaid
graph TD
    User([User Prompt]) --> MainServer[FastAPI App:8000]
    MainServer --> WebUI[Web Dashboard]
    MainServer --> Graph[LangGraph Workflow]
    
    subgraph Agents [LangGraph Stateful Team]
        Graph --> OrchStart[Orchestrator Start]
        OrchStart --> QA[Query Analyzer]
        QA -->|Conversation| Gen[Generator]
        QA -->|Search| Ret[Retriever]
        Ret --> Rerank[Re-ranker]
        Rerank --> Gen
        Gen --> Cit[Citation Formatter]
        Cit --> OrchEnd[Orchestrator End]
    end
    
    subgraph MCP [Model Context Protocol Servers]
        Ret -->|Stdio JSON-RPC| WebSearch[Web Search MCP]
        Ret -->|Stdio JSON-RPC| VecDB[Vector DB MCP]
        MainServer -->|Background Tasks| DocProc[Document Processor MCP]
        DocProc -->|Raw Chunks| VecDB
    end

    VecDB --> SQLite[(SQLite Store)]
    MainServer --> DB[(App SQLite DB)]
```

---

## 🚀 Installation & Setup

### Prerequisites
- **Python 3.12+**
- (Optional) **Tesseract OCR** (If you want image OCR extraction from PDFs. The code automatically bypasses this if `tesseract` is not on your environment `PATH`).

### Step 1: Clone and Install Dependencies
Navigate to the root workspace directory and install the dependencies:
```bash
pip install -r requirements.txt
```

### Step 2: Launch the System
Start the servers using the master run script:
```bash
python run.py
```
This script will initialize local directories, start the FastAPI server, and host the web dashboard on:
- **Web UI URL**: `http://localhost:8000`
- **Interactive OpenAPI Docs**: `http://localhost:8000/docs`

---

## 💡 Quick Start Guide

1. **Access Settings**:
   Open `http://localhost:8000` in your web browser. In the bottom-left corner of the sidebar, paste your **Google Gemini API Key** and click **Save Configuration**.
2. **Upload Documents**:
   Drag and drop text files, markdown files, or PDF documents into the upload box. The processing status is displayed below the upload zone:
   - 🟡 **Yellow indicator**: Document Processor MCP is currently parsing and Vector DB MCP is indexing.
   - 🟢 **Green indicator**: Successfully parsed and indexed.
3. **Start Chatting**:
   Type a question about your documents in the input box. You will see:
   - The **Agent Execution Graph** on the right side showing which agent node is currently running (e.g. glowing border).
   - The **Trace Log** showing what the agents are processing.
   - The final answer featuring blue citation badges (e.g., `[1]`, `[2]`). Hover over these badges to see the exact text chunk and page number!
4. **Conversation Memory**:
   Ask follow-up questions (e.g. "Summarize its key benefits" or "Who wrote it?") and watch the Query Analyzer agent contextualize the query using history.

---

## 🛠️ MCP Servers Specifications

### 1. Document Processing Server (`mcp_servers/doc_processing.py`)
- **Tool**: `parse_document(file_path: str, chunk_size: int, overlap: int)`
- **Behavior**: Reads text or PDF files. Uses PyPDF for PDFs and includes PIL/PyTesseract fallback if pages lack indexable text. Splits contents into chunks using recursive word boundaries, stamping each chunk with filename, timestamp, and page numbers.

### 2. Vector Database Server (`mcp_servers/vector_db.py`)
- **Tools**:
  - `add_chunks(chunks_json: str, api_key: str)`: Commits chunks and generates dense embeddings.
  - `search_chunks(query: str, top_k: int, api_key: str, use_hybrid: bool)`: Blends **BM25 TF-IDF sparse scores** and **Gemini dense cosine similarity** using Reciprocal Rank Fusion (RRF):
    $$\text{RRF\_Score} = \frac{1}{60 + \text{Sparse\_Rank}} + \frac{1}{60 + \text{Dense\_Rank}}$$
  - `delete_document_chunks(filename: str)`: Deletes file vectors.
  - `clear_database()`: Clears all vector storage tables.

### 3. Web Search Server (`mcp_servers/web_search.py`)
- **Tool**: `search_web(query: str, max_results: int)`
- **Behavior**: Uses the `duckduckgo-search` library to pull summaries of live events when the Query Analyzer determines local document data is insufficient or a hybrid web-search is required.
