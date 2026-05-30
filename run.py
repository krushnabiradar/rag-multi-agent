import os
import sys
import uvicorn

def main():
    print("==============================================================")
    print("         MULTI-AGENT DOCUMENT RAG SYSTEM               ")
    print("==============================================================")
    print("Initializing environment directories...")
    
    # Create required directories
    os.makedirs("data/uploads", exist_ok=True)
    os.makedirs("frontend/css", exist_ok=True)
    os.makedirs("frontend/js", exist_ok=True)
    
    print("Starting FastAPI application and serving Web dashboard...")
    print("Web Dashboard: http://127.0.0.1:8000")
    print("API Documentation: http://127.0.0.1:8000/docs")
    print("Press Ctrl+C to terminate the servers.")
    print("--------------------------------------------------------------")
    
    # Run uvicorn server
    uvicorn.run("backend.main:app", host="127.0.0.1", port=8000, reload=True)

if __name__ == "__main__":
    main()
