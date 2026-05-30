import os
import json
import re
from datetime import datetime
from typing import List, Dict, Any
from pypdf import PdfReader

# Try importing pytesseract for OCR, handle if not installed
try:
    import pytesseract
    from PIL import Image
    HAS_OCR = True
except ImportError:
    HAS_OCR = False

from mcp.server.fastmcp import FastMCP

# Initialize FastMCP Server
mcp = FastMCP("Document Processing Server")

def clean_text(text: str) -> str:
    """Basic text cleanup."""
    if not text:
        return ""
    # Normalize whitespaces
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def chunk_text(text: str, filename: str, page_num: int, start_idx: int = 0, chunk_size: int = 800, overlap: int = 150) -> List[Dict[str, Any]]:
    """Chunks text into overlapping segments, preserving page numbers and source metadata."""
    chunks = []
    if not text:
        return chunks
        
    words = text.split(' ')
    current_chunk_words = []
    current_length = 0
    chunk_index = start_idx
    
    for word in words:
        current_chunk_words.append(word)
        current_length += len(word) + 1  # count space
        
        if current_length >= chunk_size:
            chunk_content = " ".join(current_chunk_words)
            chunks.append({
                "content": chunk_content,
                "metadata": {
                    "source": filename,
                    "page_number": page_num,
                    "chunk_index": chunk_index,
                    "timestamp": datetime.now().isoformat()
                }
            })
            chunk_index += 1
            # Implement overlap by keeping the last N words
            overlap_words = current_chunk_words[-max(1, int(overlap / 5)):]  # rough estimate of words in overlap
            current_chunk_words = list(overlap_words)
            current_length = sum(len(w) + 1 for w in current_chunk_words)
            
    # Remaining text
    if current_chunk_words:
        chunk_content = " ".join(current_chunk_words)
        # Avoid extremely small leftover chunks
        if len(chunk_content) > 30 or not chunks:
            chunks.append({
                "content": chunk_content,
                "metadata": {
                    "source": filename,
                    "page_number": page_num,
                    "chunk_index": chunk_index,
                    "timestamp": datetime.now().isoformat()
                }
            })
            
    return chunks

@mcp.tool()
def parse_document(file_path: str, chunk_size: int = 800, overlap: int = 150) -> str:
    """Parses a document (txt, md, pdf), extracts text, chunks it, and returns the list of chunks as a JSON string.
    
    Args:
        file_path (str): The absolute path to the file.
        chunk_size (int, optional): The target size of text chunks. Defaults to 800.
        overlap (int, optional): The character overlap between chunks. Defaults to 150.
    """
    if not os.path.exists(file_path):
        return json.dumps({"error": f"File not found: {file_path}"})
        
    filename = os.path.basename(file_path)
    file_ext = os.path.splitext(filename)[1].lower()
    
    all_chunks = []
    
    try:
        if file_ext in ['.txt', '.md']:
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                content = f.read()
            cleaned = clean_text(content)
            all_chunks = chunk_text(cleaned, filename, page_num=1, chunk_size=chunk_size, overlap=overlap)
            
        elif file_ext == '.pdf':
            reader = PdfReader(file_path)
            chunk_accumulator = 0
            
            for page_idx, page in enumerate(reader.pages):
                page_num = page_idx + 1
                text = page.extract_text()
                
                # If text is empty, try OCR if available
                if not text.strip() and HAS_OCR:
                    try:
                        # Extract images from the page
                        images_data = page.images
                        ocr_texts = []
                        for img_idx, img in enumerate(images_data):
                            # Convert to PIL Image
                            pil_img = Image.open(img.image)
                            ocr_text = pytesseract.image_to_string(pil_img)
                            if ocr_text:
                                ocr_texts.append(ocr_text)
                        if ocr_texts:
                            text = " ".join(ocr_texts)
                    except Exception as e:
                        # Fallback silently on OCR errors, just log it internally
                        text = f"[OCR Failed on page {page_num}: {str(e)}]"
                
                cleaned = clean_text(text)
                if cleaned:
                    page_chunks = chunk_text(cleaned, filename, page_num=page_num, start_idx=chunk_accumulator, chunk_size=chunk_size, overlap=overlap)
                    all_chunks.extend(page_chunks)
                    chunk_accumulator += len(page_chunks)
        else:
            return json.dumps({"error": f"Unsupported file extension: {file_ext}"})
            
        return json.dumps({
            "status": "success",
            "file": filename,
            "chunks_count": len(all_chunks),
            "chunks": all_chunks
        })
        
    except Exception as e:
        return json.dumps({"error": f"Failed to parse document: {str(e)}"})

if __name__ == "__main__":
    mcp.run()
