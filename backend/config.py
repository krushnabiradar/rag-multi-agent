import os
from dotenv import load_dotenv

# Load environment variables from .env if present
load_dotenv()

# We can store dynamic configuration parameters in memory
_CONFIG = {
    "GEMINI_API_KEY": os.environ.get("GEMINI_API_KEY", ""),
    "DEFAULT_MODEL": "gemini-2.5-flash",
    "UPLOADS_DIR": "data/uploads",
}

# Ensure upload directory exists
os.makedirs(_CONFIG["UPLOADS_DIR"], exist_ok=True)

def get_gemini_api_key() -> str:
    """Returns the current Gemini API Key, prioritizing the in-memory value and falling back to environment variables."""
    return _CONFIG.get("GEMINI_API_KEY") or os.environ.get("GEMINI_API_KEY", "")

def set_gemini_api_key(api_key: str):
    """Sets the Gemini API Key in memory."""
    _CONFIG["GEMINI_API_KEY"] = api_key.strip()
    # Optionally save to a local .env file so it persists across restarts
    try:
        with open(".env", "w") as f:
            f.write(f"GEMINI_API_KEY={api_key.strip()}\n")
    except Exception:
        pass # Ignore permission errors writing .env

def get_model_name() -> str:
    return _CONFIG.get("DEFAULT_MODEL", "gemini-2.5-flash")

def set_model_name(model_name: str):
    _CONFIG["DEFAULT_MODEL"] = model_name.strip()

def get_uploads_dir() -> str:
    return _CONFIG.get("UPLOADS_DIR", "data/uploads")
