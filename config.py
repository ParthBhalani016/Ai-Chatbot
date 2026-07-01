import os
import logging
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configure startup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("ConfigValidation")

# ==========================================
# Helper functions for safe parsing
# ==========================================
def _get_env_int(key: str, default: int) -> int:
    val = os.getenv(key)
    if val is None:
        return default
    try:
        return int(val)
    except ValueError:
        logger.warning(f"Invalid integer for environment variable '{key}': '{val}'. Falling back to default '{default}'.")
        return default

def _get_env_float(key: str, default: float) -> float:
    val = os.getenv(key)
    if val is None:
        return default
    try:
        return float(val)
    except ValueError:
        logger.warning(f"Invalid float for environment variable '{key}': '{val}'. Falling back to default '{default}'.")
        return default

# ==========================================
# 1. API KEYS & SECURITY VALIDATION
# ==========================================
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
HF_TOKEN = os.getenv("HF_TOKEN")

if not OPENROUTER_API_KEY:
    logger.warning("⚠️ OPENROUTER_API_KEY is not defined in environment variables or .env file. The chatbot LLM will fail to connect.")

# ==========================================
# 2. MODEL CONFIGURATIONS & FALLBACKS
# ==========================================
# Default to OpenRouter Free Auto-Router or standard low-cost models
MODEL_NAME = os.getenv("MODEL_NAME", "openrouter/free")

# Supported models list for user preferences or admin configuration
SUPPORTED_MODELS = {
    "free_router": "openrouter/free",
    "gemini_flash": "google/gemini-2.5-flash",
    "llama_3_8b": "meta-llama/llama-3-8b-instruct",
    "mistral_7b": "mistralai/mistral-7b-instruct"
}

# ==========================================
# 3. EMBEDDING SETTINGS
# ==========================================
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

# ==========================================
# 4. PATHS & DIRECTORIES CONFIGURATION
# ==========================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATABASE_PATH = os.path.join(BASE_DIR, os.getenv("DATABASE_NAME", "chatbot.db"))
DATA_FOLDER = os.path.join(BASE_DIR, "data")
LOGS_FOLDER = os.path.join(BASE_DIR, "logs")
UPLOAD_FOLDER = os.path.join(DATA_FOLDER, "uploads")
PDF_PATH = os.path.join(DATA_FOLDER, "uploaded.pdf")
VECTOR_STORE_PATH = os.path.join(BASE_DIR, "vector_store")

# Ensure all system directories are created on config load
for folder in [DATA_FOLDER, LOGS_FOLDER, UPLOAD_FOLDER, VECTOR_STORE_PATH]:
    try:
        os.makedirs(folder, exist_ok=True)
    except Exception as e:
        logger.error(f"Failed to create folder '{folder}': {e}")

# ==========================================
# 5. RAG SPLITTER SETTINGS
# ==========================================
CHUNK_SIZE = _get_env_int("CHUNK_SIZE", 800)
CHUNK_OVERLAP = _get_env_int("CHUNK_OVERLAP", 150)
TOP_K = _get_env_int("TOP_K", 3)

# ==========================================
# 6. CONVERSATION SETTINGS
# ==========================================
MAX_CHAT_HISTORY = _get_env_int("MAX_CHAT_HISTORY", 10)
RECENT_DIALOGUE_COUNT = _get_env_int("RECENT_DIALOGUE_COUNT", 6)
SIMILARITY_THRESHOLD = _get_env_float("SIMILARITY_THRESHOLD", 1.1)