"""Configuration for RAG Events 2026 project."""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# --- Project paths ---
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)

RAW_DATA_PATH = DATA_DIR / "events_raw.json"
CLEAN_DATA_PATH = DATA_DIR / "events_clean.json"
DOCUMENTS_PATH = DATA_DIR / "documents.json"

# --- OpenDataSoft API (no key needed) ---
ODS_BASE_URL = "https://public.opendatasoft.com/api/explore/v2.1"
ODS_DATASET = "evenements-publics-openagenda"
TARGET_COUNTRY = "France"  # Whole country this time
MAX_EVENTS = 5000  # More events for France-wide coverage

# --- Date range ---
from datetime import datetime, timedelta
DATE_MIN = (datetime.now() - timedelta(days=365)).strftime("%Y-%m-%dT00:00:00.000Z")
DATE_MAX = (datetime.now() + timedelta(days=90)).strftime("%Y-%m-%dT00:00:00.000Z")

# --- Qdrant ---
QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", "6333"))
QDRANT_COLLECTION = "cultural_events"

# --- Mistral AI ---
MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY")
MISTRAL_EMBED_MODEL = "mistral-embed"  # 1024-dim
MISTRAL_CHAT_MODEL = "mistral-small-latest"  # Mistral Small 4, multilingual

# --- Google AI (optional, for embedding comparison) ---
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
GEMINI_EMBED_MODEL = "gemini-embedding-exp-03-07"  # Gemini Embedding 2

# --- Chunking ---
MAX_CHUNK_SIZE = 1500
CHUNK_OVERLAP = 150

# --- RAG parameters ---
RETRIEVAL_K = 8
LLM_TEMPERATURE = 0.3
LLM_MAX_TOKENS = 1024

# --- Validation ---
if not MISTRAL_API_KEY:
    print("⚠️  MISTRAL_API_KEY not set in .env — chat and embedding will fail.")
