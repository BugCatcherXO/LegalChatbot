"""
Central configuration for the mini-RAG.
Keep simple, explicit defaults.
"""

from pathlib import Path

# Paths (relative to repo root)
DATA_DIR = Path("./data")
INDEX_DIR = Path("./index")           # Chroma persistence
STATE_DB = Path("./app/state.db")     # SQLite for long-term memory

# Chroma
COLLECTION_NAME = "legal_local"
CHROMA_METRIC = "cosine"              # cosine similarity

# Embeddings (local, multilingual, Spanish-capable)
EMBED_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

# Chunking / Retrieval
CHUNK_SIZE = 800           # characters (simple and robust)
CHUNK_OVERLAP = 120        # characters
TOP_K = 5

# Memory policy
SUMMARY_EVERY_N_TURNS = 6
HISTORY_LAST_MESSAGES = 8

# Response policy
LEGAL_DISCLAIMER = "No soy abogado; revisa fuentes."
