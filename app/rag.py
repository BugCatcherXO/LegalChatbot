"""
RAG primitives (Mini-RAG Legal ES)
- Lazy-loaded local embedder (SentenceTransformers) to avoid startup crashes
- Persistent Chroma (SQLite) client
- Parsing (PDF/TXT), light normalization
- Chunking (chars) and ingestion
- Dense search (cosine) + citation helpers
"""

from dataclasses import dataclass
from typing import List, Dict, Any, Iterable, Tuple
from pathlib import Path
import hashlib
import time
import re

import chromadb
from chromadb.config import Settings
from pypdf import PdfReader

from .config import (
    DATA_DIR, INDEX_DIR, COLLECTION_NAME, CHROMA_METRIC,
    EMBED_MODEL_NAME, CHUNK_SIZE, CHUNK_OVERLAP
)

# -----------------------------------------------------------------------------
# Chroma persistent client & collection (safe at import time)
# -----------------------------------------------------------------------------
INDEX_DIR.mkdir(parents=True, exist_ok=True)
_client = chromadb.PersistentClient(
    path=str(INDEX_DIR),
    settings=Settings(anonymized_telemetry=False)
)
_collection = _client.get_or_create_collection(
    name=COLLECTION_NAME,
    metadata={"hnsw:space": CHROMA_METRIC}
)

# -----------------------------------------------------------------------------
# Lazy embedder (import when first needed)
# -----------------------------------------------------------------------------
_embedder = None

def _get_embedder():
    """
    Load SentenceTransformer on demand to avoid crashing app startup if torch is missing.
    Shows a friendly message if dependencies are missing.
    """
    global _embedder
    if _embedder is not None:
        return _embedder
    try:
        from sentence_transformers import SentenceTransformer
    except Exception as e:
        raise RuntimeError(
            "Falta 'sentence-transformers' o 'torch'. Instala:\n"
            "  pip install -U sentence-transformers\n"
            "  pip install --index-url https://download.pytorch.org/whl/cpu torch"
        ) from e
    _embedder = SentenceTransformer(EMBED_MODEL_NAME)
    return _embedder

# -----------------------------------------------------------------------------
# Data structures
# -----------------------------------------------------------------------------
@dataclass
class Chunk:
    id: str
    text: str
    metadata: Dict[str, Any]

# -----------------------------------------------------------------------------
# Utilities
# -----------------------------------------------------------------------------
def _sha1(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8", errors="ignore")).hexdigest()

def _norm_text(s: str) -> str:
    """Light normalization: collapse whitespace and newlines."""
    s = (s or "").replace("\r", "\n")
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n{2,}", "\n", s)
    return s.strip()

def _sanitize_metadata(meta: Dict[str, Any]) -> Dict[str, Any]:
    """Drop None values and coerce to primitive types accepted by Chroma."""
    clean: Dict[str, Any] = {}
    for k, v in meta.items():
        if v is None:
            continue
        if isinstance(v, (bool, int, float, str)):
            clean[k] = v
        else:
            clean[k] = str(v)
    return clean

def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> Iterable[Tuple[int, int, str]]:
    """
    Character-based splitter with overlap.
    Yields (start, end, chunk_text).
    """
    n, i = len(text), 0
    while i < n:
        j = min(i + chunk_size, n)
        yield i, j, text[i:j]
        if j >= n:
            break
        i = max(0, j - overlap)

def _read_pdf_pages(path: Path) -> List[Tuple[int, str]]:
    """
    Return list of (1-based page_number, text) for a PDF.
    """
    reader = PdfReader(str(path))
    out: List[Tuple[int, str]] = []
    for idx, page in enumerate(reader.pages, start=1):
        txt = page.extract_text() or ""
        out.append((idx, txt))
    return out

def _read_txt(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")

def _gather_files(data_dir: Path) -> List[Path]:
    """Collect .pdf and .txt files (non-recursive) from DATA_DIR."""
    files = []
    for ext in ("*.pdf", "*.txt"):
        files.extend(sorted(data_dir.glob(ext)))
    return files

def embed_texts(texts: List[str]) -> List[List[float]]:
    """Return normalized embeddings aligned with 'texts' using the local model."""
    model = _get_embedder()
    # normalize_embeddings=True → unit vectors (good for cosine)
    return model.encode(texts, normalize_embeddings=True).tolist()

# -----------------------------------------------------------------------------
# Index management
# -----------------------------------------------------------------------------
def clear_index() -> None:
    """
    Clear all vectors safely across different Chroma versions.
    Prefer dropping the collection; fallback to deleting by ids.
    """
    global _collection
    try:
        # Preferred: drop whole collection
        _client.delete_collection(name=COLLECTION_NAME)
    except Exception:
        # Fallback: delete by batches of ids
        try:
            while True:
                batch = _collection.get(include=[], limit=1000)
                ids = batch.get("ids") or []
                if not ids:
                    break
                _collection.delete(ids=ids)
        except Exception as e:
            raise RuntimeError(f"No se pudo vaciar la colección: {e}")

    # Re-create empty collection
    _collection = _client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": CHROMA_METRIC}
    )

# -----------------------------------------------------------------------------
# Ingestion
# -----------------------------------------------------------------------------
def ingest_paths(paths: List[Path]) -> int:
    """
    Parse -> normalize -> chunk -> embed -> add to Chroma.
    Returns number of chunks added.
    """
    documents: List[str] = []
    metadatas: List[Dict[str, Any]] = []
    ids: List[str] = []
    ingested_at = int(time.time())

    for path in paths:
        fname = path.name
        if path.suffix.lower() == ".pdf":
            for page_num, raw in _read_pdf_pages(path):
                text = _norm_text(raw)
                if not text:
                    continue
                for _ci, (start, end, chunk) in enumerate(chunk_text(text)):
                    cid = _sha1(f"{fname}|p{page_num}|{start}-{end}|{chunk[:40]}")
                    documents.append(chunk)
                    metadatas.append(_sanitize_metadata({
                        "filename": fname,
                        "page": page_num,   # int (valid)
                        "char_start": start,
                        "char_end": end,
                        "ingested_at": ingested_at
                    }))
                    ids.append(cid)
        else:  # .txt
            text = _norm_text(_read_txt(path))
            if not text:
                continue
            for _ci, (start, end, chunk) in enumerate(chunk_text(text)):
                cid = _sha1(f"{fname}|txt|{start}-{end}|{chunk[:40]}")
                documents.append(chunk)
                metadatas.append(_sanitize_metadata({
                    "filename": fname,
                    # no 'page' key for TXT (omit None)
                    "char_start": start,
                    "char_end": end,
                    "ingested_at": ingested_at
                }))
                ids.append(cid)

    if not documents:
        return 0

    vectors = embed_texts(documents)
    _collection.add(ids=ids, documents=documents, metadatas=metadatas, embeddings=vectors)
    return len(documents)

def ingest_from_data_folder() -> Dict[str, Any]:
    """
    Convenience helper: index all files in DATA_DIR.
    """
    files = _gather_files(DATA_DIR)
    added = ingest_paths(files)
    return {"files": [p.name for p in files], "chunks_added": added}

# -----------------------------------------------------------------------------
# Search
# -----------------------------------------------------------------------------
def query_text(query: str, k: int) -> Dict[str, Any]:
    """
    Embed query -> search in Chroma -> return ids, documents, metadatas.
    """
    q_emb = embed_texts([query])[0]
    res = _collection.query(
        query_embeddings=[q_emb],
        n_results=k,
        include=["documents", "metadatas"]
    )
    return {
        "ids": res.get("ids", [[]])[0],
        "documents": res.get("documents", [[]])[0],
        "metadatas": res.get("metadatas", [[]])[0]
    }

# -----------------------------------------------------------------------------
# Citations
# -----------------------------------------------------------------------------
def format_citation(meta: Dict[str, Any]) -> str:
    fn = meta.get("filename", "desconocido")
    pg = meta.get("page")
    return f"{fn} (p.{pg})" if isinstance(pg, int) else f"{fn}"

def get_status() -> Dict[str, Any]:
    """
    Return basic info: embed model name/dim and current collection count.
    """
    count = _collection.count()
    try:
        model = _get_embedder()
        name = getattr(model, "name_or_path", "sentence-transformers")
        dim = getattr(model, "get_sentence_embedding_dimension", lambda: None)()
    except Exception:
        name, dim = "(unloaded)", None
    return {"embed_model": name, "embed_dim": dim, "chunks": count}
