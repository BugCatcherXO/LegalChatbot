"""
FastAPI:
- GET /            -> health
- GET /status      -> embed model + index size + OpenAI status
- POST /reindex    -> (re)build index from ./data
- POST /ask        -> dense search (local) + LLM synthesis (OpenAI) with strict, clean formatting
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict, Tuple
import os, re, unicodedata

from .config import LEGAL_DISCLAIMER, TOP_K
from . import memory
from . import rag

# --- .env (optional) ---
try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

# --- OpenAI client (optional) ---
try:
    from openai import OpenAI
    _openai_client = OpenAI() if os.getenv("OPENAI_API_KEY") else None
except Exception:
    _openai_client = None

app = FastAPI(title="Mini-RAG Legal (ES) — MVP")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_credentials=True,
    allow_methods=["*"], allow_headers=["*"]
)

class AskRequest(BaseModel):
    question: str
    session_id: str

@app.on_event("startup")
def _startup():
    memory.init_db()

@app.get("/")
def root():
    return {"status": "ok", "service": "Mini-RAG Legal ES"}

@app.get("/status")
def status():
    st = {}
    try:
        st = rag.get_status()
    except Exception as e:
        st = {"error": str(e)}
    st["openai_configured"] = bool(os.getenv("OPENAI_API_KEY"))
    st["openai_model"] = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini") if st["openai_configured"] else None
    return st

# ────────────────────── helpers (format & cleanup) ──────────────────────

_SENT_SPLIT = re.compile(r"(?<=[\.\!\?])\s+")
_NONWORD = re.compile(r"\W+", re.UNICODE)
ART_RE = re.compile(r"\bart[íi]culo\s+(\d+)\s*[—\-]\s*([^\.:\n]+)", flags=re.IGNORECASE)

def _strip_accents(s: str) -> str:
    return "".join(ch for ch in unicodedata.normalize("NFKD", s or "") if not unicodedata.combining(ch))

def _norm(s: str) -> str:
    return _NONWORD.sub(" ", _strip_accents(s).lower()).strip()

def split_sentences(text: str) -> List[str]:
    t = (text or "").replace("\r", " ").replace("\n", " ").strip()
    if not t: return []
    parts = _SENT_SPLIT.split(t)
    return [p.strip() for p in parts if p and len(p.strip()) > 0]

def clean_noise(s: str) -> str:
    """Remove demo prefixes and boilerplate."""
    s = re.sub(r"^\s*(t[ií]tulo:|aviso:|nota[s]?:|idea clave:)\s*", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s{2,}", " ", s).strip()
    return s

def render_answer(summary: str, bullets: List[str], fuentes: List[str]) -> str:
    """Join sections into a clean, stable string."""
    out = []
    out.append("Resumen:")
    out.append(summary.strip() if summary.strip() else "No lo sé con la evidencia proporcionada.")
    out.append("")
    out.append("Derechos por artículo:")
    if bullets:
        out.extend(bullets)
    else:
        out.append("- (no se detectaron artículos relevantes en el contexto)")
    out.append("")
    out.append("Fuentes:")
    out.extend(f"- {f}" for f in fuentes) if fuentes else out.append("- (sin coincidencias)")
    out.append("")
    out.append(LEGAL_DISCLAIMER)
    return "\n".join(out)

# ────────────────────── LLM context & synthesis ──────────────────────

def _build_llm_context(docs: List[str], metas: List[Dict], max_items: int = 5, max_chars: int = 700) -> Tuple[str, List[str]]:
    """
    Build numbered context lines like:
    [1] constitucion.pdf (p.14): <excerpt>
    """
    lines, cites = [], []
    n = min(max_items, len(docs))
    for i in range(n):
        excerpt = (docs[i] or "").replace("\r", " ").replace("\n", " ")
        excerpt = clean_noise(re.sub(r"\s+", " ", excerpt).strip())
        if len(excerpt) > max_chars:
            excerpt = excerpt[:max_chars] + "…"
        cite = rag.format_citation(metas[i])
        lines.append(f"[{i+1}] {cite}: {excerpt}")
        cites.append(cite)
    return "\n".join(lines), cites

def _fallback_articles_view(docs: List[str], metas: List[Dict]) -> Dict:
    """
    Fallback without OpenAI: extract 'Artículo N — Título' lines, dedup by article, format cleanly.
    """
    items = []
    for text, meta in zip(docs, metas):
        for s in split_sentences(text):
            m = ART_RE.search(s)
            if m:
                num = int(m.group(1))
                title = clean_noise(m.group(2))
                if len(title) >= 3:
                    items.append((num, title, meta))
    # Dedup & sort
    seen, bullets, fuentes, uniq = set(), [], [], set()
    for num, title, meta in sorted(items, key=lambda x: x[0]):
        if num in seen: 
            continue
        seen.add(num)
        cite = rag.format_citation(meta)
        bullets.append(f"- Art. {num} — {title} [{cite}]")
        if cite not in uniq:
            fuentes.append(cite); uniq.add(cite)

    if not bullets:
        # Graceful fallback to first chunk snippets (cleaned)
        uniq = set(); fuentes = []
        tmp = []
        for i in range(min(5, len(docs))):
            s = clean_noise((docs[i] or "").strip())
            s = s[:300] + ("…" if len(s) > 300 else "")
            cite = rag.format_citation(metas[i])
            tmp.append(f"- {s} [{cite}]")
            if cite not in uniq:
                fuentes.append(cite); uniq.add(cite)
        answer = render_answer(
            "Fragmentos relevantes de tus documentos.",
            tmp,
            fuentes
        )
        return {"answer": answer, "sources": [{"citation": c} for c in fuentes]}

    answer = render_answer(
        "Principales derechos/libertades identificados en tus documentos (por artículo).",
        bullets,
        fuentes
    )
    return {"answer": answer, "sources": [{"citation": c} for c in fuentes]}

def _synthesize_with_openai(question: str, docs: List[str], metas: List[Dict]) -> Dict:
    """
    Use OpenAI to produce a clean structure:
    Resumen / Derechos por artículo (bullets) / Fuentes (with [n] mapping).
    """
    if _openai_client is None or not os.getenv("OPENAI_API_KEY"):
        return _fallback_articles_view(docs, metas)

    context_text, cites = _build_llm_context(docs, metas, max_items=TOP_K, max_chars=700)

    system_msg = (
        "Eres un asistente RAG legal en español. No eres abogado. "
        "Responde SOLO con el CONTEXTO. Si no alcanza, di 'No lo sé con la evidencia proporcionada'. "
        "Devuelve SIEMPRE: Resumen / Derechos por artículo / Fuentes. "
        "Prohíbe términos como 'Título:', 'Aviso:', 'Idea clave:'."
    )

    user_msg = (
        "FORMATO EXACTO (solo estas secciones):\n"
        "Resumen:\n"
        "<2–4 líneas concisas y en español claro>\n\n"
        "Derechos por artículo:\n"
        "- Art. <n> — <título/descripción breve> [n]\n"
        "- Art. <n> — <título/descripción breve> [n]\n"
        "(máximo 8 bullets)\n\n"
        "Fuentes:\n"
        "[n] — <archivo (p.X)>\n"
        "(una línea por fuente usada)\n\n"
        f"CONTEXTO:\n{context_text}\n\n"
        f"PREGUNTA:\n{question}\n"
        "REGLAS:\n"
        "- Usa exclusivamente el CONTEXTO y sus citaciones [1..n].\n"
        "- NO escribas 'Título:', 'Aviso:' ni 'Idea clave:'.\n"
        "- Si no se detectan artículos, devuelve 'Derechos por artículo:' con '- (no se detectaron...)'."
    )

    try:
        chat = _openai_client.chat.completions.create(
            model=os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini"),
            messages=[{"role": "system", "content": system_msg},
                      {"role": "user", "content": user_msg}],
            temperature=0.2,
        )
        text = (chat.choices[0].message.content or "").strip()

        # --- Coerce strict structure if needed ---
        if not re.search(r"^Resumen:\s*", text, flags=re.IGNORECASE | re.M):
            text = "Resumen:\n" + text
        if "Derechos por artículo:" not in text:
            text += "\n\nDerechos por artículo:\n- (no se detectaron artículos relevantes en el contexto)"
        if "Fuentes:" not in text:
            # derive fuentes from markers
            used = []
            for i in range(1, len(cites)+1):
                if f"[{i}]" in text:
                    used.append(i-1)
            fuentes = "\n".join(f"[{i+1}] — {cites[i]}" for i in sorted(set(used))) if used else ""
            text += "\n\nFuentes:\n" + (fuentes or "[1] — " + (cites[0] if cites else ""))

        # Always append disclaimer
        text = text + f"\n\n{LEGAL_DISCLAIMER}"

        # Build sources array strictly from used markers
        used_ids = []
        for i in range(1, len(cites)+1):
            if f"[{i}]" in text:
                used_ids.append(i-1)
        sources = [{"citation": cites[i]} for i in sorted(set(used_ids))]
        return {"answer": text, "sources": sources}

    except Exception:
        # Network/auth error -> clean fallback
        return _fallback_articles_view(docs, metas)

# ───────────────────────────── endpoints ─────────────────────────────

@app.post("/reindex")
def reindex():
    try:
        rag.clear_index()
        result = rag.ingest_from_data_folder()
        return {"status": "ok", **result}
    except Exception as e:
        return {"status": "error", "message": str(e)}

@app.post("/ask")
def ask(req: AskRequest):
    memory.upsert_session(req.session_id)
    memory.add_message(req.session_id, "user", req.question)

    try:
        hits = rag.query_text(req.question, k=TOP_K)
    except Exception as e:
        answer = f"No puedo buscar porque falta una dependencia o el índice: {e}\n{LEGAL_DISCLAIMER}"
        memory.add_message(req.session_id, "assistant", answer)
        return {"answer": answer, "sources": []}

    docs: List[str] = hits["documents"]
    metas: List[Dict] = hits["metadatas"]

    if not docs:
        answer = "No lo sé con la evidencia actual. Sube PDF/TXT a 'data' y ejecuta /reindex.\n" + LEGAL_DISCLAIMER
        memory.add_message(req.session_id, "assistant", answer)
        return {"answer": answer, "sources": []}

    payload = _synthesize_with_openai(req.question, docs, metas)

    memory.add_message(req.session_id, "assistant", payload["answer"])
    return payload
