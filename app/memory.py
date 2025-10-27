"""
SQLite long-term memory: sessions, messages, summaries.
Only CRUD for now; summarization logic arrives in the Memory phase.
"""

import sqlite3
import time
from typing import List, Dict
from .config import STATE_DB

def _conn() -> sqlite3.Connection:
    conn = sqlite3.connect(STATE_DB)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    return conn

def init_db() -> None:
    """Create tables if they don't exist."""
    conn = _conn(); cur = conn.cursor()
    cur.execute("""
    CREATE TABLE IF NOT EXISTS sessions(
        id TEXT PRIMARY KEY,
        created_at REAL
    )""")
    cur.execute("""
    CREATE TABLE IF NOT EXISTS messages(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id TEXT,
        role TEXT CHECK(role IN ('user','assistant','system')),
        content TEXT,
        created_at REAL
    )""")
    cur.execute("""
    CREATE TABLE IF NOT EXISTS summaries(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id TEXT UNIQUE,
        summary_text TEXT,
        updated_at REAL,
        turn_count INTEGER
    )""")
    conn.commit(); conn.close()

def upsert_session(session_id: str) -> None:
    conn = _conn(); cur = conn.cursor()
    cur.execute("INSERT OR IGNORE INTO sessions(id, created_at) VALUES(?, ?)",
                (session_id, time.time()))
    conn.commit(); conn.close()

def add_message(session_id: str, role: str, content: str) -> None:
    conn = _conn(); cur = conn.cursor()
    cur.execute("INSERT INTO messages(session_id, role, content, created_at) VALUES(?, ?, ?, ?)",
                (session_id, role, content, time.time()))
    conn.commit(); conn.close()

def get_last_messages(session_id: str, limit: int) -> List[Dict]:
    conn = _conn(); cur = conn.cursor()
    cur.execute("""SELECT role, content FROM messages
                   WHERE session_id=? ORDER BY id DESC LIMIT ?""",
                (session_id, limit))
    rows = cur.fetchall(); conn.close()
    return [{"role": r, "content": c} for (r, c) in rows[::-1]]

def get_summary(session_id: str) -> str:
    conn = _conn(); cur = conn.cursor()
    cur.execute("SELECT summary_text FROM summaries WHERE session_id=?", (session_id,))
    row = cur.fetchone(); conn.close()
    return row[0] if row else ""

def upsert_summary(session_id: str, summary_text: str, turn_count: int) -> None:
    conn = _conn(); cur = conn.cursor()
    cur.execute("""
      INSERT INTO summaries(session_id, summary_text, updated_at, turn_count)
      VALUES(?, ?, ?, ?)
      ON CONFLICT(session_id) DO UPDATE SET
        summary_text=excluded.summary_text,
        updated_at=excluded.updated_at,
        turn_count=excluded.turn_count
    """, (session_id, summary_text, time.time(), turn_count))
    conn.commit(); conn.close()
