"""
repository/chatbot_repository.py
─────────────────────────────────
Handles all in-memory data:
  - Chat session history  (dict keyed by session_id)
  - FAISS vector stores   (dict keyed by session_id)

No database is used. Everything lives in Python dicts for the
lifetime of the running server process.
"""

import logging
from typing import Optional

from langchain_community.vectorstores import FAISS
from langchain.schema import Document

# Use the module-level logger — actual handlers are configured in main.py
logger = logging.getLogger("chatbot")


# ─────────────────────────────────────────────────────────────────────────────
# In-memory stores
# ─────────────────────────────────────────────────────────────────────────────

# { session_id: [ {"role": "user"|"assistant", "content": "..."}, ... ] }
_session_histories: dict[str, list[dict]] = {}

# { session_id: FAISS vector store instance }
_session_vectorstores: dict[str, FAISS] = {}


# ─────────────────────────────────────────────────────────────────────────────
# Session helpers
# ─────────────────────────────────────────────────────────────────────────────

def get_or_create_session(session_id: str) -> list[dict]:
    """
    Return the chat history list for a session.
    Creates an empty history if the session is new.
    """
    if session_id not in _session_histories:
        _session_histories[session_id] = []
        logger.info("SESSION | New session created | session_id=%s", session_id)
    return _session_histories[session_id]


def append_message(session_id: str, role: str, content: str) -> None:
    """
    Append a single message to a session's history.
    role must be 'user' or 'assistant'.
    """
    history = get_or_create_session(session_id)
    history.append({"role": role, "content": content})
    logger.debug(
        "SESSION | Message appended | session_id=%s | role=%s | length=%d",
        session_id, role, len(history)
    )


def get_history(session_id: str) -> list[dict]:
    """Return the full message history for a session (may be empty list)."""
    return _session_histories.get(session_id, [])


def clear_session(session_id: str) -> None:
    """Remove history and vector store for a session (full reset)."""
    _session_histories.pop(session_id, None)
    _session_vectorstores.pop(session_id, None)
    logger.info("SESSION | Session cleared | session_id=%s", session_id)


# ─────────────────────────────────────────────────────────────────────────────
# Vector store helpers
# ─────────────────────────────────────────────────────────────────────────────

def store_vectorstore(session_id: str, vectorstore: FAISS) -> None:
    """Save a FAISS vector store for the given session."""
    _session_vectorstores[session_id] = vectorstore
    logger.info(
        "VECTORSTORE | Stored for session | session_id=%s", session_id
    )


def get_vectorstore(session_id: str) -> Optional[FAISS]:
    """
    Retrieve the FAISS vector store for a session.
    Returns None if no PDF has been uploaded yet for this session.
    """
    vs = _session_vectorstores.get(session_id)
    if vs is None:
        logger.warning(
            "VECTORSTORE | No vector store found | session_id=%s", session_id
        )
    return vs


def has_vectorstore(session_id: str) -> bool:
    """Return True if the session already has an indexed PDF."""
    return session_id in _session_vectorstores


def retrieve_relevant_chunks(
    session_id: str,
    query: str,
    top_k: int = 4
) -> list[Document]:
    """
    Search the FAISS index for the top-k most relevant chunks to the query.
    Returns an empty list if no vector store exists for the session.
    """
    vectorstore = get_vectorstore(session_id)
    if vectorstore is None:
        logger.warning(
            "RETRIEVE | No vectorstore available | session_id=%s | query=%s",
            session_id, query
        )
        return []

    try:
        docs = vectorstore.similarity_search(query, k=top_k)
        logger.info(
            "RETRIEVE | Chunks retrieved | session_id=%s | count=%d | query=%s",
            session_id, len(docs), query
        )
        return docs
    except Exception as exc:
        logger.error(
            "RETRIEVE | FAISS search failed | session_id=%s | error=%s",
            session_id, str(exc),
            exc_info=True
        )
        return []
