"""
main.py
─────────────────────────────────────────────────────────────────────────────
FastAPI application entry point.

Responsibilities:
  - Load environment variables from properties/chatbot.env
  - Set up structured file logging (logs/chatbot.log) + console logging
  - Create required directories (logs/, uploads/, vectorstore/, static/)
  - Mount static files so the browser frontend is served at /
  - Define POST /upload  — accepts a PDF, indexes it into FAISS
  - Define POST /chat    — runs the LangGraph workflow and returns an answer
  - Start uvicorn when executed directly (python main.py)
"""

import logging
import logging.handlers
import os
import shutil
import uuid
from pathlib import Path

# ── Load .env BEFORE any other local imports ─────────────────────────────────
from dotenv import load_dotenv

ENV_PATH = Path(__file__).parent / "properties" / "chatbot.env"
load_dotenv(dotenv_path=ENV_PATH)

# ── FastAPI and related ───────────────────────────────────────────────────────
from fastapi import FastAPI, File, UploadFile, HTTPException, Form
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
import uvicorn

# ── LangChain PDF + embeddings ────────────────────────────────────────────────
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import FAISS

# ── Local modules ─────────────────────────────────────────────────────────────
from repository import chatbot_repository
from ai.chatbot import run_chat


# ─────────────────────────────────────────────────────────────────────────────
# Read configuration from environment
# ─────────────────────────────────────────────────────────────────────────────

APP_HOST        = os.getenv("APP_HOST", "0.0.0.0")
APP_PORT        = int(os.getenv("APP_PORT", "8000"))
LOG_FILE        = os.getenv("LOG_FILE", "logs/chatbot.log")
LOG_LEVEL       = os.getenv("LOG_LEVEL", "INFO").upper()
UPLOAD_DIR      = os.getenv("UPLOAD_DIR", "uploads")
VECTORSTORE_DIR = os.getenv("VECTORSTORE_DIR", "vectorstore")
OLLAMA_URL      = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "nomic-embed-text")
CHUNK_SIZE      = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP   = int(os.getenv("CHUNK_OVERLAP", "200"))
TOP_K_RESULTS   = int(os.getenv("TOP_K_RESULTS", "4"))


# ─────────────────────────────────────────────────────────────────────────────
# Directory setup (create if they don't exist)
# ─────────────────────────────────────────────────────────────────────────────

for directory in [UPLOAD_DIR, VECTORSTORE_DIR, "logs", "static"]:
    Path(directory).mkdir(parents=True, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# Logging setup
# ─────────────────────────────────────────────────────────────────────────────
# Strategy:
#   - One named logger "chatbot" used everywhere (ai/, repository/, main.py)
#   - RotatingFileHandler  → logs/chatbot.log  (max 5 MB, keeps 3 backups)
#   - StreamHandler        → console (stdout) so you can also watch live
#   - Format includes timestamp, level, and message
# ─────────────────────────────────────────────────────────────────────────────

def setup_logging() -> logging.Logger:
    log_level_num = getattr(logging, LOG_LEVEL, logging.INFO)

    # Create the shared logger
    logger = logging.getLogger("chatbot")
    logger.setLevel(log_level_num)

    # Avoid adding duplicate handlers on reload (e.g. uvicorn --reload)
    if logger.handlers:
        return logger

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    # ── File handler (rotating) ───────────────────────────────────────────────
    file_handler = logging.handlers.RotatingFileHandler(
        filename=LOG_FILE,
        maxBytes=5 * 1024 * 1024,   # 5 MB per file
        backupCount=3,               # Keep chatbot.log, chatbot.log.1, .log.2, .log.3
        encoding="utf-8"
    )
    file_handler.setLevel(log_level_num)
    file_handler.setFormatter(formatter)

    # ── Console handler ───────────────────────────────────────────────────────
    console_handler = logging.StreamHandler()
    console_handler.setLevel(log_level_num)
    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    return logger


logger = setup_logging()
logger.info("=" * 70)
logger.info("STARTUP | PDF Chatbot starting up")
logger.info("STARTUP | Log file      : %s", LOG_FILE)
logger.info("STARTUP | Ollama URL    : %s", OLLAMA_URL)
logger.info("STARTUP | Embedding     : %s", EMBEDDING_MODEL)
logger.info("STARTUP | Upload dir    : %s", UPLOAD_DIR)
logger.info("STARTUP | Chunk size    : %d | Overlap: %d", CHUNK_SIZE, CHUNK_OVERLAP)
logger.info("=" * 70)


# ─────────────────────────────────────────────────────────────────────────────
# FastAPI app
# ─────────────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="PDF Chatbot",
    description="Local RAG chatbot powered by Ollama + LangGraph",
    version="1.0.0"
)


# ─────────────────────────────────────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/")
async def serve_index():
    """Serve the frontend HTML page."""
    index_path = Path("static") / "index.html"
    if not index_path.exists():
        logger.error("STARTUP | static/index.html not found")
        raise HTTPException(status_code=404, detail="Frontend not found")
    return FileResponse(str(index_path))


@app.post("/upload")
async def upload_pdf(
    file: UploadFile = File(...),
    session_id: str = Form(...)
):
    """
    Accept a PDF upload, extract text, split into chunks,
    create embeddings with Ollama, and store in FAISS.

    Body (multipart/form-data):
        file       — the PDF file
        session_id — UUID string identifying the browser session
    """
    logger.info(
        "UPLOAD | Request received | session_id=%s | filename=%s | content_type=%s",
        session_id, file.filename, file.content_type
    )

    # ── Validate file type ────────────────────────────────────────────────────
    if not file.filename.lower().endswith(".pdf"):
        logger.warning(
            "UPLOAD | Rejected non-PDF | session_id=%s | filename=%s",
            session_id, file.filename
        )
        raise HTTPException(status_code=400, detail="Only PDF files are accepted.")

    # ── Save PDF to disk ──────────────────────────────────────────────────────
    safe_filename = f"{session_id}_{uuid.uuid4().hex}_{file.filename}"
    save_path = Path(UPLOAD_DIR) / safe_filename

    try:
        with open(save_path, "wb") as f:
            shutil.copyfileobj(file.file, f)
        logger.info(
            "UPLOAD | File saved | session_id=%s | path=%s", session_id, save_path
        )
    except Exception as exc:
        logger.error(
            "UPLOAD | File save failed | session_id=%s | error=%s",
            session_id, str(exc),
            exc_info=True
        )
        raise HTTPException(status_code=500, detail="Failed to save uploaded file.")

    # ── Load and parse PDF ────────────────────────────────────────────────────
    try:
        loader = PyPDFLoader(str(save_path))
        pages = loader.load()
        logger.info(
            "UPLOAD | PDF loaded | session_id=%s | pages=%d", session_id, len(pages)
        )
    except Exception as exc:
        logger.error(
            "UPLOAD | PDF load failed | session_id=%s | error=%s",
            session_id, str(exc),
            exc_info=True
        )
        raise HTTPException(status_code=500, detail="Failed to read the PDF file.")

    if not pages:
        logger.warning(
            "UPLOAD | PDF has no extractable text | session_id=%s", session_id
        )
        raise HTTPException(
            status_code=422,
            detail="The PDF appears to have no extractable text (may be scanned image)."
        )

    # ── Split text into chunks ────────────────────────────────────────────────
    try:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            separators=["\n\n", "\n", ".", " ", ""]
        )
        chunks = splitter.split_documents(pages)
        logger.info(
            "UPLOAD | Text split | session_id=%s | chunks=%d", session_id, len(chunks)
        )
    except Exception as exc:
        logger.error(
            "UPLOAD | Text splitting failed | session_id=%s | error=%s",
            session_id, str(exc),
            exc_info=True
        )
        raise HTTPException(status_code=500, detail="Failed to split PDF text.")

    # ── Create embeddings and store in FAISS ──────────────────────────────────
    try:
        embeddings = OllamaEmbeddings(
            base_url=OLLAMA_URL,
            model=EMBEDDING_MODEL
        )
        vectorstore = FAISS.from_documents(chunks, embeddings)
        chatbot_repository.store_vectorstore(session_id, vectorstore)

        logger.info(
            "UPLOAD | FAISS index built | session_id=%s | vectors=%d",
            session_id, len(chunks)
        )
    except Exception as exc:
        logger.error(
            "UPLOAD | Embedding/FAISS failed | session_id=%s | error=%s",
            session_id, str(exc),
            exc_info=True
        )
        raise HTTPException(
            status_code=500,
            detail=(
                "Failed to create embeddings. "
                "Make sure Ollama is running and the embedding model is pulled. "
                f"Run: ollama pull {EMBEDDING_MODEL}"
            )
        )

    logger.info(
        "UPLOAD | Complete | session_id=%s | filename=%s", session_id, file.filename
    )

    return JSONResponse(content={
        "message": f"'{file.filename}' uploaded and indexed successfully.",
        "pages": len(pages),
        "chunks": len(chunks)
    })


@app.post("/chat")
async def chat(
    session_id: str = Form(...),
    query: str = Form(...)
):
    """
    Accept a user message and return the LLM's answer.

    Body (multipart/form-data):
        session_id — UUID string identifying the browser session
        query      — the user's question
    """
    logger.info(
        "CHAT | Request received | session_id=%s | query=%s",
        session_id, query
    )

    if not query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    # Ensure session exists in memory
    chatbot_repository.get_or_create_session(session_id)

    try:
        answer = run_chat(
            session_id=session_id,
            user_query=query.strip(),
            top_k=TOP_K_RESULTS
        )
    except Exception as exc:
        logger.error(
            "CHAT | Unhandled error | session_id=%s | error=%s",
            session_id, str(exc),
            exc_info=True
        )
        raise HTTPException(
            status_code=500,
            detail="An error occurred while generating a response."
        )

    logger.info(
        "CHAT | Response sent | session_id=%s | answer_length=%d",
        session_id, len(answer)
    )

    return JSONResponse(content={"answer": answer})


# ─────────────────────────────────────────────────────────────────────────────
# Mount static files AFTER route definitions
# (FastAPI checks routes first, then falls through to static)
# ─────────────────────────────────────────────────────────────────────────────
app.mount("/static", StaticFiles(directory="static"), name="static")


# ─────────────────────────────────────────────────────────────────────────────
# Run
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    logger.info("STARTUP | Launching uvicorn on %s:%d", APP_HOST, APP_PORT)
    uvicorn.run(
        "main:app",
        host=APP_HOST,
        port=APP_PORT,
        reload=False,    # Set True only during development
        log_level="warning"   # Uvicorn's own logs — chatbot.log handles app logs
    )
