"""
ai/chatbot.py
─────────────────────────────────────────────────────────────────────────────
LangGraph workflow for the PDF chatbot.

Graph nodes:
  1. retrieve_node  — searches FAISS for relevant PDF chunks
  2. generate_node  — builds a prompt and calls Ollama LLM

State flows:  retrieve_node  ──►  generate_node  ──► END
"""

import logging
import os
from typing import TypedDict, Annotated

from langchain_ollama import ChatOllama
from langchain.schema import HumanMessage, SystemMessage, AIMessage
from langgraph.graph import StateGraph, END
import operator

from repository import chatbot_repository

logger = logging.getLogger("chatbot")


# ─────────────────────────────────────────────────────────────────────────────
# Graph state definition
# Each key in ChatState is passed between nodes automatically by LangGraph.
# ─────────────────────────────────────────────────────────────────────────────

class ChatState(TypedDict):
    session_id: str          # Identifies which session this request belongs to
    user_query: str          # The raw question from the user
    context_chunks: list     # PDF text chunks retrieved from FAISS
    chat_history: list       # Previous messages in this session
    final_answer: str        # LLM response — populated by generate_node
    top_k: int               # How many chunks to retrieve


# ─────────────────────────────────────────────────────────────────────────────
# Node 1: Retrieve
# ─────────────────────────────────────────────────────────────────────────────

def retrieve_node(state: ChatState) -> dict:
    """
    Search the FAISS vector store for chunks relevant to the user's query.
    Updates state with the retrieved context chunks.
    """
    session_id = state["session_id"]
    query = state["user_query"]
    top_k = state.get("top_k", 4)

    logger.info(
        "RETRIEVE_NODE | Starting retrieval | session_id=%s | query=%s",
        session_id, query
    )

    chunks = chatbot_repository.retrieve_relevant_chunks(
        session_id=session_id,
        query=query,
        top_k=top_k
    )

    logger.info(
        "RETRIEVE_NODE | Retrieval complete | session_id=%s | chunks_found=%d",
        session_id, len(chunks)
    )

    return {"context_chunks": chunks}


# ─────────────────────────────────────────────────────────────────────────────
# Node 2: Generate
# ─────────────────────────────────────────────────────────────────────────────

def generate_node(state: ChatState) -> dict:
    """
    Build a prompt from the retrieved context + chat history, then call Ollama.
    Updates state with the final answer string.
    """
    session_id = state["session_id"]
    query = state["user_query"]
    chunks = state.get("context_chunks", [])
    history = state.get("chat_history", [])

    # ── Load config from environment ────────────────────────────────────────
    ollama_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    model_name = os.getenv("MODEL_NAME", "llama3")

    logger.info(
        "GENERATE_NODE | Calling LLM | session_id=%s | model=%s | context_chunks=%d",
        session_id, model_name, len(chunks)
    )

    # ── Build context string from retrieved PDF chunks ────────────────────────
    if chunks:
        context_text = "\n\n".join(
            f"[Chunk {i+1}]:\n{doc.page_content}"
            for i, doc in enumerate(chunks)
        )
        has_pdf_context = True
    else:
        context_text = ""
        has_pdf_context = False

    # ── System prompt ─────────────────────────────────────────────────────────
    if has_pdf_context:
        system_content = (
            "You are a helpful assistant that answers questions based on the "
            "content of an uploaded PDF document.\n\n"
            "Use ONLY the context provided below to answer the user's question. "
            "If the answer is not found in the context, say so clearly.\n\n"
            f"PDF CONTEXT:\n{context_text}"
        )
    else:
        system_content = (
            "You are a helpful assistant. "
            "No PDF has been uploaded yet, so answer from your general knowledge. "
            "Encourage the user to upload a PDF if they want document-specific answers."
        )

    # ── Assemble message list for Ollama ──────────────────────────────────────
    # Start with system message
    messages = [SystemMessage(content=system_content)]

    # Add previous conversation turns (last 10 to avoid context overflow)
    for msg in history[-10:]:
        role = msg.get("role", "")
        content = msg.get("content", "")
        if role == "user":
            messages.append(HumanMessage(content=content))
        elif role == "assistant":
            messages.append(AIMessage(content=content))

    # Add current user query
    messages.append(HumanMessage(content=query))

    # ── Call Ollama ───────────────────────────────────────────────────────────
    try:
        llm = ChatOllama(
            base_url=ollama_url,
            model=model_name,
            temperature=0.2,   # Lower temperature = more factual, less creative
        )
        response = llm.invoke(messages)
        answer = response.content

        logger.info(
            "GENERATE_NODE | LLM responded | session_id=%s | answer_length=%d",
            session_id, len(answer)
        )

    except Exception as exc:
        answer = (
            "I encountered an error while generating a response. "
            "Please make sure Ollama is running and the model is available."
        )
        logger.error(
            "GENERATE_NODE | LLM call failed | session_id=%s | error=%s",
            session_id, str(exc),
            exc_info=True
        )

    return {"final_answer": answer}


# ─────────────────────────────────────────────────────────────────────────────
# Build the LangGraph workflow
# ─────────────────────────────────────────────────────────────────────────────

def build_graph() -> StateGraph:
    """
    Compile and return the LangGraph workflow.

    Flow:
        retrieve_node  ──►  generate_node  ──►  END
    """
    workflow = StateGraph(ChatState)

    # Register nodes
    workflow.add_node("retrieve", retrieve_node)
    workflow.add_node("generate", generate_node)

    # Define edges (execution order)
    workflow.set_entry_point("retrieve")
    workflow.add_edge("retrieve", "generate")
    workflow.add_edge("generate", END)

    compiled = workflow.compile()
    logger.info("GRAPH | LangGraph workflow compiled successfully")
    return compiled


# ─────────────────────────────────────────────────────────────────────────────
# Public API used by main.py
# ─────────────────────────────────────────────────────────────────────────────

# Compile once at import time — reused for every request
_graph = None


def get_graph():
    """Return the compiled LangGraph (singleton, built once)."""
    global _graph
    if _graph is None:
        _graph = build_graph()
    return _graph


def run_chat(session_id: str, user_query: str, top_k: int = 4) -> str:
    """
    Entry point called by the FastAPI /chat route.

    1. Loads existing chat history for the session
    2. Runs the LangGraph workflow (retrieve → generate)
    3. Saves the new exchange (user + assistant) into session history
    4. Returns the assistant's answer string
    """
    logger.info(
        "CHAT | Request received | session_id=%s | query=%s",
        session_id, user_query
    )

    # Load existing history
    history = chatbot_repository.get_history(session_id)

    # Build initial state for the graph
    initial_state: ChatState = {
        "session_id": session_id,
        "user_query": user_query,
        "context_chunks": [],
        "chat_history": history,
        "final_answer": "",
        "top_k": top_k,
    }

    # Run the graph
    graph = get_graph()
    result_state = graph.invoke(initial_state)

    answer = result_state.get("final_answer", "No response generated.")

    # Persist this exchange to session memory
    chatbot_repository.append_message(session_id, "user", user_query)
    chatbot_repository.append_message(session_id, "assistant", answer)

    logger.info(
        "CHAT | Response ready | session_id=%s | answer_length=%d",
        session_id, len(answer)
    )

    return answer
