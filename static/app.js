/**
 * app.js
 * ─────────────────────────────────────────────────────────────────────────
 * Handles:
 *   - Session ID generation (UUID stored in sessionStorage — lasts while
 *     the browser tab is open, new tab = new session)
 *   - PDF upload (POST /upload)
 *   - Chat messages (POST /chat)
 *   - Typing indicator animation
 *   - Auto-growing textarea
 *   - Send on Enter (Shift+Enter = newline)
 */

"use strict";

// ── Session ID ─────────────────────────────────────────────────────────────
// sessionStorage is cleared when the tab is closed, which matches the
// in-memory backend — no orphaned session IDs.
function getOrCreateSessionId() {
  let id = sessionStorage.getItem("chatbot_session_id");
  if (!id) {
    // Simple UUID v4 generator (no external libs needed)
    id = "xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx".replace(/[xy]/g, (c) => {
      const r = (Math.random() * 16) | 0;
      const v = c === "x" ? r : (r & 0x3) | 0x8;
      return v.toString(16);
    });
    sessionStorage.setItem("chatbot_session_id", id);
  }
  return id;
}

const SESSION_ID = getOrCreateSessionId();

// Show truncated session ID in sidebar
document.getElementById("sessionDisplay").textContent =
  SESSION_ID.substring(0, 18) + "…";


// ── DOM references ──────────────────────────────────────────────────────────
const messagesEl   = document.getElementById("messages");
const queryInput   = document.getElementById("queryInput");
const sendBtn      = document.getElementById("sendBtn");
const uploadBtn    = document.getElementById("uploadBtn");
const pdfInput     = document.getElementById("pdfInput");
const fileNameEl   = document.getElementById("fileName");
const uploadStatus = document.getElementById("uploadStatus");


// ── Upload flow ─────────────────────────────────────────────────────────────

// Clicking the styled button triggers the hidden file input
uploadBtn.addEventListener("click", () => pdfInput.click());

// When user selects a file, show filename and auto-upload
pdfInput.addEventListener("change", async () => {
  const file = pdfInput.files[0];
  if (!file) return;

  fileNameEl.textContent = file.name;
  await uploadPDF(file);

  // Reset so the same file can be re-uploaded if needed
  pdfInput.value = "";
});

async function uploadPDF(file) {
  setUploadStatus("loading", "⏳ Uploading and indexing PDF…");
  uploadBtn.disabled = true;

  const formData = new FormData();
  formData.append("file", file);
  formData.append("session_id", SESSION_ID);

  try {
    const res = await fetch("/upload", {
      method: "POST",
      body: formData,
    });

    const data = await res.json();

    if (res.ok) {
      setUploadStatus(
        "success",
        `✅ ${data.message}\n📄 Pages: ${data.pages} | Chunks: ${data.chunks}`
      );
      // Add a system note in the chat
      appendSystemNote(
        `PDF uploaded: "${file.name}" (${data.pages} pages, ${data.chunks} chunks indexed)`
      );
    } else {
      const msg = data.detail || "Upload failed.";
      setUploadStatus("error", `❌ ${msg}`);
    }
  } catch (err) {
    setUploadStatus("error", "❌ Network error. Is the server running?");
    console.error("Upload error:", err);
  } finally {
    uploadBtn.disabled = false;
  }
}

function setUploadStatus(type, message) {
  uploadStatus.className = `upload-status ${type}`;
  uploadStatus.textContent = message;
}


// ── Chat flow ───────────────────────────────────────────────────────────────

sendBtn.addEventListener("click", sendMessage);

// Send on Enter, newline on Shift+Enter
queryInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    sendMessage();
  }
});

// Auto-grow textarea height as user types
queryInput.addEventListener("input", () => {
  queryInput.style.height = "auto";
  queryInput.style.height = Math.min(queryInput.scrollHeight, 160) + "px";
});

async function sendMessage() {
  const query = queryInput.value.trim();
  if (!query) return;

  // Remove welcome message if still visible
  const welcome = messagesEl.querySelector(".welcome-message");
  if (welcome) welcome.remove();

  // Show user message
  appendMessage("user", query);

  // Clear input
  queryInput.value = "";
  queryInput.style.height = "auto";

  // Lock UI while waiting
  sendBtn.disabled = true;
  queryInput.disabled = true;

  // Show typing indicator
  const typingEl = appendTypingIndicator();

  try {
    const formData = new FormData();
    formData.append("session_id", SESSION_ID);
    formData.append("query", query);

    const res = await fetch("/chat", {
      method: "POST",
      body: formData,
    });

    const data = await res.json();

    typingEl.remove();

    if (res.ok) {
      appendMessage("bot", data.answer);
    } else {
      appendMessage("bot", `⚠️ Error: ${data.detail || "Something went wrong."}`);
    }
  } catch (err) {
    typingEl.remove();
    appendMessage("bot", "⚠️ Network error. Please check that the server is running.");
    console.error("Chat error:", err);
  } finally {
    sendBtn.disabled = false;
    queryInput.disabled = false;
    queryInput.focus();
  }
}


// ── DOM helpers ─────────────────────────────────────────────────────────────

function appendMessage(role, text) {
  const wrapper = document.createElement("div");
  wrapper.className = `message ${role}`;

  const label = document.createElement("div");
  label.className = "role-label";
  label.textContent = role === "user" ? "You" : "Assistant";

  const bubble = document.createElement("div");
  bubble.className = "bubble";
  bubble.textContent = text;   // textContent is safe — no XSS risk

  wrapper.appendChild(label);
  wrapper.appendChild(bubble);
  messagesEl.appendChild(wrapper);

  scrollToBottom();
  return wrapper;
}

function appendTypingIndicator() {
  const wrapper = document.createElement("div");
  wrapper.className = "message bot";

  const label = document.createElement("div");
  label.className = "role-label";
  label.textContent = "Assistant";

  const bubble = document.createElement("div");
  bubble.className = "bubble typing-dots";
  bubble.innerHTML = "<span></span><span></span><span></span>";

  wrapper.appendChild(label);
  wrapper.appendChild(bubble);
  messagesEl.appendChild(wrapper);

  scrollToBottom();
  return wrapper;
}

function appendSystemNote(text) {
  const note = document.createElement("div");
  note.style.cssText =
    "text-align:center; font-size:12px; color:#8b8fa8; padding:4px 0;";
  note.textContent = `— ${text} —`;
  messagesEl.appendChild(note);
  scrollToBottom();
}

function scrollToBottom() {
  messagesEl.scrollTop = messagesEl.scrollHeight;
}
