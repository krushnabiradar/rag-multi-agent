// --- Global App State ---
let conversationId = null;
let activeCitations = [];
let isProcessing = false;
let pollingInterval = null;

// --- DOM Elements ---
const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("fileInput");
const uploadProgress = document.getElementById("uploadProgress");
const fileList = document.getElementById("fileList");
const apiKeyInput = document.getElementById("apiKey");
const modelSelect = document.getElementById("modelSelect");
const saveSettingsBtn = document.getElementById("saveSettingsBtn");
const clearDbBtn = document.getElementById("clearDbBtn");
const messagesContainer = document.getElementById("messagesContainer");
const chatInput = document.getElementById("chatInput");
const sendBtn = document.getElementById("sendBtn");
const newChatBtn = document.getElementById("newChatBtn");
const traceTimeline = document.getElementById("traceTimeline");
const activeDots = document.getElementById("activeDots");
const chatTitle = document.getElementById("chatTitle");

// Citation Tooltip Elements
const citationTooltip = document.getElementById("citationTooltip");
const tooltipHeader = document.getElementById("tooltipHeader");
const tooltipSnippet = document.getElementById("tooltipSnippet");

// API Base URL (FastAPI)
const API_URL = ""; // Same host

// --- Initialize App ---
document.addEventListener("DOMContentLoaded", () => {
  initSession();
  loadSettings();
  fetchDocuments();
  setupEventListeners();
  stopAgentPulse();
});

// --- Session Manager ---
function initSession() {
  // Generate or fetch a conversation session ID
  conversationId = localStorage.getItem("rag_conversation_id");
  if (!conversationId) {
    newSession();
  } else {
    loadHistory();
  }
}

function newSession() {
  conversationId = generateUUID();
  localStorage.setItem("rag_conversation_id", conversationId);
  messagesContainer.innerHTML = "";
  addWelcomeMessage();
  chatTitle.innerText = "New Chat Thread";
  resetAgentGraph();
  clearTimeline();
}

function generateUUID() {
  return "xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx".replace(/[xy]/g, function (c) {
    var r = (Math.random() * 16) | 0,
      v = c == "x" ? r : (r & 0x3) | 0x8;
    return v.toString(16);
  });
}

// --- Event Listeners ---
function setupEventListeners() {
  // Settings Save
  saveSettingsBtn.addEventListener("click", saveSettings);

  // Clear Knowledge Base
  clearDbBtn.addEventListener("click", clearKnowledgeBase);

  // New Chat
  newChatBtn.addEventListener("click", newSession);

  // File Upload Click
  dropzone.addEventListener("click", () => fileInput.click());

  // File Input Change
  fileInput.addEventListener("change", (e) => {
    if (e.target.files.length > 0) {
      uploadFile(e.target.files[0]);
    }
  });

  // Drag & Drop
  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.style.borderColor = "var(--color-primary)";
  });

  dropzone.addEventListener("dragleave", () => {
    dropzone.style.borderColor = "var(--border-glass)";
  });

  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.style.borderColor = "var(--border-glass)";
    if (e.dataTransfer.files.length > 0) {
      uploadFile(e.dataTransfer.files[0]);
    }
  });

  // Chat Send
  sendBtn.addEventListener("click", sendMessage);
  chatInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendMessage();
    }
  });

  // Auto-expand textarea
  chatInput.addEventListener("input", function () {
    this.style.height = "auto";
    this.style.height = this.scrollHeight - 4 + "px";
  });

  // Global click listener to hide tooltip
  document.addEventListener("click", (e) => {
    if (!e.target.classList.contains("citation-badge")) {
      citationTooltip.style.display = "none";
    }
  });
}

// --- Settings API calls ---
async function loadSettings() {
  try {
    const res = await fetch("/api/settings");
    const data = await res.json();
    if (data.api_key) {
      apiKeyInput.value = data.api_key;
    }
    if (data.model_name) {
      modelSelect.value = data.model_name;
    }
  } catch (e) {
    console.error("Failed to load settings:", e);
  }
}

async function saveSettings() {
  const api_key = apiKeyInput.value.trim();
  const model_name = modelSelect.value;

  try {
    const res = await fetch("/api/settings", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ api_key, model_name }),
    });
    const data = await res.json();
    if (data.status === "success") {
      showNotification("Configuration saved successfully!", "success");
    } else {
      showNotification(data.message, "error");
    }
  } catch (e) {
    showNotification("Failed to save settings.", "error");
  }
}

// --- Document Hub API calls ---
async function fetchDocuments() {
  try {
    const res = await fetch("/api/documents");
    const docs = await res.json();
    renderDocumentsList(docs);

    // If there are files processing, poll for updates
    const isProcessing = docs.some((d) => d.status === "processing");
    if (isProcessing && !pollingInterval) {
      pollingInterval = setInterval(fetchDocuments, 3000);
    } else if (!isProcessing && pollingInterval) {
      clearInterval(pollingInterval);
      pollingInterval = null;
    }
  } catch (e) {
    console.error("Error fetching documents:", e);
  }
}

async function uploadFile(file) {
  const formData = new FormData();
  formData.append("file", file);

  uploadProgress.style.display = "block";

  try {
    const res = await fetch("/api/upload", {
      method: "POST",
      body: formData,
    });
    const data = await res.json();

    if (data.status === "success") {
      showNotification(data.message, "success");
      fetchDocuments();
    } else {
      showNotification(data.detail || data.message, "error");
    }
  } catch (e) {
    showNotification("File upload failed.", "error");
  } finally {
    uploadProgress.style.display = "none";
    fileInput.value = ""; // clear input
  }
}

async function deleteDocument(did) {
  if (
    !confirm(
      "Are you sure you want to delete this document from the knowledge base?",
    )
  )
    return;

  try {
    const res = await fetch(`/api/documents/${did}`, {
      method: "DELETE",
    });
    const data = await res.json();
    if (data.status === "success") {
      showNotification("Document deleted.", "success");
      fetchDocuments();
    }
  } catch (e) {
    showNotification("Failed to delete document.", "error");
  }
}

async function clearKnowledgeBase() {
  if (
    !confirm(
      "Are you sure you want to clear the entire vector database and all documents?",
    )
  )
    return;

  try {
    const res = await fetch("/api/documents/clear", { method: "DELETE" });
    const data = await res.json();
    showNotification("Knowledge base cleared.", "success");
    fetchDocuments();
  } catch (e) {
    // Fallback: delete docs one by one or notify
    // Let's implement the clear endpoint in FastAPI
    showNotification("Failed to clear database.", "error");
  }
}

function renderDocumentsList(docs) {
  if (docs.length === 0) {
    fileList.innerHTML = `
            <div class="empty-state" style="text-align: center; color: var(--text-dim); font-size: 0.8rem; padding: 20px 0;">
                No documents uploaded yet.
            </div>
        `;
    return;
  }

  fileList.innerHTML = "";
  docs.forEach((doc) => {
    const sizeKB = (doc.file_size / 1024).toFixed(1);
    const item = document.createElement("div");
    item.className = "file-item";

    let statusClass = "status-completed";
    if (doc.status === "processing") statusClass = "status-processing";
    else if (doc.status === "error") statusClass = "status-error";

    const fileIcon = getFileIcon(doc.filename);

    item.innerHTML = `
            <div class="file-info">
                <i class="${fileIcon} file-icon"></i>
                <div>
                    <div class="file-name" title="${doc.filename}">${doc.filename}</div>
                    <div class="file-meta">
                        <span>${sizeKB} KB</span>
                        <span>•</span>
                        <span>${doc.chunks_count || 0} chunks</span>
                        <span>•</span>
                        <span class="file-status ${statusClass}" title="Status: ${doc.status}"></span>
                    </div>
                </div>
            </div>
            <div class="file-actions">
                <button onclick="deleteDocument('${doc.id}')" title="Delete file">
                    <i class="fa-solid fa-trash"></i>
                </button>
            </div>
        `;
    fileList.appendChild(item);
  });
}

function getFileIcon(filename) {
  const ext = filename.split(".").pop().toLowerCase();
  if (ext === "pdf") return "fa-solid fa-file-pdf";
  if (ext === "md") return "fa-solid fa-file-code";
  return "fa-solid fa-file-lines";
}

// --- Chat History Loading ---
async function loadHistory() {
  try {
    const res = await fetch(`/api/conversations/${conversationId}/messages`);
    const messages = await res.json();

    messagesContainer.innerHTML = "";
    if (messages.length === 0) {
      addWelcomeMessage();
    } else {
      messages.forEach((msg) => {
        appendBubble(msg.role, msg.content, msg.agent_trace);
      });
      // Retrieve last citations if they exist in the last message
      const lastMsg = messages[messages.length - 1];
      if (lastMsg && lastMsg.role === "assistant" && lastMsg.agent_trace) {
        // If there's an agent trace in the DB, we can render the timeline
        renderTimelineLogs(lastMsg.agent_trace);
      }
    }
  } catch (e) {
    console.error("Failed to load message history:", e);
    addWelcomeMessage();
  }
}

// --- Chat and Agent Execution ---
async function sendMessage() {
  const query = chatInput.value.trim();
  if (!query || isProcessing) return;

  isProcessing = true;
  chatInput.value = "";
  chatInput.style.height = "44px";

  // Append User Bubble
  appendBubble("user", query);

  // Append Assistant Placeholder
  const assistantBubbleId = appendBubble(
    "assistant",
    '<i class="fa-solid fa-spinner fa-spin"></i> Core Orchestrator starting agents...',
  );

  // Start Visual Animation
  startAgentPulse();
  resetAgentGraph();
  clearTimeline();

  try {
    // Use Fetch Stream for SSE
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        conversation_id: conversationId,
        message: query,
      }),
    });

    if (!response.ok) {
      throw new Error(`HTTP error! status: ${response.status}`);
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";

    const bubbleContentEl = document
      .getElementById(assistantBubbleId)
      .querySelector(".message-bubble");

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n\n");
      buffer = lines.pop(); // keep partial line

      for (const line of lines) {
        if (line.trim().startsWith("data: ")) {
          const rawData = line.trim().slice(6);
          try {
            const data = JSON.parse(rawData);

            if (data.type === "step") {
              // Update execution graph node state
              activateNode(data.node);
              // Update timeline
              renderTimelineLogs(data.trace);
              // Show node progress inside loading bubble
              bubbleContentEl.innerHTML = `<i class="fa-solid fa-spinner fa-spin"></i> [${formatNodeName(data.node)}] ${data.message}`;
            } else if (data.type === "final") {
              // Synthesized response arrived
              activeCitations = data.citations || [];
              bubbleContentEl.innerHTML = parseMarkdown(data.response);
              setupCitationBadgeListeners();

              // Make sure nodes are completed
              completeAllNodes();
              renderTimelineLogs(data.trace);

              // Scroll to bottom
              scrollToBottom();
            } else if (data.type === "error") {
              bubbleContentEl.innerHTML = `<span style="color: var(--color-danger);"><i class="fa-solid fa-triangle-exclamation"></i> Error: ${data.message}</span>`;
              renderTimelineLogs(data.trace);
            }
          } catch (err) {
            console.error("JSON parsing error in SSE:", err, rawData);
          }
        }
      }
    }
  } catch (e) {
    const bubbleContentEl = document
      .getElementById(assistantBubbleId)
      .querySelector(".message-bubble");
    bubbleContentEl.innerHTML = `<span style="color: var(--color-danger);"><i class="fa-solid fa-triangle-exclamation"></i> Communication failed: ${e.message}</span>`;
  } finally {
    isProcessing = false;
    stopAgentPulse();
    // Update document counts if files got indexed in parallel
    fetchDocuments();
  }
}

// --- Markdown & Citation Parsing ---
function parseMarkdown(text) {
  if (!text) return "";

  // Normalize newlines
  let html = text;

  // 1. Escape HTML tag brackets to prevent injections, keeping code tags intact later
  html = html.replace(/</g, "&lt;").replace(/>/g, "&gt;");

  // 2. Bold: **text**
  html = html.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");

  // 3. Italics: *text*
  html = html.replace(/\*([^*]+)\*/g, "<em>$1</em>");

  // 4. Headings: ### text
  html = html.replace(/^###\s+(.+)$/gm, "<h3>$1</h3>");
  html = html.replace(/^##\s+(.+)$/gm, "<h2>$1</h2>");
  html = html.replace(/^#\s+(.+)$/gm, "<h1>$1</h1>");

  // 5. Code blocks: ```code```
  html = html.replace(
    /```(?:[a-zA-Z]+)?\n([\s\S]*?)\n```/g,
    "<pre><code>$1</code></pre>",
  );

  // 6. Inline code: `code`
  html = html.replace(/`([^`]+)`/g, "<code>$1</code>");

  // 7. Unordered lists: - item or * item
  html = html.replace(/^\s*-\s+(.+)$/gm, "<li>$1</li>");
  // Wrap consecutive list items in <ul>
  // Quick regex replacement
  html = html.replace(/(<li>.*<\/li>)/gs, "<ul>$1</ul>");
  // Clean up inner duplicate tags
  html = html.replace(/<\/ul>\s*<ul>/g, "");

  // 8. Citations: [1], [2]
  // Matches footnote citations like [1] or [2]
  html = html.replace(/\[(\d+)\]/g, (match, id) => {
    return `<span class="citation-badge" data-id="${id}">${id}</span>`;
  });

  // 9. Footnote formats: [^1^] or [^1]
  html = html.replace(/\[\^(\d+)\^?\]/g, (match, id) => {
    return `<span class="citation-badge" data-id="${id}">${id}</span>`;
  });

  // 10. Lines to breaks
  html = html.replace(/\n/g, "<br>");
  // Clean up br tags inside pre blocks
  html = html.replace(/<pre><code>([\s\S]*?)<\/code><\/pre>/g, (m, code) => {
    return `<pre><code>${code.replace(/<br>/g, "\n")}</code></pre>`;
  });

  return html;
}

function setupCitationBadgeListeners() {
  const badges = document.querySelectorAll(".citation-badge");
  badges.forEach((badge) => {
    badge.addEventListener("mouseenter", (e) => {
      const citeId = parseInt(badge.getAttribute("data-id"));
      const citation = activeCitations.find((c) => c.id === citeId);

      if (citation) {
        // Configure Tooltip Content
        let header = `Source: ${citation.source}`;
        if (citation.type === "document" && citation.page) {
          header += ` (Page ${citation.page})`;
        } else if (citation.type === "web") {
          header = `Web: ${citation.title || citation.source}`;
        }

        tooltipHeader.innerText = header;
        tooltipSnippet.innerText =
          citation.snippet || "No preview snippet available.";

        // Position Tooltip
        const rect = badge.getBoundingClientRect();
        citationTooltip.style.left = `${rect.left + window.scrollX}px`;
        citationTooltip.style.top = `${rect.bottom + window.scrollY + 5}px`;
        citationTooltip.style.display = "block";
      }
    });

    badge.addEventListener("mouseleave", () => {
      citationTooltip.style.display = "none";
    });

    // Support click to scroll to References section or open web links
    badge.addEventListener("click", () => {
      const citeId = parseInt(badge.getAttribute("data-id"));
      const citation = activeCitations.find((c) => c.id === citeId);
      if (
        citation &&
        citation.type === "web" &&
        citation.source.startsWith("http")
      ) {
        window.open(citation.source, "_blank");
      }
    });
  });
}

// --- Bubbles Creation ---
function appendBubble(role, content, trace = null) {
  const mid = generateUUID();
  const wrapper = document.createElement("div");
  wrapper.className = `message-wrapper ${role}`;
  wrapper.id = mid;

  const bubble = document.createElement("div");
  bubble.className = "message-bubble";

  if (role === "user") {
    bubble.innerText = content;
  } else {
    // Assistant responses can contain HTML from markdown parsing
    if (content.includes("fa-spinner")) {
      bubble.innerHTML = content; // Loading state
    } else {
      bubble.innerHTML = parseMarkdown(content);
    }
  }

  wrapper.appendChild(bubble);
  messagesContainer.appendChild(wrapper);
  scrollToBottom();

  if (role === "assistant" && !content.includes("fa-spinner")) {
    // If restoring history, setup badges for citations
    if (trace) {
      // Find citation agent results or compile citations from markdown footnote
      // For restored history, let's extract footnote badges and set them up
      // To make history badges hoverable, we'd need to fetch or parse citations.
      // Let's do a simple parse of references list in the content to populate activeCitations
      reconstructCitationsFromContent(content);
      setupCitationBadgeListeners();
    }
  }

  return mid;
}

function reconstructCitationsFromContent(content) {
  // Basic reconstruction of activeCitations from parsed markdown
  // Footnote lines in references like "[1] **filename.pdf**..."
  // Just a safety measure to make history turns interactive!
  activeCitations = [];
  const lines = content.split("\n");
  lines.forEach((line) => {
    const refMatch = line.match(
      /^\[(\d+)\]\s+\*\*([^*]+)\*\*(?:\s*\(Page\s*(\d+)\))?\s*—\s*(.+)$/i,
    );
    if (refMatch) {
      const id = parseInt(refMatch[1]);
      const source = refMatch[2].trim();
      const page = refMatch[3] ? parseInt(refMatch[3]) : null;
      const snippet = refMatch[4].trim();
      activeCitations.push({
        id,
        source,
        type: source.startsWith("http") ? "web" : "document",
        page,
        title: source,
        snippet,
      });
    }
  });
}

function addWelcomeMessage() {
  messagesContainer.innerHTML = `
        <div class="message-wrapper assistant">
            <div class="message-bubble">
                <h3>Welcome to Multi-Agent RAG!</h3>
                <p style="margin-top: 8px;">
                    This advanced RAG system utilizes LangGraph to orchestrate a team of specialized agents:
                </p>
                <ul style="margin: 10px 0 10px 20px; font-size: 0.85rem; color: var(--text-muted);">
                    <li><strong>Query Analysis Agent</strong>: Identifies search queries and decides between Web vs Document search.</li>
                    <li><strong>Retrieval Agent</strong>: Queries the Web Search and Vector DB MCP Servers.</li>
                    <li><strong>Re-ranking Agent</strong>: Scores retrieved context for precise relevancy.</li>
                    <li><strong>Generation Agent</strong>: Synthesizes draft answers based on validated sources.</li>
                    <li><strong>Citation Agent</strong>: Formulates final responses and removes hallucinated claims.</li>
                </ul>
                <p style="font-size: 0.85rem;">
                    To begin, configure your <strong>Gemini API Key</strong>, upload a few files, and start querying!
                </p>
            </div>
        </div>
    `;
}

// --- Agent Trace Graph & Timeline UI ---
function formatNodeName(node) {
  if (node === "start") return "Orchestrator Start";
  if (node === "query_analysis") return "Query Analyzer";
  if (node === "retrieval") return "Retrieval Agent";
  if (node === "reranking") return "Re-ranking Agent";
  if (node === "generation") return "Generation Agent";
  if (node === "citation") return "Citation Agent";
  if (node === "end") return "Orchestrator End";
  return node;
}

function resetAgentGraph() {
  const nodes = document.querySelectorAll(".graph-node");
  nodes.forEach((n) => {
    n.className = "graph-node";
  });
}

function activateNode(node) {
  const activeEl = document.getElementById(`node-${node}`);
  if (activeEl) {
    // Mark previous nodes as completed if sequential
    const nodesOrder = [
      "start",
      "query_analysis",
      "retrieval",
      "reranking",
      "generation",
      "citation",
      "end",
    ];
    const idx = nodesOrder.indexOf(node);

    for (let i = 0; i < idx; i++) {
      const prevEl = document.getElementById(`node-${nodesOrder[i]}`);
      if (prevEl && !prevEl.classList.contains("completed")) {
        prevEl.className = "graph-node completed";
      }
    }

    activeEl.className = "graph-node active";
  }
}

function completeAllNodes() {
  const nodes = document.querySelectorAll(".graph-node");
  nodes.forEach((n) => {
    n.className = "graph-node completed";
  });
}

function clearTimeline() {
  traceTimeline.innerHTML = `
        <div class="empty-state" style="text-align: center; color: var(--text-dim); font-size: 0.8rem; padding: 40px 0;">
            <i class="fa-solid fa-network-wired" style="font-size: 1.5rem; color: var(--border-glass); display: block; margin-bottom: 8px;"></i>
            Timeline logs will stream here during query execution.
        </div>
    `;
}

function renderTimelineLogs(trace) {
  if (!trace || trace.length === 0) {
    clearTimeline();
    return;
  }

  traceTimeline.innerHTML = "";

  trace.forEach((log, index) => {
    const item = document.createElement("div");
    const isActive = index === trace.length - 1;
    item.className = `trace-log-item ${isActive ? "active" : ""}`;

    // Format ISO timestamp
    const timeStr = log.timestamp
      ? new Date(log.timestamp).toLocaleTimeString()
      : "";

    item.innerHTML = `
            <div class="trace-log-agent">${log.agent}</div>
            <div class="trace-log-message">${log.message}</div>
            <div class="trace-log-time">${timeStr}</div>
        `;
    traceTimeline.appendChild(item);
  });

  // Auto-scroll timeline to bottom
  traceTimeline.scrollTop = traceTimeline.scrollHeight;
}

function startAgentPulse() {
  const dots = activeDots.querySelectorAll(".dot");
  dots.forEach((d) => d.classList.add("active"));
}

function stopAgentPulse() {
  const dots = activeDots.querySelectorAll(".dot");
  dots.forEach((d) => d.classList.remove("active"));
}

function updateTraceComplete(trace) {
  renderTimelineLogs(trace);
  completeAllNodes();
  stopAgentPulse();
}

// --- UI Utilities ---
function scrollToBottom() {
  messagesContainer.scrollTop = messagesContainer.scrollHeight;
}

function showNotification(msg, type = "success") {
  // Basic alert fallback or custom elegant floating notification
  const banner = document.createElement("div");
  banner.style.position = "fixed";
  banner.style.top = "20px";
  banner.style.right = "20px";
  banner.style.padding = "12px 20px";
  banner.style.borderRadius = "8px";
  banner.style.color = "#fff";
  banner.style.fontSize = "0.85rem";
  banner.style.fontWeight = "600";
  banner.style.zIndex = "10000";
  banner.style.boxShadow = "0 10px 25px rgba(0,0,0,0.5)";
  banner.style.transition = "all 0.3s ease";
  banner.style.display = "flex";
  banner.style.alignItems = "center";
  banner.style.gap = "10px";

  if (type === "success") {
    banner.style.background = "rgba(16, 185, 129, 0.95)";
    banner.style.border = "1px solid var(--color-success)";
    banner.innerHTML = `<i class="fa-solid fa-circle-check"></i> ${msg}`;
  } else {
    banner.style.background = "rgba(239, 68, 68, 0.95)";
    banner.style.border = "1px solid var(--color-danger)";
    banner.innerHTML = `<i class="fa-solid fa-circle-exclamation"></i> ${msg}`;
  }

  document.body.appendChild(banner);

  setTimeout(() => {
    banner.style.opacity = "0";
    banner.style.transform = "translateY(-10px)";
    setTimeout(() => banner.remove(), 300);
  }, 3000);
}
