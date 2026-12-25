const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];

const state = {
  sessionId: getSessionId(),
  documents: [],
  health: null,
  stats: null,
  busy: false,
  activeView: "chat",
};

function getSessionId() {
  const saved = localStorage.getItem("zhisu_session_id");
  if (saved) return saved;
  const id = `web_${crypto.randomUUID ? crypto.randomUUID() : `${Date.now()}_${Math.random()}`}`;
  localStorage.setItem("zhisu_session_id", id);
  return id;
}

function escapeHtml(value = "") {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

function formatNumber(value) {
  return new Intl.NumberFormat("zh-CN").format(Number(value || 0));
}

function formatDate(value) {
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return "—";
  return new Intl.DateTimeFormat("zh-CN", {
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
  }).format(date);
}

async function api(path, options = {}) {
  const response = await fetch(path, options);
  const isJson = response.headers.get("content-type")?.includes("application/json");
  const payload = isJson ? await response.json() : null;
  if (!response.ok) {
    throw new Error(payload?.detail || `请求失败（${response.status}）`);
  }
  return response.status === 204 ? null : payload;
}

function toast(message, type = "success") {
  const element = document.createElement("div");
  element.className = `toast ${type === "error" ? "error" : ""}`;
  element.innerHTML = `
    <svg viewBox="0 0 24 24" aria-hidden="true">${
      type === "error"
        ? '<path d="M12 8v5M12 17h0"/><circle cx="12" cy="12" r="9"/>'
        : '<path d="m6 12 4 4 8-8"/><circle cx="12" cy="12" r="9"/>'
    }</svg>
    <span>${escapeHtml(message)}</span>`;
  $("#toast-stack").append(element);
  setTimeout(() => element.remove(), 3800);
}

async function initialize() {
  bindEvents();
  const [healthResult, statsResult] = await Promise.allSettled([
    api("/api/health"),
    api("/api/stats"),
  ]);
  if (healthResult.status === "fulfilled") {
    state.health = healthResult.value;
    const mode = state.health.mode === "ollama" ? "Ollama 模式" : "演示模式";
    $("#mode-pill").textContent = mode;
  } else {
    markOffline();
  }
  if (statsResult.status === "fulfilled") {
    updateStats(statsResult.value);
  }
  restoreHistory();
}

function bindEvents() {
  $("#ask-form").addEventListener("submit", (event) => {
    event.preventDefault();
    askQuestion($("#question-input").value);
  });
  $("#question-input").addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      $("#ask-form").requestSubmit();
    }
  });
  $("#question-input").addEventListener("input", resizeComposer);

  $$(".nav-item").forEach((button) => {
    button.addEventListener("click", () => switchView(button.dataset.view));
  });
  $$("[data-open-library]").forEach((button) => {
    button.addEventListener("click", () => switchView("library"));
  });
  $$(".suggestions button").forEach((button) => {
    button.addEventListener("click", () => askQuestion(button.dataset.question));
  });
  $("#new-chat-btn").addEventListener("click", newChat);
  $("#menu-btn").addEventListener("click", () => toggleMobileMenu(true));
  $("#mobile-scrim").addEventListener("click", () => toggleMobileMenu(false));
  $("#api-docs-btn").addEventListener("click", () => window.open("/api/docs", "_blank"));

  $("#messages").addEventListener("click", handleMessageClick);
  $$("[data-close-dialog]").forEach((button) => {
    button.addEventListener("click", () => button.closest("dialog").close());
  });
  $$(".source-dialog").forEach((dialog) => {
    dialog.addEventListener("click", (event) => {
      if (event.target === dialog) dialog.close();
    });
  });

  $("#browse-btn").addEventListener("click", () => $("#file-input").click());
  $("#upload-trigger").addEventListener("click", () => $("#file-input").click());
  $("#file-input").addEventListener("change", (event) => {
    uploadFiles([...event.target.files]);
    event.target.value = "";
  });
  const dropZone = $("#drop-zone");
  ["dragenter", "dragover"].forEach((name) => {
    dropZone.addEventListener(name, (event) => {
      event.preventDefault();
      dropZone.classList.add("dragging");
    });
  });
  ["dragleave", "drop"].forEach((name) => {
    dropZone.addEventListener(name, (event) => {
      event.preventDefault();
      dropZone.classList.remove("dragging");
    });
  });
  dropZone.addEventListener("drop", (event) => uploadFiles([...event.dataTransfer.files]));
  $("#document-search").addEventListener("input", renderDocuments);
  $("#document-list").addEventListener("click", handleDocumentAction);
}

function markOffline() {
  const chip = $("#status-chip");
  chip.classList.add("error");
  $("b", chip).textContent = "服务不可用";
}

async function refreshStats() {
  try {
    const stats = await api("/api/stats");
    updateStats(stats);
  } catch {
    markOffline();
  }
}

function updateStats(stats) {
  state.stats = stats;
  $("#stat-docs").textContent = formatNumber(stats.documents);
  $("#stat-chunks").textContent = formatNumber(stats.chunks);
  $("#doc-count").textContent = formatNumber(stats.documents);
  $("#library-doc-count").textContent = formatNumber(stats.documents);
  $("#library-chunk-count").textContent = formatNumber(stats.chunks);
  $("#library-query-count").textContent = formatNumber(stats.queries);
  $("#library-latency").textContent = Number(stats.avg_latency_ms || 0).toFixed(0);
}

function toggleMobileMenu(open) {
  $("#sidebar").classList.toggle("open", open);
  $("#mobile-scrim").classList.toggle("open", open);
}

async function switchView(view) {
  if (!["chat", "library"].includes(view)) return;
  state.activeView = view;
  $$(".view").forEach((section) => section.classList.toggle("active", section.id === `${view}-view`));
  $$(".nav-item").forEach((button) => button.classList.toggle("active", button.dataset.view === view));
  $("#page-title").textContent = view === "chat" ? "知识问答" : "知识库";
  toggleMobileMenu(false);
  if (view === "library") await loadLibrary();
}

function resizeComposer() {
  const input = $("#question-input");
  input.style.height = "auto";
  input.style.height = `${Math.min(input.scrollHeight, 130)}px`;
}

async function newChat() {
  if (state.busy) return;
  const oldSession = state.sessionId;
  try {
    await api(`/api/sessions/${encodeURIComponent(oldSession)}`, { method: "DELETE" });
  } catch {
    // A fresh UI session still works even if the ephemeral server restarted.
  }
  state.sessionId = `web_${crypto.randomUUID ? crypto.randomUUID() : `${Date.now()}_${Math.random()}`}`;
  localStorage.setItem("zhisu_session_id", state.sessionId);
  $("#messages").replaceChildren();
  $("#messages").classList.remove("active");
  $("#welcome").hidden = false;
  $("#question-input").value = "";
  resizeComposer();
  switchView("chat");
  toast("已开始新对话");
}

async function restoreHistory() {
  try {
    const history = await api(`/api/sessions/${encodeURIComponent(state.sessionId)}`);
    if (!history.turns.length) return;
    $("#welcome").hidden = true;
    $("#messages").classList.add("active");
    history.turns.forEach((turn) => {
      appendUserMessage(turn.question);
      appendAssistantMessage({
        answer: turn.answer,
        citations: [],
        latency_ms: null,
        stages: [],
      });
    });
    scrollToBottom(false);
  } catch {
    // Restoring display history is optional; the local session id remains valid.
  }
}

async function askQuestion(rawQuestion) {
  const question = rawQuestion.trim();
  if (!question || state.busy) return;
  state.busy = true;
  $("#send-btn").disabled = true;
  $("#question-input").value = "";
  resizeComposer();
  $("#welcome").hidden = true;
  $("#messages").classList.add("active");
  appendUserMessage(question);
  const processing = appendProcessing();
  const stageTimer = animateStages(processing);
  scrollToBottom();

  try {
    const result = await api("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, session_id: state.sessionId }),
    });
    clearInterval(stageTimer);
    processing.remove();
    appendAssistantMessage(result);
    refreshStats();
  } catch (error) {
    clearInterval(stageTimer);
    processing.remove();
    appendAssistantMessage({
      answer: `暂时无法完成检索：${error.message}。请确认服务仍然运行，然后重试。`,
      citations: [],
      latency_ms: null,
      stages: [],
      isError: true,
    });
    toast(error.message, "error");
  } finally {
    state.busy = false;
    $("#send-btn").disabled = false;
    $("#question-input").focus();
    scrollToBottom();
  }
}

function appendUserMessage(text) {
  const element = document.createElement("article");
  element.className = "message user";
  element.innerHTML = `<div class="message-body">${escapeHtml(text)}</div>`;
  $("#messages").append(element);
}

const stageNames = ["意图路由", "问题理解", "混合检索", "精排筛选", "受约束生成"];

function appendProcessing() {
  const element = document.createElement("article");
  element.className = "message assistant";
  element.innerHTML = `
    <div class="avatar">知</div>
    <div class="message-body">
      <div class="processing">
        <div class="processing-head">
          <span class="thinking-dots"><i></i><i></i><i></i></span>
          正在查阅企业知识库
        </div>
        <div class="stage-list">
          ${stageNames.map((name, index) => `<span class="${index === 0 ? "running" : ""}">${name}</span>`).join("")}
        </div>
      </div>
    </div>`;
  $("#messages").append(element);
  return element;
}

function animateStages(processing) {
  let index = 0;
  const stages = $$(".stage-list span", processing);
  return setInterval(() => {
    if (index < stages.length) stages[index].className = "done";
    index += 1;
    if (index < stages.length) stages[index].className = "running";
  }, 420);
}

function appendAssistantMessage(result) {
  const element = document.createElement("article");
  element.className = "message assistant";
  const latency =
    result.latency_ms !== null && result.latency_ms !== undefined
      ? `<span class="latency">${Number(result.latency_ms).toFixed(0)} ms</span>`
      : "";
  const citations = result.citations || [];
  const stages =
    result.stages?.length
      ? `<div class="stage-summary">${result.stages.map((stage) => `${escapeHtml(stage.label)} ${Number(stage.duration_ms).toFixed(0)}ms`).join(" · ")}</div>`
      : "";
  element.innerHTML = `
    <div class="avatar">知</div>
    <div class="message-body">
      <div class="answer-label">
        <strong>${result.isError ? "请求未完成" : "知溯回答"}</strong>
        ${result.route === "chat" ? "<span>直接回复</span>" : "<span>基于企业知识库</span>"}
        ${latency}
      </div>
      ${stages}
      <div class="answer-card">
        <div class="answer-text">${renderAnswer(result.answer)}</div>
        <div class="answer-actions">
          <button type="button" data-copy-answer>
            <svg viewBox="0 0 24 24"><rect x="8" y="8" width="11" height="11" rx="2"/><path d="M16 8V6a2 2 0 0 0-2-2H6a2 2 0 0 0-2 2v8a2 2 0 0 0 2 2h2"/></svg>
            复制回答
          </button>
        </div>
      </div>
      ${renderEvidence(citations)}
    </div>`;
  element.dataset.rawAnswer = result.answer;
  element.dataset.citations = JSON.stringify(citations);
  $("#messages").append(element);
}

function renderAnswer(answer = "") {
  const safe = escapeHtml(answer).replace(/\[(\d+)\]/g, (_, number) => {
    return `<button class="cite" type="button" data-citation="${number}" aria-label="查看引用 ${number}">${number}</button>`;
  });
  return safe
    .split(/\n{2,}/)
    .map((paragraph) => {
      const lines = paragraph.split("\n").map((line) => line.trim()).filter(Boolean);
      if (!lines.length) return "";
      const content = lines
        .map((line) => line.replace(/^[•·-]\s*/, "• "))
        .join("<br>");
      return `<p>${content}</p>`;
    })
    .join("");
}

function renderEvidence(citations) {
  if (!citations.length) return "";
  return `
    <div class="evidence-title"><span>引用来源 · ${citations.length}</span></div>
    <div class="evidence-list">
      ${citations
        .map(
          (citation, index) => `
          <button class="evidence-card" type="button" data-citation="${index + 1}">
            <span class="evidence-number">${index + 1}</span>
            <span class="evidence-main">
              <strong>${escapeHtml(citation.document_title)}</strong>
              <p>${escapeHtml(citation.section || citation.filename)} · ${escapeHtml(citation.snippet)}</p>
            </span>
            <span class="evidence-score">${Math.round(Number(citation.score || 0) * 100)}%</span>
          </button>`,
        )
        .join("")}
    </div>`;
}

function handleMessageClick(event) {
  const citationButton = event.target.closest("[data-citation]");
  if (citationButton) {
    const message = citationButton.closest(".message");
    const citations = JSON.parse(message?.dataset.citations || "[]");
    const citation = citations[Number(citationButton.dataset.citation) - 1];
    if (citation) showSource(citation);
    return;
  }
  const copyButton = event.target.closest("[data-copy-answer]");
  if (copyButton) {
    const message = copyButton.closest(".message");
    navigator.clipboard.writeText(message?.dataset.rawAnswer || "").then(
      () => toast("回答已复制"),
      () => toast("浏览器未允许复制，请手动选择文本", "error"),
    );
  }
}

async function showSource(citation) {
  const dialog = $("#source-dialog");
  $("#source-title").textContent = citation.document_title;
  $("#source-meta").textContent = `${citation.section || "正文"} · ${citation.filename} · 证据相关度 ${Math.round(citation.score * 100)}%`;
  $("#download-link").href = `/api/documents/${encodeURIComponent(citation.document_id)}/source?download=true`;
  $("#source-body").innerHTML = '<div class="source-loading">正在读取原文…</div>';
  dialog.showModal();
  try {
    const content = await api(`/api/documents/${encodeURIComponent(citation.document_id)}/source`);
    const needle = citation.snippet.replace(/^【[^】]+】\s*/, "").slice(0, 260);
    const position = content.indexOf(needle);
    if (position >= 0) {
      const before = content.slice(0, position);
      const matched = content.slice(position, position + needle.length);
      const after = content.slice(position + needle.length);
      $("#source-body").innerHTML = `<div class="source-content">${escapeHtml(before)}<mark>${escapeHtml(matched)}</mark>${escapeHtml(after)}</div>`;
      requestAnimationFrame(() => {
        const mark = $("mark", $("#source-body"));
        if (mark) mark.scrollIntoView({ block: "center", behavior: "smooth" });
      });
    } else {
      $("#source-body").innerHTML = `<div class="source-content">${escapeHtml(content)}</div>`;
    }
  } catch (error) {
    $("#source-body").innerHTML = `<div class="source-loading">${escapeHtml(error.message)}</div>`;
  }
}

function scrollToBottom(smooth = true) {
  const container = $("#chat-scroll");
  requestAnimationFrame(() => {
    container.scrollTo({
      top: container.scrollHeight,
      behavior: smooth ? "smooth" : "auto",
    });
  });
}

async function loadLibrary() {
  try {
    const [documents, stats] = await Promise.all([api("/api/documents"), api("/api/stats")]);
    state.documents = documents;
    updateStats(stats);
    renderDocuments();
  } catch (error) {
    toast(error.message, "error");
  }
}

function renderDocuments() {
  const query = $("#document-search").value.trim().toLowerCase();
  const documents = state.documents.filter((document) => {
    return `${document.title} ${document.filename} ${document.source}`.toLowerCase().includes(query);
  });
  $("#document-caption").textContent = query
    ? `找到 ${documents.length} 份匹配文档`
    : `共 ${state.documents.length} 份文档正在参与检索`;
  $("#empty-library").hidden = documents.length > 0;
  $("#document-list").innerHTML = documents
    .map((document) => {
      const type = document.filename.split(".").pop()?.toUpperCase() || "DOC";
      return `
        <tr>
          <td>
            <div class="doc-title-cell">
              <span class="doc-type">${escapeHtml(type.slice(0, 4))}</span>
              <span><strong>${escapeHtml(document.title)}</strong><small>${escapeHtml(document.filename)}</small></span>
            </div>
          </td>
          <td><span class="source-badge">${document.source.startsWith("seed:") ? "示例库" : "本地上传"}</span></td>
          <td>${formatNumber(document.chunks)}</td>
          <td>${formatDate(document.updated_at)}</td>
          <td>
            <div class="row-actions">
              <button type="button" data-open-doc="${escapeHtml(document.id)}">查看</button>
              <button class="delete" type="button" data-delete-doc="${escapeHtml(document.id)}">删除</button>
            </div>
          </td>
        </tr>`;
    })
    .join("");
}

async function handleDocumentAction(event) {
  const openButton = event.target.closest("[data-open-doc]");
  if (openButton) {
    const document = state.documents.find((item) => item.id === openButton.dataset.openDoc);
    if (!document) return;
    await showSource({
      document_id: document.id,
      document_title: document.title,
      filename: document.filename,
      section: "全文",
      score: 1,
      snippet: "",
    });
    return;
  }
  const deleteButton = event.target.closest("[data-delete-doc]");
  if (!deleteButton) return;
  const document = state.documents.find((item) => item.id === deleteButton.dataset.deleteDoc);
  if (!document) return;
  if (!window.confirm(`确定从知识库删除《${document.title}》？删除后其内容将不再参与检索。`)) return;
  deleteButton.disabled = true;
  try {
    await api(`/api/documents/${encodeURIComponent(document.id)}`, { method: "DELETE" });
    toast("文档已从检索索引移除");
    await loadLibrary();
  } catch (error) {
    deleteButton.disabled = false;
    toast(error.message, "error");
  }
}

async function uploadFiles(files) {
  if (!files.length) return;
  for (const file of files) {
    const form = new FormData();
    form.append("file", file);
    toast(`正在解析 ${file.name}…`);
    try {
      const result = await api("/api/documents/upload", { method: "POST", body: form });
      toast(`${result.title} 已入库，共 ${result.chunks} 个知识片段`);
    } catch (error) {
      toast(`${file.name}：${error.message}`, "error");
    }
  }
  await loadLibrary();
}

document.addEventListener("DOMContentLoaded", initialize);

