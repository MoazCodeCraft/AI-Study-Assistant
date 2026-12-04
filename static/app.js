const state = {
  docs: [],
  selectedDocIds: new Set(),
  apiKey: localStorage.getItem("gemini_api_key") || "",
  envKeyConfigured: false,
  quizState: null,
  flashState: null,
};

const $ = (id) => document.getElementById(id);

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function headersWithKey(extra = {}) {
  const h = { ...extra };
  if (state.apiKey) h["X-Gemini-Api-Key"] = state.apiKey;
  return h;
}

async function apiFetch(url, options = {}) {
  const res = await fetch(url, {
    ...options,
    headers: headersWithKey(options.headers || {}),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.detail || `Request failed (${res.status})`);
  }
  return data;
}

function updateKeyBadge() {
  const badge = $("keyStatusBadge");
  if (state.apiKey) {
    badge.textContent = "Browser key";
    badge.className = "badge badge-ok";
  } else if (state.envKeyConfigured) {
    badge.textContent = ".env key";
    badge.className = "badge badge-ok";
  } else {
    badge.textContent = "Key needed";
    badge.className = "badge badge-warn";
  }
}

function updateScopePill() {
  const pill = $("scopePill");
  if (state.docs.length === 0) {
    pill.textContent = "Scope: No files";
  } else if (state.selectedDocIds.size === 0 || state.selectedDocIds.size === state.docs.length) {
    pill.textContent = `Scope: All ${state.docs.length} file(s)`;
  } else {
    pill.textContent = `Scope: ${state.selectedDocIds.size} of ${state.docs.length} file(s)`;
  }
}

function getScopedDocIds() {
  if (state.selectedDocIds.size === 0 || state.selectedDocIds.size === state.docs.length) {
    return null;
  }
  return Array.from(state.selectedDocIds);
}

function selectedModel() {
  return $("modelSelect").value || null;
}

async function loadHealthAndModels() {
  try {
    const health = await apiFetch("/api/health");
    state.envKeyConfigured = health.api_key_configured;
    updateKeyBadge();

    const mData = await apiFetch("/api/models");
    const select = $("modelSelect");
    select.innerHTML = "";
    const models = mData.models?.length ? mData.models : [health.generation_model];
    for (const m of models) {
      const opt = document.createElement("option");
      opt.value = m;
      opt.textContent = m;
      if (m === (mData.default || health.generation_model)) opt.selected = true;
      select.appendChild(opt);
    }
  } catch (err) {
    console.error(err);
  }
}

async function loadDocuments() {
  const docs = await apiFetch("/api/documents");
  state.docs = docs;
  const validIds = new Set(docs.map((d) => d.id));
  for (const id of Array.from(state.selectedDocIds)) {
    if (!validIds.has(id)) state.selectedDocIds.delete(id);
  }
  if (state.selectedDocIds.size === 0) {
    docs.forEach((d) => state.selectedDocIds.add(d.id));
  }
  renderDocuments();
}

function renderDocuments() {
  $("docCount").textContent = String(state.docs.length);
  const list = $("docList");
  if (state.docs.length === 0) {
    list.innerHTML = `<div class="empty-state">No materials uploaded yet.</div>`;
    updateScopePill();
    return;
  }

  list.innerHTML = "";
  for (const doc of state.docs) {
    const row = document.createElement("div");
    row.className = "doc-item";

    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.checked = state.selectedDocIds.has(doc.id);
    cb.addEventListener("change", () => {
      if (cb.checked) state.selectedDocIds.add(doc.id);
      else state.selectedDocIds.delete(doc.id);
      updateScopePill();
    });

    const meta = document.createElement("div");
    meta.className = "doc-meta";
    meta.innerHTML = `
      <div class="doc-name" title="${escapeHtml(doc.filename)}">${escapeHtml(doc.filename)}</div>
      <div class="doc-stats">${escapeHtml(doc.file_type.toUpperCase())} · ${doc.num_pages} pg · ${doc.num_chunks} chunks</div>
    `;

    const delBtn = document.createElement("button");
    delBtn.className = "doc-del";
    delBtn.title = "Delete document";
    delBtn.textContent = "✕";
    delBtn.addEventListener("click", async () => {
      try {
        await apiFetch(`/api/documents/${doc.id}`, { method: "DELETE" });
        state.selectedDocIds.delete(doc.id);
        await loadDocuments();
      } catch (err) {
        alert(err.message);
      }
    });

    row.append(cb, meta, delBtn);
    list.appendChild(row);
  }
  updateScopePill();
}

async function uploadFiles(files) {
  const statusEl = $("uploadStatus");
  for (const file of files) {
    statusEl.className = "status-line";
    statusEl.textContent = `Indexing ${file.name} (chunking + Gemini embeddings)...`;
    const form = new FormData();
    form.append("file", file);
    try {
      const res = await apiFetch("/api/documents/upload", {
        method: "POST",
        body: form,
      });
      state.selectedDocIds.add(res.document.id);
      statusEl.className = "status-line ok";
      statusEl.textContent = res.deduplicated
        ? `Already indexed: ${res.document.filename}`
        : `Indexed ${res.document.filename} (${res.document.num_chunks} chunks)`;
      await loadDocuments();
    } catch (err) {
      statusEl.className = "status-line error";
      statusEl.textContent = err.message;
    }
  }
}

function renderCitationsBlock(citations) {
  if (!citations || citations.length === 0) return "";
  const cards = citations
    .map(
      (c) => `
      <div class="citation-card">
        <div class="citation-head">${escapeHtml(c.filename)} · p. ${c.page}${c.section ? ` · ${escapeHtml(c.section)}` : ""}</div>
        <div class="citation-excerpt">${escapeHtml(c.excerpt)}</div>
      </div>`
    )
    .join("");
  return `
    <details class="citations-details">
      <summary>Sources (${citations.length} retrieved chunks)</summary>
      <div class="citations-grid">${cards}</div>
    </details>
  `;
}

function appendChatMessage(role, htmlBody, metaText = "") {
  const box = $("chatMessages");
  const welcome = box.querySelector(".welcome-card");
  if (welcome) welcome.remove();

  const msg = document.createElement("div");
  msg.className = `msg ${role === "user" ? "msg-user" : "msg-ai"}`;
  msg.innerHTML = `
    ${metaText ? `<div class="msg-meta">${metaText}</div>` : ""}
    <div class="msg-body">${htmlBody}</div>
  `;
  box.appendChild(msg);
  box.scrollTop = box.scrollHeight;
  return msg;
}

async function askQuestion(question) {
  const q = question.trim();
  if (!q) return;
  const btn = $("qaSubmitBtn");
  btn.disabled = true;
  appendChatMessage("user", escapeHtml(q), "<span>You</span>");
  const pending = appendChatMessage("ai", "Searching notes...", "<span>AI Study Assistant</span>");
  const chatBox = $("chatMessages");

  try {
    const res = await fetch("/api/ask/stream", {
      method: "POST",
      headers: headersWithKey({ "Content-Type": "application/json" }),
      body: JSON.stringify({
        question: q,
        doc_ids: getScopedDocIds(),
        model: selectedModel(),
      }),
    });

    if (!res.ok || !res.body) {
      const errData = await res.json().catch(() => ({}));
      throw new Error(errData.detail || `Request failed (${res.status})`);
    }

    pending.innerHTML = `
      <div class="msg-meta"><span class="meta-label">AI Study Assistant</span><span class="badge badge-warn">Streaming...</span></div>
      <div class="msg-body"></div>
      <div class="msg-citations"></div>
    `;
    const metaLabelEl = pending.querySelector(".meta-label");
    const badgeEl = pending.querySelector(".badge");
    const bodyEl = pending.querySelector(".msg-body");
    const citEl = pending.querySelector(".msg-citations");

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let answerText = "";

    const handleSseBlock = (block) => {
      let eventType = "message";
      const dataLines = [];
      for (const line of block.split(/\r?\n/)) {
        if (line.startsWith("event:")) eventType = line.slice(6).trim();
        else if (line.startsWith("data:")) dataLines.push(line.slice(5).trim());
      }
      if (!dataLines.length) return;
      const payload = JSON.parse(dataLines.join("\n"));

      if (eventType === "meta") {
        metaLabelEl.textContent = `AI Study Assistant · ${payload.model_used}`;
        citEl.innerHTML = renderCitationsBlock(payload.citations);
      } else if (eventType === "delta") {
        answerText += payload.text;
        bodyEl.textContent = answerText;
        chatBox.scrollTop = chatBox.scrollHeight;
      } else if (eventType === "done") {
        if (payload.grounded) {
          badgeEl.textContent = "Grounded";
          badgeEl.className = "badge badge-ok";
        } else {
          badgeEl.textContent = "Not found in notes";
          badgeEl.className = "badge badge-warn";
        }
      } else if (eventType === "error") {
        throw new Error(payload.detail || "Streaming error");
      }
    };

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const blocks = buffer.split(/\r?\n\r?\n/);
      buffer = blocks.pop() || "";
      for (const block of blocks) {
        if (block.trim()) handleSseBlock(block);
      }
    }
    if (buffer.trim()) handleSseBlock(buffer);
    if (!answerText.trim()) {
      bodyEl.textContent = "No response text received.";
    }
  } catch (err) {
    pending.innerHTML = `<div class="msg-meta"><span>Error</span></div><div class="msg-body" style="color:var(--err)">${escapeHtml(err.message)}</div>`;
  } finally {
    btn.disabled = false;
    chatBox.scrollTop = chatBox.scrollHeight;
  }
}

async function generateSummary() {
  const out = $("summaryOutput");
  const btn = $("genSummaryBtn");
  btn.disabled = true;
  out.innerHTML = `<div class="empty-card">Generating grounded study summary...</div>`;
  try {
    const res = await apiFetch("/api/summary", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        doc_ids: getScopedDocIds(),
        topic: $("summaryTopic").value,
        detail_level: $("summaryDetail").value,
        model: selectedModel(),
      }),
    });
    const s = res.summary;
    const mdText = [
      `# ${s.title}`,
      "",
      s.overview,
      "",
      "## Key Concepts",
      ...s.key_concepts.map((c) => `- ${c}`),
      "",
      ...s.detailed_sections.flatMap((sec) => [`## ${sec.heading}`, sec.content, ""]),
      "## Study Takeaways",
      ...s.study_takeaways.map((t) => `- ${t}`),
    ].join("\n");

    out.innerHTML = `
      <div class="study-card">
        <div class="study-card-head">
          <h2>${escapeHtml(s.title)}</h2>
          <button id="copySummaryBtn" class="btn btn-sm" type="button">Copy Markdown</button>
        </div>
        <p>${escapeHtml(s.overview)}</p>
        <div class="concept-pills">
          ${s.key_concepts.map((c) => `<span class="concept-pill">${escapeHtml(c)}</span>`).join("")}
        </div>
        ${s.detailed_sections
          .map(
            (sec) => `
            <div class="section-block">
              <h3>${escapeHtml(sec.heading)}</h3>
              <p>${escapeHtml(sec.content)}</p>
            </div>`
          )
          .join("")}
        <div class="section-block">
          <h3>Study Takeaways</h3>
          <ul>${s.study_takeaways.map((t) => `<li>${escapeHtml(t)}</li>`).join("")}</ul>
        </div>
        ${renderCitationsBlock(res.citations)}
      </div>
    `;
    $("copySummaryBtn").addEventListener("click", async () => {
      await navigator.clipboard.writeText(mdText);
      $("copySummaryBtn").textContent = "Copied!";
      setTimeout(() => ($("copySummaryBtn").textContent = "Copy Markdown"), 1500);
    });
  } catch (err) {
    out.innerHTML = `<div class="empty-card" style="color:var(--err)">${escapeHtml(err.message)}</div>`;
  } finally {
    btn.disabled = false;
  }
}

function renderQuiz() {
  const out = $("quizOutput");
  const { quiz, answers, citations, model_used } = state.quizState;
  const total = quiz.questions.length;
  const answeredCount = Object.keys(answers).length;
  const correctCount = quiz.questions.filter((q) => answers[q.id] === q.correct_index).length;

  out.innerHTML = `
    <div class="quiz-score-bar">
      <div><strong>${escapeHtml(quiz.title)}</strong> · <span class="hint-text">${escapeHtml(model_used)}</span></div>
      <div>Score: <strong>${correctCount}/${total}</strong> (${answeredCount}/${total} answered)
        <button id="resetQuizBtn" class="btn btn-sm" style="margin-left:8px" type="button">Reset</button>
      </div>
    </div>
  `;

  for (const q of quiz.questions) {
    const picked = answers[q.id];
    const isAnswered = picked !== undefined;
    const card = document.createElement("div");
    card.className = "quiz-q";
    card.innerHTML = `<div class="quiz-q-title">${q.id}. ${escapeHtml(q.question)}</div>`;

    const opts = document.createElement("div");
    opts.className = "quiz-options";
    q.options.forEach((optText, idx) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "quiz-opt";
      btn.textContent = `${String.fromCharCode(65 + idx)}. ${optText}`;
      btn.disabled = isAnswered;
      if (isAnswered) {
        if (idx === q.correct_index) btn.classList.add("correct");
        else if (idx === picked) btn.classList.add("wrong");
      }
      btn.addEventListener("click", () => {
        state.quizState.answers[q.id] = idx;
        renderQuiz();
      });
      opts.appendChild(btn);
    });
    card.appendChild(opts);

    if (isAnswered) {
      const exp = document.createElement("div");
      exp.className = "quiz-exp";
      exp.innerHTML = `<strong>Explanation:</strong> ${escapeHtml(q.explanation)}<br><em>Source: ${escapeHtml(q.source_hint)}</em>`;
      card.appendChild(exp);
    }
    out.appendChild(card);
  }

  if (citations?.length) {
    const citWrap = document.createElement("div");
    citWrap.className = "study-card";
    citWrap.innerHTML = renderCitationsBlock(citations);
    out.appendChild(citWrap);
  }

  $("resetQuizBtn").addEventListener("click", () => {
    state.quizState.answers = {};
    renderQuiz();
  });
}

async function generateQuiz() {
  const out = $("quizOutput");
  const btn = $("genQuizBtn");
  btn.disabled = true;
  out.innerHTML = `<div class="empty-card">Generating practice quiz grounded in your materials...</div>`;
  try {
    const res = await apiFetch("/api/quiz", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        doc_ids: getScopedDocIds(),
        topic: $("quizTopic").value,
        num_questions: Number($("quizCount").value),
        difficulty: $("quizDifficulty").value,
        model: selectedModel(),
      }),
    });
    state.quizState = { quiz: res.quiz, answers: {}, citations: res.citations, model_used: res.model_used };
    renderQuiz();
  } catch (err) {
    out.innerHTML = `<div class="empty-card" style="color:var(--err)">${escapeHtml(err.message)}</div>`;
  } finally {
    btn.disabled = false;
  }
}

function renderFlashcards() {
  const out = $("flashOutput");
  const { deck, index, flipped, known, showHint, citations } = state.flashState;
  const card = deck.cards[index];

  out.innerHTML = `
    <div class="quiz-score-bar">
      <div><strong>${escapeHtml(deck.title)}</strong></div>
      <div>Card ${index + 1} / ${deck.cards.length} · Mastered: <strong>${known.size}/${deck.cards.length}</strong></div>
    </div>
    <div class="flashcard-stage">
      <div class="flashcard-wrap">
        <div id="flashCardEl" class="flashcard ${flipped ? "flipped" : ""}">
          <div class="flash-face">
            <div class="flash-label">Front · Question / Term</div>
            <div class="flash-content">${escapeHtml(card.front)}</div>
            <div class="flash-footer">
              <span>${showHint && card.hint ? `Hint: ${escapeHtml(card.hint)}` : "Click card to flip"}</span>
              <span>${escapeHtml(card.source_hint || "")}</span>
            </div>
          </div>
          <div class="flash-face flash-back">
            <div class="flash-label">Back · Grounded Answer</div>
            <div class="flash-content">${escapeHtml(card.back)}</div>
            <div class="flash-footer">
              <span>${known.has(card.id) ? "✓ Marked mastered" : "Click card to flip back"}</span>
              <span>${escapeHtml(card.source_hint || "")}</span>
            </div>
          </div>
        </div>
      </div>
      <div class="flash-controls">
        <button id="prevCardBtn" class="btn" type="button" ${index === 0 ? "disabled" : ""}>← Prev</button>
        <button id="hintCardBtn" class="btn" type="button">${showHint ? "Hide Hint" : "Show Hint"}</button>
        <button id="masterCardBtn" class="btn btn-primary" type="button">${known.has(card.id) ? "Unmark Mastered" : "Mark Mastered ✓"}</button>
        <button id="nextCardBtn" class="btn" type="button" ${index === deck.cards.length - 1 ? "disabled" : ""}>Next →</button>
      </div>
    </div>
    <div class="study-card">${renderCitationsBlock(citations)}</div>
  `;

  $("flashCardEl").addEventListener("click", () => {
    state.flashState.flipped = !state.flashState.flipped;
    renderFlashcards();
  });
  $("prevCardBtn").addEventListener("click", () => {
    state.flashState.index = Math.max(0, state.flashState.index - 1);
    state.flashState.flipped = false;
    state.flashState.showHint = false;
    renderFlashcards();
  });
  $("nextCardBtn").addEventListener("click", () => {
    state.flashState.index = Math.min(deck.cards.length - 1, state.flashState.index + 1);
    state.flashState.flipped = false;
    state.flashState.showHint = false;
    renderFlashcards();
  });
  $("hintCardBtn").addEventListener("click", () => {
    state.flashState.showHint = !state.flashState.showHint;
    renderFlashcards();
  });
  $("masterCardBtn").addEventListener("click", () => {
    if (known.has(card.id)) known.delete(card.id);
    else known.add(card.id);
    renderFlashcards();
  });
}

async function generateFlashcards() {
  const out = $("flashOutput");
  const btn = $("genFlashBtn");
  btn.disabled = true;
  out.innerHTML = `<div class="empty-card">Generating flashcards from your study materials...</div>`;
  try {
    const res = await apiFetch("/api/flashcards", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        doc_ids: getScopedDocIds(),
        topic: $("flashTopic").value,
        num_cards: Number($("flashCount").value),
        model: selectedModel(),
      }),
    });
    state.flashState = {
      deck: res.deck,
      index: 0,
      flipped: false,
      showHint: false,
      known: new Set(),
      citations: res.citations,
    };
    renderFlashcards();
  } catch (err) {
    out.innerHTML = `<div class="empty-card" style="color:var(--err)">${escapeHtml(err.message)}</div>`;
  } finally {
    btn.disabled = false;
  }
}

function initEvents() {
  $("apiKeyInput").value = state.apiKey;
  $("saveKeyBtn").addEventListener("click", async () => {
    state.apiKey = $("apiKeyInput").value.trim();
    if (state.apiKey) localStorage.setItem("gemini_api_key", state.apiKey);
    else localStorage.removeItem("gemini_api_key");
    updateKeyBadge();
    await loadHealthAndModels();
  });

  // Tabs
  document.querySelectorAll(".tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach((t) => t.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      tab.classList.add("active");
      $(`tab-${tab.dataset.tab}`).classList.add("active");
    });
  });

  // Dropzone
  const dz = $("dropZone");
  const fi = $("fileInput");
  dz.addEventListener("click", () => fi.click());
  dz.addEventListener("dragover", (e) => {
    e.preventDefault();
    dz.classList.add("drag-over");
  });
  dz.addEventListener("dragleave", () => dz.classList.remove("drag-over"));
  dz.addEventListener("drop", (e) => {
    e.preventDefault();
    dz.classList.remove("drag-over");
    if (e.dataTransfer?.files?.length) uploadFiles(e.dataTransfer.files);
  });
  fi.addEventListener("change", () => {
    if (fi.files?.length) uploadFiles(fi.files);
    fi.value = "";
  });

  $("toggleAllDocsBtn").addEventListener("click", () => {
    if (state.selectedDocIds.size === state.docs.length) {
      state.selectedDocIds.clear();
    } else {
      state.docs.forEach((d) => state.selectedDocIds.add(d.id));
    }
    renderDocuments();
  });

  // Q&A
  $("qaForm").addEventListener("submit", (e) => {
    e.preventDefault();
    const val = $("qaInput").value;
    $("qaInput").value = "";
    askQuestion(val);
  });
  $("qaInput").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      $("qaForm").dispatchEvent(new Event("submit"));
    }
  });
  document.querySelectorAll(".chip").forEach((chip) => {
    chip.addEventListener("click", () => askQuestion(chip.textContent));
  });

  $("genSummaryBtn").addEventListener("click", generateSummary);
  $("genQuizBtn").addEventListener("click", generateQuiz);
  $("genFlashBtn").addEventListener("click", generateFlashcards);
}

(async function bootstrap() {
  initEvents();
  await loadHealthAndModels();
  await loadDocuments();
})();
