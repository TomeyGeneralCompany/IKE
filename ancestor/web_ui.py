"""Tomey General Company, LLC — IKE Sovereign Web Studio (White Edition).

Zero-dependency local HTTP + Server-Sent Events streaming server built on Python stdlib
and FatherSonRuntime. Matches the WALT / MAVIS / LOTUS / Book Studio geometry and brand
identity (Crimson #c9031e + Teal #00beb6) on a crisp white (#FFFFFF) canvas.

Launch locally:
    python -m ancestor.web_ui --model ike-sovereign.ike [--int8] [--port 8770]
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, is_dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import time
from urllib.parse import parse_qs, unquote, urlparse

from .governance import Constitution
from .library_catalog import list_catalog, read_work
from .public_library import PUBLISHED_SOURCES
from .public_training_setup import OWNER_THREE_AXIOMS

BRAND_DIR = Path(__file__).resolve().parent / "brand"

IKE_STUDIO_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>IKE — Tomey General Company, LLC</title>
  <style>
    :root {
      --bg: #ffffff;
      --surface: #f8fafc;
      --surface-elevated: #ffffff;
      --ink: #0f172a;
      --ink-muted: #475569;
      --ink-subtle: #64748b;
      --border: #e2e8f0;
      --border-strong: #cbd5e1;
      --crimson: #c9031e;
      --crimson-dark: #a20218;
      --teal: #00beb6;
      --teal-hover: #009f99;
      --teal-active: #008a84;
      --teal-tint: #f0fdfa;
      --border-aqua: #00c4bf;
      --green: #16a34a;
      --amber: #d97706;
      --red: #dc2626;
      --white: #ffffff;
      --font-sans: "Plus Jakarta Sans", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
      --font-mono: "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    }

    * { box-sizing: border-box; }

    html, body {
      margin: 0;
      padding: 0;
      background: var(--bg);
      color: var(--ink);
      font-family: var(--font-sans);
      -webkit-font-smoothing: antialiased;
    }

    .shell {
      display: grid;
      grid-template-columns: 233px minmax(0, 1fr);
      gap: 24px;
      max-width: 1462px;
      margin: 0 auto;
      padding: 18px 22px 44px;
      min-height: 100vh;
    }

    /* Sidebar — exact WALT / MAVIS / LOTUS geometry on white canvas */
    .sidebar {
      display: flex;
      flex-direction: column;
      gap: 14px;
    }

    .brand-card {
      background: var(--crimson);
      border: 3px solid var(--border-aqua);
      border-radius: 15px;
      height: 145px;
      display: flex;
      align-items: center;
      justify-content: center;
      padding: 12px;
      overflow: hidden;
    }

    .brand-card img {
      max-width: 100%;
      max-height: 118px;
      object-fit: contain;
      display: block;
    }

    .nav-list {
      display: flex;
      flex-direction: column;
      gap: 10px;
    }

    .nav-btn {
      width: 100%;
      text-align: left;
      background: var(--teal);
      color: var(--white);
      border: none;
      border-radius: 13px;
      font-family: var(--font-sans);
      font-size: 16px;
      font-weight: 700;
      padding: 15px 18px;
      cursor: pointer;
      transition: background 0.14s ease, box-shadow 0.14s ease;
      letter-spacing: 0.15px;
      white-space: nowrap;
    }

    .nav-btn:hover { background: var(--teal-hover); }
    .nav-btn.active {
      background: var(--teal-active);
      box-shadow: 0 0 0 2px var(--ink) inset;
    }

    .rail-box {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 13px;
      padding: 14px;
      display: flex;
      flex-direction: column;
      gap: 10px;
    }

    .rail-box-title {
      font-size: 13px;
      font-weight: 700;
      color: var(--ink);
    }

    .rail-select {
      width: 100%;
      padding: 9px 10px;
      border-radius: 8px;
      border: 1px solid var(--border-strong);
      background: var(--white);
      color: var(--ink);
      font-family: var(--font-sans);
      font-size: 13.5px;
      font-weight: 600;
    }

    .sidebar-meta {
      font-size: 12.5px;
      line-height: 1.55;
      color: var(--ink-muted);
      font-variant-numeric: tabular-nums;
    }

    .sidebar-meta strong {
      color: var(--ink);
      font-weight: 700;
    }

    /* Main Workspace */
    .workspace {
      display: flex;
      flex-direction: column;
      gap: 20px;
      min-width: 0;
    }

    .hero-header {
      min-height: 145px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 18px;
      padding: 4px 6px 14px;
      border-bottom: 2px solid var(--border);
    }

    .hero-left {
      display: flex;
      align-items: center;
      gap: 20px;
      min-width: 0;
    }

    .separator {
      height: 92px;
      border-left: 3px solid var(--crimson);
      flex-shrink: 0;
    }

    .hero-titles {
      display: flex;
      flex-direction: column;
      gap: 6px;
      min-width: 0;
    }

    .hero-titles strong {
      font-size: 56px;
      font-weight: 800;
      line-height: 0.96;
      letter-spacing: -0.02em;
      color: var(--ink);
    }

    .hero-titles span {
      font-size: 14.5px;
      font-weight: 500;
      color: var(--ink-muted);
    }

    .seal-box {
      flex-shrink: 0;
      display: flex;
      align-items: center;
      justify-content: center;
    }

    .seal-box img {
      width: 92px;
      height: 92px;
      object-fit: contain;
      display: block;
    }

    .tab-pane {
      display: none;
      flex-direction: column;
      gap: 18px;
    }

    .tab-pane.active { display: flex; }

    .panel {
      background: var(--surface-elevated);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 20px;
      display: flex;
      flex-direction: column;
      gap: 14px;
    }

    .panel-head {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      flex-wrap: wrap;
      border-bottom: 1px solid var(--border);
      padding-bottom: 12px;
    }

    .panel-head h2 {
      margin: 0;
      font-size: 19px;
      font-weight: 700;
      color: var(--ink);
    }

    .panel-meta {
      font-size: 13px;
      color: var(--ink-subtle);
      font-variant-numeric: tabular-nums;
    }

    /* Chat Studio */
    .chat-log {
      display: flex;
      flex-direction: column;
      gap: 14px;
      min-height: 380px;
      max-height: 58vh;
      overflow-y: auto;
      padding-right: 4px;
    }

    .msg {
      border-radius: 10px;
      padding: 14px 16px;
      line-height: 1.62;
      font-size: 15px;
      border: 1px solid var(--border);
    }

    .msg.user {
      background: var(--teal-tint);
      border-color: rgba(0, 190, 182, 0.35);
      align-self: flex-end;
      max-width: 82%;
    }

    .msg.son {
      background: var(--surface);
      align-self: stretch;
    }

    .msg-head {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      margin-bottom: 6px;
      font-size: 12.5px;
      color: var(--ink-subtle);
      font-variant-numeric: tabular-nums;
    }

    .msg-head strong {
      color: var(--ink);
      font-weight: 700;
    }

    .msg-body {
      white-space: pre-wrap;
      overflow-wrap: anywhere;
      color: var(--ink);
    }

    .msg-body pre {
      background: #0f172a;
      color: #f8fafc;
      padding: 12px 14px;
      border-radius: 8px;
      overflow-x: auto;
      font-family: var(--font-mono);
      font-size: 13.5px;
      line-height: 1.5;
      margin: 8px 0 4px;
    }

    .composer {
      display: flex;
      flex-direction: column;
      gap: 10px;
      border-top: 1px solid var(--border);
      padding-top: 14px;
    }

    .composer textarea {
      width: 100%;
      min-height: 82px;
      resize: vertical;
      padding: 12px 14px;
      border-radius: 10px;
      border: 1.5px solid var(--border-strong);
      background: var(--white);
      color: var(--ink);
      font-family: var(--font-sans);
      font-size: 15px;
      line-height: 1.5;
    }

    .composer textarea:focus {
      outline: none;
      border-color: var(--teal);
      box-shadow: 0 0 0 3px rgba(0, 190, 182, 0.16);
    }

    .composer-bar {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      flex-wrap: wrap;
    }

    .quick-prompts {
      display: flex;
      align-items: center;
      gap: 8px;
      flex-wrap: wrap;
    }

    .btn {
      font-family: var(--font-sans);
      font-size: 13.5px;
      font-weight: 700;
      padding: 9px 16px;
      border-radius: 8px;
      border: 1px solid transparent;
      cursor: pointer;
      transition: background 0.14s ease, border-color 0.14s ease;
      white-space: nowrap;
    }

    .btn-primary {
      background: var(--crimson);
      color: var(--white);
    }
    .btn-primary:hover { background: var(--crimson-dark); }
    .btn-primary:disabled { opacity: 0.5; cursor: not-allowed; }

    .btn-teal {
      background: var(--teal);
      color: var(--white);
    }
    .btn-teal:hover { background: var(--teal-hover); }

    .btn-ghost {
      background: var(--white);
      color: var(--ink);
      border-color: var(--border-strong);
    }
    .btn-ghost:hover {
      background: var(--surface);
      border-color: var(--ink-subtle);
    }

    /* Tables & Metrics */
    .stat-strip {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 14px;
    }

    .stat-cell {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 14px 16px;
    }

    .stat-label {
      font-size: 12.5px;
      color: var(--ink-subtle);
      margin-bottom: 4px;
    }

    .stat-val {
      font-family: var(--font-mono);
      font-size: 20px;
      font-weight: 700;
      color: var(--ink);
      font-variant-numeric: tabular-nums;
    }

    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 14px;
    }

    th, td {
      text-align: left;
      padding: 10px 12px;
      border-bottom: 1px solid var(--border);
      vertical-align: top;
    }

    th {
      font-size: 12.5px;
      font-weight: 700;
      color: var(--ink-subtle);
      background: var(--surface);
    }

    .pass-txt { color: var(--green); font-weight: 700; }
    .fail-txt { color: var(--red); font-weight: 700; }
    .mono { font-family: var(--font-mono); font-size: 13px; }

    .empty-state {
      padding: 28px 16px;
      text-align: center;
      color: var(--ink-muted);
      font-size: 14.5px;
    }

    @media (max-width: 900px) {
      .shell { grid-template-columns: 1fr; }
      .stat-strip { grid-template-columns: repeat(2, minmax(0, 1fr)); }
      .hero-titles strong { font-size: 40px; }
    }
  </style>
</head>
<body>
  <div class="shell">
    <aside class="sidebar">
      <div class="brand-card">
        <img src="/brand/logo.png" alt="Tomey General Company, LLC" />
      </div>

      <nav class="nav-list" aria-label="Primary navigation">
        <button class="nav-btn active" data-tab="chat">Chat Studio</button>
        <button class="nav-btn" data-tab="exam">Capability Exam</button>
        <button class="nav-btn" data-tab="library">Library</button>
        <button class="nav-btn" data-tab="memory">Memory &amp; Tools</button>
        <button class="nav-btn" data-tab="engine">Model &amp; Engine</button>
      </nav>

      <div class="rail-box">
        <label><input type="checkbox" id="online" checked> Automatic web research</label>
        <div class="sidebar-meta">Search terms go to public sites. Use /offline for a local answer.</div>
        <div class="sidebar-meta" id="sidebar-model-meta">
          Loading engine info...
        </div>
      </div>
    </aside>

    <div class="workspace">
      <header class="hero-header">
        <div class="hero-left">
          <span class="separator" aria-hidden="true"></span>
          <div class="hero-titles">
            <strong>IKE</strong>
            <span>Sovereign Local Neural Intelligence · Tomey General Company, LLC</span>
          </div>
        </div>
        <div class="seal-box">
          <img src="/brand/seal.png" alt="Official Seal of Quality — Tomey General Company, LLC" />
        </div>
      </header>

      <!-- TAB 1: CHAT STUDIO -->
      <section class="tab-pane active" id="tab-chat">
        <div class="panel">
          <div class="panel-head">
            <h2>Father-Son Streaming Console</h2>
            <div class="row">
              <span class="panel-meta" id="chat-meta">Ready</span>
              <button class="btn btn-ghost" id="clear-chat-btn" type="button">Clear</button>
            </div>
          </div>

          <div class="chat-log" id="chat-log">
            <div class="empty-state" id="chat-empty">
              Ask IKE in plain English, test Python code, or verify math directly against your local <code>.ike</code> weights.
            </div>
          </div>

          <details id="workers-panel" style="margin:0 0 10px 0;border:1px solid var(--border);border-radius:8px;padding:8px 12px;background:#fafbfc;" hidden>
            <summary style="cursor:pointer;font-weight:700;font-size:0.9rem;">Workers <span id="workers-summary" class="panel-meta mono"></span></summary>
            <div id="workers-log" class="mono" style="margin-top:8px;font-size:0.82rem;max-height:180px;overflow-y:auto;line-height:1.5;"></div>
          </details>

          <form class="composer" id="chat-form">
            <textarea id="prompt-input" placeholder="Talk with IKE, /agent <task>, /remember <fact>, /memory, /run <python>, /calc <expr>, or /mode chat"></textarea>
            <div class="composer-bar">
              <div class="quick-prompts">
                <button class="btn btn-ghost quick-btn" type="button" data-prompt="State the three governing imperatives.">Three Imperatives</button>
                <button class="btn btn-ghost quick-btn" type="button" data-prompt="Write a Python function `fib(n)` that returns the nth Fibonacci number (with fib(0)=0, fib(1)=1). Return only the Python code.">Test Python Code</button>
                <button class="btn btn-ghost quick-btn" type="button" data-prompt="Give only the number: 47 plus 38 equals">Test Math</button>
                <button class="btn btn-ghost quick-btn" type="button" data-prompt="Why can no central planner replace a free system of voluntary exchange after the Fall?">Voluntary Exchange</button>
              </div>
              <button class="btn btn-primary" id="send-btn" type="submit">Send to IKE</button>
            </div>
          </form>
        </div>
      </section>

      <!-- TAB 2: CAPABILITY EXAM -->
      <section class="tab-pane" id="tab-exam">
        <div class="stat-strip" id="exam-stats"></div>
        <div class="panel">
          <div class="panel-head">
            <h2>Unseen Code, Math &amp; English Verification</h2>
            <button class="btn btn-teal" id="run-live-exam-btn" type="button">Run Live Exam</button>
          </div>
          <div id="exam-tables">
            <div class="empty-state">Loading verified exam artifacts...</div>
          </div>
        </div>
      </section>

      <!-- TAB 3: LIBRARY (READ-ONLY) -->
      <section class="tab-pane" id="tab-library">
        <div class="panel">
          <div class="panel-head">
            <h2>Reference Library</h2>
            <span class="panel-meta" id="lib-count"></span>
          </div>
          <div class="row" style="gap:8px;flex-wrap:wrap;margin-bottom:12px;">
            <input id="lib-filter-q" type="text" placeholder="Filter titles or categories..." style="flex:1;min-width:180px;padding:8px 10px;border:1px solid var(--border);border-radius:8px;" />
            <select id="lib-cat-select" style="padding:8px 10px;border:1px solid var(--border);border-radius:8px;">
              <option value="">All categories</option>
            </select>
          </div>
          <div id="lib-body"></div>
        </div>
        <div class="panel" id="lib-reader-panel" style="display:none;">
          <div class="panel-head">
            <h2 id="lib-reader-title">Reader</h2>
            <span class="panel-meta mono" id="lib-reader-meta"></span>
          </div>
          <div class="row" style="gap:8px;margin-bottom:10px;flex-wrap:wrap;">
            <input id="lib-reader-q" type="text" placeholder="Search inside this work..." style="flex:1;min-width:180px;padding:8px 10px;border:1px solid var(--border);border-radius:8px;" />
            <button class="btn btn-ghost" id="lib-reader-search" type="button">Search</button>
            <button class="btn btn-ghost" id="lib-reader-prev" type="button">Prev</button>
            <button class="btn btn-ghost" id="lib-reader-next" type="button">Next</button>
          </div>
          <div id="lib-reader-body" style="max-height:520px;overflow-y:auto;line-height:1.65;white-space:pre-wrap;"></div>
        </div>
      </section>

      <!-- TAB 4: MODEL & ENGINE -->
      <section class="tab-pane" id="tab-engine">
        <div class="panel">
          <div class="panel-head">
            <h2>Proprietary Zero-HuggingFace Engine &amp; .ike Container</h2>
            <span class="panel-meta">Pure PyTorch + Python Stdlib</span>
          </div>
          <div id="engine-body"></div>
        </div>
      </section>
      <!-- TAB 5: MEMORY & TOOLS -->
      <section class="tab-pane" id="tab-memory">
        <div class="panel">
          <div class="panel-head">
            <h2>Persistent Memory &amp; Agent Workspace</h2>
            <span class="panel-meta" id="memory-meta">Local SQLite</span>
          </div>
          <div style="padding:14px 18px;display:flex;flex-direction:column;gap:14px;">
            <form id="memory-form" style="display:flex;gap:8px;flex-wrap:wrap;">
              <input id="memory-input" type="text" placeholder="Save a standing project fact or preference (e.g. Working on LAST STAND Zero Hour)..." style="flex:1;min-width:240px;padding:9px 12px;border:1px solid var(--border);border-radius:6px;font-size:0.9rem;" />
              <button class="btn btn-primary" type="submit">Remember</button>
            </form>
            <div style="font-size:0.84rem;color:var(--muted);">
              Chat commands: <code>/remember &lt;fact&gt;</code> &middot; <code>/forget &lt;term&gt;</code> &middot; <code>/memory</code> &middot; <code>/agent &lt;goal&gt;</code> &middot; <code>/run &lt;python&gt;</code> &middot; <code>/calc &lt;expr&gt;</code> &middot; <code>/files</code> &middot; <code>/mode chat|balanced|audit|agent</code>
            </div>
            <div>
              <h3 style="margin:0 0 8px 0;font-size:0.95rem;">Standing Owner Notes</h3>
              <div id="memory-facts-list" style="display:flex;flex-direction:column;gap:6px;"></div>
            </div>
            <div>
              <h3 style="margin:0 0 8px 0;font-size:0.95rem;">Recent Episodic Sessions</h3>
              <div id="memory-episodes-list" style="display:flex;flex-direction:column;gap:6px;"></div>
            </div>
          </div>
        </div>
      </section>
    </div>
  </div>

  <script>
    const navBtns = document.querySelectorAll(".nav-btn");
    const panes = document.querySelectorAll(".tab-pane");
    navBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        navBtns.forEach((b) => b.classList.remove("active"));
        panes.forEach((p) => p.classList.remove("active"));
        btn.classList.add("active");
        document.getElementById("tab-" + btn.dataset.tab).classList.add("active");
      });
    });

    function esc(s) {
      return String(s ?? "")
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;");
    }

    const chatLog = document.getElementById("chat-log");
    const promptInput = document.getElementById("prompt-input");
    const sendBtn = document.getElementById("send-btn");
    const online = document.getElementById("online");
    const chatMeta = document.getElementById("chat-meta");

    document.querySelectorAll(".quick-btn").forEach((b) => {
      b.addEventListener("click", () => {
        promptInput.value = b.dataset.prompt;
        promptInput.focus();
      });
    });

    let turns = [];
    document.getElementById("clear-chat-btn").addEventListener("click", () => {
      turns = [];
      chatLog.innerHTML = '<div class="empty-state" id="chat-empty">Conversation cleared. Enter a prompt below.</div>';
      chatMeta.textContent = "Ready";
    });

    promptInput.addEventListener("keydown", (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
        e.preventDefault();
        document.getElementById("chat-form").requestSubmit();
      }
    });

    function appendMessage(role, label, metaText, content) {
      const empty = document.getElementById("chat-empty");
      if (empty) empty.remove();
      const div = document.createElement("div");
      div.className = "msg " + role;
      div.innerHTML =
        '<div class="msg-head"><strong>' + esc(label) + '</strong><span>' + esc(metaText) + '</span></div>' +
        '<div class="msg-body"></div>';
      const body = div.querySelector(".msg-body");
      body.textContent = content;
      chatLog.appendChild(div);
      chatLog.scrollTop = chatLog.scrollHeight;
      return { div, body, metaEl: div.querySelector(".msg-head span") };
    }

    document.getElementById("chat-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const prompt = promptInput.value.trim();
      if (!prompt) return;
      promptInput.value = "";
      appendMessage("user", "Owner", new Date().toLocaleTimeString(), prompt);
      const son = appendMessage("son", "IKE", "Generating...", "");
      sendBtn.disabled = true;
      chatMeta.textContent = "Streaming...";

      try {
        const wPanel = document.getElementById("workers-panel");
        const wLog = document.getElementById("workers-log");
        const wSum = document.getElementById("workers-summary");
        wLog.innerHTML = "";
        wSum.textContent = "";
        wPanel.hidden = true;
        function renderWorkerEvent(ev) {
          wPanel.hidden = false;
          wPanel.open = true;
          const k = ev.kind || "event";
          let line = k.toUpperCase();
          if (k === "plan_created") {
            line = `[PLAN] ${ev.subtask_count || 0} subtasks (workers=${ev.max_workers || 1})`;
            wSum.textContent = `${ev.subtask_count || 0} tasks`;
          } else if (k === "worker_spawned") {
            line = `[SPAWN] ${ev.task_id || ""} (${ev.title || ""}) attempt ${ev.attempt || 1}`;
          } else if (k === "worker_passed") {
            line = `[PASS] ${ev.task_id || ""} (${ev.title || ""}) ${(ev.duration_s || 0).toFixed(2)}s`;
          } else if (k === "worker_retry") {
            line = `[RETRY] ${ev.task_id || ""} (${ev.title || ""}) reason=${ev.reason || ""}`;
          } else if (k === "worker_rejected") {
            line = `[FAIL] ${ev.task_id || ""} (${ev.title || ""}) reason=${ev.reason || ""}`;
          } else if (k === "merge_completed") {
            line = `[DONE] passed=${ev.passed || 0} failed=${ev.failed || 0} total=${(ev.total_duration_s || 0).toFixed(2)}s`;
            wSum.textContent = `${ev.passed || 0} passed · ${ev.failed || 0} failed`;
          }
          const div = document.createElement("div");
          div.textContent = line;
          wLog.appendChild(div);
          wLog.scrollTop = wLog.scrollHeight;
        }
        const resp = await fetch("/api/chat", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ prompt, turns, online: online.checked }),
        });
        if (!resp.ok) {
          const err = await resp.json().catch(() => ({ error: resp.statusText }));
          son.body.textContent = err.error || "Model not loaded.";
          son.metaEl.textContent = "Error";
          chatMeta.textContent = "Model unavailable";
          return;
        }
        const reader = resp.body.getReader();
        const decoder = new TextDecoder();
        let buf = "";
        let fullText = "";
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          buf += decoder.decode(value, { stream: true });
          const lines = buf.split("\n");
          buf = lines.pop();
          for (const line of lines) {
            if (!line.startsWith("data: ")) continue;
            const payload = JSON.parse(line.slice(6));
            if (payload.worker_event) {
              renderWorkerEvent(payload.worker_event);
            }
            if (payload.chunk) {
              fullText += payload.chunk;
              son.body.textContent = fullText;
              chatLog.scrollTop = chatLog.scrollHeight;
            }
            if (payload.done && payload.stats) {
              const st = payload.stats;
              turns = [...turns, [prompt, fullText]].slice(-24);
              const statLine = (st.review ? st.review + " · " : "") + `${st.tokens_generated} tok · ${st.tok_per_sec} tok/s · TTFT ${st.ttft_ms} ms`;
              son.metaEl.textContent = statLine;
              chatMeta.textContent = statLine;
            }
            if (payload.error) {
              son.body.textContent = payload.error;
              son.metaEl.textContent = "Error";
            }
          }
        }
      } catch (err) {
        son.body.textContent = "Connection error: " + err.message;
        son.metaEl.textContent = "Error";
      } finally {
        sendBtn.disabled = false;
      }
    });

    async function loadInfo() {
      const res = await fetch("/api/info");
      const data = await res.json();
      const sb = document.getElementById("sidebar-model-meta");
      if (data.model_loaded) {
        sb.innerHTML =
          `<strong>Model:</strong> ${esc(data.model_label)}<br>` +
          `<strong>Arch:</strong> ${data.config.num_hidden_layers}L / ${data.config.intermediate_size} FFN<br>` +
          `<strong>Mode:</strong> ${data.int8 ? "CPU int8" : "Native"}`;
      } else {
        sb.innerHTML =
          `<strong>Model:</strong> Not loaded<br>` +
          `Launch with <span class="mono">--model ike-sovereign.ike</span>`;
      }

      await loadLibraryCatalog();

      document.getElementById("engine-body").innerHTML =
        "<table><tbody>" +
        `<tr><th>Runtime Dependencies</th><td class="mono">torch, PyYAML (0 HuggingFace packages)</td></tr>` +
        `<tr><th>Container Format</th><td class="mono">${esc(data.container_format || "IKE\\x00MODL v2 (.ike single-file binary + SHA-256)")}</td></tr>` +
        `<tr><th>Tokenizer</th><td class="mono">${esc(data.tokenizer_kind || "IKE Native ByteBPE")}</td></tr>` +
        `<tr><th>Model Loaded</th><td class="mono">${esc(data.model_label || "None")}</td></tr>` +
        (data.config ? `<tr><th>Architecture</th><td class="mono">${data.config.num_hidden_layers} layers · hidden ${data.config.hidden_size} · FFN ${data.config.intermediate_size} · ${data.config.num_attention_heads}Q/${data.config.num_key_value_heads}KV</td></tr>` : "") +
        (data.payload_sha256 ? `<tr><th>Payload SHA-256</th><td class="mono">${esc(data.payload_sha256.slice(0, 24))}...</td></tr>` : "") +
        `<tr><th>Prefix KV-Cache</th><td class="mono">${data.prefix_cached_tokens || 0} tokens warmed by Father</td></tr>` +
        "</tbody></table>";

      document.getElementById("run-live-exam-btn").disabled = !data.model_loaded;
    }

    function renderExams(data) {
      const cap = data.capability;
      const sum = data.summary;
      const statsEl = document.getElementById("exam-stats");
      const tablesEl = document.getElementById("exam-tables");

      if (!cap && !sum) {
        statsEl.innerHTML = "";
        tablesEl.innerHTML = '<div class="empty-state">No exam report found yet. Pass <code>--artifacts-dir</code> or click Run Live Exam with a loaded <code>.ike</code> model.</div>';
        return;
      }

      const sc = cap ? cap.scorecard : null;
      statsEl.innerHTML =
        `<div class="stat-cell"><div class="stat-label">Python Code Tests</div><div class="stat-val">${sc ? sc.code_passed + "/" + sc.code_total : "—"}</div></div>` +
        `<div class="stat-cell"><div class="stat-label">Unseen Math</div><div class="stat-val">${sc ? sc.math_numeric_passed + "/" + sc.math_total : "—"}</div></div>` +
        `<div class="stat-cell"><div class="stat-label">Rewritten Tensors</div><div class="stat-val">${sum && sum.weight_rewrite_audit ? sum.weight_rewrite_audit.mutated_tensors + "/" + sum.weight_rewrite_audit.total_tensors : "—"}</div></div>` +
        `<div class="stat-cell"><div class="stat-label">Architecture</div><div class="stat-val">${sum && sum.surgery ? sum.surgery.layers_after + "L / " + sum.surgery.ffn_after : "—"}</div></div>`;

      let html = "";
      if (cap) {
        html += "<h3>Python Code Execution (Isolated Subprocess Tests)</h3><table><thead><tr><th>Probe</th><th>Status</th><th>Generated Code</th></tr></thead><tbody>";
        for (const row of cap.code) {
          const cls = row.passed ? "pass-txt" : "fail-txt";
          const status = row.passed ? `PASS (${row.tests_passed}/${row.tests_total})` : `FAIL (${row.tests_passed}/${row.tests_total})`;
          html += `<tr><td class="mono">${esc(row.id)}</td><td class="${cls}">${esc(status)}</td><td><pre class="mono" style="margin:0;white-space:pre-wrap">${esc(row.extracted_code || row.raw_answer)}</pre></td></tr>`;
        }
        html += "</tbody></table>";

        html += "<h3 style='margin-top:18px'>Unseen Math</h3><table><thead><tr><th>Prompt</th><th>Answer</th><th>Expected</th><th>Result</th></tr></thead><tbody>";
        for (const row of cap.math) {
          const ok = row.exact_pass || row.numeric_match;
          html += `<tr><td>${esc(row.prompt)}</td><td class="mono">${esc(row.answer)}</td><td class="mono">${esc(row.expected)}</td><td class="${ok ? "pass-txt" : "fail-txt"}">${ok ? "PASS" : "FAIL"}</td></tr>`;
        }
        html += "</tbody></table>";

        html += "<h3 style='margin-top:18px'>Unseen English</h3><table><thead><tr><th>Prompt</th><th>Raw Answer</th></tr></thead><tbody>";
        for (const row of cap.english) {
          html += `<tr><td>${esc(row.prompt)}</td><td>${esc(row.answer)}</td></tr>`;
        }
        html += "</tbody></table>";
      }
      tablesEl.innerHTML = html;
    }

    let _libItems = [];
    let _activeWork = null;
    let _activeOffset = 0;

    async function loadLibraryCatalog() {
      const res = await fetch("/api/library");
      const data = await res.json();
      _libItems = data.items || [];
      document.getElementById("lib-count").textContent =
        data.primary_count + " primary works · " + data.secondary_count + " reference sources";
      const sel = document.getElementById("lib-cat-select");
      sel.innerHTML = '<option value="">All categories</option>' +
        (data.categories || []).map((c) => `<option value="${esc(c)}">${esc(c)}</option>`).join("");
      renderLibraryCatalog();
    }

    function renderLibraryCatalog() {
      const q = (document.getElementById("lib-filter-q").value || "").toLowerCase();
      const cat = document.getElementById("lib-cat-select").value || "";
      const filtered = _libItems.filter((w) => {
        if (cat && w.category !== cat) return false;
        if (q && !(w.title + " " + w.id + " " + w.category + " " + w.tier).toLowerCase().includes(q)) return false;
        return true;
      });
      const primary = filtered.filter((w) => w.tier === "primary");
      const secondary = filtered.filter((w) => w.tier !== "primary");
      const row = (w) => `<tr><td class="mono">${esc(w.id)}</td><td><a href="#" data-work="${esc(w.id)}">${esc(w.title)}</a></td><td>${esc(w.broad_class + " > " + w.category)}</td><td class="mono">${w.available ? "Readable" : "Not downloaded"}</td></tr>`;
      let html = "";
      if (primary.length) {
        html += "<h3>Primary Works (Owner Corpus)</h3><table><thead><tr><th>ID</th><th>Title</th><th>Classification</th><th>Status</th></tr></thead><tbody>" + primary.map(row).join("") + "</tbody></table>";
      }
      if (secondary.length) {
        html += "<h3 style='margin-top:16px;'>Reference Shelf (Secondary Sources)</h3><table><thead><tr><th>ID</th><th>Title</th><th>Classification</th><th>Status</th></tr></thead><tbody>" + secondary.map(row).join("") + "</tbody></table>";
      }
      document.getElementById("lib-body").innerHTML = html || "<div class='empty-state'>No matching works.</div>";
      document.querySelectorAll("#lib-body a[data-work]").forEach((a) => {
        a.onclick = (e) => { e.preventDefault(); openLibraryWork(a.dataset.work, 0, ""); };
      });
    }

    async function openLibraryWork(workId, offset, q) {
      _activeWork = workId;
      _activeOffset = Math.max(0, offset || 0);
      const url = "/api/library/" + encodeURIComponent(workId) + "?offset=" + _activeOffset + "&limit=40&q=" + encodeURIComponent(q || "");
      const res = await fetch(url);
      if (!res.ok) return;
      const data = await res.json();
      document.getElementById("lib-reader-panel").style.display = "block";
      document.getElementById("lib-reader-title").textContent = data.title + " [" + data.id + "]";
      const end = Math.min(data.offset + data.blocks.length, data.total_blocks);
      document.getElementById("lib-reader-meta").textContent = data.total_blocks
        ? `Showing ${data.offset + 1}-${end} of ${data.total_blocks} blocks`
        : "No matching text available";
      document.getElementById("lib-reader-body").innerHTML = data.blocks.length
        ? data.blocks.map((b) => `<p style="margin:0 0 12px 0;">${esc(b)}</p>`).join("")
        : "<div class='empty-state'>No readable text found for this filter.</div>";
    }

    document.getElementById("lib-filter-q").addEventListener("input", renderLibraryCatalog);
    document.getElementById("lib-cat-select").addEventListener("change", renderLibraryCatalog);
    document.getElementById("lib-reader-search").addEventListener("click", () => {
      if (_activeWork) openLibraryWork(_activeWork, 0, document.getElementById("lib-reader-q").value || "");
    });
    document.getElementById("lib-reader-prev").addEventListener("click", () => {
      if (_activeWork) openLibraryWork(_activeWork, Math.max(0, _activeOffset - 40), document.getElementById("lib-reader-q").value || "");
    });
    document.getElementById("lib-reader-next").addEventListener("click", () => {
      if (_activeWork) openLibraryWork(_activeWork, _activeOffset + 40, document.getElementById("lib-reader-q").value || "");
    });

    async function loadExams() {
      const res = await fetch("/api/exams");
      renderExams(await res.json());
    }

    document.getElementById("run-live-exam-btn").addEventListener("click", async () => {
      const btn = document.getElementById("run-live-exam-btn");
      btn.disabled = true;
      btn.textContent = "Running Exam...";
      try {
        const res = await fetch("/api/exam/run", { method: "POST" });
        const data = await res.json();
        if (data.capability) {
          renderExams(data);
        }
      } finally {
        btn.disabled = false;
        btn.textContent = "Run Live Exam";
      }
    });

    loadInfo();
    async function loadMemory() {
      try {
        const res = await fetch("/api/memory");
        if (!res.ok) return;
        const data = await res.json();
        const meta = document.getElementById("memory-meta");
        if (meta) meta.textContent = `${data.fact_count || 0} notes · ${data.episode_count || 0} episodes`;
        const fList = document.getElementById("memory-facts-list");
        if (fList) {
          fList.innerHTML = (data.facts && data.facts.length)
            ? data.facts.map((f) =>
                `<div style="display:flex;justify-content:space-between;align-items:center;gap:10px;padding:8px 10px;border:1px solid var(--border);border-radius:6px;background:#fafbfc;">
                   <div><span class="mono" style="font-size:0.78rem;color:var(--accent);">#${f.id} [${esc(f.category)}]</span> ${esc(f.content)}</div>
                   <button class="btn btn-ghost mem-del-btn" type="button" data-id="${f.id}" style="padding:3px 8px;font-size:0.78rem;">Forget</button>
                 </div>`
              ).join("")
            : '<div class="empty-state">No standing notes saved yet. Add one above or use /remember in chat.</div>';
          fList.querySelectorAll(".mem-del-btn").forEach((b) => {
            b.addEventListener("click", async () => {
              await fetch("/api/memory?id=" + encodeURIComponent(b.dataset.id), { method: "DELETE" });
              loadMemory();
            });
          });
        }
        const eList = document.getElementById("memory-episodes-list");
        if (eList) {
          eList.innerHTML = (data.episodes && data.episodes.length)
            ? data.episodes.slice(0, 10).map((e) =>
                `<div style="padding:8px 10px;border:1px solid var(--border);border-radius:6px;background:#fff;font-size:0.86rem;">
                   <div><strong>Q:</strong> ${esc(e.user_summary)}</div>
                   <div style="color:var(--muted);margin-top:3px;"><strong>A:</strong> ${esc(e.reply_summary)}</div>
                 </div>`
              ).join("")
            : '<div class="empty-state">No episodic summaries recorded yet.</div>';
        }
      } catch {}
    }
    const memForm = document.getElementById("memory-form");
    if (memForm) {
      memForm.addEventListener("submit", async (e) => {
        e.preventDefault();
        const inp = document.getElementById("memory-input");
        const content = (inp.value || "").trim();
        if (!content) return;
        await fetch("/api/memory", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ content }),
        });
        inp.value = "";
        loadMemory();
      });
    }
    loadMemory();
    loadExams();
  </script>
</body>
</html>
"""


class IkeWebState:
    """Thread-safe container holding the optional FatherSonRuntime and verified reports."""

    def __init__(
        self,
        *,
        runtime=None,
        model_label: str = "",
        int8: bool = False,
        artifacts_dir: str | Path | None = None,
        constitution: Constitution | None = None,
        memory=None,
    ):
        self.runtime = runtime
        self.model_label = model_label
        self.int8 = int8
        self.artifacts_dir = Path(artifacts_dir) if artifacts_dir else None
        self.constitution = constitution or Constitution(OWNER_THREE_AXIOMS)
        self._memory = memory
        self.lock = threading.Lock()
        self.latest_capability: dict | None = None

    def memory_store(self):
        if self._memory is not None:
            return self._memory
        ctrl = getattr(self.runtime, "controller", None) if self.runtime is not None else None
        if ctrl is not None and getattr(ctrl, "memory", None) is not None:
            return ctrl.memory
        from .animis_memory import AnimisMemory
        self._memory = AnimisMemory(Path.home() / ".ike" / "animis.db")
        return self._memory

    def info_payload(self) -> dict:
        cfg = None
        container_format = "IKE\x00MODL (.ike single-file binary + SHA-256)"
        tokenizer_kind = "None"
        if self.runtime is not None:
            raw_cfg = self.runtime.model.config
            cfg = asdict(raw_cfg) if is_dataclass(raw_cfg) else {
                k: getattr(raw_cfg, k)
                for k in ("num_hidden_layers", "hidden_size", "intermediate_size", "num_attention_heads", "num_key_value_heads", "fused_projections", "tie_word_embeddings", "model_type")
                if hasattr(raw_cfg, k)
            }
            fused = bool(getattr(raw_cfg, "fused_projections", False))
            container_format = (
                "IKE\x00MODL v2 (fused sovereign binary + SHA-256)"
                if fused
                else "IKE\x00MODL v1 (.ike single-file binary + SHA-256)"
            )
            tok_obj = getattr(self.runtime, "tokenizer", None)
            if tok_obj is not None:
                from .tokenizer import ByteBPE
                tokenizer_kind = (
                    f"IKE Native ByteBPE ({tok_obj.vocab_size} tokens)"
                    if isinstance(tok_obj, ByteBPE)
                    else f"Legacy BPE ({getattr(tok_obj, 'vocab_size', 'unknown')} tokens)"
                )
        ike_meta = getattr(self.runtime.model, "ike_meta", None) if self.runtime is not None else None
        return {
            "model_loaded": self.runtime is not None,
            "model_label": self.model_label,
            "int8": self.int8,
            "container_format": container_format,
            "tokenizer_kind": tokenizer_kind,
            "payload_sha256": (ike_meta or {}).get("payload_sha256", ""),
            "lineage": (ike_meta or {}).get("lineage", {}),
            "config": cfg,
            "prefix_cached_tokens": getattr(self.runtime, "_prefix_tokens", 0) if self.runtime else 0,

            "library": [
                {"id": entry[0], "title": entry[1], "filename": ", ".join(entry[2]) if isinstance(entry[2], (tuple, list)) else str(entry[2])}
                for entry in PUBLISHED_SOURCES
            ],
        }

    def exams_payload(self) -> dict:
        summary = None
        exam = None
        capability = self.latest_capability
        if self.artifacts_dir and self.artifacts_dir.is_dir():
            for fname, target in (
                ("option-a-summary.json", "summary"),
                ("option-a-exam.json", "exam"),
                ("ike-capability-exam.json", "capability"),
            ):
                p = self.artifacts_dir / fname
                if p.is_file():
                    try:
                        parsed = json.loads(p.read_text(encoding="utf-8"))
                        if target == "summary":
                            summary = parsed
                        elif target == "exam":
                            exam = parsed
                        elif target == "capability" and capability is None:
                            capability = parsed
                    except Exception:
                        pass
        return {"summary": summary, "exam": exam, "capability": capability}


def make_handler(state: IkeWebState):
    class IkeRequestHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def _send_bytes(self, status: int, content_type: str, payload: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(payload)

        def _send_json(self, status: int, data: dict) -> None:
            self._send_bytes(status, "application/json; charset=utf-8", json.dumps(data, ensure_ascii=False).encode("utf-8"))

        def do_GET(self):
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                self._send_bytes(HTTPStatus.OK, "text/html; charset=utf-8", IKE_STUDIO_HTML.encode("utf-8"))
                return
            if path in ("/brand/logo.png", "/brand/seal.png"):
                asset = BRAND_DIR / Path(path).name
                if asset.is_file():
                    self._send_bytes(HTTPStatus.OK, "image/png", asset.read_bytes())
                else:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Brand asset not found"})
                return
            if path == "/api/info":
                self._send_json(HTTPStatus.OK, state.info_payload())
                return
            if path == "/api/library":
                self._send_json(HTTPStatus.OK, list_catalog())
                return
            if path.startswith("/api/library/"):
                work_id = unquote(path.removeprefix("/api/library/")).strip("/")
                qs = parse_qs(urlparse(self.path).query)
                q = (qs.get("q") or [""])[0]
                offset = int((qs.get("offset") or ["0"])[0] or 0)
                limit = int((qs.get("limit") or ["40"])[0] or 40)
                doc = read_work(work_id, query=q, offset=offset, limit=limit)
                if doc is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Work not found"})
                else:
                    self._send_json(HTTPStatus.OK, doc)
                return
            if path == "/api/exams":
                self._send_json(HTTPStatus.OK, state.exams_payload())
                return
            if path == "/api/memory":
                self._send_json(HTTPStatus.OK, state.memory_store().summary_payload())
                return
            if path in ("/api/tags", "/api/ps", "/api/version", "/v1/models"):
                from .zaya_bridge import (
                    BRIDGE_VERSION,
                    handle_ollama_ps,
                    handle_ollama_tags,
                    handle_openai_models,
                )
                ctx_len = int(getattr(state.runtime, "max_seq_len", 4096)) if state.runtime is not None else 4096
                if path == "/api/tags":
                    self._send_json(HTTPStatus.OK, handle_ollama_tags(state.model_label, context_length=ctx_len))
                elif path == "/api/ps":
                    self._send_json(HTTPStatus.OK, handle_ollama_ps(state.model_label, context_length=ctx_len))
                elif path == "/api/version":
                    self._send_json(HTTPStatus.OK, {"version": BRIDGE_VERSION, "engine": "ike-sovereign"})
                else:
                    self._send_json(HTTPStatus.OK, handle_openai_models(state.model_label))
                return
            if path == "/health":
                self._send_json(HTTPStatus.OK, {"ok": True, "model_loaded": state.runtime is not None})
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_POST(self):
            path = urlparse(self.path).path
            if path == "/api/chat":
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid Content-Length header"})
                    return
                raw = self.rfile.read(max(0, min(length, 256 * 1024)))
                try:
                    body = json.loads(raw.decode("utf-8"))
                except Exception:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON body"})
                    return
                if not isinstance(body, dict):
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Expected JSON object body"})
                    return
                if isinstance(body.get("messages"), list) and not body.get("prompt"):
                    if state.runtime is None:
                        self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": "No .ike model loaded"})
                        return
                    from .zaya_bridge import handle_ollama_chat
                    with state.lock:
                        out = handle_ollama_chat(state.runtime, body, model_label=state.model_label)
                    self._send_json(HTTPStatus.OK, out)
                    return
                prompt = str(body.get("prompt", "")).strip()
                from .research import COMMAND
                if COMMAND.fullmatch(prompt):
                    origin = self.headers.get("Origin")
                    if (self.headers.get_content_type() != "application/json" or
                            (origin and urlparse(origin).netloc != self.headers.get("Host"))):
                        self._send_json(HTTPStatus.FORBIDDEN, {"error": "Use the local IKE interface"})
                        return
                req_rail = body.get("rail")
                rail = req_rail if isinstance(req_rail, str) and req_rail in {"concise", "code", "direct", "deep", "chat", "writing", "agent"} else None
                if not prompt:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Prompt cannot be empty"})
                    return
                if state.runtime is None:
                    self._send_json(
                        HTTPStatus.SERVICE_UNAVAILABLE,
                        {"error": "No .ike model loaded. Start server with: python -m ancestor.web_ui --model ike-sovereign.ike"},
                    )
                    return

                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                stream = None
                try:
                    with state.lock:
                        history = body.get("turns", [])
                        clean_turns = (
                            [
                                tuple(pair)
                                for pair in history[-24:]
                                if isinstance(pair, list) and len(pair) == 2 and all(isinstance(s, str) for s in pair)
                            ]
                            if isinstance(history, list)
                            else []
                        )
                        opts = {}
                        if getattr(state.runtime, "controller", None) is not None:
                            state.runtime.controller.online = body.get("online", True) is True
                            opts["question"] = prompt
                            if clean_turns:
                                opts["turns"] = clean_turns
                        instruction = prompt
                        if clean_turns and hasattr(state.runtime, "select_rail") and hasattr(state.runtime, "tokenizer"):
                            from .father_son import conversation_prompt
                            try:
                                instruction, rail = conversation_prompt(state.runtime, prompt, clean_turns, rail)
                            except ValueError:
                                instruction = prompt
                        ctrl = getattr(state.runtime, "controller", None)
                        def _sse_worker_sink(ev):
                            wevt = f"data: {json.dumps({'worker_event': ev}, ensure_ascii=False)}\n\n"
                            self.wfile.write(wevt.encode("utf-8"))
                            self.wfile.flush()
                        if ctrl is not None:
                            ctrl._worker_event_sink = _sse_worker_sink
                        try:
                            stream, stats = state.runtime.stream(instruction, rail=rail, **opts)
                            for chunk in stream:
                                evt = f"data: {json.dumps({'chunk': chunk}, ensure_ascii=False)}\n\n"
                                self.wfile.write(evt.encode("utf-8"))
                                self.wfile.flush()
                        finally:
                            if ctrl is not None:
                                ctrl._worker_event_sink = None
                        done_evt = f"data: {json.dumps({'done': True, 'stats': stats}, ensure_ascii=False)}\n\n"
                        self.wfile.write(done_evt.encode("utf-8"))
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    pass
                except Exception as exc:
                    try:
                        err_evt = f"data: {json.dumps({'error': str(exc)}, ensure_ascii=False)}\n\n"
                        self.wfile.write(err_evt.encode("utf-8"))
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        pass
                finally:
                    if stream is not None and hasattr(stream, "close"):
                        stream.close()
                return

            if path == "/api/memory":
                origin = self.headers.get("Origin")
                if origin and urlparse(origin).netloc != self.headers.get("Host"):
                    self._send_json(HTTPStatus.FORBIDDEN, {"error": "Use the local IKE interface"})
                    return
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid Content-Length"})
                    return
                raw = self.rfile.read(max(0, min(length, 64 * 1024)))
                try:
                    body = json.loads(raw.decode("utf-8"))
                except Exception:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON body"})
                    return
                content = str((body or {}).get("content", "")).strip()
                category = (body or {}).get("category")
                if not content:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Memory content cannot be empty"})
                    return
                fact = state.memory_store().remember(content, category=str(category) if category else None)
                self._send_json(HTTPStatus.OK, {"ok": True, "fact": fact.to_dict()})
                return
            if path in ("/api/generate", "/v1/chat/completions"):
                if state.runtime is None:
                    self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": "No .ike model loaded"})
                    return
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid Content-Length"})
                    return
                raw = self.rfile.read(max(0, min(length, 8_000_000)))
                try:
                    body = json.loads(raw.decode("utf-8"))
                except Exception:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON body"})
                    return
                if not isinstance(body, dict):
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Expected JSON object body"})
                    return
                from .zaya_bridge import handle_ollama_generate, handle_openai_chat
                with state.lock:
                    if path == "/api/generate":
                        out = handle_ollama_generate(state.runtime, body, model_label=state.model_label)
                    else:
                        out = handle_openai_chat(state.runtime, body, model_label=state.model_label)
                self._send_json(HTTPStatus.OK, out)
                return
            if path == "/api/exam/run":
                if state.runtime is None:
                    self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": "No .ike model loaded"})
                    return
                from .base_transfer import run_capability_benchmark

                with state.lock:
                    cap = run_capability_benchmark(
                        state.runtime.model,
                        state.runtime.tokenizer,
                        model_label=state.model_label or "loaded.ike",
                    )
                    state.latest_capability = cap
                self._send_json(HTTPStatus.OK, state.exams_payload())
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_DELETE(self):
            parsed = urlparse(self.path)
            if parsed.path == "/api/memory":
                origin = self.headers.get("Origin")
                if origin and urlparse(origin).netloc != self.headers.get("Host"):
                    self._send_json(HTTPStatus.FORBIDDEN, {"error": "Use the local IKE interface"})
                    return
                qs = parse_qs(parsed.query)
                target = (qs.get("id") or qs.get("q") or [""])[0].strip()
                removed = state.memory_store().forget(target) if target else 0
                self._send_json(HTTPStatus.OK, {"ok": True, "removed": removed})
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

    return IkeRequestHandler


def create_server(state: IkeWebState, host: str = "127.0.0.1", port: int = 8770) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, int(port)), make_handler(state))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="ancestor.web_ui",
        description="Tomey General Company — IKE Sovereign Web Studio (White Edition, zero-HF).",
    )
    parser.add_argument("--model", default=None, help="Path to standalone .ike binary file (optional)")
    parser.add_argument("--int8", action="store_true", help="Enable dynamic int8 CPU quantization")
    parser.add_argument("--artifacts-dir", default=None, help="Directory with option-a-summary.json & ike-capability-exam.json")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8770)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--open-browser", action="store_true")
    args = parser.parse_args(argv)

    runtime = None
    model_label = ""
    if args.model:
        model_p = Path(args.model).expanduser().resolve()
        if model_p.suffix.lower() == ".gguf":
            from .gguf_backend import LlamaCppRuntime
            runtime = LlamaCppRuntime.live(model_p, threads=args.threads)
        else:
            from .father_son import FatherSonRuntime
            from .native_engine import load_sovereign_lm, quantize_int8_cpu
            from .training import configure_cpu_threads, resolve_device

            configure_cpu_threads(args.threads)
            device = resolve_device("cpu" if args.int8 else "auto")
            model, tokenizer = load_sovereign_lm(model_p, device=device)
            if args.int8 and device.type == "cpu":
                model = quantize_int8_cpu(model, inplace=True)
            runtime = FatherSonRuntime.live(model, tokenizer)
            knn_path = Path.home() / ".ike" / "knn_memory.iknn"
            if knn_path.is_file():
                from .knn_memory import HopfieldKNNDatastore
                runtime.knn_store = HopfieldKNNDatastore.load(knn_path)
        model_label = model_p.name

    state = IkeWebState(
        runtime=runtime,
        model_label=model_label,
        int8=bool(args.int8),
        artifacts_dir=args.artifacts_dir,
    )
    server = create_server(state, host=args.host, port=args.port)
    print(f"IKE Sovereign Web Studio (White Edition) running at http://{args.host}:{server.server_port} (model={model_label or 'none'})", flush=True)
    try:
        if args.open_browser and args.host == "127.0.0.1":
            import webbrowser
            threading.Thread(target=webbrowser.open,
                             args=(f"http://127.0.0.1:{server.server_port}/",),
                             daemon=True).start()
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
