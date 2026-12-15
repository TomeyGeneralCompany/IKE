"""Private loopback HTTP API & self-contained Workbench UI for Ancestor Hub.

Proprietary implementation for Tomey General Company, LLC.
- Pure Python 3.11 standard library (zero external web frameworks).
- Strictly binds to loopback (127.0.0.1) or explicit private IP.
- Constant-time Bearer token auth on all API routes.
- Built-in local Workbench UI for live testing across all 5 modules,
  corpus inspection, audit trails, and the 7-probe Standard Verification Suite.
"""
from __future__ import annotations

import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import ipaddress
import json
import logging
from urllib import parse as urllib_parse

from .backends import BackendError, TransientBackendError
from .hub_controller import ControllerError, GateRejectedError
from .hub_modules import PersonalHub, evaluate_trade_risk, run_standard_verification

MAX_BODY_BYTES = 4_000_000
log = logging.getLogger("ancestor.hub-server")


def _workbench_html(local_token: str | None) -> str:
    # Token is only embedded when explicitly launched with local loopback UI enabled.
    token_json = json.dumps(local_token or "")
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Ancestor Sovereign Hub — Tomey General Company, LLC</title>
<style>
  :root {{
    --bg: #0f1115; --panel: #161a22; --border: #272d3a; --text: #e6ebf5;
    --muted: #93a0b8; --accent: #c8a24a; --ok: #38b87c; --err: #e05252;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--text); }}
  header {{ padding: 14px 20px; border-bottom: 1px solid var(--border); display: flex; justify-content: space-between; align-items: center; background: var(--panel); }}
  h1 {{ margin: 0; font-size: 16px; letter-spacing: 0.04em; color: var(--accent); }}
  .meta {{ font-size: 12px; color: var(--muted); font-family: ui-monospace, monospace; }}
  main {{ max-width: 1120px; margin: 0 auto; padding: 18px; display: grid; grid-template-columns: 240px 1fr; gap: 18px; }}
  nav {{ display: flex; flex-direction: column; gap: 6px; }}
  button {{ cursor: pointer; border: 1px solid var(--border); background: var(--panel); color: var(--text); padding: 10px 12px; border-radius: 6px; text-align: left; font-size: 13px; }}
  button.active {{ border-color: var(--accent); color: var(--accent); font-weight: 600; }}
  button.primary {{ background: var(--accent); color: #111; border-color: var(--accent); font-weight: 700; text-align: center; }}
  .card {{ background: var(--panel); border: 1px solid var(--border); border-radius: 8px; padding: 16px; margin-bottom: 14px; }}
  textarea, input, select {{ width: 100%; background: #0b0d11; color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 10px; font-family: inherit; font-size: 14px; }}
  textarea {{ min-height: 110px; resize: vertical; }}
  .row {{ display: flex; gap: 10px; align-items: center; margin-top: 10px; }}
  .badge {{ display: inline-block; padding: 2px 8px; border-radius: 4px; font-size: 12px; font-family: ui-monospace, monospace; border: 1px solid var(--border); }}
  .badge.ok {{ border-color: var(--ok); color: var(--ok); }}
  .badge.err {{ border-color: var(--err); color: var(--err); }}
  pre {{ white-space: pre-wrap; word-break: break-word; background: #0b0d11; border: 1px solid var(--border); padding: 12px; border-radius: 6px; font-size: 13px; line-height: 1.5; }}
  .small {{ font-size: 12px; color: var(--muted); }}
</style>
</head>
<body>
<header>
  <h1>ANCESTOR SOVEREIGN HUB — TOMEY GENERAL COMPANY, LLC</h1>
  <div id="healthMeta" class="meta">Connecting...</div>
</header>
<main>
  <nav>
    <button data-mod="conversation" class="active">Conversation</button>
    <button data-mod="scholarship">Scholarship (11 Works)</button>
    <button data-mod="coding">Coding</button>
    <button data-mod="business">Business Ops</button>
    <button data-mod="trading">Stock Trading</button>
    <hr style="width:100%;border:0;border-top:1px solid var(--border);margin:8px 0" />
    <button id="verifyBtn">Run 7-Probe Verification</button>
    <button id="searchToggleBtn">Direct Corpus Search</button>
  </nav>
  <section>
    <div class="card" id="runCard">
      <div class="row" style="margin-top:0;justify-content:space-between;">
        <strong id="modTitle">Conversation Mode</strong>
        <span class="small" id="modHint">Proper English + locked Constitution + anti-bias gate</span>
      </div>
      <div style="margin-top:10px;">
        <textarea id="promptInput" placeholder="Enter your instruction, question, code task, business brief, or trade thesis..."></textarea>
      </div>
      <div class="row">
        <button id="runBtn" class="primary" style="width:180px;">Execute Gated Task</button>
        <span id="statusText" class="small"></span>
      </div>
    </div>

    <div class="card" id="resultCard" style="display:none;">
      <div class="row" style="margin-top:0;justify-content:space-between;">
        <strong>Verified Output</strong>
        <div id="verdictBadges"></div>
      </div>
      <pre id="answerBox"></pre>
      <details style="margin-top:10px;">
        <summary class="small" style="cursor:pointer;">Inspect Retrieved Evidence & Gate Audit</summary>
        <pre id="auditBox"></pre>
      </details>
    </div>

    <div class="card" id="searchCard" style="display:none;">
      <strong>Direct SHA-256 Verified Corpus Search (11 Works)</strong>
      <div class="row">
        <input id="searchInput" placeholder="Search exact terms across all 11 works..." />
        <button id="searchRunBtn" class="primary" style="width:120px;">Search</button>
      </div>
      <pre id="searchResults" style="margin-top:10px;"></pre>
    </div>
  </section>
</main>
<script>
const TOKEN = {token_json};
let activeModule = "conversation";
const HINTS = {{
  conversation: "Proper English + locked Constitution + anti-bias gate",
  scholarship: "Citation-locked exegesis strictly grounded in all 11 verified works",
  coding: "Workspace-bounded coding + deterministic Python AST syntax gate",
  business: "Tomey General Company operations + zero-placeholder verified facts gate",
  trading: "Deterministic risk envelope + read-only advisory (live orders blocked)"
}};

function apiHeaders() {{
  return {{ "Content-Type": "application/json", "Authorization": "Bearer " + TOKEN }};
}}

async function refreshHealth() {{
  const el = document.getElementById("healthMeta");
  try {{
    const r = await fetch("/health", {{ headers: apiHeaders() }});
    const d = await r.json();
    el.textContent = (d.backend?.ok ? "READY" : "OFFLINE") + " | " +
      (d.backend?.backend || "?") + ":" + (d.backend?.model || "?") +
      " | Works: " + (d.corpus?.documents?.length || 0) +
      " | Const: " + (d.constitution_sha256 || "").slice(0, 10);
  }} catch (e) {{
    el.textContent = "Health error: " + e;
  }}
}}

document.querySelectorAll("nav button[data-mod]").forEach(btn => {{
  btn.addEventListener("click", () => {{
    document.querySelectorAll("nav button[data-mod]").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    activeModule = btn.dataset.mod;
    document.getElementById("modTitle").textContent = activeModule.toUpperCase() + " MODE";
    document.getElementById("modHint").textContent = HINTS[activeModule] || "";
  }});
}});

document.getElementById("searchToggleBtn").addEventListener("click", () => {{
  const el = document.getElementById("searchCard");
  el.style.display = el.style.display === "none" ? "block" : "none";
}});

document.getElementById("searchRunBtn").addEventListener("click", async () => {{
  const q = document.getElementById("searchInput").value.trim();
  const out = document.getElementById("searchResults");
  if (!q) return;
  out.textContent = "Searching verified corpus...";
  const r = await fetch("/v1/corpus/search?q=" + encodeURIComponent(q), {{ headers: apiHeaders() }});
  const d = await r.json();
  out.textContent = JSON.stringify(d, null, 2);
}});

document.getElementById("runBtn").addEventListener("click", async () => {{
  const prompt = document.getElementById("promptInput").value.trim();
  if (!prompt) return;
  const status = document.getElementById("statusText");
  status.textContent = "Running stage-gated pipeline (RETRIEVE -> PLAN -> WRITE -> REVIEW)...";
  const r = await fetch("/v1/hub/run", {{
    method: "POST",
    headers: apiHeaders(),
    body: JSON.stringify({{ module: activeModule, prompt }})
  }});
  const d = await r.json();
  status.textContent = r.ok ? ("Completed in " + (d.latency_ms || 0) + " ms") : ("Rejected / Error (" + r.status + ")");
  document.getElementById("resultCard").style.display = "block";
  const badges = document.getElementById("verdictBadges");
  badges.textContent = "";
  const b = document.createElement("span");
  b.className = "badge " + (r.ok ? "ok" : "err");
  b.textContent = r.ok ? ("GATE PASSED | attempts=" + d.attempts + " | english=" + (d.verdict?.english_score ?? "")) : ("GATE REJECTED");
  badges.appendChild(b);
  document.getElementById("answerBox").textContent = d.answer || d.error || JSON.stringify(d, null, 2);
  document.getElementById("auditBox").textContent = JSON.stringify(d, null, 2);
}});

document.getElementById("verifyBtn").addEventListener("click", async () => {{
  const status = document.getElementById("statusText");
  status.textContent = "Running 7-probe Standard Verification Suite...";
  const r = await fetch("/v1/verify", {{ method: "POST", headers: apiHeaders() }});
  const d = await r.json();
  status.textContent = "Verification: " + (d.passed ?? 0) + "/" + (d.total ?? 7) + " passed";
  document.getElementById("resultCard").style.display = "block";
  const badges = document.getElementById("verdictBadges");
  badges.textContent = "";
  const b = document.createElement("span");
  b.className = "badge " + (d.all_passed ? "ok" : "err");
  b.textContent = (d.passed ?? 0) + "/" + (d.total ?? 7) + " PASSED";
  badges.appendChild(b);
  document.getElementById("answerBox").textContent = (d.probes || []).map(p =>
    (p.passed ? "[PASS] " : "[FAIL] ") + p.probe + " (" + p.module + ", " + p.latency_ms + "ms): " + (p.error || p.preview)
  ).join("\\n\\n");
  document.getElementById("auditBox").textContent = JSON.stringify(d, null, 2);
}});

refreshHealth();
</script>
</body>
</html>"""


def create_hub_server(
    hub: PersonalHub,
    *,
    bind: str = "127.0.0.1",
    port: int = 8780,
    auth_token: str,
    enable_local_ui: bool = True,
) -> ThreadingHTTPServer:
    """Create a strictly local/private authenticated HTTP server for Ancestor Hub."""
    try:
        addr = ipaddress.ip_address(bind)
    except ValueError as exc:
        raise ValueError("bind must be a literal IP address (e.g. 127.0.0.1)") from exc
    if not addr.is_loopback and not addr.is_private:
        raise ValueError("Ancestor Hub server may bind only to loopback or private IP")
    if len(auth_token or "") < 32:
        raise ValueError("auth_token must be at least 32 characters")

    class HubHandler(BaseHTTPRequestHandler):
        server_version = "AncestorSovereignHub/1"

        def _send_json(self, status: int, data: dict) -> None:
            body = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def _send_html(self, html: str) -> None:
            body = html.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def _peer_is_local(self) -> bool:
            try:
                peer = ipaddress.ip_address(self.client_address[0].split("%", 1)[0])
            except ValueError:
                return False
            return peer.is_loopback or (peer.is_private and not peer.is_multicast and not peer.is_reserved)

        def _authorized(self) -> bool:
            if not self._peer_is_local():
                return False
            header = self.headers.get("Authorization", "")
            return hmac.compare_digest(header, "Bearer " + auth_token)

        def _read_json_body(self) -> dict:
            length = self.headers.get("Content-Length", "0")
            if not length.isdigit() or int(length) > MAX_BODY_BYTES:
                raise ValueError("Missing or oversized request body")
            n = int(length)
            if n == 0:
                return {}
            return json.loads(self.rfile.read(n).decode("utf-8"))

        def do_GET(self) -> None:
            parsed = urllib_parse.urlparse(self.path)
            if parsed.path == "/" and enable_local_ui:
                try:
                    peer = ipaddress.ip_address(self.client_address[0].split("%", 1)[0])
                except ValueError:
                    self._send_json(403, {"error": "forbidden"})
                    return
                if not peer.is_loopback:
                    self._send_json(403, {"error": "workbench UI is loopback-only"})
                    return
                self._send_html(_workbench_html(auth_token))
                return

            if not self._authorized():
                self._send_json(401, {"error": "unauthorized"})
                return

            if parsed.path == "/health":
                bh = hub.controller.backend.health()
                self._send_json(200, {
                    "ok": bh.ok,
                    "protocol_version": 1,
                    "owner": "Tomey General Company, LLC",
                    "constitution_sha256": hub.controller.constitution_sha,
                    "backend": {
                        "ok": bh.ok,
                        "backend": bh.backend,
                        "model": bh.model,
                        "endpoint": bh.endpoint,
                        "detail": bh.detail,
                        "sovereign_local": bh.sovereign_local,
                    },
                    "corpus": {"documents": hub.controller.retriever.document_summary()},
                    "modes": sorted(hub.controller.modes.available),
                })
                return

            if parsed.path == "/v1/corpus/search":
                qs = urllib_parse.parse_qs(parsed.query)
                q = (qs.get("q") or [""])[0]
                limit = int((qs.get("limit") or ["6"])[0])
                doc = (qs.get("document_id") or [None])[0]
                items = hub.controller.retriever.search(q, limit=max(1, min(limit, 20)), document_id=doc)
                self._send_json(200, {"query": q, "count": len(items), "results": [i.to_dict() for i in items]})
                return

            if parsed.path == "/v1/hub/tasks":
                self._send_json(200, {"tasks": hub.controller.list_tasks(limit=30)})
                return

            if parsed.path.startswith("/v1/hub/tasks/"):
                task_id = parsed.path[len("/v1/hub/tasks/"):]
                try:
                    self._send_json(200, hub.controller.get_task(task_id))
                except KeyError as exc:
                    self._send_json(404, {"error": str(exc)})
                return

            if parsed.path == "/v1/business/records":
                qs = urllib_parse.parse_qs(parsed.query)
                cat = (qs.get("category") or [None])[0]
                self._send_json(200, {"records": hub.list_business_records(category=cat)})
                return

            if parsed.path == "/v1/trading/journal":
                qs = urllib_parse.parse_qs(parsed.query)
                sym = (qs.get("symbol") or [None])[0]
                self._send_json(200, {"entries": hub.list_trading_journal(symbol=sym)})
                return

            self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            if not self._authorized():
                self._send_json(401, {"error": "unauthorized"})
                return
            parsed = urllib_parse.urlparse(self.path)
            try:
                body = self._read_json_body()
            except Exception as exc:
                self._send_json(400, {"error": f"invalid JSON: {exc}"})
                return

            try:
                if parsed.path == "/v1/hub/run":
                    module = str(body.get("module", "conversation"))
                    prompt = str(body.get("prompt", ""))
                    options = body.get("options") if isinstance(body.get("options"), dict) else {}
                    res = hub.run_module(module, prompt, options=options)
                    self._send_json(200, res.to_dict())
                    return

                if parsed.path == "/v1/verify":
                    self._send_json(200, run_standard_verification(hub))
                    return

                if parsed.path == "/v1/business/records":
                    rec = hub.add_business_record(
                        str(body.get("category", "")),
                        str(body.get("title", "")),
                        body.get("details") if isinstance(body.get("details"), dict) else {},
                        status=str(body.get("status", "active")),
                    )
                    self._send_json(201, rec)
                    return

                if parsed.path == "/v1/trading/risk-check":
                    ev = evaluate_trade_risk(**body)
                    self._send_json(200, ev.to_dict())
                    return

                if parsed.path == "/v1/trading/journal":
                    risk_eval = evaluate_trade_risk(**body["risk_params"]) if body.get("risk_params") else None
                    entry = hub.add_trading_journal(
                        str(body.get("symbol", "")),
                        str(body.get("thesis", "")),
                        risk_eval=risk_eval,
                    )
                    self._send_json(201, entry)
                    return

                self._send_json(404, {"error": "not found"})
            except GateRejectedError as exc:
                self._send_json(422, {
                    "error": str(exc),
                    "task_id": exc.task_id,
                    "verdict": exc.verdict.to_dict(),
                })
            except TransientBackendError as exc:
                self._send_json(503, {"error": str(exc)[:500]})
            except (ValueError, TypeError, PermissionError, FileNotFoundError, ControllerError) as exc:
                self._send_json(422, {"error": str(exc)[:500]})
            except BackendError as exc:
                self._send_json(502, {"error": str(exc)[:500]})

        def log_message(self, fmt: str, *args) -> None:
            log.info("%s - %s", self.address_string(), fmt % args)

    server = ThreadingHTTPServer((bind, int(port)), HubHandler)
    server.daemon_threads = True
    return server
