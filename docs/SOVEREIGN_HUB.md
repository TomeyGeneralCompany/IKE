# Ancestor Sovereign Personal Hub (Standalone Verification Build)

Proprietary runtime owned by **Tomey General Company, LLC**. Built in pure Python 3.11 standard library with zero third-party web frameworks, zero cloud APIs, and zero modifications to ZAYA until verified up to the owner's standard.

## Architecture

1. **Swappable Local Inference Backends (`ancestor/backends.py`)**
   - Strictly enforces loopback / private-LAN sovereignty (`assert_sovereign_endpoint`). Public cloud API hosts are rejected in code.
   - `ollama` (default: local `qwen3:4b` on CPU via `http://127.0.0.1:11434`)
   - `llamacpp` (local `llama-server` GGUF endpoint on `http://127.0.0.1:8080` — zero Ollama dependency)
   - `native` (Ancestor's own from-scratch PyTorch weights with SHA-256 + tokenizer + constitution verification)
   - Swap engines at any time via `--backend` or `ANCESTOR_BACKEND` without changing governance, retrieval, gates, or hub modules.

2. **SHA-256 Verified Corpus Retrieval (`ancestor/retrieval.py`)**
   - Indexes all 11 verified works in `published_library/` (plus 1913 Webster when imported) into a read-through SQLite FTS5/BM25 index.
   - Every returned passage passes live SHA-256 integrity verification via `Corpus.get()`.

3. **Deterministic Constitutional & Anti-Bias Gate (`ancestor/epistemic_gate.py`)**
   - Rejects foreign chatbot disclaimers (`As an AI...`), relativist hedging, unsolicited refusals, and axiom repudiations.
   - Rejects hallucinated citations (`[WORK-XXX:...]`) and enforces verified citations in `scholarship` mode.
   - Verifies Python code blocks with `ast.parse()` in `coding` mode and blocks destructive shell patterns.
   - Enforces read-only advisory bounds in `trading` mode (live order execution claims blocked) and zero placeholders in `business` mode.

4. **SQLite Stage-Gated Sovereign Controller (`ancestor/hub_controller.py`)**
   - Explicit crash-safe pipeline: `INGEST -> RETRIEVE -> PLAN -> WRITE -> REVIEW -> COMPLETE`.
   - Failed drafts receive exact deterministic remediation instructions and retry up to `max_attempts`; unverified output is never emitted.

5. **Standalone Personal Hub Modules (`ancestor/hub_modules.py` & `ancestor/hub_server.py`)**
   - `conversation`, `scholarship`, `coding`, `business`, and `trading` (with deterministic position sizing & risk envelope math).
   - Private loopback HTTP server + built-in Workbench UI on `http://127.0.0.1:8780`.

## Quickstart on Your CPU Laptop (Zorin/Linux)

```bash
# 1. Verify & index all 11 works + lock Constitution
python3 -m ancestor.hub_cli bootstrap

# 2. Verify code sovereignty (zero copied 3rd-party licenses / cloud endpoints)
python3 -m ancestor.hub_cli audit-sovereignty

# 3. Run the 7-probe Standard Verification Battery against local Ollama qwen3:4b
python3 -m ancestor.hub_cli verify --backend ollama --model qwen3:4b

# 4. Launch the interactive local Workbench UI & API on 127.0.0.1:8780
python3 -m ancestor.hub_cli serve --backend ollama --model qwen3:4b --port 8780

# Or test directly in the terminal REPL:
python3 -m ancestor.hub_cli chat --module scholarship --backend ollama --model qwen3:4b

# Swap to local llama.cpp server anytime:
python3 -m ancestor.hub_cli verify --backend llamacpp --backend-url http://127.0.0.1:8080
```
