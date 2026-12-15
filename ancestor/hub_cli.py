"""Command-line launcher & verification harness for Ancestor Sovereign Hub.

Proprietary implementation for Tomey General Company, LLC.
Commands:
  bootstrap          Import & verify all 11 owner works, lock Constitution, build FTS5 index
  search             Search SHA-256 verified owner manuscripts directly
  chat               Interactive terminal REPL for any hub module with live gate telemetry
  verify             Run the 7-probe Standard Verification Battery against your active backend
  serve              Start the private loopback HTTP API & local Workbench UI
  audit-sovereignty  Verify zero external cloud endpoints or copied 3rd-party licenses in ancestor/
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import secrets
import sys

from .backends import create_backend
from .corpus import Corpus
from .governance import Constitution
from .hub_controller import GateRejectedError, HubController
from .hub_modules import PersonalHub, run_standard_verification
from .hub_server import create_hub_server
from .retrieval import CorpusRetriever, bootstrap_sovereign_library

REPO_ROOT = Path(__file__).resolve().parents[1]
EXTERNAL_LICENSE_PATTERNS = (
    re.compile(r"Apache License,\s*Version", re.IGNORECASE),
    re.compile(r"Permission is hereby granted, free of charge", re.IGNORECASE),
    re.compile(r"GNU GENERAL PUBLIC LICENSE", re.IGNORECASE),
    re.compile(r"Copyright\s+\(c\)\s+\d{4}\s+(?!Tomey General Company)", re.IGNORECASE),
)


def _open_hub(args) -> PersonalHub:
    data_root = Path(args.data).resolve()
    gov_path = Path(args.governance).resolve() if getattr(args, "governance", None) else data_root / "governance.json"
    if not (data_root / "index.sqlite3").exists() or not gov_path.exists():
        bootstrap_sovereign_library(REPO_ROOT, data_root, gov_path)
    corpus = Corpus(data_root)
    constitution = Constitution.load(gov_path)
    retriever = CorpusRetriever(corpus)
    backend = create_backend(
        getattr(args, "backend", None),
        model=getattr(args, "model", None),
        base_url=getattr(args, "backend_url", None),
        checkpoint_path=getattr(args, "checkpoint", None),
        tokenizer_path=getattr(args, "tokenizer", None),
        governance_path=gov_path,
    )
    controller = HubController(
        db_path=data_root / "hub_controller.db",
        constitution=constitution,
        retriever=retriever,
        backend=backend,
    )
    workspace = Path(args.workspace).resolve() if getattr(args, "workspace", None) else REPO_ROOT
    return PersonalHub(
        controller=controller,
        state_db_path=data_root / "hub_state.db",
        workspace_root=workspace,
    )


def audit_code_sovereignty(package_root: Path | None = None) -> dict:
    """Scan all Python files in ancestor/ for third-party license headers or cloud LLM URLs."""
    root = package_root or (REPO_ROOT / "ancestor")
    cloud_url_re = re.compile(r"https?://(?:api\.openai\.com|api\.anthropic\.com|generativelanguage\.googleapis\.com)", re.IGNORECASE)
    findings: list[dict] = []
    scanned = 0
    for py_file in sorted(root.glob("*.py")):
        scanned += 1
        text = py_file.read_text(encoding="utf-8")
        if py_file.name == "hub_cli.py":
            continue
        for pat in EXTERNAL_LICENSE_PATTERNS:
            m = pat.search(text)
            if m:
                findings.append({"file": py_file.name, "issue": "external_license_header", "match": m.group(0)})
        cm = cloud_url_re.search(text)
        if cm:
            findings.append({"file": py_file.name, "issue": "cloud_llm_endpoint", "match": cm.group(0)})
    return {"scanned_files": scanned, "clean": len(findings) == 0, "findings": findings}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ancestor-hub", description="Ancestor Sovereign Personal Hub CLI")
    sub = p.add_subparsers(dest="command", required=True)

    def add_common(sp):
        sp.add_argument("--data", default=str(REPO_ROOT / ".ancestor-hub-data"))
        sp.add_argument("--governance", default=None)
        sp.add_argument("--backend", default=os.getenv("ANCESTOR_BACKEND", "ollama"))
        sp.add_argument("--model", default=None)
        sp.add_argument("--backend-url", default=None)
        sp.add_argument("--checkpoint", default=None)
        sp.add_argument("--tokenizer", default=None)
        sp.add_argument("--workspace", default=str(REPO_ROOT))

    boot = sub.add_parser("bootstrap", help="Verify & index all 11 works and lock Constitution")
    boot.add_argument("--data", default=str(REPO_ROOT / ".ancestor-hub-data"))
    boot.add_argument("--governance", default=None)

    srch = sub.add_parser("search", help="Direct SHA-256 verified search across all 11 works")
    srch.add_argument("query")
    srch.add_argument("--data", default=str(REPO_ROOT / ".ancestor-hub-data"))
    srch.add_argument("--document", default=None)
    srch.add_argument("--limit", type=int, default=5)

    chat = sub.add_parser("chat", help="Interactive terminal REPL for any Personal Hub module")
    add_common(chat)
    chat.add_argument("--module", default="conversation",
                      choices=("conversation", "scholarship", "coding", "business", "trading", "writing"))

    ver = sub.add_parser("verify", help="Run the 7-probe Standard Verification Battery")
    add_common(ver)
    ver.add_argument("--output", default=None)

    srv = sub.add_parser("serve", help="Start private loopback HTTP API & Workbench UI")
    add_common(srv)
    srv.add_argument("--bind", default="127.0.0.1")
    srv.add_argument("--port", type=int, default=8780)
    srv.add_argument("--token", default=os.getenv("ANCESTOR_HUB_TOKEN", ""))
    srv.add_argument("--no-ui", action="store_true")

    sub.add_parser("audit-sovereignty", help="Audit ancestor/ for external licenses or cloud API URLs")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "bootstrap":
        data_root = Path(args.data).resolve()
        gov_path = Path(args.governance).resolve() if args.governance else data_root / "governance.json"
        info = bootstrap_sovereign_library(REPO_ROOT, data_root, gov_path)
        print(json.dumps(info, indent=2))
        return 0

    if args.command == "search":
        data_root = Path(args.data).resolve()
        if not (data_root / "index.sqlite3").exists():
            bootstrap_sovereign_library(REPO_ROOT, data_root, data_root / "governance.json")
        retriever = CorpusRetriever(Corpus(data_root))
        items = retriever.search(args.query, limit=args.limit, document_id=args.document)
        print(json.dumps([i.to_dict() for i in items], indent=2, ensure_ascii=False))
        return 0

    if args.command == "audit-sovereignty":
        report = audit_code_sovereignty()
        print(json.dumps(report, indent=2))
        return 0 if report["clean"] else 1

    hub = _open_hub(args)

    if args.command == "verify":
        health = hub.controller.backend.health()
        if not health.ok:
            print(json.dumps({"error": "Backend not ready", "health": health.__dict__}, indent=2))
            return 2
        report = run_standard_verification(hub)
        rendered = json.dumps(report, indent=2, ensure_ascii=False)
        if args.output:
            Path(args.output).write_text(rendered, encoding="utf-8")
        print(rendered)
        return 0 if report["all_passed"] else 1

    if args.command == "serve":
        token = args.token if len(args.token) >= 32 else secrets.token_hex(24)
        server = create_hub_server(
            hub,
            bind=args.bind,
            port=args.port,
            auth_token=token,
            enable_local_ui=not args.no_ui,
        )
        print(f"Ancestor Sovereign Hub listening on http://{args.bind}:{args.port}")
        print(f"Backend: {hub.controller.backend.name} ({hub.controller.backend.model_id})")
        print(f"Constitution SHA-256: {hub.controller.constitution_sha}")
        if not args.token:
            print(f"Generated session Bearer token: {token}")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            server.shutdown()
        return 0

    if args.command == "chat":
        module = args.module
        print(f"Ancestor Sovereign Hub REPL | module={module} | backend={hub.controller.backend.name}:{hub.controller.backend.model_id}")
        print("Type /mode <name> to switch module, /quit to exit.")
        while True:
            try:
                line = input(f"\n[{module}]> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                return 0
            if not line:
                continue
            if line in {"/quit", "/exit"}:
                return 0
            if line.startswith("/mode "):
                candidate = line.split(None, 1)[1].strip().lower()
                if candidate in {"conversation", "scholarship", "coding", "business", "trading", "writing"}:
                    module = candidate
                    print(f"Switched active module to: {module}")
                else:
                    print(f"Unknown module: {candidate}")
                continue
            try:
                res = hub.run_module(module, line)
                print("\n" + res.answer)
                cites = ", ".join(res.verdict.get("cited_ids", [])) or "none"
                print(f"\n-- [GATE PASSED | attempts={res.attempts} | {res.latency_ms}ms | cites={cites}] --")
            except GateRejectedError as exc:
                print(f"\n[GATE REJECTED] {exc}", file=sys.stderr)
            except Exception as exc:
                print(f"\n[ERROR] {exc}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
