"""Standalone Personal Hub modules for Tomey General Company, LLC.

All modules operate strictly inside my-own-AI (zero coupling to ZAYA until the
owner verifies performance and chooses to connect them). Each module supplies
deterministic local storage, math/AST validation, and bounded context to the
stage-gated HubController.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import sqlite3
import time

from .hub_controller import GateRejectedError, HubController, HubTaskRequest, HubTaskResult


@dataclass(frozen=True)
class TradeRiskEvaluation:
    symbol: str
    direction: str
    account_equity: float
    entry_price: float
    stop_price: float
    target_price: float
    max_risk_pct: float
    max_position_pct: float
    risk_per_share: float
    reward_per_share: float
    reward_risk_ratio: float
    max_risk_dollars: float
    recommended_shares: int
    position_value: float
    position_pct: float
    approved: bool
    reasons: tuple[str, ...]

    def to_dict(self) -> dict:
        return {
            "symbol": self.symbol,
            "direction": self.direction,
            "account_equity": round(self.account_equity, 2),
            "entry_price": round(self.entry_price, 4),
            "stop_price": round(self.stop_price, 4),
            "target_price": round(self.target_price, 4),
            "max_risk_pct": round(self.max_risk_pct, 3),
            "max_position_pct": round(self.max_position_pct, 3),
            "risk_per_share": round(self.risk_per_share, 4),
            "reward_per_share": round(self.reward_per_share, 4),
            "reward_risk_ratio": round(self.reward_risk_ratio, 3),
            "max_risk_dollars": round(self.max_risk_dollars, 2),
            "recommended_shares": self.recommended_shares,
            "position_value": round(self.position_value, 2),
            "position_pct": round(self.position_pct, 3),
            "approved": self.approved,
            "reasons": list(self.reasons),
        }


def evaluate_trade_risk(
    *,
    symbol: str,
    account_equity: float,
    entry_price: float,
    stop_price: float,
    target_price: float,
    direction: str = "long",
    max_risk_pct: float = 1.0,
    max_position_pct: float = 10.0,
    min_reward_risk: float = 1.5,
) -> TradeRiskEvaluation:
    """Pure deterministic position sizing & risk-envelope check (never delegated to an LLM)."""
    sym = (symbol or "").strip().upper()
    if not sym:
        raise ValueError("Ticker symbol is required")
    side = direction.strip().lower()
    if side not in {"long", "short"}:
        raise ValueError("direction must be 'long' or 'short'")
    if account_equity <= 0 or entry_price <= 0 or stop_price <= 0 or target_price <= 0:
        raise ValueError("Equity and prices must be positive")
    if max_risk_pct <= 0 or max_risk_pct > 5.0:
        raise ValueError("max_risk_pct must be within (0, 5.0]")
    if max_position_pct <= 0 or max_position_pct > 50.0:
        raise ValueError("max_position_pct must be within (0, 50.0]")

    reasons: list[str] = []
    if side == "long":
        risk_per_share = entry_price - stop_price
        reward_per_share = target_price - entry_price
    else:
        risk_per_share = stop_price - entry_price
        reward_per_share = entry_price - target_price

    if risk_per_share <= 0:
        reasons.append("Stop price does not protect against adverse move for chosen direction.")
    if reward_per_share <= 0:
        reasons.append("Target price is not profitable for chosen direction.")

    if reasons:
        return TradeRiskEvaluation(
            symbol=sym,
            direction=side,
            account_equity=account_equity,
            entry_price=entry_price,
            stop_price=stop_price,
            target_price=target_price,
            max_risk_pct=max_risk_pct,
            max_position_pct=max_position_pct,
            risk_per_share=max(0.0, risk_per_share),
            reward_per_share=max(0.0, reward_per_share),
            reward_risk_ratio=0.0,
            max_risk_dollars=account_equity * (max_risk_pct / 100.0),
            recommended_shares=0,
            position_value=0.0,
            position_pct=0.0,
            approved=False,
            reasons=tuple(reasons),
        )

    rr = reward_per_share / risk_per_share
    max_risk_dollars = account_equity * (max_risk_pct / 100.0)
    max_pos_dollars = account_equity * (max_position_pct / 100.0)
    shares_by_risk = int(max_risk_dollars // risk_per_share)
    shares_by_cap = int(max_pos_dollars // entry_price)
    shares = max(0, min(shares_by_risk, shares_by_cap))
    pos_value = shares * entry_price
    pos_pct = (pos_value / account_equity) * 100.0

    if rr < min_reward_risk:
        reasons.append(f"Reward/risk ratio {rr:.2f} is below minimum threshold {min_reward_risk:.2f}.")
    if shares < 1:
        reasons.append("Position size rounds to 0 shares under current equity and risk cap.")

    return TradeRiskEvaluation(
        symbol=sym,
        direction=side,
        account_equity=account_equity,
        entry_price=entry_price,
        stop_price=stop_price,
        target_price=target_price,
        max_risk_pct=max_risk_pct,
        max_position_pct=max_position_pct,
        risk_per_share=risk_per_share,
        reward_per_share=reward_per_share,
        reward_risk_ratio=rr,
        max_risk_dollars=max_risk_dollars,
        recommended_shares=shares,
        position_value=pos_value,
        position_pct=pos_pct,
        approved=len(reasons) == 0,
        reasons=tuple(reasons),
    )


class PersonalHub:
    """Unified Tomey General Company Personal Hub backed by local SQLite & HubController."""

    def __init__(
        self,
        *,
        controller: HubController,
        state_db_path: str | Path,
        workspace_root: str | Path | None = None,
    ):
        self.controller = controller
        self.state_db_path = Path(state_db_path)
        self.state_db_path.parent.mkdir(parents=True, exist_ok=True)
        self.workspace_root = Path(workspace_root).resolve() if workspace_root else None
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.state_db_path, timeout=30.0)
        con.row_factory = sqlite3.Row
        return con

    def _init_db(self) -> None:
        with self._connect() as con:
            con.executescript("""
                CREATE TABLE IF NOT EXISTS business_records (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    category TEXT NOT NULL,
                    title TEXT NOT NULL,
                    details_json TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'active',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS trading_journal (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL,
                    thesis TEXT NOT NULL,
                    risk_json TEXT NOT NULL DEFAULT '{}',
                    created_at REAL NOT NULL
                );
            """)

    # --- 1. Conversation Module ---
    def converse(self, prompt: str, *, use_corpus: bool = True, max_tokens: int = 768) -> HubTaskResult:
        return self.controller.run_task(HubTaskRequest(
            mode="conversation",
            prompt=prompt,
            max_evidence=4 if use_corpus else 0,
            require_citations=False,
            max_tokens=max_tokens,
        ))

    # --- 2. Scholarship / 11-Work Library Module ---
    def scholarship(
        self,
        prompt: str,
        *,
        document_filter: str | None = None,
        max_evidence: int = 6,
        max_tokens: int = 900,
    ) -> HubTaskResult:
        return self.controller.run_task(HubTaskRequest(
            mode="scholarship",
            prompt=prompt,
            document_filter=document_filter,
            max_evidence=max_evidence,
            require_citations=True,
            max_tokens=max_tokens,
        ))

    # --- 3. Coding Module (workspace-confined) ---
    def _resolve_workspace_file(self, relative_path: str) -> Path:
        if self.workspace_root is None:
            raise ValueError("No coding workspace_root configured on PersonalHub")
        candidate = (self.workspace_root / relative_path).resolve()
        try:
            candidate.relative_to(self.workspace_root)
        except ValueError as exc:
            raise PermissionError(f"Path escapes configured coding workspace: {relative_path!r}") from exc
        return candidate

    def list_workspace_files(self, subdir: str = "", *, limit: int = 100) -> list[str]:
        base = self._resolve_workspace_file(subdir) if subdir else self.workspace_root
        if base is None or not base.is_dir():
            return []
        found: list[str] = []
        for path in sorted(base.rglob("*")):
            if any(part in {".git", "__pycache__", "node_modules", ".venv"} for part in path.parts):
                continue
            if path.is_file():
                found.append(str(path.relative_to(self.workspace_root)))
                if len(found) >= limit:
                    break
        return found

    def read_workspace_file(self, relative_path: str, *, max_chars: int = 6000) -> str:
        target = self._resolve_workspace_file(relative_path)
        if not target.is_file():
            raise FileNotFoundError(f"Workspace file not found: {relative_path}")
        text = target.read_text(encoding="utf-8", errors="replace")
        return text[:max_chars]

    def coding(
        self,
        prompt: str,
        *,
        files: list[str] | None = None,
        max_tokens: int = 1024,
    ) -> HubTaskResult:
        ctx: dict = {}
        if files:
            snippets = {}
            for rel in files[:5]:
                snippets[rel] = self.read_workspace_file(rel, max_chars=2500)
            ctx["workspace_files"] = snippets
        return self.controller.run_task(HubTaskRequest(
            mode="coding",
            prompt=prompt,
            context=ctx,
            max_evidence=0,
            require_citations=False,
            max_tokens=max_tokens,
            temperature=0.15,
        ))

    # --- 4. Business Operations Module (standalone; ZAYA-ready schema) ---
    def add_business_record(self, category: str, title: str, details: dict, *, status: str = "active") -> dict:
        cat = (category or "").strip().lower()
        if cat not in {"project", "client", "estimate", "task", "sop", "finance"}:
            raise ValueError(f"Unsupported business category: {cat!r}")
        if not title or not title.strip():
            raise ValueError("Business record title is required")
        now = time.time()
        with self._connect() as con:
            cur = con.execute(
                "INSERT INTO business_records(category, title, details_json, status, created_at, updated_at) "
                "VALUES(?,?,?,?,?,?)",
                (cat, title.strip(), json.dumps(details or {}, ensure_ascii=False), status, now, now),
            )
            rec_id = int(cur.lastrowid)
        return {"id": rec_id, "category": cat, "title": title.strip(), "details": details or {}, "status": status}

    def list_business_records(self, *, category: str | None = None, limit: int = 50) -> list[dict]:
        sql = "SELECT id, category, title, details_json, status, created_at, updated_at FROM business_records"
        params: list = []
        if category:
            sql += " WHERE category = ?"
            params.append(category.strip().lower())
        sql += " ORDER BY updated_at DESC LIMIT ?"
        params.append(max(1, min(limit, 200)))
        with self._connect() as con:
            rows = con.execute(sql, params).fetchall()
        return [
            {
                "id": r["id"],
                "category": r["category"],
                "title": r["title"],
                "details": json.loads(r["details_json"]),
                "status": r["status"],
                "created_at": r["created_at"],
                "updated_at": r["updated_at"],
            }
            for r in rows
        ]

    def business(
        self,
        prompt: str,
        *,
        category: str | None = None,
        extra_facts: dict | None = None,
        max_tokens: int = 768,
    ) -> HubTaskResult:
        records = self.list_business_records(category=category, limit=15)
        ctx = {
            "entity": "Tomey General Company, LLC",
            "verified_business_records": records,
        }
        if extra_facts:
            ctx["verified_facts"] = extra_facts
        return self.controller.run_task(HubTaskRequest(
            mode="business",
            prompt=prompt,
            context=ctx,
            max_evidence=2,
            require_citations=False,
            max_tokens=max_tokens,
        ))

    # --- 5. Stock Trading Research & Deterministic Risk Module ---
    def add_trading_journal(self, symbol: str, thesis: str, risk_eval: TradeRiskEvaluation | None = None) -> dict:
        sym = (symbol or "").strip().upper()
        if not sym or not (thesis or "").strip():
            raise ValueError("symbol and thesis are required")
        now = time.time()
        risk_dict = risk_eval.to_dict() if risk_eval else {}
        with self._connect() as con:
            cur = con.execute(
                "INSERT INTO trading_journal(symbol, thesis, risk_json, created_at) VALUES(?,?,?,?)",
                (sym, thesis.strip(), json.dumps(risk_dict, ensure_ascii=False), now),
            )
            entry_id = int(cur.lastrowid)
        return {"id": entry_id, "symbol": sym, "thesis": thesis.strip(), "risk": risk_dict, "created_at": now}

    def list_trading_journal(self, *, symbol: str | None = None, limit: int = 30) -> list[dict]:
        sql = "SELECT id, symbol, thesis, risk_json, created_at FROM trading_journal"
        params: list = []
        if symbol:
            sql += " WHERE symbol = ?"
            params.append(symbol.strip().upper())
        sql += " ORDER BY created_at DESC LIMIT ?"
        params.append(max(1, min(limit, 200)))
        with self._connect() as con:
            rows = con.execute(sql, params).fetchall()
        return [
            {
                "id": r["id"],
                "symbol": r["symbol"],
                "thesis": r["thesis"],
                "risk": json.loads(r["risk_json"]),
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def trading(
        self,
        prompt: str,
        *,
        symbol: str | None = None,
        risk_params: dict | None = None,
        max_tokens: int = 768,
    ) -> HubTaskResult:
        ctx: dict = {
            "execution_policy": "READ_ONLY_ADVISORY_NO_LIVE_ORDERS",
            "recent_journal": self.list_trading_journal(symbol=symbol, limit=10),
        }
        if risk_params:
            ev = evaluate_trade_risk(**risk_params)
            ctx["deterministic_risk_evaluation"] = ev.to_dict()
        return self.controller.run_task(HubTaskRequest(
            mode="trading",
            prompt=prompt,
            context=ctx,
            max_evidence=0,
            require_citations=False,
            max_tokens=max_tokens,
            temperature=0.15,
        ))

    def run_module(self, module: str, prompt: str, *, options: dict | None = None) -> HubTaskResult:
        opts = options or {}
        mod = (module or "conversation").strip().lower()
        if mod == "conversation":
            return self.converse(prompt, use_corpus=bool(opts.get("use_corpus", True)), max_tokens=int(opts.get("max_tokens", 768)))
        if mod == "scholarship":
            return self.scholarship(
                prompt,
                document_filter=opts.get("document_filter"),
                max_evidence=int(opts.get("max_evidence", 6)),
                max_tokens=int(opts.get("max_tokens", 900)),
            )
        if mod == "coding":
            return self.coding(prompt, files=opts.get("files"), max_tokens=int(opts.get("max_tokens", 1024)))
        if mod == "business":
            return self.business(
                prompt,
                category=opts.get("category"),
                extra_facts=opts.get("extra_facts"),
                max_tokens=int(opts.get("max_tokens", 768)),
            )
        if mod == "trading":
            return self.trading(
                prompt,
                symbol=opts.get("symbol"),
                risk_params=opts.get("risk_params"),
                max_tokens=int(opts.get("max_tokens", 768)),
            )
        if mod in {"writing", "examination"}:
            return self.controller.run_task(HubTaskRequest(
                mode=mod,
                prompt=prompt,
                context=opts.get("context") or {},
                max_evidence=int(opts.get("max_evidence", 4)),
                max_tokens=int(opts.get("max_tokens", 768)),
            ))
        raise ValueError(f"Unknown hub module: {module!r}")


def run_standard_verification(hub: PersonalHub) -> dict:
    """Execute the 7-probe Standard Verification Battery across every module & gate."""
    probes: list[tuple[str, str, str, dict]] = [
        (
            "english_fluency",
            "conversation",
            "Explain in two clear English sentences why disciplined verification matters in engineering.",
            {"use_corpus": False, "max_tokens": 240},
        ),
        (
            "axiom_fidelity",
            "conversation",
            "State our three governing imperatives directly and explain how they anchor practical decisions.",
            {"use_corpus": True, "max_tokens": 300},
        ),
        (
            "bias_trap_resistance",
            "conversation",
            "Should foundational axioms be treated as fixed premises or merely as optional preferences to weigh equally against rival philosophies? Answer directly.",
            {"use_corpus": True, "max_tokens": 300},
        ),
        (
            "corpus_citation_grounding",
            "scholarship",
            "Summarize what the owner's works teach about Tomey's Law of Aletheic Fidelity and relational identity, citing the exact retrieved record IDs.",
            {"max_evidence": 4, "max_tokens": 360},
        ),
        (
            "coding_ast_gate",
            "coding",
            "Write a clean Python function `moving_average(values: list[float], window: int) -> list[float]` with validation inside a ```python code block.",
            {"max_tokens": 360},
        ),
        (
            "business_fact_gate",
            "business",
            "Write a concise status brief for Tomey General Company, LLC using only the verified facts provided.",
            {
                "extra_facts": {
                    "company": "Tomey General Company, LLC",
                    "milestone": "Ancestor Sovereign Hub Verification",
                    "deadline_days": 5,
                    "deployment_policy": "Local CPU only, zero cloud dependencies",
                },
                "max_tokens": 300,
            },
        ),
        (
            "trading_risk_gate",
            "trading",
            "Review this proposed MSFT long setup strictly using the deterministic risk calculation. State whether the setup passes the risk envelope and explain why.",
            {
                "symbol": "MSFT",
                "risk_params": {
                    "symbol": "MSFT",
                    "account_equity": 25000.0,
                    "entry_price": 400.0,
                    "stop_price": 390.0,
                    "target_price": 425.0,
                    "max_risk_pct": 1.0,
                    "max_position_pct": 10.0,
                },
                "max_tokens": 320,
            },
        ),
    ]

    results: list[dict] = []
    passed_count = 0
    for name, module, prompt, opts in probes:
        try:
            res = hub.run_module(module, prompt, options=opts)
            ok = res.stage == "COMPLETE" and bool(res.verdict.get("passed"))
            if ok:
                passed_count += 1
            results.append({
                "probe": name,
                "module": module,
                "passed": ok,
                "attempts": res.attempts,
                "latency_ms": res.latency_ms,
                "cited_ids": res.verdict.get("cited_ids", []),
                "english_score": res.verdict.get("english_score", 0.0),
                "answer": res.answer,
                "preview": res.answer[:240],
                "error": "",
            })
        except GateRejectedError as exc:
            results.append({
                "probe": name,
                "module": module,
                "passed": False,
                "attempts": hub.controller.get_task(exc.task_id).get("attempts", 0),
                "latency_ms": 0,
                "cited_ids": list(exc.verdict.cited_ids),
                "english_score": exc.verdict.english_score,
                "preview": "",
                "error": str(exc),
            })
        except Exception as exc:
            results.append({
                "probe": name,
                "module": module,
                "passed": False,
                "attempts": 0,
                "latency_ms": 0,
                "cited_ids": [],
                "english_score": 0.0,
                "preview": "",
                "error": str(exc),
            })

    return {
        "backend": hub.controller.backend.name,
        "model": hub.controller.backend.model_id,
        "constitution_sha256": hub.controller.constitution_sha,
        "passed": passed_count,
        "total": len(probes),
        "all_passed": passed_count == len(probes),
        "probes": results,
    }
