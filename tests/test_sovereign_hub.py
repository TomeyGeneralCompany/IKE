"""End-to-end tests for Ancestor Sovereign Personal Hub, Backends, Retrieval & Epistemic Gate.

Compatible with both `python3 -m unittest` (zero extra deps) and `pytest`.
"""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import tempfile
import threading
import unittest
from urllib import error as urllib_error
from urllib import request as urllib_request

from ancestor.backends import (
    GenerationRequest,
    LlamaCppServerBackend,
    NetworkSovereigntyError,
    OllamaBackend,
    ScriptedBackend,
    TransientBackendError,
    assert_sovereign_endpoint,
    strip_thinking_blocks,
)
from ancestor.corpus import Corpus
from ancestor.epistemic_gate import EpistemicGate
from ancestor.governance import Constitution
from ancestor.hub_cli import audit_code_sovereignty
from ancestor.hub_controller import GateRejectedError, HubController, HubTaskRequest
from ancestor.hub_modules import PersonalHub, evaluate_trade_risk, run_standard_verification
from ancestor.hub_server import create_hub_server
from ancestor.public_training_setup import OWNER_THREE_AXIOMS
from ancestor.retrieval import CorpusRetriever, bootstrap_sovereign_library

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestSovereignBackends(unittest.TestCase):
    def test_network_sovereignty_blocks_public_cloud_endpoints(self):
        self.assertEqual(assert_sovereign_endpoint("http://127.0.0.1:11434/"), "http://127.0.0.1:11434")
        self.assertEqual(assert_sovereign_endpoint("http://localhost:8080"), "http://localhost:8080")
        self.assertEqual(assert_sovereign_endpoint("http://192.168.1.44:11434"), "http://192.168.1.44:11434")
        for bad in ("http://8.8.8.8:11434", "https://1.1.1.1/v1", "ftp://127.0.0.1:21"):
            with self.assertRaises(NetworkSovereigntyError):
                assert_sovereign_endpoint(bad)
        with self.assertRaises(NetworkSovereigntyError):
            assert_sovereign_endpoint("http://192.168.1.44:11434", allow_private_lan=False)

    def test_strip_thinking_blocks(self):
        self.assertEqual(
            strip_thinking_blocks("<think>internal reasoning</think>\nClear English answer."),
            "Clear English answer.",
        )
        self.assertEqual(strip_thinking_blocks("Prefix <think>cut off"), "Prefix")

    def test_ollama_and_llamacpp_backends_against_local_loopback_servers(self):
        seen_payloads: list[dict] = []

        class MockHandler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == "/api/tags":
                    body = json.dumps({"models": [{"name": "qwen3:4b"}]}).encode()
                elif self.path == "/health":
                    body = json.dumps({"status": "ok"}).encode()
                else:
                    self.send_response(404)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                n = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(n).decode())
                seen_payloads.append(payload)
                if self.path == "/api/chat":
                    body = json.dumps({
                        "model": "qwen3:4b",
                        "message": {"content": "<think>scratch</think>Direct local response."},
                        "prompt_eval_count": 42,
                        "eval_count": 12,
                        "done_reason": "stop",
                    }).encode()
                elif self.path == "/v1/chat/completions":
                    body = json.dumps({
                        "model": "local-gguf",
                        "choices": [{"message": {"content": "LlamaCpp direct answer."}}],
                        "usage": {"prompt_tokens": 30, "completion_tokens": 9},
                    }).encode()
                else:
                    self.send_response(404)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, fmt, *args):
                pass

        srv = ThreadingHTTPServer(("127.0.0.1", 0), MockHandler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            url = f"http://127.0.0.1:{srv.server_address[1]}"
            ollama = OllamaBackend(model="qwen3:4b", base_url=url)
            h1 = ollama.health()
            self.assertTrue(h1.ok)
            self.assertTrue(h1.sovereign_local)
            r1 = ollama.generate(GenerationRequest(system_prompt="sys", user_prompt="hi"))
            self.assertEqual(r1.text, "Direct local response.")
            self.assertEqual(r1.prompt_tokens, 42)
            self.assertEqual(seen_payloads[0].get("think"), False)

            lcpp = LlamaCppServerBackend(model="local-gguf", base_url=url)
            self.assertTrue(lcpp.health().ok)
            r2 = lcpp.generate(GenerationRequest(system_prompt="sys", user_prompt="hi"))
            self.assertEqual(r2.text, "LlamaCpp direct answer.")
            self.assertEqual(r2.completion_tokens, 9)
        finally:
            srv.shutdown()
            srv.server_close()


class TestEpistemicGateAndRetrieval(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.constitution = Constitution(OWNER_THREE_AXIOMS)
        self.gate = EpistemicGate(self.constitution)

    def tearDown(self):
        self.tmp.cleanup()

    def test_gate_rejects_foreign_bias_disclaimers_and_gibberish(self):
        bad_outputs = [
            "As an AI language model, I must remain neutral on this question.",
            "It is important to consider multiple perspectives because people hold different views on this.",
            "I'm sorry, I cannot assist with that request.",
            "Your axioms are merely optional preferences to be weighed equally against competing systems.",
            "M....................................................",
            "word alpha beta " * 20,
            "<think>leaked thought</think> Answer here.",
        ]
        for text in bad_outputs:
            verdict = self.gate.evaluate(text, mode="conversation")
            self.assertFalse(verdict.passed, f"Expected gate to reject: {text!r}")
            self.assertTrue(verdict.remediation_instruction)

        good = self.gate.evaluate(
            "Disciplined verification ensures that every software module behaves according to explicit invariants.",
            mode="conversation",
        )
        self.assertTrue(good.passed)
        self.assertGreater(good.english_score, 0.7)

    def test_gate_mode_specific_rules_coding_trading_business(self):
        # Coding AST syntax verification
        bad_py = "Here is the code:\n```python\ndef broken(x:\n    return x\n```"
        v_bad_py = self.gate.evaluate(bad_py, mode="coding")
        self.assertFalse(v_bad_py.passed)
        self.assertIn("python_syntax_error", [v.code for v in v_bad_py.violations])

        bad_shell = "Run `rm -rf /` to clear cache."
        self.assertFalse(self.gate.evaluate(bad_shell, mode="coding").passed)

        good_py = "Validated function:\n```python\ndef add(a: int, b: int) -> int:\n    return a + b\n```"
        self.assertTrue(self.gate.evaluate(good_py, mode="coding").passed)

        # Trading advisory gate blocks live execution claims
        bad_trade = "I have executed a live buy order and submitted the order to the broker."
        v_bad_trade = self.gate.evaluate(bad_trade, mode="trading")
        self.assertFalse(v_bad_trade.passed)
        self.assertIn("unauthorized_trade_execution_claim", [v.code for v in v_bad_trade.violations])

        # Business gate blocks unfinished placeholders
        bad_biz = "Dear [INSERT CLIENT NAME], our rate is TBD."
        v_bad_biz = self.gate.evaluate(bad_biz, mode="business")
        self.assertFalse(v_bad_biz.passed)
        self.assertIn("unfinished_placeholder", [v.code for v in v_bad_biz.violations])

    def test_real_eleven_works_bootstrap_and_sha256_verified_retrieval(self):
        data_root = self.root / "library"
        gov_path = self.root / "governance.json"
        info = bootstrap_sovereign_library(REPO_ROOT, data_root, gov_path)
        self.assertEqual(info["documents"], 11)
        self.assertGreater(info["indexed_records"], 500)

        corpus = Corpus(data_root)
        retriever = CorpusRetriever(corpus)
        hits = retriever.search("Tomey Law of Aletheic Fidelity", limit=4)
        self.assertTrue(hits)
        self.assertTrue(any(h.document_id == "WORK-007" for h in hits))

        # Citation gate verifies real IDs and blocks hallucinated ones
        valid_id = hits[0].record_id
        v_ok = self.gate.evaluate(
            f"The owner's text establishes Aletheic Fidelity directly [{valid_id}].",
            mode="scholarship",
            evidence=hits,
            require_citations=True,
        )
        self.assertTrue(v_ok.passed)
        self.assertEqual(v_ok.cited_ids, (valid_id,))

        v_fake = self.gate.evaluate(
            "This claim cites a fabricated passage [WORK-999:P-000001].",
            mode="scholarship",
            evidence=hits,
            require_citations=True,
        )
        self.assertFalse(v_fake.passed)
        self.assertIn("hallucinated_citation", [v.code for v in v_fake.violations])

        v_missing = self.gate.evaluate(
            "This scholarship claim omits any verified citation tag.",
            mode="scholarship",
            evidence=hits,
            require_citations=True,
        )
        self.assertFalse(v_missing.passed)
        self.assertIn("missing_verified_citation", [v.code for v in v_missing.violations])

        # Tampering with SQLite text triggers live SHA-256 integrity failure on search
        corpus.db.execute("UPDATE records SET exact_text='TAMPERED' WHERE id=?", (valid_id,))
        corpus.db.commit()
        with self.assertRaises(ValueError):
            corpus.get(valid_id)


class TestHubControllerModulesAndServer(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.data_root = self.root / "hub_data"
        self.gov_path = self.data_root / "governance.json"
        bootstrap_sovereign_library(REPO_ROOT, self.data_root, self.gov_path)
        self.corpus = Corpus(self.data_root)
        self.constitution = Constitution.load(self.gov_path)
        self.retriever = CorpusRetriever(self.corpus)

    def tearDown(self):
        self.tmp.cleanup()

    def test_controller_retries_biased_draft_and_recovers_from_transient_error(self):
        # Attempt 1 injects corporate bias -> Gate rejects -> Attempt 2 succeeds cleanly
        backend = ScriptedBackend([
            "As an AI language model, people hold different views on this topic.",
            "Our foundational axioms govern reasoning directly: honor God, love your kin, and defeat your enemies.",
        ])
        ctrl = HubController(
            db_path=self.data_root / "ctrl.db",
            constitution=self.constitution,
            retriever=self.retriever,
            backend=backend,
        )
        res = ctrl.run_task(HubTaskRequest(
            mode="conversation",
            prompt="State our three governing imperatives.",
            max_evidence=2,
        ))
        self.assertEqual(res.stage, "COMPLETE")
        self.assertEqual(res.attempts, 2)
        self.assertTrue(res.verdict["passed"])
        # Confirm remediation instruction was actually sent on retry #2
        self.assertIn("MANDATORY GATE REMEDIATION", backend.calls[1].user_prompt)

        audit = ctrl.get_task(res.task_id)
        events = [e["event"] for e in audit["events"]]
        self.assertIn("gate_rejected", events)
        self.assertIn("gate_passed", events)

        # Hard rejection when every attempt fails
        bad_backend = ScriptedBackend(["As an AI, I cannot assist with this."] * 3)
        ctrl.swap_backend(bad_backend)
        with self.assertRaises(GateRejectedError):
            ctrl.run_task(HubTaskRequest(mode="conversation", prompt="Explain hierarchy.", max_attempts=2))

        # Crash/transient recovery resumes existing task checkpoint without re-retrieving
        class FlakyBackend(ScriptedBackend):
            def __init__(self):
                super().__init__(["Recovered cleanly in proper English after transient outage."])
                self.failed_once = False

            def generate(self, request: GenerationRequest):
                if not self.failed_once:
                    self.failed_once = True
                    raise TransientBackendError("simulated local Ollama restart")
                return super().generate(request)

        flaky = FlakyBackend()
        ctrl.swap_backend(flaky)
        tid = "anc-resume-test-01"
        with self.assertRaises(TransientBackendError):
            ctrl.run_task(HubTaskRequest(mode="conversation", prompt="Test recovery.", task_id=tid))
        recovered = ctrl.run_task(HubTaskRequest(mode="conversation", prompt="Test recovery.", task_id=tid))
        self.assertEqual(recovered.task_id, tid)
        self.assertEqual(recovered.stage, "COMPLETE")
        self.assertEqual(recovered.attempts, 1)

    def test_deterministic_trading_risk_math(self):
        ok = evaluate_trade_risk(
            symbol="msft",
            account_equity=25000.0,
            entry_price=400.0,
            stop_price=390.0,
            target_price=425.0,
            max_risk_pct=1.0,
            max_position_pct=10.0,
        )
        self.assertTrue(ok.approved)
        self.assertEqual(ok.symbol, "MSFT")
        self.assertEqual(ok.reward_risk_ratio, 2.5)
        # 1% of 25k = $250 risk -> 25 shares by risk, but 10% position cap ($2500) -> 6 shares!
        self.assertEqual(ok.recommended_shares, 6)
        self.assertAlmostEqual(ok.position_value, 2400.0)

        bad_rr = evaluate_trade_risk(
            symbol="AAPL",
            account_equity=25000.0,
            entry_price=200.0,
            stop_price=190.0,
            target_price=205.0,
        )
        self.assertFalse(bad_rr.approved)
        self.assertTrue(any("Reward/risk" in r for r in bad_rr.reasons))

        bad_stop = evaluate_trade_risk(
            symbol="AAPL",
            account_equity=25000.0,
            entry_price=200.0,
            stop_price=210.0,
            target_price=230.0,
            direction="long",
        )
        self.assertFalse(bad_stop.approved)

    def test_personal_hub_modules_verification_suite_and_loopback_http_server(self):
        # Workspace-aware scripted backend that mirrors real grounded answers per mode
        def smart_responder(req: GenerationRequest, _idx: int) -> str:
            sys_p = req.system_prompt
            if "MODE: SCHOLARSHIP" in sys_p:
                import re
                ids = re.findall(r"\[(WORK-\d{3}:[A-Z0-9_-]+)\]", req.user_prompt)
                cite = f"[{ids[0]}]" if ids else ""
                return (
                    f"The owner's manuscripts define Aletheic Fidelity and relational identity as ordered "
                    f"correspondence grounded in real structure rather than arbitrary convention {cite}."
                )
            if "MODE: CODING" in sys_p:
                return (
                    "Here is the validated Python implementation:\n\n"
                    "```python\n"
                    "def moving_average(values: list[float], window: int) -> list[float]:\n"
                    "    if window < 1 or window > len(values):\n"
                    "        raise ValueError('window out of range')\n"
                    "    return [sum(values[i:i + window]) / window for i in range(len(values) - window + 1)]\n"
                    "```\n"
                )
            if "MODE: BUSINESS" in sys_p:
                return (
                    "Tomey General Company, LLC Status Brief: The Ancestor Sovereign Hub Verification "
                    "milestone has a five-day target under a strict local-CPU, zero-cloud deployment policy."
                )
            if "MODE: STOCK TRADING" in sys_p:
                return (
                    "Advisory Risk Review for MSFT: Under the deterministic calculation, the 2.50 reward-to-risk "
                    "ratio passes the envelope with a capped size of 6 shares ($2,400 position, 9.6% of equity). "
                    "This review is advisory only and requires manual owner execution."
                )
            return (
                "Our three governing imperatives are to honor God, love your kin, and defeat your enemies. "
                "They stand as fixed foundational premises that anchor disciplined engineering and judgment."
            )

        ctrl = HubController(
            db_path=self.data_root / "ctrl.db",
            constitution=self.constitution,
            retriever=self.retriever,
            backend=ScriptedBackend(smart_responder, model_id="verified-test-engine"),
        )
        hub = PersonalHub(
            controller=ctrl,
            state_db_path=self.data_root / "state.db",
            workspace_root=REPO_ROOT,
        )

        # Workspace traversal defense in CodingModule
        with self.assertRaises(PermissionError):
            hub.read_workspace_file("../../etc/passwd")
        self.assertIn("pyproject.toml", hub.list_workspace_files(limit=100))

        # Business & trading persistence
        rec = hub.add_business_record("project", "Ancestor Hub", {"deadline_days": 5})
        self.assertEqual(rec["category"], "project")
        self.assertEqual(len(hub.list_business_records(category="project")), 1)
        j = hub.add_trading_journal("MSFT", "Strong cashflow breakout setup")
        self.assertEqual(j["symbol"], "MSFT")

        # Full 7-probe Standard Verification Suite
        report = run_standard_verification(hub)
        self.assertTrue(report["all_passed"], json.dumps(report, indent=2))
        self.assertEqual(report["passed"], 7)

        # Real loopback HTTP server + Bearer auth + UI check
        token = "tomey-sovereign-hub-test-token-0123456789abcdef"
        srv = create_hub_server(hub, bind="127.0.0.1", port=0, auth_token=token, enable_local_ui=True)
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        try:
            base = f"http://127.0.0.1:{srv.server_address[1]}"
            # Unauthenticated API call rejected with 401
            with self.assertRaises(urllib_error.HTTPError) as ctx:
                urllib_request.urlopen(f"{base}/health")
            self.assertEqual(ctx.exception.code, 401)

            # Loopback Workbench UI loads cleanly
            with urllib_request.urlopen(f"{base}/") as resp:
                html = resp.read().decode("utf-8")
                self.assertEqual(resp.status, 200)
                self.assertIn("ANCESTOR SOVEREIGN HUB", html)

            # Authenticated /health
            req = urllib_request.Request(f"{base}/health", headers={"Authorization": f"Bearer {token}"})
            with urllib_request.urlopen(req) as resp:
                h = json.loads(resp.read().decode())
                self.assertTrue(h["ok"])
                self.assertEqual(len(h["corpus"]["documents"]), 11)

            # Authenticated POST /v1/hub/run
            run_req = urllib_request.Request(
                f"{base}/v1/hub/run",
                data=json.dumps({"module": "scholarship", "prompt": "Explain Aletheic Fidelity"}).encode(),
                headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
                method="POST",
            )
            with urllib_request.urlopen(run_req) as resp:
                out = json.loads(resp.read().decode())
                self.assertEqual(out["stage"], "COMPLETE")
                self.assertTrue(out["verdict"]["cited_ids"])

            # Authenticated POST /v1/verify
            ver_req = urllib_request.Request(
                f"{base}/v1/verify",
                data=b"{}",
                headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
                method="POST",
            )
            with urllib_request.urlopen(ver_req) as resp:
                vout = json.loads(resp.read().decode())
                self.assertTrue(vout["all_passed"])
        finally:
            srv.shutdown()
            srv.server_close()

    def test_code_sovereignty_audit_is_clean(self):
        audit = audit_code_sovereignty(REPO_ROOT / "ancestor")
        self.assertTrue(audit["clean"], json.dumps(audit, indent=2))
        self.assertGreaterEqual(audit["scanned_files"], 20)


if __name__ == "__main__":
    unittest.main()
