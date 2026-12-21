"""Tests for the zero-GPU Silica Animis upgrades:
- AnimisMemory persistent cross-session SQLite memory
- WorkspaceToolbox & AgentRunner bounded sandboxed tool-use loop
- LiveController epistemic modes (/mode), memory injection, direct tools, and /agent
- FatherSonRuntime wider rails & rolling conversation recap
- Web UI /api/memory CRUD + expanded rail forwarding
"""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from ancestor.agent_loop import (
    AgentRunner,
    WorkspaceToolbox,
    handle_direct_tool_command,
    parse_tool_call,
    run_python_sandbox,
    safe_calc,
)
from ancestor.animis_memory import AnimisMemory, handle_memory_command
try:
    import torch  # noqa: F401
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

from ancestor.live_controller import LiveController
from ancestor.replay import conversational_examples
from ancestor.web_ui import IkeWebState, create_server


class TestAnimisMemory(unittest.TestCase):
    def test_persistence_search_and_forget(self):
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "animis.db"
            mem = AnimisMemory(db_path)
            f1 = mem.remember("The owner runs IKE on a CPU-only laptop for Tomey General Company.")
            f2 = mem.remember("Prefer concise direct engineering answers without filler.")
            self.assertGreater(f1.id, 0)
            self.assertEqual(len(mem.list_facts()), 2)

            # Duplicate remember updates cleanly without duplicating rows
            f1_again = mem.remember("The owner runs IKE on a CPU-only laptop for Tomey General Company.")
            self.assertEqual(f1_again.id, f1.id)
            self.assertEqual(len(mem.list_facts()), 2)

            # Episode recording and hybrid search across reload
            mem.record_episode(
                "How should we organize Enoch's coal logistics?",
                "Use the renewable well-farm-foundry tripod backed by emergency depots.",
                mode="planning",
            )
            mem.record_task("Audit coal ratios", "done", "Verified 3-month reserve margin.")

            # Reload from disk in a brand-new instance
            mem2 = AnimisMemory(db_path)
            self.assertEqual(len(mem2.list_facts()), 2)
            self.assertEqual(len(mem2.list_episodes()), 1)

            ctx = mem2.format_prompt_context("What laptop hardware does Tomey General Company use?")
            self.assertIn("Standing owner notes:", ctx)
            self.assertIn("CPU-only laptop", ctx)

            hits = mem2.search("Enoch coal logistics")
            self.assertTrue(hits["episodes"])
            self.assertIn("Enoch", hits["episodes"][0].user_summary)

            # Forget by id and by keyword
            self.assertEqual(mem2.forget(str(f2.id)), 1)
            self.assertEqual(len(mem2.list_facts()), 1)
            self.assertEqual(mem2.forget("laptop"), 1)
            self.assertEqual(len(mem2.list_facts()), 0)

    def test_memory_chat_commands(self):
        with tempfile.TemporaryDirectory() as td:
            mem = AnimisMemory(Path(td) / "animis.db")
            r1 = handle_memory_command("/remember I prefer Python stdlib over heavy packages", mem)
            self.assertIsNotNone(r1)
            self.assertIn("Saved to persistent memory", r1[0])

            r2 = handle_memory_command("remember that my company is Tomey General Company", mem)
            self.assertIsNotNone(r2)
            self.assertIn("Saved to persistent memory", r2[0])

            r3 = handle_memory_command("/memory stdlib", mem)
            self.assertIsNotNone(r3)
            self.assertIn("Python stdlib", r3[0])

            r4 = handle_memory_command("what do you remember about Tomey?", mem)
            self.assertIsNotNone(r4)
            self.assertIn("Tomey General Company", r4[0])

            r5 = handle_memory_command("/forget stdlib", mem)
            self.assertIsNotNone(r5)
            self.assertIn("Removed 1", r5[0])

            # Regular conversation should not be hijacked
            self.assertIsNone(handle_memory_command("Explain how supply and demand work.", mem))


class TestSandboxToolsAndAgentLoop(unittest.TestCase):
    def test_safe_calc_and_python_sandbox(self):
        self.assertEqual(safe_calc("2 + 3 * 4"), "14")
        self.assertAlmostEqual(float(safe_calc("sqrt(144) + 2**3")), 20.0)
        with self.assertRaises(Exception):
            safe_calc("__import__('os').system('echo nope')")

        ok, out = run_python_sandbox("print(sum(range(1, 11)))")
        self.assertTrue(ok)
        self.assertEqual(out.strip(), "55")

        # Network & subprocess imports must be blocked in sandbox
        for bad_code in (
            "import socket\nprint('bad')",
            "import subprocess\nprint('bad')",
            "import urllib.request\nprint('bad')",
        ):
            ok_bad, msg_bad = run_python_sandbox(bad_code)
            self.assertFalse(ok_bad)
            self.assertIn("Blocked", msg_bad)

    def test_workspace_toolbox_jail_and_operations(self):
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td) / "workspace"
            mem = AnimisMemory(Path(td) / "animis.db")
            tb = WorkspaceToolbox(ws, memory=mem, library_search_fn=lambda q: f"Lib hit for {q}")

            # Write, list, read, search inside workspace
            ok, msg = tb.execute("write_note", "notes/plan.txt :: Build Enoch defenses first.")
            self.assertTrue(ok, msg)
            ok, listing = tb.execute("list_files", "")
            self.assertTrue(ok)
            self.assertIn("notes/plan.txt", listing)
            ok, content = tb.execute("read_file", "notes/plan.txt")
            self.assertTrue(ok)
            self.assertIn("Build Enoch defenses", content)
            ok, found = tb.execute("search_files", "Enoch")
            self.assertTrue(ok)
            self.assertIn("notes/plan.txt", found)

            # Path traversal must be rejected
            ok_esc, msg_esc = tb.execute("read_file", "../../etc/passwd")
            self.assertFalse(ok_esc)
            ok_esc2, _ = tb.execute("write_note", "../outside.txt :: nope")
            self.assertFalse(ok_esc2)

            # Library & memory tools
            ok_lib, lib_out = tb.execute("library_search", "covenant")
            self.assertTrue(ok_lib)
            self.assertIn("Lib hit for covenant", lib_out)

            ok_ms, _ = tb.execute("memory_save", "Coal reserve target is 90 days.")
            self.assertTrue(ok_ms)
            ok_mr, mr_out = tb.execute("memory_recall", "coal reserve")
            self.assertTrue(ok_mr)
            self.assertIn("90 days", mr_out)

    def test_agent_runner_multistep_loop_and_direct_commands(self):
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td) / "workspace"
            tb = WorkspaceToolbox(ws)

            # Direct deterministic commands
            c_res = handle_direct_tool_command("/calc (15 * 4) + 7", tb)
            self.assertIsNotNone(c_res)
            self.assertIn("67", c_res[0])

            r_res = handle_direct_tool_command("/run print('hello', 6 * 7)", tb)
            self.assertIsNotNone(r_res)
            self.assertIn("hello 42", r_res[0])

            w_res = handle_direct_tool_command("/write memo.txt :: Ready for review", tb)
            self.assertIsNotNone(w_res)
            rd_res = handle_direct_tool_command("/read memo.txt", tb)
            self.assertIsNotNone(rd_res)
            self.assertIn("Ready for review", rd_res[0])

            # Multi-step AgentRunner loop
            scripted = iter([
                "TOOL: calc | 12 * 12",
                "TOOL: write_note | math.txt :: Twelve squared is 144.",
                "FINAL: 12 squared is 144 and I saved it to math.txt.",
            ])
            events = []
            runner = AgentRunner(tb, max_steps=4, on_event=events.append)
            report = runner.run(
                "Compute 12 squared and save it to math.txt",
                lambda _prompt: next(scripted),
            )
            self.assertGreaterEqual(report.total_duration_s, 0.0)
            self.assertTrue(report.events)
            self.assertEqual(len(report.steps), 2)
            self.assertEqual(report.steps[0].tool, "calc")
            self.assertEqual(report.steps[0].output, "144")
            self.assertIn("144", report.answer)
            self.assertTrue((ws / "math.txt").exists())
            event_kinds = [e["kind"] for e in events]
            self.assertIn("agent_start", event_kinds)
            self.assertIn("agent_tool_call", event_kinds)
            self.assertIn("agent_tool_result", event_kinds)
            self.assertIn("agent_done", event_kinds)

    def test_parse_tool_call_variants(self):
        self.assertEqual(parse_tool_call("TOOL: calc | 2+2"), ("calc", "2+2"))
        self.assertEqual(
            parse_tool_call('{"tool": "read_file", "arg": "notes.txt"}'),
            ("read_file", "notes.txt"),
        )
        self.assertIsNone(parse_tool_call("FINAL: All done."))


class TestLiveControllerAnimisIntegration(unittest.TestCase):
    def test_modes_memory_injection_and_agent_execution(self):
        with tempfile.TemporaryDirectory() as td:
            ctrl = LiveController.startup(home=Path(td))
            axioms_before = tuple(ctrl.constitution.axioms)

            def _ask(q: str, draft_fn=None):
                gen, st = ctrl.review(q, draft_fn)
                return "".join(gen), st

            # Mode switching
            m0, _ = _ask("/mode")
            self.assertIn("balanced", m0)
            m1, _ = _ask("/mode chat")
            self.assertIn("chat", m1)
            self.assertEqual(ctrl.epistemic_mode, "chat")

            # Remember a fact and verify it injects into subsequent draft prompt
            rem, _ = _ask("/remember My flagship game is LAST STAND: Zero Hour.")
            self.assertIn("Saved to persistent memory", rem)

            seen_prompts = []

            def _fake_draft(prompt: str):
                seen_prompts.append(prompt)
                return ("Here is a sharp opening pitch for LAST STAND: Zero Hour focused on fortress-clan survival.", {"tokens_generated": 16})

            reply, _ = _ask("Draft a short pitch for my flagship game LAST STAND: Zero Hour.", _fake_draft)
            self.assertTrue(seen_prompts)
            self.assertIn("Standing owner notes:", seen_prompts[0])
            self.assertIn("LAST STAND: Zero Hour", seen_prompts[0])
            # In chat mode, open-ended draft prose is returned directly without withholding
            self.assertIn("fortress-clan survival", reply)

            # Direct /calc command inside LiveController.review
            calc_out, _ = _ask("/calc 25 * 4")
            self.assertIn("100", calc_out)

            # Multi-step /agent command inside LiveController.review
            agent_replies = iter([
                "TOOL: calc | 365 * 24",
                "FINAL: There are 8,760 hours in a 365-day year.",
            ])
            agent_out, stats = _ask(
                "/agent Calculate how many hours are in a 365-day year.",
                lambda _p: (next(agent_replies), {"tokens_generated": 10}),
            )
            self.assertIn("8,760", agent_out)
            self.assertEqual(stats.get("response_strategy"), "agent_loop")
            self.assertTrue(stats.get("worker_events"))

            # Immutable constitutional axioms must remain strictly unchanged
            self.assertEqual(tuple(ctrl.constitution.axioms), axioms_before)


class TestContextRailsAndWebMemoryAPI(unittest.TestCase):
    def test_training_mix_covers_tools_and_memory(self):
        rows = conversational_examples()
        self.assertGreaterEqual(len(rows), 22)
        self.assertTrue(any("TOOL:" in r["response"] for r in rows))
        self.assertTrue(any("Standing owner notes:" in r["instruction"] for r in rows))

    @unittest.skipUnless(HAS_TORCH, "requires torch")
    def test_rails_and_rolling_recap(self):
        from ancestor.father_son import DEFAULT_RAILS, RailSpec, conversation_prompt

        self.assertIn("writing", DEFAULT_RAILS)
        self.assertIn("agent", DEFAULT_RAILS)
        self.assertGreaterEqual(DEFAULT_RAILS["writing"].max_new_tokens, 600)

        class _MiniRuntime:
            max_seq_len = 85
            _prefix_tokens = 5

            class tok:
                @staticmethod
                def encode(text: str):
                    return text.split()

            @staticmethod
            def select_rail(question, mode=None):
                return RailSpec(name="chat", max_new_tokens=20)

        turns = [
            ("First question about coal mines", "Coal mines power Enoch's furnaces."),
            ("Second question about heirloom seeds", "Kosciusko seeds feed the walled farms."),
            ("Third question about brass presses", "Presses reload brass casings cleanly."),
            ("Fourth question about watch shifts", "Paired shifts keep every wall alert."),
        ]
        prompt, _ = conversation_prompt(_MiniRuntime(), "Summarize the watch plan", turns)
        self.assertIn("Earlier topics discussed:", prompt)
        self.assertIn("Current question: Summarize the watch plan", prompt)

    def test_web_ui_memory_api_and_new_rails(self):
        seen_rails = []

        class _CaptureRuntime:
            _prefix_tokens = 2

            class model:
                class config:
                    num_hidden_layers = 4
                    hidden_size = 64
                    intermediate_size = 128
                    num_attention_heads = 4
                    num_key_value_heads = 2

            def stream(self, prompt: str, rail=None):
                seen_rails.append(rail)
                return iter(["ok"]), {"tokens_generated": 1, "stopped_by": "eos"}

        with tempfile.TemporaryDirectory() as td:
            mem = AnimisMemory(Path(td) / "animis.db")
            state = IkeWebState(runtime=_CaptureRuntime(), model_label="test.ike", int8=False, memory=mem)
            server = create_server(state, host="127.0.0.1", port=0)
            port = server.server_address[1]
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            try:
                base = f"http://127.0.0.1:{port}"
                # POST /api/memory
                req = urllib.request.Request(
                    f"{base}/api/memory",
                    data=json.dumps({"content": "Run weekly CPU checkpoints."}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=5) as r:
                    self.assertEqual(r.status, 200)
                    created = json.loads(r.read().decode("utf-8"))
                self.assertTrue(created["ok"])
                fact_id = created["fact"]["id"]

                # GET /api/memory
                with urllib.request.urlopen(f"{base}/api/memory", timeout=5) as r:
                    self.assertEqual(r.status, 200)
                    data = json.loads(r.read().decode("utf-8"))
                self.assertEqual(data["fact_count"], 1)
                self.assertIn("weekly CPU checkpoints", data["facts"][0]["content"])

                # Cross-origin POST /api/memory must be blocked
                bad_req = urllib.request.Request(
                    f"{base}/api/memory",
                    data=json.dumps({"content": "evil"}).encode("utf-8"),
                    headers={"Content-Type": "application/json", "Origin": "http://evil.example"},
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx_err:
                    urllib.request.urlopen(bad_req, timeout=5)
                self.assertEqual(ctx_err.exception.code, 403)

                # DELETE /api/memory?id=...
                del_req = urllib.request.Request(f"{base}/api/memory?id={fact_id}", method="DELETE")
                with urllib.request.urlopen(del_req, timeout=5) as r:
                    self.assertEqual(r.status, 200)
                    deleted = json.loads(r.read().decode("utf-8"))
                self.assertEqual(deleted["removed"], 1)

                # POST /api/chat accepts new writing and agent rails
                for rail_name in ("writing", "agent"):
                    creq = urllib.request.Request(
                        f"{base}/api/chat",
                        data=json.dumps({"prompt": "Hi", "rail": rail_name}).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(creq, timeout=5) as r:
                        self.assertEqual(r.status, 200)
                        r.read()
            finally:
                server.shutdown()
                server.server_close()

        self.assertEqual(seen_rails, ["writing", "agent"])


if __name__ == "__main__":
    unittest.main()
