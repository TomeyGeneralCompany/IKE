"""Tests for IKE's ZAYA Ollama+OpenAI bridge, JSON/Schema engine, and weight jump tiers."""

from __future__ import annotations

import json
import threading
import unittest
import urllib.request

from ancestor.base_transfer import SOVEREIGN_TIERS
from ancestor.replay import conversational_examples
from ancestor.web_ui import IkeWebState, create_server
from ancestor.zaya_bridge import (
    create_bridge_server,
    extract_json_object,
    generate_structured_json,
    handle_ollama_chat,
    handle_openai_chat,
    validate_json_schema,
)

try:
    import torch  # noqa: F401
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


class TestZayaBridgeAndSchemaEngine(unittest.TestCase):
    def test_extract_and_validate_json_schema(self):
        schema = {
            "type": "object",
            "required": ["qualified", "priority", "reason"],
            "additionalProperties": False,
            "properties": {
                "qualified": {"type": "boolean"},
                "priority": {"type": "string", "enum": ["high", "medium", "low"]},
                "reason": {"type": "string", "minLength": 4},
            },
        }
        raw = 'Sure!\n```json\n{"qualified": true, "priority": "high", "reason": "Fleet yard needs snow removal.",}\n```'
        obj = extract_json_object(raw)
        self.assertIsNotNone(obj)
        self.assertTrue(validate_json_schema(obj, schema))
        self.assertFalse(validate_json_schema({"qualified": True, "priority": "urgent", "reason": "bad"}, schema))

    def test_read_stage_verbatim_fallback_recovers_from_bad_model_output(self):
        read_schema = {
            "type": "object",
            "required": ["facts"],
            "additionalProperties": False,
            "properties": {
                "facts": {
                    "type": "array",
                    "maxItems": 4,
                    "items": {
                        "type": "object",
                        "required": ["quote", "statement"],
                        "additionalProperties": False,
                        "properties": {
                            "quote": {"type": "string", "minLength": 1},
                            "statement": {"type": "string", "minLength": 1},
                        },
                    },
                }
            },
        }
        source_chunk = (
            "Pine Creek Marine maintains 85 indoor boat bays and a commercial gravel lot in Manistee County. "
            "They run haul-out cranes every spring and autumn."
        )
        # Simulate a small model returning broken prose instead of valid JSON
        bad_runtime = lambda _prompt: "I think Pine Creek Marine has boat bays and cranes."
        out, _toks = generate_structured_json(
            bad_runtime,
            "READ stage: extract only facts needed for commercial yard and snow services.",
            f"Source chunk:\n{source_chunk}",
            schema=read_schema,
        )
        self.assertTrue(validate_json_schema(out, read_schema))
        self.assertGreaterEqual(len(out["facts"]), 1)
        # Every extracted quote must be an exact verbatim substring of the source chunk!
        for fact in out["facts"]:
            self.assertIn(fact["quote"], source_chunk)

    def test_schema_micro_decomposition_recovers_missing_fields(self):
        schema = {
            "type": "object",
            "required": ["qualified", "priority", "reason"],
            "additionalProperties": False,
            "properties": {
                "qualified": {"type": "boolean"},
                "priority": {"type": "string", "enum": ["high", "medium", "low"]},
                "reason": {"type": "string", "minLength": 3},
            },
        }
        replies = iter([
            "not json at all",
            "yes",
            "high",
            "Commercial fleet yard needs seasonal clearing.",
        ])
        out, _ = generate_structured_json(
            lambda _p: next(replies),
            "Qualify this lead.",
            "Harbor Trucking operates 14 box trucks.",
            schema=schema,
        )
        self.assertTrue(validate_json_schema(out, schema))
        self.assertEqual(out["qualified"], True)
        self.assertEqual(out["priority"], "high")
        self.assertIn("Commercial fleet", out["reason"])

    def test_bridge_http_endpoints_and_web_ui_compat(self):
        class _FakeRuntime:
            max_seq_len = 4096
            _prefix_tokens = 2

            class model:
                class config:
                    num_hidden_layers = 26
                    hidden_size = 1024
                    intermediate_size = 5120
                    num_attention_heads = 16
                    num_key_value_heads = 8

            def stream(self, prompt: str, rail=None):
                if "JSON Schema:" in prompt:
                    return iter(['{"summary": "Ready", "ok": true}']), {"tokens_generated": 6}
                return iter(["Grounded single paragraph reply."]), {"tokens_generated": 5}

        rt = _FakeRuntime()
        # 1. Standalone bridge server
        server = create_bridge_server(rt, host="127.0.0.1", port=0, model_label="ike-sovereign.ike")
        port = server.server_address[1]
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            base = f"http://127.0.0.1:{port}"
            with urllib.request.urlopen(f"{base}/api/tags", timeout=5) as r:
                tags = json.loads(r.read().decode("utf-8"))
            names = {m["name"] for m in tags["models"]}
            self.assertIn("ike-sovereign:latest", names)

            with urllib.request.urlopen(f"{base}/api/ps", timeout=5) as r:
                ps = json.loads(r.read().decode("utf-8"))
            self.assertEqual(ps["models"][0]["context_length"], 4096)

            # Ollama /api/chat with strict JSON schema
            chat_req = urllib.request.Request(
                f"{base}/api/chat",
                data=json.dumps({
                    "model": "ike-sovereign:latest",
                    "messages": [
                        {"role": "system", "content": "/no_think\nReturn status JSON."},
                        {"role": "user", "content": "Check status\n/no_think"},
                    ],
                    "format": {
                        "type": "object",
                        "required": ["summary", "ok"],
                        "properties": {"summary": {"type": "string"}, "ok": {"type": "boolean"}},
                    },
                    "stream": False,
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(chat_req, timeout=5) as r:
                chat_res = json.loads(r.read().decode("utf-8"))
            self.assertTrue(chat_res["done"])
            parsed = json.loads(chat_res["message"]["content"])
            self.assertEqual(parsed, {"summary": "Ready", "ok": True})

            # OpenAI /v1/chat/completions
            oa_req = urllib.request.Request(
                f"{base}/v1/chat/completions",
                data=json.dumps({
                    "model": "ike-sovereign:latest",
                    "messages": [{"role": "user", "content": "Write a status update."}],
                    "max_tokens": 120,
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(oa_req, timeout=5) as r:
                oa_res = json.loads(r.read().decode("utf-8"))
            self.assertEqual(oa_res["choices"][0]["message"]["content"], "Grounded single paragraph reply.")
        finally:
            server.shutdown()
            server.server_close()

        # 2. Verify IkeWebState server ALSO serves /api/tags & Ollama /api/chat alongside SSE UI
        web_state = IkeWebState(runtime=rt, model_label="ike-sovereign.ike")
        wserver = create_server(web_state, host="127.0.0.1", port=0)
        wport = wserver.server_address[1]
        wt = threading.Thread(target=wserver.serve_forever, daemon=True)
        wt.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{wport}/api/tags", timeout=5) as r:
                wtags = json.loads(r.read().decode("utf-8"))
            self.assertTrue(any(m["name"] == "ike-sovereign:latest" for m in wtags["models"]))

            wchat = urllib.request.Request(
                f"http://127.0.0.1:{wport}/api/chat",
                data=json.dumps({
                    "model": "ike-sovereign:latest",
                    "messages": [{"role": "user", "content": "Write a paragraph"}],
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(wchat, timeout=5) as r:
                wres = json.loads(r.read().decode("utf-8"))
            self.assertEqual(wres["message"]["content"], "Grounded single paragraph reply.")
        finally:
            wserver.shutdown()
            wserver.server_close()

    def test_sovereign_tiers_and_zaya_training_mix(self):
        self.assertIn("1.7b", SOVEREIGN_TIERS)
        self.assertIn("4b", SOVEREIGN_TIERS)
        self.assertEqual(SOVEREIGN_TIERS["4b"]["base_model"], "Qwen/Qwen3-4B-Base")
        rows = conversational_examples()
        self.assertTrue(any(r["source_id"].startswith("CONV:zaya_") for r in rows))

    @unittest.skipUnless(HAS_TORCH, "requires torch")
    def test_identity_preserving_depth_and_width_upscale(self):
        import torch
        from ancestor.architecture_surgery import UpscaleSpec, upscale_sovereign_model
        from ancestor.native_engine import SovereignConfig, SovereignLM

        torch.manual_seed(7)
        cfg = SovereignConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=128,
            fused_projections=True,
        )
        base = SovereignLM(cfg).eval()
        upgraded, rep = upscale_sovereign_model(
            base,
            UpscaleSpec(target_layers=6, target_intermediate_size=96, protect_first_layers=1, protect_last_layers=1),
            verification_seqs=[[1, 2, 3, 4, 5]],
        )
        self.assertEqual(upgraded.config.num_hidden_layers, 6)
        self.assertEqual(upgraded.config.intermediate_size, 96)
        self.assertGreater(rep["params_after"], rep["params_before"])
        self.assertLessEqual(rep["verification"]["max_logit_abs_diff"], 1e-4)
        self.assertEqual(rep["verification"]["top1_agreement_pct"], 100.0)


if __name__ == "__main__":
    unittest.main()
