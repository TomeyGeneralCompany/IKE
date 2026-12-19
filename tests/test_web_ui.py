"""Tests for Tomey General Company IKE White Edition Web Studio."""

from __future__ import annotations

import json
import threading
import unittest
import urllib.request

from ancestor.web_ui import IkeWebState, create_server


class _FakeRuntime:
    _prefix_tokens = 3

    class model:
        class config:
            num_hidden_layers = 27
            hidden_size = 2048
            intermediate_size = 5888
            num_attention_heads = 16
            num_key_value_heads = 8

    def stream(self, prompt: str, rail=None):
        def _gen():
            yield "Ready "
            yield "to work."

        stats = {
            "tokens_generated": 3,
            "ttft_ms": 42.0,
            "elapsed_s": 0.15,
            "tok_per_sec": 20.0,
            "stopped_by": "eos",
        }
        return _gen(), stats


class TestIkeWebUI(unittest.TestCase):
    def test_white_edition_ui_endpoints_and_sse_streaming(self):
        state = IkeWebState(runtime=_FakeRuntime(), model_label="ike-sovereign.ike", int8=True)
        server = create_server(state, host="127.0.0.1", port=0)
        port = server.server_address[1]
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            base = f"http://127.0.0.1:{port}"
            with urllib.request.urlopen(base + "/", timeout=5) as r:
                html = r.read().decode("utf-8")
                self.assertEqual(r.status, 200)
                self.assertIn("--bg: #ffffff;", html)
                self.assertIn("--crimson: #c9031e;", html)
                self.assertIn("--teal: #00beb6;", html)
                self.assertIn("Tomey General Company, LLC", html)

            with urllib.request.urlopen(base + "/brand/logo.png", timeout=5) as r:
                self.assertEqual(r.status, 200)
                self.assertTrue(r.read().startswith(b"\x89PNG"))

            with urllib.request.urlopen(base + "/brand/seal.png", timeout=5) as r:
                self.assertEqual(r.status, 200)
                self.assertTrue(r.read().startswith(b"\x89PNG"))

            with urllib.request.urlopen(base + "/api/info", timeout=5) as r:
                info = json.loads(r.read().decode("utf-8"))
                self.assertTrue(info["model_loaded"])
                self.assertEqual(info["model_label"], "ike-sovereign.ike")
                self.assertEqual(len(info["library"]), 11)
                self.assertNotIn("constitution", info)

            with urllib.request.urlopen(base + "/api/library", timeout=5) as r:
                lib = json.loads(r.read().decode("utf-8"))
                self.assertEqual(lib["primary_count"], 11)
                self.assertGreater(lib["secondary_count"], 0)
                self.assertEqual(lib["items"][0]["tier"], "primary")

            with urllib.request.urlopen(base + "/api/library/WORK-007?offset=0&limit=5", timeout=5) as r:
                doc = json.loads(r.read().decode("utf-8"))
                self.assertEqual(doc["id"], "WORK-007")
                self.assertGreater(doc["total_blocks"], 0)
                self.assertGreater(len(doc["blocks"]), 0)

            req = urllib.request.Request(
                base + "/api/chat",
                data=json.dumps({"prompt": "Hello"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5) as r:
                body = r.read().decode("utf-8")
                self.assertIn("Ready ", body)
                self.assertIn("to work.", body)
                self.assertIn('"done": true', body)
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
