import time
import unittest
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory

try:
    import tkinter as tk
except ImportError:
    tk = None


@unittest.skipIf(tk is None, "Tk unavailable")
class DesktopTest(unittest.TestCase):
    def setUp(self):
        from ancestor.desktop import Desktop
        try:
            self.root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(str(exc))
        self.calls = []
        self.app = Desktop(self.root, self.load)
        self.addCleanup(self.app.close)

    def load(self, path, int8):
        self.calls.append((path, int8))
        if path == "bad.ike":
            raise ValueError("Invalid model")
        return self, "cpu"

    def stream(self, prompt, rail):
        self.calls.append((prompt, rail))

        def chunks():
            yield "Hello "
            if prompt == "slow":
                time.sleep(.1)
            yield "world"

        return chunks(), dict(tokens_generated=2, tok_per_sec=10, ttft_ms=12)

    def wait(self):
        deadline = time.monotonic() + 3
        while self.app.busy and time.monotonic() < deadline:
            self.root.update()
            time.sleep(.01)
        self.assertFalse(self.app.busy)

    def test_console(self):
        app = self.app
        self.assertEqual(str(app.send["state"]), "disabled")
        app.load("bad.ike")
        self.wait()
        self.assertFalse(app.loaded)
        self.assertIn("Invalid model", app.log.get("1.0", "end"))
        app.int8.set(True)
        app.load("local.ike")
        self.wait()
        self.assertTrue(app.loaded)
        app.chat.set(False)
        self.assertTrue(app.online.get())
        self.assertFalse(hasattr(app, "profile"))
        app.online.set(False)
        app.entry.insert("end", "test")
        app.send.invoke()
        self.wait()
        self.assertEqual(self.calls[-2:], [("local.ike", True), ("test", None)])
        transcript = app.log.get("1.0", "end-1c")
        self.assertIn("Hello world", transcript)
        self.assertIn("10 tok/s", transcript)
        with TemporaryDirectory() as folder:
            out = Path(folder) / "log.txt"
            with patch("tkinter.filedialog.asksaveasfilename", return_value=str(out)):
                app.export()
            self.assertEqual(out.read_text(encoding="utf-8"), transcript)
        app.entry.insert("end", "slow")
        app.send.invoke()
        app.send.invoke()
        self.wait()
        self.assertIn("Stopped", app.log.get("1.0", "end"))
        app.clear.invoke()
        self.assertNotIn("Hello world", app.log.get("1.0", "end-1c"))

    def test_save_and_resume(self):
        app=self.app
        app.load("local.ike")
        self.wait()
        app.turns=[("Original question","An answer with evidence.")]
        with TemporaryDirectory() as td:
            path=str(Path(td)/"thread.json")
            with patch("tkinter.filedialog.asksaveasfilename",return_value=path):
                app.save_session()
            app.reset()
            with patch("tkinter.filedialog.askopenfilename",return_value=path):
                app.resume_session()
            self.assertEqual(app.turns,[("Original question","An answer with evidence.")])
            self.assertFalse(app.online.get())
            self.assertIn("Original question",app.log.get("1.0","end"))

    def test_follow_up(self):
        from types import SimpleNamespace
        import sys
        app = self.app
        self.tokenizer = SimpleNamespace(encode=lambda text, **kwargs: list(text))
        self.max_seq_len, self._prefix_tokens = 170, 4
        self.select_rail = lambda question, mode: SimpleNamespace(max_new_tokens=30)
        app.load("local.ike")
        self.wait()
        app.chat.set(True)
        app.turns.append(("older", "x" * 300))
        with patch.dict(sys.modules, {"ancestor.father_son": SimpleNamespace(RESPONSE_SUFFIX="response")}):
            for prompt in ("Hello", "Continue"):
                app.entry.insert("end", prompt)
                app.send.invoke()
                self.wait()
        self.assertIn("IKE: Hello world", self.calls[-1][0])
        self.assertNotIn("older", self.calls[-1][0])
        app.clear.invoke()
        self.assertEqual(app.turns, [])

    def test_first_launch(self):
        with patch("ancestor.model_store.fetch", return_value=Path("installed.ike")):
            self.app.get_model.invoke()
            self.wait()
        self.assertTrue(self.app.chat.get())
        self.assertTrue(self.app.loaded)
        self.assertEqual(self.calls, [("installed.ike", False)])

    def test_loading_message_and_queue(self):
        app = self.app
        app.load("local.ike")
        self.assertIn("Opening your local model",app.log.get("1.0","end"))
        app.entry.insert("end","hi")
        app.submit()
        self.wait()
        self.assertEqual(self.calls[-1], ("hi", None))
        self.assertIn("Hello world", app.log.get("1.0","end"))

    def test_failed_load_retry(self):
        with TemporaryDirectory() as home, patch("pathlib.Path.home", return_value=Path(home)):
            app = self.app
            app.load("bad.ike")
            self.wait()
            self.assertEqual(app.send.cget("text"),"Retry")
            self.assertTrue((Path(home)/".ike/startup.log").exists())
            app.send.invoke()
            self.wait()
            self.assertEqual(self.calls.count(("bad.ike",False)),2)

    def test_cache_discovery(self):
        from ancestor.desktop import installed_model
        with TemporaryDirectory() as home, patch("pathlib.Path.home", return_value=Path(home)):
            old = Path(home)/".ike/models/ike-sovereign.ike"
            new = old.parent/"v2-preview"/old.name
            self.assertIsNone(installed_model())
            new.parent.mkdir(parents=True)
            old.touch()
            self.assertEqual(installed_model(),old)
            new.touch()
            self.assertEqual(installed_model(),new)
