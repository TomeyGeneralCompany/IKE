from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import talk_to_ike as talk


class LauncherTest(unittest.TestCase):
    def test_model_selection(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "models").mkdir()
            self.assertIsNone(talk.find_model(None, root))
            model = root / "models" / "one file.ike"
            model.touch()
            self.assertEqual(talk.find_model(None, root), model)
            (root / "other.ike").touch()
            self.assertIsNone(talk.find_model(None, root))
            self.assertEqual(talk.find_model(model, root), model.resolve())
            with self.assertRaises(ValueError):
                talk.find_model(root / "missing.ike", root)

    def test_launch_modes(self):
        for args, module, flags in [
            ([], "desktop", []),
            (["--web"], "web_ui", ["--open-browser"]),
            (["--prompt", "Hello IKE"], "father_son", ["--prompt", "Hello IKE"]),
        ]:
            with patch("sys.argv", ["talk_to_ike.py", *args]), \
                    patch.object(talk, "environment", return_value="python"), \
                    patch.object(talk, "find_model", return_value="model.ike"), \
                    patch.object(talk.subprocess, "call", return_value=0) as call:
                self.assertEqual(talk.main(), 0)
                call.assert_called_once_with(
                    ["python", "-m", "ancestor." + module, "--model", "model.ike", *flags],
                    cwd=talk.ROOT)
