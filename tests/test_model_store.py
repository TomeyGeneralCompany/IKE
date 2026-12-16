import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from ancestor import model_store as store


class ModelStoreTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.target = self.folder / "cache" / store.NAME
        self.archive = self.folder / "ike-chat-model.zip"
        self.data = b"IKE\x00MODLtest fixture"
        self.pack(self.data)

    def pack(self, data):
        with zipfile.ZipFile(self.archive, "w") as z:
            z.writestr(store.NAME, data)
            z.writestr(store.NAME + ".sha256", hashlib.sha256(self.data).hexdigest() + "  " + store.NAME)

    def test_browser_install_and_offline_relaunch(self):
        item = dict(id=12, name=store.ARTIFACT, expired=False,
                    digest="sha256:" + store.digest(self.archive),
                    size_in_bytes=self.archive.stat().st_size)
        run = dict(event="push", head_branch="main", head_repository=dict(full_name=store.REPO), id=1)
        with patch.object(store, "cache_path", return_value=self.target), \
                patch.object(store, "metadata", side_effect=[
                    dict(workflow_runs=[dict(run, event="pull_request"), run]),
                    dict(artifacts=[dict(item, expired=True), item])]) as api, \
                patch.object(store.shutil, "which", return_value=None), \
                patch.object(store, "browser_download", return_value=self.archive) as browser:
            self.assertEqual(store.fetch(lambda msg: None), self.target)
            self.assertEqual(store.fetch(), self.target)
            browser.assert_called_once()
            self.assertEqual(api.call_count, 2)
            self.assertEqual(self.target.read_bytes(), self.data)

    def test_corrupt_archive_preserves_old_model(self):
        store.install(self.archive, self.target)
        self.pack(self.data + b"bad")
        with self.assertRaises(ValueError):
            store.install(self.archive, self.target)
        self.assertEqual(self.target.read_bytes(), self.data)
        with self.assertRaises(ValueError):
            store.install(self.archive, self.target, "sha256:bad")

    def test_malformed_archive(self):
        with zipfile.ZipFile(self.archive, "a") as z:
            z.writestr("../unsafe", b"x")
        with self.assertRaises(ValueError):
            store.install(self.archive, self.target)
        self.assertFalse(self.target.exists())
