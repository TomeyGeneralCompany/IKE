import hashlib
import io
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

    def test_public_install_and_offline_relaunch(self):
        checksum = hashlib.sha256(self.data).hexdigest()
        manifest = f"{checksum}  {store.NAME} {len(self.data)}".encode()
        with patch.object(store, "cache_path", return_value=self.target), \
                patch.object(store, "asset", side_effect=[
                    io.BytesIO(manifest), io.BytesIO(self.data[:7]), io.BytesIO(self.data[7:])]) as get:
            self.assertEqual(store.fetch(lambda msg: None), self.target)
            self.assertEqual(store.fetch(), self.target)
            self.assertEqual(get.call_count, 3)
            self.assertEqual(self.target.read_bytes(), self.data)

    def test_public_bad_digest_never_installed(self):
        manifest = f"{'0'*64}  {store.NAME} {len(self.data)}".encode()
        with patch.object(store, "cache_path", return_value=self.target), \
                patch.object(store, "asset", side_effect=[
                    io.BytesIO(manifest), io.BytesIO(self.data[:7]), io.BytesIO(self.data[7:])]):
            with self.assertRaises(ValueError):
                store.fetch(lambda msg: None)
        self.assertFalse(self.target.exists())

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
