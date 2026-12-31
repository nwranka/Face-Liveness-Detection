"""Verify staging and private dataset transfer without connecting to Drive."""
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

from src import colab_storage as storage
from src.celeba_spoof import prepare_release
from test_celeba_spoof import example_release


class StorageTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.raw = self.root / "release"
        self.work = self.root / "runtime"

    @patch("src.colab_storage.shutil.disk_usage")
    def test_partial_transfer(self, disk):
        self.raw.mkdir()
        with self.assertRaises(FileNotFoundError):
            storage.stage_parts(self.raw, self.work)
        for n in range(1, 75):
            (self.raw / f"CelebA_Spoof.zip.{n:03d}").write_bytes(bytes([n]))
        disk.return_value.free = 0
        with self.assertRaises(OSError):
            storage.stage_parts(self.raw, self.work)
        disk.return_value.free = 30_000_000_000
        staged = storage.stage_parts(self.raw, self.work)
        (staged/"CelebA_Spoof.zip.074").write_bytes(b"")
        with patch.object(storage.shutil, "copyfile", wraps=storage.shutil.copyfile) as copy:
            storage.stage_parts(self.raw, self.work)
            self.assertEqual(copy.call_count, 1)
        self.assertEqual((staged/"CelebA_Spoof.zip.074").read_bytes(), bytes([74]))

    def test_transfer_and_cache_integrity(self):
        example_release(self.raw)
        prepared = self.root / "prepared"
        report = prepare_release(self.raw, prepared)
        saved = self.root / "persistent"
        self.assertEqual(storage.copy_verified(prepared, saved), report)
        with self.assertRaises(FileExistsError):
            storage.copy_verified(prepared, saved)
        cache = storage.cache_prepared(saved, self.work)
        self.assertEqual(storage.cache_prepared(saved, self.work), cache)
        (cache/"val.rgb").write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError,"integrity"):
            storage.cache_prepared(saved, self.work)
        with self.assertRaisesRegex(ValueError,"integrity"):
            storage.copy_verified(cache, self.root / "bad")
        self.assertFalse((self.root / "bad").exists())
