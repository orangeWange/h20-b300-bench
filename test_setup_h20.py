"""Offline tests for the dedicated-disk installer."""
import hashlib
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import setup_h20 as setup


class SetupTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.disk = Path(tmp.name).resolve()

    def test_reject_non_mount(self):
        with self.assertRaises(RuntimeError):
            setup.validate_disk(self.disk)
        with self.assertRaises(RuntimeError):
            setup.validate_disk(Path("/"))

    def test_existing_folder(self):
        path = self.disk / f"h20-bench-{os.geteuid()}"
        path.mkdir(mode=0o700)
        with self.assertRaises(RuntimeError):
            setup.workspace(self.disk, True)
        self.assertFalse(list(path.iterdir()))

    def test_shared_and_link(self):
        root = setup.workspace(self.disk, True)
        root.chmod(0o755)
        with self.assertRaises(RuntimeError):
            setup.workspace(self.disk, True)
        root.chmod(0o700)
        (root / "wheels").symlink_to(root)
        with self.assertRaises(RuntimeError):
            setup.environment(root)

    def test_same_dir_and_private_caches(self):
        root = setup.workspace(self.disk, True)
        self.assertEqual(root, setup.workspace(self.disk, False))
        self.assertEqual(root.stat().st_mode & 0o777, 0o700)
        with patch.dict(os.environ, PIP_TARGET="/usr/local", PYTHONPATH="/shared"):
            env = setup.environment(root)
        self.assertNotIn("PIP_TARGET", env)
        self.assertNotIn("PYTHONPATH", env)
        for key in ("HOME", "PIP_CACHE_DIR", "CUDA_CACHE_PATH", "TMPDIR", "H20_MODELS", "TORCH_HOME"):
            self.assertIn(root, Path(env[key]).parents)

    def test_immutable_benchmark(self):
        root = setup.workspace(self.disk, True)
        (root / "bench.py").write_text("modified")
        with patch.object(setup.urllib.request, "urlopen", side_effect=AssertionError):
            setup.prepare_bench(root)
        self.assertEqual(hashlib.sha256((root / "bench.py").read_bytes()).hexdigest(), setup.BENCH_SHA)

    def test_pinned_wheels(self):
        lines = setup.WHEELS.splitlines()
        self.assertEqual(len(lines), 206)
        self.assertEqual(len({line.split("==")[0] for line in lines}), len(lines))
        for line in lines:
            self.assertRegex(line, r"^[a-z0-9-]+==[0-9a-z.]+( --hash=sha256:[0-9a-f]{64})+$")
        compile(setup.VERIFY, "verify", "exec")


if __name__ == "__main__":
    unittest.main()
