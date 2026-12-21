"""Offline tests for the dedicated-disk installer."""
import contextlib
import io
import subprocess
import sys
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

    def test_help_and_missing_disk_in_isolated_mode(self):
        cmd = [sys.executable, "-I", "-B", "-S", setup.__file__]
        env = os.environ.copy()
        env.pop("H20_DISK", None)
        help_result = subprocess.run(cmd + ["--help"], env=env, capture_output=True, text=True)
        self.assertEqual(help_result.returncode, 0, help_result.stderr)
        for value in (None, "", "   "):
            if value is not None:
                env["H20_DISK"] = value
            result = subprocess.run(cmd + ["install", "--allow-root"], env=env,
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn("--disk", result.stderr)
            self.assertNotIn("Traceback", result.stderr)

    def test_disk_path_and_precedence(self):
        options = ["--disk", str(self.disk)]
        for value, cli in [(None, options), (str(self.disk), []), ("/other", options)]:
            with self.subTest(value=value, args=cli), patch.dict(os.environ), \
                    patch.object(sys, "argv", ["setup_h20.py", "install", "--allow-root", *cli]), \
                    patch.object(os, "umask"), patch.object(setup, "target"), \
                    patch.object(setup, "validate_disk", side_effect=RuntimeError("stop")) as validate, \
                    contextlib.redirect_stdout(io.StringIO()):
                os.environ.pop("H20_DISK", None)
                if value is not None:
                    os.environ["H20_DISK"] = value
                with self.assertRaisesRegex(RuntimeError, "stop"):
                    setup.main()
                validate.assert_called_once_with(self.disk)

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

    def cuda_layout(self, lib):
        cuda = self.disk / "venv" / lib / "python3.11/site-packages/nvidia/cu13"
        (cuda / "bin").mkdir(parents=True)
        (cuda / "bin/nvcc").touch(mode=0o700)
        (cuda / "include").mkdir()
        (cuda / "include/cuda.h").touch()
        (cuda / "include/cuda_runtime.h").touch()
        return cuda

    def test_cuda_wheel_discovery(self):
        for lib in ("lib64", "lib"):
            with self.subTest(lib=lib):
                cuda = self.cuda_layout(lib)
                env = {"PATH": "/usr/bin", "CUDA_HOME": "/missing", "CUDA_PATH": "/missing"}
                with contextlib.redirect_stdout(io.StringIO()):
                    setup.configure_cuda(self.disk, env)
                self.assertEqual(env["CUDA_HOME"], str(cuda))
                self.assertEqual(env["CUDA_PATH"], str(cuda))
                self.assertEqual(env["PATH"], str(cuda / "bin") + ":/usr/bin")
                (cuda / "bin/nvcc").chmod(0o600)

    def test_cuda_missing_compiler(self):
        cuda = self.cuda_layout("lib")
        (cuda / "bin/nvcc").chmod(0o600)
        with patch.object(setup.shutil, "which", return_value=None), \
                patch.object(setup.Path, "is_file", return_value=False), \
                self.assertRaisesRegex(RuntimeError, "nvcc"):
            setup.configure_cuda(self.disk, {"PATH": "/nonexistent"})

    def test_cuda_preserves_valid_explicit_path(self):
        explicit = self.cuda_layout("lib64")
        self.cuda_layout("lib")
        env = {"CUDA_HOME": str(explicit), "PATH": "/usr/bin"}
        with contextlib.redirect_stdout(io.StringIO()):
            setup.configure_cuda(self.disk, env)
        self.assertEqual(env["CUDA_PATH"], str(explicit))

    def test_pinned_wheels(self):
        lines = setup.WHEELS.splitlines()
        self.assertEqual(len(lines), 206)
        self.assertEqual(len({line.split("==")[0] for line in lines}), len(lines))
        for line in lines:
            self.assertRegex(line, r"^[a-z0-9-]+==[0-9a-z.]+( --hash=sha256:[0-9a-f]{64})+$")
        compile(setup.VERIFY, "verify", "exec")


if __name__ == "__main__":
    unittest.main()
