"""Offline tests for the dedicated-disk installer."""
import contextlib
import io
import subprocess
import sys
import hashlib
import os
import runpy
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
        (cuda / "include/curand_kernel.h").touch()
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

    def test_cuda_requires_curand_headers(self):
        cuda = self.cuda_layout("lib")
        (cuda / "include/curand_kernel.h").unlink()
        is_file = Path.is_file
        with patch.object(setup.shutil, "which", return_value=None), \
                patch.object(setup.Path, "is_file", lambda q: str(q).startswith(str(self.disk)) and is_file(q)), \
                self.assertRaisesRegex(RuntimeError, "curand_kernel.h"):
            setup.configure_cuda(self.disk, {"PATH": "/nonexistent"})
        self.assertIn("nvidia-curand==10.4.2.66 ", setup.WHEELS)

    def fp8_env(self):
        home = self.cuda_layout("lib")
        lib = home / "lib"
        lib.mkdir()
        for name in ("libcudart.so.13", "libnvrtc.so.13"):
            (lib / name).touch()
        (self.disk / "tmp").mkdir(mode=0o700)
        return lib, {"CUDA_HOME": str(home), "LIBRARY_PATH": "/existing",
                     "LD_LIBRARY_PATH": "/driver"}

    def test_fp8_linker_scope_and_cleanup(self):
        lib, env = self.fp8_env()
        original = env.copy()
        with contextlib.redirect_stdout(io.StringIO()), patch.object(setup, "call") as run:
            with setup.b10_linker(self.disk, env) as child:
                linkdir, old = child["LIBRARY_PATH"].split(":")
                self.assertEqual(old, "/existing")
                self.assertEqual(child["LD_LIBRARY_PATH"], str(lib) + ":/driver")
                self.assertEqual(Path(linkdir).parent, self.disk / "tmp")
                for name in ("libcudart.so", "libnvrtc.so"):
                    self.assertEqual((Path(linkdir) / name).resolve(strict=True), lib / (name + ".13"))
                    self.assertFalse((lib / name).exists())
                self.assertIn("-lcudart", run.call_args_list[0].args[0])
                self.assertIn("-lnvrtc", run.call_args_list[0].args[0])
                self.assertEqual(run.call_args_list[1].args[2], child)
            self.assertFalse(Path(linkdir).exists())
        self.assertEqual(original, env)

    def test_fp8_invalid_library_blocks_before_link(self):
        lib, env = self.fp8_env()
        (lib / "libnvrtc.so.13").unlink()
        with patch.object(setup, "call") as run:
            for _ in range(2):
                with self.assertRaisesRegex(RuntimeError, "libnvrtc"):
                    with setup.b10_linker(self.disk, env):
                        self.fail("invalid library accepted")
                if not (lib / "libnvrtc.so.13").is_symlink():
                    (lib / "libnvrtc.so.13").symlink_to(Path(setup.__file__).resolve())
            run.assert_not_called()
        self.assertEqual(list((self.disk / "tmp").iterdir()), [])

    def test_fp8_probe_failure_never_launches_bench(self):
        lib, env = self.fp8_env()
        with patch.object(setup, "call", side_effect=subprocess.CalledProcessError(1, ["c++"])):
            with self.assertRaisesRegex(RuntimeError, "B10"):
                with setup.b10_linker(self.disk, env):
                    self.fail("probe failed but run started")
        self.assertEqual(list((self.disk / "tmp").iterdir()), [])

    def test_b10_run_enters_linker_before_benchmark(self):
        root = setup.workspace(self.disk, True)
        setup.prepare_bench(root)
        for groups, enabled in [(["--only", "B10"], True), (["--only=B10"], True),
                                (["--only", "B9", "B10"], True), (["--only", "B2"], False)]:
            args = ["setup_h20.py", "run", *groups, "--out", "sample", "--disk", str(self.disk), "--allow-root"]
            with self.subTest(groups=groups), patch.object(sys, "argv", args), \
                    patch.object(os, "umask"), patch.object(setup, "target"), \
                    patch.object(setup, "validate_disk"), patch.object(setup, "activate"), \
                    patch.object(setup, "configure_cuda"), patch.object(setup, "b10_linker") as links, \
                    patch.object(setup, "call") as launch, contextlib.redirect_stdout(io.StringIO()):
                links.return_value.__enter__.return_value = {"fp8": True}
                setup.main()
                self.assertEqual(launch.call_args.args[2].get("fp8", False), enabled)
                self.assertEqual(launch.call_args.args[0][-2:], ["--out", "sample"])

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

    def test_update_checks_original_and_download(self):
        root = setup.workspace(self.disk, True)
        path = root / "bench.py"
        path.write_bytes(b"edited locally")
        with self.assertRaises(RuntimeError):
            setup.update_bench(root)
        self.assertEqual(path.read_bytes(), b"edited locally")
        previous = hashlib.sha256(path.read_bytes()).hexdigest()
        with patch.object(setup, "PREVIOUS_BENCH_SHA", previous):
            with patch.object(setup, "checked_bench", return_value=None), \
                    patch.object(setup.urllib.request, "urlopen", return_value=io.BytesIO(b"wrong")), \
                    self.assertRaises(RuntimeError):
                setup.update_bench(root)
            self.assertEqual(path.read_bytes(), b"edited locally")
            with contextlib.redirect_stdout(io.StringIO()):
                setup.update_bench(root)
                setup.update_bench(root)
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), setup.BENCH_SHA)

    def test_pinned_wheels(self):
        lines = setup.WHEELS.splitlines()
        self.assertEqual(len(lines), 207)
        self.assertEqual(len({line.split("==")[0] for line in lines}), len(lines))
        for line in lines:
            self.assertRegex(line, r"^[a-z0-9-]+==[0-9a-z.]+( --hash=sha256:[0-9a-f]{64})+$")
        compile(setup.VERIFY, "verify", "exec")

    def test_check_stops_before_sglang_on_triton_failure(self):
        def failed(uid, log):
            self.assertEqual(uid, "GPU-idle")
            self.assertEqual(log, Path("triton-check.log"))
            raise RuntimeError("Python.h")
        bench = dict(inspect_cards=lambda: [dict(ready=True, uid="GPU-idle")],
                     versions=dict, check_runtime=failed)
        with patch.dict(os.environ), patch.object(runpy, "run_path", return_value=bench), \
                contextlib.redirect_stdout(io.StringIO()), \
                self.assertRaisesRegex(SystemExit, "Python.h"):
            exec(setup.VERIFY, {})

    def test_headers_require_signed_matching_package(self):
        base = "python3|3.11.6-9.os.x86_64|python-3.11.6-9.os.src.rpm|RSA/SHA256, Key ID 01234567abcdef12"
        devel = base.replace("python3|", "python3-devel|")
        sig = "    Header V4 RSA/SHA256 Signature, key ID abcdef12: OK\n    Payload SHA256 digest: OK\n"
        for bad, package in [(sig.replace("OK", "NOKEY"), devel), ("digests OK", devel),
                             (sig, devel.replace("9.os", "8.os")), (sig, base),
                             (sig, devel.replace("src.rpm", "other.src.rpm")),
                             (sig, devel.replace("01234567", "11234567"))]:
            with self.subTest(bad=bad, package=package), self.assertRaises(RuntimeError):
                setup.verify_package(base, package, bad)
        setup.verify_package(base, devel, sig)

    def test_headers_used_only_from_private_directory(self):
        env = {"CPATH": "/trusted"}
        setup.use_headers(self.disk, env)
        self.assertEqual(env["CPATH"], "/trusted")
        inc = self.disk / "python-headers"
        inc.mkdir(mode=0o700)
        (inc / "Python.h").touch()
        with self.assertRaises(RuntimeError):
            setup.use_headers(self.disk, env)
        (inc / "pyconfig.h").touch()
        setup.use_headers(self.disk, env)
        self.assertEqual(env["CPATH"], str(inc) + ":/trusted")
        inc.chmod(0o755)
        with self.assertRaises(RuntimeError):
            setup.use_headers(self.disk, {})

    def test_split_config_requires_real_arch_header(self):
        system = patch.object(setup, "SYSTEM_INCLUDE", self.disk / "absent", create=True)
        system.start()
        self.addCleanup(system.stop)
        inc = self.disk / "python-headers"
        inc.mkdir(mode=0o700)
        (inc / "Python.h").touch()
        (inc / "pyconfig.h").write_text('#if defined(__LP64__)\n# include "pyconfig-64.h"\n#endif\n')
        config = inc / "pyconfig-64.h"
        with self.assertRaisesRegex(RuntimeError, "pyconfig-64.h"):
            setup.use_headers(self.disk, {})
        config.symlink_to(inc / "pyconfig.h")
        with self.assertRaisesRegex(RuntimeError, "pyconfig-64.h"):
            setup.use_headers(self.disk, {})
        config.unlink()
        config.write_text("#define SIZEOF_VOID_P 8\n")
        env = {}
        with contextlib.redirect_stdout(io.StringIO()):
            setup.use_headers(self.disk, env)
        self.assertEqual(env["CPATH"], str(inc))

    def test_split_config_used_by_compiler_and_runtime(self):
        inc = self.disk / "python-headers"
        inc.mkdir(mode=0o700)
        (inc / "Python.h").touch()
        (inc / "pyconfig.h").write_text('#include "pyconfig-64.h"\n')
        system = self.disk / "system"
        system.mkdir(mode=0o755)
        (system / "pyconfig-64.h").write_text("#define SIZEOF_VOID_P 8\n")
        env = {"CPATH": "/other"}
        with patch.object(setup, "SYSTEM_INCLUDE", system, create=True), \
                patch.object(setup, "activate", return_value=sys.executable), \
                patch.object(setup, "call") as run, contextlib.redirect_stdout(io.StringIO()):
            setup.probe_headers(self.disk, self.disk, inc, env)
            search = str(inc) + os.pathsep + str(system) + os.pathsep + "/other"
            self.assertEqual(run.call_args_list[0].args[2]["CPATH"], search)
            self.assertEqual(env, {"CPATH": "/other"})
            setup.use_headers(self.disk, env)
            self.assertEqual(env["CPATH"], search)
            system.chmod(0o777)
            with self.assertRaisesRegex(RuntimeError, "pyconfig-64.h"):
                setup.use_headers(self.disk, {})

    def test_explicit_header_release_preserves_python_source_and_signer(self):
        base = "python3|3.11.6-9.os4.x86_64|python3.11-3.11.6-9.os4.src.rpm|RSA/SHA256, Key ID 01234567abcdef12"
        expected = base.replace("9.os4", "10.os4.1")
        self.assertEqual(setup.header_target(base, None), base)
        self.assertEqual(setup.header_target(base, "10.os4.1"), expected)
        for release in ("", "8.os4", "10.os5", "10.os4*", "../file", "10.os4.x86_64", "10.os4\n"):
            with self.subTest(release=release), self.assertRaises(RuntimeError):
                setup.header_target(base, release)
        with self.assertRaises(RuntimeError):
            setup.header_target(base.replace("9.os4.src", "7.os4.src"), "10.os4")

    def test_headers_release_only_used_for_headers(self):
        with patch.object(sys, "argv", ["setup_h20.py", "check", "--header-release", "10.os4",
                                       "--disk", str(self.disk), "--allow-root"]), \
                patch.object(os, "umask"), patch.object(setup, "target", side_effect=AssertionError), \
                contextlib.redirect_stderr(io.StringIO()) as errors, self.assertRaises(SystemExit):
            setup.main()
        self.assertIn("--header-release", errors.getvalue())

    def test_header_staging_and_failure_cleanup(self):
        root = setup.workspace(self.disk, True)
        env = setup.environment(root)
        base = "python3|3.11.6-9.os.x86_64|python-3.11.6-9.os.src.rpm|RSA/SHA256, Key ID 01234567abcdef12"
        def simulate(cmd, work, env, **opts):
            output = ""
            target = base.replace("9.os", "10.os") if release else base
            if cmd[0] == "rpm":
                output = base if "-qf" in cmd else target.replace("python3|", "python3-devel|")
            elif cmd[0] == "dnf":
                self.assertEqual(work.parent, root / "tmp")
                self.assertIn("download", cmd)
                self.assertNotIn("install", cmd)
                self.assertIn("--setopt=cachedir=" + str(work / "cachedir"), cmd)
                if failure == "missing" or cmd[-1] != "python3-devel-" + target.split("|")[1]:
                    raise subprocess.CalledProcessError(1, cmd)
                (work / "package.rpm").touch()
            elif cmd[0] == "rpmkeys":
                output = "Header V4 RSA/SHA256 Signature, key ID abcdef12: OK\nPayload SHA256 digest: OK\n"
                if failure == "unsigned":
                    output = "digests OK"
            elif cmd[0] == "rpm2cpio":
                self.assertNotEqual(failure, "unsigned")
            elif cmd[0] == "cpio":
                inc = work / "usr/include/python3.11"
                inc.mkdir(parents=True)
                (inc / "Python.h").touch()
                (inc / "pyconfig.h").touch()
            elif cmd[0] == "gcc":
                if failure == "compiler":
                    raise subprocess.CalledProcessError(1, cmd)
            elif cmd[0] == root / "venv/bin/python3":
                if failure == "abi":
                    raise subprocess.CalledProcessError(1, cmd)
            else:
                self.fail(str(cmd))
            return subprocess.CompletedProcess(cmd, 0, output)
        with patch.object(setup, "call", side_effect=simulate), \
                patch.object(setup, "activate", return_value=root / "venv/bin/python3"), \
                patch.object(setup.platform, "python_version", return_value="3.11.6"), \
                contextlib.redirect_stdout(io.StringIO()):
            for failure in ("missing", "unsigned", "compiler", "abi"):
                release = "10.os" if failure == "abi" else None
                with self.subTest(failure=failure), self.assertRaises((RuntimeError, subprocess.CalledProcessError)):
                    setup.prepare_headers(root, env, release)
                self.assertFalse((root / "python-headers").exists())
                self.assertEqual(list((root / "tmp").iterdir()), [])
            failure = None
            setup.prepare_headers(root, env, release)
            self.assertTrue((root / "python-headers/Python.h").is_file())
            self.assertEqual((root / "python-headers").stat().st_mode & 0o777, 0o700)
            with self.assertRaises(RuntimeError):
                setup.prepare_headers(root, env, "11.os")


if __name__ == "__main__":
    unittest.main()
