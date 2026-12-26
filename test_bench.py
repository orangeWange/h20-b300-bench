"""Offline tests. No network, real weights or GPU required."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import bench as b


def fake_model(root, size, dtypes=None):
    name, hidden, layers, model_type, weights = b.MODELS[size]
    path = root / name
    path.mkdir()
    cfg = dict(model_type=model_type, hidden_size=hidden, num_hidden_layers=layers,
               max_position_embeddings=40960)
    if weights == "fp8":
        cfg["quantization_config"] = dict(quant_method="fp8", fmt="e4m3", activation_scheme="dynamic",
                                          weight_block_size=[128, 128])
    b.save(path / "config.json", cfg)
    b.save(path / "tokenizer.json", {})
    dtypes = dtypes or (["F8_E4M3", "BF16"] if weights == "fp8" else ["BF16"])
    meta = json.dumps({f"x{i}": dict(dtype=d, data_offsets=[2 * i, 2 * i + 2])
                       for i, d in enumerate(dtypes)}).encode()
    (path / "model.safetensors").write_bytes(len(meta).to_bytes(8, "little") + meta + b"ab" * len(dtypes))
    return path


def fake_execute(cmd, folder, ids, timeout):
    (folder / "log.txt").write_text("simulated")
    if "--run-name" not in cmd:
        if "-g" in cmd:
            assert len(ids) == int(cmd[cmd.index("-g") + 1])
            assert cmd[-1] == "bfloat16"
        return 0, "1073741824 536870912 bfloat16 sum"
    def get(flag):
        return cmd[cmd.index(flag) + 1]
    name = get("--run-name")
    assert int(get("--tp-size")) == len(ids)
    assert get("--dtype") == "bfloat16" and get("--kv-cache-dtype") == "auto"
    assert all(flag in cmd for flag in b.DISABLE) == ("_off_" in name)
    assert ("--json-model-override-args" in cmd) == (get("--input-len") == "65536")
    if name == "B6_H20_32B_tp1_on_b32_l1024":
        return 0, "max_total_num_tokens=30000\nskipping (32, 1024, 64) due to max batch size limit"
    bs = int(get("--batch-size"))
    log = "max_total_num_tokens=480000\n"
    if "_off_" not in name:
        log += (f"Capture target decode CUDA graph end. bs=[1, 2, {bs}], elapsed=1.00 s\n"
                "Capture target prefill CUDA graph begin. backend=breakable, num_tokens=[4, 8,\n"
                " 1024, 2048], avail mem=60.00 GB\n")
    row = dict(run_name=name, batch_size=int(get("--batch-size")), input_len=int(get("--input-len")),
               output_len=int(get("--output-len")), prefill_latency=0.012, median_decode_latency=0.003)
    Path(get("--result-filename")).write_text(json.dumps(row) + "\n")
    return 0, log


class Tests(unittest.TestCase):
    def setUp(self):
        offline = patch.dict(b.os.environ, HF_HUB_OFFLINE="0", TRANSFORMERS_OFFLINE="0")
        offline.start()
        self.addCleanup(offline.stop)
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name)
        self.models = {s: fake_model(self.out, s) for s in b.MODELS}
        self.flags = {"--tp-size", "--json-model-override-args", *b.DISABLE}
        self.args = SimpleNamespace(extra=False, models=self.out, timeout=10,
                                    only={p.section for p in b.plan()} | {"A1", "A2"})
        self.env = (dict(cards=[], torch="test", sglang="test", sglang_commit="unknown"),
                    list("abcdefgh"), self.models, {x: x for x in b.TOOLS}, self.flags)

    def invoke(self, uid, *args):
        with patch.object(b.os, "geteuid", return_value=uid), \
                patch.object(b.sys, "argv", ["bench.py", *args]), \
                patch.object(b.os, "umask"), contextlib.redirect_stderr(io.StringIO()):
            return b.main()

    def test_root_requires_opt_in(self):
        with patch.object(b, "download") as download:
            for action in ("download", "run", "analyze"):
                with self.assertRaisesRegex(ValueError, "--allow-root"):
                    self.invoke(0, action)
            download.assert_not_called()

    def test_download_as_container_root_or_regular_user(self):
        with patch.object(b, "download") as download:
            for uid, flags in [(0, ["--allow-root"]), (1000, [])]:
                with self.subTest(uid=uid):
                    self.assertEqual(self.invoke(uid, "download", "--models", str(self.out),
                                                 "--sizes", "8B", *flags), 0)
                    download.assert_called_once_with(self.out, ["8B"])
                    download.reset_mock()

    def test_root_does_not_override_output_permissions(self):
        with patch.object(b, "run") as run:
            public = self.out / "shared"
            public.mkdir()
            public.chmod(0o755)
            with self.assertRaisesRegex(ValueError, "私有目录"):
                self.invoke(0, "run", "--allow-root", "--out", str(public))
            run.assert_not_called()

    def test_matrix(self):
        points = b.plan()
        self.assertEqual(len(points), 32)
        self.assertEqual(len({p.name for p in points}), 32)
        self.assertEqual(len(b.plan(True)), 37)
        long = [p for p in b.plan(optional={"B8"}) if p.section == "B8"]
        self.assertEqual(len(long), 9)
        self.assertEqual(len({p.name for p in b.plan(True, {"B8"})}), 46)
        self.assertEqual(len({p.name for p in b.plan(True, b.OPTIONAL)}), 80)
        calib = [p for p in b.plan(optional={"C5"}) if p.section == "C5"]
        self.assertEqual([(p.size, p.tp, p.bs, p.length, p.graph) for p in calib],
                         [("8B", 1, 1, 1024, True), ("8B", 1, 64, 1024, True), ("8B", 1, 16, 4096, True),
                          ("8B", 1, 1, 1024, False), ("32B", 2, 1, 1024, True)])
        self.assertEqual({p.key for p in calib}, {"H20_8B_tp1_on", "H20_8B_tp1_off", "H20_32B_tp2_on"})
        self.assertEqual([p.name for p in points if not p.graph],
                         [f"B5_H20_{s}_tp1_off_b{n}_l1024" for s in ("0.6B", "8B") for n in (1, 32)])
        moe = [p for p in b.plan(optional={"B9"}) if p.section == "B9"]
        fp8 = [p for p in b.plan(optional={"B10"}) if p.section == "B10"]
        self.assertEqual((len(moe), len(fp8)), (14, 15))
        self.assertEqual({p.group for p in moe}, {"H20_30B-A3B_tp1"})
        self.assertEqual({p.group for p in fp8}, {"H20_8B-FP8_tp1", "H20_32B-FP8_tp1", "H20_32B-FP8_tp2"})
        self.assertEqual(sorted(p.bs for p in moe if p.length in (256, 1024)), [1, 2, 4, 8, 16, 32, 64, 128, 256])
        self.assertTrue(all(p.bs * p.length <= 65536 for p in moe + fp8))
        self.assertTrue(all(p.bs * p.length <= 65536 for p in long))
        self.assertEqual({p.group for p in long},
                         {"H20_0.6B_tp1", "H20_8B_tp1", "H20_14B_tp1", "H20_32B_tp2"})
        self.assertEqual([(p.bs, p.length) for p in points if p.section == "B3"],
                         [(16, 128), (8, 256), (2, 1024), (1, 2048)])
        self.assertEqual(sum(p.bs == 1 and p.length == 2048 for p in points), 2)
        self.assertEqual([(p.bs, p.length) for p in points if p.section == "B1"],
                         [(1, 1024), (8, 1024), (32, 1024), (64, 1024), (128, 256), (256, 256)])

    def test_graph_limits_from_log(self):
        log = ("max_total_num_tokens=12\nmax_total_num_tokens=470000\n"
               "Capture target decode CUDA graph begin. avail mem=70 GB\n"
               "Capturing batches (bs=64 avail_mem=60.00 GB)\r"
               "Capture target decode CUDA graph end. bs=[1, 2, 4, 64], elapsed=3.10 s\n"
               "Capture target prefill CUDA graph begin. backend=breakable, num_tokens=[4, 8, 2048], avail mem=1 GB")
        self.assertEqual(b.graph_limits(log), dict(decode_graph_max_bs=64, prefill_graph_max_tokens=2048,
                                                   max_total_num_tokens=470000))
        self.assertEqual(b.graph_limits("no capture"), dict(decode_graph_max_bs=None,
                                                            prefill_graph_max_tokens=None,
                                                            max_total_num_tokens=None))

    def test_memory_failures_are_distinguished(self):
        p = b.plan()[0]
        for log, reason in [("max_total_num_tokens=900\nskipping due to max batch size limit", "KV 池不足.*900.*1088"),
                            ("torch.OutOfMemoryError: CUDA out of memory", "OOM"),
                            ("RuntimeError: Not enough memory for KV cache", "分配 KV 池")]:
            with self.subTest(reason=reason), patch.object(b, "execute", return_value=(0, log)):
                with self.assertRaisesRegex(MemoryError, reason):
                    b.attempt(p, self.models["8B"], self.flags, ["a"], self.out, 5)

    def test_all_and_resume(self):
        with patch.object(b, "probe", return_value=self.env), \
                patch.object(b, "execute", side_effect=fake_execute) as runner, \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(b.run(self.args, self.out), 2)
            self.assertEqual(runner.call_count, 38)
            state = b.read(self.out / "state.json")
            self.assertEqual(len(state), 37)
            self.assertEqual(sum(x["status"] == "完成" for x in state.values()), 36)
            retry = state["B6_H20_32B_tp1_on_b32_l1024"]
            self.assertEqual(retry["status"], "降级")
            self.assertIn("KV 池不足", retry["reason"])
            first = state["B1_H20_8B_tp1_on_b1_l1024"]
            self.assertEqual((first["decode_graph_max_bs"], first["prefill_graph_max_tokens"],
                              first["max_total_num_tokens"]), (2, 2048, 480000))
            self.assertIsNone(state["B5_H20_8B_tp1_off_b1_l1024"]["decode_graph_max_bs"])
            report = (self.out / "report.md").read_text()
            self.assertIn("| 256 / 2048 |", report)
            self.assertIn("| 无 / 无 |", report)
            self.assertIn("重复点 8B 1 × 2048（B2 与 B3）：Prefill 相差 0.0%", report)
            self.assertEqual(retry["row"]["batch_size"], 16)
            self.assertEqual(len(list(self.out.glob("*.jsonl"))), 9)
            self.assertEqual(sum(len(x.read_text().splitlines()) for x in self.out.glob("*.jsonl")), 32)
            b.run(self.args, self.out)
            self.assertEqual(runner.call_count, 38)
            self.args.extra = True
            with self.assertRaises(RuntimeError):
                b.run(self.args, self.out)

    def test_wrong_model_or_truncated_weights(self):
        path = self.models["8B"]
        self.assertTrue(b.valid_model(path, "8B"))
        self.assertFalse(b.valid_model(path, "14B"))
        self.assertFalse(b.valid_model(path, "8B-FP8"))
        self.assertTrue(b.valid_model(self.models["8B-FP8"], "8B-FP8"))
        self.assertFalse(b.valid_model(self.models["8B-FP8"], "8B"))
        self.assertTrue(b.valid_model(self.models["30B-A3B"], "30B-A3B"))
        self.assertFalse(b.valid_model(self.models["30B-A3B"], "32B"))
        for size, dtypes in [("8B-FP8", ["BF16"]), ("8B-FP8", ["F8_E4M3", "I8"]), ("30B-A3B", ["F8_E4M3"])]:
            with self.subTest(size=size, dtypes=dtypes):
                root = self.out / "variants" / "-".join(dtypes)
                root.mkdir(parents=True, exist_ok=True)
                self.assertFalse(b.valid_model(fake_model(root, size, dtypes), size))
        w = path / "model.safetensors"
        w.write_bytes(w.read_bytes()[:-1])
        self.assertFalse(b.valid_model(path, "8B"))

    def test_existing_weights_skip_download(self):
        b.download(self.out, list(b.MODELS))

    def test_download_allowlist_and_hash(self):
        source = self.models["8B"]
        dest = self.out / "download"
        names = ["tokenizer.json", "config.json", "model.safetensors"]
        files = [SimpleNamespace(rfilename=x, size=(source / x).stat().st_size,
                                 lfs=SimpleNamespace(sha256=b.sha256(source / x))) for x in names]
        files.append(SimpleNamespace(rfilename="untrusted.py"))
        api = SimpleNamespace(model_info=lambda *a, **kw: SimpleNamespace(sha="a"*40, siblings=files))
        def fetch(repo, name, **kw):
            self.assertEqual(repo, "Qwen/Qwen3-8B")
            self.assertFalse(kw["token"])
            self.assertEqual(kw["revision"], "a"*40)
            self.assertIn(name, names)
            return b.shutil.copy(source / name, kw["local_dir"])
        pkg = SimpleNamespace(HfApi=lambda **kw: api, hf_hub_download=fetch)
        with patch.dict(b.sys.modules, huggingface_hub=pkg), patch.object(b, "find_model", return_value=None), \
                patch.object(b.shutil, "disk_usage", return_value=SimpleNamespace(free=9 << 30)):
            b.download(dest, ["8B"])
            self.assertTrue(b.valid_model(dest / "Qwen3-8B", "8B"))
            files[2].lfs.sha256 = "0" * 64
            with self.assertRaises(RuntimeError):
                b.download(self.out / "second", ["8B"])

    def test_download_fp8_and_moe_repos(self):
        for size in ("8B-FP8", "30B-A3B"):
            source = self.models[size]
            names = ["tokenizer.json", "config.json", "model.safetensors"]
            files = [SimpleNamespace(rfilename=x, size=(source / x).stat().st_size,
                                     lfs=SimpleNamespace(sha256=b.sha256(source / x))) for x in names]
            api = SimpleNamespace(model_info=lambda repo, **kw: SimpleNamespace(sha="c"*40, siblings=files))
            repos = []
            def fetch(repo, name, **kw):
                repos.append(repo)
                return b.shutil.copy(source / name, kw["local_dir"])
            pkg = SimpleNamespace(HfApi=lambda **kw: api, hf_hub_download=fetch)
            dest = self.out / ("dl-" + size)
            with self.subTest(size=size), patch.dict(b.sys.modules, huggingface_hub=pkg), \
                    patch.object(b, "find_model", return_value=None), contextlib.redirect_stdout(io.StringIO()), \
                    patch.object(b.shutil, "disk_usage", return_value=SimpleNamespace(free=9 << 30)):
                b.download(dest, [size])
                self.assertEqual(set(repos), {"Qwen/" + b.MODELS[size][0]})
                self.assertTrue(b.valid_model(dest / b.MODELS[size][0], size))

    def test_download_without_hub_package(self):
        source = self.models["8B"]
        files = []
        for path in source.iterdir():
            files.append(dict(rfilename=path.name, size=path.stat().st_size,
                              lfs={"sha256": b.sha256(path)} if path.suffix == ".safetensors" else None))
        files.append(dict(rfilename="../unexpected.py", size=12))
        prefix = "https://huggingface.co/Qwen/Qwen3-8B/resolve/" + "b"*40 + "/"
        def respond(url, offset=0):
            if url == "https://huggingface.co/api/models/Qwen/Qwen3-8B?blobs=true":
                return io.BytesIO(json.dumps(dict(sha="b"*40, siblings=files)).encode())
            self.assertTrue(url.startswith(prefix))
            filename = url[len(prefix):]
            self.assertIn(filename, ("config.json", "tokenizer.json", "model.safetensors"))
            data = io.BytesIO((source / filename).read_bytes())
            data.status = 200
            return data
        dest = self.out / "stdlib"
        with patch.dict(b.sys.modules, huggingface_hub=None), patch.object(b, "find_model", return_value=None), \
                patch.object(b, "hub_open", side_effect=respond), \
                patch.object(b.shutil, "disk_usage", return_value=SimpleNamespace(free=9 << 30)):
            b.download(dest, ["8B"])
            self.assertTrue(b.valid_model(dest / "Qwen3-8B", "8B"))

    def test_range_and_restart(self):
        file = SimpleNamespace(rfilename="model.safetensors", size=6, lfs=True)
        for status, payload in [(206, b"def"), (200, b"abcdef")]:
            dest = self.out / str(status)
            dest.mkdir()
            (dest / "model.safetensors.part").write_bytes(b"abc")
            data = io.BytesIO(payload)
            data.status, data.headers = status, {"Content-Range": "bytes 3-5/6"}
            with patch.object(b, "hub_open", return_value=data) as fetch:
                path = b.fetch_file("Qwen3-8B", "a"*40, dest, file)
                self.assertEqual(fetch.call_args.args[1], 3)
                self.assertEqual(path.read_bytes(), b"abcdef")

    def test_bad_range_retains_partial(self):
        file = SimpleNamespace(rfilename="model.safetensors", size=6, lfs=True)
        tmp = self.out / "model.safetensors.part"
        tmp.write_bytes(b"abc")
        response = io.BytesIO(b"ef")
        response.status, response.headers = 206, {"Content-Range": "bytes 4-5/6"}
        with patch.object(b, "hub_open", return_value=response), self.assertRaises(RuntimeError):
            b.fetch_file("Qwen3-8B", "a"*40, self.out, file)
        self.assertEqual(tmp.read_bytes(), b"abc")

    def test_offline_mode(self):
        with patch.dict(b.os.environ, HF_HUB_OFFLINE="1"), patch.object(b, "find_model", return_value=None), \
                patch.object(b, "hub_open") as fetch, self.assertRaisesRegex(RuntimeError, "离线"):
            b.download(self.out, ["8B"])
        fetch.assert_not_called()

    def test_redirect_restrictions(self):
        for url in ("http://huggingface.co/file", "https://hf.co.example.org/file", "https://localhost"):
            with self.assertRaises(RuntimeError):
                b.HubRedirect().redirect_request(None, None, 302, "", {}, url)

    def test_subprocess_isolation(self):
        with patch.object(b, "inspect_cards", return_value=[dict(uid="GPU-a", ready=True)]):
            code = "import os; print(os.getenv('CUDA_VISIBLE_DEVICES'), os.getenv('HF_HUB_OFFLINE'))"
            rc, text = b.execute([b.sys.executable, "-c", code], self.out, ["GPU-a"], 5)
            self.assertEqual((rc, text.strip()), (0, "GPU-a 1"))

    def test_missing_graph_controls(self):
        with self.assertRaises(ValueError):
            b.model_cmd(b.Point("B5", "8B", 1, 1, graph=False), self.models["8B"], {"--tp-size"}, self.out)
        cmd = b.model_cmd(b.Point("C5", "8B", 1, 1, graph=False), self.models["8B"], self.flags, self.out)
        self.assertTrue(set(b.DISABLE) <= set(cmd))
        cmd = b.model_cmd(b.Point("C5", "8B", 1, 1), self.models["8B"], self.flags, self.out)
        self.assertFalse(set(b.DISABLE) & set(cmd))

    def test_invalid_results(self):
        path = self.out / "row.jsonl"
        p = b.plan()[0]
        for latency in (0, -1, float("nan"), None):
            path.write_text(json.dumps(dict(run_name=p.name, batch_size=1, input_len=1024,
                                            output_len=64, prefill_latency=latency, median_decode_latency=1)))
            with self.assertRaises(ValueError):
                b.result(path, p)

    def test_visibility_and_busy(self):
        rows = [[f"GPU-{n}", "H20", "98000", "10", "0", "600", "Disabled"] for n in range(6)]
        rows[2][1] = "H200"
        rows[3][-1] = "Enabled"
        rows[4][4] = "20"
        with patch.object(b, "query", side_effect=[rows, [["GPU-1"]]]), \
                patch.object(b, "cuda_ids", return_value=[f"GPU-{i}" for i in (5, 1, 2, 3, 4)]):
            self.assertEqual([c["uid"] for c in b.inspect_cards() if c["ready"]], ["GPU-5"])
        with patch.object(b, "inspect_cards", return_value=[]), patch.object(b.sp, "Popen") as pop:
            with self.assertRaises(ValueError):
                b.execute(["never"], self.out, ["GPU-1"], 5)
            pop.assert_not_called()

    def test_other_gpu_model(self):
        rows = [[f"GPU-{n}", name, "275000", "10", "0", "580", "Disabled"]
                for n, name in enumerate(["NVIDIA B300 SXM6 AC", "NVIDIA H20", "NVIDIA B300A"])]
        self.addCleanup(setattr, b, "GPU", b.GPU)
        b.GPU = "B300"
        with patch.object(b, "query", side_effect=[rows, []]), \
                patch.object(b, "cuda_ids", return_value=["GPU-0", "GPU-1", "GPU-2"]):
            self.assertEqual([c["uid"] for c in b.inspect_cards() if c["ready"]], ["GPU-0"])
        self.assertEqual(b.Point("C5", "32B", 2, 1).name, "C5_B300_32B_tp2_on_b1_l1024")
        self.assertEqual(b.repeat_names(), ("B2_B300_8B_tp1_on_b1_l2048", "B3_B300_8B_tp1_on_b1_l2048"))
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            self.invoke(1000, "plan", "--gpu", "B300 SXM")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.invoke(1000, "plan", "--gpu", "B300", "--only", "C5")
        self.assertIn("C5_B300_8B_tp1_off_b1_l1024", out.getvalue().splitlines())

    def test_check_needs_only_the_cards_of_selected_points(self):
        env = (*self.env[:1], ["a", "b"], self.models, dict.fromkeys(b.TOOLS), self.flags)
        with patch.object(b, "probe", return_value=env), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(self.invoke(1000, "check", "--only", "C5"), 0)
            self.assertEqual(self.invoke(1000, "check", "--only", "C5", "A2"), 2)
            self.assertEqual(self.invoke(1000, "check", "--only", "B6"), 2)

    def test_short_gpu_cooldown(self):
        card = dict(uid="GPU-A", index=0, ready=False, active=False, used="20", util="15")
        idle = dict(card, ready=True, util="0")
        with patch.object(b, "inspect_cards", side_effect=[[card], [idle]]), \
                patch("time.sleep") as sleep, contextlib.redirect_stdout(io.StringIO()):
            b.wait_for_idle(["GPU-A"])
            sleep.assert_called_once()

    def test_busy_gpu_never_launched(self):
        card = dict(uid="GPU-A", index=0, ready=False, active=True, used="900", util="0")
        with patch.object(b, "inspect_cards", return_value=[card]), \
                patch.object(b.sp, "Popen") as launch, patch("time.sleep") as sleep:
            with self.assertRaisesRegex(ValueError, "计算进程"):
                b.execute(["never"], self.out, ["GPU-A"], 1)
            launch.assert_not_called()
            sleep.assert_not_called()

    def test_utilization_never_drops(self):
        card = dict(uid="GPU-A", index=0, ready=False, active=False, used="30", util="98")
        with patch.object(b, "inspect_cards", return_value=[card]), \
                patch.object(b.sp, "Popen") as launch, patch("time.sleep") as sleep, \
                contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError, "98%"):
                b.execute(["never"], self.out, ["GPU-A"], 1)
            launch.assert_not_called()
            self.assertEqual(sleep.call_count, 5)

    def test_failure_points_to_exact_log(self):
        with patch.object(b, "execute", return_value=(1, "RuntimeError: private detail")):
            with self.assertRaises(RuntimeError) as caught:
                b.attempt(b.plan()[0], self.models["8B"], self.flags, ["a"], self.out, 5)
            self.assertIn(str(self.out / "log.txt"), str(caught.exception))
            self.assertIn("RuntimeError", str(caught.exception))
            self.assertNotIn("private detail", str(caught.exception))

    def test_ranked_gcc_error(self):
        log = ("driver.c:9:10: fatal error: Python.h: No such file or directory\n"
               "[rank0]: subprocess.CalledProcessError: private detail")
        with patch.object(b, "execute", return_value=(1, log)):
            with self.assertRaises(RuntimeError) as caught:
                b.attempt(b.plan()[0], self.models["8B"], self.flags, ["a"], self.out, 5)
            reason = str(caught.exception)
            self.assertIn("Python.h", reason)
            self.assertIn("CalledProcessError", reason)
            self.assertNotIn("private detail", reason)

    def test_probe_blocks_model_when_triton_cannot_build(self):
        flags = ("--model-path --batch-size --input-len --output-len --result-filename "
                 "--run-name --dtype --kv-cache-dtype --load-format --tp-size")
        def run(cmd, **kwargs):
            if "--help" in cmd:
                return b.sp.CompletedProcess(cmd, 0, flags)
            if "triton" in cmd[-1]:
                self.assertEqual(kwargs["env"]["CUDA_VISIBLE_DEVICES"], "GPU-idle")
                return b.sp.CompletedProcess(cmd, 1, "secret: fatal error: Python.h: No such file or directory")
            return b.sp.CompletedProcess(cmd, 0, "13.2 True True")
        card = dict(uid="GPU-idle", index=0, ready=True, name="H20", driver="600",
                    used="0", total="98000", util="0")
        output = io.StringIO()
        with patch.object(b, "versions", return_value=self.env[0]), \
                patch.object(b, "inspect_cards", return_value=[card]), \
                patch.object(b.sp, "run", side_effect=run), contextlib.redirect_stdout(output):
            self.assertFalse(b.probe(self.out)[-1])
        self.assertIn("Python.h", output.getvalue())
        self.assertNotIn("secret", output.getvalue())

    def test_empty_output_is_failure(self):
        with patch.object(b, "execute", return_value=(0, "")):
            with self.assertRaises(RuntimeError):
                b.attempt(b.plan()[0], self.models["8B"], self.flags, ["a"], self.out, 5)

    def test_no_fallback_on_other_error(self):
        with patch.object(b, "probe", return_value=self.env), \
                patch.object(b, "execute", return_value=(1, "bad argument")) as runner, \
                contextlib.redirect_stdout(io.StringIO()):
            self.args.only = {"B6"}
            self.assertEqual(b.run(self.args, self.out), 2)
            self.assertEqual(runner.call_count, 8)

    def test_moe_and_fp8_points_load_only_their_models(self):
        self.args.only = {"B9", "B10"}
        seen = []
        def probe(root, sizes):
            seen.append(sizes)
            return self.env
        with patch.object(b, "probe", side_effect=probe), \
                patch.object(b, "execute", side_effect=fake_execute) as runner, \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(b.run(self.args, self.out), 0)
        self.assertEqual(seen, [["30B-A3B", "8B-FP8", "32B-FP8"]])
        self.assertEqual(runner.call_count, 29)
        models = {Path(c.args[0][c.args[0].index("--model-path") + 1]).name for c in runner.call_args_list}
        self.assertEqual(models, {"Qwen3-30B-A3B", "Qwen3-8B-FP8", "Qwen3-32B-FP8"})
        self.assertEqual(sorted(x.name for x in self.out.glob("*.jsonl")),
                         ["H20_30B-A3B_tp1_on.jsonl", "H20_32B-FP8_tp1_on.jsonl",
                          "H20_32B-FP8_tp2_on.jsonl", "H20_8B-FP8_tp1_on.jsonl"])
        # analyze 只转换样本，不调用 curves
        self.args.fit_script = self.out / "convert.py"
        self.args.fit_script.write_text("""
from pathlib import Path
import sys
a = sys.argv
if '--help' in a:
    print('curves --no-cuda-graph')
else:
    assert a[1] == 'from-model-batch', a
    Path(a[a.index('-o')+1]).write_text('{}\\n' * 2 * len(Path(a[2]).read_text().splitlines()))
""")
        self.args.configs, self.args.decode_max, self.args.prefill_max = None, None, None
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.assertEqual(b.analyze(self.args, self.out), 0)
        self.assertIn("H20_30B-A3B_tp1_on.jsonl", output.getvalue())

    def test_check_looks_only_for_selected_models(self):
        with patch.object(b, "probe", return_value=self.env) as probe, contextlib.redirect_stdout(io.StringIO()):
            self.invoke(1000, "check", "--models", str(self.out), "--only", "B10")
            self.assertEqual(probe.call_args.args[1], ["8B-FP8", "32B-FP8"])
            self.invoke(1000, "check", "--models", str(self.out))
            self.assertEqual(probe.call_args.args[1], b.CORE)

    def test_analysis(self):
        self.args.fit_script = self.out / "convert.py"
        self.args.configs = self.out
        self.args.decode_max = self.args.prefill_max = None
        for point in b.plan():
            b.save(self.out / (point.group + ".json"), {})
        self.args.fit_script.write_text("""
from pathlib import Path
import sys
a = sys.argv
if '--help' in a:
    print('curves --no-cuda-graph')
elif a[1] == 'from-model-batch':
    assert ('_off.jsonl' in a[2]) == ('--no-cuda-graph' in a)
    Path(a[a.index('-o')+1]).write_text('{}\\n' * 2 * len(Path(a[2]).read_text().splitlines()))
else:
    assert a[1] == 'curves' and a.count('--group') == 7
    assert a[a.index('--graph-decode-max-bs')+1] == '256'
    assert a[a.index('--graph-prefill-max-tokens')+1] == '2048'
    out = Path(a[a.index('--out')+1])
    out.mkdir()
    (out / 'curves_report.md').write_text('test')
""")
        with patch.object(b, "probe", return_value=self.env), \
                patch.object(b, "execute", side_effect=fake_execute), contextlib.redirect_stdout(io.StringIO()):
            b.run(self.args, self.out)
            self.assertEqual(b.analyze(self.args, self.out), 0)
            state = b.read(self.out / "state.json")
            state["B1_H20_8B_tp1_on_b8_l1024"]["prefill_graph_max_tokens"] = 1024
            with self.assertRaisesRegex(ValueError, "不一致"):
                b.logged_graph_limits(state, b.plan())
            state["B1_H20_8B_tp1_on_b8_l1024"]["decode_graph_max_bs"] = 4
            with self.assertRaisesRegex(ValueError, "b8_l1024"):
                b.logged_graph_limits(state, b.plan())
            del state["B1_H20_8B_tp1_on_b8_l1024"]["decode_graph_max_bs"]
            with self.assertRaisesRegex(ValueError, "旧版"):
                b.logged_graph_limits(state, b.plan())


if __name__ == "__main__":
    unittest.main()
