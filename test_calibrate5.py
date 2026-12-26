"""calibrate5.py 的离线测试：用一个玩具计时程序代替仿真器，不需要 GPU 和仿真器。"""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

import importlib.util

import calibrate5 as c

SCIPY = unittest.skipUnless(importlib.util.find_spec("scipy") and importlib.util.find_spec("numpy"),
                            "拟合需要 numpy、scipy")

# 玩具计时：每层 10 个阶段，GPU 侧 = 间隙 + max(计算 (T + M_half), 权重与 KV 读取) + TP 通信；
# 不走 Graph 时与 CPU 启动取大，与仿真器的口径一致
TOY = r'''
import json, sys
d = json.load(sys.stdin)
inf = d["inference"]; hw = inf["hardware"]; tp = inf["tp_size"]
layers = sum(x["count"] for x in inf["model"]["layers"]); h = inf["model"]["hidden_size"]
params = 12 * h * h * layers / tp
out = []
for s in d["steps"]:
    pre, ctx = s["prefill"], s["decode_contexts"]
    tokens = sum(n for n, _ in pre) if pre else len(ctx)
    limit = inf.get("cuda_graph_max_bs_prefill" if pre else "cuda_graph_max_bs_decode")
    n = 10 * layers
    compute = 2 * params * (tokens + hw["gemm_half_saturation_tokens"]) / (hw["effective_fp16_tflops"] * 1e9)
    memory = (2 * params / (hw["effective_hbm_gb_s"] * 1e6)
              + 4 * h * layers / tp * sum(ctx) / (hw["effective_kv_hbm_gb_s"] * 1e6))
    gpu = n * hw["kernel_overhead_graph_ms"] + max(compute, memory)
    if tp > 1:
        gpu += 4 * layers * tokens * h / (hw["effective_interconnect_gb_s"] * 1e6)
    out.append(gpu if limit is not None and tokens <= limit else max(n * hw["kernel_overhead_ms"], gpu))
print(json.dumps(out))
'''
TRUE = {"effective_fp16_tflops": 135.0, "effective_hbm_gb_s": 3460.0, "kernel_overhead_ms": 0.11,
        "kernel_overhead_graph_ms": 0.0113, "gemm_half_saturation_tokens": 16.9, "effective_kv_hbm_gb_s": 1534.0}
CONFIGS = Path(__file__).resolve().parent / "data/h20/configs"


class Calibrate5Tests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / "toy.py").write_text(TOY)
        self.cmd = [sys.executable, str(self.root / "toy.py")]

    def results(self, folder, names, gpu="H20", extra=None):
        """按玩具模型和真值生成一个 bench.py 结果目录"""
        state = {}
        for name in names:
            m = c.NAME.match(name.replace("H20", gpu))
            name = m.string
            bs, length, graph = int(m["bs"]), int(m["length"]), m["graph"] == "on"
            point = dict(name=name, gpu=gpu, size=m["size"], tp=int(m["tp"]), graph=graph, section=m["section"],
                         limits=(bs, 8192) if graph else (None, None), bs=bs, length=length, output=64,
                         prefill_ms=1.0, decode_ms=1.0)
            batch, _ = c.samples([point], CONFIGS)
            fixed = {"collective_latency_ms": 0.0, "effective_interconnect_gb_s": 350.0}
            # 没有配置的测点（如 MoE）不进计时，写个占位值
            pre, dec = c.predict(self.cmd, batch, {**TRUE, **fixed}) if batch else (1.0, 1.0)
            row = dict(run_name=name, batch_size=bs, input_len=length, output_len=64,
                       prefill_latency=pre / 1000, median_decode_latency=dec / 1000)
            state[name] = {"status": "完成", "row": row, "decode_graph_max_bs": bs if graph else None,
                           "prefill_graph_max_tokens": 8192 if graph else None}
        state.update(extra or {})
        path = self.root / folder
        path.mkdir()
        (path / "state.json").write_text(json.dumps(state, ensure_ascii=False))
        return path

    def run_main(self, *args):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = c.main([str(a) for a in args])
        return code, out.getvalue()

    @SCIPY
    def test_recovers_parameters_from_the_five_runs(self):
        names = ["C5_H20_8B_tp1_on_b1_l1024", "C5_H20_8B_tp1_on_b64_l1024", "C5_H20_8B_tp1_on_b16_l4096",
                 "C5_H20_8B_tp1_off_b1_l1024", "C5_H20_32B_tp2_on_b1_l1024"]
        extra = {"A1_tp2": {"status": "完成"}, "B6_H20_32B_tp8_on_b1_l1024": {"status": "跳过"}}
        train = self.results("train", names, extra=extra)
        held = self.results("held", ["B7_H20_14B_tp1_on_b32_l1024", "B5_H20_0.6B_tp1_off_b1_l1024",
                                     "B9_H20_30B-A3B_tp1_on_b1_l1024"])
        code, text = self.run_main(train, held, "--step-cmd", *self.cmd, "--peak-tflops", 148,
                                   "--peak-hbm", 4000, "--interconnect", 350, "--configs", CONFIGS)
        self.assertEqual(code, 0)
        result = json.loads((train / "calib5.json").read_text())
        for key, value in TRUE.items():
            self.assertAlmostEqual(result["params"][key] / value, 1.0, delta=0.01, msg=key)
        self.assertEqual(len(result["train"]), 10)
        self.assertEqual(len(result["held"]), 4)  # 30B-A3B 没有配置，跳过
        self.assertLess(max(abs(e) for e in result["held"].values()), 0.01)
        self.assertIn("跳过 1 个测点", text)
        self.assertEqual(result["graph_limits"]["C5_H20_8B_tp1_off_b1_l1024"], [None, None])
        self.assertTrue((train / "calib5.md").is_file())

    @SCIPY
    def test_other_gpu_borrows_h20_model_configs(self):
        train = self.results("train", ["C5_H20_8B_tp1_on_b1_l1024", "C5_H20_8B_tp1_off_b1_l1024",
                                       "C5_H20_8B_tp1_on_b64_l1024"], gpu="B300")
        code, _ = self.run_main(train, "--step-cmd", *self.cmd, "--peak-tflops", 2250, "--peak-hbm", 8000,
                                "--configs", CONFIGS, "--fix", "kv=1534", "--fix", "m_half=16.9")
        self.assertEqual(code, 0)
        result = json.loads((train / "calib5.json").read_text())
        self.assertEqual(result["params"]["effective_kv_hbm_gb_s"], 1534.0)
        self.assertNotIn("effective_interconnect_gb_s", result["params"])
        self.assertTrue(all(name.startswith("C5_B300_") for name in result["graph_limits"]))

    def test_errors(self):
        train = self.results("train", ["C5_H20_32B_tp2_on_b1_l1024"])
        base = [train, "--step-cmd", *self.cmd, "--peak-tflops", 148, "--peak-hbm", 4000, "--configs", CONFIGS]
        with self.assertRaisesRegex(SystemExit, "interconnect"):
            self.run_main(*base)
        with self.assertRaisesRegex(SystemExit, "不认识"):
            self.run_main(*base, "--interconnect", 350, "--fix", "speed=1")
        with self.assertRaisesRegex(SystemExit, "没有 B1"):
            self.run_main(*base, "--interconnect", 350, "--train", "B1")
        state = json.loads((train / "state.json").read_text())
        for item in state.values():
            item.pop("decode_graph_max_bs")
        (train / "state.json").write_text(json.dumps(state))
        with self.assertRaisesRegex(ValueError, "decode-max"):
            c.load_points([train])
        self.assertEqual(c.load_points([train], 256, 8192)[0]["limits"], (256, 8192))


if __name__ == "__main__":
    unittest.main()
