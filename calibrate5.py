#!/usr/bin/env python3
"""用少量实测拟合仿真器的 6 个硬件参数，默认只用 bench.py 的 C5 五次运行。

不需要 GPU，在装有仿真器的机器上运行。逐步计时交给外部程序（--step-cmd），协议：
stdin 读 {"inference": 推理配置, "steps": [{"prefill": [[新 token, 复用 token], ...], "decode_contexts": [...]}]}，
stdout 输出各步耗时（ms）的 JSON 数组。仿真器校准工具里的 rust_check 按此协议实现。
需要 numpy 与 scipy。
"""
import argparse
import copy
import json
from pathlib import Path
import re
import subprocess as sp
import sys

NAME = re.compile(r"^(?P<section>[A-Z]\d+)_(?P<gpu>[A-Za-z0-9]+)_(?P<size>[\w.\-]+)_tp(?P<tp>\d+)"
                  r"_(?P<graph>on|off)_b(?P<bs>\d+)_l(?P<length>\d+)$")
# 拟合的参数：名字 → (初值, 下界, 上界)，"peak"/"hbm" 表示按标称算力 / 带宽的倍数
PARAMS = {
    "effective_fp16_tflops": (0.9, 0.1, 1.2, "peak"),
    "effective_hbm_gb_s": (0.85, 0.15, 1.05, "hbm"),
    "kernel_overhead_ms": (0.1, 1e-4, 1.0, None),
    "kernel_overhead_graph_ms": (0.02, 1e-4, 1.0, None),
    "gemm_half_saturation_tokens": (10.0, 1e-3, 500.0, None),
    "effective_kv_hbm_gb_s": (0.85, 0.05, 1.05, "hbm"),
}
SHORT = {"fp16": "effective_fp16_tflops", "hbm": "effective_hbm_gb_s", "ko": "kernel_overhead_ms",
         "ko_graph": "kernel_overhead_graph_ms", "m_half": "gemm_half_saturation_tokens",
         "kv": "effective_kv_hbm_gb_s"}
DONE = ("完成", "降级")


def load_points(dirs, decode_max=None, prefill_max=None):
    """bench.py 结果目录 → 测点列表；每点含 Graph 上限（日志记录，或手动指定）"""
    points = []
    for d in dirs:
        state = json.loads((Path(d) / "state.json").read_text(encoding="utf8"))
        for name, item in state.items():
            m = NAME.match(name)
            if not m or item.get("status") not in DONE or "row" not in item:
                continue
            row = item["row"]
            graph = m["graph"] == "on"
            limits = (None, None)
            if graph:
                logged = (item.get("decode_graph_max_bs"), item.get("prefill_graph_max_tokens"))
                limits = (decode_max or logged[0], prefill_max or logged[1])
                if limits[0] is None:
                    raise ValueError(f"{name} 没有记录 Decode Graph 上限，请用 --decode-max / --prefill-max 指定")
            points.append(dict(name=name, section=m["section"], gpu=m["gpu"], size=m["size"],
                               tp=int(m["tp"]), graph=graph, limits=limits, bs=row["batch_size"],
                               length=row["input_len"], output=row["output_len"],
                               prefill_ms=row["prefill_latency"] * 1000,
                               decode_ms=row["median_decode_latency"] * 1000))
    return points


def config_for(configs, p):
    """模型与 TP 部分的推理配置；没有本卡的文件时借用 H20 的同款配置，硬件参数随后整体替换"""
    for gpu in (p["gpu"], "H20"):
        path = Path(configs) / f"{gpu}_{p['size']}_tp{p['tp']}.json"
        if path.is_file():
            return json.loads(path.read_text(encoding="utf8"))["inference"]
    return None


def samples(points, configs):
    """每个测点两个样本：整批 Prefill 一次，Decode 取中位步（上下文 = 输入 + 输出 / 2）"""
    out, skipped = [], []
    for p in points:
        inference = config_for(configs, p)
        if inference is None:
            skipped.append(p["name"])
            continue
        context = p["length"] + p["output"] // 2
        for phase, step, ms in (
                ("prefill", {"prefill": [[p["length"], 0]] * p["bs"], "decode_contexts": []}, p["prefill_ms"]),
                ("decode", {"prefill": [], "decode_contexts": [context] * p["bs"]}, p["decode_ms"])):
            out.append(dict(tag=f"{p['name']}/{phase}", point=p, inference=inference, step=step, measured=ms))
    return out, skipped


def predict(step_cmd, batch, params):
    """按 (配置, Graph 上限) 分组调用外部计时程序，返回与 batch 同序的耗时"""
    groups = {}
    for i, s in enumerate(batch):
        p = s["point"]
        key = (id(s["inference"]), p["tp"], p["limits"])
        groups.setdefault(key, []).append(i)
    result = [0.0] * len(batch)
    for (_, tp, (decode_max, prefill_max)), idx in groups.items():
        inference = copy.deepcopy(batch[idx[0]]["inference"])
        memory = inference.get("hardware", {}).get("memory_bytes_per_gpu", 80_000_000_000)
        inference["hardware"] = dict(name=batch[idx[0]]["point"]["gpu"], memory_bytes_per_gpu=memory,
                                     gpu_count=tp, **params)
        inference["tp_size"] = tp
        inference.pop("cuda_graph_max_bs_decode", None)
        inference.pop("cuda_graph_max_bs_prefill", None)
        if decode_max:
            inference["cuda_graph_max_bs_decode"] = decode_max
        if prefill_max:
            inference["cuda_graph_max_bs_prefill"] = prefill_max
        payload = json.dumps({"inference": inference, "steps": [batch[i]["step"] for i in idx]})
        proc = sp.run(step_cmd, input=payload, capture_output=True, text=True)
        if proc.returncode:
            raise RuntimeError(f"计时程序退出码 {proc.returncode}：{proc.stderr.strip()[-500:]}")
        values = json.loads(proc.stdout)
        if len(values) != len(idx) or not all(isinstance(v, (int, float)) and v > 0 for v in values):
            raise RuntimeError("计时程序的输出与步数不符或含非正数")
        for i, v in zip(idx, values):
            result[i] = float(v)
    return result


def fit(step_cmd, train, peak, hbm, fixed, free):
    import numpy as np
    from scipy.optimize import least_squares

    scale = {"peak": peak, "hbm": hbm, None: 1.0}
    x0 = [PARAMS[k][0] * scale[PARAMS[k][3]] for k in free]
    lo = [PARAMS[k][1] * scale[PARAMS[k][3]] for k in free]
    hi = [PARAMS[k][2] * scale[PARAMS[k][3]] for k in free]
    measured = np.array([s["measured"] for s in train])

    def params_of(x):
        return {**fixed, **dict(zip(free, np.exp(x)))}

    def resid(x):
        return np.log(np.array(predict(step_cmd, train, params_of(x))) / measured)

    r = least_squares(resid, np.log(x0), diff_step=1e-3, xtol=1e-6, ftol=1e-8, bounds=(np.log(lo), np.log(hi)))
    params = params_of(r.x)
    at_bound = [k for k, v, a, b in zip(free, np.exp(r.x), lo, hi) if v <= a * 1.001 or v >= b * 0.999]
    return params, at_bound


def report(title, batch, predicted):
    errors = [p / s["measured"] - 1 for s, p in zip(batch, predicted)]
    lines = [f"## {title}", "", "| 样本 | 实测 ms | 仿真 ms | 误差 |", "|---|---:|---:|---:|"]
    for s, p, e in zip(batch, predicted, errors):
        lines.append(f"| {s['tag']} | {s['measured']:.3f} | {p:.3f} | {e * 100:+.1f}% |")
    absolute = sorted(abs(e) for e in errors)
    summary = (f"{len(errors)} 个样本：MAPE {sum(absolute) / len(absolute) * 100:.1f}%，"
               f"10% 以内 {sum(e <= 0.1 for e in absolute)} 个，最大 {absolute[-1] * 100:.0f}%")
    return lines + ["", summary, ""], summary, dict(zip((s["tag"] for s in batch), errors))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", type=Path, nargs="+", help="bench.py 的结果目录（含 state.json），可多个")
    parser.add_argument("--step-cmd", nargs="+", required=True, help="逐步计时程序及其参数，例如 rust_check 的路径")
    parser.add_argument("--peak-tflops", type=float, required=True, help="标称 BF16 稠密算力（TFLOPS），定初值和范围")
    parser.add_argument("--peak-hbm", type=float, required=True, help="标称 HBM 带宽（GB/s），定初值和范围")
    parser.add_argument("--interconnect", type=float, help="互联有效带宽（GB/s），有 TP>1 的测点时必填，建议取 A1 的 busbw")
    parser.add_argument("--configs", type=Path, default=Path(__file__).resolve().parent / "data/h20/configs",
                        help="仿真器推理配置目录，文件名 <GPU>_<型号>_tp<N>.json；没有本卡的文件时借用 H20 的")
    parser.add_argument("--train", nargs="+", default=["C5"], help="用于拟合的分组，默认 C5，其余完成的测点作留出检验")
    parser.add_argument("--fix", action="append", default=[], metavar="名字=值",
                        help=f"固定某个参数不拟合，名字可用 {', '.join(SHORT)}")
    parser.add_argument("--decode-max", type=int, help="覆盖日志里的 Decode Graph 上限")
    parser.add_argument("--prefill-max", type=int, help="覆盖日志里的 Prefill Graph 上限")
    parser.add_argument("--out", type=Path, help="结果 JSON，默认写到第一个结果目录下的 calib5.json")
    args = parser.parse_args(argv)

    points = load_points(args.results, args.decode_max, args.prefill_max)
    batch, skipped = samples(points, args.configs)
    if skipped:
        print(f"没有对应配置，跳过 {len(skipped)} 个测点（如 MoE、FP8 需另配）：{', '.join(skipped[:5])}"
              + (" 等" if len(skipped) > 5 else ""))
    train = [s for s in batch if s["point"]["section"] in args.train]
    held = [s for s in batch if s["point"]["section"] not in args.train]
    if not train:
        raise SystemExit(f"结果目录里没有 {'/'.join(args.train)} 分组的完成测点")
    fixed = {"collective_latency_ms": 0.0}
    if any(s["point"]["tp"] > 1 for s in batch):
        if not args.interconnect:
            raise SystemExit("有 TP>1 的测点，请用 --interconnect 给出互联有效带宽（A1 的 busbw）")
        fixed["effective_interconnect_gb_s"] = args.interconnect
    for item in args.fix:
        key, _, value = item.partition("=")
        key = SHORT.get(key, key)
        if key not in PARAMS or not value:
            raise SystemExit(f"--fix 不认识 {item}")
        fixed[key] = float(value)
    free = [k for k in PARAMS if k not in fixed]
    if all(s["point"]["graph"] for s in train) and "kernel_overhead_ms" in free:
        print("提示：训练集没有关 Graph 的测点，kernel_overhead_ms（CPU 启动）无法辨识，结果停在初值附近")
    if not any(s["point"]["length"] >= 4096 and s["tag"].endswith("/decode") for s in train) \
            and "effective_kv_hbm_gb_s" in free:
        print("提示：训练集没有长上下文 Decode，effective_kv_hbm_gb_s 无法辨识，建议 --fix kv=<HBM 带宽的一半>")

    params, at_bound = fit(args.step_cmd, train, args.peak_tflops, args.peak_hbm, fixed, free)
    lines = ["# 少量实测拟合", "", "拟合得到的硬件参数（写入仿真器 inference.hardware）：", "", "```json",
             json.dumps({k: round(v, 4) for k, v in params.items()}, indent=2), "```", ""]
    if at_bound:
        lines += [f"注意：{', '.join(at_bound)} 落在范围边界，数据可能不足以确定它们。", ""]
    part, train_summary, train_err = report(f"训练（{'/'.join(args.train)}）", train,
                                            predict(args.step_cmd, train, params))
    lines += part
    result = dict(params=params, at_bound=at_bound, train=train_err, train_summary=train_summary,
                  graph_limits={s["point"]["name"]: s["point"]["limits"] for s in batch},
                  peak_tflops=args.peak_tflops, peak_hbm=args.peak_hbm)
    if held:
        part, held_summary, held_err = report("留出检验", held, predict(args.step_cmd, held, params))
        lines += part
        result.update(held=held_err, held_summary=held_summary)
    text = "\n".join(lines)
    print(text)
    out = args.out or args.results[0] / "calib5.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf8")
    out.with_suffix(".md").write_text(text + "\n", encoding="utf8")
    print(f"已写入 {out} 与 {out.with_suffix('.md')}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except ImportError as e:
        sys.exit(f"缺少依赖（需要 numpy、scipy）：{e}")
    except (OSError, ValueError, RuntimeError) as e:
        sys.exit(f"未完成（{type(e).__name__}）{e}")
