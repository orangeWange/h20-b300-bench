#!/usr/bin/env python3
"""单机实测，默认 H20，--gpu 换其他型号。默认仅检查，download 是唯一主动下载模型的入口。"""
import argparse
import csv
import ctypes
import dataclasses
import fcntl
import hashlib
import importlib.metadata as metadata
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import signal
import subprocess as sp
import sys
import tempfile
import time
import uuid
from types import SimpleNamespace
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, HTTPRedirectHandler, build_opener

# Qwen 仓库名、hidden size、层数、model_type、权重格式。CORE 为 B1–B8 用的 BF16 Dense 模型。
MODELS = {"0.6B": ("Qwen3-0.6B", 1024, 28, "qwen3", "bf16"),
          "8B": ("Qwen3-8B", 4096, 36, "qwen3", "bf16"),
          "14B": ("Qwen3-14B", 5120, 40, "qwen3", "bf16"),
          "32B": ("Qwen3-32B", 5120, 64, "qwen3", "bf16"),
          "30B-A3B": ("Qwen3-30B-A3B", 2048, 48, "qwen3_moe", "bf16"),
          "8B-FP8": ("Qwen3-8B-FP8", 4096, 36, "qwen3", "fp8"),
          "32B-FP8": ("Qwen3-32B-FP8", 5120, 64, "qwen3", "fp8")}
CORE = ["0.6B", "8B", "14B", "32B"]
# 默认不跑、须用 --only 显式指定的分组
OPTIONAL = ("B8", "B9", "B10", "C5")
# 各权重格式允许的 safetensors 张量类型；FP8 检查点的权重为 E4M3，块 scale 与 norm 等为 BF16/F32
DTYPES = {"bf16": {"BF16"}, "fp8": {"F8_E4M3", "BF16", "F32"}}
BENCH = [sys.executable, "-m", "sglang.benchmark.model_batch"]
TOOLS = ["all_reduce_perf", "nvbandwidth", "mamf-finder.py"]
OFFLINE = dict(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1")
DISABLE = ["--disable-decode-cuda-graph", "--disable-prefill-cuda-graph"]
# 选卡与测点命名用的 GPU 型号，由 --gpu 设定。默认 H20，已有测点名和结果目录不变
GPU = "H20"


@dataclasses.dataclass(frozen=True)
class Point:
    section: str
    size: str
    tp: int
    bs: int
    length: int = 1024
    graph: bool = True

    @property
    def group(self):
        return f"{GPU}_{self.size}_tp{self.tp}"

    @property
    def key(self):
        return self.group + ("_on" if self.graph else "_off")

    @property
    def name(self):
        return f"{self.section}_{self.key}_b{self.bs}_l{self.length}"


# B8: long-context decode across models and batches so the KV read rate is testable.
# Each point prefills at most 65536 tokens in one forward, the largest single prefill B1/B4 ran.
LONG_CONTEXT = [("0.6B", 1, 1, 16384), ("0.6B", 1, 1, 65536), ("0.6B", 1, 16, 4096),
                ("8B", 1, 4, 16384), ("8B", 1, 16, 4096), ("14B", 1, 1, 16384),
                ("32B", 2, 1, 16384), ("32B", 2, 1, 65536), ("32B", 2, 4, 16384)]
# B9: MoE（Qwen3-30B-A3B，128 专家选 8）。只用 TP1：此时没有专家切分，SGLang 与仿真器的专家放置一致。
# 小 batch Decode 每步只读部分专家的权重，batch 1–256 的扫描用来检验这一点；另测几档 Prefill 长度。
MOE = ([(b, 1024) for b in (1, 2, 4, 8, 16, 32, 64)] + [(b, 256) for b in (128, 256)]
       + [(1, n) for n in (128, 512, 2048, 8192, 16384)])
# B10: FP8 块量化检查点（128×128 权重块、动态激活量化），8B 对照 B1/B2，32B 对照 B6。
FP8 = ([("8B-FP8", 1, b, 1024) for b in (1, 8, 32, 64)] + [("8B-FP8", 1, b, 256) for b in (128, 256)]
       + [("8B-FP8", 1, 1, n) for n in (128, 512, 2048, 8192, 16384)]
       + [("32B-FP8", t, b, 1024) for t in (1, 2) for b in (1, 32)])
# C5：新卡最少的 5 次运行（10 个样本），给 calibrate5.py 拟合 6 个硬件参数。依次覆盖小 batch Decode
# （带宽与 Graph 开销）、大 batch Prefill（算力）、长上下文 Decode（KV 带宽）、关 Graph（CPU 启动）和 TP2。
# 在 H20 上只用这 5 次拟合，其余 72 个样本留出误差 4.6%。只需 8B、32B 两款模型和 2 张卡。
CALIB5 = [("8B", 1, 1, 1024, True), ("8B", 1, 64, 1024, True), ("8B", 1, 16, 4096, True),
          ("8B", 1, 1, 1024, False), ("32B", 2, 1, 1024, True)]


def plan(extra=False, optional=()):
    points = [Point("B1", "8B", 1, b) for b in [1, 8, 32, 64]]
    # model_batch prefills the whole batch in one forward. Large batches mainly serve decode,
    # so input 256 keeps prefill within b64 x 1024 and b256 reads as much KV as b64 x 1024.
    points += [Point("B1", "8B", 1, b, 256) for b in (128, 256)]
    points += [Point("B2", "8B", 1, 1, n) for n in (128, 512, 2048, 8192)]
    points += [Point("B3", "8B", 1, b, n)
               for b, n in [(16, 128), (8, 256), (2, 1024), (1, 2048)]]
    points += [Point("B4", "8B", 1, 1, n) for n in (16384, 65536)]
    points += [Point("B5", s, 1, b, graph=False) for s in ("0.6B", "8B") for b in (1, 32)]
    points += [Point("B6", "32B", t, b) for t in (1, 2, 4, 8) for b in (1, 32)]
    points += [Point("B7", s, 1, b) for s in ("0.6B", "14B") for b in (1, 32)]
    if extra:
        points += [Point("B1", "8B", 1, 16)]
        points += [Point("B6", "32B", t, 128) for t in (1, 2, 4, 8)]
    if "B8" in optional:
        points += [Point("B8", s, t, b, n) for s, t, b, n in LONG_CONTEXT]
    if "B9" in optional:
        points += [Point("B9", "30B-A3B", 1, b, n) for b, n in MOE]
    if "B10" in optional:
        points += [Point("B10", s, t, b, n) for s, t, b, n in FP8]
    if "C5" in optional:
        points += [Point("C5", s, t, b, n, g) for s, t, b, n, g in CALIB5]
    return points


def selected(args):
    """本次 --only 选中的模型测点"""
    return [p for p in plan(args.extra, set(args.only) & set(OPTIONAL)) if p.section in args.only]


def save(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf8")
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def capture(cmd, timeout=25, gpu=None):
    env = {**os.environ, **OFFLINE}
    if gpu:
        env["CUDA_VISIBLE_DEVICES"] = gpu
    try:
        proc = sp.run(cmd, stdout=sp.PIPE, stderr=sp.STDOUT, timeout=timeout,
                      env=env, text=True, errors="replace")
    except (OSError, sp.TimeoutExpired) as e:
        raise RuntimeError(f"{cmd[0]} 无法运行或超时") from e
    if proc.returncode:
        raise RuntimeError(f"{' '.join(cmd[:3])} 退出码 {proc.returncode}，请单独检查该命令")
    return proc.stdout


def cuda_ids():
    # CUDA logical ordinals already honor the scheduler's visibility and ordering.
    driver = ctypes.CDLL("libcuda.so.1")

    def call(fn, *args):
        status = getattr(driver, fn)(*args)
        if status:
            raise RuntimeError(f"CUDA {fn} 返回 {status}")

    call("cuInit", 0)
    count = ctypes.c_int()
    call("cuDeviceGetCount", ctypes.byref(count))
    ids = []
    for ordinal in range(count.value):
        device = ctypes.c_int()
        raw = ctypes.create_string_buffer(16)
        call("cuDeviceGet", ctypes.byref(device), ordinal)
        call("cuDeviceGetUuid", raw, device)
        ids.append("GPU-" + str(uuid.UUID(bytes=raw.raw)))
    return ids


def query(kind, fields):
    output = capture(["nvidia-smi", f"--query-{kind}={fields}", "--format=csv,noheader,nounits"])
    return [[v.strip() for v in row] for row in csv.reader(output.splitlines()) if row]


def inspect_cards():
    rows = query("gpu", "uuid,name,memory.total,memory.used,utilization.gpu,driver_version,mig.mode.current")
    busy = {row[0] for row in query("compute-apps", "gpu_uuid")}
    if any(not x.startswith("GPU-") for x in busy):
        raise RuntimeError("无法可靠判断 GPU 进程占用")
    table = {r[0]: r[1:] for r in rows}
    cards = []
    for i, uid in enumerate(cuda_ids()):
        if uid not in table:
            raise RuntimeError("CUDA 和 nvidia-smi 的设备标识不一致，检查 MIG 与容器配置")
        name, total, used, util, driver, mig = table[uid]
        ok = bool(re.search(rf"\b{re.escape(GPU)}\b", name, re.I)) and mig in ("Disabled", "[N/A]", "N/A")
        idle = uid not in busy and used.isdigit() and int(used) < 1024 and util == "0"
        cards.append(dict(index=i, uid=uid, name=name, total=total, used=used, util=util,
                          driver=driver, mig=mig, active=uid in busy, ready=ok and idle))
    return cards


def valid_model(path, size):
    _, hidden, layers, model_type, weights = MODELS[size]
    try:
        cfg = read(path / "config.json")
        quant = cfg.get("quantization_config")
        if (cfg.get("model_type") != model_type or
                (cfg.get("hidden_size"), cfg.get("num_hidden_layers")) != (hidden, layers)):
            return False
        if (bool(quant) != (weights == "fp8") or quant and (
                quant.get("quant_method") != "fp8" or quant.get("weight_block_size") != [128, 128])):
            return False
        if not (path / "tokenizer.json").is_file():
            return False
        index = path / "model.safetensors.index.json"
        names = set(read(index)["weight_map"].values()) if index.exists() else {"model.safetensors"}
        if not names or names != {p.name for p in path.glob("*.safetensors")}:
            return False
        seen = set()
        for name in names:
            if not re.fullmatch(r"model(?:-\d+-of-\d+)?\.safetensors", name):
                return False
            file = path / name
            with file.open("rb") as f:
                n = int.from_bytes(f.read(8), "little")
                if not 0 < n <= 100_000_000:
                    return False
                header = json.loads(f.read(n))
            header.pop("__metadata__", None)
            seen |= {t["dtype"] for t in header.values()}
            if not header or not seen <= DTYPES[weights]:
                return False
            if 8 + n + max(t["data_offsets"][1] for t in header.values()) != file.stat().st_size:
                return False
        return weights != "fp8" or "F8_E4M3" in seen
    except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError):
        return False


def find_model(root, size):
    name = MODELS[size][0]
    hf = Path(os.getenv("HF_HOME", Path.home() / ".cache/huggingface"))
    hub = Path(os.getenv("HF_HUB_CACHE", os.getenv("HUGGINGFACE_HUB_CACHE", hf / "hub")))
    repo = hub / ("models--Qwen--" + name)
    candidates = [root / name, root / "Qwen" / name, root, Path("/models") / name,
                  Path("/data/models") / name, Path.home() / "models" / name]
    try:
        ref = (repo / "refs/main").read_text().strip()
        if re.fullmatch("[a-f0-9]{40}", ref):
            candidates.append(repo / "snapshots" / ref)
    except OSError:
        pass
    candidates.extend(sorted((repo / "snapshots").glob("*")))
    return next((p.resolve() for p in candidates if valid_model(p, size)), None)


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


class HubRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        parts = urlsplit(newurl)
        host = parts.hostname or ""
        if (parts.scheme != "https" or parts.port not in (None, 443) or parts.username is not None
                or not any(host == domain or host.endswith("." + domain)
                           for domain in ("huggingface.co", "hf.co"))):
            raise RuntimeError("拒绝跳转到未经允许的模型下载地址")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def hub_open(url, offset=0):
    headers = {"Accept-Encoding": "identity", "User-Agent": "h20-bench/1.0"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    try:
        return build_opener(HubRedirect()).open(Request(url, headers=headers), timeout=60)
    except HTTPError as e:
        raise RuntimeError(f"Hugging Face 下载返回 HTTP {e.code}，请核对网络许可或使用本地模型") from e
    except (URLError, TimeoutError) as e:
        raise RuntimeError("无法连接 Hugging Face，请检查网络与证书或使用本地模型") from e


def hub_info(name):
    with hub_open(f"https://huggingface.co/api/models/Qwen/{name}?blobs=true") as response:
        meta = json.load(response)
    files = []
    for item in meta["siblings"]:
        digest = (item.get("lfs") or {}).get("sha256")
        if digest and not re.fullmatch("[0-9a-f]{64}", digest):
            raise RuntimeError("模型元数据的 SHA-256 无效")
        files.append(SimpleNamespace(rfilename=item["rfilename"], size=item["size"],
                                     lfs=SimpleNamespace(sha256=digest) if digest else None))
    return SimpleNamespace(sha=meta["sha"], siblings=files)


def fetch_file(name, revision, dest, file):
    # Only called for allowlisted file names and an immutable revision.
    path = dest / file.rfilename
    if path.is_file() and path.stat().st_size == file.size:
        return path
    tmp = dest / (file.rfilename + ".part")
    offset = tmp.stat().st_size if tmp.exists() and file.lfs else 0
    if offset >= file.size:
        offset = 0
    url = f"https://huggingface.co/Qwen/{name}/resolve/{revision}/{file.rfilename}"
    with hub_open(url, offset) as response:
        if response.status == 200:
            offset = 0  # Server ignored Range. Restart instead of appending twice.
        elif response.status != 206 or response.headers.get("Content-Range") != (
                f"bytes {offset}-{file.size - 1}/{file.size}"):
            raise RuntimeError("分段响应与请求不一致，未追加数据")
        print(f"{file.rfilename}  {offset / 1e6:.1f} / {file.size / 1e6:.1f} MB", flush=True)
        with tmp.open("ab" if offset else "wb") as output:
            while offset < file.size:
                block = response.read(min(4 << 20, file.size - offset))
                if not block:
                    raise RuntimeError("下载提前结束，请重新执行原命令续传")
                output.write(block)
                offset += len(block)
                if offset // (256 << 20) != (offset - len(block)) // (256 << 20):
                    print(f"  {offset / file.size:.1%}", flush=True)
            if response.read(1):
                raise RuntimeError("响应超出预期大小")
    tmp.replace(path)
    return path


def download(root, sizes):
    missing = [s for s in sizes if not find_model(root, s)]
    if not missing:
        print("本地模型已齐，无需下载")
        return
    if any(os.getenv(k, "").upper() in ("1", "ON", "TRUE", "YES")
           for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")):
        raise RuntimeError("环境处于离线模式，请使用 --models 指向本地模型目录")
    try:
        from huggingface_hub import HfApi, hf_hub_download
    except ModuleNotFoundError as e:
        if e.name != "huggingface_hub":
            raise
        api = None
        print("未安装 huggingface_hub，改用 Python 标准库通过 HTTPS 下载，无需安装依赖。")
    else:
        endpoint = "https://huggingface.co"
        api = HfApi(endpoint=endpoint, token=False)
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    if os.geteuid() == 0 and (root.is_symlink() or root.stat().st_uid != 0 or root.stat().st_mode & 0o022):
        raise ValueError("root 下载请用 --models 指定 root 拥有、其他用户不可写的非链接目录")
    for size in missing:
        name = MODELS[size][0]
        target = root / name
        if target.exists() or target.is_symlink():
            raise RuntimeError(f"{target} 已存在但校验未通过，换一个 --models 目录以免覆盖")
        info = (api.model_info("Qwen/" + name, files_metadata=True, token=False)
                if api is not None else hub_info(name))
        if not re.fullmatch("[a-f0-9]{40}", info.sha):
            raise RuntimeError("无法固定模型版本")
        dest = root / f".{name}-{info.sha}.partial"
        if dest.is_symlink() or (dest.exists() and (dest.stat().st_uid != os.geteuid() or dest.stat().st_mode & 0o077)):
            raise RuntimeError("拒绝使用符号链接或非私有暂存目录")
        dest.mkdir(mode=0o700, exist_ok=True)
        if any(p.is_symlink() for p in dest.rglob("*")):
            raise RuntimeError("暂存目录存在链接，换用私有目录")
        files = [f for f in info.siblings if re.fullmatch(
            r"model(?:-\d+-of-\d+)?\.safetensors|model\.safetensors\.index\.json|"
            r"(?:config|generation_config|tokenizer|tokenizer_config|vocab|special_tokens_map)\.json|merges\.txt",
            f.rfilename)]
        need = 0
        for f in files:
            if type(f.size) is not int or f.size <= 0:
                raise RuntimeError("模型元数据中的文件大小无效")
            existing = dest / f.rfilename
            if existing.is_file() and existing.stat().st_size == f.size:
                continue
            partial = dest / (f.rfilename + ".part")
            have = partial.stat().st_size if api is None and f.lfs and partial.exists() else 0
            need += f.size - have if have < f.size else f.size
        print(f"{name} @ {info.sha} 预计还需 {need / 1e9:.2f} GB", flush=True)
        if shutil.disk_usage(root).free < need + (5 << 30):
            raise RuntimeError("磁盘不足，需额外保留 5 GiB")
        for f in files:
            if f.rfilename.endswith(".safetensors") and not f.lfs:
                raise RuntimeError("没有可核对的权重 SHA-256")
            if api is None:
                path = fetch_file(name, info.sha, dest, f)
            else:
                path = Path(hf_hub_download("Qwen/" + name, f.rfilename, revision=info.sha,
                                            local_dir=dest, endpoint=endpoint, token=False))
            if path.stat().st_size != f.size or (f.lfs and sha256(path) != f.lfs.sha256):
                if api is None:
                    path.replace(dest / (f.rfilename + ".invalid"))
                raise RuntimeError("模型文件校验失败 " + f.rfilename)
        if not valid_model(dest, size):
            raise RuntimeError(f"下载内容不符合 {name} 的格式")
        (dest / ".revision").write_text(info.sha)
        dest.rename(target)
        print(f"{name} 已校验并保存到 {target}", flush=True)


def versions():
    info = {"python": platform.python_version(), "os": platform.system(), "sglang_commit": "unknown"}
    for pkg in ("torch", "sglang", "huggingface_hub"):
        try:
            dist = metadata.distribution(pkg)
            info[pkg] = dist.version
            if pkg == "sglang":
                direct = json.loads(dist.read_text("direct_url.json") or "{}")
                commit = direct.get("vcs_info", {}).get("commit_id")
                if not commit and direct.get("dir_info", {}).get("editable"):
                    from urllib.parse import urlparse, unquote
                    src = unquote(urlparse(direct["url"]).path)
                    try:
                        commit = capture(["git", "-C", src, "rev-parse", "HEAD"]).strip()
                    except RuntimeError:
                        pass
                if commit and re.fullmatch("[a-f0-9]{40,64}", commit):
                    info["sglang_commit"] = commit
        except metadata.PackageNotFoundError:
            info[pkg] = None
    return info


def compiler_hint(log):
    for header in ("Python.h", "pyconfig.h"):
        if re.search(r"(?:fatal error:|致命错误：)\s*" + re.escape(header) + r"[:：]", log):
            return f"编译器无法读取 {header}，请检查与解释器匹配的 Python 开发头文件"
    if "cannot find -l:libcuda.so.1" in log:
        return "链接器找不到 libcuda.so.1，请检查驱动库路径"
    return ""


def check_runtime(uid, log_path=None):
    # Importing Triton alone does not initialize its native CUDA helpers.
    code = """
import torch
if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
    raise RuntimeError("CUDA/BF16 unavailable")
from triton.runtime import driver
driver.active.get_current_device()
print(torch.version.cuda, True, True)
"""
    try:
        proc = sp.run([sys.executable, "-c", code], stdout=sp.PIPE, stderr=sp.STDOUT,
                      env={**os.environ, **OFFLINE, "CUDA_VISIBLE_DEVICES": uid},
                      text=True, errors="replace", timeout=180)
    except (OSError, sp.TimeoutExpired) as exc:
        raise RuntimeError("CUDA / BF16 / Triton 检查无法运行或超时") from exc
    if log_path:
        log_path.write_text(proc.stdout)
    if proc.returncode or not proc.stdout.strip().endswith("True True"):
        reason = compiler_hint(proc.stdout) or "请检查 CUDA、BF16、Triton 和编译环境"
        where = f"，详见 {log_path}" if log_path else ""
        raise RuntimeError(f"运行环境检查失败，{reason}{where}")
    return proc.stdout.strip().splitlines()[-1]


def probe(root, sizes=CORE):
    info = versions()
    print(json.dumps(info, ensure_ascii=False))
    try:
        cards = inspect_cards()
    except (OSError, RuntimeError, ValueError, AttributeError) as e:
        print("无法使用 GPU，请检查 NVIDIA 驱动、容器权限与 nvidia-smi。", e)
        cards = []
    for c in cards:
        print(f"CUDA {c['index']} {c['name']} 驱动 {c['driver']} 显存 {c['used']}/{c['total']} MiB "
              f"利用率 {c['util']}% " + ("可用" if c["ready"] else f"跳过（忙碌、MIG 或非 {GPU}）"))
    info["cards"] = [{k: v for k, v in c.items() if k != "uid"} for c in cards]
    ids = [c["uid"] for c in cards if c["ready"]][:8]
    print(f"空闲 {GPU} 共选中 {len(ids)} 张，最多用 8 张")
    paths = {s: find_model(root, s) for s in sizes}
    for s, p in paths.items():
        print(MODELS[s][0], p or "缺失或格式不符")
    if not all(paths.values()):
        print("已有模型请指定 --models，允许联网时可单独运行 python3 bench.py download")
        if os.geteuid() == 0:
            print("当前为 root，若获准使用该身份，下载和实测命令需各加 --allow-root")
    tools = {name: shutil.which(name) for name in TOOLS}
    if os.getenv("MAMF_PATH"):
        mamf = Path(os.environ["MAMF_PATH"])
        tools[TOOLS[2]] = str(mamf.resolve()) if mamf.is_file() else None
    for name, exe in tools.items():
        print(name, exe or "缺失，请在已批准的环境中配置 PATH 或 MAMF_PATH")
    flags = set()
    if info["sglang"] and info["torch"] and ids:
        try:
            info["torch_cuda"] = check_runtime(ids[0])
            help_text = capture(BENCH + ["--help"], timeout=120, gpu=ids[0])
            flags = set(re.findall(r"--[a-z][a-z0-9-]*", help_text))
        except RuntimeError as e:
            print(e)
            return info, ids, paths, tools, set()
    required = {"--model-path", "--batch-size", "--input-len", "--output-len", "--result-filename",
                "--run-name", "--dtype", "--kv-cache-dtype", "--load-format"}
    if not required <= flags or not flags.intersection(("--tp", "--tp-size", "--tensor-parallel-size")):
        flags.clear()
        print("模型测试不可用，请在有空闲卡的 SGLang 1.0 环境核对 python3 -m sglang.benchmark.model_batch --help")
    elif not set(DISABLE) <= flags:
        print("缺少分阶段 Graph 开关，关 Graph 的测点（B5 与 C5 的一点）将跳过")
    if flags:
        print("PyTorch CUDA / 可用 / BF16", info["torch_cuda"])
    return info, ids, paths, tools, flags


def model_cmd(p, path, flags, output):
    tp_flag = next(x for x in ("--tp-size", "--tensor-parallel-size", "--tp") if x in flags)
    cmd = BENCH + ["--model-path", str(path), tp_flag, str(p.tp), "--dtype", "bfloat16",
                   "--kv-cache-dtype", "auto", "--load-format", "safetensors",
                   "--batch-size", str(p.bs), "--input-len", str(p.length),
                   "--output-len", "64", "--run-name", p.name, "--result-filename", str(output)]
    if not p.graph:
        if not set(DISABLE) <= flags:
            raise ValueError("此 SGLang 缺少 Graph 关闭参数")
        cmd += DISABLE
    context = int(read(path / "config.json").get("max_position_embeddings", 0))
    if p.length + 64 > context:
        if p.length != 65536 or context < 32768 or "--json-model-override-args" not in flags:
            raise ValueError("模型上下文长度不足且无法安全扩展")
        cfg = {"max_position_embeddings": 131072,
               "rope_scaling": {"rope_type": "yarn", "factor": 4.0,
                                "original_max_position_embeddings": 32768}}
        cmd += ["--json-model-override-args", json.dumps(cfg)]
    return cmd


def hardware(tools):
    nccl, nv, mamf = (tools[x] for x in TOOLS)
    for n in (2, 4, 8):
        yield f"A1_tp{n}", n, [nccl, "-b", "8K", "-e", "1G", "-f", "2", "-g", str(n), "-d", "bfloat16"]
    yield "A2_nvbandwidth", 1, [nv]
    yield "A2_mamf", 1, [sys.executable, mamf, "--dtype", "bfloat16", "--m", "4096", "8192",
                          "--n", "4096", "8192", "--k", "4096", "8192", "--output-file", "mamf.txt"]


def wait_for_idle(ids):
    # nvidia-smi may still report the previous sample just after a worker exits.
    # Do not change cards, relax the idle criteria or wait on an active process.
    for retry in range(6):
        cards = {c["uid"]: c for c in inspect_cards()}
        pending = []
        for uid in ids:
            card = cards.get(uid)
            if not card:
                raise ValueError(f"选中的 {GPU} 当前不可见，请检查设备分配")
            if card["ready"]:
                continue
            info = f"CUDA {card['index']} 显存 {card['used']} MiB，利用率 {card['util']}%"
            if card["active"]:
                raise ValueError(f"{info}，存在计算进程，已跳过")
            if not card["used"].isdigit() or not card["util"].isdigit():
                raise ValueError(f"{info}，无法确认空闲，已跳过")
            pending.append(info)
        if not pending:
            return
        if retry == 5:
            raise ValueError("复查后仍不可用，已跳过。" + " / ".join(pending))
        if not retry:
            print("等待 GPU 状态刷新，最多复查 5 次。" + " / ".join(pending), flush=True)
        time.sleep(1)


def execute(cmd, folder, ids, timeout):
    if ids:
        wait_for_idle(ids)
    env = {**os.environ, **OFFLINE, "CUDA_VISIBLE_DEVICES": ",".join(ids)}
    save(folder / "command.json", cmd)
    with (folder / "log.txt").open("w") as log:
        proc = sp.Popen(cmd, stdout=log, stderr=sp.STDOUT, env=env, cwd=folder,
                        stdin=sp.DEVNULL, start_new_session=True)
        try:
            rc = proc.wait(timeout)
        except (sp.TimeoutExpired, KeyboardInterrupt) as e:
            for sig in (signal.SIGTERM, signal.SIGKILL):
                try:
                    os.killpg(proc.pid, sig)
                except ProcessLookupError:
                    break
                try:
                    proc.wait(5)
                except sp.TimeoutExpired:
                    continue
            proc.wait()
            if isinstance(e, KeyboardInterrupt):
                raise
            raise RuntimeError("运行超时") from e
    return rc, (folder / "log.txt").read_text(errors="replace")


def result(path, p):
    data = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if len(data) != 1 or not isinstance(data[0], dict):
        raise ValueError("结果缺失或重复")
    r = data[0]
    if (r.get("run_name"), r.get("batch_size"), r.get("input_len"), r.get("output_len")) != (
            p.name, p.bs, p.length, 64):
        raise ValueError("结果参数与计划不符")
    for key in ("prefill_latency", "median_decode_latency"):
        v = r.get(key)
        if type(v) not in (float, int) or not math.isfinite(v) or v <= 0:
            raise ValueError(f"缺失或无效耗时 {key}")
    return r


def graph_limits(log):
    """Largest decode batch and prefill token count SGLang captured, None when not logged."""
    def largest(pattern):
        values = [int(x) for m in re.finditer(pattern, log) for x in re.findall(r"\d+", m.group(1))]
        return max(values) if values else None
    kv = re.findall(r"max_total_num_tokens=(\d+)", log)
    return dict(decode_graph_max_bs=largest(r"(?i)Capture [^\n]*?decode CUDA graph end\. bs=\[([\d,\s]*)\]"),
                prefill_graph_max_tokens=largest(
                    r"(?i)Capture [^\n]*?prefill CUDA graph begin\. backend=\w+, num_tokens=\[([\d,\s]*)\]"),
                max_total_num_tokens=int(kv[-1]) if kv else None)


def attempt(p, model, flags, ids, folder, timeout):
    output = folder / "result.jsonl"
    cmd = model_cmd(p, model, flags, output)
    rc, log = execute(cmd, folder, ids[:p.tp], timeout)
    limits = graph_limits(log)
    if rc or not output.is_file() or not output.stat().st_size:
        if "due to max batch size limit" in log:
            raise MemoryError(f"KV 池不足，model_batch 跳过此点（max_total_num_tokens="
                              f"{limits['max_total_num_tokens']}，需要 {p.bs * (p.length + 64)}）")
        if re.search(r"not enough memory for.*(?:cache|kv)", log, re.I):
            raise MemoryError("显存不足以分配 KV 池")
        if re.search(r"cuda out of memory|OutOfMemoryError|out of memory.*cuda", log, re.I):
            raise MemoryError("CUDA 显存不足（OOM），多为整批 Prefill 激活过大")
        reason = f"SGLang 退出码 {rc}" if rc else "SGLang 正常退出但无结果"
        errors = re.findall(r"(?m)^(?:\[[^\n\]]{1,50}\]:?[ \t]*)*([A-Za-z_][\w.]{0,80}(?:Error|Exception))(?=:|$)", log)
        if errors:
            reason += " (" + errors[-1] + ")"
        hint = compiler_hint(log)
        if hint:
            reason += "，" + hint
        raise RuntimeError(f"{reason}，请查看 {folder / 'log.txt'}")
    traces = [s.strip()[:500] for s in log.splitlines()
              if re.search(r"captur.*(?:batch size|cuda graph)|cuda_graph_max", s, re.I)][:12]
    return result(output, p), dict(limits, graph_log=traces)


def repeat_names():
    """B2 与 B3 的重复点 8B 1 × 2048，差值作为单次测量的噪声参考"""
    return tuple(f"{s}_{GPU}_8B_tp1_on_b1_l2048" for s in ("B2", "B3"))


def summarize(out, state, points):
    groups = {}
    lines = [f"# {GPU} 实测进度", "", "耗时单位为 ms。Graph 上限取自启动日志：Decode 为捕获的最大 batch，"
             "Prefill 为捕获的最大 token 数，“无”表示日志中没有捕获记录。", "",
             "| 计划 | 状态 | 实际 batch | Prefill | Decode 中位步长 | Graph 上限 Decode / Prefill | 说明 / 日志目录 |",
             "|---|---|---:|---:|---:|---|---|"]
    for name, item in state.items():
        r = item.get("row", {})
        times = [f"{r[k]*1000:.5f}" if k in r else "-" for k in ("prefill_latency", "median_decode_latency")]
        graph = " / ".join("-" if not r else str(item.get(k) or "无")
                           for k in ("decode_graph_max_bs", "prefill_graph_max_tokens"))
        lines.append(f"| {name} | {item['status']} | {r.get('batch_size', '-')} | "
                     f"{times[0]} | {times[1]} | {graph} | {item.get('reason','')} {item.get('folder','')} |")
        if r:
            groups.setdefault(points[name].key, []).append(json.dumps(r, allow_nan=False))
    rows = [state.get(name, {}).get("row") for name in repeat_names()]
    if all(rows):
        diff = [abs(rows[0][k] - rows[1][k]) / min(rows[0][k], rows[1][k]) * 100
                for k in ("prefill_latency", "median_decode_latency")]
        lines += ["", f"重复点 8B 1 × 2048（B2 与 B3）：Prefill 相差 {diff[0]:.1f}%，Decode 相差 {diff[1]:.1f}%。"
                  "可作为单次测量的噪声参考。"]
    for group, rows in groups.items():
        (out / (group + ".jsonl")).write_text("\n".join(rows) + "\n")
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    save(out / "state.json", state)


def run(args, out):
    points = {p.name: p for p in selected(args)}
    sizes = sorted({p.size for p in points.values()}, key=list(MODELS).index)
    info, ids, paths, tools, flags = probe(args.models, sizes)
    if not ids:
        raise RuntimeError(f"未找到空闲 {GPU}，未执行任何压测")
    jobs = {key: (n, cmd) for key, n, cmd in hardware(tools) if key[:2] in args.only}
    state = read(out / "state.json") if (out / "state.json").exists() else {}
    # Do not mix devices, model revisions, tool paths or software on resume.
    signature = dict(devices=[hashlib.sha256(u.encode()).hexdigest() for u in ids],
                     drivers=[x["driver"] for x in info["cards"]], sglang=info["sglang"],
                     commit=info["sglang_commit"], torch=info["torch"], cuda=info.get("torch_cuda"),
                     script=sha256(Path(__file__)), tasks=list(jobs) + list(points))
    if (out / "plan.json").exists() and read(out / "plan.json") != signature:
        raise RuntimeError("环境或计划变化，请改用新的 --out 目录")
    save(out / "plan.json", signature)
    save(out / "environment.json", info)
    for i, name in enumerate(signature["tasks"], 1):
        p = points.get(name)
        old = state.get(name, {})
        if old.get("status") in ("完成", "降级"):
            if p:
                model = paths[p.size]
                if not model or old["model"] != fingerprint(model):
                    raise RuntimeError("模型变化，请改用新的 --out 目录")
                actual = dataclasses.replace(p, bs=old["row"]["batch_size"])
                if result(out / old["folder"] / "result.jsonl", actual) != old["row"]:
                    raise RuntimeError("已完成的结果发生变化")
            elif old["command"] != jobs[name][1] or not (out / old["folder"] / "log.txt").is_file():
                raise RuntimeError("微基准路径变化或日志缺失，请改用新的 --out 目录")
            continue
        print(f"[{i}/{len(signature['tasks'])}] {name}", flush=True)
        item = state[name] = {"status": "跳过"}
        try:
            n = p.tp if p else jobs[name][0]
            if n > len(ids):
                raise ValueError(f"需要 {n} 张空闲 {GPU}")
            if p and (not flags or not paths[p.size]):
                raise ValueError("缺少兼容的 SGLang / CUDA 环境或本地模型")
            if not p and None in jobs[name][1]:
                raise ValueError("缺少微基准工具")
            folder = Path(tempfile.mkdtemp(prefix=name + "-", dir=out))
            item["folder"] = folder.name
            if p:
                item["model"] = fingerprint(paths[p.size])
                try:
                    row, logged = attempt(p, paths[p.size], flags, ids, folder, args.timeout)
                except MemoryError as e:
                    if (p.section, p.tp, p.bs) != ("B6", 1, 32):
                        raise
                    item["reason"] = f"batch 32 {e}，改为 16。原日志 {folder.name}"
                    folder = Path(tempfile.mkdtemp(prefix="retry16-", dir=out))
                    item["folder"] = folder.name
                    row, logged = attempt(dataclasses.replace(p, bs=16), paths[p.size], flags,
                                          ids, folder, args.timeout)
                item.update(row=row, **logged, status="完成" if row["batch_size"] == p.bs else "降级")
                captured = [logged["decode_graph_max_bs"], logged["prefill_graph_max_tokens"]]
                if not p.graph and any(captured):
                    item["reason"] = (item.get("reason", "") + " 日志显示仍捕获了 Graph，请核对").strip()
            else:
                cmd = jobs[name][1]
                cards = ids if name == "A2_nvbandwidth" else ids[:n]
                rc, log = execute(cmd, folder, cards, args.timeout)
                if rc or not log.strip():
                    raise RuntimeError(f"微基准退出码 {rc} 或无输出")
                if name.startswith("A1") and not re.search(r"^\s*1073741824\s+\d+\s+bfloat16\b", log, re.M):
                    raise RuntimeError("没有找到 1 GiB BF16 的 NCCL 结果")
                item.update(status="完成", command=cmd)
        except ValueError as e:
            item["reason"] = str(e)
        except (OSError, RuntimeError, MemoryError, AttributeError) as e:
            item.update(status="失败", reason=str(e))
        print(item["status"], item.get("reason", ""), flush=True)
        summarize(out, state, points)
    summarize(out, state, points)
    print("本地报告", out / "report.md")
    return 0 if all(x["status"] == "完成" for x in state.values()) else 2


def fingerprint(model):
    parts = [(p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in sorted(model.glob("*.safetensors"))]
    return hashlib.sha256(repr((str(model), sha256(model / "config.json"), parts)).encode()).hexdigest()


def logged_graph_limits(state, points):
    """One decode and one prefill threshold that classify every logged point correctly."""
    decode, prefill = [], set()
    for p in points:
        item = state.get(p.name, {})
        if "row" not in item:
            continue
        if "decode_graph_max_bs" not in item:
            raise ValueError("结果来自旧版脚本，没有记录 Graph 上限。请按日志手动指定 --decode-max 和 --prefill-max")
        d, n = item["decode_graph_max_bs"], item["prefill_graph_max_tokens"]
        if not p.graph:
            if d or n:
                raise ValueError(f"{p.name} 关闭了 Graph，但日志显示仍有捕获，请核对")
            continue
        if not d or d < item["row"]["batch_size"]:
            raise ValueError(f"{p.name} 的 Decode batch 不在已捕获的 Graph 内，请核对日志或手动指定 --decode-max")
        decode.append(d)
        prefill.add(n)
    if not decode:
        raise ValueError("没有开 Graph 的测点，无法从日志确定上限")
    if len(prefill) != 1 or None in prefill:
        raise ValueError(f"各点 Prefill Graph 上限不一致或缺失 {sorted(prefill, key=str)}，请核对日志后手动指定 --prefill-max")
    return max(decode), prefill.pop()


def analyze(args, out):
    if not args.fit_script or not args.fit_script.is_file():
        raise ValueError("请用 --fit-script 指定可信的 calibration/fit_step_model.py")
    tool = [sys.executable, str(args.fit_script.resolve())]
    state = read(out / "state.json")
    samples = Path(tempfile.mkdtemp(prefix="analysis-", dir=out))
    print("分析目录", samples)
    can_disable = "--no-cuda-graph" in capture(tool + ["from-model-batch", "--help"])
    curves = "curves" in capture(tool + ["--help"])
    mapping, converted_special = {}, []
    points = plan(args.extra, {name.split("_")[0] for name in state} & set(OPTIONAL))
    # MoE / FP8 需要新版仿真器内核（量化与按被选中专家计权重），旧的 curves 公式不适用
    special = {p.key for p in points if p.section in ("B9", "B10")}
    if set(state) - {p.name for p in points} - {k for k, _, _ in hardware(dict.fromkeys(TOOLS))}:
        raise ValueError("实测包含额外测点，请给 analyze 加 --extra 或检查计划")
    for key, group in dict((p.key, p.group) for p in points).items():
        raw = out / (key + ".jsonl")
        if not raw.is_file():
            continue
        expected = [item["row"] for name, item in state.items() if "row" in item
                    and any(p.key == key and p.name == name for p in points)]
        actual = [json.loads(x) for x in raw.read_text().splitlines() if x.strip()]
        if not expected or expected != actual:
            raise ValueError(f"汇总内容与逐点记录不一致 {key}")
        off = key.endswith("_off")
        if off and not can_disable:
            print("转换器不支持 --no-cuda-graph，保留原始文件", key)
            continue
        converted = samples / raw.name
        cmd = tool + ["from-model-batch", str(raw), "-o", str(converted)]
        if off:
            cmd.append("--no-cuda-graph")
        capture(cmd, args.timeout)
        if not converted.is_file() or not converted.stat().st_size:
            raise RuntimeError("未生成样本文件")
        if sum(bool(x.strip()) for x in converted.read_text().splitlines()) != 2 * len(actual):
            raise ValueError(f"样本数异常 {key}，应每点各有一次 Prefill 和 Decode")
        if key in special:
            converted_special.append(converted)
            continue
        mapping.setdefault(group, []).append(str(converted))
    if converted_special:
        print("B9 / B10 的样本已转换，用新版仿真器内核分析（不进入 curves）：",
              *map(str, converted_special), sep="\n  ")
    if not mapping:
        if converted_special:
            return 0
        raise RuntimeError("没有可转换的样本，请检查实测结果和转换器")
    if not curves or not can_disable:
        print("校准工具缺少 curves 或 Graph 区分能力，未进行联合复检。请更换兼容版本")
        return 2
    if any(p.section == "C5" for p in points):
        print("C5 的 5 次运行用 calibrate5.py 拟合，见 README")
    if any(state.get(p.name, {}).get("status") not in ("完成", "降级") or
           not (out / (p.key + ".jsonl")).exists() for p in points if p.key not in special):
        print("测点未齐，保留转换结果，未进行联合复检")
        return 2
    if not args.configs:
        print("需要 --configs 指定导出的仿真器配置")
        return 2
    if not args.decode_max or not args.prefill_max:
        decode_max, prefill_max = logged_graph_limits(state, [p for p in points if p.key not in special])
        args.decode_max = args.decode_max or decode_max
        args.prefill_max = args.prefill_max or prefill_max
        print(f"Graph 上限取自日志：Decode batch {args.decode_max}，Prefill token {args.prefill_max}")
    cmd = tool + ["curves"]
    for group, paths in mapping.items():
        cfg = args.configs.resolve() / (group + ".json")
        if not cfg.is_file():
            raise ValueError(f"缺少导出配置 {cfg}")
        cmd.extend(["--group", str(cfg), *paths])
    report = samples / f"curves-{GPU.lower()}"
    cmd += ["--graph-decode-max-bs", str(args.decode_max), "--graph-prefill-max-tokens",
            str(args.prefill_max), "--out", str(report)]
    save(samples / "curves-command.json", cmd)
    text = capture(cmd, args.timeout)
    (samples / "curves.log").write_text(text)
    if not (report / "curves_report.md").is_file():
        raise RuntimeError("工具未生成 curves_report.md")
    print(report / "curves_report.md")
    return 0


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("请输入正整数")
    return n


def gpu_label(value):
    if not re.fullmatch(r"[A-Za-z0-9]{2,16}", value):
        raise argparse.ArgumentTypeError("GPU 型号只能含字母和数字，例如 H20、B300、H100")
    return value


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", nargs="?", default="check",
                        choices=["check", "plan", "download", "run", "analyze"])
    parser.add_argument("--allow-root", action="store_true",
                        help="仅在已获准的受控环境中，允许当前 root 用户执行本次操作，不会提权")
    parser.add_argument("--gpu", type=gpu_label, default="H20",
                        help="选卡用的 GPU 型号，按 nvidia-smi 名称中的独立词匹配，也用于测点命名；默认 H20")
    parser.add_argument("--models", type=Path, default=Path(os.getenv("H20_MODELS", "models")), help="模型父目录")
    parser.add_argument("--sizes", choices=MODELS, nargs="+", default=CORE,
                        help="只下载这些型号；默认 B1–B8 用的四款，B9 另需 30B-A3B，B10 另需 8B-FP8、32B-FP8")
    parser.add_argument("--out", type=Path, default=Path("results"), help="本地结果目录，可续跑")
    sections = ["A1", "A2"] + [f"B{i}" for i in range(1, 8)]
    parser.add_argument("--only", nargs="+", choices=sections + list(OPTIONAL), default=sections,
                        help="实测分组；B8 长上下文、B9 MoE、B10 FP8、C5 新卡 5 次运行须显式指定")
    parser.add_argument("--extra", action="store_true", help="增加 B1 batch 16 和 B6 batch 128")
    parser.add_argument("--timeout", type=positive, default=1800, help="每项超时秒数")
    parser.add_argument("--fit-script", type=Path, help="外部校准脚本")
    parser.add_argument("--configs", type=Path, help="导出的配置 JSON 目录")
    parser.add_argument("--decode-max", type=positive)
    parser.add_argument("--prefill-max", type=positive)
    args = parser.parse_args()
    global GPU
    GPU = args.gpu
    if args.action == "plan":
        for key, n, _ in hardware(dict.fromkeys(TOOLS)):
            if key[:2] in args.only:
                print(key, f"至少 {n} 卡")
        points = selected(args)
        print(*(p.name for p in points), sep="\n")
        print(f"模型测点共 {len(points)} 个")
        return 0
    if args.action == "check":
        sizes = sorted({p.size for p in selected(args)}, key=list(MODELS).index)
        _, ids, paths, tools, flags = probe(args.models, sizes)
        jobs = [(key, n) for key, n, _ in hardware(dict.fromkeys(TOOLS)) if key[:2] in args.only]
        need = max([p.tp for p in selected(args)] + [8 if jobs else 0])
        ok = (len(ids) >= need and all(paths.values()) and (all(tools.values()) or not jobs)
              and set(DISABLE) <= flags)
        print("基础条件齐全" if ok else "部分条件缺失，run 只执行满足条件的项目")
        return 0 if ok else 2
    if os.geteuid() == 0:
        if not args.allow_root:
            raise ValueError("当前用户是 root。建议使用普通用户。若已获准在受控环境以 root 运行，"
                             "请在本次命令末尾加 --allow-root")
        print("注意：当前以 root 身份运行，请仅使用可信的程序、模型与私有工作目录。", file=sys.stderr)
    if args.action == "download":
        download(args.models, args.sizes)
        return 0
    out = args.out.resolve()
    if args.action == "run" and not out.exists():
        out.mkdir(mode=0o700, parents=True)
    if not out.is_dir() or out.stat().st_uid != os.geteuid() or out.stat().st_mode & 0o077:
        raise ValueError("请指定本人专用的私有目录，或使用新的 --out 路径")
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action == "analyze":
            return analyze(args, out)
        if not (out / "plan.json").exists() and any(p.name != ".lock" for p in out.iterdir()):
            raise ValueError("目录已有其他文件，请选择新的 --out")
        return run(args, out)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit("已停止。使用同一命令续跑")
    except ImportError as e:
        sys.exit(f"缺少依赖，请使用已获批准的 Python 环境。{e}")
    except Exception as e:
        sys.exit(f"未完成 ({type(e).__name__}) {e}")
