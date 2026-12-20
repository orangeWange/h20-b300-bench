#!/usr/bin/env python3
"""H20 环境排查。运行 python3 -I -B -S env_check.py。

仅检查常见本地路径和软件包元数据。不会联网、安装、修改配置、执行其他
Python 环境或访问容器服务。输出可能包含本地路径，请先脱敏再分享。
可在命令后附加已获授权查看的环境目录、Conda 根目录或模型父目录。
"""
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import sys


def settings(name):
    value = os.environ.get(name)
    return [Path(value).expanduser()] if value else []


def unique(paths):
    return list(dict.fromkeys(p.absolute() for p in paths if p.is_dir()))


def roots(extra):
    home = Path.home()
    common = [Path.cwd(), Path(sys.executable).absolute().parent.parent,
              Path(sys.prefix), Path("/opt"), Path("/usr"), Path("/usr/local"),
              Path("/workspace"), Path("/venv"), home]
    conda = [p / n for p in (home, Path("/opt"), Path("/usr/local"), Path("/"))
             for n in ("conda", "miniconda3", "anaconda3", "miniforge3", "mambaforge")]
    exe = shutil.which("conda")
    if exe:
        conda.append(Path(exe).parent.parent)
    base = unique(extra + settings("VIRTUAL_ENV") + settings("CONDA_PREFIX") + common + conda)
    prefixes = list(base)
    env_dirs = [home / ".conda/envs", home / ".virtualenvs", home / ".local/share/uv/tools",
                Path("/opt/venvs"), Path("/opt/envs")]
    for root in base:
        prefixes.extend(root / name for name in (".venv", "venv", "sglang", "sglang-env", "h20-env"))
        env_dirs.append(root / "envs")
    for folder in unique(env_dirs):
        prefixes.extend(sorted(folder.glob("*"))[:128])
    return unique(prefixes)


def packages(prefix):
    """Static hints only. Never import modules from a discovered directory."""
    sites = [lib for parent in ("lib", "lib64") for kind in ("site-packages", "dist-packages")
             for lib in (prefix / parent).glob("python3*/" + kind)]
    found = {}
    for site in sites:
        for pkg in ("sglang", "torch", "huggingface_hub"):
            for d in site.glob(pkg + "-*.dist-info"):
                version = d.name[len(pkg)+1:-len(".dist-info")]
                if re.fullmatch(r"[A-Za-z0-9.+_-]+", version):
                    found[pkg] = version
            if (site / pkg / "__init__.py").is_file():
                found.setdefault(pkg, "版本未知")
    return found


def runtime(prefix):
    return next((p for p in (prefix / "bin/python3", prefix / "bin/python")
                 if p.is_file() and os.access(p, os.X_OK)), None)


def models(extra):
    home = Path.home()
    folders = extra + settings("H20_MODELS") + [
        Path("models"), home / "models", Path("/models"), Path("/data/models"),
        Path("/workspace/models"), Path("/mnt/models"), Path("/opt/models"), Path("/data")]
    hubs = settings("HF_HUB_CACHE") + settings("HUGGINGFACE_HUB_CACHE") + [
        p / "hub" for p in settings("HF_HOME") + [home / ".cache/huggingface"]]
    for size in ("0.6B", "8B", "14B", "32B"):
        name = "Qwen3-" + size
        candidates = [d / name for base in unique(folders) for d in (base, base / "Qwen")]
        candidates.extend(d for d in extra if d.name == name)
        for hub in unique(hubs):
            candidates.extend((hub / ("models--Qwen--" + name) / "snapshots").glob("*"))
        for p in unique(candidates):
            if (p / "config.json").is_file() and any(p.glob("*.safetensors")):
                yield name, p
                break


def tools(prefixes, extra):
    targets = {"all_reduce_perf": ["nccl-tests/build", "nccl-tests/bin"],
               "nvbandwidth": ["nvbandwidth", "nvbandwidth/build"],
               "mamf-finder.py": ["ml-engineering/compute/accelerator/benchmarks", "benchmarks"]}
    base = unique(extra + [Path.cwd(), Path.home(), Path("/opt"), Path("/workspace"),
                           Path("/usr/local"), Path("/usr/local/cuda"), Path("/usr/local/src")])
    for name, folders in targets.items():
        exe = shutil.which(name)
        options = [Path(exe)] if exe else []
        if name == "mamf-finder.py":
            options += settings("MAMF_PATH")
        options += [p / "bin" / name for p in prefixes]
        options += [p / sub / name for p in base for sub in ["", "build"] + folders]
        yield name, next((x.absolute() for x in options if x.is_file()), None)


def main():
    extra = [Path(arg).expanduser() for arg in sys.argv[1:]]
    print("只读检查。输出中可能有本地路径，分享前请脱敏。")
    try:
        libc = os.confstr("CS_GNU_LIBC_VERSION") or "未知"
    except (ValueError, OSError, AttributeError):
        libc = "未知"
    print(platform.system(), platform.machine(), libc, "Python", platform.python_version())
    print("当前解释器", sys.executable)
    print("容器标记", "存在" if any(Path(p).exists() for p in ("/.dockerenv", "/run/.containerenv"))
          else "未发现，无法据此排除容器")
    print("可用命令", " ".join(cmd for cmd in ("conda", "mamba", "micromamba", "uv", "pip3", "docker",
          "podman", "apptainer", "singularity", "nvcc") if shutil.which(cmd)) or "未发现常见环境工具")
    for label, dest in [("模型目录", (settings("H20_MODELS") or [Path("models")])[0]),
                        ("当前目录", Path.cwd()), ("临时目录", Path("/tmp"))]:
        if not dest.is_dir() and label == "模型目录":
            dest = dest.absolute().parent
        try:
            print(label, "所在分区可用 %.1f GB" % (shutil.disk_usage(dest).free / 1e9))
        except OSError:
            print(label, "无法获取可用空间")

    prefixes = roots(extra)
    suitable = []
    for p in prefixes:
        exe = runtime(p)
        if not exe:
            continue
        info = packages(p)
        if info:
            print("环境候选", exe, " ".join(k + "=" + v for k, v in info.items()))
        if "sglang" in info and "torch" in info:
            suitable.append(exe)
    for name, path in tools(prefixes, extra):
        print(name, path or "常见路径未找到")
    matches = list(models(extra))
    for name, path in matches:
        print("模型候选（未校验）", name, path)
    if not matches:
        print("常见路径未发现 Qwen3 权重。")
    if suitable:
        print("找到同时含 PyTorch 和 SGLang 的候选。只在确认来源可信后，手动执行对应检查。")
        for exe in suitable:
            print(shlex.join([str(exe), "bench.py", "check"]))
    else:
        print("常见路径未发现同时含 PyTorch 和 SGLang 的环境。请先确认可用的批准环境或镜像。")
        match = re.fullmatch(r"glibc (\d+)\.(\d+)", libc)
        if match and tuple(map(int, match.groups())) < (2, 34):
            print("当前 glibc 低于 SGLang 1.0.1 官方 Linux wheel 要求的 2.34，请优先使用兼容镜像。")
    print("本次未启动压测。使用 bench.py check 验证 CUDA、BF16 和实际接口。")


if __name__ == "__main__":
    main()
