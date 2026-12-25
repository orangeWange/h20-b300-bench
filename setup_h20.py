#!/usr/bin/env python3
"""Linux x86_64 / CPython 3.11 / glibc 2.38. Run with python3 -I -B -S.

install creates a private venv on the data disk and checks CUDA and SGLang.
download and run are separate explicit operations. No Docker or system installs.
"""
import argparse
import contextlib
import fcntl
import hashlib
import os
from pathlib import Path
import platform
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import urllib.request

BENCH_SHA = "ae3f91f94b44a7234358378915a559dcdf135ec91f0ea46c384dda91584ebf20"
PREVIOUS_BENCH_SHA = "9979b6d34656d92791a447f59efb3322b91d0421806d79dc15b8300931da11a1"
BENCH_URL = ("https://raw.githubusercontent.com/orangeWange/h20-b300-bench/"
             "f7d91824c670eebb2857fb48888f4ae91d6b4f01/bench.py")
PIP = "pip==25.3 --hash=sha256:9655943313a94722b7774661c21049070f6bbb0a1516bf02f7c8d5d9201514cd\n"
MARKER = "h20-private-venv-1\n"
SYSTEM_INCLUDE = Path("/usr/include/python3.11")


def target():
    if (platform.system(), platform.machine(), sys.implementation.name, sys.version_info[:2]) != (
            "Linux", "x86_64", "cpython", (3, 11)):
        raise RuntimeError("此安装清单仅适用于 Linux x86_64 和 CPython 3.11")
    libc = os.confstr("CS_GNU_LIBC_VERSION") or ""
    if not libc.startswith("glibc ") or tuple(map(int, libc.split()[1].split("."))) < (2, 38):
        raise RuntimeError("此依赖清单按 glibc 2.38 解析，当前版本不匹配")
    if sys.version_info[:3] < (3, 11, 6):
        raise RuntimeError("需要 Python 3.11.6 或更高的 3.11 补丁版本")


def validate_disk(disk):
    if not disk.is_absolute() or disk != disk.resolve(strict=True) or not disk.is_mount():
        raise RuntimeError(f"{disk} 必须是实际挂载点，禁止回落到根分区")
    st = disk.stat()
    if st.st_dev == Path("/").stat().st_dev:
        raise RuntimeError("拒绝使用系统盘")
    if st.st_uid not in (0, os.geteuid()) or (st.st_mode & 0o022 and not st.st_mode & stat.S_ISVTX):
        raise RuntimeError("挂载点所有者或共享目录保护不符合要求")
    if os.statvfs(disk).f_flag & (os.ST_NOEXEC | os.ST_RDONLY):
        raise RuntimeError("目标盘只读或禁止执行")
    if ":" in str(disk) or any(c.isspace() for c in str(disk)):
        raise RuntimeError("数据盘路径不应包含冒号或空白")


def private_folder(path, create=False):
    if create:
        path.mkdir(mode=0o700, exist_ok=True)
    st = path.lstat()
    if (not stat.S_ISDIR(st.st_mode) or st.st_uid != os.geteuid()
            or st.st_mode & 0o077 or st.st_dev != path.parent.stat().st_dev):
        raise RuntimeError(f"拒绝使用链接、异主、其他挂载或非私有目录 {path}")


def workspace(disk, create):
    root = disk / f"h20-bench-{os.geteuid()}"
    marker = root / ".h20-workspace"
    if create:
        try:
            root.mkdir(mode=0o700)
        except FileExistsError:
            pass
        else:
            with marker.open("x") as f:
                f.write(MARKER)
    private_folder(root)
    if marker.is_symlink() or not marker.is_file() or marker.read_text() != MARKER:
        raise RuntimeError("已有目录不是本工具创建，未覆盖任何文件")
    return root


def environment(root):
    env = os.environ.copy()
    for key in ("PYTHONHOME", "PYTHONPATH", "PYTHONUSERBASE", "PIP_USER", "PIP_TARGET",
                "PIP_PREFIX", "PIP_ROOT", "PIP_PYTHON", "PIP_REQUIREMENT", "PIP_CONSTRAINT",
                "PIP_BUILD_CONSTRAINT", "PIP_NO_DEPS", "PIP_LOG", "VIRTUAL_ENV"):
        env.pop(key, None)
    locations = {
        "HOME": "home", "TMPDIR": "tmp", "TEMP": "tmp", "TMP": "tmp",
        "PIP_CACHE_DIR": "cache/pip", "XDG_CACHE_HOME": "cache", "XDG_CONFIG_HOME": "home/config",
        "XDG_DATA_HOME": "home/data", "XDG_STATE_HOME": "home/state",
        "HF_HOME": "cache/hf", "HF_HUB_CACHE": "cache/hf/hub",
        "HUGGINGFACE_HUB_CACHE": "cache/hf/hub", "HF_XET_CACHE": "cache/hf/xet",
        "TORCH_HOME": "cache/torch", "TORCH_EXTENSIONS_DIR": "cache/extensions",
        "TORCHINDUCTOR_CACHE_DIR": "cache/inductor", "TRITON_CACHE_DIR": "cache/triton",
        "CUDA_CACHE_PATH": "cache/cuda", "FLASHINFER_WORKSPACE_BASE": "cache/flashinfer",
        "NUMBA_CACHE_DIR": "cache/numba", "H20_MODELS": "models",
    }
    for sub in ("home", "tmp", "cache", "models", "wheels"):
        private_folder(root / sub, True)
    for key, sub in locations.items():
        env[key] = str(root / sub)
    env.update(PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1", PIP_DISABLE_PIP_VERSION_CHECK="1",
               PIP_NO_INPUT="1", HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1")
    return env


def checked_bench(root):
    dest = root / "bench.py"
    for src in (dest, Path(__file__).resolve().with_name("bench.py")):
        if src.is_symlink() or not src.is_file() or src.stat().st_size > 200000:
            continue
        data = src.read_bytes()
        if hashlib.sha256(data).hexdigest() == BENCH_SHA:
            return data
    return None


def prepare_bench(root):
    data = checked_bench(root)
    if data is None:
        print("未找到匹配版本的 bench.py，从 GitHub 下载并核对已固定的 SHA-256", flush=True)
        with urllib.request.urlopen(BENCH_URL, timeout=60) as response:
            data = response.read(200001)
    if hashlib.sha256(data).hexdigest() != BENCH_SHA:
        raise RuntimeError("bench.py 校验失败，拒绝运行")
    temp = root / ".bench.new"
    temp.write_bytes(data)
    temp.replace(root / "bench.py")


def update_bench(root):
    path = root / "bench.py"
    if path.is_symlink() or not path.is_file():
        raise RuntimeError("原脚本不存在或为链接，已停止")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest == BENCH_SHA:
        print("实测脚本已经是本版本")
        return
    if digest != PREVIOUS_BENCH_SHA:
        raise RuntimeError("原脚本不是已知版本，为避免覆盖本地修改，已停止")
    prepare_bench(root)
    print("已更新数据盘 bench.py，未修改依赖、模型或旧报告。请用新的 --out 目录实测。")


def call(cmd, root, env, **kwargs):
    return subprocess.run([str(s) for s in cmd], cwd=root, env=env, check=True, **kwargs)


def header_search_path(inc, env):
    for name in ("Python.h", "pyconfig.h"):
        if (inc / name).is_symlink() or not (inc / name).is_file():
            raise RuntimeError(f"私有头文件不完整，缺少 {name}")
    paths = [str(inc)]
    # Some RPM distributions put the selector in python3-devel and the
    # architecture-specific configuration in the installed python3-libs.
    selector = (inc / "pyconfig.h").read_bytes()
    if re.search(rb'(?m)^[ \t]*#[ \t]*include[ \t]*["<]pyconfig-64\.h[">]', selector):
        filename = "pyconfig-64.h"
        local = inc / filename
        if local.is_symlink() or (local.exists() and not local.is_file()):
            raise RuntimeError(f"私有 {filename} 不是普通文件")
        if not local.is_file():
            system = SYSTEM_INCLUDE / filename
            if not system.is_file() or system.resolve() != system:
                raise RuntimeError(f"缺少可信的 {system}，请核对已安装的 python3-libs")
            for item in (SYSTEM_INCLUDE, system):
                info = item.stat()
                if info.st_uid not in (0, os.geteuid()) or info.st_mode & 0o022:
                    raise RuntimeError(f"{system} 或所在目录不是可信路径")
            paths.append(str(SYSTEM_INCLUDE))
            print("复用系统 Python 架构配置", system, flush=True)
    if env.get("CPATH"):
        paths.extend(env["CPATH"].split(os.pathsep))
    return os.pathsep.join(dict.fromkeys(paths))


def use_headers(root, env):
    inc = root / "python-headers"
    if not inc.exists() and not inc.is_symlink():
        return
    private_folder(inc)
    env["CPATH"] = header_search_path(inc, env)
    print("私有 Python 头文件", inc, flush=True)


def verify_package(base, package, verification):
    original, candidate = base.split("|"), package.split("|")
    if (len(original) != 4 or len(candidate) != 4 or
            candidate[0] not in ("python3-devel", "python3.11-devel") or
            candidate[1:3] != original[1:3]):
        raise RuntimeError("开发包名称、版本、架构或源 RPM 不匹配")
    key = re.search(r"Key ID ([a-f0-9]{16})$", original[3], re.I)
    signer = re.search(r"Key ID ([a-f0-9]{16})$", candidate[3], re.I)
    signatures = re.findall(r"Signature, key ID ([a-f0-9]{8,16}): OK\s*$", verification, re.I | re.M)
    if (not key or not signer or key[1].lower() != signer[1].lower() or
            not any(key[1].lower().endswith(k.lower()) for k in signatures) or
            not re.search(r"Payload SHA(?:256|384|512) digest: OK\s*$", verification, re.I | re.M)):
        raise RuntimeError("RPM 缺少有效签名、载荷校验或与系统 Python 相同的签名密钥")


def header_target(base, release):
    """Choose one explicit RPM build while retaining the CPython and distro versions."""
    if release is None:
        return base
    name, build, source, key = base.split("|")
    version, old = build.removesuffix(".x86_64").split("-", 1)
    pattern = r"([0-9]{1,9})\.([a-zA-Z][a-zA-Z0-9]*)(?:\.[0-9]{1,9})*"
    current = re.fullmatch(pattern, old)
    candidate = re.fullmatch(pattern, release)
    if (not current or not candidate or current[2] != candidate[2] or
            not source.endswith(f"-{version}-{old}.src.rpm")):
        raise RuntimeError("只接受同一发行版、同一 Python 版本的开发包构建号")
    def order(value):
        first, distro, *suffix = value.split(".")
        return tuple(map(int, [first, *suffix]))
    if order(release) <= order(old):
        raise RuntimeError("指定的构建号须高于本机构建号，精确匹配请省略 --header-release")
    src = source.removesuffix(old + ".src.rpm") + release + ".src.rpm"
    return "|".join([name, f"{version}-{release}.x86_64", src, key])


PROBE_C = r"""
#include <Python.h>
#if PY_VERSION_HEX != EXPECTED_VERSION
#error Python_version_mismatch
#endif
static PyObject *sizes(PyObject *self, PyObject *unused) {
    return Py_BuildValue("(nnnnn)", (Py_ssize_t)sizeof(void *), (Py_ssize_t)sizeof(PyObject),
                         (Py_ssize_t)sizeof(PyListObject), (Py_ssize_t)sizeof(PyDictObject),
                         (Py_ssize_t)sizeof(PyFloatObject));
}
static PyMethodDef methods[] = {
    {"sizes", sizes, METH_NOARGS, NULL},
    {NULL, NULL, 0, NULL}
};
static struct PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "_header_probe", NULL, -1, methods
};
PyMODINIT_FUNC PyInit__header_probe(void) { return PyModule_Create(&module); }
"""

PROBE_PY = r"""
import importlib.util, struct, sys
spec = importlib.util.spec_from_file_location("_header_probe", sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
expected = (struct.calcsize("P"), *(t.__basicsize__ for t in (object, list, dict, float)))
if module.sizes() != expected or sys.hexversion != int(sys.argv[2]):
    sys.exit("当前虚拟环境与开发头文件的版本或对象大小不一致")
"""


def probe_headers(root, work, inc, env):
    env = {**env, "CPATH": header_search_path(inc, env)}
    py = activate(root, env.copy())
    extension = work / "_header_probe.so"
    call(["gcc", "-shared", "-fPIC", "-I", inc, "-DEXPECTED_VERSION=" + hex(sys.hexversion),
          "-x", "c", "-", "-o", extension], work, env, input=PROBE_C, text=True, timeout=60)
    call([py, "-I", "-B", "-c", PROBE_PY, extension, sys.hexversion], work, env, timeout=60)
    print("已用现有虚拟环境加载测试扩展，版本和基础对象大小检查通过。")


def prepare_headers(root, env, release=None):
    dest = root / "python-headers"
    if dest.exists() or dest.is_symlink():
        use_headers(root, env)
        marker = dest / ".rpm-release"
        if release is not None and (not marker.is_file() or marker.read_text() != release):
            raise RuntimeError("现有头文件与指定构建号不符，未覆盖")
        return
    # Use the system Python RPM database and existing trust store only.
    env = {**env, "LC_ALL": "C", "PATH": "/usr/bin:/bin:/usr/sbin:/sbin"}
    fmt = "%{NAME}|%{VERSION}-%{RELEASE}.%{ARCH}|%{SOURCERPM}|%{RSAHEADER:pgpsig}"
    def output(*cmd):
        return call(cmd, root, env, stdout=subprocess.PIPE, text=True, timeout=60).stdout.strip()
    base = output("rpm", "-qf", "--qf", fmt, str(Path(sys.executable).resolve()))
    parts = base.split("|")
    if (len(parts) != 4 or parts[0] not in ("python3", "python3.11") or
            not parts[1].startswith(platform.python_version() + "-") or
            not re.fullmatch(r"[0-9.]+-[A-Za-z0-9_.+~]+\.x86_64", parts[1])):
        raise RuntimeError("当前解释器不是支持的系统 Python RPM")
    expected = header_target(base, release)
    build = expected.split("|")[1]
    if release is not None:
        print("本机 Python", parts[1], "仅试用指定开发头文件", build, flush=True)
    with tempfile.TemporaryDirectory(dir=root / "tmp") as tmp:
        work = Path(tmp)
        dnf = ["dnf", "--assumeno", "--setopt=install_weak_deps=False"]
        for name in ("cachedir", "persistdir", "logdir"):
            (work / name).mkdir(mode=0o700)
            dnf.append(f"--setopt={name}={work / name}")
        for name in ("python3-devel", "python3.11-devel"):
            spec = name + "-" + build
            print("从已启用的系统源下载", spec, flush=True)
            try:
                call(dnf + ["download", "--destdir", work, spec], work, env, timeout=600)
            except subprocess.CalledProcessError:
                if list(work.glob("*.rpm")):
                    raise
                continue
            if list(work.glob("*.rpm")):
                break
        packages = list(work.glob("*.rpm"))
        if len(packages) != 1 or packages[0].is_symlink() or not packages[0].is_file():
            raise RuntimeError("未取得唯一匹配的开发包，请核对已批准源中的可用构建号")
        rpm = packages[0]
        verification = output("rpmkeys", "--checksig", "--verbose", rpm)
        verify_package(expected, output("rpm", "-qp", "--qf", fmt, rpm), verification)
        print("开发包版本、源包、签名和载荷校验通过，仅提取头文件", flush=True)
        with (work / "payload.cpio").open("x+b") as archive:
            call(["rpm2cpio", rpm], work, env, stdout=archive, timeout=60)
            archive.seek(0)
            call(["cpio", "-id", "--no-absolute-filenames", "--no-preserve-owner",
                  "./usr/include/python3.11/*", "usr/include/python3.11/*"],
                 work, env, stdin=archive, timeout=60)
        inc = work / "usr/include/python3.11"
        if not inc.is_dir() or inc.resolve() != inc or any(p.is_symlink() for p in inc.rglob("*")):
            raise RuntimeError("开发包中的头文件目录缺失或含链接，停止使用")
        inc.chmod(0o700)
        if not all((inc / f).is_file() for f in ("Python.h", "pyconfig.h")):
            raise RuntimeError("开发包缺少必需的 Python.h 或 pyconfig.h")
        probe_headers(root, work, inc, env)
        (inc / ".rpm-release").write_text(build.removesuffix(".x86_64").split("-", 1)[1])
        inc.rename(dest)
    print("私有头文件已准备好，未安装系统软件包。请执行 check。")


def activate(root, env):
    venv = root / "venv"
    private_folder(venv)
    py = venv / "bin/python3"
    if not py.is_file() or py.resolve().parent != venv / "bin":
        raise RuntimeError("虚拟环境解释器不完整，请重试 install")
    env["VIRTUAL_ENV"] = str(venv)
    env["PATH"] = str(venv / "bin") + os.pathsep + env.get("PATH", os.defpath)
    call([py, "-I", "-B", "-c",
          "import os,sys;sys.exit(not (sys.prefix != sys.base_prefix and "
          "sys.prefix == os.environ['VIRTUAL_ENV'] and not sys.flags.no_site))"], root, env)
    return py


def configure_cuda(root, env):
    """Expose CUDA 13 pip wheels to DeepGEMM and JIT subprocesses for this run."""
    candidates = [Path(env[k]) for k in ("CUDA_HOME", "CUDA_PATH") if env.get(k)]
    for lib in ("lib", "lib64"):
        candidates.append(root / "venv" / lib / "python3.11/site-packages/nvidia/cu13")
    system_nvcc = shutil.which("nvcc", path=env.get("PATH", os.defpath))
    if system_nvcc:
        candidates.append(Path(system_nvcc).resolve().parent.parent)
    candidates.append(Path("/usr/local/cuda"))
    for home in candidates:
        nvcc = home / "bin/nvcc"
        if not (home.is_absolute() and nvcc.is_file() and os.access(nvcc, os.X_OK)
                and (home / "include/cuda.h").is_file()
                and (home / "include/cuda_runtime.h").is_file()
                and (home / "include/curand_kernel.h").is_file()):
            continue
        env["CUDA_HOME"] = env["CUDA_PATH"] = str(home)
        env["PATH"] = str(home / "bin") + os.pathsep + env.get("PATH", os.defpath)
        print("CUDA 工具链", home, flush=True)
        return
    raise RuntimeError("未找到包含可执行 bin/nvcc、include/cuda.h、cuda_runtime.h 和 curand_kernel.h 的 CUDA 工具链。"
                       "请重跑 install 补齐 nvidia-curand，或指定可信的 CUDA_HOME。")


FP8_LINK_PROBE = r"""
extern "C" int cudaRuntimeGetVersion(int *);
extern "C" int nvrtcVersion(int *, int *);
int main() {
    int runtime = 0, major = 0, minor = 0;
    if (cudaRuntimeGetVersion(&runtime) || nvrtcVersion(&major, &minor)) return 1;
    return runtime / 1000 == 13 && major == 13 ? 0 : 2;
}
"""


@contextlib.contextmanager
def b10_linker(root, env):
    """Supply missing -l aliases only to this run. Never modify the CUDA wheels."""
    home = Path(env["CUDA_HOME"]).resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix="b10-link-", dir=root / "tmp") as tmp:
        links = Path(tmp)
        child = env.copy()
        wheel_homes = [(root / "venv" / lib / "python3.11/site-packages/nvidia/cu13").resolve()
                       for lib in ("lib", "lib64")]
        if home in wheel_homes:
            lib = home / "lib"
            for name in ("libcudart.so", "libnvrtc.so"):
                src = lib / (name + ".13")
                if (not src.is_file() or src.resolve() != src or
                        src.stat().st_uid not in (0, os.geteuid()) or src.stat().st_mode & 0o022):
                    raise RuntimeError(f"B10 找不到可信的 {src}，请检查 CUDA 13 虚拟环境")
                (links / name).symlink_to(src)
            for var, path in (("LIBRARY_PATH", links), ("LD_LIBRARY_PATH", lib)):
                child[var] = str(path) + (os.pathsep + env[var] if env.get(var) else "")
        probe = links / "probe"
        try:
            call(["c++", "-x", "c++", "-", "-lcudart", "-lnvrtc", "-o", probe],
                 links, child, input=FP8_LINK_PROBE, text=True, timeout=60)
            call([probe], links, child, timeout=60)
        except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            raise RuntimeError("B10 CUDA 13 Runtime / NVRTC 链接或加载检查失败，未启动压测") from exc
        print("B10 CUDA 13 Runtime / NVRTC 链接和加载检查通过", flush=True)
        yield child


def install(root, env):
    if shutil.disk_usage(root).free < 35 * 2**30:
        raise RuntimeError("环境安装请至少预留 35 GiB，四个模型另需约 113 GB")
    private_folder(root / "venv", True)
    prepare_bench(root)
    print("[1/4] 创建或修复独立虚拟环境", flush=True)
    call([sys.executable, "-I", "-B", "-m", "venv", "--copies", "venv"], root, env)
    py = activate(root, env)
    (root / "pip.lock").write_text(PIP)
    (root / "requirements.lock").write_text(WHEELS)
    pip = [py, "-I", "-B", "-m", "pip", "--require-virtualenv", "--disable-pip-version-check",
           "--no-input", "--timeout", "120", "--retries", "5"]
    restrictions = ["--only-binary=:all:", "--require-hashes", "--no-deps", "--no-cache-dir"]
    print("[2/4] 仅在虚拟环境内安装指定 pip", flush=True)
    call(pip + ["install", "--no-user", *restrictions, "-r", "pip.lock"], root, env)
    print(f"[3/4] 下载并校验 {len(WHEELS.splitlines())} 个二进制包，整包可复用，失败后重跑原命令", flush=True)
    call(pip + ["download", *restrictions, "--dest", "wheels", "-r", "requirements.lock"], root, env)
    print("[4/4] 从本地安装并检查包依赖", flush=True)
    call(pip + ["install", "--no-user", *restrictions, "--no-index", "--find-links", "wheels",
                "-r", "requirements.lock"], root, env)
    call(pip + ["check"], root, env)
    with (root / "installed.txt").open("w") as f:
        call(pip + ["list", "--format=freeze"], root, env, stdout=f)
    return py


# Reuse the verified benchmark's device selection. Only initialize PyTorch on an idle H20.
VERIFY = r"""
import os, re, runpy, subprocess, sys
from pathlib import Path
b = runpy.run_path("bench.py")
print("版本", b["versions"](), flush=True)
cards = b["inspect_cards"]()
free = [c for c in cards if c["ready"]]
print("可见卡", len(cards), "空闲 H20", len(free), flush=True)
if not free:
    sys.exit("没有空闲 H20，环境已安装。请在获分配的空闲卡上重试 check")
os.environ["CUDA_VISIBLE_DEVICES"] = free[0]["uid"]
try:
    runtime = b["check_runtime"](free[0]["uid"], Path("triton-check.log"))
except RuntimeError as e:
    sys.exit(str(e))
print("CUDA / 可用 / BF16", runtime, "Triton 驱动初始化通过", flush=True)
p = subprocess.run([sys.executable, "-m", "sglang.benchmark.model_batch", "--help"],
                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", timeout=180)
Path("sglang-help.log").write_text(p.stdout)
if p.returncode:
    print(p.stdout[-1600:])
    sys.exit("SGLang 接口检查失败，请查看数据盘内的 sglang-help.log")
flags = set(re.findall(r"--[a-z][a-z0-9-]*", p.stdout))
required = {"--model-path", "--dtype", "--kv-cache-dtype", "--load-format", "--batch-size",
            "--input-len", "--output-len", "--result-filename", "--run-name",
            "--json-model-override-args", *b["DISABLE"]}
missing = required - flags
if not flags.intersection({"--tp-size", "--tp", "--tensor-parallel-size"}):
    missing.add("TP")
if missing:
    sys.exit("SGLang 接口缺失 " + ", ".join(sorted(missing)))
print("环境验证通过。尚未启动压测。")
for s, spec in b["MODELS"].items():
    print(spec[0], b["find_model"](Path("models"), s) or "尚未就绪")
import shutil
for t in b["TOOLS"]:
    print(t, (os.getenv("MAMF_PATH") if t == "mamf-finder.py" else None) or shutil.which(t) or "未发现，单独准备")
"""


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("action", choices=["install", "check", "download", "run", "plan", "update", "headers"])
    parser.add_argument("--allow-root", action="store_true", help="仅用于获准使用 root 的受控环境")
    parser.add_argument("--disk", default=os.environ.get("H20_DISK"), help="数据盘挂载点，优先于 H20_DISK")
    parser.add_argument("--header-release", help="仅 headers 使用，显式试用同版本的较新 RPM 构建号")
    args, more = parser.parse_known_args()
    if args.header_release is not None and args.action != "headers":
        parser.error("--header-release 仅用于 headers")
    if args.action in ("install", "check", "update", "headers") and more:
        parser.error("install/check/update/headers 不接受附加参数")
    if not os.geteuid() and not args.allow_root:
        parser.error("建议使用普通用户。若已获准使用 root，请显式附加 --allow-root")
    if not os.geteuid():
        print("注意：虚拟环境隔离 Python 包，安装和测试仍以 root 身份执行。", flush=True)
    if not args.disk or not args.disk.strip():
        parser.error("请指定数据盘挂载点 --disk /mnt/your-data-disk 或设置 H20_DISK")
    args.disk = Path(args.disk)
    target()
    validate_disk(args.disk)
    root = workspace(args.disk, args.action == "install")
    print("私有目录", root, "剩余 %.1f GB" % (shutil.disk_usage(root).free / 1e9), flush=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action == "update":
            update_bench(root)
            return
        env = environment(root)
        if args.action == "headers":
            prepare_headers(root, env, args.header_release)
            return
        py = install(root, env) if args.action == "install" else activate(root, env)
        if hashlib.sha256((root / "bench.py").read_bytes()).hexdigest() != BENCH_SHA:
            raise RuntimeError("数据盘 bench.py 版本不符，请先执行 update")
        if args.action in ("install", "check", "run"):
            use_headers(root, env)
            configure_cuda(root, env)
        if args.action in ("install", "check"):
            env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
            call([py, "-I", "-B", "-c", VERIFY], root, env)
        else:
            cmd = [py, "-I", "-B", "bench.py", args.action]
            if args.allow_root:
                cmd.append("--allow-root")
            if args.action == "run" and ("B10" in more or "--only=B10" in more):
                with b10_linker(root, env) as child:
                    call(cmd + more, root, child)
            else:
                call(cmd + more, root, env)


# Resolved from PyPI, CPython 3.11.6, x86_64-manylinux_2_38, wheels only.
# Direct requirements: sglang==1.0.1 and torch==2.15.0.
WHEELS = """\
aiohappyeyeballs==2.7.1 --hash=sha256:9243213661e29250eb41368e5daa826fc017156c3b8a11440826b2e3ed376472
aiohttp==3.14.5 --hash=sha256:50a195903119008fe9cc68710535eb37f556ffffd6a7759afe70a2c145587045 --hash=sha256:efc21a454892828368b11c2c780de0ff8bc991f73f6b99c6b66e56205470929b
aiosignal==1.4.0 --hash=sha256:053243f8b92b990551949e63930a839ff0cf0b0ebbe0597b0f3fb19e1a0fe82e
airportsdata==20260905 --hash=sha256:d7eaa9a57d373b0adaaae0d52da2af0bb0edf73f7baa170f7c415d3342bf4868
annotated-doc==0.0.7 --hash=sha256:6bc31bbbec6dfaaedc1676dbc11dbda96fe22a2b5c400e9ebad113fec44a9dc6
annotated-types==0.8.0 --hash=sha256:f072f4d804ea359e4eaf198b1af7a8b0943881a87f31bb764f8bf219bb9419e0
anthropic==2.23.0 --hash=sha256:1a3dd47a77667a093bf5011a004ec481710389c69e9e34f2cdf5d57a2263dcb8
anyio==4.16.0 --hash=sha256:c66ae634e0b8228396b801741beb3294326d4b6102f7bba4041c0dfb58c29026
apache-tvm-ffi==0.1.11 --hash=sha256:2cf501753d7693daa73711a27f0f9d9f0f76e9e7d98f2fc2403f423ee7bbfd9b --hash=sha256:87f84e7c2393fadac340fd179a631a697effe54d7317b2543e0930452a0a673d
asttokens==3.0.2 --hash=sha256:9da13157f5b28becde0bd374fc677dcd3c290614264eff096f167c469cd9f933
attrs==26.1.0 --hash=sha256:c647aa4a12dfbad9333ca4e71fe62ddc36f4e63b2d260a37a8b83d2f043ac309
blake3==1.0.12 --hash=sha256:305d8d8fb746a8536612a9cdd436208f321374001461a2c51750cd3fa52a7c6e
blobfile==3.0.0 --hash=sha256:48ecc3307e622804bd8fe13bf6f40e6463c4439eba7a1f9ad49fd78aa63cc658
build==1.6.1 --hash=sha256:ecd351a4be9d35a9eaaba244a7687143c9c7d4aea6ac964e7e7ddab20cbcf4e7
certifi==2026.11.20 --hash=sha256:7422df25243767b9877031a2248cb14d09ddac9beee846f4cef3d5c9191d488f
cffi==2.1.1 --hash=sha256:34e261f78cb6ceaaa36f42f2613f4380d94d9c759a9c73c769ee6e0247364632
charset-normalizer==3.5.3 --hash=sha256:2a6f937e0b70133d1f826d0a253331b6fe1a4c874808cc12e16f2fb8177042f4 --hash=sha256:26c6ad87bb79628954b52f8f7b9e18ab5cd9667546712ded9689fb7677e630d6 --hash=sha256:96e268b0cbda016ac519513294fcd17032264085b600abaac58b93049477e132
click==8.5.1 --hash=sha256:8bb5376d2006950386f8c6427613334a2acadc5f559cb80e638d00b4df957e37
cloudpickle==3.1.3 --hash=sha256:1654f4f18e416447210a63c5c25a135d65a292156aa5fa519dfa4baf7726dddb
compressed-tensors==0.18.0 --hash=sha256:91168237c2d815614c44dfc354c61c613085c811dabbb2ccdb929e9aaa313b8f
cryptography==51.0.1 --hash=sha256:aed7bd2c5880af4e8dca50e56433c2f796a024fd6320f6eec904e228fccecae9 --hash=sha256:da039a0be9bf0d9f45d9993dc73335791f254049fb0acedf83b8af86d6dd99d4 --hash=sha256:17805e0fa1d90997b0841d4091e7f96b333af9ad5807f6dfee3ea2e630f5ed54 --hash=sha256:b5490f60ed5d4f30ac82248c09ed32fbf9c6db71d1bf71037063e4bbd7fce94f --hash=sha256:a9ce87e3b7c2c61e1372b350b2456e8944704f816fb1d9c16e884e783bf013e3 --hash=sha256:0555f595f0c11827b2560d7f426cb8e7f149647fea4c51c459145864aca46d4c
cuda-bindings==13.5.1 --hash=sha256:004b615a69fd07eca12f3dcf8a934bbbbd77bb76c5c3b2c3b938b87e13c88676
cuda-core==1.3.1 --hash=sha256:6a412d94cf1290747ba5aef6a7c2f2ec7069c9a1f52f08a99123a3a12527119e
cuda-pathfinder==1.10.1 --hash=sha256:54c5ae13b720864004609693c8db3f239e64ff16639a47a183ca85796e94605e
cuda-python==13.5.1 --hash=sha256:daa778797f40ecaf4a311dabbf989bceb3e11a2da656ef99f4e857c4d636d9fa
cuda-tile==1.9.0 --hash=sha256:4b92c01898a444af2346c66453ed00d86779819f5345572519076709763b47c5
cuda-toolkit==13.2.2 --hash=sha256:d12edc1aad1356236a2ee10c0d794b1aff5d3e79bfeca54867c3bb8e5afd87b0
cython==3.3.2 --hash=sha256:835fb36d75736f24792e4c056772dd920b037f0015cf7a618badcc1c8f52816c --hash=sha256:93ebae3f7d1cd0ce5e49cdc8df2e83c54596fe2f1971767738efb78f43e4032b
datasets==5.2.0 --hash=sha256:4be9e2882caaf5db13eadc39e93f3da2a995187b99acebac1595bf6c58dfa927
dill==0.4.1 --hash=sha256:1e1ce33e978ae97fcfcff5638477032b801c46c7c65cf717f95fbc2248f79a9d
diskcache==5.6.4 --hash=sha256:b7e1a5b62f7a3846abce2e809251c681af45e53f6b1f2ef30d354026cdafb622
distro==1.9.0 --hash=sha256:7bffd925d65168f85027d8da9af6bddab658135b840670a223589bc0c8ef02b2
docstring-parser==0.18.0 --hash=sha256:b3fcbed555c47d8479be0796ef7e19c2670d428d72e96da63f3a40122860374b
easydict==1.15 --hash=sha256:3c36407d7b9aed83fb9e5ba3200d217a6da717411495e8fb4d3d08634d66d50f
einops==0.8.2 --hash=sha256:54058201ac7087911181bfec4af6091bb59380360f069276601256a76af08193
executing==2.3.0 --hash=sha256:736e859c9f8701f11fcf516856f26f562e04776387824b43a35a1dfe21c84122
fastapi==0.168.3 --hash=sha256:8e53f25ff06f116f30b2478938bce798b8456b2c0ae0d3ef91939ae423226fcb
filelock==4.7.0 --hash=sha256:4683ff145006a0a568ae9ebcacedab5b7c36974ff1852beb8d24eb543b68769b
flashinfer-python==0.7.7 --hash=sha256:9ff70a41185f5840157d26898638d60fd4173b960b47c43f3e6f6c4ebfc10531
frozenlist==1.8.0 --hash=sha256:2552f44204b744fba866e573be4c1f9048d6a324dfe14475103fd51613eb1d1f --hash=sha256:0c18a16eab41e82c295618a77502e17b195883241c563b00f0aa5106fc4eaa0d
fsspec==2026.9.0 --hash=sha256:8dd6e646e99ea382bd85f97a45e6b526a442d79423a7dc673f1e2756d05fcb5f
gguf==0.19.0 --hash=sha256:70bcd10edfe697fb2dad6e40af2234b9d8ece9a41a99761405121ebda1c3c1cd
grpcio==1.86.1 --hash=sha256:2b1e31093e4eeab549316de186392c2c7a88fe93d62b394ebe27db2a3a6af3a6
grpcio-health-checking==1.86.1 --hash=sha256:7a84c2fb81365cfc128085499b7195f0c10a07fe757d8bc8e51cae40e4782fad
grpcio-reflection==1.86.1 --hash=sha256:c698845d883fed3daf767425a59e27bb97f118f69780749ddf4a1f98aa0b8934
h11==0.16.0 --hash=sha256:63cf8bbe7522de3bf65932fda1d9c2772064ffb3dae62d55932da54b31cb6c86
hf-xet==1.8.2 --hash=sha256:37ca99065226ae1795d51108603d3b7822e2f95b6e643aa10a10ab59d0704802
httpcore==1.0.9 --hash=sha256:2d400746a40668fc9dec9810239072b40b4484b640a8c38fd654a024c7a1bf55
httpcore2==2.18.1 --hash=sha256:7efa2a2bb6ee1c499859276252e65083b7ac434f9781a96c9a6d7178b9eec252
httpx==0.29.0 --hash=sha256:6734dcf742ced6e8018e45d3f9f7728975b6b3e1085a24f3e2c056069d858bd1
httpx2==2.18.1 --hash=sha256:72412b3d2491b60287ed0d261b197e3b1b884212a2054925cc486a8f3d878372
huggingface-hub==1.33.0 --hash=sha256:04e434b06e100eddbce9a6e817d72693a7884b10a79bd67ab48080d5c07eb899
humming-kernels==0.1.18 --hash=sha256:3eee5f7365457708a8962c852a4c797d99439a450dfe16fee47cc39664d080d4
idna==3.22 --hash=sha256:31a31af1332d71003834bba75d6ace36b5c68932a27e803d745d3fb0e78988e4
interegular==0.3.3 --hash=sha256:b0c07007d48c89d6d19f7204972d369b2a77222722e126b6aa63aa721dc3b19c
ipython==9.19.1 --hash=sha256:06158707d8bb83f0bb0f03cc358de185dcf2fe99187bbce03e9971c22616a7c5
ipython-pygments-lexers==1.2.0 --hash=sha256:6e3bff09c54a4f39050fcf99b4da5e07442831ba14cd1d1537728adf5222ad1f
jedi==0.20.2 --hash=sha256:cd9f187fc3e25f7ebe0f512b436369db1f9d8b7c242a0b23159a7c0fd012fb1b
jinja2==3.1.6 --hash=sha256:85ece4451f492d0c13c5dd7c13a64681a86afae63a5f347908daf103ce6d2f67
jiter==0.21.0 --hash=sha256:3e4d9816956f390be16b962ed8a51129276f09beeacc5f4a3aa00bf28c95fa55
jsonschema==4.26.0 --hash=sha256:d489f15263b8d200f8387e64b4c3a75f06629559fb73deb8fdfb525f2dab50ce
jsonschema-specifications==2025.9.1 --hash=sha256:98802fee3a11ee76ecaca44429fda8a41bff98b00a0f2838151b113f210cc6fe
kernels==0.14.1 --hash=sha256:be1a91116e14be1e012fc8f47afb51173ee052586a570fba3d594ef0d1b38920
kernels-data==0.16.2 --hash=sha256:9526362517c7b128f7baec080301890875cc3f5284a0f125b082c19737e5c1d5
lark==1.3.1 --hash=sha256:c629b661023a014c37da873b4ff58a817398d12635d3bbb2c5a03be7fe5d1e12
llguidance==1.11.0 --hash=sha256:5e63ba225f9dc950c066a4916f1eed4282abaee708b542e492b34c10b7a29a00
llvmlite==0.47.0 --hash=sha256:ca14f02e29134e837982497959a8e2193d6035235de1cb41a9cb2bd6da4eedbb
loguru==0.8.0 --hash=sha256:e0fba09d6f76ba2d2f4bd1757122942f5a670c702e988b5efaeab99dacba0069
lxml==6.2.1 --hash=sha256:f8d64847129da7c488e481ce969a6e88d426bc4f882f74ca5daf7231ad3a4813 --hash=sha256:e00bf11565ee75e55d552e80bb59b9691bdaa91f7b9bf8d5bec2c41910c286bc
markdown-it-py==4.4.0 --hash=sha256:54aabf22be5c222fb6267aa11bed4c616658c7cee1ba0dc9bd87a1e3258395ad
markupsafe==3.0.4 --hash=sha256:6da83a088f8ef93b2d483a8232a4dbf4d69d3d8496b568a03c56becac43e1808
matplotlib-inline==0.2.2 --hash=sha256:3c821cf1c209f59fb2d2d64abbf5b23b67bcb2210d663f9918dd851c6da1fcf6
mdurl==0.1.2 --hash=sha256:84008a41e51615a49fc9966191ff91509e3c40b939176e643fd50a5c2196b8f8
meteorjson==3.13.0 --hash=sha256:62dfcf868156abecb888c5123353232f6bf8758b2e2a5bb38efff00660100a27
mistral-common==2.0.0rc1 --hash=sha256:84121c13c9458ab14a269df717583ebf7da3266c8409d0154efb6aaf2d89e634
ml-dtypes==0.7.0 --hash=sha256:d214c910cabaf80aa1ee37b0f25131e20d7a6474182e5293a68985b0421299da
modelscope==1.40.3 --hash=sha256:a2d9e239e58de7c1162da4a54472defb98f4c076900dd7ebfed3370c694e2cb8
modelscope-hub==0.7.3 --hash=sha256:00f806768829b6b95062d562d467fca811f6f322c48fac948999e52f6aaf33ea
mpmath==1.3.0 --hash=sha256:a0b2b9fe80bbcd81a6647ff13108738cfb482d481d826cc0e02f5b35e5c88d2c
msgspec==0.23.0 --hash=sha256:2e514e5b2a23e376f545f4962834b7312d9400705627c53330116b46daddfbe3
multidict==7.3.0 --hash=sha256:c178ce34a70688d2935f9d02598989c7316049dc2626f5dd70014850372637d9 --hash=sha256:d1d864bdcc5bc0e1cbd1d0c2a4ade7ce7e5474955440a60fb1fd6d0196657fdb
multiprocess==0.70.19 --hash=sha256:97404393419dcb2a8385910864eedf47a3cadf82c66345b44f036420eb0b5d87 --hash=sha256:928851ae7973aea4ce0eaf330bbdafb2e01398a91518d5c8818802845564f45c --hash=sha256:0d4b4397ed669d371c81dcd1ef33fd384a44d6c3de1bd0ca7ac06d837720d3c5
nccl-extensions==0.3.0 --hash=sha256:bbdc05f77500e7bd9f17a16d0c5770a87b9148a7f79b130efacb395989b807c9
nccl4py==0.7.0 --hash=sha256:b68fceee0899d4bce3e1ea884998e996077982f72b79a1d3c6eae25e7269f043
nest-asyncio==1.6.0 --hash=sha256:87af6efd6b5e897c81050477ef65c62e2b2f35d51703cae01aff2905b1852e1c
networkx==3.6.1 --hash=sha256:d47fbf302e7d9cbbb9e2555a0d267983d2aa476bac30e90dfbe5669bd57f3762
ninja==1.13.2 --hash=sha256:65a24341b5ac09fcadcc37082660be40a94174e51a937fabf6e2cae26225fa2c
numba==0.65.1 --hash=sha256:f80ed83774b5173abd6581cd8d2165d1d38e13d2e5c8155c0c0b421784745420
numpy==2.4.6 --hash=sha256:89cd468399cfd2504718f0ba50e410dca55a170b61a02ad92bb18c8a65186e93
nvidia-cublas==13.4.1.3 --hash=sha256:a5917cb642cfb07f4a0231ee16aec7e2e0357d8cb8b1b78a0c9c68dba3e6afc7
nvidia-cuda-cccl==13.3.5.0.6 --hash=sha256:d5230098fa2df5021e1a00c0c4eee41797671a91119d31e892463e5ccf3ee326
nvidia-cuda-crt==13.2.86 --hash=sha256:e3ab08801bf9b1e6dc979275d25e816bb5000521b648e19c324d5eef0c79f1da
nvidia-cuda-cupti==13.2.86 --hash=sha256:8fa29f15dd8336181f961764d9d95236fc6b931dd0c8fcf8cd70aab0c310b586
nvidia-cuda-nvcc==13.2.86 --hash=sha256:7d3f56c8d705bad35bbba69eb0470d90856fd5d4dc48c6a6173aaf1e9f887cf5
nvidia-cuda-nvrtc==13.2.86 --hash=sha256:8111c5130e967b78222ea2124145f8efe9ce201b752b2579a2513100a53be1c5
nvidia-cuda-runtime==13.2.86 --hash=sha256:3498247680dfddce31bad102af7e3e26fc795342a3cac64722bb0fa95e7f60f0
nvidia-cudnn-cu13==9.26.0.51 --hash=sha256:9c976d539786698c71d6bcdbe2053b7485fae062ff7e1215d2f2ff67b1a2149a
nvidia-cudnn-frontend==1.35.1 --hash=sha256:fde19f36d52b93a2a99f01b7d6f3226a7bb1b36a82f27e7e044d261683a263a2
nvidia-cufft==12.2.0.57 --hash=sha256:34da27fadf3979b0b042c43823f0530be8408b86df31ee0108e1ca0b621d4ef6
nvidia-cufile==1.17.1.22 --hash=sha256:87feaf8c3ad20d3d03a01933181801ff6892bace5c8f0b1e4b48f319d3e62d36
nvidia-curand==10.4.2.66 --hash=sha256:9bb3796a2f6223454b2e326e3d7572c1500cfa4d629de827676b4eeecd30ab0c
nvidia-cusolver==12.2.0.11 --hash=sha256:fab5778f6769947389a1a6abc07e635576825a08c0ffc68c3ae7f1392c794b42
nvidia-cusparse==12.7.10.12 --hash=sha256:25907c75e4db1581685f06f61cc6cdecc04611765516a52373e0a18ebd69fa00
nvidia-cusparselt-cu13==0.8.1 --hash=sha256:786ce87568c303fadb5afcc7102d454cd3040d75f6f8626f5db460d1871f4dd0
nvidia-cutlass-dsl==4.8.0 --hash=sha256:24f996e0e5fa88c8b417f4893e615af135bdfdfdbdbed7e239faf36a88df711b
nvidia-cutlass-dsl-libs-base==4.8.0 --hash=sha256:ce3aec4c37b68880e85a7f3f763f8fe4d0503f49516cc855c80012e0fadf92e0
nvidia-cutlass-dsl-libs-core==4.8.0 --hash=sha256:b32716d2ed10c185cdbbb6b5c6fca26a3113a60e6e2fe4e2f0cb15966422b621
nvidia-cutlass-dsl-libs-cu12==4.8.0 --hash=sha256:5dac7aef97fc51df882b68620e1c430e7b4362d0aca17d220727da7681f061df
nvidia-cutlass-dsl-libs-cu13==4.8.0 --hash=sha256:1866559c8da5c3c0815047a1fb414e1745f47069b14bac5168885785b8553dc2
nvidia-mathdx==25.6.0 --hash=sha256:22e6ad5d0d005f836be5cbd14e836cf2e9ea42c82deb602707246ce8198eaa96
nvidia-ml-py==13.620.70 --hash=sha256:fc0f62c93a180e6b19ab3f95942aca08d6139ed4208968c95863af499605d201
nvidia-nccl-cu13==2.30.7 --hash=sha256:cefa7fdb9710efd0f39c5f1be1d61ff6fc9a996c451265bd7fbdcf9455ed4b50
nvidia-nvjitlink==13.5.79 --hash=sha256:a5921ccc7a3b110952e60bfac6b4886d296f526d51c07beeef7e51113651dcf0
nvidia-nvshmem-cu13==3.7.2 --hash=sha256:b9a4f843c62b5dded8ad33fd6d220e007dcd39f06cee549292f5ba14ce4c235c
nvidia-nvtx==13.2.86 --hash=sha256:968ce72baee2a01791c7d3254000eac81f24677b0b91c62d21b449a1f309c245
nvidia-nvvm==13.2.86 --hash=sha256:a9244f3209922d655612c11ebb4117ea1f80983cb2b215c9cccded127282cebc
nvshmem4py-cu13==0.5.0 --hash=sha256:53148d7d2b57b296e8d483991ea1ea4492d3a7d9dfc71016986e323d2e23c3f0
openai==2.8.0 --hash=sha256:ba975e347f6add2fe13529ccb94d54a578280e960765e5224c34b08d7e029ddf
openai-harmony==0.0.4 --hash=sha256:31e9bcac0902a309e2fc688e52f247eec7fffcd00d17e958b9a83a8fea6519c2
opentelemetry-api==1.46.2 --hash=sha256:fabde235081afc2c5a5203d5df75e15297720295c423a6258ac729b60d6ac15e
outlines==0.1.11 --hash=sha256:f5a5f2242ed9802d3aab7a92789bf4008d734c576be9258cc0a297f690124727
outlines-core==0.1.26 --hash=sha256:a84b7cd2fb6268bf990dd3d479ffb4fa0bace6f571cb85b15b6cdb44b84f5b69
packaging==26.4 --hash=sha256:81383611a09c1bc0b08b76e0fd5829d7c6824c65b27a6aee339da133f4233ea2
pandas==3.1.2 --hash=sha256:430246ff24c68d22e83a00976928095bee4bf82885ce5123ef71baa0f303dbbd
parso==0.8.8 --hash=sha256:240c5454e1bd2bcde472260640c1bd2ca64ca208f9e774296275fe9ee231b98c
partial-json-parser==0.2.1.1.post7 --hash=sha256:145119e5eabcf80cbb13844a6b50a85c68bf99d376f8ed771e2a3c3b03e653ae
pexpect==4.9.0 --hash=sha256:7236d1e080e4936be2dc3e326cec0af72acf9212a7e1d060210e70a47e253523
pillow==12.3.0 --hash=sha256:23d27a3e0307ec2244cc51e7287b919aa68d097504ebe19df4e76a98a3eea5bd
portalocker==4.5.0 --hash=sha256:a7155dbbf4b07379980cc01bd2cd367bbb5fcf9646703cd9193ed364a9730c1a
prometheus-client==0.27.0 --hash=sha256:1698cdc725dec6256cc9e7080217907ac8dd6cc7fa580eefd11af72c9db10b78
prompt-toolkit==3.0.53 --hash=sha256:01c0891d7f9237d5e339f7d3e42cdae80b7534abb1c7c0e3352efba6231492f2
propcache==0.5.4 --hash=sha256:6e9368e87a3efc285e559131092c5db643eb8e56de4ee42064d5baec22ef2bb5 --hash=sha256:62c60aec739ed00124573cce1178138fd690c7676352d67a37328c1cf51d7468
protobuf==7.37.1 --hash=sha256:bd78ca54d30a0569dafd4230d20891906145c06a98343e83bf71b186fca81417 --hash=sha256:4bd055200f6efc2ce1a7bdfc73c9849092b2c12b3a3f6be4d39cc1d1c4a7331d
psutil==7.2.2 --hash=sha256:076a2d2f923fd4821644f5ba89f059523da90dc9014e85f8e45a5774ca5bc6f9
ptyprocess==0.7.0 --hash=sha256:4b41f3967fce3af57cc7e94b888626c18bf37a083e3651ca8feeb66d492fef35
pure-eval==0.2.4 --hash=sha256:96cae060a313cfaad51bb761278bfb0e62dc0248d9315a81173752dc546cd37a
py-spy==0.4.4 --hash=sha256:286a9ab113d255ffc10bf7e7fe2ae78c82d0dedb95259888e72935cdbd8f41d2
pyarrow==26.0.1 --hash=sha256:39cb0f2418282c24bea6ceda77b03e5a8f0a5766b63a8bf194d4e2a2c423548c
pybase64==1.5.4 --hash=sha256:a7fb81acffca71f45a1c8ee5589259318d28a956a9d5f4e5366662778d9a95d0
pycountry==26.2.16 --hash=sha256:115c4baf7cceaa30f59a4694d79483c9167dbce7a9de4d3d571c5f3ea77c305a
pycparser==3.12 --hash=sha256:a076f3f489b39b43ed13563a1dafe42447445bec2e294154ec5c57fcdda4c85e
pycryptodomex==3.24.2 --hash=sha256:e340408a601003f235b50117cd16f87b2a5b4760765aafe93340eeaadeb0414d
pydantic==2.14.4 --hash=sha256:653a2ad9f6d8858529c77c72717d0ea991d6c6837fe683246b2f4b2bbfc3fadc
pydantic-core==2.50.5 --hash=sha256:488319076ec92908b91fc6265ce761f1d78748f69f85518564fd16bf333e1b70
pydantic-extra-types==2.11.1 --hash=sha256:1722ea2bddae5628ace25f2aa685b69978ef533123e5638cfbddb999e0100ec1
pygments==2.21.0 --hash=sha256:2363c69b61c4a97c838da3b130dcd6468f4848992b21a82f2a63ec34377137d9
pyproject-hooks==1.3.3 --hash=sha256:5fc53fdac9f7bd63fbcdc868fb5f90b4784d78a53a3d3388cd738b807441a20b
python-dateutil==2.9.0.post0 --hash=sha256:a8b2bc7bffae282281c8140a97d3aa9c14da0b136dfe83f850eea9a5f7470427
python-multipart==0.0.37 --hash=sha256:d5b93904aa435d764f9fe8136daf870671aeaba51655be8c1112131bfe8369cd
pyyaml==6.0.5 --hash=sha256:de71486f7196b2a0300b1df9688baefd98f4795ef18d9b67d0b284a62bec6fae
pyzmq==27.3.0 --hash=sha256:477b8ad30d66fc905c5388351e83b9ac25824b00e82c0d052b72ea6392636dfd
quack-kernels==0.6.5 --hash=sha256:df1ddd31366c82eb9692fe087c671209189dcbde53c909c81a865d4ee66b158d
referencing==0.37.0 --hash=sha256:381329a9f99628c9069361716891d34ad94af76e461dcb0335825aecc7692231
regex==2026.12.19 --hash=sha256:0a1e11c5934adc7b08bc5c7f7fe18066e9d8a18df1a233ac8b2a1a327556d7f7 --hash=sha256:11842a5182d48cf763a57ec9f0a2197576c23ca461405f06581142f1869e6c9a
requests==2.34.2 --hash=sha256:2a0d60c172f83ac6ab31e4554906c0f3b3588d37b5cb939b1c061f4907e278e0
rich==15.0.0 --hash=sha256:33bd4ef74232fb73fe9279a257718407f169c09b78a87ad3d296f548e27de0bb
rpds-py==2026.9.1 --hash=sha256:136a1c3fe4402b7008bc81cb62ee538481795b61a7e83df88dff3b3f02b726ff
safetensors==0.8.0 --hash=sha256:fd6f3f93c9a0a7cc2788ee63fb763353d4bd2e89b0751bc78fcf7dda00bea774
scipy==1.17.1 --hash=sha256:43af8d1f3bea642559019edfe64e9b11192a8978efbd1539d7bc2aaa23d92de4
sentencepiece==0.2.1 --hash=sha256:4f5a3e0d9f445ed9d66c0fec47d4b23d12cfc858b407a03c194c1b26c2ac2a63
setproctitle==1.3.8 --hash=sha256:1a6f6a3b2920f4362e8d924f9e5b084f0b2692a2c140e348abd2e3a07a1def73
setuptools==84.2.1 --hash=sha256:ca140b45d5325a9478f880e351484f62fef15f336462e449ca0c03c873d589c2
sgl-deep-ep==0.1.3.post2 --hash=sha256:b3ccd5d1bac8c5ac454eb25054a397b85b4676ff237f6f35d676e4ba86eb4537
sgl-deep-gemm==0.3.0 --hash=sha256:bad5a97c5499b5a1d62db798403be58bd35e934eb813196ac2f2cae0903d3d70
sgl-deepseek-recipe==0.2.3 --hash=sha256:76eee4b6262b7e1ef43f80234bfe744d8aa0beb4f5ac9cc1796406c24708c6d7
sgl-fa3==0.1.0.post1 --hash=sha256:a260ba2c34e8f5946e1a93bfa94b0424e58941d3686e224a167d7c6fb6270c4e
sgl-flash-mla==1.0.5 --hash=sha256:f6513d46ad005283063f5fe9af7acab098ed77fee3e6d88423a687a6a811a84f
sglang==1.0.1 --hash=sha256:c466be135c27d0366d0f9ccc00ba4a6e6cd01b0edfe7e43a1e1955cf5c1da0f0
sglang-kernel==0.4.12 --hash=sha256:60b80cfe941bed944c660ae4b26addbef224ae71188a597d8d6c97cae73fd8ef
shellingham==1.5.4 --hash=sha256:7ecfff8f2fd72616f7481040475a65b2bf8af90a56c89140852d1120324e8686
six==1.17.0 --hash=sha256:4721f391ed90541fddacab5acf947aa0d3dc7d27b2e1e8eda2be8970586c3274
sniffio==1.3.1 --hash=sha256:2f6da418d1f1e0fddd844478f41680e794e6051915791a034ff65e5f100525a2
soundfile==0.13.1 --hash=sha256:a23c717560da2cf4c7b5ae1142514e0fd82d6bbd9dfc93a50423447142f2c445 --hash=sha256:03267c4e493315294834a0870f31dbb3b28a95561b80b134f0bd3cf2d5f0e618
stack-data==0.6.3 --hash=sha256:d5558e0c25a4cb0853cddad3d77da9891a08cb85dd9f9f91b9f8cd66e511e695
starlette==1.11.2 --hash=sha256:90b90d0111f9dee1411d613b4a57efb31e6cd8c3f506efddd5f7b15dd32e1aa1
sympy==1.14.0 --hash=sha256:e091cc3e99d2141a0ba2847328f5479b05d94a6635cb96148ccb3f34671bd8f5
tabulate==0.10.0 --hash=sha256:f0b0622e567335c8fabaaa659f1b33bcb6ddfe2e496071b743aa113f8774f2d3
tiktoken==0.14.0 --hash=sha256:f5e7665f6624e052e5e7f6a36919ab69279decdc976d7b16b4fa15e1897d0513
tilelang==0.1.12 --hash=sha256:bbeb5573cbe2544a51a5c9a6cc737c5e3b5c2d95411caa3687fd9b08eb9d5f97
timm==1.0.25 --hash=sha256:bef7f61dd717cb2dbbb7e326f143e13d660a47ecbd84116e6fe33732bed5c484
tml-renderers==0.4.2 --hash=sha256:da7cff5cca1447e2793066c9dffd127bfe518d3c6c923065be0016c677faa28a
tokenizers==0.23.2 --hash=sha256:41c2f84d172449b4dadb9cdc508e3e364076613c35b16e76ecfe47a60d1e3305
tomlkit==0.15.3 --hash=sha256:a83ce6de3b648e68dd9b50aabadad749ba823eb58b1d026f3c0a283c4767a9c1
torch==2.15.0 --hash=sha256:48c2d861134c0b5697c7602cb5ffa68f62a2989fdcd1717e593356f67996ca1e
torch-c-dlpack-ext==0.1.5 --hash=sha256:3448c4f0d64104d0b2e58080a7efa72304a04960c18f338024b80b13cd3eca26
torch-memory-saver==0.0.10 --hash=sha256:786e18755a9af255ae692b0e19a62ff06861dbf55a19fa8545e62a100ab5a28f
torchaudio==2.11.1 --hash=sha256:0173b5b51e1368aa88de3cbe4e98508b5e9df4d8d59356c4e1fbc830c96191ef
torchcodec==0.17.0 --hash=sha256:fc7021f10d38debd4fd47b4620da50d8cead981752bb359f7e3a615bbca2b7d3
torchvision==0.29.2 --hash=sha256:0875f7a23bd298813240f716c56df44ce72ddb45146589442a38edd0e1f59637
tqdm==4.70.2 --hash=sha256:5420da0446299e28e4ffacbf567e78f76c304202c830ce2d8333284137ec592e
traitlets==5.16.1 --hash=sha256:f775618166caa0396c8e337099240f2bd3e5e917d203b2e6fbe21a58d3cb1f6b
transformers==5.19.0 --hash=sha256:afcd2dd5f603ed28c1e1fcb00a338ccbb4ef5f878ed289635df8b58187afb518
triton==3.9.0 --hash=sha256:1622118a038b0c6e16fa4a0305da62c8b3c15904ee1cc4d4e65846a25969e41e
truststore==0.10.5 --hash=sha256:9aaaedaefaf06d8b206278cf8b5012bc897f485a874503501e12d776df78951c
typer==0.29.5 --hash=sha256:4faa8363dddaf3637e17aa3c172ae6d8e036da07cf8956d405e9acaff78d737b
typing-extensions==4.16.0 --hash=sha256:481caa481374e813c1b176ada14e97f1f67a4539ce9cfeb3f350d78d6370c2e8
typing-inspection==0.4.5 --hash=sha256:bc210535442b39e1bf2805e0c7a17dfd6a4ace760c84c7f7d16245d23a6b1c39
urllib3==2.8.1 --hash=sha256:12e17a1ecf5a4b92c85b50e43c624b039033bf0ffadb98f77cd8e53fa57b0435
uvicorn==0.58.0 --hash=sha256:438461e63406d4d7688c70cfe5b83ac9bbb3dae0554e653fe4d154c64665603e
uvloop==0.24.0 --hash=sha256:56b82edd85f487032230129a86b28dd64a10feee3be10fe82264e094b58347a8
watchfiles==1.3.0 --hash=sha256:b5768b49e426fd5b550b012c866db347cdf15c398ef98dc557b6e6b72fa74cd1
wcwidth==0.9.6 --hash=sha256:d71521ccee1bf117a6cc7d1fed8c8d926e908e5b8cda9bc6f84fef386be7233b --hash=sha256:a1e564ff7fc57c735e8d798048c2be7ccad6f6e8caa5e2e44979ec56b98aa85c
xgrammar==0.2.9 --hash=sha256:b5179499ae9ef8366e1dcf592c3ee6b17ecf646971df50828b242934862d916c
xxhash==4.1.0 --hash=sha256:5e713f5db9e1a8aafac59a45cc1ffce11ca507730f5dc12e212ea7b73d9debde
yarl==1.25.1 --hash=sha256:d5add7b4ca7afeea91d52e4d4e4db3b1fe9885b71f07054560d8c4296b7441a2 --hash=sha256:681c758b0490f9e96b78e5fa8e8dc6e648e9185bb6eaebe73183c33ea0c445f3
z3-solver==4.15.4.0 --hash=sha256:7e103a6f203f505b8b8b8e5c931cc407c95b61556512d4921c1ddc0b3f41b08e
zstandard==0.26.0 --hash=sha256:419d5f49c3953c9b2989b2bfc105db06e7f0537546384ef0b8be158f5b24adf4
"""


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("已中断，保留已完成的下载。可重新执行相同命令。")
    except subprocess.CalledProcessError as exc:
        sys.exit(f"子进程退出码 {exc.returncode}，请查看上方输出。")
    except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
        sys.exit(f"未完成：{exc}")
