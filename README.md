# H20 单机实测

在 Linux 上检查空闲 H20，运行 NCCL、带宽、BF16 矩阵乘和 SGLang 静态批次测试。默认只对 H20 启动负载，`--gpu` 可换成其他型号（见"新卡 5 次运行校准"）。脚本自带中文进度、逐点日志和断点续跑。

## 可选：在独立数据盘部署 SGLang

若已有适用的 SGLang 环境，直接按下文使用 bench.py。若需要新环境，可使用 setup_h20.py。它面向 Linux x86_64、CPython 3.11.6 至 3.11.x、glibc 2.38 及以上，要求标准库 venv、ensurepip、可执行的独立数据盘和允许访问的软件源。请使用获准的普通用户。只有获准以 root 工作时才在每条命令后加 --allow-root。虚拟环境不会降低进程权限。

先按交付的固定版本和 SHA-256 校验脚本。把下方示例挂载点换成实际路径，每次新开终端都要重新设置 H20_DISK，也可以在每条命令中用 --disk 指定。安装命令会优先复用同目录下校验通过的 bench.py，否则从该仓库按固定版本下载并校验。

~~~bash
export H20_DISK=/mnt/your-data-disk
python3 -I -B -S setup_h20.py install
~~~

安装在数据盘的 h20-bench-用户数字ID 私有子目录，模型、临时目录、下载缓存、日志和默认结果也放在该目录中。pip 25.3 和 206 个包按版本及官方 wheel 的 SHA-256 锁定，包含 SGLang 1.0.1 和 PyTorch 2.15.0。安装包约 4.1 GB，脚本要求预留 35 GiB。网络中断可重跑，已下载的完整安装包保留。若软件源缺包或证书错误，请使用管理员批准的软件源。脚本会重设子进程 HOME，原用户目录中的 pip 配置可能不再生效。

安装后自动检查包依赖，在一张空闲卡上检查 CUDA、BF16、Triton 驱动初始化和 model_batch 的命令行参数。首次初始化可能调用 GCC 编译驱动扩展，需要匹配的 Python 开发头文件。不会下载权重、启动基准、操作 Docker 或安装 A1、A2 的外部工具。成功后再分步运行以下命令。全量权重另需约 113 GB。

~~~bash
# 重新检查环境
python3 -I -B -S setup_h20.py check
# 先用 8B 模型测一组，输出到数据盘上的 trial-b2
python3 -I -B -S setup_h20.py download --sizes 8B
python3 -I -B -S setup_h20.py run --only B2 --out trial-b2
# 补齐其他模型并跑 B1–B7
python3 -I -B -S setup_h20.py download
python3 -I -B -S setup_h20.py run --only B1 B2 B3 B4 B5 B6 B7
~~~

部署后继续用 setup_h20.py 调用上述命令，确保使用相同虚拟环境、缓存和工作目录。实测前确认 GPU 分配，若环境已安装但所有卡忙碌，可等卡空闲再执行 check。若需补测 A 组，先单独准备获批准的微基准工具，再执行 run --only A1 A2 --out results-hw。

### 更新脚本和排查 Python.h 缺失

已在独立数据盘安装上一版的用户，先下载并核验新版 setup_h20.py，再执行 `python3 -I -B -S setup_h20.py update`。它只更新数据盘内版本已知的 bench.py，先检查 SHA-256，再替换文件。继续使用原虚拟环境和权重。更新后使用新的结果目录，旧报告仍保留在原目录。

如果 check 或实测提示 GCC 无法读取 Python.h 或 pyconfig.h，可在 **所有已启用的 DNF 软件源均获准使用** 的 RPM 系统上单独执行以下命令。需要系统自带的 Python 3.11、DNF download 插件、rpmkeys、rpm2cpio、GNU cpio 和 GCC。若软件源未获准，请由管理员提供可信的开发头文件目录，使用 CPATH 指定后直接运行 check。

~~~bash
python3 -I -B -S setup_h20.py headers
python3 -I -B -S setup_h20.py check
~~~

headers 通过 dnf download 获取 python3-devel 或 python3.11-devel，默认要求与解释器的 RPM 构建号完全匹配。它使用系统已有的可信签名密钥，核对签名、载荷摘要、签名密钥 ID、版本、架构和源 RPM。通过后只提取 Python 头文件，用 GCC 编译一个小型 C 扩展，再由现有虚拟环境加载，检查 Python 版本、指针和常用对象的大小。检查通过后才保存到数据盘私有目录 python-headers。后续 check 和 run 会在子进程的 CPATH 中加入该目录。

部分发行版把 pyconfig.h 和 pyconfig-64.h 分别放在 python3-devel 与 python3-libs 中。若私有 pyconfig.h 引用了缺失的 pyconfig-64.h，脚本会检查 /usr/include/python3.11/pyconfig-64.h 的类型、路径、所有者和写入权限，符合要求时将其目录加入子进程的 CPATH。编译检查和实测使用相同的搜索顺序，优先使用私有头文件。此操作不改写系统文件或登录环境。

如果当前构建已从获准的软件源下架，可按 `/usr/include/python3.11/Python.h` 查询可用包。确认允许使用同一发行版、相同 CPython 补丁版本和架构的较新开发包时，可执行 `python3 -I -B -S setup_h20.py headers --header-release 构建号`。只填 RPM 的 RELEASE 字段，不含 Python 版本和架构。此选项仍要求源包名称相同、源包构建号与指定值一致、签名密钥 ID 与系统 Python 一致。它不会升级解释器或覆盖已有头文件。小型扩展通过只说明基本兼容，还要执行 check 验证 Triton，再做 B2 试跑。若验签或兼容性检查失败，请保留报错并向管理员申请精确匹配的签名开发包。

check 的 Triton 日志为数据盘工作目录内的 triton-check.log，SGLang 接口日志为 sglang-help.log。确认环境通过、8B 权重就绪且有权使用空闲 GPU 后，再执行 `python3 -I -B -S setup_h20.py run --only B2 --out trial-b2-v2`。两个测点间若无活动计算进程但显存或利用率还未回落，脚本每秒复查一次，最多五次。发现计算进程时立即跳过。

## 直接使用 bench.py

在调度器分配给你的 GPU 作业内，或已获准独占的机器上，使用普通用户和已批准的 Python 环境。建议 Python 3.10 以上。只需下载本仓库的 **bench.py**，按交付的固定提交和 SHA-256 校验后进入脚本目录。请勿把网络响应直接交给解释器。

**1. 先检查。** 不下载权重，不运行压测。若有可用 GPU、PyTorch 和 SGLang，会初始化 CUDA 与 Triton 驱动，检查 BF16 和命令行参数。

~~~bash
python3 bench.py check
~~~

如果模型在其他目录，例如 /data/weights/Qwen3-8B，请先执行下列命令，再重新检查。后续命令都会沿用此设置。

~~~bash
export H20_MODELS=/data/weights
python3 bench.py check
~~~

**2. 仅当缺模型且所在环境允许访问 Hugging Face 时下载。** 完整权重约 113 GB，建议至少准备 125 GB 可用空间。默认保存到当前目录的 models 下。已有模型会跳过。若环境中没有 huggingface_hub，脚本自动使用 Python 标准库通过 HTTPS 下载，无需 pip 安装。此功能仅用于准备模型，实测仍需兼容的 SGLang 和 PyTorch。

~~~bash
python3 bench.py download
~~~

只补一款可用 `python3 bench.py download --sizes 8B`。下载源限定为 huggingface.co 上 Qwen 组织的 Qwen3-0.6B、8B、14B 和 32B（默认），以及 B9、B10 用的 Qwen3-30B-A3B、Qwen3-8B-FP8 和 Qwen3-32B-FP8（须用 --sizes 显式指定）。按查询到的提交下载配置、分词器和 safetensors，禁用隐式令牌，核对权重 SHA-256。标准库模式只接受 Hugging Face 官方域名及其 hf.co 分发域名的 HTTPS 跳转。中断后重试同一命令，若同一版本的权重支持分段请求，就从暂存文件继续下载。若设置了 HF_HUB_OFFLINE 或 TRANSFORMERS_OFFLINE，脚本会遵守离线设置。网络策略不允许时，可让管理员准备模型目录，跳过此步。

**3. 跑测试。** 先确认有权使用当前可见的卡。完整计划需要 8 张空闲 H20。只分到少量卡也可执行，超过可用卡数的项目会跳过。

~~~bash
python3 bench.py run
~~~

输出放在当前目录的 results 中。查看进度和未完成原因可执行

~~~bash
cat results/report.md
~~~

中断后在同一环境、同一目录重新执行原命令。已完成及已降级的点会保留。要重新测量、变更 GPU 分配、升级软件或调整测点，请换新目录，例如 `python3 bench.py run --out results-new`。每点独立加载模型并预热，耗时取决于存储和 Graph 捕获速度，单项超时默认 1800 秒，可用 --timeout 调整。

## 在受控容器内使用 root

如果 `id -u` 输出 0，当前用户就是 root。优先用普通账号。只有在管理员允许使用 root 的受控环境里，才为每次操作单独附加 --allow-root。它不会调用 sudo、切换用户或修改系统权限。通过此开关运行的依赖和外部脚本同样具有 root 权限，务必使用可信的 Python 环境、工具、模型和私有工作目录。请勿在共享可写目录运行。

~~~bash
python3 bench.py check
df -h .
python3 bench.py download --allow-root
python3 bench.py run --allow-root
~~~

仅下载 8B 可使用 `python3 bench.py download --sizes 8B --allow-root`。下载目录必须由 root 拥有，不能是符号链接或允许其他用户写入。结果目录仍须为当前用户私有。若遇到目录权限错误，请指定新的私有路径，切勿放宽共享目录权限。后续如需以普通用户运行，优先从一开始就用同一账号下载，避免模型目录无法访问。

## 常用操作

~~~bash
# 仅查看计划，无需 GPU
python3 bench.py plan
# 单独验证 SGLang 和 0.6B、14B 两个模型
python3 bench.py run --only B7 --out results-b7
# 只测通信和硬件
python3 bench.py run --only A1 A2 --out results-hw
# 长上下文补测（KV 读取带宽）
python3 bench.py run --only B8 --out results-b8
# MoE 与 FP8 补测：先下载三款模型（约 61 + 10 + 35 GB），再跑
python3 bench.py download --sizes 30B-A3B 8B-FP8 32B-FP8
python3 bench.py run --only B9 B10 --out results-b9-b10
# 新卡只跑 5 次（见下文"新卡 5 次运行校准"），--gpu 指定型号
python3 bench.py run --gpu B300 --only C5 --out results-c5
# 全量加测 B1 batch 16 和 B6 各 TP 的 batch 128
python3 bench.py run --extra --out results-extra
# 测试脚本自身，不需要 GPU 和模型
python3 -B -m unittest -v
~~~

## 依赖与测点

| 项目 | 所需环境及测量内容 |
|---|---|
| A1 | PATH 中的 nccl-tests all_reduce_perf，单进程 2、4、8 卡，BF16，8 KiB 至 1 GiB，每次翻倍。 |
| A2 | PATH 中的 nvbandwidth 使用选中卡。mamf-finder.py 在首卡跑 BF16 的 4096 和 8192 组合，仅供参考。可用 MAMF_PATH 指定可信脚本绝对路径。 |
| B1–B4 | 8B TP1 的批次、输入长度、固定 2048 token 和长上下文，共 16 点。B1 的 batch 1、8、32、64 输入 1024，batch 128、256 输入 256。model_batch 把整批 Prefill 放在一次前向里，大 batch 用短输入避免激活显存不足，这两点主要用于 Decode。B2 和 B3 的 1 × 2048 分别执行，报告给出两者差值作为噪声参考。 |
| B5 | 0.6B、8B 关闭 Prefill 和 Decode CUDA Graph，共 4 点。 |
| B6 | 32B TP1、2、4、8 各跑 batch 1 和 32。仅当 TP1 的 batch 32 明确遇到显存或 KV 限制时重试 16，报告标注实际值。 |
| B7 | 0.6B、14B TP1 各跑 batch 1 和 32，共 4 点。 |
| B8 | 长上下文补测，须用 `--only B8` 显式指定，共 9 点：0.6B 的 1 × 16384、1 × 65536、16 × 4096；8B 的 4 × 16384、16 × 4096；14B 的 1 × 16384；32B TP2 的 1 × 16384、1 × 65536、4 × 16384。每点整批 Prefill 不超过 65536 token。用于检验 Decode 的 KV 读取带宽。 |
| B9 | MoE 补测，须显式指定，共 14 点，Qwen3-30B-A3B（128 专家选 8）TP1：batch 1、2、4、8、16、32、64 输入 1024，batch 128、256 输入 256；batch 1 输入 128、512、2048、8192、16384。只用 TP1，避免 SGLang 的 TP 专家切分与仿真器的 EP 放置不一致。用于检验小 batch Decode 只读被选中专家权重。 |
| B10 | FP8 补测，须显式指定，共 15 点，官方 128×128 块量化检查点：8B-FP8 TP1 与 B1、B2 同样的 batch 和输入长度（另加 1 × 16384）；32B-FP8 TP1、TP2 各跑 batch 1 和 32。用于定 FP8 有效算力，并与 BF16 结果对照。FlashInfer 首次运行时现场编译 FP8 块量化 GEMM，需要 nvidia-curand 的头文件。2026-12 之前装的环境缺这个包，B10 会报 `curand_kernel.h: No such file or directory`，换新版 setup_h20.py 后重跑 install 即可补齐，权重和其他包不动。 |

| C5 | 新卡最少的 5 次运行，须显式指定，共 5 点、10 个样本：8B TP1 的 1 × 1024、64 × 1024、16 × 4096，8B 关 Graph 的 1 × 1024，32B TP2 的 1 × 1024。只需 8B、32B 两款模型和 2 张卡。配合 `calibrate5.py` 拟合 6 个硬件参数，见下文。 |

A1、A2 所需的 nccl-tests、nvbandwidth 和 mamf-finder 可用 `tools/build_a1_a2.sh` 准备：它只读复用 setup_h20.py 虚拟环境里的 CUDA 13 编译器与 NCCL，另建小虚拟环境安装 cmake 和 nvml.h，三个工具均固定到具体提交，结束时打印 run 命令。H20 的实测数据与校准结果见 `data/h20/README.md`。

B 组需要支持 `python3 -m sglang.benchmark.model_batch --help` 的 SGLang 1.0 环境与支持 BF16 的 CUDA PyTorch。记录软件版本和可获取的源码提交，无法由发行包确定的提交显示 unknown。每点输出长度 64，显式使用 BF16（激活精度）和 safetensors，KV 使用 auto 跟随模型的基础精度。FP8 检查点的量化方式由模型配置决定，不另加参数。Graph 开表示按框架默认策略请求。脚本从启动日志解析实际捕获的 Decode 最大 batch、Prefill 最大 token 数和 KV 池容量 max_total_num_tokens，写入 state.json 和报告。显存类失败分为 KV 池不足（model_batch 跳过）、KV 池分配失败和 CUDA OOM 三种。默认上下文不足时，仅对 65536 输入使用进程内 YaRN 4 倍扩展至 131072，参数记录在 command.json。不会覆写模型配置。

可用 --models 指定模型父目录，也检查常见本地目录和 Hugging Face 缓存。校验模型结构、分片、权重类型与文件长度。只使用可信模型和依赖。请向管理员申请缺失环境，脚本不安装软件、不提权、不自动上传。可参考 [SGLang](https://github.com/sgl-project/sglang)、[NCCL Tests](https://github.com/NVIDIA/nccl-tests)、[nvbandwidth](https://github.com/NVIDIA/nvbandwidth) 和 [mamf-finder](https://github.com/stas00/ml-engineering/tree/master/compute/accelerator/benchmarks)。

## 结果与安全边界

- 依据 CUDA 驱动实际可见设备选择最多 8 张 `--gpu` 指定型号的卡（默认 H20，按 nvidia-smi 名称中的独立词匹配，`--gpu B300` 不会选中 B300A）。排除 MIG、已有计算进程、显存占用达到 1024 MiB、利用率非零或状态不明的卡。每个子进程启动前复查。检查无法替代调度器独占分配，未设置限制时可能用到全部空闲卡。
- 测量期间为子进程设置 Hugging Face 和 Transformers 离线模式。这些环境变量不能替代网络隔离。外部依赖可能需要已批准的本地编译缓存。仅在可信环境下执行。
- results/report.md 汇总进度与耗时。environment.json 记录检测环境，state.json 记录逐点状态、Graph 上限、KV 池容量与 Graph 日志摘录。子目录中保留原始输出、命令和日志。根目录 JSONL 按模型、TP、Graph 模式拆为最多 9 份。
- 退出码 0 表示所选项目完成，2 表示条件不齐、缺测、降级或复检不完整，1 表示无法继续。单项失败不影响后续点。结果目录可能含机器信息和本地路径，请留在受控环境内，勿提交到公开仓库。

## 新卡 5 次运行校准

换一张卡（例如 B300）时，不必跑完整的 B1–B10。C5 的 5 次运行分别管住 6 个参数里的一部分：1 × 1024 的 Decode 定带宽和 Graph 开销，64 × 1024 的 Prefill 定算力，16 × 4096 的 Decode 定 KV 带宽，关 Graph 的一点定 CPU 启动开销，32B TP2 带上多卡。在 H20 上只用这 5 次拟合，其余 72 个样本留出误差 4.6%，88% 在 10% 以内（仿真器校准分支的新内核，不走 Graph 时 CPU 启动与 GPU 重叠；开销相加的旧内核是 5.2%、83%）。随机挑 5 次运行的中位误差是 8.0%，挑点比加点重要。

**1. 在新卡上测。** `--gpu` 写 nvidia-smi 显示的型号里的那个词。环境要能跑 `python3 -m sglang.benchmark.model_batch`；setup_h20.py 固定的是 H20 那套 CUDA 13 与 SGLang 1.0.1 的包，别的卡要先确认这些包支持该架构。

~~~bash
python3 bench.py check --gpu B300 --only C5
python3 bench.py run --gpu B300 --only C5 --out results-c5
# 互联带宽：取 A1 大消息的 busbw（需要 8 卡和 all_reduce_perf）；没有就先用标称单向带宽的八成
python3 bench.py run --gpu B300 --only A1 --out results-a1
~~~

**2. 在装有仿真器的机器上拟合。** 不需要 GPU，需要 numpy、scipy。`--step-cmd` 是仿真器的逐步计时程序（校准工具里的 rust_check，Cargo 指向仿真器的 core-rs），协议见 calibrate5.py 开头。`--peak-tflops`、`--peak-hbm` 填标称 BF16 稠密算力和 HBM 带宽，只用来定初值和范围。

~~~bash
python3 calibrate5.py results-c5 --step-cmd /path/to/rust_check --peak-tflops 2250 --peak-hbm 8000 --interconnect 700
~~~

- 每点的 Graph 上限取自该点的启动日志（state.json），不用手填。
- 模型与 TP 的配置默认取 `data/h20/configs`，没有本卡的文件时借用 H20 同款配置，硬件参数整体换成拟合值。
- 结果写在结果目录下的 calib5.json 和 calib5.md，可直接贴进仿真器的 `inference.hardware`。另给一个完整结果目录（如 B1–B8）作第二个参数，会多出一张留出检验表。
- 某个参数测不准时可以 `--fix kv=4000` 之类固定住；落在范围边界的参数会在报告里标出。
- 这组参数只覆盖 BF16 Dense；FP8、MoE 各自还要补测（B9、B10 的做法）。

## 可选的校准复检

使用可信的外部校准脚本。仅需样本转换时，可省略配置和 Graph 上限。旧版不支持 --no-cuda-graph 时保留关 Graph 原始数据，避免错误标记。完整复检需要支持 curves 的版本，且全部 B 组测点齐备。

~~~bash
python3 bench.py analyze --fit-script calibration/fit_step_model.py
~~~

从仿真器导出 H20 配置到 configs，命名为 H20_0.6B_tp1.json、H20_8B_tp1.json、H20_14B_tp1.json 和 H20_32B_tp1.json、H20_32B_tp2.json、H20_32B_tp4.json、H20_32B_tp8.json。Graph 上限默认取自各点日志。开 Graph 的点须全部落在已捕获范围内，且 Prefill 上限一致，关 Graph 的点不能有捕获记录，否则停止并提示手动指定 --decode-max 和 --prefill-max。旧版脚本的结果没有记录上限，也须手动指定。

~~~bash
python3 bench.py analyze --fit-script calibration/fit_step_model.py --configs configs
~~~

使用其他结果目录时附上相同的 --out，额外测点需附 --extra。样本和报告存放在结果目录下独立的 analysis-* 子目录。脚本不会修改仿真器内核。若没有曲线通过，可根据复检命令中记录的分组用校准工具 fit 拟合静态参数。
