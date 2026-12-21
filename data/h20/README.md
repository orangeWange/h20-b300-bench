# H20 实测数据与校准结果

8 × H20 96GB，SGLang 1.0.1 `python -m sglang.benchmark.model_batch`，BF16，Qwen3 0.6B / 8B / 14B / 32B。
B 组由 bench.py `90da315` 采集，32 点全部完成；A 组见 `tools/build_a1_a2.sh`。

## 目录

| 路径 | 内容 |
|---|---|
| `bench/report.md` | B1–B7 报告原表（ms） |
| `bench/raw/` | model_batch 结果行（秒），按模型 × TP × Graph 分组 |
| `bench/samples/` | 校准工具 `fit_step_model.py from-model-batch` 转换结果，B5 标 `cuda_graph: false` |
| `configs/` | 仿真器配置（H20 × 模型 × TP） |
| `a1/allreduce_us.csv` | nccl-tests all_reduce_perf，TP2/4/8，8 KiB–1 GiB，单位 µs |
| `a2/summary.md` | nvbandwidth、mamf-finder 汇总 |
| `fit/static/` | 现有仿真器公式的拟合（Graph 开的 32 点） |
| `fit/curves/` | 动态曲线外推检验（10 种切分） |
| `fit/eval_static_vs_curves.md` | 逐样本误差：静态参数 vs 加入通过检验的曲线 |

## 测量质量

- Graph 实际范围（启动日志）：Decode 捕获到本点 batch；Prefill（breakable）捕获到 8192 token
- 单次噪声：B2 与 B3 的 1 × 2048 重复点 Prefill 差 0.0%，Decode 差 0.2%；与前一轮 B1–B3 复测差 ≤ 0.7%

## 结论

1. 可直接写回仿真器（现有公式）：

   | 字段 | 值 | 依据 |
   |---|---|---|
   | `effective_fp16_tflops` | 132.9 | 拟合；mamf 实测 139 的 96% |
   | `effective_hbm_gb_s` | 3149 | 拟合；nvbandwidth 读带宽 3834 的 82% |
   | `kernel_overhead_ms` | 0.0179 | 拟合 |
   | `effective_interconnect_gb_s` | 350 | A1 TP4 busbw；300–450 之间拟合误差只差 0.2 点 |
   | `collective_latency_ms` | 不可辨识 | 拟合到 0；A1 小消息延迟含单线程逐卡发起开销，不采用 |

   Graph 开的 32 点 MAPE 7.2%，留出 5.5%。

2. 外推检验接受两条曲线：GEMM 效率 vs M（半饱和 M ≈ 26）；固定开销按 Graph 开 / 关分开（eager 0.145 ms/阶段，graph 0.0169 ms/阶段）。加入后 Graph 开的点 MAPE 4.7%，decode batch 32–256 误差从 −15%~−22% 降到 −4%~−9%。需要仿真器先实现这两条曲线。
3. 不加：带宽 vs 读取字节、TP 同步延迟 vs 卡数、attention 峰值 + 半饱和长度。
4. 剩余偏差：长上下文 / 小模型大 batch 的 decode 低估（65536 上下文 −20%，0.6B b32 −35%，指向 KV 读取或 decode attention 效率）；TP2–8 batch 1 decode 高估 9%–19%；breakable prefill graph 只去掉部分开销（0.6B b1 低估 19%）。
