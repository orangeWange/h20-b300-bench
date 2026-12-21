# 动态曲线外推检验

- 分组：H20_0.6B_tp1, H20_8B_tp1, H20_14B_tp1, H20_32B_tp1, H20_32B_tp2, H20_32B_tp4, H20_32B_tp8；样本 64 个
- 基线参数：tflops, hbm_gb_s, kernel_overhead_ms, collective_latency_ms
- 切分：模型权重字节/卡 低→高；模型权重字节/卡 高→低；TP 卡数 低→高；TP 卡数 高→低；Decode 请求数 低→高；Decode 请求数 高→低；上下文长度 低→高；上下文长度 高→低；Prefill 每步 token 低→高；Prefill 每步 token 高→低

## 带宽效率 vs 读写字节（hbm_half_bytes）

| 切分 | 基线留出 MAPE | 加入后 | 变化 |
|---|---|---|---|
| 模型权重字节/卡 低→高 | 7.7% | 7.7% | -0.0 点（hbm_half_bytes=1） |
| 模型权重字节/卡 高→低 | 17.1% | 17.1% | -0.0 点（hbm_half_bytes=1） |
| TP 卡数 低→高 | 43.7% | 43.7% | -0.0 点（hbm_half_bytes=1） |
| TP 卡数 高→低 | 30.8% | 30.7% | -0.1 点（hbm_half_bytes=1） |
| Decode 请求数 低→高 | 26.8% | 26.8% | -0.0 点（hbm_half_bytes=1） |
| Decode 请求数 高→低 | 48.3% | 48.3% | -0.0 点（hbm_half_bytes=1） |
| 上下文长度 低→高 | 6.8% | 6.8% | -0.0 点（hbm_half_bytes=1） |
| 上下文长度 高→低 | 16.4% | 16.1% | -0.3 点（hbm_half_bytes=1） |
| Prefill 每步 token 低→高 | 6.1% | 6.1% | -0.0 点（hbm_half_bytes=1） |
| Prefill 每步 token 高→低 | 5.9% | 5.9% | +0.0 点（hbm_half_bytes=1） |

平均 -0.04 点，最差 +0.00 点 → **不加**

## GEMM 算力 vs M（gemm_half_tokens）

| 切分 | 基线留出 MAPE | 加入后 | 变化 |
|---|---|---|---|
| 模型权重字节/卡 低→高 | 7.7% | 6.2% | -1.5 点（gemm_half_tokens=29.4） |
| 模型权重字节/卡 高→低 | 17.1% | 13.8% | -3.3 点（gemm_half_tokens=27.6） |
| TP 卡数 低→高 | 43.7% | 31.6% | -12.1 点（gemm_half_tokens=17.3） |
| TP 卡数 高→低 | 30.8% | 17.1% | -13.7 点（gemm_half_tokens=31） |
| Decode 请求数 低→高 | 26.8% | 18.4% | -8.3 点（gemm_half_tokens=26.2） |
| Decode 请求数 高→低 | 48.3% | 45.1% | -3.2 点（gemm_half_tokens=13.1） |
| 上下文长度 低→高 | 6.8% | 4.9% | -1.9 点（gemm_half_tokens=25） |
| 上下文长度 高→低 | 16.4% | 16.1% | -0.3 点（gemm_half_tokens=58.8） |
| Prefill 每步 token 低→高 | 6.1% | 3.7% | -2.4 点（gemm_half_tokens=24.9） |
| Prefill 每步 token 高→低 | 5.9% | 5.9% | +0.0 点（gemm_half_tokens=26.7） |

平均 -4.66 点，最差 +0.02 点 → **接受**

## TP 同步延迟 vs 卡数（collective_half_ranks）

| 切分 | 基线留出 MAPE | 加入后 | 变化 |
|---|---|---|---|
| 模型权重字节/卡 低→高 | 6.2% | 6.2% | -0.0 点（collective_half_ranks=1e+03） |
| 模型权重字节/卡 高→低 | 13.8% | 13.8% | -0.0 点（collective_half_ranks=1e+03） |
| TP 卡数 低→高 | 31.6% | 31.6% | +0.0 点（collective_half_ranks=1e+03） |
| TP 卡数 高→低 | 17.1% | 19.5% | +2.4 点（collective_half_ranks=0.386） |
| Decode 请求数 低→高 | 18.4% | 18.4% | -0.0 点（collective_half_ranks=1e+03） |
| Decode 请求数 高→低 | 45.1% | 45.1% | -0.0 点（collective_half_ranks=1e+03） |
| 上下文长度 低→高 | 4.9% | 4.9% | +0.0 点（collective_half_ranks=1e+03） |
| 上下文长度 高→低 | 16.1% | 16.0% | -0.1 点（collective_half_ranks=1） |
| Prefill 每步 token 低→高 | 3.7% | 3.7% | +0.0 点（collective_half_ranks=1e+03） |
| Prefill 每步 token 高→低 | 5.9% | 5.9% | +0.0 点（collective_half_ranks=1e+03） |

平均 +0.23 点，最差 +2.40 点 → **不加**

## 注意力峰值 + 半饱和长度（attn_tflops, attn_half_tokens）

| 切分 | 基线留出 MAPE | 加入后 | 变化 |
|---|---|---|---|
| 模型权重字节/卡 低→高 | 6.2% | 5.8% | -0.4 点（attn_tflops=145，attn_half_tokens=964） |
| 模型权重字节/卡 高→低 | 13.8% | 18.6% | +4.8 点（attn_tflops=62.2，attn_half_tokens=1.6e+03） |
| TP 卡数 低→高 | 31.6% | 28.9% | -2.7 点（attn_tflops=143，attn_half_tokens=737） |
| TP 卡数 高→低 | 17.1% | 56.0% | +38.9 点（attn_tflops=3.92e+03，attn_half_tokens=9.07e+05） |
| Decode 请求数 低→高 | 18.4% | 18.8% | +0.4 点（attn_tflops=145，attn_half_tokens=1.07e+03） |
| Decode 请求数 高→低 | 45.1% | 42.3% | -2.8 点（attn_tflops=144，attn_half_tokens=795） |
| 上下文长度 低→高 | 4.9% | 21.3% | +16.4 点（attn_tflops=51.1，attn_half_tokens=0.001） |
| 上下文长度 高→低 | 16.1% | 15.3% | -0.8 点（attn_tflops=146，attn_half_tokens=876） |
| Prefill 每步 token 低→高 | 3.7% | 8.9% | +5.2 点（attn_tflops=82.7，attn_half_tokens=900） |
| Prefill 每步 token 高→低 | 5.9% | 5.3% | -0.6 点（attn_tflops=146，attn_half_tokens=552） |

平均 +5.83 点，最差 +38.86 点 → **不加**

## CUDA Graph 开 / 关分开的固定开销（kernel_overhead_graph_ms）

| 切分 | 基线留出 MAPE | 加入后 | 变化 |
|---|---|---|---|
| 模型权重字节/卡 低→高 | 6.2% | 4.9% | -1.3 点（kernel_overhead_graph_ms=0.0161） |
| 模型权重字节/卡 高→低 | 13.8% | 14.3% | +0.5 点（kernel_overhead_graph_ms=0.00991） |
| TP 卡数 低→高 | 31.6% | 10.9% | -20.6 点（kernel_overhead_graph_ms=0.0196） |
| TP 卡数 高→低 | 17.1% | 17.5% | +0.3 点（kernel_overhead_graph_ms=0.015） |
| Decode 请求数 低→高 | 18.4% | 9.8% | -8.6 点（kernel_overhead_graph_ms=0.016） |
| Decode 请求数 高→低 | 45.1% | 25.0% | -20.1 点（kernel_overhead_graph_ms=0.021） |
| 上下文长度 低→高 | 4.9% | 4.4% | -0.5 点（kernel_overhead_graph_ms=0.0171） |
| 上下文长度 高→低 | 16.1% | 16.1% | -0.0 点（kernel_overhead_graph_ms=6.95e-06） |
| Prefill 每步 token 低→高 | 3.7% | 2.8% | -0.9 点（kernel_overhead_graph_ms=0.0169） |
| Prefill 每步 token 高→低 | 5.9% | 5.2% | -0.8 点（kernel_overhead_graph_ms=0.0165） |

平均 -5.20 点，最差 +0.53 点 → **接受**

## 接受的曲线（全部样本重拟合）

```json
{
  "effective_fp16_tflops": 135.635,
  "effective_hbm_gb_s": 3255.62,
  "kernel_overhead_ms": 0.145448,
  "collective_latency_ms": 1e-07,
  "gemm_half_saturation_tokens": 26.4362,
  "kernel_overhead_graph_ms": 0.0168794
}
```

⚠ 曲线字段需要仿真器先按 `perf_model_dynamic_proposal.md` 第 3 节实现，当前 Rust 内核不接受这些字段。

接受规则：所有切分的留出 MAPE 平均下降 ≥ 0.5 个百分点，且没有切分变差超过 1.0 个百分点。
