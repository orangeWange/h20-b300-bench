# H20 A2 微基准（8 卡，nvbandwidth @96b7eed，mamf-finder @745145b）

## mamf-finder（BF16，GPU0，grid m/n/k ∈ {4096, 8192}）
- MAMF 139.0 TFLOPS @ 8192³（195 W，1980 MHz）；MSMF 138.4（314 W）；8 形状均值 135.6
- 占 148 峰值 94%。其余 7 卡空闲，属单卡上限

## nvbandwidth（SUM 为全部卡/卡对之和，下面折算到单卡/单对）
| 项目 | SUM GB/s | 折算 |
|---|---:|---|
| device_local_read_sm | 30668 | 3834 GB/s/卡（HBM 读，峰值 4000 的 96%） |
| device_local_write_sm | 31035 | 3879 GB/s/卡 |
| device_local_copy | 26817 | 3352 GB/s/卡（拷贝，读写各一次） |
| device_to_device_memcpy_read_ce | 22057 | 394 GB/s/对（56 对，单向 NVLink） |
| device_to_device_bidirectional_memcpy_read_ce_total | 43665 | 780 GB/s/对 |
| all_to_one_write_ce | 3196 | 400 GB/s/目标卡（入口上限） |
| host_to_device_memcpy_ce | 461 | 58 GB/s/卡（PCIe） |
| device_to_device_latency_sm | 46162 ns | 824 ns/对 |
| host_device_latency_sm | 9082 ns | 1135 ns/卡 |

## A1（nccl-tests all_reduce_perf，-g n 单线程）
见 `../a1/allreduce_us.csv`。α-β 拟合：TP2 10.5 µs / 283 GB/s，TP4 19.4 µs / 333 GB/s，TP8 39.1 µs / 440 GB/s（busbw）。
小消息延迟随卡数翻倍，是单线程依次发起的开销，不作为 collective_latency_ms。
