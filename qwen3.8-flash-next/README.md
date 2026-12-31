# qwen3.8-flash-next — 推理性能调优结果

- 模型: Qwen3.8-flash-next (W8A8, Qwen4Exp MoE, 512 experts / top-10)
- 硬件: Ascend A2, 8×910B1 (64GB), CANN 9.3.0
- 引擎: vllm-ascend v0.35.0rc1
- 部署: TP8 / DP1, 单实例, port 6004
- 测试: AISBench 16 格矩阵 (输入 2500/3500/5000 × 输出 25/50 × 并发 1/2/4/8)，repeat_rate=0.5 (每条请求约 50% 为共享前缀)
- 所有结果均为**启动参数调优**，未修改任何引擎或模型代码。

## 结果一览 (16 格几何平均)

| 结果 | 启动脚本 | TTFT (ms) | E2E (ms) | 说明 |
|---|---|---|---|---|
| 基线 | — | 1574 | 3464 | 原始启动参数 |
| t12 (2026-12-29) | `serve_qwen3.8-flash-next_w8a8_tp8_port6004.sh` | 1546 | 3234 | 3 项启动参数 |
| **nopc (2026-12-31, 当前最优)** | `serve_qwen3.8-flash-next_w8a8_tp8_port6004_nopc.sh` | **862 / 802** | **2215 / 2109** | t12 + 关闭前缀缓存，两次完整测量 |

E2E 为 AISBench 直接测量的单条请求端到端延迟 (E2EL) 的几何平均。nopc 一栏的两个数值分别是第 1 次和第 2 次完整测量的结果。t12 一栏的 E2E 是按 TTFT + TPOT×输出长度估算的，与 nopc 的口径略有不同。

---

## 当前最优: nopc (t12 + 关闭前缀缓存)

启动脚本: `serve_qwen3.8-flash-next_w8a8_tp8_port6004_nopc.sh`

相对 t12 的唯一改动: `--enable-prefix-caching` 改为 `--no-enable-prefix-caching`。没有传入 `--block-size`；KV 缓存的块大小 (注意力页 512 token、索引器块 128 token) 由引擎根据模型自动设置，t12 上也是如此。

### 原因

用 profiler 采集单独一条约 3200 token 的请求并统计模型调用次数 (模型 48 层，每次完整 forward 对应 48 次 MoE 分组矩阵乘):

| 配置 | 完整 forward 次数 | 单条请求 TTFT |
|---|---|---|
| t12 (开启前缀缓存) | 2 次 | 917~938 ms |
| t12 关闭 MTP 投机解码 | 2 次 | — |
| 关闭前缀缓存 | 1 次 | 561~608 ms |

开启前缀缓存时，每条新请求的 prefill 会完整执行两遍。关闭前缀缓存后只执行一遍。该现象与 MTP 投机解码、异步调度均无关 (分别关闭后仍出现或 TTFT 不变)。引擎为何在开启缓存时执行两遍，尚未查清。

### 性能 (AISBench 16 格, repeat_rate=0.5)

逐格明细: `perf_matrix_rr0.5_nopc_run1.csv`, `perf_matrix_rr0.5_nopc_run2.csv`

| 指标 | t12 | nopc 第 1 次 | nopc 第 2 次 |
|---|---|---|---|
| TTFT 几何平均 (ms) | 1546 | 862 | 802 |
| TPOT 几何平均 (ms) | 38.1 | 31.6 | 30.6 |
| E2E 几何平均 (ms, 实测 E2EL) | — | 2215 | 2109 |
| 成功请求 / 总请求 | — | 616 / 616 | 616 / 616 |

两次测量中，16 格的 TTFT 全部低于 t12，没有例外。按输入长度看 TTFT 几何平均:

| 输入 tokens | t12 | nopc 第 1 次 | nopc 第 2 次 |
|---|---|---|---|
| 2552 | 1444 | 775 | 742 |
| 3552 | 1617 | 909 | 852 |
| 5052 | 1694 | 1008 | 879 |

单格数值在两次测量之间的波动可达约 20%，整体几何平均的波动约为 7%。

### 精度

在 nopc 和 t12 两种配置上分别做了同一组长输入问答 (18 道算术、16 道常识、32 道从约 1200~3500 token 的文本中查找信息)，共 66 道。两种配置的回答逐题一致: 65 道按自动核对规则判定为正确，另外 1 道 ("巴西的首都") 两种配置都回答 `Brasília`，与标准答案 `Brasilia` 仅差重音符号。在这组题目上，关闭前缀缓存没有造成精度差异。这是一组抽样测试，不是完整的精度评测。

### 代价

关闭前缀缓存后，相同的前缀每次都会重新计算。如果业务中大量请求重复使用同一段很长的前缀，会失去缓存带来的收益。在本测试矩阵下，这部分损失小于重复 prefill 的代价。

---

## 历史结果: t12

启动脚本: `serve_qwen3.8-flash-next_w8a8_tp8_port6004.sh`

关键调优 (相对基线):
- `--max-num-batched-tokens 32768` (基线 4096)
- `--additional-config ... "ascend_fusion_config":{"fusion_ops_gmmswigluquant":true}` (MoE 分组 GEMM+SwiGLU 融合)
- `--additional-config ... "enable_prefill_mc2":true` (prefill 融合通信)
- MTP 投机解码 `num_speculative_tokens=3`, TP8, gpu-mem 0.93, cudagraph FULL_DECODE_ONLY

| 指标 | 基线 | t12 | 提升 |
|---|---|---|---|
| E2E 延迟 (ms, 估算) | 3464 | **3234** | -6.6% |
| TPOT (ms) | 41.6 | **38.1** | -8.5% |
| TTFT (ms) | 1574 | **1546** | -1.8% |

逐格明细见 `perf_matrix_rr0.5_t12.csv`。

## 数据说明

- nopc 的两份表格: 平均输入/输出 Tokens、并发数、总请求数、成功率、输入/输出/总 Token 吞吐率、TTFT/TPOT/E2E 的平均值与 P90、总耗时、QPS、QPM、测试时间均取自 AISBench 原始记录。
- Min/Max/Median/P75/P99: AISBench 未记录这些统计量，留空。
- t12 的表格: 只有部分列有数据，因为当时的原始记录没有完整保留。
- "系统并发数"为实际达到的并发数。
