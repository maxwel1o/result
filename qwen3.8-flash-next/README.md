# qwen3.8-flash-next — 推理性能调优结果

- 模型: Qwen3.8-flash-next (W8A8, Qwen4Exp MoE, 512 experts / top-10)
- 硬件: Ascend A2, 8×910B1 (64GB), CANN 9.3.0
- 引擎: vllm-ascend v0.35.0rc1
- 部署: TP8 / DP1, 单实例, port 6004
- 测试: AISBench 16 格矩阵 (输入 2500/3500/5000 × 输出 25/50 × 并发 1/2/4/8)，repeat_rate=0.5 (约 50% 共享前缀), prefix-cache 命中 40.5%
- 测试日期: 2026-12-29

## 最优配置 (t12)

启动脚本: `serve_qwen3.8-flash-next_w8a8_tp8_port6004.sh`

关键调优 (相对基线):
- `--max-num-batched-tokens 32768` (基线 4096)
- `--additional-config ... "ascend_fusion_config":{"fusion_ops_gmmswigluquant":true}` (MoE 分组 GEMM+SwiGLU 融合)
- `--additional-config ... "enable_prefill_mc2":true` (prefill 融合通信)
- MTP 投机解码 `num_speculative_tokens=3`, TP8, gpu-mem 0.93, cudagraph FULL_DECODE_ONLY

## 性能汇总 (16 格几何平均)

| 指标 | 基线 | 最优(t12) | 提升 |
|---|---|---|---|
| E2E 延迟 (ms) | 3464 | **3234** | -6.6% |
| TPOT (ms) | 41.6 | **38.1** | -8.5% |
| TTFT (ms) | 1574 | **1546** | -1.8% |

逐格明细见 `perf_matrix_rr0.5_t12.csv`。

## 数据说明
- 表中 Average TTFT/TPOT/E2E 与输出吞吐率为实测值; Min/Max/Median/P75/P90/P99、总请求数、成功率、总耗时、QPS/QPM 等因原始明细未留存, 留空。
- 长输入高并发格改善最大 (如 5052/50/cc8 E2E -27%)。
