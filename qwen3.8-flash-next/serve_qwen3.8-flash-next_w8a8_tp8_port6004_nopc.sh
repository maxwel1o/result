#!/bin/bash
# Qwen3.8-flash-next (W8A8) on vLLM-Ascend v0.35.0rc1, Ascend 910B1 x8 (TP8), port 6004.
# Optimized launch script, result "nopc" (2026-12-31): t12 config with prefix caching DISABLED.
# Changes vs the original baseline: --max-num-batched-tokens 32768, --no-enable-prefix-caching,
# additional_config: fusion_ops_gmmswigluquant=true, enable_prefill_mc2=true.
set -e
source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || true
source /usr/local/Ascend/nnal/atb/set_env.sh --cxx_abi=1 2>/dev/null || true
mkdir -p /data/rsi_qwen38
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export VLLM_ENGINE_READY_TIMEOUT_S=4800
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=1
export TASK_QUEUE_ENABLE=1
export HCCL_BUFFSIZE=1024
export HCCL_OP_EXPANSION_MODE=AIV
export PYTHONUNBUFFERED=1
exec vllm serve /data/Qwen3.8-flash-w8a8 \
    --host 0.0.0.0 \
    --served-model-name qwen3.8-flash-next \
    --trust-remote-code \
    --quantization ascend \
    --tensor-parallel-size 8 \
    --data-parallel-size 1 \
    --max-model-len 131072 \
    --max-num-seqs 8 \
    --max-num-batched-tokens 32768 \
    --gpu-memory-utilization 0.93 \
    --no-enable-prefix-caching \
    --async-scheduling \
    --distributed-executor-backend mp \
    --api-server-count 1 \
    --enable-auto-tool-choice \
    --tool-call-parser qwen3_xml \
    --reasoning-parser qwen3 \
    --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
    --speculative-config '{"enforce_eager":false,"method":"qwen3_5_mtp","num_speculative_tokens":3}' \
    --additional-config '{"ascend_compilation_config":{"enable_npugraph_ex":true,"fuse_muls_add":true},"ascend_fusion_config":{"fusion_ops_gmmswigluquant":true},"enable_cpu_binding":true,"enable_flashcomm1":true,"enable_fused_mc2":0,"enable_prefill_mc2":true,"multistream_overlap_shared_expert":true,"weight_nz_mode":2}' \
    --port 6004
