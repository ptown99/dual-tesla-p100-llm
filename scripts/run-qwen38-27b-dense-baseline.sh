#!/usr/bin/env bash
# Direct CLI runner for Qwen 3.8 27B Dense Baseline (No MTP) on Dual Tesla P100 (sm_60)
# Enforces hardware safety limits and active kernel optimizations.
set -euo pipefail

LLAMA_DIR="${1:-/opt/p100-llama-cpp/llama.cpp}"
MODEL_PATH="${2:-/opt/models/phase4/Qwen3.8-27B-UD-IQ4_XS.gguf}"

# 1. Hardware Safety Invariant: Quadro M2000 (GPU 0) strictly display-only (<25W)
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=1,2

# 2. Host Affinity & Real-time Priority
export GOMP_CPU_AFFINITY=0,1,2,3

# 3. Kernel & Engine Environment Levers
export GGML_CUDA_GRAPHS_PRE_VOLTA=0
export GP100_GDN_FP16=1
export P60_MEGA_BLOCKS_PER_SM=2
export GGML_CUDA_FORCE_MMQ=1

echo "========================================================================"
echo "Starting Qwen 3.8 27B Dense Baseline Server (No Speculative Decoding)"
echo "CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"
echo "Model: $MODEL_PATH"
echo "Occupancy: 2 Blocks/SM (50% SM capacity via P60_MEGA_BLOCKS_PER_SM=2)"
echo "GDN Math: Native FP16 half2 (GP100_GDN_FP16=1)"
echo "Quantization: UD-IQ4_XS (0 quants below Q4) with Q8_0 KV Cache"
echo "========================================================================"

exec "$LLAMA_DIR/build/bin/llama-server" \
  --model "$MODEL_PATH" \
  --alias mae-engineering-tutor-dense \
  --fit off \
  --host 0.0.0.0 --port 8002 \
  -sm tensor \
  -ngl 999 \
  -fa on \
  -c 262144 \
  -ctk q8_0 -ctv q8_0 \
  -b 32768 -ub 512 -np 1 \
  --cache-prompt --cache-reuse 64 \
  --jinja --temp 0.0 --top-k 20 --top-p 1.0 --min-p 0.0 \
  --threads 2 --threads-batch 4 \
  --prio 2 --prio-batch 2 \
  --poll 100 --poll-batch 1 \
  --cache-ram 0 \
  --no-cache-idle-slots \
  --cont-batching
