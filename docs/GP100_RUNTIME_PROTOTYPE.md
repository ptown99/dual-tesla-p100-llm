# Qwen3.8-27B GP100 Runtime Prototype

## Goal

Prototype a decode path specialized for the homelab's dual Tesla P100 (GP100, `sm_60`) while preserving the Qwen3.8-27B Q4_0 weights and Q8_0 K/V cache. The performance acceptance case is a 38,960-token prompt and 512 sampled tokens at temperature 1.0, with a target of at least 45 t/s. The existing curated-tokenweave worktree is intentionally left separate and dirty.

## Isolated starting point

This directory is a copy of `/opt/p100-llama-experimental/llama.cpp-curated-tokenweave` as of 2026-12-08, including its existing source modifications and build artifacts. It starts at the same git HEAD and retains the copied WIP/backups, but future prototype edits belong only here. Do not copy changes back to the original until a measured improvement and correctness gate pass.

The copied `build-p100/CMakeCache.txt` still names the original source directory. Do not run Ninja from `build-p100`; create an independent `build-runtime` tree as described in [`GP100_FRAMEWORK_BUILD_PLAN.md`](GP100_FRAMEWORK_BUILD_PLAN.md).

## Measured baseline and current ceiling

- Exact prompt length: 38,960 tokens; output: 512 tokens; request temperature: 1.0; fixed seed 42.
- Q8_0 tile path enabled: 31.48 t/s (16.23 s decode).
- Same build and request with `GGML_CUDA_FA_TILE_Q8_0=0`: 29.56 t/s (17.29 s), a 6.5% loss.
- During tile-enabled decode, both P100s remain around 96-97% SM and 48-49% `nvidia-smi dmon mem`; the disabled baseline was 56-57% memory-controller activity. Attention work is lower, but the remaining decode is dominated by the model trunk, not long-context attention.
- MTP at temperature 1.0 with CPU draft sampling: 27.73 t/s and 56.9% acceptance. The tensor-split backend-sampling path currently asserts at `ggml-backend-meta.cpp:543`; do not use temp-0 MTP results to tune this prototype.
- Runtime sweeps have not improved the baseline: P60 megakernel on, P2P alternatives, graph optimization, and tested RMAP changes were neutral or slower.

## Correctness evidence

The Q8_0 direct tile path now handles single-token GQA-6 decode and unaligned KV tails. `test-backend-ops` passes at KV=32,768 and KV=38,960 for head size 256, GQA-6, batch 1. Compute Sanitizer memcheck on KV=38,960 reports 0 errors.

## Prototype rules

1. Keep Q4_0 weights, Q8_0 KV, dual-GPU tensor split, and temperature 1.0 fixed unless the user changes that policy.
2. Start with a low-level benchmark for one change, then run backend correctness and sanitizer checks before model-level timing.
3. Optimize the measured decode path; do not chase `mem%` by increasing memory traffic.
4. Keep each experiment behind an opt-in flag until the full 38,960/512 benchmark shows a repeatable gain with correct output.
5. Do not alter systemd units or start the production model service as part of prototype work. Keep RAG services untouched.

## Next implementation milestone

Inventory the actual Qwen3.8-27B graph and per-token tensor shapes in this snapshot; then prototype a P100-specialized fused decode kernel for the dominant Q4_0 MMVQ/FFN segment. Keep GGUF/tokenizer/model loading from llama.cpp for the first prototype so work focuses on the decode kernel and does not duplicate unrelated infrastructure. Compare against the exact baseline above. Only consider replacing more of the runtime after a kernel-level path demonstrates a substantial, validated gain.
