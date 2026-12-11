# Patching models for the Tesla P100 (GP100) on this homelab

Written 2026-12-05 for agents and people adding or speeding up a model. Start here.

| File | What is in it |
|---|---|
| `README.md` | Safety rules, which build to use, how the patches work, step-by-step playbooks, traps |
| `S2-PRO.md` | The S2 Pro speech model work: every change, why, how it was measured |
| `KERNELS.md` | File-and-line reference for the custom llama.cpp CUDA kernels and fusions |
| `BUILDS.md` | Every build tree, which service uses which, how the model router works |
| `PRIOR-WORK.md` | Index of the older P100 notes on this machine and what they measured |
| `patches/` | The S2 Pro changes as diffs |

> **Updated 2026-12-07:** See `KERNELS.md` §14 for the verified `tile_q8_0_direct`, `shinbunbun`, `mmq-gp100-moe` (`Q4_0`/`Q4_1` `FP16x2`), chunked `FP16` P2P AllReduce, and `fattn-sparse-gp100` additions in `curated-tokenweave`, and `BUILDS.md` for updated `gptoss-20b-fast`/`swarm` and `qwen38-27b-swarm` unit configs.

Confidence: `S2-PRO.md` comes from work done and measured directly. `KERNELS.md`, `BUILDS.md` and
`PRIOR-WORK.md` were compiled by reading code and notes; speed claims in them were not re-measured.

## 1. Safety rules

1. **Never run anything on the Quadro M2000** (GPU 0 in PCI order). It sits on PCIe x4 with a 25 W
   limit, and loading it can power-fail the machine. Start every GPU command with
   `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2` (or `1`, or `2`).
2. **Other people use this machine.** Check `nvidia-smi` first. Don't stop or restart services, edit
   unit files or the router, or install system packages without the owner's OK.
3. **Any request to the router (port 8001) can swap models.** An unknown model name falls back to
   the 35B MoE and stops whatever else is loaded. Test against a backend port directly, or use an
   exact alias such as `gptoss-fast`.
4. **Don't edit the shared build trees in place.** Services run from them. Copy the tree under
   `/mnt/vault` and work there (`/` has little free space).
5. **Cap output length in every test** (`-max-tokens`, `-n`). A runaway generation has filled a GPU.
6. Back up a file before patching it.

## 2. The machine

- 2x Tesla P100 16 GB (GP100, compute capability 6.0), PCIe 3.0 x16, no NVLink. Peer-to-peer works.
- Xeon E5-2623 v3 (8 threads), 15 GB RAM. Host-side work is slow, so CPU overhead shows up.
- Driver 550, CUDA 12.4 (`nvcc` 12.4.131), host compiler `g++-13`. `nvprof` is at `/usr/bin/nvprof`.

What GP100 lacks and has (this drives every kernel choice):

| Fact | Consequence |
|---|---|
| No `__dp4a` (that arrived with sm_61) | Stock quantized kernels are limited by instruction issue, not memory |
| No tensor cores | No wmma, BF16 or FP8 tricks from newer cards apply |
| Full-rate FP16 (`half2`) | Dequantize to fp16 and use `half2` fused multiply-add; keep the accumulator in fp32 |
| HBM2, about 600 GB/s achievable per card (older notes) | Decoding is mostly bounded by reading the weights once per token |
| Shifts and PRMT are half rate | Count them double when estimating a kernel |
| 48 KB shared memory per block | Staging activations and tables there is the main trick, within this budget |

## 3. Which build to start from

| Tree | Used for | Notes |
|---|---|---|
| `/opt/p100-llama-experimental/llama.cpp-curated-tokenweave` (`build-p100`) | 13 services (GPT-OSS, Qwen 4B and 3.8 27B, Sage, Nemotron Nano) | **Best starting point.** GP100 matrix-vector kernels, fusions, tensor parallel, P2P AllReduce |
| `/opt/llama.cpp` | 18 services | Upstream master plus uncommitted GP100 files |
| `/opt/p100-llama-cpp/llama.cpp` | 16 services | Patch series; patches also in `/opt/p100-llama-cpp/patches` |
| `/opt/llama.cpp-p100` (`build-nccl`) | 2 services | Kmic-68 fork; has the best written measurements (`p100-docs/`) |
| `/opt/pxa/pxa-v4.0.4` | 3 services (the 35B MoE) | Binary only, no source |

The curated-tokenweave tree has **uncommitted and untracked source files that are compiled into the
binary**. A `git clone` or checkout of HEAD will not reproduce it. Copy the whole directory.

Build it (from your copy):

```sh
cmake -B build-p100 -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=60 \
  -DCMAKE_CUDA_HOST_COMPILER=g++-13 -DGGML_CUDA_NCCL=ON -DGGML_CUDA_GRAPHS=ON
nice cmake --build build-p100 --parallel 4
```

- **Build for architecture 60 only.** Adding a second architecture silently turns off the Pascal
  tuning in `mmvq.cu`.
- After editing a `.cuh`, `touch` the files that include it; template instances can stay stale.
- A copied build can load another tree's `.so` through RUNPATH. Check with `ldd`, or set
  `LD_LIBRARY_PATH` to your build's `bin`.
- The CUDA library is loaded into each card's VRAM, so many new template instances cost context.

## 4. How the patches work

### 4.1 GP100 matrix-vector kernels (the biggest llama.cpp win)

One token of decoding is a stack of matrix-times-vector products with quantized weights. Stock
ggml quantizes the activation to int8 and leans on `__dp4a`, which GP100 must emulate.
`mmvq-gp100.cu` replaces that path:

1. `gp100_prep_act` converts the activation to fp16 once and caches it for the other matrices that
   read the same vector.
2. The kernel unpacks weights to `half2`, multiplies with the staged activation, and accumulates in
   fp32.
3. Rows per warp and per-type variants were picked by measurement (override: `GP100_RMAP`).

It is used only if `ggml_cuda_gp100_mmvq_supported()` says yes: quant type in its list (Q3_K,
Q4_0, Q4_K, Q5_K, Q6_K, Q8_0, IQ2_*, IQ3_*, IQ4_*), row length divisible by 256, F32 in and out,
no `MUL_MAT_ID` (MoE experts), limited column counts. Anything else quietly takes the generic
kernel. **Always profile to confirm which kernel ran.**

### 4.2 Graph fusion

`ggml_cuda_try_fuse()` in `ggml-cuda.cu` matches runs of nodes and replaces them with one kernel:
gate + up + SwiGLU, RMSNorm x weight, RMSNorm + RoPE + cache write, some gated-delta-net and conv
chains, and (for Qwen 3.8 27B shapes) a whole-FFN "megakernel".

A fusion can also make things slower: if the fused shape is one the GP100 kernel refuses, ggml runs
the **generic** fused kernel instead of the fast plain one. This happened with `MUL_MAT + ADD` on
Q6_K weights (77 us against about 55 us per call). The fix is in `patches/s2-ggml.patch`.

### 4.3 Tensor parallel across the two cards

The ggml "meta" backend presents two GPUs as one. A callback gives every tensor a split: rows
(axis 0 or 1), or mirrored. Matrices split by output rows give each card part of the result; those
split by input columns give partial sums that need an AllReduce.

- llama.cpp: `-sm tensor`. The rules are name regexes in `llama_meta_device_get_split_state()`
  (`src/llama-model.cpp`). It requires flash attention. Some architectures are denied in
  `llm_arch_supports_sm_tensor()` (`src/llama-arch.cpp`).
- Own engine: pass your own callback to `ggml_backend_meta_device()` (see `S2-PRO.md`).
- `allreduce-p2p.cuh` does a direct GPU-to-GPU AllReduce for exactly two cards;
  `GGML_CUDA_P2P_AR_FP16=1` sends fp16 over the wire. Older notes found NCCL or the generic internal
  path depend on the case, so measure.

Expect modest speedups for single-token decoding. Each card does half the math, but every step adds
syncs and many small kernel launches. For S2, two cards cut main-model time about 15 to 30 percent.
Its main benefit can be fitting a larger model or context.

### 4.4 CUDA graphs on Pascal

Upstream disables them below Volta. `GGML_CUDA_GRAPHS_PRE_VOLTA=N` turns them on, and has two
meanings at once: any nonzero value enables graphs, and graphs containing a `MUL_MAT` with more
than N columns are skipped. The units use 1, 3 or 8.

A graph is only captured if it is **reused unchanged**: same node data addresses and shapes. Code
that rebuilds the graph each step, or bakes the position into a view offset, never benefits.
Measured effect here is small or none for single-card decoding; for S2 the gain from reuse was in
skipping graph build and allocation on the host.

### 4.5 Attention

Flash attention (`-fa on`) is needed for tensor parallel. The curated tree also has a pre-Volta
cuBLAS GEMM attention path for long prefill (`GGML_CUDA_FA_GEMM`). `FAST_FP16` accumulation must stay
off on sm_60 (overflow); the macro is defined there, so new code needs an explicit
`__CUDA_ARCH__ != 600` guard.

Environment variables, with defaults, are listed in `KERNELS.md` section 9. Some are presence-only:
setting them to `0` still switches them on (for example `GGML_CUDA_GP100_MOE`,
`GGML_CUDA_GP100_MMVQ_DISABLE`).

## 5. Playbook: a new model that llama.cpp already supports

1. **Check the file.** List its tensor types and shapes. Are the types in the GP100 kernel list? Are
   row lengths divisible by 256? Prefer a quant that has a kernel over a smaller one that doesn't.
2. **Get a baseline** with the existing curated-tokenweave binary: `-ngl 99 -fa on -sm tensor`, a
   quantized KV cache (`-ctk q8_0 -ctv q8_0`), `GGML_CUDA_GRAPHS_PRE_VOLTA`, and
   `GGML_CUDA_P2P_AR_FP16=1`. Compare with `-sm layer` and one card. Use at least a few hundred
   generated tokens.
3. **Check tensor split rules** if `-sm tensor` fails or asserts: add name rules for the new
   tensors, and check the architecture isn't denied.
4. **Profile**: `nvprof --log-file p.txt <command>`. Read the kernel table. Names starting `gp100_`
   are the fast paths; `mul_mat_vec_q<...>`, `mul_mat_q`, or large `cpy`/`dequantize` entries are
   the targets. Divide time by calls to compare kernels.
5. **Fix in this order**, cheapest first:
   - flags and environment variables;
   - a fusion that sends work to a generic kernel (restrict the fusion);
   - a quant type or column count that is rejected (extend the support function, only if the kernel
     handles it);
   - a new kernel or fusion matcher (see `KERNELS.md` section 13 for the places to touch).
6. **Put new behaviour behind an environment variable** so one binary can be A/B tested.
7. **Verify correctness, then speed** (section 8).
8. **Only after the owner's OK**: add a systemd unit and a router entry (`MODELS` in
   `/opt/cluster-router/router.py`: `service`, `port` 8002/8003/8004, `aliases`, `context_tokens`).

## 6. Playbook: a model with its own ggml engine (not llama.cpp)

This is what was done for S2 Pro; `S2-PRO.md` has the detail.

1. Build it as it is and measure per stage with timers.
2. Swap its bundled `ggml` directory for the patched one (copy of curated-tokenweave's). Rebuild with
   the flags above. Re-apply any ggml patches the project carried, and **re-time every stage**: one
   unrelated kernel became 5x slower after the swap.
3. Move everything per-step onto the GPU (output head, norms, embeddings).
4. Use flash attention and a KV cache for every transformer in it, including small side decoders.
5. Make the step graph reusable: positions and cache slots as input tensors, cache writes with
   `ggml_set_rows`, a padded KV length with a mask; build once per length bucket with its own
   scheduler, mark inputs with `ggml_set_input` and outputs with `ggml_set_output`.
6. Add tensor parallel with the meta backend, if it still helps after the above.
7. Check the non-transformer parts (codec, vocoder, sampler); they can dominate.

## 7. Traps

- Env var changes behaviour silently; check the log for the line saying the path is active.
- Meta backend asserts: no explicit `ggml_repeat` on split tensors (use broadcasting), attention
  masks must be mirrored and F16 here, `set_rows` needs the cache split on a dimension other than 1.
- Check that your loader and the project's loader are the same one; S2's pipeline has its own, so
  setup added to the model loader never ran.
- A KV cache that skips the first position still produces plausible output. Only a token-level
  comparison caught it.
- `test-backend-ops` can pass while real inference gives NaN, and it cannot see races between GPUs
  (older notes). `perf` mode skips large cases when VRAM is occupied and still says passed.
- The curated build has tests switched off (`LLAMA_BUILD_TESTS=OFF`); configure a second build
  directory with `-DLLAMA_BUILD_TESTS=ON` to get `test-backend-ops`.
- A faster standalone kernel can be slower inside the model. Rank variants in the real workload.
- A crashing server can write a multi-GB core file and fill `/`. Use `ulimit -c 0`.

## 8. How to verify a change

1. **Same output.** Greedy decoding against the unpatched build is not bit-exact on GPUs, so compare
   token by token with the earlier tokens forced (teacher forcing) and count agreement. First run the
   old build against itself to learn the noise floor.
2. **Kernel changes:** `test-backend-ops -o MUL_MAT -p <filter>`, then the full suite. The GP100
   block of cases is near line 9166 of `tests/test-backend-ops.cpp`; add yours there.
3. **Numerical gate** for llama.cpp models: perplexity on a fixed text, same file every time
   (see `PRIOR-WORK.md`, section 3).
4. **Speed:** same prompt and length, warm cards, alternate A and B, repeat. Note clocks and power
   cap. Report which build, commit and flags.

## 9. Found while writing this (not changed)

- **Three unit files have a shell command pasted in front of `[Unit]`**:
  `llama-gptoss-20b-fast`, `llama-gptoss-20b-swarm`, `llama-qwen38-27b-swarm`. systemd ignores the
  affected lines ("Assignment outside of section"), so their `Description=` and `After=` ordering are
  lost.
- **The reduced draft vocabulary setting does nothing in curated-tokenweave.**
  `build_draft_head` is declared in `src/llama-model.h` but defined nowhere, so
  `LLAMA_MTP_DRAFT_VOCAB` (set by some units) has no effect there.
- `tools/server/server-context.cpp` in that tree has debug timing left enabled.
