# Builds, services and the model router

> Compiled on 2026-12-05 by a helper agent that only read files and ran nothing. Only the main points in
> README.md were spot-checked. Line numbers drift, so search by function name. Paths are on the homelab.

### Build tree labels used below
- **A** = `/opt/llama.cpp/build/bin/llama-server`
- **B** = `/opt/llama.cpp-p100/build-nccl/bin/llama-server`
- **C** = `/opt/p100-llama-cpp/llama.cpp/build/bin/llama-server`
- **D** = `/opt/p100-llama-experimental/llama.cpp-curated-tokenweave/build-p100/bin/llama-server`
- **E** = `/opt/pxa/pxa-v4.0.4/bin/llama-server`

## 1. Service table (`/etc/systemd/system/llama-*.service`, 52 units)

Columns: `sm` is `-sm` or `--split-mode`. `-` means the flag does not appear in the unit. `fa` is flash-attn. `ctk/ctv` is the KV cache type. `np` is parallel slots. `ub` is ubatch. Environment lines are the notable ones only. Every unit sets `CUDA_DEVICE_ORDER=PCI_BUS_ID` and `GOMP_CPU_AFFINITY`, which are omitted below. Names are shortened by dropping the `llama-` prefix and `.service` suffix.

| unit | tree | model (basename or blob) | sm | fa | ctk/ctv | np | ctx | ub | spec | notable env / notes |
|---|---|---|---|---|---|---|---|---|---|---|
| deepseek14b-longctx | A | ollama blob, R1-Distill 14B | layer | on | q8/q4 | - | 131072 | 512 | draft 1.5B, n-max 12 | CUDA 1,2 |
| deepseek14b | A | same blob | layer | on | q8/q4 | - | 32768 | 512 | draft 1.5B | CUDA 1 |
| embed | A | bge-m3-Q8_0 | - | - | - | - | 8192 | 2048 | `--embedding` | CUDA 1; LD_LIBRARY_PATH; PROTECTED |
| gemma2-longctx | A | ollama blob, gemma2 9B | layer | on | q8/q8 | - | 98304 | 512 | none | CUDA 1,2 |
| gemma2 | A | same | layer | on | q8/q4 | - | 65536 | 512 | none | CUDA 1 |
| gemma4-26b-fp16 | C | gemma-4-26B-A4B Q4_K_M | tensor | 1 | f16/f16 | 1 | 65536 | 512 | none | CUDA 1,2; GGML_CUDA_P2P=1; NCCL_P2P_LEVEL=SYS; Restart=no |
| gemma4-26b-moe | C | same | tensor | 1 | q4/q4 | 1 | 131072 | 512 | none | same env |
| gemma4-31b-fp16 | A | gemma-4-31B Q4_K_M + mmproj | tensor | on | f16/f16 | 1 | 65536 | 512 | none | `--fit off`; CUDA 1,2 |
| gemma4-31b | A | same | tensor | on | q4/q4 | 1 | 131072 | 512 | none | CUDA 1,2 |
| gemma4 | A | ollama blob, gemma4 31B + mmproj | layer | on | q8/q4 | - | 65536 | 512 | none | CUDA 1,2 |
| gptoss-20b-fast | D | gpt-oss-20b MXFP4 | tensor | on | q8/q8 | 1 | 131072 | 4096 | none | `-b 16384`; `GGML_CUDA_GRAPHS_PRE_VOLTA=0`; `GGML_CUDA_P2P_AR_FP16=1` (updated 2026-12-07 from `/opt/llama.cpp`) |
| gptoss-20b-swarm | D | same | tensor | on | f16/f16 | 1 | 131072 | 2048 | none | `GGML_CUDA_GRAPHS_PRE_VOLTA=0`; `GGML_CUDA_P2P_AR_FP16=1` (stray line fixed 2026-12-07) |
| k2-horizon-3b | D | Qwen3.5-4B Q4_K_M | tensor | on | f16/f16 | 4 (kv-unified) | 73728 | 2048 | none | port 8003; GRAPHS_PRE_VOLTA=8; P2P_AR_FP16=1; GP100_GDN_FP16=1; GP100_CONV_FP16=1 |
| k2-horizon-7b | A | K2-Horizon-7B Q4_0 | tensor | on | f16/f16 | 1 | 98304 | 2048 | `--spec-type none`; `-sps 0.10` | P2P_AR_FP16=1 |
| mixtral | A | ollama blob, Mixtral 8x7B | layer | on | q8/q4 | - | 32768 | 512 | none | CUDA 1,2 |
| nemotron-3-nano | D | Nemotron-3-Nano-30B-A3B UD-Q4_K_XL | layer | on | q8/q8 | 4 (kv-unified) | 262144 | 1024 | none | `-b 4096`; GRAPHS_PRE_VOLTA=1; P2P_AR_FP16; GP100_GDN_FP16; GP100_CONV_FP16 |
| nemotron-49b-fp16 | C | Nemotron-Super-49B IQ4_XS + Llama-3.2-1B draft | layer | on | f16/f16 (draft f16) | - | 12288 | 512 | draft n-max 6, p-min 0.2 | `--tensor-split 30,50`; GGML_CUDA_P2P=1; NCCL_P2P_LEVEL=SYS; `--fit off`; Restart=no |
| nemotron-49b | C | same | layer | on | q4_0/q4_0 | - | 24576 | 512 | same | same env |
| phi4-longctx | B | Phi-4-reasoning-plus Q4_K_M | tensor | 1 | q4/q4 | - | 163840 (yarn 8.0, orig 16384) | 512 | `spec-draft-n-max 8`, no draft model | GGML_CUDA_P2P=1; GRAPHS_PRE_VOLTA=3; NCCL_P2P_LEVEL=SYS |
| phi4-reasoning-fp16 | C | same | tensor | on | f16/f16 | - | 32768 | 2048 | lookup-cache; n-max 6 | GRAPHS_PRE_VOLTA=3; Restart=no |
| phi4-reasoning-plus | C | same | tensor | on | q4/q4 | - | 131072 | 2048 | lookup-cache; n-max 6 | GRAPHS_PRE_VOLTA=3; Restart=no |
| phi4 | A | ollama blob, phi-4 | - | on | q8/q4 | - | 65536 | - | lookup-cache | `--rope-scaling yarn 4.0`; CUDA 1 |
| qwen14b-longctx | A | ollama blob, Qwen2.5-Coder-14B | layer | on | q8/q4 | - | 131072 | 512 | draft 0.5B, n-max 12 | CUDA 1,2 |
| qwen14b | A | same | - | on | q8/q4 | - | 65536 | 512 | draft 0.5B | CUDA 1 |
| qwen3-14b-fp16 | C | Qwen3-14B Q4_K_M | tensor | on | f16/f16 | - | 32768 | - | draft Qwen3-0.6B, n-max 4 | GRAPHS_PRE_VOLTA=3 |
| qwen3-14b-longctx | B | same | tensor | 1 | q4/q4 | - | 196608 | - (`-ubd 64`) | draft 0.6B, n-max 8 | GGML_CUDA_P2P=1; GRAPHS_PRE_VOLTA=3; NCCL_P2P_LEVEL=SYS |
| qwen3-14b | C | same | tensor | on | q4/q4 | - | 131072 | - | draft 0.6B, n-max 4 | GRAPHS_PRE_VOLTA=3 |
| qwen3-30b-fp16 | C | Qwen3-30B-A3B-Instruct-2507 Q4_K_M | tensor | 1 | f16/f16 | 1 | 65536 | 512 | draft 0.6B, n-max 8 | P2P=1; GRAPHS_PRE_VOLTA=3; NCCL |
| qwen3-30b-moe | C | same | tensor | 1 | q4/q4 | 1 | 131072 | 512 | draft 0.6B, n-max 8 | same env |
| qwen35-4b-builder-384k | D | Qwen3.5-4B Q4_K_M | tensor | on | q8/q8 | 6 (kv-unified) | 327680 | 1024 | none | `-b 4096`; GOMP affinity 4-7; GRAPHS_PRE_VOLTA=8; P2P_AR_FP16; GP100_GDN/CONV_FP16 |
| qwen35-4b-builder | D | same | tensor | on | q8/q8 | 4 (kv-unified) | 32768 | 512 | none | same env minus GOMP |
| qwen3-80b-a3b | C | Qwen3-Next-80B-A3B UD-IQ3_XXS | tensor | 1 | q4/q4 | 1 | 32768 | 512 | none | `-ngl 44`; P2P=1; NCCL |
| qwen3-80b-fp16 | C | same | tensor | 1 | f16/f16 | 1 | 16384 | 512 | none | `-ngl 44`; P2P=1; NCCL |
| qwen38-1gpu | A | Qwen3.8-27B UD-IQ4_XS | - | on | q8/q4 | - | 32768 | - | `--spec-type draft-mtp`, n-max 2 | CUDA 1 only |
| qwen38-27b-dense | C | Qwen3.8-27B UD-IQ4_XS | tensor | on | q8/q8 | 1 | 262144 | 512 | none ("No MTP") | `-b 32768`; GP100_GDN_FP16=1; P60_MEGA_BLOCKS_PER_SM=2; GP100_RMAP |
| qwen38-27b-fast | D | Qwen3.8-27B-Q4_0 | tensor | on | q8/q8 | 2 | 131072 | 512 | `draft-mtp`, n-max 3, p-min 0.38; draft q8 | `-b 32768`; GRAPHS_PRE_VOLTA=8; GGML_CUDA_P60_MEGA=0; LLAMA_MTP_DRAFT_VOCAB; GP100_GDN/CONV_FP16; P2P_AR_FP16; GP100_RMAP; SPEC_DRAFT_P_* |
| qwen38-27b-fp16 | C | Qwen3.8-27B UD-IQ4_XS | tensor | on | f16/f16 | 1 | 134144 | 2048 | `draft-mtp`, n-max 4, p-min 0.2; draft f16 | GRAPHS_PRE_VOLTA=3; LLAMA_SPEC_SAMPLE_TEMP; LLAMA_SPEC_DRAFT_TOPK |
| qwen38-27b-np1 | D | Qwen3.8-27B-Q4_0 | tensor | on | q8/q8 | 1 | 200000 | 2084 | `draft-mtp`, n-max 3, p-min 0.38 | `-b 32768`; GRAPHS_PRE_VOLTA=8; P60_MEGA=0; same SPEC_DRAFT_* |
| qwen38-27b-swarm | D | Qwen3.8-27B-Q4_0 | tensor | on | q8/q8 | 1 | 131072 | 2048 | `draft-mtp`, n-max 3, p-min 0.38 | `GRAPHS_PRE_VOLTA=8`; `P2P_AR_FP16=1`; `GP100_GDN/CONV_FP16=1` (stray line fixed 2026-12-07) |
| qwen38-35b-256k-pure | E | Qwen3.8-35B-A3B Q4_K_M | layer | on | q4/q4 | 1 | 262144 | 2048 | `mtp:n_max=3,p_min=0.85`; ctx-checkpoints 96/1024 | `-b 32768`; EnvironmentFile `pxa-p100-moe35b-mtp.env`; LD_LIBRARY_PATH to pxa lib |
| qwen38-35b-256k | E | same | layer | on | q4/q4 | 1 | 262144 | 2048 | same | same |
| qwen38-35b-a3b | E | same | layer | on | q4/q4 | 2 | 65536 | 256 | `ngram-mod` + `mtp:n_max=2,p_min=0.85` | `-b 8192`; same env file |
| qwen38-35b-fp16 | A | Qwen3.8-35B-A3B Q4_K_M | tensor | on | f16/f16 | 1 | 65536 | 512 | none | CUDA only |
| qwen38-35b-tensor | D | Qwen3.8-35B-A3B | tensor | on | q8/q8 (draft) | - | 208000 | - | `draft-mtp`, n-max 3, p-min 0.0 | GRAPHS_PRE_VOLTA=8; P2P_AR_FP16; GP100_GDN/CONV_FP16 |
| qwen3-8b-anime | C | Qwen3-8B anime Q4_K_M | tensor | on | q4/q4 | - | 131072 | - | draft 0.6B, n-max 6 | GRAPHS_PRE_VOLTA=3 |
| qwen3-8b-fp16 | C | same | tensor | on | f16/f16 | - | 32768 | - | draft 0.6B, n-max 6 | GRAPHS_PRE_VOLTA=3 |
| qwen | A | ollama blob, Qwen3.8 27B + mmproj | layer | on | q8/q4 | - | 98304 | 512 | draft Qwen2.5-Coder-0.5B, n-max 12 | CUDA 1,2 |
| rerank | A | bge-reranker-v2-m3 Q8_0 | - | - | - | - | 8192 | 2048 | none | CUDA 2; PROTECTED |
| sage-a1.5 | D | Sage-A1.5 35B-A3B i1-Q4_K_M | tensor | on | q8/q8 | 5 (kv-unified) | 524288 | 1024 | none | `-b 4096`; GP100_GDN_FP16=0; GP100_CONV_FP16=1 |
| server | A | ollama blob, DeepSeek R1 32B + 1.5B draft | layer | on | q8/q4 | - | 49152 | 512 | draft n-max 12 | `--tensor-split 1,1` |
| worker-gpu1 | D | Qwen3.5-9B Q4_K_M | not captured | - | - | 3 slots | 160k/slot | - | not captured | port 8003; GRAPHS_PRE_VOLTA=8; P2P_AR_FP16. ExecStart was truncated in my read |
| worker-gpu2 | D | Qwen3.5-9B | - | - | - | - | - | - | not captured | port 8004; GGML_CUDA_P60_MMVQ=1; GRAPHS_PRE_VOLTA=8 |

Counts: A has 18 units, B has 2, C has 16, D has 13, E has 3.

Notes on the table:
- Unit files `llama-gptoss-20b-fast.service`, `llama-gptoss-20b-swarm.service` and `llama-qwen38-27b-swarm.service` each start with a shell line (`sudo systemctl daemon-reload && ...` or `sudo nano ...`) placed before `[Unit]`. systemd will not parse that as a valid unit. This is worth fixing or checking, and I did not run it.
- Restart policy varies. Several C and B units, plus the gemma4 and nemotron ones, use `Restart=no`.
- `worker-gpu1` and `worker-gpu2` were truncated by my read. Their full flags are not captured.

## 2. Build trees

| tree | git head | upstream base | tracked dirty / untracked | GP100 patch material | CMakeCache flags | binary |
|---|---|---|---|---|---|---|
| `/opt/llama.cpp` (A) | branch master, `d327bf1` (2026-10-24), origin ggml-org/llama.cpp | origin/master = HEAD, one commit in the local history | 8 / 9 | `ggml/src/ggml-cuda/mmvq-gp100.cu`, `.cuh`, `mmvq-gp100-hetero.inc`, `allreduce-p2p.cuh` (all untracked). Tracked edits to `mmq.cu`, `mmvq.cu`, `ggml-cuda.cu`, `fattn-*.cuh`, `common.cuh`, `ggml-backend-meta.cpp`, `tools/server/server-context.cpp` | arch 60; GGML_CUDA on; FA on; FORCE_MMQ **on**; GRAPHS on; NCCL on; F16 on; FA_ALL_QUANTS on; COMPRESSION speed; no host compiler set | `build/bin/llama-server`, Nov 24 20:39 |
| `/opt/llama.cpp-p100` (B) | branch p100-optimizations, `83a7f0839` (2026-11-01), origin Kmic-68 fork | origin/master = `972d2313b`; head is 12338 commits deep | 0 / 0 | `p100-handoff/` folder with many wip patches (for example `slack-mmvq.patch`, `u2-sass-launch.patch`). The `p100-handoff` tree is not inspected further | `build-nccl`: arch 60; NCCL **on**; FORCE_MMQ off; COMPRESSION size; LLAMA_OPENSSL on. `build-opt`: NCCL **off** | `build-nccl/bin/llama-server` Nov 3 04:33. `build-opt/bin/llama-server` Nov 3 03:25 |
| `/opt/p100-llama-cpp/llama.cpp` (C) | branch main, `dc5c644` (2026-10-16), origin and curated remote | Not identified in refs. Local patch-stack commits 0010 to 0018 sit on top. 23 commits total | 0 / 0 | Commit series "Add patches 0013 to 0018", GQA-6 FA tiles restricted to GP100 (`170eea6`), GP100 `mmvq-gp100.cu` / `.cuh` tracked. A parent repo `/opt/p100-llama-cpp/patches/` exists and was not listed | arch 60; host compiler **g++-13**; NCCL on; FA on; GRAPHS on; FORCE_MMQ off; PEER_MAX_BATCH_SIZE 128 | `build/bin/llama-server` Nov 19 01:08 |
| `/opt/p100-llama-experimental/llama.cpp-curated-tokenweave` (D) | branch `feat/untapped-levers-double-buffer-and-dynamic-kv`, `30c8cc9` (2026-11-18). No remote configured | Root commit "Base qr0n" (`0ccd9f2`), then patch commits. 27 commits | **14 / 43** | Modified `mmvq-gp100.cu`, `.cuh`, `mmvq-gp100-hetero.inc`, `allreduce-p2p.cuh`, `p60-mega-qwen27b-ffn.cu`, `.cuh`, `p60_qwen27b_ffn_matcher.inc`, `src/models/qwen35.cpp`, `qwen35moe.cpp`, `src/llama-model.h`, `common/sampling.cpp`, `common/speculative.cpp`. Many `.bak_*` backups. Also branches `feat/gp100-qwen27b-megakernel`, `feat/pascal-*`, `feat/tokenweave-fp16-p2p` | arch 60; host compiler **g++-13**; NCCL on; FA on; GRAPHS on; F16 on; LLAMA_BUILD_TESTS off | `build-p100/bin/llama-server` Dec 1 18:20 |
| `/opt/pxa/pxa-v4.0.4` (E) | not a git repo | Unknown | n/a | `bin/`, `lib/`, `lib-compat/`. Env file `/opt/pxa/pxa-p100-moe35b-mtp.env` carries PXA_* switches (for example `PXA_P60_MEGA`, `PXA_PXQN_*`, `PXA_SPEC_DEPTH_NMAX`). Values were not printed. `/opt/pxa/` also holds `pxa.tar.gz` (1.8 GB) and logs | No CMakeCache was checked | `bin/llama-server` 12.2 MB, Nov 6 14:10 (much larger than the other ~17.9 KB binaries) |
| `/opt/llama.cpp-p100-mega` | detached HEAD, `5e695d0e2` (2026-10-26), origin ggml-org | Not determined. Remote-tracking branches from 0cc4m are present | 1 / 9 | Untracked `p60-mega-*.cu` / `.cuh`, `p60-mega-gemma.*`, `p60_qwen27b_*.inc`, `mmvq-p60.cu`, `p60-moe-gemm.cu`, plus `.shinbunbun/patches/` (04 to 27) | arch 60; NCCL on; FA on; FA_QUANTS set; FORCE_MMQ off; LLAMA_CURL off | `build/bin/llama-server` Nov 4 00:43, **owned by root** |
| `/opt/llama.cpp-moe` | branch p100-moe, `4b355e02a` (2026-11-01), Kmic-68 fork | origin/master = `972d2313b` | 0 / 0 | `p100-handoff/` as for B | arch 60; NCCL on; FA_QUANTS all; GRAPHS on; FORCE_MMQ off | `build-opt/bin/llama-server` Nov 3 04:57 |
| `/opt/llama-kmic-p100` | branch p100-optimizations, `bbad6fc` (2026-11-06) | origin tracks the same commit. Commit message refers to an upstream merge `ca89968a2` | 0 / 0 | `ggml/src/ggml-cuda/p60-moe-gemm.cu` / `.cuh`; `p100-handoff/` | arch 60; **LLAMA_BUILD_SERVER off**; NCCL on; FA on | **no `llama-server` binary**. Only the build dir and lib files are present |

### Usage (what the units reference)
- Trees referenced by units: A (18 units), B (2), C (16), D (13), E (3).
- Trees **not referenced by any unit** (inference from the grep of unit files): `/opt/llama.cpp-p100-mega`, `/opt/llama.cpp-moe`, `/opt/llama-kmic-p100`, and `/opt/llama.cpp-p100/build-opt`.
- Trees that look **active** (inference): A, C, D, and B `build-nccl`. Their binaries are recent and their units are recent (several Dec 2 to Dec 5).
- Trees that look **stale or experimental** (inference): `llama-kmic-p100` (no server binary), `llama.cpp-moe`, `llama.cpp-p100-mega` (root-owned build, not referenced by any unit), and `build-opt` for B.
- Notable: tree A's working tree holds untracked GP100 mmvq files while its service binary is from Nov 24. I did not verify whether the built binary includes them.

## 3. Router registration (`/opt/cluster-router/router.py`, 2733 lines)

- **MODELS** dict starts at line 189. Each entry is keyed by canonical name (for example `"mae-qwen38-35b-tensor"` at line 197). Fields: `service` (systemd unit name), `name`, `description`, `categories`, `tags`, `aliases` (list), `context_tokens`, `port`. Optional `body` holds default request params that are merged in only when the caller does not supply them (dispatch around lines 2592-2596, example `body` blocks around 686, 714, 739).
- **Port to backend mapping** (`get_backend_url_for_model`, lines 1135-1142). Constants at lines 31-33: `BACKEND_URL_MAIN` = 8002, `BACKEND_URL_GPU1` = 8003, `BACKEND_URL_GPU2` = 8004. Any port other than 8003 or 8004 falls through to MAIN.
- **Aliases** are lowercased and used for lookups (`resolve_target_model`, lines 1083-1133; the capability lookup at lines 1426-1427 also builds a map from aliases).
- **Resolution order** in `resolve_target_model` (lines 1083-1133):
  1. Empty name returns the default `mae-qwen38-35b-moe`.
  2. Exact key match.
  3. Alias match (case-insensitive).
  4. A `:fp16` or `-fp16` suffix is stripped and the base is resolved. If `<base>:fp16` exists as a key, it is returned.
  5. Fuzzy substring match: `key in base_name or base_name in key`, skipping keys ending in `:fp16`. This can match surprisingly. It is inference that this is the risky part.
  6. If the name contains `27b`, it returns `mae-qwen38-27b` (or its `:fp16` variant).
  7. Otherwise it returns `mae-qwen38-35b-moe`. (That key exists, at about line 227.)
- **Switching** (`ensure_model_active`, lines 1144 onward): looks up the entry, runs `sudo -n systemctl is-active <service>`, and checks `/health` on the backend. If the model is still loading, it waits up to 180 s. I read only to about line 1180 and did not read the stop-and-start logic.
- **Dispatch failure** (lines 2660-2665): if `ensure_model_active` returns False, the router answers HTTP 504 with "Failed to activate target model". There is no fallback to another backend. The only other fallback is the Skeleton-of-Thought path, which falls back to direct completion (lines ~1466-1473).
- Companion loads at dispatch: `gptoss-swarm` also activates `qwen35-4b-builder-384k` (line 2669), and `qwen38-swarm` also activates `qwen35-4b-builder` (line 2671).
- **COMPATIBLE_SERVICES** (lines 40-49) lists unit pairs considered interchangeable on the same weights: 35b-256k and 256k-pure, k2-horizon-7b and 3b, qwen38-27b-swarm and qwen35-4b-builder, gptoss-swarm and 35b-builder-384k. **PROTECTED_UNITS** (line 51) are `llama-embed`, `llama-rerank` and `stem-doc-loader`.
- **DUAL_GPU_SERVICES** (line 1043) and the "Legacy fallbacks" block (around lines 1072-1081) are lists of unit names. I did not check their exact role.

Registering a new model, inferred from the code: add a `MODELS` entry with `service` set to an existing unit in `/etc/systemd/system`, a `port` (8002, 8003 or 8004), `aliases`, and optional `body`. Add the unit to the lists above only if the model needs swap-compatibility or dual-GPU handling.

### Caveats
- Flags were read from the unit files with grep, plus `ExecStart` blocks. A flag not shown in the table was not in the grep output, not necessarily absent. `-ts` (`--tensor-split`) was only seen in nemotron-49b, nemotron-49b-fp16 and server.
- Upstream base is not established for trees C, D, E, and `llama.cpp-p100-mega`.
- No binary was run. No `--version`, no benchmark.
