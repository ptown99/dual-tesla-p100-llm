# GP100 patch reference: curated-tokenweave

> Compiled on 2026-12-05 by a helper agent that only read files and ran nothing. Only the main points in
> README.md were spot-checked. Line numbers drift, so search by function name. Paths are on the homelab.

## 0. Tree state
- Branch `feat/untapped-levers-double-buffer-and-dynamic-kv`, HEAD `30c8cc9`, 27 commits. Base `0ccd9f2` "Base qr0n" is a full import and contains the meta backend and the GP100 test block.
- 14 tracked files are modified (507+/224-), mainly `ggml/src/ggml-cuda/{ggml-cuda.cu, mmvq-gp100.cu/.cuh, mmvq-gp100-hetero.inc, allreduce-p2p.cuh, p60-*}`, `src/llama-model.h`, `src/models/qwen35.cpp`, `src/models/qwen35moe.cpp`, `tools/server/server-context.cpp`, `common/{sampling,speculative}.cpp`.
- Untracked but compiled: `ggml/src/ggml-cuda/moe-gp100.cu` (picked up by the `file(GLOB "*.cu")` at `ggml/src/ggml-cuda/CMakeLists.txt:105`) and `gp100_moe_try.inc`, which `ggml-cuda.cu:3825` includes. A clean checkout of HEAD will not build the MoE hook.
- Many `*.bak*`, `*.pristine` files sit next to the sources. They are not matched by the build globs (inference from the extensions).
- `build-p100/build.ninja` records `GGML_COMMIT="30c8cc9-dirty"`, so the binaries came from the dirty tree.

## 1. GP100-related commits (HEAD, oldest first)
- `7a62ebb` Apply 01 vmad-dp4a-sm60: sm_60 dp4a emulation via PTX `vmad` (`common.cuh:733-751`).
- `56a70b8` Apply 05 mmvf-f32-pascal: no-tensor-core branch raises the F32 mmvf limit from `ne11<=3` to `ne11<=8` (`mmvf.cu` ~818-830).
- `aee9f7a`, `0f7d939`, `6b67f96`, `dc071bc`: patch-series additions to `concat.cu` (non-contiguous flat path), `cpy.cu` (fastdiv), `getrows.cu` (narrow rows), `binbcast.cu` (guarded 128-bit flat kernel). Pascal gating in these files was not verified.
- `f7b0b41` (`src/llama-sampler.cpp`), `271491e` (`ggml/src/ggml-backend.cpp`, lazy sched reset): not CUDA.
- `66b6b4f` "Carve out sm_60 from FAST_FP16" and `1c06698` "Approach 1 mixed precision": `1c06698` removed the `!=600` exclusion from the `FAST_FP16_AVAILABLE` macro (`common.cuh:261`, now `!=610` only). The Pascal exclusion now lives at each use site (`common.cuh:773`, `vecdotq.cuh:157,228,271`, `mmq-load-tiles.cuh:575`, `fattn-tile.cuh:816,1161`). Pascal therefore has `FAST_FP16_AVAILABLE` defined.
- `3c9d823` fattn-tile wrap (`fattn-tile.cuh`, +2).
- `8a6154b` 4 rows/block for IQ quants (`mmvq.cu`, later superseded by the table at `mmvq.cu:548-580`). `97e4ac8` and `98edb6b`: grid tables and IQ sign LUT cached in shared memory (`mmvq.cu`, `vecdotq.cuh`).
- `6d97e9e` "GP100 megakernel ... 38.90 tok/s": `allreduce-p2p.cuh` (+240), `mmvq-gp100-hetero.inc` (+646), `mmvq-gp100.cu` (+232). Speed claims are commit-message text and were not re-measured.
- `61571f9` Q4_K scale fix in hetero GLU, re-enabled hetero fusion.
- `bfe6bc1` P5 persistent megakernel for Qwen 27B dense FFN (7 files, `p60-mega-qwen27b-ffn.{cu,cuh}`, `p60_qwen27b_ffn_matcher.inc`, `common.cuh`, `ggml-cuda.cu`, `vecdotq.cuh`, `common/sampling.cpp`).
- `dcde44b` AllReduce block cap 28 to 56. `4208fbf` TokenWeave FP16 P2P AllReduce.
- `0ea4cb3` half2 vectorization in `gated_delta_net.cu`. `bc99079` FP16 SSM conv (`ssm-conv.cu`, new +93) and multi-column SwiGLU fusion.
- `50f6062` multi-column IQ3_XXS, IQ3_S GLU, hetero IQ4_XS/IQ3_S GLU. `0e6cf5f` fusion filtered to verified pairs.
- `30c8cc9` "Levers 1-4 ... and Pascal CUDA Graphs override": `ggml-cuda.cu` (+27, `GGML_CUDA_GRAPHS_PRE_VOLTA`), `fattn.cu` (Q8_0 K / Q4_0 V vec instance), `CMakeLists.txt:124`, `mmvq-gp100.cu` (+596, double buffering).
- Non-CUDA GP100-era commits: `872fe0c` greedy argmax, `f62a18a` EntMTP/AdaEDL in `common/speculative.cpp`.

## 2. Uncommitted diff (summary)
- `ggml-cuda.cu:1815-1824`: `ggml_cuda_gp100_mmvq_nc_fusable` adds same-type pairs Q5_K/Q5_K, Q4_K/Q4_K, Q4_0/Q4_0.
- `ggml-cuda.cu:1847`: multi-column fusion gate raised `dst->ne[1] <= 4` to `<= 6`. The comment on line 1845-1848 still says "up to 4 columns".
- `ggml-cuda.cu:2640-2651`: CUDA graph key changed from `cgraph->nodes[0]` to a hash of nodes[0], nodes[0]->ne[1] and n_nodes. HEAD does not have this.
- `ggml-cuda.cu:3825` and `3847-3858`: MoE hook (`gp100_moe_try.inc`).
- `mmvq-gp100.cu`: `gp100_mmvq_kq_nc` and `gp100_mmvq_b32_nc` gain a `GLU` template parameter (gate and up share one kernel for multi-column, applying silu(gate)*up). Q4_0 is added to `gp100_b32<>` and its `_nc` path. Activation loads are hoisted per column. `ggml_cuda_gp100_mmvq_supported` (2447-2530) splits fusion into the gate case and a bias-only case restricted to Q4_K.
- `mmvq-gp100-hetero.inc`: activation hoisting. Multi-column dispatch extended to 5 and 6 columns (`gp100_dispatch_hetero_nc` ~1028).
- `allreduce-p2p.cuh`: FP16 path moves 8 elements per packet (uint4). `SLOTS` 32 to 128 (line 171). Block count is `min(56, ...)`, using 8 or 4 elements per thread depending on `use_fp16` (306-308).
- `p60-mega-qwen27b-ffn.{cu,cuh}`: multi-token T=1..4 (per-token RMSNorm, quantize, dot products). Q4_0 added. Shared-memory sizes grown. Comment says one grid barrier.
- `src/llama-model.h:637-644, 770-771`: adds `draft_head`, `draft_map`, `draft_ninf`, `n_draft_vocab` and declares `build_draft_head`. Nothing defines `build_draft_head` or assigns `draft_head` (grep over the whole tree, excluding `.bak`). The reduced-vocab branch in `src/models/qwen35.cpp` (~641-655) and `qwen35moe.cpp` (~738-750) is therefore never taken.
- `tools/server/server-context.cpp:2725` enables `#define DEBUG_TIMINGS` and `:2750` changes the log period from 5 s to 0.5 s. Debug leftovers.
- Untracked: `moe-gp100.cu`, `gp100_moe_try.inc` (see section 0).

## 3. MMVQ GP100 path (`ggml/src/ggml-cuda/mmvq-gp100.cu/.cuh`)
Entry: `mmvq.cu:1349-1351` calls `ggml_cuda_gp100_mmvq_supported` before the generic MMVQ, then `ggml_cuda_gp100_mmvq` (2791).

Support conditions (`ggml_cuda_gp100_mmvq_supported`, 2447-2530):
- `cc == GGML_CUDA_CC_PASCAL` (600) exactly, not AMD or MTHREADS. `mmvq.cu:133` and `:106-108` note that sm_61 is excluded.
- `GGML_CUDA_GP100_MMVQ_DISABLE` (presence check, 2452). `ids != nullptr` (MUL_MAT_ID) returns false.
- Fusion: gate form requires `glu_op == SWIGLU`, no biases or scales, 16-byte-aligned gate pointer, and either the same type with the same `nb[1]` or a hetero pair.
- Type switch lists IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS, Q4_K, Q5_K, Q6_K, IQ4_XS, Q8_0, IQ4_NL, Q3_K, Q4_0 (2468-2484).
- `ncols` = `gp100_ncols(src1)` (ne[1], or ne[2] for `[K,1,n]`). Range 1..8. For ncols>1, only listed types qualify. Q8_0 needs `src0->ne[1] >= 2048`. Q6_K needs ncols<=6. Fusion at ncols>1 needs `can_nc_fuse` (2496-2505): IQ4_XS/IQ3_S mixes, Q5_K/Q5_K, Q4_K/Q4_K, Q4_0/Q4_0, IQ4_XS/IQ4_XS and IQ3_S/IQ3_S, with ncols<=6.
- Requires K % 256 == 0 (QK_K), F32 src1, F32 dst, 16-byte alignment, and `nb[1] % 16 == 0` except for types that are staged.

Flow: `gp100_prep_act` (41-75, Pascal-only) converts src1 to half `y`, float2 `ys` (per-32 sums) and `s16`. The result is cached per device and stream (`gp100_act_cache`, 2758-2790), keyed on src1 pointer, data, K, ncols and `ctx.graph_epoch` (`common.cuh:1439`). `graph_epoch` increments per graph compute (`ggml-cuda.cu:4871`). Disable with `GGML_CUDA_GP100_NO_ACT_CACHE` (2781).

Kernel families (single column, `R` rows per warp, 4 warps per block):
- `gp100_mmvq_kq` (140, Q4_K and Q5_K via `gp100_kq<>` at 136-138)
- `gp100_mmvq_iq4_xs` (510), `gp100_mmvq_iq2_s` (898), `gp100_mmvq_iq2_xs` (1103), `gp100_mmvq_iq3_s` (1190), `gp100_mmvq_iq3_xxs` (1418), `gp100_mmvq_q6_K` (1527), `gp100_mmvq_q3_K` (1823)
- `gp100_mmvq_b32` (1962) for Q8_0, IQ4_NL, Q4_0 (traits at 1955-1958)

Multi-column `_nc` variants: `gp100_mmvq_iq3_xxs_nc` (242), `gp100_mmvq_kq_nc` (366), `gp100_mmvq_iq4_xs_nc` (623), `gp100_mmvq_iq2_s_nc` (777), `gp100_mmvq_iq2_xs_nc` (987), `gp100_mmvq_iq3_s_nc` (1288), `gp100_mmvq_b32_nc` (2100), `gp100_mmvq_q3_K_nc` (2285), `gp100_mmvq_q6_K_nc` (1659). Dispatch chain: `gp100_dispatch_nc` (2735) to `gp100_dispatch_nc_t` (2720) to `gp100_launch_nc` (2688). This fixes R=4 and says in a comment (2686-2687) that it was measured at 4 columns.

Math: weights are unpacked to half2 and activations are half2. Accumulation is FP32 (`fmaf`). Sub-block scale handling is in each kernel.

Rows per warp (`gp100_dispatch`, 2652-2686). Defaults:
- non-GLU, nrows<2048: R=2 (non-GLU) or R=1 (GLU, Q4_K/Q5_K/IQ types)
- Q8_0, IQ4_NL, Q4_0: R=1 for nrows<2048, else 4 (2 with GLU)
- Q6_K and Q3_K: 4 (2 with GLU). The output head (nrows>=32768, non-GLU) gets 8.
- The clamp at 2662-2664 caps by staging size. Override table `GP100_RMAP="nrows:R,..."` (2549-2569, not GGML_-prefixed, no default).
- `GP100_LAUNCH_B32` (2577-2585) uses the K-split kernel (KS=4) when nrows<2048.
- Comments in `mmvq.cu:68-79` and `mmvq-gp100.cu:2549-2552` give the rationale and cite test-backend-ops NMSE (5e-4). Those numbers are from code comments.

Generic MMVQ rows table (ncols_dst==1 only): `mmvq.cu:75-79` (macros `GGML_CUDA_MMVQ_ROWS_PASCAL_K`=4, `GGML_CUDA_MMVQ_ROWS_PASCAL`=2) and `calc_rows_per_block` (548-580). `MMVQ_PARAMETERS_PASCAL` at `mmvq.cu:106-108,133-134,522,550`.

Hetero GLU (`mmvq-gp100-hetero.inc`):
- `ggml_cuda_gp100_mmvq_hetero_fusable` (5-11): (up IQ4_XS, gate IQ3_S), (up IQ3_S, gate IQ4_XS), (up Q4_K, gate IQ4_XS), (up IQ3_S, gate IQ3_XXS).
- Kernels: `gp100_mmvq_glu_iq4xs_iq3s` (15), `gp100_mmvq_glu_iq3s_iq4xs` (160), `gp100_mmvq_glu_q4k_iq4xs` (305), `gp100_mmvq_glu_iq3s_iq3xxs` (451). Dispatch `gp100_dispatch_hetero_r` (612), `gp100_dispatch_hetero` (632). Multi-column hetero kernels for the IQ4_XS/IQ3_S pair only (647, 829), dispatch 1011-1028.

Header `mmvq-gp100.cuh:25-29`: `ggml_cuda_gp100_mmvq_fusable_type` lists the types with a GP100 kernel for gate/up fusion.

Norm fusion helpers:
- `ggml_cuda_gp100_rms_norm_mul` (2926-2960) fuses RMS_NORM times weight and fills the activation cache. Called from `ggml-cuda.cu:4556-4565` with `mm_reads` (a MUL_MAT within 16 nodes reads it). Disabled by `GGML_CUDA_GP100_NO_NORM_FUSION` (2927).
- `ggml_cuda_gp100_gated_norm` (2962-3020) handles silu(z) times RMS_NORM for D in {64,128,256}, invoked at `ggml-cuda.cu:3649-3656`.

## 4. Fusion logic (`ggml/src/ggml-cuda/ggml-cuda.cu`)
Predicates:
- `ggml_cuda_should_fuse_mul_mat` (1683-1786): `is_gp100` at 1752. Mixed gate and up types allowed only for `ggml_cuda_gp100_mmvq_hetero_fusable` (1755). Same shape and stride required otherwise. Valid GLU ops SWIGLU, GEGLU, SWIGLU_OAI, not swapped (1775-1786).
- `ggml_cuda_gp100_mmvq_nc_fusable` (1815-1824).
- `ggml_cuda_should_fuse_mul_mat_vec_q` (1826-1862): on Pascal, MUL_MAT with a fusable type skips the `cc <= PASCAL` rejection (1840-1841). Multi-column allowed only with `dst->ne[1] <= 6` and nc-fusable gate (1847).

`ggml_cuda_try_fuse` (3827): ordering.
1. P5 megakernel (3836-3846): RMS_NORM on Pascal, default on (`GGML_CUDA_P60_MEGA` unset or nonzero). Matcher `p60_try_mega_qwen27b_ffn` in `ggml/src/ggml-cuda/p60_qwen27b_ffn_matcher.inc:49`: RMS_NORM, MUL with `blk.N.post_attention_norm.weight`, gate and up MUL_MAT, SWIGLU GLU, down MUL_MAT, optional residual ADD. Checks T in 1..4 (`:65`), D==5120 (`:87`), FF in {8704, 17408} (`:88`), quant types on gate, up and down (`:90-100`).
2. GP100 MoE (3847-3858, opt-in): `gp100_try_moe_ffn` (`gp100_moe_try.inc:20-41`) matches MUL_MAT_ID gate, MUL_MAT_ID up, GLU, MUL_MAT_ID down, requires Q4_K gate and down, `gate->ne[1]==8`, `ne[2]==1`.
3. GDN snapshot (3862-3880): `ggml_cuda_try_gdn_cache_fusion`.
4. Generic chains (4090-4600), with GP100 entering through `ggml_cuda_should_fuse_mul_mat_vec_q`:
   - MUL_MAT/MUL_MAT_ID gate+up+GLU with optional MUL(scale) and ADD/ADD_ID bias on each lane (4100-4180, 4243-4290): 3/5/7-op patterns. Call sites 4178, 4271, 4333, 4372 invoke `ggml_cuda_mul_mat_vec_q` with `fusion_data`.
   - {MUL_MAT, ADD, MUL_MAT, ADD, GLU} (4284). {MUL_MAT, MUL_MAT, GLU} (4345-4380).
   - MUL_MAT, MUL(scale), [ADD bias] (4392-4470).
   - MUL_MAT, ADD (residual) (4482-4531): bias-only, Q4_K only on GP100 per `mmvq-gp100.cu:2465-2470`.
   - RMS_NORM, MUL, ROPE, VIEW, SET_ROWS (4541-4550), RMS_NORM, MUL, ROPE (4546-4548), RMS_NORM, MUL, ADD (4551): generic, not Pascal-gated.
   - RMS_NORM, MUL (4556-4565): GP100 norm fusion else `ggml_cuda_op_rms_norm_fused`.
   - SSM_CONV, ADD, UNARY-SILU (4567-4570); SSM_CONV, UNARY-SILU (4572-4575).
   - UNARY, MUL with SILU/SIGMOID/SOFTPLUS (4577-4582); UNARY, SQR RELU (4584); SCALE, UNARY, SCALE TANH softcap (4589-4593).
5. GP100 state-graph matchers, evaluated in `ggml_cuda_graph_evaluate_and_capture` (4597; skip logic 4737-4761): `ggml_cuda_gp100_gdn_gather` (3415), `gdn_l2_match` (3435), `gdn_beta_match` (3468, decode only), `softplus_bias_match` (3516), `gnorm_state_match` (3574), `conv_state_match` (3685), skip/emit helpers at 3351, 3494, 3546, 3629, 3659, 3809. Gated on cc==PASCAL, `ggml_cuda_gp100_state_fusion_disabled()` (`gated_delta_net.cu:512-515`, env `GGML_CUDA_GP100_STATE_DISABLE`) and `ggml_cuda_fusion_disabled()` (3427-3430, `GGML_CUDA_DISABLE_FUSION`).

Memory safety for fusion: `ggml_cuda_gp100_not_clobbered` (3397), `ggml_cuda_gp100_overlap` (3385), `ggml_cuda_check_fusion_memory_ranges` (used at 4135, 4230).

Rope and set_rows fusion predicates (2724, 2758, 3139-3176) have no cc check, so they are generic.

## 5. Other GP100 kernel paths
- FP16 GDN: `gated_delta_net.cu:358-365, 381-388` (Pascal half2 path). `GP100_GDN_FP16` (default off, 405-408). `GP100_GDN_CPW` (default 4 when n_tokens>1, 433-434). Gather in `ggml_cuda_op_gated_delta_net_impl` (549-561). Softplus-bias kernel `gp100_softplus_bias_mul` (677-694).
- SSM conv: `ssm-conv.cu` Pascal fp16 variants at 51, 134, 255, 301; `ggml_cuda_op_ssm_conv_gp100_state` (339). `GP100_CONV_FP16` default on (358-360).
- Flash attention:
  - Pre-Volta cuBLAS GEMM FA when `cc < VOLTA` (`fattn.cu:558-562`, `:602-606`). Requires mask, no sinks, F32 Q and dst (`fattn-gemm.cu:322-336`). `GGML_CUDA_FA_GEMM` default on (`fattn-gemm.cu:687-691`).
  - Precision: fp32 unless cuBLAS 12.4 or `GGML_CUDA_FA_GEMM_PREC=16` (`fattn-gemm.cu:60-75`, code comment).
  - Fallback to `fattn-tile` (3c9d823, 1c06698).
- DP4A: `common.cuh:733-751` (sm_60 vmad path). `ggml_cuda_mad` and `ggml_cuda_dp4a` for Pascal FP32 path (`common.cuh:773-795`).
- MMVQ parameter table and rows (see section 3).

## 6. CUDA graphs
- `GGML_CUDA_GRAPHS_PRE_VOLTA` has two meanings. `ggml_cuda_graph_check_compability` (2593-2603) reads it as an integer N: if N>0 on cc<VOLTA, a graph with any MUL_MAT whose ne[1]>N is rejected. `ggml_cuda_graph_set_enabled` (4845-4857) treats any nonzero value as enabling graphs on Pascal. `ggml_cuda_graph_set_enabled` otherwise sets `disable_due_to_gpu_arch` for cc<VOLTA (~4850).
- `GGML_CUDA_DISABLE_GRAPHS` (`common.cuh:1270`).
- Graph key: HEAD keys by `nodes[0]`. The working tree adds nodes[0]->ne[1] and n_nodes (2640-2651, uncommitted).
- `ggml_backend_cuda_graph_compute` (4866-4924) increments `graph_epoch` (4871).
- MUL_MAT_ID with sync fallback disables graphs (2620-2627).

## 7. P2P AllReduce (`ggml/src/ggml-cuda/allreduce-p2p.cuh`)
- Active only with exactly 2 devices (184-186), and only when peer access works both ways (`cudaDeviceEnablePeerAccess` 209, 213). Disable with `GGML_CUDA_NO_P2P_AR` (189-191). `GGML_CUDA_P2P_AR_FP16` (default off, 194-195).
- Selection (`ggml-cuda.cu:1222-1276`): `p2p_pipeline.init` (1238). `GGML_CUDA_ALLREDUCE` in {nccl, internal, none} (1240-1258). Default is NCCL on Linux, internal otherwise (1243-1248). In `ggml_backend_cuda_comm_allreduce_tensor` (1267-1276) the P2P pipeline is tried first.
- Protocol: SLOTS ring, MAX_ELEMS 65536 (171-172). Per-slot events. Push kernels `p2p_ar_push_kernel_f32` (29) and `_f16` (56) write into the peer's scratch. Local add kernels (91, 125). Each slot waits on `ev_read_done` before reuse.
- Limits: F32 only, contiguous, 16-byte aligned, `ne <= MAX_ELEMS` (281-290).
- Grid cap `min(56, ...)` (306-308). The code comment says 56 SMs.
- Only the local GPU pair is touched. Host-side `GGML_CUDA_P2P` (`ggml-cuda.cu:396, 611`) is a separate peer-access switch.

## 8. Tensor-parallel meta backend and model splits
- `ggml/src/ggml-backend-meta.cpp` (base commit only, no GP100 commits). Meta device 215, meta buffer type 251, buffer context with split-state cache 412-455, `ggml_backend_meta_get_split_state` 490 and 1170, per-op split rules 600-640 and kv split 784-788, buffer set/get 1416 and 1544, graph compute 1964-2466. Axis names at 27.
- Axes: `GGML_BACKEND_SPLIT_AXIS_{0,1,2,MIRRORED,PARTIAL}`.
- Model declaration: no per-model file. `src/llama-model.cpp:367` `llama_meta_device_get_split_state` maps tensor names by regex to axes via `get_tensor_config_impl` (~420-600). Examples: `attn_output` axis 1 (508-514), `ssm_out` and SSM tensors (535-551), `ffn_down_exps` PARTIAL (573), qwen3next/qwen35 special cases (594, 733).
- Arch gate: `src/llama-model.cpp:350-351` calls `llm_arch_supports_sm_tensor` (`src/llama-arch.cpp:1115`). This is a denylist ending in `default: return true`. QWEN35 and QWEN35MOE are not in the list (inference from the switch).
- Setup: `src/llama.cpp:160-220` builds the meta device. SPLIT_MODE_TENSOR forces flash attention (`src/llama-context.cpp:3581-3587`) and disables backend sampling (1216-1219).

## 9. Environment variables (GP100-specific unless noted)
- `GGML_CUDA_GP100_MMVQ_DISABLE`: presence (`mmvq-gp100.cu:2452`). Disables the whole MMVQ path.
- `GP100_RMAP="n:R,..."`: rows-per-warp override. Default none (2549-2569).
- `GGML_CUDA_GP100_NO_ACT_CACHE`: presence (2781). Default off.
- `GGML_CUDA_GP100_NO_NORM_FUSION`: presence (2927). Default off.
- `GGML_CUDA_GP100_STATE_DISABLE`: atoi (`gated_delta_net.cu:512-515`). Default off.
- `GP100_GDN_FP16`: atoi!=0 (405-408). Default off.
- `GP100_GDN_CPW`: integer, default 4 for n_tokens>1 (433-434).
- `GP100_CONV_FP16`: default on, disabled by "0" (`ssm-conv.cu:358-360`).
- `GGML_CUDA_P60_MEGA`: default on, disabled by atoi==0 (`ggml-cuda.cu:3838`).
- `GGML_CUDA_GP100_MOE`: presence, opt-in, default off (`ggml-cuda.cu:3849`, `gp100_moe_try.inc:41`). Setting it to 0 still enables.
- `GGML_CUDA_GRAPHS_PRE_VOLTA`: see section 6.
- `GGML_CUDA_NO_P2P_AR`: atoi!=0 disables (`allreduce-p2p.cuh:189-191`).
- `GGML_CUDA_P2P_AR_FP16`: atoi!=0 enables FP16 wire, default off (194-195).
- `GGML_CUDA_P2P`: presence, peer access (`ggml-cuda.cu:396, 611`).
- `GGML_CUDA_ALLREDUCE`: nccl / internal / none (`ggml-cuda.cu:1240-1258`).
- `GGML_CUDA_FA_GEMM`: default on (`fattn-gemm.cu:687-691`). `GGML_CUDA_FA_GEMM_PREC` (60-75).
- Compile-time macros `GGML_CUDA_MMVQ_ROWS_PASCAL(_K)` (`mmvq.cu:75-79`).
- Generic, not GP100-specific: `GGML_CUDA_DISABLE_FUSION` (3428, 3829), `GGML_CUDA_DISABLE_GRAPHS` (`common.cuh:1270`), `GGML_CUDA_GRAPH_OPT` (`ggml-cuda.cu:4965`, default off), `GGML_CUDA_PDL` (`common.cuh:1686`, default on; applicability to sm_60 not verified), `GGML_CUDA_FA_TILE_Q4_0`, `GGML_CUDA_FA_VEC_GQA`, `GGML_CUDA_CUBLAS_COMPUTE_TYPE`, `GGML_CUDA_NO_PINNED`, `GGML_CUDA_ENABLE_UNIFIED_MEMORY`, `GGML_CUDA_DEVICES`, `GGML_CUDA_REGISTER_HOST`, `GGML_OP_OFFLOAD_MIN_BATCH` (default 32).
- Speculative and MTP: `SPEC_DRAFT_P_MARGIN_MIN`, `SPEC_DRAFT_P_CUM_MIN`, `SPEC_DRAFT_P_DEPTH_DECAY` (`common/speculative.cpp:350-355, 1746-1756`). `LLAMA_MTP_DRAFT_VOCAB` is mentioned in `llama-model.h:638,770` but never read (no getenv).

## 10. Build configuration (`build-p100/CMakeCache.txt`, `build.ninja`)
- `CMAKE_BUILD_TYPE=Release`, `CMAKE_CUDA_ARCHITECTURES=60` (set on the command line), `CMAKE_CUDA_COMPILER=/usr/bin/nvcc`, `CMAKE_CUDA_HOST_COMPILER=g++-13`, `CMAKE_CUDA_FLAGS_RELEASE=-O3 -DNDEBUG`, `CMAKE_CXX_FLAGS_RELEASE=-O3 -DNDEBUG`. CUDA toolkit version not recorded in what I read.
- CUDA flags from `ggml/src/ggml-cuda/CMakeLists.txt:198-211`: `-use_fast_math -extended-lambda`, `-compress-mode=${GGML_CUDA_COMPRESSION_MODE}` (cache: `size`), `-lineinfo` conditional.
- Options ON: `GGML_CUDA`, `GGML_CUDA_GRAPHS`, `GGML_CUDA_FA`, `GGML_CUDA_F16`, `GGML_CUDA_NCCL` (`NCCL_INCLUDE_DIR=/usr/include`), `GGML_CPU`, `GGML_CPU_REPACK`, `GGML_OPENMP`, `GGML_LLAMAFILE`, `GGML_NATIVE`, `GGML_CCACHE`, `LLAMA_BUILD_SERVER/TOOLS/APP`.
- Options OFF: `GGML_CUDA_FORCE_MMQ`, `GGML_CUDA_FORCE_CUBLAS`, `GGML_CUDA_NO_VMM`, `GGML_CUDA_NO_PEER_COPY`, `LLAMA_BUILD_TESTS`, `GGML_BUILD_TESTS`. `test-backend-ops` is therefore not built in this directory.
- `GGML_CUDA_PEER_MAX_BATCH_SIZE=128`. `build.ninja` defines `GGML_CUDA_USE_GRAPHS`, `GGML_USE_NCCL`, `GGML_COMMIT="30c8cc9-dirty"`, and `--generate-code=arch=compute_60,code=[compute_60,sm_60]` on 148 compile lines.

## 11. Tests
- `tests/test-backend-ops.cpp:9166-9185` (in base `0ccd9f2`, no later commits): batch-1 MUL_MAT for Q4_K, Q5_K, Q6_K, IQ4_XS, Q8_0, IQ4_NL, Q3_K over (m,k) in {24x5120, 32x256, 64x768, 512x1280, 2048x1024, 3072x2304}. Fused SWIGLU mul_mat_vec with n in {32, 2048}. ncols 2..8 at 512x1280. n_seqs {2,4,8} with `[K,1,n]` shapes.
- Not in that block: IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS, Q4_0 MMVQ; hetero GLU; p60; MoE; GDN and SSM-conv fusions.
- No GP100 test scripts in the repo (grep over md/sh/py/txt found none).
- Correctness claims ("bit-exact", "zero NaNs", "The capital of France is Paris") are commit-message text (e.g. `6d97e9e`). I did not re-run anything.

## 12. Hazards and mismatches (found by reading)
1. Comment vs code: `ggml-cuda.cu:1845-1848` says "up to 4 columns", code allows 6 (uncommitted).
2. Pascal FP16 macros: `FAST_FP16_AVAILABLE` is defined on sm_60 (common.cuh:261). New code must add `__CUDA_ARCH__ != 600` explicitly (see section 1, `1c06698`).
3. `draft_head` path is dead: declared in `llama-model.h`, never defined or assigned, so `qwen35*.cpp` always takes the `build_lora_mm` fallback.
4. Untracked MoE sources (`moe-gp100.cu`, `gp100_moe_try.inc`) are compiled and included; a clean HEAD checkout would not match this build.
5. Presence-based env flags (`GGML_CUDA_GP100_MOE`, `GGML_CUDA_GP100_MMVQ_DISABLE`, `GGML_CUDA_GP100_NO_ACT_CACHE`, `GGML_CUDA_GP100_NO_NORM_FUSION`, `GGML_CUDA_P2P`) act on any value, including "0". Others use atoi.
6. `GGML_CUDA_GRAPHS_PRE_VOLTA` has two meanings (section 6).
7. Debug leftovers in `tools/server/server-context.cpp:2725,2750`.
8. MUL_MAT_ID never uses the GP100 MMVQ path (`ids` check, 2455). MoE takes the generic path unless the opt-in MoE hook matches.
9. Graph key change is uncommitted (2640-2651); HEAD keys only on nodes[0].
10. Test coverage gaps as listed in section 11.

## 13. To support a new model or op, touch these places
- New quant type in MMVQ (single column):
  1. `mmvq-gp100.cuh:25-29` `ggml_cuda_gp100_mmvq_fusable_type` if gate/up fusion is wanted.
  2. Type switch in `ggml_cuda_gp100_mmvq_supported` (2468-2484).
  3. Kernel wrapped in `#if __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL` with `NO_DEVICE_CODE` in the else branch (follow the existing kernels, e.g. `gp100_mmvq_iq3_s` at 1190).
  4. `gp100_dispatch_r` switch (2571-2650) and R clamp in `gp100_dispatch` (2652-2686). Consider `GP100_RMAP`.
  5. Optional `calc_rows_per_block` entry (`mmvq.cu:548-580`).
- New quant type, multi-column:
  - `_nc` kernel, `gp100_dispatch_nc_t` case (2720-2733), `gp100_dispatch_nc` case (2735-2757), `ncols>1` whitelist in `ggml_cuda_gp100_mmvq_supported`, and `ggml_cuda_gp100_mmvq_nc_fusable` (`ggml-cuda.cu:1815-1824`) if GLU is wanted.
- New hetero GLU pair: `mmvq-gp100-hetero.inc:5-11` plus a kernel and dispatch entry, and `ggml_cuda_gp100_mmvq_hetero_fusable` consumers (`ggml-cuda.cu:1755`, 1752).
- New block-32 format: add a `gp100_b32<>` trait (1955-1958) and a branch in `gp100_mmvq_b32` (1962).
- New Pascal test: add to the block at `tests/test-backend-ops.cpp:9166-9185`.
- New fused graph pattern: matcher in `ggml_cuda_try_fuse` (`ggml-cuda.cu:3827`) built with `ggml_can_fuse_subgraph` or `ggml_cuda_can_fuse`. Check memory with `ggml_cuda_check_fusion_memory_ranges`. If the fused node is consumed, add a skip predicate to the evaluate loop (`ggml-cuda.cu:4737-4761`).
- New P5-style megakernel: new matcher like `p60_qwen27b_ffn_matcher.inc:49` and a hook at `ggml-cuda.cu:3836`.
- New model for SPLIT_MODE_TENSOR: name-regex axes in `src/llama-model.cpp` `get_tensor_config` (~420-600), arch denylist `src/llama-arch.cpp:1115`, flash attention required (`src/llama-context.cpp:3581`).
- New Pascal FP16 kernel: guard with `__CUDA_ARCH__ == GGML_CUDA_CC_PASCAL`, and for FAST_FP16 paths use `__CUDA_ARCH__ != 600` (see hazard 2).
- Build: nothing beyond `CMAKE_CUDA_ARCHITECTURES=60`. GGML_CUDA_NCCL is on and needs NCCL headers.


## 14. December 2026 GP100 Patches & Measured Findings (2026-12-07)

All changes below were applied, compiled (`build-p100`), and directly measured on dual Tesla P100 (`sm_60`, `CUDA_VISIBLE_DEVICES=1,2`, `-sm tensor`) in `/opt/p100-llama-experimental/llama.cpp-curated-tokenweave`:

### 14.1 Integrated `shinbunbun/llama-cpp-p100-patches`
- `ggml/src/ggml-cuda/mmq.cu` (`40-mmq-iq4-nl-threads`, backup `.bak_shinbunbun`)
- `ggml/src/ggml-cuda/mmvq.cu` (`07-mmvq-moe-rows-sm60`: `rows_per_block = 4` in `mul_mat_vec_q_moe_launch`, backup `.bak_shinbunbun`)
- `ggml/src/ggml-cuda/top-k.cu` (`28-top-k-partial`: two-stage warp-shuffle partial `top_k` for `k <= 16` on CUDA 12.x, backup `.bak_shinbunbun`)
- Confirmed `01-vmad-dp4a-sm60` (`common.cuh`) and `fa_gemm` (`fattn.cu`) were already present.

### 14.2 Direct `Q8_0` FlashAttention Tile (`fattn-tile.cuh`, `fattn.cu`, backup `.bak_q8tile`)
- **Root cause:** `curated-tokenweave` previously had `ggml_cuda_fattn_tile_q4_0_direct` only for `Q4_0`, forcing `q8_0` KV decode (`GQA > 1`) onto `flash_attn_ext_vec` (`301.30 us/call` vs `f16` `flash_attn_tile` at `91.20 us/call`).
- **Fix:** Added `flash_attn_tile_load_tile_q8_0` (`half2` `1152.0f` bias trick + `float` overload) and `ggml_cuda_fattn_tile_q8_0_direct` (`DKQ == DV == 128` or `256`, `gqa_ratio > 1`, `K->ne[1] % FATTN_KQ_STRIDE == 0`). Wired into `fattn.cu` (`need_f16_K = false`) and `launch_fattn_tile_switch_ncols1`.
- **Env toggle:** `GGML_CUDA_FA_TILE_Q8_0=0` disables and restores `flash_attn_ext_vec`.
- **Measured impact (`nvprof` at `d = 32,768`):** `flash_attn_ext_vec` (`301.30 us/call`) -> `flash_attn_tile<128, 128, 1, 8, false, Q8_0, Q8_0>` (**`102.54 us/call`**, **2.94x faster**).
- **Qwen3.8-27B single-token decode extension (2026-12-08):** The Q8_0 tile path had been excluded for `Q->ne[1] == 1`, and the GQA-6 host dispatch did not select its six-head tile. The Q8_0 direct path now supports single-token decode and unaligned KV lengths; GQA-6 dispatch can select it, and the final partial KV tile uses out-of-bounds checks. Added `test-backend-ops` coverage for Q8_0, `DKQ=DV=256`, GQA-6, batch 1 at `KV=32768` and `KV=38960`. Both pass; Compute Sanitizer memcheck at `KV=38960` reports 0 errors.
- **End-to-end Qwen3.8-27B result (Q4_0 weights, Q8_0 KV, no MTP, temperature 1.0, `prompt_n=38960`, 512 predicted tokens):** Default Q8 tile: `31.48 t/s` (`16.23 s` decode); `GGML_CUDA_FA_TILE_Q8_0=0`: `29.56 t/s` (`17.29 s`). This is **+6.5%**. `dmon mem` fell from `56-57%` to `48-49%` while `SM` stayed `96-97%`; the improvement comes from reducing attention work, not increasing DRAM traffic. The 45 t/s target remains unmet.
- **MTP at temperature 1.0:** With CPU draft sampling (required to avoid a `ggml-backend-meta.cpp:543` assert in the tensor-split backend-sampling path), Qwen3.8-27B measured `27.73 t/s` at `56.9%` draft acceptance under the service confidence thresholds. MTP did not beat raw decode; no service-unit change was made.

### 14.3 `sm_60`-Native `FP16x2` MoE `MMQ` (`mmq-gp100-moe.cuh`, `mmq.cu`, backup `.bak_phase2`)
- **Root cause:** `mmq.cu` previously gated Pascal MoE `MMQ` at `ne11 > 512`, pushing `pp512` and default `-ub 512` `pp2048` into CPU-synchronized `ggml_cuda_mul_mat_id` (`94` `DtoH` syncs + `5,654` `dequantize_block_q4_0` + `maxwell_hgemm` launches), while `MMQ` itself used scalar-emulated `vmad` `dp4a` (`1,005.57 ms` in `nvprof` `pp512`).
- **Fix:** Implemented `gp100_moe_build_tiles_kernel` and `gp100_mmq_q4_0_moe_kernel<is_q4_1>` for **`Q4_0`** and **`Q4_1`** (`MUL_MAT_ID`): dequantizes weights in registers into padded `half2` shared tiles (`uint16_t` 2-byte aligned `qs` loads, `1032.0f`/`1024.0f` bias tricks) and runs `__hfma2` outer products with per-`BK=32` `FP32` accumulation, using GPU-side `ggml_cuda_launch_mm_ids_helper` with zero host sync. Lowered default `GGML_CUDA_GP100_MMQ_MOE_MIN` to `64` for `Q4_0`/`Q4_1` (`256` for other types).
- **Env toggles:** `GGML_CUDA_GP100_NO_FP16_MMQ=1` disables `gp100_mmq_q4_0_moe_kernel`; `GGML_CUDA_GP100_MMQ_MOE_MIN` overrides batch cutoff; `GGML_CUDA_GP100_NO_MMQ_MOE=1` disables Pascal MoE `MMQ`.

### 14.4 Chunked Large-Tensor `FP16` P2P AllReduce (`allreduce-p2p.cuh`, backup `.bak_phase4`)
- **Root cause:** `allreduce-p2p.cuh` capped at `MAX_ELEMS = 65536`, causing `pp512`/`pp2048` (`1.37M+` elems) to fall back to `ncclDevKernel_AllReduce_Sum_bf16_RING_LL` (`253.33 ms`, `2.44 ms/call`).
- **Fix:** Added lazy chunked `FP16` P2P path (`LARGE_SLOTS = 4`, `LARGE_CHUNK_ELEMS = 2M`, `16 MiB/GPU`) for `ne > MAX_ELEMS` using `p2p_ar_push_kernel_f16` + `p2p_ar_local_add_kernel_f16`.
- **Env toggle:** `GGML_CUDA_P2P_AR_LARGE=0` disables chunked large P2P AllReduce.
- **Measured impact (`nvprof` `pp512`):** AllReduce dropped from `253.33 ms` (NCCL) to **`44.6-46.3 ms`** (**5.5x faster**).

### 14.5 Experimental Block-Sparse Attention (`fattn-sparse-gp100.cuh`, `fattn-tile.cuh`, backup `.bak_phase1`)
- Opt-in two-stage coarse landmark (`B = 64`) + sink/window/histogram-top-K (`fattn-sparse-gp100.cuh`) for `DKQ == DV == 128` or `256`, `GQA > 1`, `F16`/`Q8_0`/`Q4_0` KV, gated by `GGML_CUDA_GP100_SPARSE_FA=1` (`_MIN_KV` default `32768`, `_SINK` `4`, `_WIN` `16`, `_TOPK` `108`).
- **Measured findings:** `flash_attn_tile_sparse` cuts decode kernel time in half at `32k` (`52.93 us` vs `102.54 us`), but recomputing `k_landmarks` + `select_blocks` on every token (`32.75 + 57.05 us`) makes it slower than dense up to `128k` (`88.43` vs `96.38 t/s`); kept opt-in (`0` by default) until persistent KV-cache landmarks are added.
- **CUDA Graphs note:** On dual-GP100 `-sm tensor`, `GGML_CUDA_GRAPHS_PRE_VOLTA=1` measured slower on `tg64` (`121.44 ± 5.75 t/s`) than `0` (`128.21 ± 1.24 t/s`).

### 14.6 Measured End-to-End Results (`NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Q4_0`, `-sm tensor -lm none -fa 1 -ctk q8_0 -ctv q8_0`)
| Benchmark | Before | After | Speedup |
|---|---:|---:|---:|
| `pp512 @ d0` (`-r 2`) | `416.74-440.36 t/s` | **`1,664.61 ± 2.38 t/s`** | **3.78x-3.99x** |
| `pp2048 @ d0` (`-r 2`) | `542.24 t/s` | **`1,607.32 ± 1.04 t/s`** | **2.96x** |
| `tg64 @ d0` (`-r 2`) | — | **`128.21 ± 1.24 t/s`** | — |
| `pp512 @ d32768` (`--no-warmup`) | `493.99 t/s` | **`1,192.91 t/s`** | **2.41x** |
| `tg64 @ d32768` | `100.82 ± 2.90 t/s` | **`121.37 ± 2.57 t/s`** | **+20.4%** |
| `pp512 @ d131072` (`--no-warmup`) | `385.57 t/s` | **`660.96 t/s`** | **+71.4%** |
| `tg64 @ d131072` | `73.91 ± 0.76 t/s` | **`99.47 t/s`** *(warmup)* / **`96.38 t/s`** *(no-warmup)* | **+34.6%** |
| `tg64 @ d524288` | `35.25 ± 0.10 t/s` | **`56.06 t/s`** | **+59.0%** |
