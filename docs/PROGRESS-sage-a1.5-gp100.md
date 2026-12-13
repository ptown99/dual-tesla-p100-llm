# GP100 45 t/s work log (work dir: /mnt/vault/gp100-45tps-work, isolated copy of curated-tokenweave; live tree untouched)
Baseline (rebuilt, = live): tg64@d38960 31.8 t/s, pp3 43.8 t/s.
Step 1: new fattn-gp100-decode.cu (GQA6, D256, Q8_0, 1 token). FA kernel 407 -> 216 us/call. tg64 31.77 -> 35.76 t/s. FA suite 2951/2951 pass. Env GGML_CUDA_FA_GP100_DEC=0 disables.
Tools: bench.sh, fa_perf.sh, iter.sh, prof2.sh (nvprof decode-only diff).

## Status (2026-12-09, end of session 1)
Baseline raw decode tg64@d38960: 31.8 t/s. Now: ~35.9 t/s (fattn-gp100-decode.cu, QKM=1 lane-per-position, 1..3 tokens; GGML_CUDA_FA_GP100_DEC=0 disables).
FA kernel us/call @kv=38960: nb1 407->187, nb2 746->321, nb3 645->576 (2+1 passes), nb4 tile (641).
Verify (3 tok) kernel sum/GPU: 49.3 -> ~45.4 ms. Q4_0 NC=3 matvec: 28.9 -> 25.0 ms (aligned path, GP100_NC_NOAL=1 disables).
MTP at T=1.0 (top-k 20, ~38k ctx, no dv32k, 4 seeds): n-max2 ~36.5-38.9 t/s, n-max3 ~35.7-38.0; spread +-6 t/s per seed.
dv32k (LLAMA_MTP_DRAFT_VOCAB) at T=1.0: 0% acceptance, 15 t/s -> remove it. n-max>=4 is worse.
Server round (n-max 2): ~58-62 ms = verify 50-55 (kernels ~45) + draft 5.5 + accept 0.3 + other 1.7. LLAMA_SPEC_TRACE=1 prints this.
Remaining overhead inside verify: ~7 ms of in-stream gaps (128 graph segments, 126 AllReduce hand-offs per forward).
Original /opt binary aborts at load (ggml-backend-meta.cpp:543) with this MTP config in this harness.
Files: fattn-gp100-decode.cu, mmvq-gp100.cu (AL path), tools/server/server-context.cpp (spec trace), tests/test-backend-ops.cpp (new cases). Backups: *.orig, *.v*.

## Session 2 findings (automated harness: exp.py -> results/*.json, results/summary.csv)
Same-harness A/B, T=1.0 top-k20, ~38k ctx, 8 seeds, n-max 2: old kernels 35.5+-1.4 t/s (round 67.6 ms) -> new kernels 38.3+-1.7 (round 63.4 ms).
Quality gate (greedy, 3x96 tokens vs old-kernel reference): prefix agreement 1.00.
Draft depth (new kernels): n-max1 39.3+-0.9 (round 45.5), n-max2 38.8+-1.7 (61.1), n-max3 39.3+-2.2 (74.3). Plateau ~39 t/s: each extra verify column costs ~9-12 ms.
Per-column kernel cost/GPU (ms) tokens=1..4: total 25.1/35.1/44.6/49.1; Q4_0 matvec 15.2/20.4/24.7/28.2; attention 3.0/5.9/9.8/10.4.
Probe (target prob mass on drafter top-k, T=1.0): depth0 top1 .82, top2 .90, top3 .93, top4 .95; depth1 .79/.88/.91/.93; depth2 .82. Root-branching tree = ~+0.09 accepted/round -> not worth delta-net tree complexity.
Tried: launch_bounds min-blocks for NC>=4 matvec: spills, worse (reverted, GP100_NC_MINB=1 == no cap).
New env/tools: LLAMA_SPEC_TRACE, LLAMA_SPEC_PROBE, exp.py, groupsum.py, colcost.sh.

## Session 2b: three-track follow-up
TEAL feasibility (llama-perplexity, 24x1024 tok, docs text, per-token top-k sparsification of every blk.* linear input; env TEAL_S/TEAL_G/TEAL_STATS in teal-sparsify.cu):
  base PPL 5.560; element-wise 25%/40%/50% -> 5.627/5.776/6.107 (+1.2/+3.9/+9.8%); 32-block-wise 25%/40%/50% -> 8.273/21.909/77.785.
  Verdict: NO-GO. Only block-aligned skipping works on row-major Q4_0 without re-quantization and it destroys quality; element-wise needs transposed code layout (new kernels + memory) and does not help 2-4 token verify (union of channels).
Drafter training scoping (Haiku agent, spot-verified): runtime supports eagle3 (needs exactly 3 tapped layers, speculative.cpp:505-508) and dflash; /opt/speculators has converters. Blockers: no HF weights for Qwen3.8-27B (only Qwen3-8B-Base safetensors exist), torch CUDA unusable (torch 2.15+cu132 vs driver 550/CUDA 12.4), no training corpus, hybrid-target tap path unverified.
Kernel track analysis (not built): direct-load matvec = no instruction saving (STS/LDS replaced by selects); 3-token attention rewrite <=1.2 ms/round; AllReduce+residual+norm fusion crosses the meta-backend subgraph boundary (~1.5 ms).

## Session 2c: graph-rebuild discovery
In-kernel flag AllReduce (ar_bench.cu): event path ~11-12 us/allreduce, flag path 0-3 us better, bitwise identical -> not worth it.
Verify decode time by batch shape (LLAMA_SPEC_TRACE): same size as previous call 47.8 ms vs different 76.5 ms. Rebuild = alloc/split ~19.7 ms + first compute-enqueue ~29 ms (vs 6.9 reuse). 21% of rounds changed shape.
Fix: LLAMA_SPEC_PAD=2 pads every verify batch to full draft width (output distribution unchanged; padded tokens only accepted if target would sample them). Different-shape calls 21% -> 2%.
Harness T=1.0 top-k20 ~38k ctx, 8 seeds: old kernels 35.5; new kernels 38.6; +PAD=1 39.8; +PAD=2 n-max2 41.5 (gate 1.00), n-max3 42.6+-1.5, n-max1 41.6+-0.5; p-min 0.6 worse.
Patch of all changes vs live tree: gp100-45tps.patch (1233 lines). Instrumentation env vars: LLAMA_SPEC_TRACE/PROBE/PAD, LLAMA_GRAPH_TRACE, TEAL_S/G/STATS, GGML_CUDA_FA_GP100_DEC, GP100_NC_NOAL.

## Session 3 summary
Installed: /opt/p100-llama-experimental/llama.cpp-gp100-45tps (bin + patch) and unit llama-qwen38-27b-np1-gp100.service (disabled/inactive; original untouched). Validated with prod flags: 43.5 t/s T=1.0 ~38k ctx, n-max 3, PAD=2, no dv32k.
Lightning (nemotron_h_moe, has nextn=1): no-MTP 115.2; MTP n2 unpadded 93.4 (worse); MTP n2 padded 118.6 (+3%, noise).
Qwen3.6-35B-A3B verification (layer split ts 1.15/1, 8 prompts x256, n-max 5 p-min .55): stock tg128 54.6 / MTP 69.3(T0) 68.8(T1); mega build 95.0 / 140.0 / 150.1; my fork 65.5 / 71.9 / 71.5. Repo claim (~2x vs stock) reproduces; my fork is ~2x slower than mega on MoE.
half2 QK (GGML_CUDA_FA_GP100_DEC_QKM=2): 2951/2951 tests pass; nb1 187->182 us, nb2 321->314 us (+-3%): not FLOP bound. Default left at QKM=1.

## Session 4: Sage A1.5 (qwen35moe, Q4_K_M, tensor split, np5, presence-penalty 1.5)  [run_server_sage.sh]
T=1.0 top-k20 ~13k ctx, no MTP unless stated. prod tokenweave binary 80.9; work build 81.2; no presence penalty 84.1.
MTP (padded): n2 80.3 (acc 54%), n3 78.3 (45%) -> no gain at 11.5 ms/step.
Patch-repo mega build: tensor 75.2, layer 63.8; work build layer 72.7 -> the Qwen3.6 2x does NOT transfer to Sage (UD-Q4_K_XL-tuned kernels).
Profile: ~1000 kernels/token, avg 4-15 us -> launch/overhead bound; graphs ineffective on MoE (GRAPHS_PRE_VOLTA=0: 85.2 vs 8: 83.9).
Lossless sampler fix (LLAMA_FAST_PEN, default on): top-(k+penalty_last_n) truncation before penalties: 81.06 -> 83.95 (+3.6%), greedy gate 1.00.
Lightning tensor-split build = curated-tokenweave/build-p100 (my work tree is a copy); mega build rejects nemotron_h_moe tensor split.

## Session 5: Sage toward 150 t/s (not reached)
Sage best so far: ~85-87 t/s (T=1.0, top-k20, pres 1.5, ~13k ctx): graphs off 85.2; +fast penalty truncation; MTP n1 87.1 / n2 86.2 / n3 81.5 (no-spec 85.2).
Draft-side penalty mimic (LLAMA_DRAFT_PEN=1, opt-in): acceptance 54.3 -> 55.3% (noise) -> hypothesis wrong.
Qwen3.6 150 = mega plain 95 x MTP 1.58; on Sage mega plain is 78.6 (bench) / 64 (server), MTP x1.25 -> 77-84; my build plain 83.3 (bench).
Verify cost @d8192 graphs off: 1tok 13.3 ms, 2: 16.3, 3: 21.0, 4: 23.2, 6: 95.9 (cliff past 4 tokens). Draft step ~2.7 ms. Round arithmetic caps MTP near 85-90.
Step anatomy (per GPU per token): 1504 kernels, busy 13.0 ms (nvprof), weight matvec 6.3 ms @ avg 16 us (latency-bound, ~25% of BW), norm/quant/prep 342 kernels, elementwise 200, allreduce 160, expert matvec via generic dp4a-less mul_mat_vec_q 3.3 ms, attention = old flash_attn_tile (G=8).
GP100_MOE=1 generic fused expert FFN: slower (70 vs 85) and WRONG on Sage (gate 0.005). GRAPH_OPT multi-stream: attn QKV only and single-device gated -> n/a.
GQA-8 decode kernel (GGML_CUDA_FA_GP100_DEC_G8=1): correct, no faster than tile (146 vs 135 us @39k): tile cost is ~100 us fixed.

## Session 6: Sage fusion (GP100 MoE-id matvec; GP100_MOE_MMVQ=0 disables, GP100_MOE_K1=0 disables the K=256 kernels)
Sage T=1.0 ~13k ctx nospec graphs-off: 85.0 -> +MoE half2 id matvec (gp100_mmvq_kq_moe / q6_K_moe) 88.8 -> +routed gate/up/SwiGLU fusion 91.4 -> +K=256 Q4_K down kernel 93.2 -> +K=256 Q6_K down kernel 96.0 (prod 80.9).
Numerics: moe path vs original binary mean |dlogp| 0.009/tok (fp16 activations + half2 accum vs old int8 act); GLU/K1 steps bit-identical to previous step. My build with path off == original binary bit-exact (768 tok).
llama-perplexity -b1 -ub1 crashes (illegal mem access) on the ORIGINAL binary too with -sm tensor: pre-existing.
Tests: MUL_MAT_ID 869/869, MUL_MAT 1305/1305, FA 2951/2951.
Session 6 cont.: MoE kernels extended to 1-4 tokens (ids row stride passed; y_div for shared activations). Sage nospec 95.9; MTP n1/2/3 = 93.4/93.1/91.2 (verify marginal ~3 ms/token + draft 2.3 + host 2.2 ms per round) -> MTP not beneficial on Sage.
Step now: busy 8.55 ms/token; remaining: dense Q4_K matvecs ~3.5 ms (near BW), attention ~1.0 ms (tile kernel, G=8), lm_head 0.47, router f32 matvec 0.5, prep/norm ~0.7, topk_moe 0.33.

## Session 7: toward 115 t/s @ n=39680 (Sage)
Baseline @39680 llama-bench tg64 92.3 +-2.6 ; server harness (graphs off, 39.6k ctx, nospec) 89.1 +-0.02.
Attention (G=8, kv=39k): 3 theories tested and refuted (combine step batching: no change; half2 P*V: -5%; nblk sweep x0.5..x8 flat 180-200 us => not parallelism limited). nvprof counters unusable here (process aborts). Left as is; G8 kernel stays opt-in.
Exact-arithmetic FFN tail fusion (MUL weights+7 adds -> 1 kernel; sigmoid+MUL+2 ADD -> 1 kernel; -120 launches/token): bit-exact, but 88.52+-0.29 (on) vs 89.12+-0.02 (off) at 39.6k => NO GAIN. Reverted. Conclusion: launch count is not the limiter; small elementwise fusions are worth <=~1% each.
GPU clocks 1328 MHz max, no throttle reasons.
Agent findings: tile attention fixed cost is latency-shaped (one tile/block, no cp.async on sm_60); research: PDL needs sm_90; fusion + one-shot P2P AllReduce fused with residual+norm are the remaining ideas; a megakernel ceiling ~15% from here.
AR upper bound (GGML_CUDA_AR_SKIP=1, timing only, all 80 all-reduces/token removed): 90.3/92.3 -> 99.8 t/s @39680 (llama-bench). Even a zero-cost AllReduce is +~9 t/s (~10%) => AR fusion cannot reach 115 alone; realistic fused-kernel gain ~+3-4 t/s.

## Session 8: attention microbenchmark (attn_bench/, standalone, L2 flushed per iter, G=8 D=256 Q8_0 n_kv=39680, 1 KV head)
floor (pure stream of K+V, 21.6 MB): 45.5 us @475 GB/s.  current kernel: main 141.9 + combine 19.0 = 161 us.
phase removal (compile-time): no PV 86.2 | no QK FMAs 112.2 | neither (K loads + softmax skeleton) 73.0  => QK math ~30 us, PV ~56 us, K-load pattern ~50 us over floor.
Cause of K-load cost: lane-per-position reads own 272 B row with 17 uncoalesced 16 B loads; 16 warps/SM thrash L1.
Prototype A (coalesced 8.7 KB tile -> smem -> lane rows, 4 warps/SM, 96 regs): loads-only 32.4 us; with fp32 QK 73.1 us; with half2 QK 65.4 us (K half only).
=> staged loads are near floor, but load and compute are not overlapped (single-buffered, 4 warps/SM): compute adds 33-41 us on top.
Best-case redesign (double-buffered K and V, half2 both, smaller combine): est ~100 us vs 161 us => ~0.6 ms/token (~6%). Not enough for 115 alone.
Session 8 result: staged GQA-8 decode kernel integrated (fa_gp100_dec8_kernel; GGML_CUDA_FA_GP100_DEC8=0 disables; 1 token, 272 B contiguous rows).
Design: coalesced 16-pos K tiles -> smem with next-tile register prefetch; half-warps split dims; 8 warps/SM; half2 QK + per-tile half2 PV folded into fp32; online softmax fp32.
Standalone: 161 us -> 112 us (exact fp32 variant 132 us); in-ggml perf case 134.7 -> 93.2 us @38960. FA suite 2951/2951. Numerics: mean |dlogp| 0.0062 vs previous build, 0.0092 vs original binary.
End-to-end @39.6k ctx (server harness, nospec, graphs off): 88.96 -> 90.32 t/s (+1.5%; expected ~4% from 10 layers x 41 us).

## Fused K-quant kernels, "p60 km" (11-12 December 2026)

Patch: `patches/branches/gp100-sage-p60km.patch`. Sage-A1.5 Q4_K_M on 2x P100, layer split, Q8_0 KV. The earlier
fused kernels only matched Q8_0 weights, so Q4_K_M ran the generic path.

| Step | Change | Measured (t/s) |
| --- | --- | --- |
| km | fused GDN, MoE and attention kernels read Q4_K / Q6_K rows | plain decode at T=1.0: 78.1 to 125.4; with them switched off, bit-identical to the old build; fused against generic, mean abs. logprob difference 0.0069 |
| km2 | fused GQA attention on Q8_0 KV | at 39.7k context, 62.6 to 95.0 |
| km3 | fused KV quantizer and transforms, bit-identical to the generic ones | at 39.7k context, 98.6 |
| km4 | output-head kernel; token embedding copied to resident memory | llama-bench 125.4 at depth 0, 105.4 at 39.7k; server, one stream at T=1.0, 119.4 |
| km5 | multi-token kernels for MTP verification | MTP 137.0 against 122.4 plain at depth 0 (other launch flags than above), but 5-9% slower than plain at 39.5k with production flags |
| km6 | rollback slots for n-gram drafting | |
| km7 | large Q6_K head computed in MMVQ-sized column chunks | fixes a crash from a 970 MiB temporary under parallel load |

MTP is left off in the deployed units: it needs a smaller context to fit and slows parallel requests.
