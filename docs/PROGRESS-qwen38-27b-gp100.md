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
