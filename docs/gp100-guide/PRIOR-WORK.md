# What earlier GP100 work found

> Compiled on 2026-12-05 by a helper agent that only read files and ran nothing. Only the main points in
> README.md were spot-checked. Line numbers drift, so search by function name. Paths are on the homelab.

## 1. Documents, and how far to trust each

Most authoritative and current (measured, versioned, cross-referenced):

- **/opt/llama.cpp-p100/p100-docs/** (README.md, CHANGES.md, FINDINGS.md, BUILD.md, QUICKSTART.md, THREE-GPU.md, archive-README.md, bundle-README.md). This is the Kmic-68 fork's record. CHANGES.md has 15 sections, each with commits and measured effects. FINDINGS.md has the "what binds / what worked / what was reverted / how measurements lied" analysis. Upstream base is f46bc30cb (2026-09-22). Trust: high for its own shape (head size 256, GQA 6, 2x P100 PCIe, Qwen3.8-27B Q6_K, q4_0 KV). Its own warning: "they're untested elsewhere, not proven safe there."
- **/opt/llama.cpp-p100/p100-handoff/** (README.md, CORPUS.md, VERIFICATION.md, tools/MEASURE.md, tools/README.md, tools/*). VERIFICATION.md is the numerical audit: bit-exact vs. merely equal, whole-graph tensor hashing, KL and LiveCodeBench results. CORPUS.md explains why the perplexity gate corpus matters. tools/MEASURE.md describes the fast harnesses. Trust: high for method. Note: VERIFICATION.md's scope note says later changes were not re-audited. CORPUS.md and FINDINGS.md point to ../HANDOFF.md and ../OPTLOG.md, which I did not locate in the directories I read.
- **/opt/llama.cpp-p100-mega/.shinbunbun/** (README.md, docs/benchmarking.md, docs/patches.md, patches/*.patch headers). This is shinbunbun's 43-patch set (the index says 29 patch files). Its benchmarking.md is the best general A/B methodology doc here. Trust: high. Its own docs say each patch is measured on sm_60 only, with a stated scope tag.
- **/opt/qwen36-p100-patches/** (README.md, patches/0001-0037, results/). Builds on shinbunbun's set for Qwen3.5/3.6 MoE. Opt-in env flags (GGML_CUDA_P60_*). Its INVAR and EXACT modes are the clearest statement of batch-invariance, which matters for speculative decoding. Trust: high for its model; shape-specific.
- **/opt/llm-build/p100-llamacpp/repos/p100-llama-cpp/** (README.md, docs/fp16-mmvq.md, docs/negative-results.md, docs/concurrent-decode.md, docs/long-context-attention.md, docs/delta-net-fusions.md, docs/kv-cache-type.md, docs/power-and-thermal.md, docs/further-work.md). Patch series 0001-0018 on b10660. Good "what doesn't work" doc. Trust: high. Its README says the MMVQ and negative-results claims are measured on the homelab box.
- **/opt/llm-build/p100-llamacpp/repos/llama-cpp-p100-patches/** (README.md, README.ja.md, docs/). This is shinbunbun's upstream repo as a clone. Its README states the GP100 thesis. Trust: high.
- **/opt/llm-build/p100-llamacpp/repos/P100-frostbite/** (CLAUDE.md, docs/INVARIANTS.md, docs/PROFILING.md, docs/TOOLCHAIN.md, docs/WORKFLOW.md, docs/ROADMAP.md, REVIEW.md). Pre-hardware: its README says "nothing has run on a P100 yet, so there are no performance claims here." Its rules are still the most explicit checklist for a new kernel: sm_60-only features, shared memory budget, numerics, reporting. Trust: good for rules, no numbers. Do not use it as evidence for performance.
- **/opt/qwen36-p100-patches/** and **/opt/llm-build/p100-llamacpp/repos/p100-llama-cpp/** overlap heavily with each other and with shinbunbun's set. Treat them as one lineage.
- **/opt/p100-benchmarks/** (FLASH_ATTENTION_FAST_FP16_P100_APPROACHES.md, P100_OPTIMIZATION_AND_BENCHMARK_REPORT.md, plus logs and JSON). Lower reliability. The FA doc states "Silent Token Flips (1 in ~25)" and "720 GB/s" without a visible method. The report claims a "PPL 1.0014" on 4 chunks at ctx 2048, which is too weak a gate to back its claims. Use only for the list of approaches, and check the numbers.
- **/opt/p100-llama-experimental/** AGENTS.md and CLAUDE.md. AGENTS.md is upstream llama.cpp contributor policy, with no P100 content. CLAUDE.md only points at AGENTS.md. Its docs/ has upstream docs and one P100-related mention in llguidance.md, which I did not read. Not useful for GP100.
- **/opt/llama.cpp/AGENTS.md**: grep for p100/pascal/sm_60/gp100 returned nothing. Excluded.
- **/home/mimi/*.md**: grep found 9 P100-related Nov-21 experiment notes (align256_experiment.md, bench_27b_dv.md, crossport_27b_q4_0.md, crossport_27b_to_9b.md, issue_slot_experiment.md, q8_experiment.md, research_15pct_gap.md, soa_experiment.md, staged_b32_result.md). I did not read these; they are not checked.
- **/opt/benchmarks/** SESSION_HANDOFF.md (first ~1.5 KB read) and BENCHMARK_REGISTRY.md (not read). The handoff contains a hard safety rule about GPU 0 (Quadro M2000, 25 W) that the operator must honour.
- Not read: /opt/llm-build/p100-llamacpp/llama.cpp-curated, llama.cpp-sm60-opt, results/. Out of the stated scope.

## 2. GP100 hardware facts the docs rely on

- **No DP4A on sm_60.** `__dp4a` is sm_61+. Stated in fp16-mmvq.md ("sm_60 is below GGML_CUDA_CC_DP4A (610)"), llama-cpp-p100-patches/README.md, and FINDINGS.md ("sm_61 cards (GTX 10-series, P40) have real DP4A"). Emulation uses PRMT plus XMAD/vmad (CHANGES.md §1; patch 01 in shinbunbun's set).
- **No tensor cores.** No wmma, no mma.sync, no BF16, FP8, cp.async, ldmatrix (INVARIANTS.md INV-ARCH-001; FA doc §1.1).
- **FP16 rate.** HFMA2/half2 is full-rate and gives 2x the FP32 rate (INVARIANTS.md; fp16-mmvq.md). Measured: HFMA2 on subnormal operands at 14.98 vs 14.96 TFLOP/s (fp16-mmvq.md). Peak figures conflict: 19.05 TFLOPS fp16 at 1328 MHz (/opt/p100-benchmarks not used; /opt/p100-llama... see GOAL-PREFILL300.md, which is in /opt/llama.cpp-p100/p100-handoff/GOAL-PREFILL300.md) vs 21.2 TFLOPS in the FA doc (/opt/p100-benchmarks/FLASH_ATTENTION_FAST_FP16_P100_APPROACHES.md §1.1). Use GOAL-PREFILL300.md's arithmetic, which is derived from the clock.
- **Half-rate ops.** On GP100, PRMT and shifts are half rate; LOP3 and HFMA2 are full rate (fp16-mmvq.md). Count them double when estimating cost.
- **Memory.** Spec 732 GB/s (CHANGES/FINDINGS and FA doc, which says 720). Achievable about 605 GB/s per card, decode about 490 GB/s effective (FINDINGS.md). fp16-mmvq.md uses 608 GB/s. profiling docs mention 732 or 549 GB/s "variant" without a source. Use the measured ~605.
- **Shared memory.** 48 KB per block, 64 KB per SM, no opt-in above 48 KB (INVARIANTS INV-ARCH-002; FA doc). llama.cpp's MMQ refuses devices under 48 KB per block (INVARIANTS).
- **Clocks and power.** Boost 1328 MHz, sags toward 1101 MHz on long runs (benchmarking.md). Under prefill the cards hit their power cap and settle near 1290 MHz (FINDINGS.md). Power caps differ across docs: 175 W (p100-docs), 250 W (fp16-mmvq.md), 125 W and 150 W (THREE-GPU.md). Record the cap with every number.
- **Alignment.** Every quantized block is 2 mod 4 bytes; a q4_0 block is 18 bytes (FINDINGS.md; CHANGES §1). Direct 32-bit loads need two 16-bit loads. Staging in shared memory fixes it (CHANGES §1).
- **Occupancy.** Forcing fewer registers is monotonically slower, even with zero spills (FINDINGS.md).
- **ECC.** Costs nothing on HBM2, so leave it on (FINDINGS.md).
- **Interconnect.** Two cards, PCIe, no NVLink. Internal AllReduce assumes NVLink and was 17% slower here (BUILD.md; FINDINGS.md).
- **Launch cost.** Batch-1 decode issues about 4572 kernel launches per token. On one card the whole token is one CUDA graph and graphs changed nothing (negative-results.md, CUDA graphs section).
- **ncu on GP100.** Unverified in CUDA 12.8 (TOOLCHAIN.md; PROFILING.md). nsys works (FINDINGS.md; PROFILING.md).

## 3. Methodology

Bottleneck identification:
- Use nsys for the system view and per-kernel share (FINDINGS.md; PROFILING.md). Use nvprof per-kernel durations in situ, which matched an ablation build to 0.5% (fp16-mmvq.md). Use GGML_CUDA_OP_PROFILE=1 for per-op time (GOAL-PREFILL300.md).
- Check the arithmetic against the roofline: achieved GB/s vs. bandwidth, and achieved TFLOPS vs. clock-derived peak (GOAL-PREFILL300.md; PROFILING.md).
- Count SASS instructions with `cuobjdump -sass` and ptxas `-v` (volta-fa lessons via TOOLCHAIN.md; CHANGES §1). The frostbite tool `bin/sm60-report.py` reports regs, spills and smem; it is not present on the homelab as far as I checked. Spill > 0 is a failing result (CLAUDE.md, frostbite).
- Ask whether the kernel is load-structure bound before trimming instructions: a loads-only variant ran as fast as the real kernel (fp16-mmvq.md).

Kernel validation:
- Op level: `test-backend-ops perf -o FLASH_ATTN_EXT -p "kv=262144,nb=1,.*type_K=q4_0"` (MEASURE.md). `-p` filters by regex, so one shape takes about 7 s. Full FA suite takes about 7 minutes. Check for a live server first: `perf` silently skips large-kv cases when VRAM is occupied and still prints "passed" (MEASURE.md; FINDINGS.md).
- Op-level correctness: `test-backend-ops` (about 14,600 cases in FINDINGS.md). Its NMSE bounds are per-type; llama.cpp's mmvq.cu comments cite a 5e-4 NMSE bound for MUL_MAT and state that q4_1 at higher rows exceeds it. I did not verify the default constant in tests/test-backend-ops.cpp. The max_nmse_err() overrides (line ~2441) estimate the error from one quantized value being off by one.
- Bit-exactness: exhaustive CPU enumeration for integer routines (dp4a, unpack, fastdiv), static reduction-order analysis, and whole-graph FNV tensor hashing via tensor-hash-harness.patch (VERIFICATION.md Method).
- Numerical gate: perplexity against a pinned corpus, `tools/gate.sh` (BUILD.md). The gate band is 2.6209 ± 0.0199 on ppl-orig.txt, not the other corpus at 2.7554 (CORPUS.md). Run it early: a change that passed 3949/3949 op tests still produced NaN in real inference (FINDINGS.md; BUILD.md).
- KLD: decode path vs a Q8_0 reference at `-ub 1`, and multi-token at `-ub 5` (fp16-mmvq.md). Against an all-fp32 run for prefill (README.md, p100-docs). Noise floor: stock vs itself at a different batch size gives KLD 0.0039 (qwen36 README).
- Task-level: LiveCodeBench v6 easy+medium 53/60 = 88.3% vs published 90.3% (VERIFICATION.md). Use vendor sampling (temp 0.6, top_p 0.95, top_k 20). Greedy gave 0/5 on hard problems and was a harness artifact (VERIFICATION.md).

Performance A/B:
- Use one binary with a runtime kill switch, not two builds (benchmarking.md "Prefer one binary with a runtime switch").
- Interleave arms, reverse order in the second half, gate on GPU temperature before each run (benchmarking.md; fp16-mmvq.md). Discard warmup (FINDINGS.md "Warm cards").
- Run a null A/B to learn the noise floor. shinbunbun measured SD 0.169% over 3 prompts, 0.068% after dropping one bimodal prompt (benchmarking.md).
- Include a no-op arm. One run was discarded when the no-op arm came in at 3 (benchmarking.md).
- Generation length at least 512 tokens for decode at depth. -n 128 gave 12.2 t/s when the truth was 21.5 (FINDINGS.md; MEASURE.md).
- Use a realistic sampler for speculative decoding. Greedy inflates acceptance (benchmarking.md).
- Benchmark prefill on random data, not zeros: zeros draw less power and read 17-18 TFLOPS (FINDINGS.md).
- Build for sm_60 only. The Pascal tuning in mmvq.cu is gated on `__CUDA_ARCH_LIST__ == 600`, and adding a second arch silently turns it off (BUILD.md). After editing a .cuh, touch the includers (BUILD.md).

## 4. Lessons

Measured to help (with their scope):
- **Stage the q8_1 activation in shared memory.** The largest single decode win. Every block re-reads the activation, so the activation sets the cost, not the weights (CHANGES §1; FINDINGS.md). Decode went from 17.51 to about 31 t/s with the §1 set together.
- **fp16 mmvq path for K-quants.** 25.04 to 33.22 t/s tg128; more accurate than the q8_1 path (1.1e-3 vs 1.2e-2 relative RMS on a Q5_K tensor) (p100-llama-cpp/docs/fp16-mmvq.md). Scope: batch-1 and multi-column MMVQ for listed types.
- **DP4A emulation via vmad.** +6.5 to 6.8% decode, numerically identical (llama-cpp-p100-patches patch 01; patch set README). Bit-exact, proven exhaustively (VERIFICATION.md).
- **rows-per-block = 4 for sm_60.** +23.0% on llama-bench tg32 at 9B Q4_0, but llama-bench has no speculation, so this is the number to re-check in the real workload (benchmarking.md, "wrong harness").
- **Dequantize the KV tile into shared memory, not the whole cache.** Upstream converted the full q4_0 cache to f16 per call, 4.15 ms per call at 262144 context. Freed 512 MiB per card (CHANGES §2; FINDINGS.md).
- **Tile width = batch.** A 5-token verify padded into two 4-token tiles wasted 37%. Width 36 fits GQA 6 and power-of-two columns (FINDINGS.md).
- **Per-tile fp32 fold for fp16 accumulation.** Costs 2.4% and keeps the error near 3e-6 at 262144 KV, where a half2 accumulator grows as sqrt(context) (FINDINGS.md table). Extending the sm_61 FAST_FP16 exemption to sm_60 costs 17 to 90% (FINDINGS.md).
- **cuBLAS ALGO6 for fp16 prefill GEMMs on Pascal.** 10x more accurate than the default at every shape tested, 63% faster at pp512 (CHANGES §5; fccdafca1).
- **Hide the tensor-parallel exchange.** Chunk the matmul and overlap the send with the next chunk. +4.5%, bit-identical (FINDINGS.md).
- **Prefix-length causal mask instead of an n_kv x n_tokens mask.** Saves about 1 GiB per card at 262k (FINDINGS.md).
- **CUDA graphs on the speculative path.** +6.7% there; -2% on plain decode, so opt-in (FINDINGS.md; CHANGES §7).
- **Persistent layer kernels and draft-vocab reduction.** These are the big decode wins in the Qwen3.6 MoE set, but they are model-specific (qwen36 README: decode 68.0 to 125.7 t/s on Qwen3.6-35B-A3B; MTP draft vocab 248k to 32k).

Measured NOT to help, or wrong:
- CUDA graphs on one card: +0.02% (negative-results.md, "decisive test"). On two cards, -1.4% in the same doc.
- MMVQ fusion: -2.1% (negative-results.md).
- half2 accumulation of the KQ dot product: -20% time, reverted; the rounding error per lane grew by a factor of 1.22 (FINDINGS.md).
- Internal AllReduce on PCIe Pascal: -17% (FINDINGS.md).
- Doubling the shared-memory stage: slower, because occupancy fell from 14 to 9 blocks/SM (FINDINGS.md).
- Wide loads in the q4_0 dequant: +7% time (q4_0 blocks are 18 bytes) (FINDINGS.md).
- A vec-kernel thread remap passed 3949/3949 op tests and produced NaN in real inference (FINDINGS.md).
- Changing the fattn-vec half2 accumulator (CUDA builds already use float2) cost 16% of decode for nothing (FINDINGS.md "Don't also fix fattn-vec.cuh").
- VDR 1 to 4 for Q6_K and calc_nwarps 4 to 2 were refuted by a static reduction-order analysis (VERIFICATION.md table). The "better, not worse" rationale is in VERIFICATION.md.
- Block-sparse prefill attention: about 2% skippable at 128x128 granularity on this model. Dead end (GOAL-PREFILL300.md).
- cuBLAS ALGO3 was not bit-exact (VERIFICATION.md). Later reverted for wide GEMMs (CHANGES §5).
- n_draft 4 to 6 at depth: listed in FINDINGS.md's reverted table with "+1.9%" and acceptance falling from 81% to 70%. The table lists it as reverted, so the sign and reason are ambiguous as written.
- Tensor-parallel 3-card prefill: NCCL helps prefill a lot, but that is a 3-card, PCIe, specific-host result (THREE-GPU.md). Two-card gain "probably smaller, not measured."
- Per-kernel standalone rankings can invert in situ: a Q5_K body 18% faster standalone was 18% slower in the model (fp16-mmvq.md). Rank variants in situ.

## 5. Pitfalls and warnings

- **Hardware safety, homelab.** /opt/benchmarks/SESSION_HANDOFF.md states GPU 0 (Quadro M2000) is capped at 25 W and must not run compute. Rin has also said never to touch it. Any build or run must pin CUDA_VISIBLE_DEVICES to the P100s (PCI bus ids), and the handoff says to use CUDA_DEVICE_ORDER=PCI_BUS_ID.
- **Wrong corpus.** ppl.txt (422,246 bytes) reads 2.7554 on every build; ppl-orig.txt (420,098 bytes) is the gate file. Never compare across them (CORPUS.md; VERIFICATION.md).
- **Stale .so.** Copied builds load build-opt's libggml-cuda via RUNPATH. Two kernels agreed to seven digits, which was the tell (FINDINGS.md item 6). Set LD_LIBRARY_PATH to the build's own directory.
- **Stale objects.** Header edits may not rebuild template instances. Touch the includers (BUILD.md; FINDINGS.md item 7).
- **Library size.** libggml-cuda.so grew from 374 to 530 MB and broke 262144-context cudaMalloc (BUILD.md). Check it first if long context stops starting.
- **Silent skips.** test-backend-ops perf skips large-kv cases when VRAM is occupied and still reports passed (MEASURE.md).
- **Check the power cap and clock with every number.** Caps across docs are 125, 150, 175 and 250 W. Clocks vary from 1101 to 1328 MHz (benchmarking.md; THREE-GPU.md).
- **Two races passed the op suite for weeks.** The suite runs ops with host syncs between them, so it cannot see cross-stream races. Fixes: GEMM attention softmax overwriting scores; TP peer copy overwriting the all-reduce buffer. Repro needs repeated unsynchronised runs, deliberate delay injection, or an in-op self-check (FINDINGS.md; VERIFICATION.md).
- **Upstream AFT/FAST_FP16 exemption.** Enabling FAST_FP16_AVAILABLE on sm_60 causes overflow (65,504 limit) and NaN/underflow issues (FA doc §2). The p100-docs fix is per-tile fp32 fold, not the exemption. The FA doc's "1 in 25 token flips" figure is unsourced.
- **Model-shape gating.** Many paths are gated to head size 256 and GQA 6, or to gated delta-net models. They are untested on other shapes (README.md Caveats; BUILD.md). Also gate by __CUDA_ARCH__ == 600 vs GGML_CUDA_CC_PASCAL vs the DP4A macro. Note that GGML_CUDA_CC_PASCAL is 600 and so excludes sm_61 when tested as "== PASCAL" (negative-results.md; mmvq.cu line ~106).
- **Bit-exact is not gate-equal.** A matching perplexity does not prove bit-exactness; five significant figures over 30 chunks cannot see low-bit changes (VERIFICATION.md).
- **Commit provenance.** Upstream rules in AGENTS.md (human understanding, no unreviewed AI code) apply to upstream PRs. The p100 fork's own commits carry AI trailers, which its README flags (README.md Caveats; p100-experimental/AGENTS.md).
- **Crash core dumps.** A crashing server writes a multi-GB core that can fill / and make every later command fail with ENOSPC. Set ulimit -c 0 (MEASURE.md).
- **Do not use --slot-save-path at 229k context.** The KV cache is about 20 GB (MEASURE.md).

## Checklist for a new-model agent (synthesised from the above, not from one document)

1. Check the gate: is the model's head size or GQA in the Pascal-tuned set? If not, the existing paths are stock. Decide whether to gate, not to replace (README.md Caveats).
2. Profile with nsys and op-profile first. Find the share of mmvq, flash attention, GDN and the rest (FINDINGS.md; GOAL-PREFILL300.md).
3. Check if the bottleneck is instructions, loads or power before changing code (FINDINGS.md; fp16-mmvq.md).
4. Write the kernel behind a kill-switch env var (benchmarking.md; qwen36 README).
5. Run `test-backend-ops -p <shape>` for speed and parity, then the full op suite (MEASURE.md).
6. Run gate.sh perplexity on ppl-orig.txt, and a decode-path KLD at -ub 1 and -ub 5 against a Q8_0 or fp32 reference (fp16-mmvq.md; VERIFICATION.md).
7. Run an interleaved A/B in one session with a null arm and a no-op arm, temperature-gated, with a realistic sampler and >= 512 generated tokens (benchmarking.md; FINDINGS.md).
8. Record GPU variant, power cap, driver, CUDA, commit and baseline commit with every result (INVARIANTS INV-PERF-001; PROFILING.md).

Recommended reading order for a new agent: p100-docs/FINDINGS.md, p100-docs/CHANGES.md (sections 1, 2, 5), p100-handoff/VERIFICATION.md (method), p100-handoff/tools/MEASURE.md, .shinbunbun/docs/benchmarking.md, repos/p100-llama-cpp/docs/negative-results.md, repos/p100-llama-cpp/docs/fp16-mmvq.md, P100-frostbite/docs/INVARIANTS.md.

Caveat: all of the above is from the homelab documents as read. I did not verify any number by running anything, and I did not read the unread files listed in section 1.
