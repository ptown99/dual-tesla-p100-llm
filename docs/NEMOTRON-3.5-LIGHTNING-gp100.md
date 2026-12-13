# Nemotron 3.5 Lightning 30B-A3B on two Tesla P100s (December 2026)

Q4_0 weights, Q8_0 KV, `-sm tensor`, sampled at temperature 1.0. Figures were measured on the homelab; the
binaries are the curated-tokenweave tree plus the two patches in `patches/branches/`.

## What helped

- **n-gram drafting.** `ngram-mod` needs rollback slots on this recurrent-hybrid model
  (`curated-ngram-rs-seq.patch`). With n-match 12 and n-max 4: copying 181.6 t/s and editing 170.5 t/s against about
  103 for new text. Rollback was checked against a direct library test. Six drafts or more fall off.
- **Sampler.** At top-k 0, top-p sorting cost about 2.6 ms a token; `curated-faster-top-p.patch` cuts it to 1.34 ms with the
  same picks. Server throughput went up 4-8%.
- **Batch size for prefill**, at 64k context: ub 512 1565 t/s, 1024 1788, 2048 1990, 4096 2058.

## What did not

- MTP loads on tensor split only with `--no-spec-draft-backend-sampling`, and slows new text.
- Two further fused-MoE kernels for multi-token steps gave no gain in the full model (one was slower).
- With four parallel slots, drafting roughly halves total throughput.

## Units

| Unit | Shape |
| --- | --- |
| `llama-nemotron-3.5-lightning` | 256k, 4 slots |
| `llama-nemotron-3.5-lightning-np1` | 90k, 1 slot, n-gram, reasoning off |
| `llama-nemotron-3.5-lightning-1m` | 1M context, 1 slot, n-gram |
| `llama-nemotron-3.5-lightning-multi` | 5 slots sharing 1M, for one agent plus four sub-agents |

The model cannot rewind its recurrent state, so a follow-up is fast only when it extends the previous prompt
exactly and lands on the same slot. `router/router.py` keeps each conversation on its own slot for the `-multi` unit.
