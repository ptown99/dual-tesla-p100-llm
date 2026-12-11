# S2 Pro on two P100s: what was changed and why

Fish Audio S2 Pro (speech model) running on s2.cpp (github `rodrigomatta/s2.cpp`, commit `2c33261`),
GGUF Q6_K. All of it is under `/mnt/vault/s2cpp`. The S2 Pro licence is non-commercial.

## Model shape

- Main "slow" transformer: 36 layers, width 2560, 32 query heads, 8 KV heads, head size 128,
  feed-forward 9728. Runs once per audio frame.
- Second-stage "fast" decoder: 4 layers of the same width, run 10 times per frame (one per codebook).
- A codec turns the codes into audio. Real time needs 46 ms or less per frame.

## Layout

| Path | Contents |
|---|---|
| `src` | original code, built (`src/build/s2`) |
| `src-fast` | optimized copy; its `ggml/` is the curated-tokenweave ggml |
| `src-prof` | original plus timers, used as the accuracy reference |
| `bench.sh`, `serverbench.sh`, `longbench.sh` | benchmarks (read them; env `GPUS`, `S2_TP`) |
| `out/` | logs, audio, `src-prof.codes` (reference codes) |
| `*.orig.cpp`, `s2_model.opt*.cpp`, `ggml-cuda.orig.cu`, `opt*.py` | backups and patch scripts |

`src-fast` is a git checkout with the changes uncommitted. Copies of the diffs are in `patches/`:
`s2-src.patch` (against s2.cpp) and `s2-ggml.patch` (against curated-tokenweave ggml).

Build:

```sh
cd /mnt/vault/s2cpp/src-fast
cmake -B build -DCMAKE_BUILD_TYPE=Release -DS2_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=60 \
  -DCMAKE_CUDA_HOST_COMPILER=g++-13 -DGGML_CUDA_GRAPHS=ON -DS2_AUTO_APPLY_LOCAL_PATCHES=OFF
nice cmake --build build --parallel 4
```

Run (one card; for two use `CUDA_VISIBLE_DEVICES=1,2 S2_TP=1`):

```sh
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 GGML_CUDA_GRAPHS_PRE_VOLTA=8 \
GGML_CUDA_P2P_AR_FP16=1 ./build/s2 -m ../models/s2-pro-q6_k.gguf -t ../src/tokenizer.json \
  -c 0 --codec-follow-backend --server -H 127.0.0.1 -P 3030
```

## Service

Installed and enabled on 2026-12-05 as `s2-tts.service`. Files are in `/mnt/vault/s2cpp/service`
(binary, libraries, tokenizer, `voices/`, `check-room.sh`, a copy of the unit).

- One card (GPU 1), `http://192.168.1.67:3030`, open to the home network with no password.
- `--max-tokens 768` is a hard ceiling per generation; a request can only ask for less.
- `check-room.sh` skips the start unless GPU 1 has 5000 MiB free. A skipped start is not retried:
  run `sudo systemctl start s2-tts` once there is room.
- While S2 is loaded, models that fill both cards (Sage 35B, Qwen 35B MoE) will likely fail to load.
- After rebuilding, copy `build/s2` and the `libggml*.so*` files into the service folder again.
- Tested from the PC on 2026-12-05 after unloading Sage: plain and sentence-streaming requests both work; about 5.1 GB used on GPU 1.

## The changes, in the order they were made

1. **Patched ggml swapped in** (GP100 Q6_K kernels, meta backend, P2P AllReduce).
2. **Codec regression fixed.** The new ggml made audio decoding 5x slower. In
   `conv-transpose-1d.cu` the inner loop tested every `k` for divisibility; it now steps by the
   stride (5 s down to 1.2 s). s2's own `conv2d-dw` patch was re-applied.
3. **Output head on the GPU** as fp16, only the rows from 151000 up (the sampler never picks lower
   ones). `norm.weight` moved to the GPU. Setup is `build_aux()`, called from both loaders.
4. **Flash attention** for the main model and decoder (`ggml_flash_attn_ext`, fp32 precision);
   prefill batched with an F16 causal mask padded to a multiple of 256.
5. **KV cache for the fast decoder.** It used to recompute the whole prefix for each codebook. It now
   processes one token per call. The first call must also cache position 0 (the hidden state);
   skipping it gave wrong but plausible output.
6. **Decoder graphs built once** per position (10 plans) and reused.
7. **Sampler:** partial sort over finite logits only; same top-k/top-p result distribution.
8. **Tensor parallel** (`S2_TP=1`): `s2_split_state()` splits `wqkv` (three segments), `w1`, `w3` by
   output rows, `wo` and `w2` by input columns, and the KV cache by head; everything else is
   mirrored. The fast decoder and codec stay on the first card. RMSNorm uses broadcast multiply,
   because the meta backend rejects explicit repeats.
9. **Main-model step graph reused.** The KV cache became `[head_size * kv_heads, max_len, layers]`,
   split on dimension 0, written with `ggml_set_rows` at an input position index, and read through a
   padded view plus mask. One graph per 256-token bucket (`StepPlan`), freed with the KV cache.
10. **Slow fallback kernel removed:** no `MUL_MAT + ADD` fusion for Q6_K on Pascal (`ggml-cuda.cu`).
11. **Long-audio decoding:** clips no longer than twice the codec history are decoded in one pass
    instead of once per 16-frame stride (12 s clip: 16.8 s down to 2.5 s, same audio).
12. **Server length cap:** `max_new_tokens` in a request can no longer exceed `--max-tokens`.

## Results (2026-12-05, GPT-OSS loaded alongside)

| | original | one card | two cards |
|---|---|---|---|
| Generation per frame | about 100 ms | 27 ms | 25 ms |
| Short reply (about 3.7 s audio), server | about 8 s | 3.0 s | 3.2 to 3.4 s |
| 11 to 12 s of audio in one block, server | about 35 s | 8.7 s | 9.1 s |
| First audio with sentence streaming | 8.8 s | 3.3 s | 3.6 s |

Single runs on a shared machine, so treat small differences as noise.

## Where the time goes now

- Fast decoder: about 1.3 to 1.5 ms per call, 10 calls per frame. Mostly weight reading, so it is
  near the memory limit. Options: split it across the cards (estimated a few ms per frame), or a
  smaller quant for it (changes quality).
- Main model: about 14 ms on one card, 12 ms on two.
- Not retested: frame-by-frame (low latency) streaming, which was far slower in the original.

## Accuracy check

```sh
cd /mnt/vault/s2cpp
S2_FORCE=out/src-prof.codes ./bench.sh src-fast force --top-k 1 -max-tokens 130
grep AGREE out/force.log
```

The original build against itself scores semantic 113/125 and other 1040/1125. Optimized builds
score 112 to 114 and about 1019 to 1029.

## Debug switches and loose ends

- `S2_NOREUSE=1` disables main-graph reuse. `S2_DUMP` prints codes. `[PROF]` timers print at exit.
- Always pass `-max-tokens`; a runaway generation once filled a card.
- The "CUDA Graph id N reused" debug line is removed (many per frame with two cards).
- Saved voice `mint` is in `service/voices` (built on the CPU with `--save-voice`; no GPU needed).
  Requests send `voice=mint`. A 27 s reference adds about 0.7 s of prefill per sentence.
- Uploading a reference clip needs about 2.3 GB free for encoding. If it fails the request now errors
  (it used to speak in a random voice with HTTP 200).
