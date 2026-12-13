# Patches outside the numbered series

`scripts/build.sh` applies only `patches/*.patch`, so nothing here is applied by it.

| Patch | Applies to | Checked | What it does |
| --- | --- | --- | --- |
| `gp100-sage-p60km.patch` | upstream + baseline + `0001` to `0037` | `git apply --check` on a fresh rebuild; that rebuild matches the tree the patch was made from. Not compiled from the rebuild. | Fused kernels for Q4_K_M / Q6_K (Sage-A1.5), fused attention on Q8_0 KV, n-gram rollback slots, chunked Q6_K output head |
| `curated-ngram-rs-seq.patch` | the curated-tokenweave working tree | `git apply --check` there | `ngram-mod` drafting on recurrent-hybrid models (Nemotron): requests rollback slots |
| `curated-faster-top-p.patch` | the curated-tokenweave working tree | `git apply --check` there | Top-p without a full sort |

The curated-tokenweave tree carries local changes of its own, so the last two are not reproducible from this
repository alone.
