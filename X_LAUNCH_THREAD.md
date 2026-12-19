# Hybrid-Blend — X Launch Thread (Ready to Post)

## Post 1 (Hook + Core Visual: attach `fig1_4b_needle_anywhere_accuracy_kl.png`)
CacheBlend & LMCache break on modern hybrid LLMs.

75% of Qwen3.5's layers are recurrent Gated DeltaNet states — you can't just concatenate them when merging parallel subagent reports or reordered RAG chunks.

So we built **Hybrid-Blend** and verified it end-to-end on real Qwen3.5 (0.8B, 2B, 4B):

- **100% Exact-All** on 32-layer Qwen3.5-4B (needle-in-middle & needle-at-end)
- **6.45x real GPU speedup** at ~5K tokens with only **5% sparse refresh** (PPL 3.24 vs 3.29 full prefill!)
- **12.3x–50.5x speedup** at 0% recompute on 24-layer 2B/0.8B

Code + raw JSON receipts (MIT): https://github.com/l4rp7/hybrid-blend

🧵 1/5

---

## Post 2 (The Math: Exact WY Monoid Bridge)
Why do hybrid models break non-prefix KV caching?

In a 3:1 Gated DeltaNet + Full-Attention model (like Qwen3.5), each GDN layer maintains a matrix state `S ∈ R^{H × d_k × d_v}` updated via non-commutative Householder-like delta rules.

Hybrid-Blend compresses any independently prefilled chunk (or untouched gap) into an exact **Chunked-WY Affine Monoid** `(Φ, B)` such that:

`S_out = Φ · S_in + B`

Verified against Qwen3.5's native `torch_chunk_gated_delta_rule` across ALL layers:
- 24-layer 0.8B (fp32): max rel err **1.18e-6**
- 32-layer 4B (fp16): max rel err **1.82e-3**

2/5

---

## Post 3 (The 32-Layer Scaling Wall We Caught)
We didn't stop at 0.8B/2B.

On 24-layer Qwen3.5-0.8B & 2B, zero-recompute iWSP-Gated Monoid Blending hit **100% Exact-All** (`11.8 ms`, 12.3x speedup on T4).

On 32-layer Qwen3.5-4B, pure 0%-recompute monoid ran in a flat **16–19 ms** up to 5,193 tokens (**374x–410x faster** than full prefill!) — **but accuracy dropped** because stale KV states in the 8 Full-Attention layers diverge across deep stacks.

3/5

---

## Post 4 (The Fix: Query-Guided Scout + Causal Halo — attach `fig2_4b_long_context_scaling.png`)
Naive "refresh the first 10% of each chunk" cheats when facts sit at token 0 and fails when facts sit in the middle or end.

Hybrid-Blend v4 fixes this cleanly:
1. Run one fast query scout over the 8 Full-Attention layers to find query-relevant tokens *anywhere* in the chunks.
2. Apply a `+8`-token **causal right-halo** so answer values immediately right of key labels stay inside refreshed blocks.
3. Refresh only **5%–10%** of tokens on GPU and jump the untouched **90%–95%** via exact WY monoids.

Result on Qwen3.5-4B (needle-in-middle/end, Tesla T4):
- **100% Exact-All (10/10)** at 10% refresh (`7.9x` lower 1st-token KL than 0%-monoid)
- At **4,587 tokens**, **5% refresh** hits **6.45x real GPU speedup** (729 ms vs 4,701 ms Oracle), **4.3x lower KL** than naive Seam-10%, and **3.24 PPL** (Oracle: 3.29) — *even without `fla` Triton kernels*.

4/5

---

## Post 5 (Repo + Preprint)
Everything is open-source (MIT) with zero cherry-picking — including the exact scripts, all 4 raw Kaggle/T4 JSON receipts, and the full technical preprint:

Repo: https://github.com/l4rp7/hybrid-blend
Built for late-2026 hybrid GDN + Attention serving engines (vLLM / SGLang / LMCache).

5/5
