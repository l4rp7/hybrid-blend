# Hybrid-Blend: Non-Prefix Cache Composition for Hybrid Gated DeltaNet + Attention LLMs

[![License: MIT](https://img.shields.io/badge/License-MIT-teal.svg)](LICENSE) [![Zenodo DOI](https://img.shields.io/badge/Zenodo-10.5281/zenodo.25432029-0f4c5c.svg)](https://doi.org/10.5281/zenodo.25432029) [![Hugging Face](https://img.shields.io/badge/HuggingFace-Dataset-f59e0b.svg)](https://huggingface.co/datasets/L4rp7/hybrid-blend)
[![Models: Qwen3.5 0.8B / 2B / 4B](https://img.shields.io/badge/Verified-Qwen3.5%200.8B%20%7C%202B%20%7C%204B-0f766e.svg)](receipts/)

**Hybrid-Blend** enables **non-prefix cache composition** (reordering and merging independently prefilled RAG chunks or parallel subagent contexts) for late-2026 hybrid linear-attention + full-attention LLMs such as **Qwen3.5** (3:1 Gated DeltaNet + Full Attention with `partial_rotary_factor=0.25`).

Unlike standard KV-cache-only blending (CacheBlend / LMCache), hybrid models store 75% of their layers in non-commutative recurrent **Gated DeltaNet (GDN)** state matrices $S \in \mathbb{R}^{H \times d_k \times d_v}$ that cannot be concatenated. Hybrid-Blend solves this with three verified components:

1. **Exact Chunked-WY Affine Monoid Bridge ($\Phi_i, B_i$):** Compresses any GDN chunk or untouched gap into an exact linear-affine state operator $S_{\text{out}} = \Phi_i S_{\text{in}} + B_i$ (verified against native `Qwen3.5` `torch_chunk_gated_delta_rule` to **$1.18 \times 10^{-6}$** on 24-layer `0.8B` fp32 and **$1.82 \times 10^{-3}$** on 32-layer `4B` fp16 across all layers).
2. **iWSP-Gated Layer-Wise Monoid Blending (24-Layer Regime, 0% Recompute):** Inspired by interpretable weight-space programming (`arXiv:2611.18114`), per-layer binary gates selectively apply exact monoids where recurrent memory helps while preventing stale upper-layer drift—achieving **100.0% Exact-All** on `Qwen3.5-0.8B` (**50.5x** speedup) and `Qwen3.5-2B` (**12.3x** speedup, `11.83 ms`).
3. **Query-Guided Full-Attention Scout + Causal Right-Halo + Monoid-Bridged Sparse Refresh (`v4`, 32-Layer Regime):** Solves the 32-layer `Qwen3.5-4B` stale-KV accuracy wall without needle-position cheating. A single lightweight query scout over the 8 Full-Attention layers locates query-relevant spans anywhere in the chunks (middle or end), expands them by a `+8`-token causal right-halo, refreshes only 5%–10% of tokens on GPU, and bridges the untouched 90%–95% with exact WY monoids.

---

## Verified Cross-Scale Benchmark Results (`Qwen/Qwen3.5`)

### 1. `Qwen/Qwen3.5-4B` (32 Layers, Tesla T4) — Needle-in-Middle & Needle-at-End (10 Unseen Scenarios)

![Qwen3.5-4B Accuracy and 1st-Token KL](figures/fig1_4b_needle_anywhere_accuracy_kl.png)

| Method | Exact-All | Target Hits | Cont KL | PPL | 1st-Tok KL | Online Time | Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `oracle_full_prefill` | **100.0%** | 100.0% | 0.0000 | 3.200 | 0.0000 | 627.8 ms | 1.0x |
| `full_monoid_0` (0% refresh) | 70.0% | 90.0% | 0.2508 | 3.815 | 1.3399 | 18.8 ms | 33.4x |
| `seam_10` (naive first-10%) | 80.0% | 93.3% | 0.2358 | 3.744 | 1.2719 | 247.5 ms | 2.5x |
| **`hb_v4_qguide_10` (10% refresh)** | **100.0%** | **100.0%** | **0.1063** | **3.414** | **0.1690** | 338.8 ms | 1.9x |
| **`hb_v4_qguide_15` (15% refresh)** | **100.0%** | **100.0%** | **0.0824** | **3.356** | **0.0587** | 360.6 ms | 1.7x |
| **`hb_v4_qguide_25` (25% refresh)** | **100.0%** | **100.0%** | **0.0450** | **3.266** | **0.0260** | 383.5 ms | 1.6x |

### 2. Long-Context Scaling on `Qwen/Qwen3.5-4B` (Tesla T4, Needle-in-Middle/End)

![Qwen3.5-4B Long-Context Scaling](figures/fig2_4b_long_context_scaling.png)

| Context Length | Oracle Prefill (PPL) | `Seam10` (Naive First-10%) | **`HB-v4 QG5` (5% Refresh)** | **`HB-v4 QG10` (10% Refresh)** |
| :--- | :---: | :---: | :---: | :---: |
| **1,064 tok** | 881.6 ms (3.11) | 285.0 ms (3.1x, KL `0.214`, PPL `3.89`) | 350.1 ms (2.5x, KL `0.152`, PPL `3.65`) | 380.1 ms (2.3x, KL `0.135`, PPL `3.55`) |
| **2,231 tok** | 1,945.7 ms (3.18) | 370.9 ms (5.2x, KL `0.244`, PPL `3.83`) | 459.8 ms (4.2x, KL `0.139`, PPL `3.51`) | 491.3 ms (**4.0x**, KL **`0.066`**, PPL **`3.18`**) |
| **4,587 tok** | 4,700.7 ms (3.29) | 650.6 ms (7.2x, KL `0.230`, PPL `3.93`) | **728.8 ms (`6.45x`, `3/3` Exact, KL `0.053`, PPL `3.24`)** | 1,025.6 ms (**4.6x**, `3/3` Exact, KL **`0.045`**, PPL **`3.10`**) |

*Note: All Tesla T4 timings were measured on PyTorch's reference fallback (`causal_conv1d` and `flash-linear-attention` Triton kernels were not installed). With native `fla` Triton kernels, sparse-refresh overhead drops substantially further.*

### 3. 24-Layer Zero-Recompute Regime (`0.8B` CPU & `2B` Tesla T4)

| Model | Hardware | Unseen Scenarios | Method | Exact-All | Cont KL | 1st-Tok KL | Merge Time | Speedup |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `Qwen/Qwen3.5-0.8B` | CPU | 5 | `iwsp_layer_gated` (0%) | **100.0%** | **0.2066** | **0.3786** | 138.15 ms | **50.5x** |
| `Qwen/Qwen3.5-2B` | Tesla T4 | 13 | `iwsp_layer_gated` (0%) | **100.0%** | **0.3141** | **0.5546** | **11.83 ms** | **12.3x** |
| `Qwen/Qwen3.5-4B` | Tesla T4 | 5,193 tok | `iwsp_layer_gated` (0%) | *(scaling speed proof)* | — | — | **16.32 ms** | **410.5x** |

---

## Repository Structure

```text
hybrid-blend/
├── scripts/
│   ├── hybrid_blend_v4_qguide_4b_t4.py   # Flagship v4 Query-Guided + Monoid Bridge (4B T4)
│   ├── hybrid_blend_v3_4b_t4.py          # v3 Block-Seam + HKVD baseline (4B T4)
│   └── ...                               # Stage 2B/3 iWSP-Gated 0.8B/2B/4B scripts
├── receipts/
│   ├── qwen35_0.8b_cpu_iwsp_receipt.json
│   ├── qwen35_2b_t4_iwsp_receipt.json
│   ├── qwen35_4b_t4_stage3_scale_receipt.json
│   └── qwen35_4b_t4_v4_qguide_receipt.json
├── figures/
│   ├── fig1_4b_needle_anywhere_accuracy_kl.png
│   └── fig2_4b_long_context_scaling.png
├── CITATION.cff
└── LICENSE
```

## Quick Reproduction

```bash
pip install torch transformers accelerate
python3 scripts/hybrid_blend_v4_qguide_4b_t4.py
```

## Author

**Shlok Bendkule** ([ORCID 0009-0004-8376-4387](https://orcid.org/0009-0004-8376-4387)) — MIT License.
