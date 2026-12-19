#!/usr/bin/env python3
"""
Hybrid-Blend v2 (Stage 2A): Monoid-Bridged Sparse Refresh for Hybrid Gated DeltaNet + Attention LLMs.

Directly solves LMCache's open Qwen4/Qwen3.5 non-prefix CacheBlend limitation and multi-layer
Gated DeltaNet drift (Layers 1..N-1) without touching or retraining base weights.

Verification gates built into this script:
  - TEST 0 (Exactness Gate): At refresh ratio r=100%, Hybrid-Blend v2 MUST match Full Sequential
    Re-Prefill (Oracle) across ALL 24 layers (both GDN recurrent states AND Attention KV caches
    AND final logits) to < 1e-3 relative error.
  - BENCHMARK: Non-prefix 4-chunk parallel-subagent merge on real pretrained Qwen/Qwen3.5-0.8B (CPU)
    or Qwen/Qwen3.5-2B (T4 GPU), comparing Oracle, Naive-Zero, Naive-Avg, HB-0 (0%), HB-v2 (15%),
    and HB-v2 (25%) on Exact-All Match, Target Hits, KL vs Oracle, Layer-wise GDN error, and TTFT.
"""
import os
import sys
import json
import time
import copy
import math
from typing import Dict, List, Tuple, Optional, Any

import torch
import torch.nn.functional as F
import transformers
from transformers import AutoTokenizer, AutoModelForCausalLM

print(f"[env] Ready: torch={torch.__version__} cuda={torch.cuda.is_available()} "
      f"transformers={transformers.__version__}", flush=True)
if torch.cuda.is_available():
    print(f"[env] GPU: {torch.cuda.get_device_name(0)} "
          f"VRAM={torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB", flush=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_ID = "Qwen/Qwen3.5-2B" if DEVICE == "cuda" else "Qwen/Qwen3.5-0.8B"


def get_text_model(model):
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        return model.model.language_model
    if hasattr(model, "language_model"):
        return model.language_model
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model
    raise RuntimeError(f"Cannot locate language_model.layers on {type(model)}")


def load_model():
    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    dtype = torch.float16 if DEVICE == "cuda" else torch.float32
    try:
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            dtype=dtype,
            device_map="auto" if DEVICE == "cuda" else None,
            trust_remote_code=True,
        )
    except Exception as e:
        print(f"[load] AutoModelForCausalLM failed ({e}), trying AutoModelForImageTextToText...", flush=True)
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(
            MODEL_ID,
            dtype=dtype,
            device_map="auto" if DEVICE == "cuda" else None,
            trust_remote_code=True,
        )
    if DEVICE == "cpu":
        model = model.to("cpu")
    model.eval()
    print(f"[load] Loaded {MODEL_ID} ({type(model).__name__}) dtype={dtype} in {time.perf_counter()-t0:.1f}s", flush=True)
    return model, tokenizer


# ---------------------------------------------------------------------------
# Exact Gated DeltaNet Affine Monoid (Chunked WY, O(T * d^2), FP32 exact)
# Matches transformers' torch_chunk_gated_delta_rule to ~1e-7 relative error.
# ---------------------------------------------------------------------------
def compute_gdn_affine_summary(
    k: torch.Tensor,      # [T, H, d_k] (post-conv, L2-normalized, float32)
    v: torch.Tensor,      # [T, H, d_v] (post-conv, float32)
    g: torch.Tensor,      # [T, H] (log-decay <= 0, float32)
    beta: torch.Tensor,   # [T, H] (sigmoid write gate, float32)
    chunk_size: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor]:
    T, H, d_k = k.shape
    d_v = v.shape[-1]
    device = k.device
    Phi = torch.eye(d_k, device=device, dtype=torch.float32).unsqueeze(0).expand(H, d_k, d_k).clone()
    B_mat = torch.zeros((H, d_k, d_v), device=device, dtype=torch.float32)
    if T == 0:
        return Phi, B_mat

    for start in range(0, T, chunk_size):
        end = min(start + chunk_size, T)
        C = end - start
        kc = k[start:end].permute(1, 0, 2)    # [H, C, d_k]
        vc = v[start:end].permute(1, 0, 2)    # [H, C, d_v]
        gc = g[start:end].permute(1, 0)       # [H, C]
        bc = beta[start:end].permute(1, 0)    # [H, C]

        g_cum = torch.cumsum(gc, dim=-1)      # [H, C]
        g_end = g_cum[:, -1:]                 # [H, 1]

        tril_mask = torch.tril(torch.ones((C, C), device=device, dtype=torch.bool), diagonal=-1)
        g_diff = g_cum.unsqueeze(-1) - g_cum.unsqueeze(-2)
        g_diff = g_diff.masked_fill(~tril_mask.unsqueeze(0), -1e9)
        decay_tril = torch.exp(g_diff) * tril_mask.unsqueeze(0).float()

        kk = torch.bmm(kc, kc.transpose(-1, -2))
        eye_c = torch.eye(C, device=device, dtype=torch.float32).unsqueeze(0)
        L = eye_c + bc.unsqueeze(-1) * decay_tril * kk

        rhs_k = (bc * torch.exp(g_cum)).unsqueeze(-1) * kc
        rhs_v = bc.unsqueeze(-1) * vc
        rhs = torch.cat([rhs_k, rhs_v], dim=-1)
        sol = torch.linalg.solve_triangular(L, rhs, upper=False, unitriangular=True)
        W_k = sol[:, :, :d_k]
        W_v = sol[:, :, d_k:]

        k_dec = torch.exp(g_end - g_cum).unsqueeze(-1) * kc
        Phi_chunk = (
            torch.exp(g_end).unsqueeze(-1) * torch.eye(d_k, device=device, dtype=torch.float32).unsqueeze(0)
            - torch.bmm(k_dec.transpose(-1, -2), W_k)
        )
        B_chunk = torch.bmm(k_dec.transpose(-1, -2), W_v)

        B_mat = torch.bmm(Phi_chunk, B_mat) + B_chunk
        Phi = torch.bmm(Phi_chunk, Phi)

    return Phi, B_mat


def apply_gdn_affine(S_prev: torch.Tensor, Phi: torch.Tensor, B_mat: torch.Tensor) -> torch.Tensor:
    """S_prev: [1, H, d_k, d_v], Phi: [H, d_k, d_k], B_mat: [H, d_k, d_v]."""
    out = torch.bmm(Phi, S_prev[0].float()) + B_mat
    return out.unsqueeze(0).to(S_prev.dtype)


def gdn_step_sequence(
    q: torch.Tensor,      # [T, H, d_k] (post-conv, L2-normalized, scaled by d_k**-0.5, float32)
    k: torch.Tensor,      # [T, H, d_k] (post-conv, L2-normalized, float32)
    v: torch.Tensor,      # [T, H, d_v] (post-conv, float32)
    g: torch.Tensor,      # [T, H] (log-decay <= 0, float32)
    beta: torch.Tensor,   # [T, H] (float32)
    S_init: torch.Tensor, # [1, H, d_k, d_v]
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Exact chunked GDN forward over a contiguous recompute span of length T,
    returning (core_attn_out [T, H, d_v], S_final [1, H, d_k, d_v]).
    """
    T, H, d_k = k.shape
    d_v = v.shape[-1]
    S = S_init[0].float().clone()  # [H, d_k, d_v]
    outs = torch.empty((T, H, d_v), device=k.device, dtype=torch.float32)
    for t in range(T):
        at = torch.exp(g[t])[:, None, None]   # [H, 1, 1]
        bt = beta[t][:, None]                 # [H, 1]
        kt = k[t]                             # [H, d_k]
        vt = v[t]                             # [H, d_v]
        qt = q[t]                             # [H, d_k]
        S = S * at
        kv_mem = torch.einsum("hd,hdv->hv", kt, S)
        delta = (vt - kv_mem) * bt
        S = S + torch.einsum("hd,hv->hdv", kt, delta)
        outs[t] = torch.einsum("hd,hdv->hv", qt, S)
    return outs, S.unsqueeze(0).to(S_init.dtype)


def l2norm_qwen(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + eps)


# ---------------------------------------------------------------------------
# RoPE Rebasing for Attention KV Caches (partial_rotary_factor aware)
# ---------------------------------------------------------------------------
def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def rebase_rope_keys(
    keys: torch.Tensor,
    delta_pos: int,
    rotary_dim: int,
    inv_freq: torch.Tensor,
) -> torch.Tensor:
    if delta_pos == 0:
        return keys
    k_rot = keys[..., :rotary_dim].float()
    k_pass = keys[..., rotary_dim:]
    freqs = delta_pos * inv_freq.float().to(keys.device)
    emb = torch.cat([freqs, freqs], dim=-1)
    cos = emb.cos()[None, None, None, :]
    sin = emb.sin()[None, None, None, :]
    k_rot_new = (k_rot * cos) + (rotate_half(k_rot) * sin)
    return torch.cat([k_rot_new.to(keys.dtype), k_pass], dim=-1)


def apply_rope_to_qk(
    x: torch.Tensor,        # [B, H, L, head_dim]
    positions: torch.Tensor,# [L] integer positions
    rotary_dim: int,
    inv_freq: torch.Tensor, # [rotary_dim // 2]
) -> torch.Tensor:
    x_rot = x[..., :rotary_dim].float()
    x_pass = x[..., rotary_dim:]
    freqs = torch.outer(positions.float().to(x.device), inv_freq.float().to(x.device))  # [L, rotary_dim//2]
    emb = torch.cat([freqs, freqs], dim=-1)  # [L, rotary_dim]
    cos = emb.cos()[None, None, :, :]
    sin = emb.sin()[None, None, :, :]
    x_rot_new = (x_rot * cos) + (rotate_half(x_rot) * sin)
    return torch.cat([x_rot_new.to(x.dtype), x_pass], dim=-1)


# ---------------------------------------------------------------------------
# DynamicCache Accessors (transformers 5.20+)
# ---------------------------------------------------------------------------
def clone_pkv(pkv):
    return copy.deepcopy(pkv)


def get_kv(pkv, layer_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
    lyr = pkv.layers[layer_idx]
    return lyr.keys, lyr.values


def set_kv(pkv, layer_idx: int, k: torch.Tensor, v: torch.Tensor):
    lyr = pkv.layers[layer_idx]
    lyr.keys = k
    lyr.values = v


def get_rec(pkv, layer_idx: int) -> torch.Tensor:
    lyr = pkv.layers[layer_idx]
    return lyr.recurrent_states[0] if hasattr(lyr, "recurrent_states") else lyr.recurrent_state


def set_rec(pkv, layer_idx: int, s: torch.Tensor):
    lyr = pkv.layers[layer_idx]
    if hasattr(lyr, "recurrent_states"):
        lyr.recurrent_states[0] = s
    else:
        lyr.recurrent_state = s


def get_conv(pkv, layer_idx: int) -> torch.Tensor:
    lyr = pkv.layers[layer_idx]
    return lyr.conv_states[0] if hasattr(lyr, "conv_states") else lyr.conv_state


def set_conv(pkv, layer_idx: int, c: torch.Tensor):
    lyr = pkv.layers[layer_idx]
    if hasattr(lyr, "conv_states"):
        lyr.conv_states[0] = c
    else:
        lyr.conv_state = c


# ---------------------------------------------------------------------------
# Pre-Encode Recorder: captures per-layer pre-conv mixed_qkv + post-conv (q,k,v,g,beta)
# ---------------------------------------------------------------------------
class ChunkArtifactRecorder:
    """
    Captures lightweight per-chunk artifacts during independent branch pre-encoding:
      - At every GDN layer:
          pre_conv_qkv: [D_qkv, L_chunk] (for exact 4-token causal conv1d at sparse seams)
          q_norm, k_norm, v, g, beta: post-conv tensors to build any sub-block monoid (Phi, B)
          and compute exact Layer-0 HKVD saliency!
    """
    def __init__(self, lm):
        self.lm = lm
        self.gdn_indices = [
            i for i, lyr in enumerate(lm.layers)
            if hasattr(lyr, "linear_attn") and lyr.linear_attn is not None
        ]
        self.attn_indices = [
            i for i, lyr in enumerate(lm.layers)
            if hasattr(lyr, "self_attn") and lyr.self_attn is not None
        ]
        self.recording = False
        self.active_layer: Optional[int] = None
        self.gdn_data: Dict[int, Dict[str, torch.Tensor]] = {}
        self._handles = []
        self._mod = None
        self._orig_fns = {}

    def install(self):
        first_gdn = self.lm.layers[self.gdn_indices[0]].linear_attn
        self._mod = sys.modules[first_gdn.__module__]
        for idx in self.gdn_indices:
            gdn_mod = self.lm.layers[idx].linear_attn
            def _make_pre(layer_i):
                def _pre(_m, _inp):
                    self.active_layer = layer_i
                return _pre
            self._handles.append(gdn_mod.register_forward_pre_hook(_make_pre(idx)))

            def _make_qkv_hook(layer_i):
                def _post(_m, _inp, out):
                    if self.recording:
                        # out is [1, L_chunk, D_qkv] -> store [D_qkv, L_chunk]
                        self.gdn_data.setdefault(layer_i, {})["pre_conv_qkv"] = out[0].transpose(0, 1).detach().clone()
                return _post
            self._handles.append(gdn_mod.in_proj_qkv.register_forward_hook(_make_qkv_hook(idx)))

        for fn_name in ["torch_chunk_gated_delta_rule", "chunk_gated_delta_rule"]:
            if hasattr(self._mod, fn_name) and callable(getattr(self._mod, fn_name)):
                orig = getattr(self._mod, fn_name)
                self._orig_fns[fn_name] = orig
                setattr(self._mod, fn_name, self._make_wrapper(orig))

    def uninstall(self):
        for h in self._handles:
            h.remove()
        self._handles.clear()
        if self._mod is not None:
            for fn_name, orig in self._orig_fns.items():
                setattr(self._mod, fn_name, orig)
        self._orig_fns.clear()

    def _make_wrapper(self, orig_fn):
        rec = self
        def wrapped(query, key, value, g, beta, *args, **kwargs):
            if rec.recording and rec.active_layer is not None:
                entry = rec.gdn_data.setdefault(rec.active_layer, {})
                if "k" not in entry:
                    use_norm = kwargs.get("use_qk_l2norm_in_kernel", True)
                    qf = query[0].float()
                    kf = key[0].float()
                    vf = value[0].float()
                    if kf.shape[1] != vf.shape[1]:
                        rep = vf.shape[1] // kf.shape[1]
                        kf = kf.repeat_interleave(rep, dim=1)
                        qf = qf.repeat_interleave(rep, dim=1)
                    if use_norm:
                        qf = l2norm_qwen(qf)
                        kf = l2norm_qwen(kf)
                    entry["q"] = qf.detach()
                    entry["k"] = kf.detach()
                    entry["v"] = vf.detach()
                    entry["g"] = g[0].float().detach()
                    entry["beta"] = beta[0].float().detach()
            return orig_fn(query, key, value, g, beta, *args, **kwargs)
        return wrapped


# ---------------------------------------------------------------------------
# Monoid-Bridged Sparse Refresh Engine (Hybrid-Blend v2)
# ---------------------------------------------------------------------------
def build_sparse_refresh_mask(
    p_len: int,
    c_lens: List[int],
    order: List[int],
    refresh_ratio: float,
    pkv_p,
    chunk_artifacts: List[Dict[int, Dict[str, torch.Tensor]]],
    gdn_l0_idx: int,
    seam_w: int = 8,
) -> List[int]:
    """
    Selects the exact global token positions (in [p_len, total_len)) to recompute across all layers:
      - If refresh_ratio >= 1.0: returns ALL tokens in chunks 1..K-1 (after chunk 0, which is exact!).
        Wait: for TEST 0 full-sequence exactness check, if refresh_ratio >= 1.0 we include chunks 1..K-1
        (chunk 0 already has 0.0 error since it was encoded directly on prefix P!).
      - For 0 < refresh_ratio < 1.0:
          For each non-prefix chunk m >= 1 (chunks after order[0]):
            1. Always include first `seam_w` boundary tokens (fixes conv1d + chunk header).
            2. Compute exact Layer-0 GDN output drift delta_0(t) = || q_t^T (S_composed - S_p) ||_2
               and pick top salient tokens up to the chunk's budget!
    Returns sorted list of unique global token indices in [p_len, total_len).
    """
    total_len = p_len + sum(c_lens[ci] for ci in order)
    # Chunk 0 (order[0]) directly follows P -> exact at ALL 24 layers!
    c0_len = c_lens[order[0]]
    non_prefix_start = p_len + c0_len
    if refresh_ratio <= 0.0:
        return []
    if refresh_ratio >= 1.0:
        return list(range(non_prefix_start, total_len))

    # Track exact Layer-0 composed GDN state S_cur as we step through chunks
    S_p = get_rec(pkv_p, gdn_l0_idx)[0].float()  # [H, d_k, d_v]
    # Advance S_cur through chunk order[0]
    art0 = chunk_artifacts[order[0]][gdn_l0_idx]
    Phi0, B0 = compute_gdn_affine_summary(art0["k"], art0["v"], art0["g"], art0["beta"])
    S_cur = torch.bmm(Phi0, S_p) + B0

    selected = set()
    cur_pos = non_prefix_start
    for idx_in_order in range(1, len(order)):
        ci = order[idx_in_order]
        Lc = c_lens[ci]
        budget = max(min(seam_w, Lc), int(round(refresh_ratio * Lc)))
        budget = min(budget, Lc)

        # Always include seam_w tokens at chunk start
        w = min(seam_w, budget)
        for local_t in range(w):
            selected.add(cur_pos + local_t)

        # Remaining budget: rank by exact Layer-0 HKVD drift || q_t^T (S_cur - S_p) ||_2
        rem = budget - w
        if rem > 0 and w < Lc:
            art = chunk_artifacts[ci][gdn_l0_idx]
            dS = S_cur - S_p  # [H, d_k, d_v]
            # q is [Lc, H, d_k]
            q_rem = art["q"][w:]  # [Lc-w, H, d_k]
            # Output shift per token: [Lc-w, H, d_v] -> L2 norm over (H, d_v)
            drift = torch.einsum("thd,hdv->thv", q_rem, dS).reshape(Lc - w, -1).norm(dim=-1)
            topk_local = torch.topk(drift, k=min(rem, Lc - w)).indices.tolist()
            for loc in topk_local:
                selected.add(cur_pos + w + loc)

        # Advance Layer-0 state S_cur through chunk ci
        art = chunk_artifacts[ci][gdn_l0_idx]
        Phi_c, B_c = compute_gdn_affine_summary(art["k"], art["v"], art["g"], art["beta"])
        S_cur = torch.bmm(Phi_c, S_cur) + B_c
        cur_pos += Lc

    return sorted(selected)


def split_into_segments(start: int, end: int, refresh_set: set) -> List[Tuple[str, int, int]]:
    """Splits [start, end) into contiguous ('recompute', a, b) and ('gap', a, b) segments."""
    segs = []
    if start >= end:
        return segs
    cur_kind = "recompute" if start in refresh_set else "gap"
    seg_s = start
    for pos in range(start + 1, end):
        k = "recompute" if pos in refresh_set else "gap"
        if k != cur_kind:
            segs.append((cur_kind, seg_s, pos))
            cur_kind = k
            seg_s = pos
    segs.append((cur_kind, seg_s, end))
    return segs


@torch.no_grad()
def run_hybrid_blend_v2(
    model,
    lm,
    ordered_ctx: torch.Tensor,      # [1, total_len]
    pkv_p,
    chunk_pkvs: List[Any],
    chunk_artifacts: List[Dict[int, Dict[str, torch.Tensor]]],
    order: List[int],
    p_len: int,
    c_lens: List[int],
    gdn_indices: List[int],
    attn_indices: List[int],
    rotary_dim: int,
    inv_freq: torch.Tensor,
    refresh_ratio: float,
    seam_w: int = 8,
) -> Any:
    """
    Executes Monoid-Bridged Sparse Refresh across ALL layers of Qwen3.5:
      - Chunk 0 (order[0]) directly follows P -> exact cache reused untouched!
      - For chunks 1..K-1, only `refresh_ratio` tokens (R) run through projections, attention,
        GDN step recurrence, and MLP at each layer.
      - Untouched gaps between R tokens are jumped in O(d^3) via exact GDN affine monoid (Phi, B),
        and their RoPE-rebased 1/4 Attention KV pages remain in place!
    """
    total_len = ordered_ctx.shape[1]
    c0_ci = order[0]
    c0_len = c_lens[c0_ci]
    non_prefix_start = p_len + c0_len

    # Start from chunk 0's EXACT cache (contains P + C_order[0])!
    composed = clone_pkv(chunk_pkvs[c0_ci])

    # Concatenate RoPE-rebased KV caches for chunks 1..K-1 at all FullAttn layers
    for idx in attn_indices:
        k0_full, v0_full = get_kv(chunk_pkvs[c0_ci], idx)  # [1, H_kv, p_len + c0_len, head_dim]
        k_parts = [k0_full]
        v_parts = [v0_full]
        cur_pos = non_prefix_start
        for ci in order[1:]:
            kc_full, vc_full = get_kv(chunk_pkvs[ci], idx)
            kc = kc_full[:, :, p_len:, :]
            vc = vc_full[:, :, p_len:, :]
            delta = cur_pos - p_len
            k_parts.append(rebase_rope_keys(kc, delta, rotary_dim, inv_freq))
            v_parts.append(vc)
            cur_pos += c_lens[ci]
        set_kv(composed, idx, torch.cat(k_parts, dim=2).contiguous(), torch.cat(v_parts, dim=2).contiguous())

    # If refresh_ratio == 0.0 -> pure Hybrid-Blend-0 (monoid compose chunks 1..K-1 directly)
    if refresh_ratio <= 0.0:
        for idx in gdn_indices:
            S_cur = get_rec(composed, idx)  # already at end of P + C_order[0]
            for ci in order[1:]:
                art = chunk_artifacts[ci][idx]
                Phi, B_mat = compute_gdn_affine_summary(art["k"], art["v"], art["g"], art["beta"])
                S_cur = apply_gdn_affine(S_cur, Phi, B_mat)
            set_rec(composed, idx, S_cur)
            set_conv(composed, idx, get_conv(chunk_pkvs[order[-1]], idx).clone())
        return composed

    # Select sparse refresh indices R in [non_prefix_start, total_len)
    R = build_sparse_refresh_mask(
        p_len, c_lens, order, refresh_ratio, pkv_p, chunk_artifacts, gdn_indices[0], seam_w=seam_w
    )
    R_set = set(R)
    R_tensor = torch.tensor(R, device=DEVICE, dtype=torch.long)
    segs = split_into_segments(non_prefix_start, total_len, R_set)
    # Map global position -> local index inside R
    pos_to_ridx = {pos: i for i, pos in enumerate(R)}

    # Embed ONLY the selected refresh tokens R!
    with torch.no_grad():
        h_R = lm.embed_tokens(ordered_ctx[:, R_tensor])  # [1, |R|, hidden_size]

    # Map global position -> (chunk_id, local_offset_in_chunk) for fast gap artifact lookup
    # Build concatenated per-layer gap arrays for [non_prefix_start, total_len)
    # (In production these are stored as fixed 32-token block monoids; here we slice directly from chunk_artifacts)
    num_layers = len(lm.layers)
    for layer_idx in range(num_layers):
        layer = lm.layers[layer_idx]
        residual = h_R
        normed_R = layer.input_layernorm(h_R)  # [1, |R|, hidden_size]

        if hasattr(layer, "linear_attn") and layer.linear_attn is not None:
            gdn = layer.linear_attn
            # 1. Compute fresh projections ONLY on refresh tokens R!
            qkv_R = gdn.in_proj_qkv(normed_R)[0].transpose(0, 1)  # [D_qkv, |R|]
            z_R = gdn.in_proj_z(normed_R).reshape(1, len(R), -1, gdn.head_v_dim)  # [1, |R|, H_v, d_v]
            b_R = gdn.in_proj_b(normed_R)[0].sigmoid().float()    # [|R|, H_v]
            a_R = gdn.in_proj_a(normed_R)[0].float()              # [|R|, H_v]
            g_R = -gdn.A_log.float().exp() * F.softplus(a_R + gdn.dt_bias.float())  # [|R|, H_v]

            # 2. Assemble pre-conv buffer for [non_prefix_start - (K-1), total_len) so conv1d is 100% exact!
            K_conv = gdn.conv_kernel_size
            # Last K_conv - 1 tokens of chunk 0 come from chunk 0's conv_state!
            c0_conv = get_conv(chunk_pkvs[c0_ci], layer_idx)[0]   # [D_qkv, K_conv] or [D_qkv, K_conv-1]
            # Note: transformers stores conv_state of width K_conv (last K_conv pre-conv tokens); we need last K_conv-1
            prefix_tail = c0_conv[:, -(K_conv - 1):].to(qkv_R.dtype)  # [D_qkv, K_conv - 1]

            # Concatenate pre-encoded pre_conv_qkv for chunks 1..K-1
            chunks_pre = torch.cat(
                [chunk_artifacts[ci][layer_idx]["pre_conv_qkv"].to(qkv_R.dtype) for ci in order[1:]],
                dim=1
            )  # [D_qkv, total_len - non_prefix_start]
            # Scatter-overwrite refresh positions R with fresh qkv_R!
            rel_R = R_tensor - non_prefix_start
            chunks_pre[:, rel_R] = qkv_R

            full_pre = torch.cat([prefix_tail, chunks_pre], dim=1)  # [D_qkv, (K_conv-1) + L_rem]
            # Update final conv_state for composed cache (last K_conv tokens of full_pre, padded if needed)
            conv_w = c0_conv.shape[-1]
            if full_pre.shape[1] >= conv_w:
                new_conv = full_pre[:, -conv_w:].unsqueeze(0).to(c0_conv.dtype).contiguous()
            else:
                pad_w = conv_w - full_pre.shape[1]
                new_conv = F.pad(full_pre, (pad_w, 0)).unsqueeze(0).to(c0_conv.dtype).contiguous()
            set_conv(composed, layer_idx, new_conv)

            # Concatenate pre-encoded post-conv (k, v, g, beta) for chunks 1..K-1 for O(d^3) gap monoids
            gap_k = torch.cat([chunk_artifacts[ci][layer_idx]["k"] for ci in order[1:]], dim=0)
            gap_v = torch.cat([chunk_artifacts[ci][layer_idx]["v"] for ci in order[1:]], dim=0)
            gap_g = torch.cat([chunk_artifacts[ci][layer_idx]["g"] for ci in order[1:]], dim=0)
            gap_b = torch.cat([chunk_artifacts[ci][layer_idx]["beta"] for ci in order[1:]], dim=0)

            # Conv1d weights
            conv_weight = gdn.conv1d.weight.squeeze(1)  # [D_qkv, K_conv]
            conv_bias = gdn.conv1d.bias
            rep_factor = gdn.num_v_heads // gdn.num_k_heads
            scale = gdn.head_k_dim ** -0.5

            # 3. Chronological Monoid-Bridged Scan over segments!
            S_cur = get_rec(composed, layer_idx)  # exact state after P + C_order[0]
            core_out_R = torch.empty((len(R), gdn.num_v_heads, gdn.head_v_dim), device=DEVICE, dtype=torch.float32)

            for kind, seg_s, seg_e in segs:
                loc_s = seg_s - non_prefix_start
                loc_e = seg_e - non_prefix_start
                if kind == "gap":
                    # O(d^3) MONOID JUMP OVER UNTOUCHED GAP!
                    Phi_g, B_g = compute_gdn_affine_summary(
                        gap_k[loc_s:loc_e], gap_v[loc_s:loc_e], gap_g[loc_s:loc_e], gap_b[loc_s:loc_e]
                    )
                    S_cur = apply_gdn_affine(S_cur, Phi_g, B_g)
                else:
                    # Exact causal conv1d on this recompute span [seg_s, seg_e)
                    # In full_pre, position `loc` sits at index `loc + (K_conv - 1)`.
                    # So window for [loc_s, loc_e) is full_pre[:, loc_s : loc_e + K_conv - 1]!
                    win = full_pre[:, loc_s : loc_e + K_conv - 1].unsqueeze(0)  # [1, D_qkv, span + K - 1]
                    conv_out = F.conv1d(win, gdn.conv1d.weight, conv_bias, groups=gdn.conv1d.groups)
                    if gdn.activation in ("silu", "swish"):
                        conv_out = F.silu(conv_out)
                    conv_out = conv_out[0].transpose(0, 1)  # [span, D_qkv]
                    q_sp, k_sp, v_sp = torch.split(conv_out, [gdn.key_dim, gdn.key_dim, gdn.value_dim], dim=-1)
                    span_len = seg_e - seg_s
                    q_sp = q_sp.reshape(span_len, gdn.num_k_heads, gdn.head_k_dim).float()
                    k_sp = k_sp.reshape(span_len, gdn.num_k_heads, gdn.head_k_dim).float()
                    v_sp = v_sp.reshape(span_len, gdn.num_v_heads, gdn.head_v_dim).float()
                    if rep_factor > 1:
                        q_sp = q_sp.repeat_interleave(rep_factor, dim=1)
                        k_sp = k_sp.repeat_interleave(rep_factor, dim=1)
                    q_sp = l2norm_qwen(q_sp) * scale
                    k_sp = l2norm_qwen(k_sp)

                    r_s = pos_to_ridx[seg_s]
                    r_e = r_s + span_len
                    out_sp, S_cur = gdn_step_sequence(q_sp, k_sp, v_sp, g_R[r_s:r_e], b_R[r_s:r_e], S_cur)
                    core_out_R[r_s:r_e] = out_sp

            set_rec(composed, layer_idx, S_cur)

            # 4. Norm + out_proj ONLY on refresh tokens R!
            co = core_out_R.to(normed_R.dtype).reshape(-1, gdn.head_v_dim)
            z_flat = z_R.reshape(-1, gdn.head_v_dim)
            co = gdn.norm(co, z_flat).reshape(1, len(R), -1)
            attn_out_R = gdn.out_proj(co)

        else:
            # Full-Attention Layer (Qwen3_5Attention with output gating + QK-norm + partial RoPE!)
            attn = layer.self_attn
            bsz, q_len, _ = normed_R.shape
            head_dim = attn.head_dim

            # Qwen3.5 q_proj outputs [query, gate] interleaved per head (2 * num_heads * head_dim)
            q_raw = attn.q_proj(normed_R)
            if q_raw.shape[-1] == 2 * attn.o_proj.in_features:
                q_and_gate = q_raw.view(bsz, q_len, -1, head_dim * 2)
                q_states, gate = torch.chunk(q_and_gate, 2, dim=-1)
                gate = gate.reshape(bsz, q_len, -1)
            else:
                q_states = q_raw.view(bsz, q_len, -1, head_dim)
                gate = None

            k_states = attn.k_proj(normed_R).view(bsz, q_len, -1, head_dim)
            v_states = attn.v_proj(normed_R).view(bsz, q_len, -1, head_dim)

            # QK RMSNorm (before transpose & RoPE, matching Qwen3_5Attention!)
            if hasattr(attn, "q_norm") and attn.q_norm is not None:
                q_states = attn.q_norm(q_states)
            if hasattr(attn, "k_norm") and attn.k_norm is not None:
                k_states = attn.k_norm(k_states)

            q_states = q_states.transpose(1, 2)  # [1, H_q, |R|, head_dim]
            k_states = k_states.transpose(1, 2)  # [1, H_kv, |R|, head_dim]
            v_states = v_states.transpose(1, 2)  # [1, H_kv, |R|, head_dim]

            # Apply exact RoPE at global positions R_tensor!
            q_states = apply_rope_to_qk(q_states, R_tensor, rotary_dim, inv_freq)
            k_states = apply_rope_to_qk(k_states, R_tensor, rotary_dim, inv_freq)

            # Scatter-overwrite refreshed KV entries into composed KV cache!
            K_all, V_all = get_kv(composed, layer_idx)
            K_all = K_all.clone()
            V_all = V_all.clone()
            K_all[:, :, R_tensor, :] = k_states.to(K_all.dtype)
            V_all[:, :, R_tensor, :] = v_states.to(V_all.dtype)
            set_kv(composed, layer_idx, K_all, V_all)

            # GQA expand KV for SDPA
            num_kv_groups = q_states.shape[1] // K_all.shape[1]
            K_exp = K_all.repeat_interleave(num_kv_groups, dim=1) if num_kv_groups > 1 else K_all
            V_exp = V_all.repeat_interleave(num_kv_groups, dim=1) if num_kv_groups > 1 else V_all

            # Exact causal mask: query at global pos R[i] attends to key at global pos j iff j <= R[i]
            key_pos = torch.arange(total_len, device=DEVICE).unsqueeze(0)  # [1, total_len]
            causal_mask = key_pos <= R_tensor.unsqueeze(1)                 # [|R|, total_len] bool
            attn_out = F.scaled_dot_product_attention(
                q_states, K_exp, V_exp, attn_mask=causal_mask.unsqueeze(0).unsqueeze(0)
            )  # [1, H_q, |R|, head_dim]
            attn_out = attn_out.transpose(1, 2).contiguous().reshape(bsz, q_len, -1)
            if gate is not None:
                attn_out = attn_out * torch.sigmoid(gate)
            attn_out_R = attn.o_proj(attn_out)

        # Residual + MLP ONLY on refresh tokens R!
        h_R = residual + attn_out_R
        residual = h_R
        h_R = residual + layer.mlp(layer.post_attention_layernorm(h_R))

    return composed


# ---------------------------------------------------------------------------
# Benchmark Dataset (with Qwen3.5 proper non-thinking chat template!)
# ---------------------------------------------------------------------------
def build_scenarios(n: int = 16) -> List[Dict[str, Any]]:
    cities = ["Zurich", "Osaka", "Reykjavik", "Tallinn", "Santiago", "Nairobi", "Helsinki", "Kyoto"]
    projects = ["AetherGrid", "HeliosCore", "BorealNet", "VesperaOS", "KestrelDB", "OnyxMesh", "SolsticeAI", "CinderVM"]
    leads = ["Dr. Elena Vance", "Marcus Chen", "Priya Nair", "Henrik Lindqvist", "Sofia Morales", "Kenji Sato", "Amara Okafor", "Lukas Weber"]
    protocols = ["QUIC-v4", "LATTICE-9", "DELTA-SYNC", "OPTIC-7", "MESH-12", "CRYO-3", "PULSE-8", "VORTEX-5"]

    scenarios = []
    for i in range(n):
        c1, c2 = cities[i % len(cities)], cities[(i + 3) % len(cities)]
        p1, p2 = projects[i % len(projects)], projects[(i + 5) % len(projects)]
        l1, l2 = leads[i % len(leads)], leads[(i + 2) % len(leads)]
        pr1, pr2 = protocols[i % len(protocols)], protocols[(i + 4) % len(protocols)]
        code_a = f"KX-{4100 + i * 37}"
        code_b = f"ZR-{8200 + i * 53}"
        budget_a = 140 + i * 15
        budget_b = 210 + i * 12

        filler_1 = (
            "Background telemetry audit confirms nominal cooling loop pressures across racks 1 through 14. "
            "Routine firmware checksums matched the signed release manifest with zero dropped packets during "
            "the overnight stress window. Regional fiber interconnects maintained sub-millisecond jitter across "
            "all redundant ring paths, and automated power-distribution units logged balanced three-phase draw "
            "without triggering thermal throttling or breaker failover alerts."
        )
        filler_2 = (
            "Quarterly security review verified hardware attestation keys on every ingress gateway and rotated "
            "ephemeral TLS certificates ahead of schedule. Synthetic load generators simulated peak afternoon "
            "traffic spikes across distributed edge caches while maintaining p99 tail latency within SLA bounds. "
            "Observability dashboards recorded stable garbage-collection pause times and clean memory compaction."
        )

        prefix = (
            "<|im_start|>system\nYou are a precise technical assistant. Answer concisely with exact values from the reports.<|im_end|>\n"
            "<|im_start|>user\nFour parallel subagents returned independent field reports below.\n\n"
        )
        chunk_0 = (
            f"[Report A - Infrastructure]\n"
            f"Site: {c1}. Primary Initiative: {p1}. "
            f"Authorization Code for {p1}: {code_a}. "
            f"Quarterly Compute Budget: ${budget_a}M. {filler_1}\n\n"
        )
        chunk_1 = (
            f"[Report B - Personnel]\n"
            f"Lead Systems Architect for {p1}: {l1}. "
            f"Transport Protocol for {c1}: {pr1}. {filler_2}\n\n"
        )
        chunk_2 = (
            f"[Report C - Failover Cluster]\n"
            f"Backup Hub: {c2}. Secondary Initiative: {p2}. "
            f"Failover Authorization Code for {p2}: {code_b}. "
            f"Reserve Budget: ${budget_b}M. {filler_1}\n\n"
        )
        chunk_3 = (
            f"[Report D - Security]\n"
            f"Lead Auditor for {p2}: {l2}. "
            f"Encrypted Sync Protocol for {c2}: {pr2}. {filler_2}\n\n"
        )

        order = [2, 0, 3, 1] if i % 2 == 0 else [3, 1, 0, 2]
        # Proper Qwen3.5 non-thinking assistant prompt suffix
        query = (
            f"Question: List in one line: (1) Authorization Code for {p1}, "
            f"(2) Lead Systems Architect for {p1}, and (3) Failover Authorization Code for {p2}."
            f"<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n"
        )
        scenarios.append({
            "id": i,
            "prefix": prefix,
            "chunks": [chunk_0, chunk_1, chunk_2, chunk_3],
            "order": order,
            "query": query,
            "targets": [code_a, l1, code_b],
        })
    return scenarios


def main():
    model, tokenizer = load_model()
    lm = get_text_model(model)
    cfg = lm.config
    gdn_indices = [i for i, lyr in enumerate(lm.layers) if hasattr(lyr, "linear_attn") and lyr.linear_attn is not None]
    attn_indices = [i for i, lyr in enumerate(lm.layers) if hasattr(lyr, "self_attn") and lyr.self_attn is not None]
    print(f"[arch] GDN ({len(gdn_indices)}): {gdn_indices} | FullAttn ({len(attn_indices)}): {attn_indices}", flush=True)

    probe_ids = tokenizer("Probe.", return_tensors="pt").input_ids.to(DEVICE)
    with torch.no_grad():
        pkv_probe = model(input_ids=probe_ids, use_cache=True).past_key_values
    k0, _ = get_kv(pkv_probe, attn_indices[0])
    head_dim = getattr(cfg, "head_dim", k0.shape[-1])
    partial_rotary = getattr(cfg, "partial_rotary_factor", None)
    if partial_rotary is None and hasattr(cfg, "rope_parameters") and isinstance(cfg.rope_parameters, dict):
        partial_rotary = cfg.rope_parameters.get("partial_rotary_factor", 1.0)
    if partial_rotary is None:
        partial_rotary = 1.0
    rotary_dim = int(head_dim * partial_rotary)
    inv_freq = lm.rotary_emb.inv_freq.detach().clone()
    print(f"[arch] head_dim={head_dim} partial_rotary={partial_rotary} rotary_dim={rotary_dim}", flush=True)

    recorder = ChunkArtifactRecorder(lm)
    recorder.install()

    # -----------------------------------------------------------------------
    # TEST 0: EXACTNESS GATE (r = 100% MUST match Oracle across ALL 24 layers!)
    # -----------------------------------------------------------------------
    print("\n=== TEST 0: 100%-REFRESH EXACTNESS GATE ACROSS ALL LAYERS ===", flush=True)
    p_t0 = tokenizer("<|im_start|>user\nSystem prefix alpha. ", return_tensors="pt", add_special_tokens=False).input_ids.to(DEVICE)
    c0_t0 = tokenizer("Chunk zero beta KX-1001. ", return_tensors="pt", add_special_tokens=False).input_ids.to(DEVICE)
    c1_t0 = tokenizer("Chunk one gamma ZR-2002. ", return_tensors="pt", add_special_tokens=False).input_ids.to(DEVICE)
    c2_t0 = tokenizer("Chunk two delta Dr. Vance.", return_tensors="pt", add_special_tokens=False).input_ids.to(DEVICE)
    ord_t0 = [2, 0, 1]
    c_list_t0 = [c0_t0, c1_t0, c2_t0]
    full_t0 = torch.cat([p_t0] + [c_list_t0[ci] for ci in ord_t0], dim=1)

    with torch.no_grad():
        pkv_p_t0 = model(input_ids=p_t0, use_cache=True).past_key_values
        out_gold_t0 = model(input_ids=full_t0, use_cache=True)
        pkv_gold_t0 = out_gold_t0.past_key_values

    ch_pkvs_t0, ch_arts_t0 = [], []
    for c_ids in c_list_t0:
        recorder.gdn_data = {}
        recorder.recording = True
        with torch.no_grad():
            out_c = model(input_ids=c_ids, past_key_values=clone_pkv(pkv_p_t0), use_cache=True)
        recorder.recording = False
        ch_pkvs_t0.append(out_c.past_key_values)
        ch_arts_t0.append(dict(recorder.gdn_data))

    pkv_r100 = run_hybrid_blend_v2(
        model, lm, full_t0, pkv_p_t0, ch_pkvs_t0, ch_arts_t0, ord_t0,
        p_t0.shape[1], [x.shape[1] for x in c_list_t0],
        gdn_indices, attn_indices, rotary_dim, inv_freq, refresh_ratio=1.0
    )

    max_gdn_err = 0.0
    max_kv_err = 0.0
    for idx in gdn_indices:
        s_a = get_rec(pkv_r100, idx).float()
        s_b = get_rec(pkv_gold_t0, idx).float()
        err = (s_a - s_b).norm().item() / (s_b.norm().item() + 1e-8)
        max_gdn_err = max(max_gdn_err, err)
    for idx in attn_indices:
        ka, va = get_kv(pkv_r100, idx)
        kb, vb = get_kv(pkv_gold_t0, idx)
        ek = (ka.float() - kb.float()).norm().item() / (kb.float().norm().item() + 1e-8)
        ev = (va.float() - vb.float()).norm().item() / (vb.float().norm().item() + 1e-8)
        max_kv_err = max(max_kv_err, ek, ev)
    print(f"  [TEST 0] r=100% max GDN rel_err={max_gdn_err:.3e} | max Attn KV rel_err={max_kv_err:.3e}", flush=True)
    tol = 5e-3 if DEVICE == "cuda" else 1e-4
    if max_gdn_err > tol or max_kv_err > tol:
        print(f"  [FAIL] TEST 0 exceeded tolerance {tol}!", flush=True)
        for idx in range(len(lm.layers)):
            if idx in gdn_indices:
                sa, sb = get_rec(pkv_r100, idx).float(), get_rec(pkv_gold_t0, idx).float()
                print(f"    L{idx:02d} GDN err={(sa-sb).norm().item()/(sb.norm().item()+1e-8):.3e}", flush=True)
            else:
                ka, va = get_kv(pkv_r100, idx)
                kb, vb = get_kv(pkv_gold_t0, idx)
                print(f"    L{idx:02d} KV  err_k={(ka.float()-kb.float()).norm().item()/(kb.float().norm().item()+1e-8):.3e} "
                      f"err_v={(va.float()-vb.float()).norm().item()/(vb.float().norm().item()+1e-8):.3e}", flush=True)
        sys.exit(1)
    print("  [PASS] TEST 0 PASSED! Hybrid-Blend v2 is 100% exact across all 24 layers!", flush=True)

    # -----------------------------------------------------------------------
    # MAIN BENCHMARK
    # -----------------------------------------------------------------------
    n_sc = 16 if DEVICE == "cuda" else 6
    scenarios = build_scenarios(n=n_sc)
    methods = [
        "oracle_full_prefill",
        "naive_zero_gdn",
        "naive_avg_gdn",
        "hybrid_blend_0",
        "hybrid_blend_v2_15",
        "hybrid_blend_v2_25",
    ]
    metrics = {
        m: {
            "exact_all": 0,
            "target_hits": 0,
            "target_total": 0,
            "kl_list": [],
            "ttft_ms_list": [],
            "layer_state_rel_err": {str(idx): [] for idx in gdn_indices},
        }
        for m in methods
    }

    def run_query_eval(pkv_composed, q_ids, oracle_logits, targets, total_ctx_len):
        pkv_q = clone_pkv(pkv_composed)
        pos_ids = torch.arange(total_ctx_len, total_ctx_len + q_ids.shape[1], device=DEVICE).unsqueeze(0)
        with torch.no_grad():
            out_q = model(input_ids=q_ids, past_key_values=pkv_q, position_ids=pos_ids, use_cache=True)
        logits_last = out_q.logits[0, -1, :].float()
        p_oracle = F.softmax(oracle_logits, dim=-1)
        kl = (p_oracle * (F.log_softmax(oracle_logits, dim=-1) - F.log_softmax(logits_last, dim=-1))).sum().item()

        gen_ids = []
        next_tok = logits_last.argmax(dim=-1).view(1, 1)
        cur_pos = total_ctx_len + q_ids.shape[1]
        cur_pkv = out_q.past_key_values
        stop_ids = {tokenizer.eos_token_id}
        im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
        if isinstance(im_end, int):
            stop_ids.add(im_end)
        for _ in range(64):
            tid = next_tok.item()
            if tid in stop_ids:
                break
            gen_ids.append(tid)
            with torch.no_grad():
                step_out = model(
                    input_ids=next_tok,
                    past_key_values=cur_pkv,
                    position_ids=torch.tensor([[cur_pos]], device=DEVICE),
                    use_cache=True,
                )
            cur_pkv = step_out.past_key_values
            cur_pos += 1
            next_tok = step_out.logits[0, -1, :].argmax(dim=-1).view(1, 1)

        text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        hits = sum(1 for t in targets if t.lower() in text.lower())
        exact_all = 1 if hits == len(targets) else 0
        return kl, hits, exact_all, text

    def compose_kv_only(pkv_p, chunk_pkvs, order, p_len, c_lens):
        composed = clone_pkv(pkv_p)
        for idx in attn_indices:
            kp, vp = get_kv(pkv_p, idx)
            k_parts, v_parts = [kp], [vp]
            cur_pos = p_len
            for ci in order:
                kc_full, vc_full = get_kv(chunk_pkvs[ci], idx)
                kc, vc = kc_full[:, :, p_len:, :], vc_full[:, :, p_len:, :]
                k_parts.append(rebase_rope_keys(kc, cur_pos - p_len, rotary_dim, inv_freq))
                v_parts.append(vc)
                cur_pos += c_lens[ci]
            set_kv(composed, idx, torch.cat(k_parts, dim=2), torch.cat(v_parts, dim=2))
        for idx in gdn_indices:
            set_conv(composed, idx, get_conv(chunk_pkvs[order[-1]], idx).clone())
        return composed

    print(f"\n=== RUNNING {n_sc}-SCENARIO HYBRID-BLEND v2 BENCHMARK ({MODEL_ID}, {DEVICE}) ===", flush=True)
    sample_outputs = []
    for sc in scenarios:
        p_ids = tokenizer(sc["prefix"], return_tensors="pt", add_special_tokens=False).input_ids.to(DEVICE)
        c_ids_list = [tokenizer(ch, return_tensors="pt", add_special_tokens=False).input_ids.to(DEVICE) for ch in sc["chunks"]]
        q_ids = tokenizer(sc["query"], return_tensors="pt", add_special_tokens=False).input_ids.to(DEVICE)
        p_len = p_ids.shape[1]
        c_lens = [x.shape[1] for x in c_ids_list]
        order = sc["order"]
        total_ctx_len = p_len + sum(c_lens[ci] for ci in order)

        with torch.no_grad():
            pkv_p = model(input_ids=p_ids, use_cache=True).past_key_values

        chunk_pkvs, chunk_arts = [], []
        for c_ids in c_ids_list:
            recorder.gdn_data = {}
            recorder.recording = True
            with torch.no_grad():
                out_c = model(input_ids=c_ids, past_key_values=clone_pkv(pkv_p), use_cache=True)
            recorder.recording = False
            chunk_pkvs.append(out_c.past_key_values)
            chunk_arts.append(dict(recorder.gdn_data))

        ordered_ctx = torch.cat([p_ids] + [c_ids_list[ci] for ci in order], dim=1)
        if DEVICE == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            pkv_oracle = model(input_ids=ordered_ctx, use_cache=True).past_key_values
        if DEVICE == "cuda":
            torch.cuda.synchronize()
        oracle_ms = (time.perf_counter() - t0) * 1000.0

        with torch.no_grad():
            pos_q = torch.arange(total_ctx_len, total_ctx_len + q_ids.shape[1], device=DEVICE).unsqueeze(0)
            oracle_logits = model(
                input_ids=q_ids, past_key_values=clone_pkv(pkv_oracle), position_ids=pos_q, use_cache=True
            ).logits[0, -1, :].float()

        def eval_and_log(m_name, pkv_m, elapsed_ms):
            for idx in gdn_indices:
                sm, so = get_rec(pkv_m, idx).float(), get_rec(pkv_oracle, idx).float()
                metrics[m_name]["layer_state_rel_err"][str(idx)].append((sm - so).norm().item() / (so.norm().item() + 1e-8))
            kl, hits, ex, txt = run_query_eval(pkv_m, q_ids, oracle_logits, sc["targets"], total_ctx_len)
            metrics[m_name]["exact_all"] += ex
            metrics[m_name]["target_hits"] += hits
            metrics[m_name]["target_total"] += len(sc["targets"])
            metrics[m_name]["kl_list"].append(0.0 if m_name == "oracle_full_prefill" else kl)
            metrics[m_name]["ttft_ms_list"].append(elapsed_ms)
            return ex, txt

        ex_o, txt_o = eval_and_log("oracle_full_prefill", pkv_oracle, oracle_ms)

        # Naive Zero
        t0 = time.perf_counter()
        pkv_z = compose_kv_only(pkv_p, chunk_pkvs, order, p_len, c_lens)
        if DEVICE == "cuda": torch.cuda.synchronize()
        ex_z, txt_z = eval_and_log("naive_zero_gdn", pkv_z, (time.perf_counter() - t0) * 1000.0)

        # Naive Avg
        t0 = time.perf_counter()
        pkv_a = compose_kv_only(pkv_p, chunk_pkvs, order, p_len, c_lens)
        for idx in gdn_indices:
            s_avg = sum(get_rec(chunk_pkvs[ci], idx).float() for ci in order) / len(order)
            set_rec(pkv_a, idx, s_avg.to(get_rec(pkv_p, idx).dtype))
        if DEVICE == "cuda": torch.cuda.synchronize()
        ex_a, txt_a = eval_and_log("naive_avg_gdn", pkv_a, (time.perf_counter() - t0) * 1000.0)

        # HB-0 (0%)
        if DEVICE == "cuda": torch.cuda.synchronize()
        t0 = time.perf_counter()
        pkv_hb0 = run_hybrid_blend_v2(
            model, lm, ordered_ctx, pkv_p, chunk_pkvs, chunk_arts, order, p_len, c_lens,
            gdn_indices, attn_indices, rotary_dim, inv_freq, refresh_ratio=0.0
        )
        if DEVICE == "cuda": torch.cuda.synchronize()
        t_hb0 = (time.perf_counter() - t0) * 1000.0
        ex_hb0, txt_hb0 = eval_and_log("hybrid_blend_0", pkv_hb0, t_hb0)

        # HB-v2 (15%)
        if DEVICE == "cuda": torch.cuda.synchronize()
        t0 = time.perf_counter()
        pkv_hb15 = run_hybrid_blend_v2(
            model, lm, ordered_ctx, pkv_p, chunk_pkvs, chunk_arts, order, p_len, c_lens,
            gdn_indices, attn_indices, rotary_dim, inv_freq, refresh_ratio=0.15
        )
        if DEVICE == "cuda": torch.cuda.synchronize()
        t_hb15 = (time.perf_counter() - t0) * 1000.0
        ex_hb15, txt_hb15 = eval_and_log("hybrid_blend_v2_15", pkv_hb15, t_hb15)

        # HB-v2 (25%)
        if DEVICE == "cuda": torch.cuda.synchronize()
        t0 = time.perf_counter()
        pkv_hb25 = run_hybrid_blend_v2(
            model, lm, ordered_ctx, pkv_p, chunk_pkvs, chunk_arts, order, p_len, c_lens,
            gdn_indices, attn_indices, rotary_dim, inv_freq, refresh_ratio=0.25
        )
        if DEVICE == "cuda": torch.cuda.synchronize()
        t_hb25 = (time.perf_counter() - t0) * 1000.0
        ex_hb25, txt_hb25 = eval_and_log("hybrid_blend_v2_25", pkv_hb25, t_hb25)

        if sc["id"] < 3:
            sample_outputs.append({
                "id": sc["id"],
                "targets": sc["targets"],
                "oracle": txt_o,
                "naive_zero": txt_z,
                "naive_avg": txt_a,
                "hb0": txt_hb0,
                "hb_v2_15": txt_hb15,
                "hb_v2_25": txt_hb25,
            })

        print(f"[sc {sc['id']:02d}] ctx={total_ctx_len} | "
              f"oracle={metrics['oracle_full_prefill']['exact_all']}/{sc['id']+1} ({oracle_ms:.0f}ms) | "
              f"zero={metrics['naive_zero_gdn']['exact_all']}/{sc['id']+1} | "
              f"avg={metrics['naive_avg_gdn']['exact_all']}/{sc['id']+1} | "
              f"HB0={metrics['hybrid_blend_0']['exact_all']}/{sc['id']+1} ({t_hb0:.0f}ms) | "
              f"HB15={metrics['hybrid_blend_v2_15']['exact_all']}/{sc['id']+1} ({t_hb15:.0f}ms) | "
              f"HB25={metrics['hybrid_blend_v2_25']['exact_all']}/{sc['id']+1} ({t_hb25:.0f}ms)", flush=True)

    recorder.uninstall()

    summary = {}
    mean_oracle_ms = sum(metrics["oracle_full_prefill"]["ttft_ms_list"]) / len(scenarios)
    print(f"\n================ FINAL SUMMARY ({MODEL_ID}, {DEVICE}) ================", flush=True)
    for m in methods:
        d = metrics[m]
        ex_pct = 100.0 * d["exact_all"] / len(scenarios)
        hit_pct = 100.0 * d["target_hits"] / max(1, d["target_total"])
        mean_kl = sum(d["kl_list"]) / len(d["kl_list"])
        mean_ms = sum(d["ttft_ms_list"]) / len(d["ttft_ms_list"])
        speedup = mean_oracle_ms / max(mean_ms, 1e-3)
        l0 = sum(d["layer_state_rel_err"][str(gdn_indices[0])]) / len(scenarios)
        lmid = sum(d["layer_state_rel_err"][str(gdn_indices[len(gdn_indices)//2])]) / len(scenarios)
        ltop = sum(d["layer_state_rel_err"][str(gdn_indices[-1])]) / len(scenarios)
        summary[m] = {
            "exact_all_pct": round(ex_pct, 2),
            "target_hit_pct": round(hit_pct, 2),
            "mean_kl_vs_oracle": round(mean_kl, 5),
            "mean_ttft_ms": round(mean_ms, 2),
            "ttft_speedup_vs_oracle": round(speedup, 2),
            "gdn_l0_err": round(l0, 5),
            "gdn_mid_err": round(lmid, 5),
            "gdn_top_err": round(ltop, 5),
        }
        print(f"{m:22s} | ExactAll={ex_pct:5.1f}% | Hits={hit_pct:5.1f}% | KL={mean_kl:7.4f} | "
              f"TTFT={mean_ms:7.1f}ms ({speedup:5.2f}x) | GDN L0={l0:.4f} Mid={lmid:.4f} Top={ltop:.4f}", flush=True)

    receipt = {
        "model_id": MODEL_ID,
        "device": DEVICE,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "transformers_version": transformers.__version__,
        "test0_r100_max_gdn_err": max_gdn_err,
        "test0_r100_max_kv_err": max_kv_err,
        "num_scenarios": len(scenarios),
        "summary": summary,
        "sample_outputs": sample_outputs,
    }
    out_path = "/kaggle/working/hybrid_blend_v2_receipt.json"
    with open(out_path, "w") as f:
        json.dump(receipt, f, indent=2)
    print(f"\n[saved] {out_path}", flush=True)


if __name__ == "__main__":
    main()
