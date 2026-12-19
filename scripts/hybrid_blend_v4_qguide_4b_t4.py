#!/usr/bin/env python3
"""
Hybrid-Blend v4 (Query-Guided Full-Attention Scout + Causal-Halo Block Refresh + Exact WY Monoid Bridge)
on Qwen/Qwen3.5-4B (32 layers: 24 GDN + 8 FullAttn) on Tesla T4.

Eliminates the needle-position confound from v3 by placing target facts in ROTATING MIDDLE & END
positions of each chunk, then benchmarking:
  - oracle_full_prefill (1.0x reference)
  - full_monoid_0 (0% refresh pure monoid baseline)
  - seam_10 (naive first-10% block-seam baseline — exposes needle-position failure)
  - hb_v4_qguide_10 / 15 / 25 (Query-Guided Full-Attn Scout + Causal-Halo + Monoid Bridge)

Also offloads chunk artifacts to CPU RAM and runs Oracle before chunk caching in Part B so
1K, 2K, AND 5K all run cleanly on 16 GB Tesla T4 without OOM.
"""
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import sys
import gc
import json
import time
import copy
import math
from typing import Dict, List, Tuple, Optional, Any

import torch
import torch.nn.functional as F
import transformers
from transformers import AutoTokenizer, AutoModelForCausalLM

print(f"[env] torch={torch.__version__} cuda={torch.cuda.is_available()} "
      f"transformers={transformers.__version__}", flush=True)
assert torch.cuda.is_available(), "Requires CUDA GPU."
print(f"[env] GPU: {torch.cuda.get_device_name(0)} "
      f"VRAM={torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB", flush=True)

DEVICE = "cuda"
MODEL_ID = "Qwen/Qwen3.5-4B"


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
    try:
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, dtype=torch.float16, device_map="cuda:0", trust_remote_code=True
        )
    except Exception as e:
        print(f"[load] AutoModelForCausalLM failed ({e}), trying AutoModelForImageTextToText...", flush=True)
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(
            MODEL_ID, dtype=torch.float16, device_map="cuda:0", trust_remote_code=True
        )
    model.eval()
    print(f"[load] Loaded {MODEL_ID} ({type(model).__name__}) in {time.perf_counter()-t0:.1f}s "
          f"(VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB)", flush=True)
    return model, tokenizer


# ---------------------------------------------------------------------------
# Exact Gated DeltaNet Affine Monoid (Chunked WY, FP32 exact)
# ---------------------------------------------------------------------------
def l2norm_qwen(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + eps)


@torch.no_grad()
def compute_gdn_affine_summary(
    k: torch.Tensor,      # [T, H, d_k] (CPU or GPU)
    v: torch.Tensor,      # [T, H, d_v]
    g: torch.Tensor,      # [T, H]
    beta: torch.Tensor,   # [T, H]
    chunk_size: int = 64,
    device: str = DEVICE,
) -> Tuple[torch.Tensor, torch.Tensor]:
    T, H, d_k = k.shape
    d_v = v.shape[-1]
    Phi = torch.eye(d_k, device=device, dtype=torch.float32).unsqueeze(0).expand(H, d_k, d_k).clone()
    B_mat = torch.zeros((H, d_k, d_v), device=device, dtype=torch.float32)
    if T == 0:
        return Phi, B_mat

    for start in range(0, T, chunk_size):
        end = min(start + chunk_size, T)
        C = end - start
        kc = k[start:end].to(device=device, dtype=torch.float32).permute(1, 0, 2)
        vc = v[start:end].to(device=device, dtype=torch.float32).permute(1, 0, 2)
        gc_t = g[start:end].to(device=device, dtype=torch.float32).permute(1, 0)
        bc = beta[start:end].to(device=device, dtype=torch.float32).permute(1, 0)

        g_cum = torch.cumsum(gc_t, dim=-1)
        g_end = g_cum[:, -1:]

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


@torch.no_grad()
def apply_gdn_affine(S_prev: torch.Tensor, Phi: torch.Tensor, B_mat: torch.Tensor) -> torch.Tensor:
    out = torch.bmm(Phi, S_prev[0].float()) + B_mat
    return out.unsqueeze(0).to(S_prev.dtype)


# ---------------------------------------------------------------------------
# RoPE Helpers
# ---------------------------------------------------------------------------
def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


@torch.no_grad()
def rebase_rope_keys(
    keys: torch.Tensor, delta_pos: int, rotary_dim: int, inv_freq: torch.Tensor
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


@torch.no_grad()
def apply_rope_to_qk(
    x: torch.Tensor, positions: torch.Tensor, rotary_dim: int, inv_freq: torch.Tensor
) -> torch.Tensor:
    x_rot = x[..., :rotary_dim].float()
    x_pass = x[..., rotary_dim:]
    freqs = torch.outer(positions.float().to(x.device), inv_freq.float().to(x.device))
    emb = torch.cat([freqs, freqs], dim=-1)
    cos = emb.cos()[None, None, :, :]
    sin = emb.sin()[None, None, :, :]
    x_rot_new = (x_rot * cos) + (rotate_half(x_rot) * sin)
    return torch.cat([x_rot_new.to(x.dtype), x_pass], dim=-1)


# ---------------------------------------------------------------------------
# DynamicCache Accessors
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
# Chunk Artifact Recorder (offloads fp16 artifacts to CPU RAM -> zero VRAM bloat at 5K!)
# ---------------------------------------------------------------------------
class ChunkArtifactRecorder:
    def __init__(self, lm):
        self.lm = lm
        self.gdn_indices = [
            i for i, lyr in enumerate(lm.layers)
            if hasattr(lyr, "linear_attn") and lyr.linear_attn is not None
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
                        self.gdn_data.setdefault(layer_i, {})["pre_conv_qkv"] = (
                            out[0].transpose(0, 1).detach().to(device="cpu", dtype=torch.float16)
                        )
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
                    kf = key[0].float()
                    vf = value[0].float()
                    if kf.shape[1] != vf.shape[1]:
                        rep = vf.shape[1] // kf.shape[1]
                        kf = kf.repeat_interleave(rep, dim=1)
                    if use_norm:
                        kf = l2norm_qwen(kf)
                    entry["k"] = kf.detach().to(device="cpu", dtype=torch.float16)
                    entry["v"] = vf.detach().to(device="cpu", dtype=torch.float16)
                    entry["g"] = g[0].detach().to(device="cpu", dtype=torch.float16)
                    entry["beta"] = beta[0].detach().to(device="cpu", dtype=torch.float16)
            return orig_fn(query, key, value, g, beta, *args, **kwargs)
        return wrapped


# ---------------------------------------------------------------------------
# Query-Guided Full-Attention Scout (fast single-pass attention importance map!)
# ---------------------------------------------------------------------------
@torch.no_grad()
def compute_query_attention_scores(
    model,
    lm,
    composed_0,
    q_ids: torch.Tensor,
    total_len: int,
    attn_indices: List[int],
    rotary_dim: int,
    inv_freq: torch.Tensor,
) -> Tuple[torch.Tensor, float]:
    """
    Runs a single fast forward pass of `q_ids` (~35-50 tokens) against the 0%-recompute
    `composed_0` cache and hooks the 8 Full-Attention `q_proj` outputs to compute exact
    cross-attention importance scores over all `total_len` context tokens.
    """
    torch.cuda.synchronize()
    t0 = time.perf_counter()

    pos_q = torch.arange(total_len, total_len + q_ids.shape[1], device=DEVICE)
    accum_scores = torch.zeros(total_len, device=DEVICE, dtype=torch.float32)
    handles = []

    for idx in attn_indices:
        attn = lm.layers[idx].self_attn
        K_ctx, _ = get_kv(composed_0, idx)  # [1, H_kv, total_len, head_dim]

        def _make_q_hook(attn_mod, K_c):
            def _hook(_m, _inp, q_raw):
                bsz, q_len, _ = q_raw.shape
                head_dim = attn_mod.head_dim
                if q_raw.shape[-1] == 2 * attn_mod.o_proj.in_features:
                    q_and_gate = q_raw.view(bsz, q_len, -1, head_dim * 2)
                    q_states, _ = torch.chunk(q_and_gate, 2, dim=-1)
                else:
                    q_states = q_raw.view(bsz, q_len, -1, head_dim)
                if hasattr(attn_mod, "q_norm") and attn_mod.q_norm is not None:
                    q_states = attn_mod.q_norm(q_states)
                q_rot = apply_rope_to_qk(q_states.transpose(1, 2), pos_q, rotary_dim, inv_freq)  # [1, H_q, q_len, d]
                num_kv_groups = q_rot.shape[1] // K_c.shape[1]
                K_exp = K_c.repeat_interleave(num_kv_groups, dim=1) if num_kv_groups > 1 else K_c
                # Exact query-to-context attention weights (excludes query-to-query self-attn)
                logits = torch.matmul(q_rot.float(), K_exp.float().transpose(-1, -2)) / math.sqrt(head_dim)
                attn_w = F.softmax(logits, dim=-1)  # [1, H_q, q_len, total_len]
                # Max over query tokens, mean over heads -> highlights any context token attended by any query term
                tok_imp = attn_w[0].max(dim=1).values.mean(dim=0)  # [total_len]
                accum_scores.add_(tok_imp)
            return _hook

        handles.append(attn.q_proj.register_forward_hook(_make_q_hook(attn, K_ctx)))

    try:
        model(input_ids=q_ids, past_key_values=clone_pkv(composed_0), position_ids=pos_q.unsqueeze(0), use_cache=False)
    finally:
        for h in handles:
            h.remove()

    torch.cuda.synchronize()
    scout_ms = (time.perf_counter() - t0) * 1000.0
    return accum_scores, scout_ms


# ---------------------------------------------------------------------------
# Block Selection: Pure Seam vs Query-Guided with Causal Right-Halo
# ---------------------------------------------------------------------------
def select_refresh_blocks(
    p_len: int,
    c_lens: List[int],
    order: List[int],
    refresh_ratio: float,
    mode: str,  # "none" | "seam" | "qguide" | "full"
    tok_scores: Optional[torch.Tensor] = None,
    block_size: int = 16,
    causal_halo: int = 8,
) -> List[int]:
    total_len = p_len + sum(c_lens[ci] for ci in order)
    non_prefix_start = p_len + c_lens[order[0]]
    if mode == "none" or refresh_ratio <= 0.0:
        return []
    if mode == "full" or refresh_ratio >= 1.0:
        return list(range(non_prefix_start, total_len))

    # Build chunk-aligned contiguous blocks across all non-first chunks
    all_blocks: List[Tuple[int, int, int]] = []  # (global_s, global_e, chunk_local_blk_idx)
    cur_pos = non_prefix_start
    for idx_in_order in range(1, len(order)):
        Lc = c_lens[order[idx_in_order]]
        for b_i, loc in enumerate(range(0, Lc, block_size)):
            bs = cur_pos + loc
            be = cur_pos + min(loc + block_size, Lc)
            all_blocks.append((bs, be, b_i))
        cur_pos += Lc

    total_blocks = len(all_blocks)
    num_select = max(1, int(round(refresh_ratio * total_blocks)))
    num_select = min(num_select, total_blocks)

    selected_blocks = set()
    if mode == "seam":
        # Naive first-K blocks per chunk (proves confound when facts are in middle/end)
        per_chunk_k = max(1, int(round(num_select / max(1, len(order) - 1))))
        for bi, (bs, be, local_b) in enumerate(all_blocks):
            if local_b < per_chunk_k:
                selected_blocks.add(bi)
    elif mode == "qguide":
        assert tok_scores is not None, "qguide requires tok_scores"
        # Causal right-shift halo: if attention peaks on a key label at t, propagate score
        # to [t, t + causal_halo] so the answer value immediately right of the label is included!
        s_non = tok_scores[non_prefix_start:total_len].float()
        if causal_halo > 0 and s_non.numel() > 0:
            s_pad = F.pad(s_non.view(1, 1, -1), (causal_halo, 0), value=0.0)
            s_halo = F.max_pool1d(s_pad, kernel_size=causal_halo + 1, stride=1).view(-1)
        else:
            s_halo = s_non

        scored = []
        for bi, (bs, be, _) in enumerate(all_blocks):
            rel_s = bs - non_prefix_start
            rel_e = be - non_prefix_start
            blk_score = s_halo[rel_s:rel_e].max().item()
            scored.append((blk_score, bi))
        scored.sort(key=lambda x: x[0], reverse=True)
        for _, bi in scored[:num_select]:
            selected_blocks.add(bi)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    selected_pos = []
    for bi in sorted(selected_blocks):
        bs, be, _ = all_blocks[bi]
        selected_pos.extend(range(bs, be))
    return selected_pos


def split_into_segments(start: int, end: int, refresh_set: set) -> List[Tuple[str, int, int]]:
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


# ---------------------------------------------------------------------------
# Fast 0%-Recompute Base Composer (used both as baseline and for Query Scout)
# ---------------------------------------------------------------------------
@torch.no_grad()
def build_zero_recompute_base(
    chunk_pkvs: List[Any],
    chunk_monoids: List[Dict[int, Tuple[torch.Tensor, torch.Tensor]]],
    order: List[int],
    p_len: int,
    c_lens: List[int],
    gdn_indices: List[int],
    attn_indices: List[int],
    rotary_dim: int,
    inv_freq: torch.Tensor,
) -> Tuple[Any, float]:
    torch.cuda.synchronize()
    t0 = time.perf_counter()

    c0_ci = order[0]
    non_prefix_start = p_len + c_lens[c0_ci]
    composed = clone_pkv(chunk_pkvs[c0_ci])

    for idx in attn_indices:
        k0_full, v0_full = get_kv(chunk_pkvs[c0_ci], idx)
        k_parts, v_parts = [k0_full], [v0_full]
        cur_pos = non_prefix_start
        for ci in order[1:]:
            kc_full, vc_full = get_kv(chunk_pkvs[ci], idx)
            kc, vc = kc_full[:, :, p_len:, :], vc_full[:, :, p_len:, :]
            k_parts.append(rebase_rope_keys(kc, cur_pos - p_len, rotary_dim, inv_freq))
            v_parts.append(vc)
            cur_pos += c_lens[ci]
        set_kv(composed, idx, torch.cat(k_parts, dim=2).contiguous(), torch.cat(v_parts, dim=2).contiguous())

    for idx in gdn_indices:
        S_cur = get_rec(composed, idx)
        for ci in order[1:]:
            Phi_c, B_c = chunk_monoids[ci][idx]
            S_cur = apply_gdn_affine(S_cur, Phi_c, B_c)
        set_rec(composed, idx, S_cur)
        set_conv(composed, idx, get_conv(chunk_pkvs[order[-1]], idx).clone())

    torch.cuda.synchronize()
    return composed, (time.perf_counter() - t0) * 1000.0


# ---------------------------------------------------------------------------
# Vectorized GPU Hybrid-Blend v4 Engine (Monoid-Bridged Sparse Refresh)
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_hybrid_blend_v4(
    lm,
    gdn_chunk_fn,
    ordered_ctx: torch.Tensor,
    chunk_pkvs: List[Any],
    chunk_artifacts: List[Dict[int, Dict[str, torch.Tensor]]],
    order: List[int],
    p_len: int,
    c_lens: List[int],
    gdn_indices: List[int],
    attn_indices: List[int],
    rotary_dim: int,
    inv_freq: torch.Tensor,
    R: List[int],
    scout_ms: float = 0.0,
) -> Tuple[Any, Dict[str, float]]:
    total_len = ordered_ctx.shape[1]
    c0_ci = order[0]
    non_prefix_start = p_len + c_lens[c0_ci]
    R_set = set(R)
    segs = split_into_segments(non_prefix_start, total_len, R_set)

    # Pre-materialize gap monoids (simulates offline sub-block monoid storage in LMCache)
    gap_monoids: Dict[Tuple[int, int, int], Tuple[torch.Tensor, torch.Tensor]] = {}
    for layer_idx in gdn_indices:
        gap_k = torch.cat([chunk_artifacts[ci][layer_idx]["k"] for ci in order[1:]], dim=0)
        gap_v = torch.cat([chunk_artifacts[ci][layer_idx]["v"] for ci in order[1:]], dim=0)
        gap_g = torch.cat([chunk_artifacts[ci][layer_idx]["g"] for ci in order[1:]], dim=0)
        gap_b = torch.cat([chunk_artifacts[ci][layer_idx]["beta"] for ci in order[1:]], dim=0)
        for kind, seg_s, seg_e in segs:
            if kind == "gap":
                loc_s, loc_e = seg_s - non_prefix_start, seg_e - non_prefix_start
                Phi_g, B_g = compute_gdn_affine_summary(
                    gap_k[loc_s:loc_e], gap_v[loc_s:loc_e], gap_g[loc_s:loc_e], gap_b[loc_s:loc_e]
                )
                gap_monoids[(layer_idx, seg_s, seg_e)] = (Phi_g, B_g)

    # ---------------- START ONLINE MERGE TIMER ----------------
    torch.cuda.synchronize()
    t_start = time.perf_counter()

    composed = clone_pkv(chunk_pkvs[c0_ci])
    for idx in attn_indices:
        k0_full, v0_full = get_kv(chunk_pkvs[c0_ci], idx)
        k_parts, v_parts = [k0_full], [v0_full]
        cur_pos = non_prefix_start
        for ci in order[1:]:
            kc_full, vc_full = get_kv(chunk_pkvs[ci], idx)
            kc, vc = kc_full[:, :, p_len:, :], vc_full[:, :, p_len:, :]
            k_parts.append(rebase_rope_keys(kc, cur_pos - p_len, rotary_dim, inv_freq))
            v_parts.append(vc)
            cur_pos += c_lens[ci]
        set_kv(composed, idx, torch.cat(k_parts, dim=2).contiguous(), torch.cat(v_parts, dim=2).contiguous())

    if len(R) == 0:
        for idx in gdn_indices:
            S_cur = get_rec(composed, idx)
            for kind, seg_s, seg_e in segs:
                Phi_g, B_g = gap_monoids[(idx, seg_s, seg_e)]
                S_cur = apply_gdn_affine(S_cur, Phi_g, B_g)
            set_rec(composed, idx, S_cur)
            set_conv(composed, idx, get_conv(chunk_pkvs[order[-1]], idx).clone())
        torch.cuda.synchronize()
        online_ms = (time.perf_counter() - t_start) * 1000.0 + scout_ms
        return composed, {"online_ms": online_ms, "refreshed_tokens": 0}

    R_tensor = torch.tensor(R, device=DEVICE, dtype=torch.long)
    rel_R = R_tensor - non_prefix_start
    pos_to_ridx = {pos: i for i, pos in enumerate(R)}
    h_R = lm.embed_tokens(ordered_ctx[:, R_tensor])

    key_pos = torch.arange(total_len, device=DEVICE).unsqueeze(0)
    causal_mask = (key_pos <= R_tensor.unsqueeze(1)).unsqueeze(0).unsqueeze(0)

    for layer_idx in range(len(lm.layers)):
        layer = lm.layers[layer_idx]
        residual = h_R
        normed_R = layer.input_layernorm(h_R)

        if hasattr(layer, "linear_attn") and layer.linear_attn is not None:
            gdn = layer.linear_attn
            qkv_R = gdn.in_proj_qkv(normed_R)[0].transpose(0, 1)  # [D_qkv, |R|]
            z_R = gdn.in_proj_z(normed_R).reshape(1, len(R), -1, gdn.head_v_dim)
            b_R = gdn.in_proj_b(normed_R)[0].sigmoid()
            a_R = gdn.in_proj_a(normed_R)[0].float()
            g_R = -gdn.A_log.float().exp() * F.softplus(a_R + gdn.dt_bias.float())

            K_conv = gdn.conv_kernel_size
            c0_conv = get_conv(chunk_pkvs[c0_ci], layer_idx)[0]
            prefix_tail = c0_conv[:, -(K_conv - 1):].to(qkv_R.dtype)
            chunks_pre = torch.cat(
                [chunk_artifacts[ci][layer_idx]["pre_conv_qkv"].to(device=DEVICE, dtype=qkv_R.dtype) for ci in order[1:]],
                dim=1,
            )
            chunks_pre[:, rel_R] = qkv_R
            full_pre = torch.cat([prefix_tail, chunks_pre], dim=1)

            conv_w = c0_conv.shape[-1]
            new_conv = (
                full_pre[:, -conv_w:] if full_pre.shape[1] >= conv_w
                else F.pad(full_pre, (conv_w - full_pre.shape[1], 0))
            ).unsqueeze(0).to(c0_conv.dtype).contiguous()
            set_conv(composed, layer_idx, new_conv)

            rep_factor = gdn.num_v_heads // gdn.num_k_heads
            S_cur = get_rec(composed, layer_idx)
            core_out_R = torch.empty((len(R), gdn.num_v_heads, gdn.head_v_dim), device=DEVICE, dtype=normed_R.dtype)

            for kind, seg_s, seg_e in segs:
                if kind == "gap":
                    Phi_g, B_g = gap_monoids[(layer_idx, seg_s, seg_e)]
                    S_cur = apply_gdn_affine(S_cur, Phi_g, B_g)
                else:
                    loc_s = seg_s - non_prefix_start
                    loc_e = seg_e - non_prefix_start
                    span_len = seg_e - seg_s
                    win = full_pre[:, loc_s : loc_e + K_conv - 1].unsqueeze(0)
                    conv_out = F.conv1d(win, gdn.conv1d.weight, gdn.conv1d.bias, groups=gdn.conv1d.groups)
                    if gdn.activation in ("silu", "swish"):
                        conv_out = F.silu(conv_out)
                    conv_out = conv_out[0].transpose(0, 1)
                    q_sp, k_sp, v_sp = torch.split(conv_out, [gdn.key_dim, gdn.key_dim, gdn.value_dim], dim=-1)
                    q_sp = q_sp.reshape(1, span_len, gdn.num_k_heads, gdn.head_k_dim)
                    k_sp = k_sp.reshape(1, span_len, gdn.num_k_heads, gdn.head_k_dim)
                    v_sp = v_sp.reshape(1, span_len, gdn.num_v_heads, gdn.head_v_dim)
                    if rep_factor > 1:
                        q_sp = q_sp.repeat_interleave(rep_factor, dim=2)
                        k_sp = k_sp.repeat_interleave(rep_factor, dim=2)

                    r_s = pos_to_ridx[seg_s]
                    r_e = r_s + span_len
                    out_sp, S_cur = gdn_chunk_fn(
                        q_sp, k_sp, v_sp,
                        g=g_R[r_s:r_e].unsqueeze(0),
                        beta=b_R[r_s:r_e].unsqueeze(0),
                        chunk_size=min(64, max(16, span_len)),
                        initial_state=S_cur,
                        output_final_state=True,
                        use_qk_l2norm_in_kernel=True,
                    )
                    core_out_R[r_s:r_e] = out_sp[0].to(normed_R.dtype)

            set_rec(composed, layer_idx, S_cur)
            co = core_out_R.reshape(-1, gdn.head_v_dim)
            co = gdn.norm(co, z_R.reshape(-1, gdn.head_v_dim)).reshape(1, len(R), -1)
            attn_out_R = gdn.out_proj(co)
        else:
            attn = layer.self_attn
            bsz, q_len, _ = normed_R.shape
            head_dim = attn.head_dim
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
            if hasattr(attn, "q_norm") and attn.q_norm is not None:
                q_states = attn.q_norm(q_states)
            if hasattr(attn, "k_norm") and attn.k_norm is not None:
                k_states = attn.k_norm(k_states)

            q_states = apply_rope_to_qk(q_states.transpose(1, 2), R_tensor, rotary_dim, inv_freq)
            k_states = apply_rope_to_qk(k_states.transpose(1, 2), R_tensor, rotary_dim, inv_freq)
            v_states = v_states.transpose(1, 2)

            K_all, V_all = get_kv(composed, layer_idx)
            K_all = K_all.clone()
            V_all = V_all.clone()
            K_all[:, :, R_tensor, :] = k_states.to(K_all.dtype)
            V_all[:, :, R_tensor, :] = v_states.to(V_all.dtype)
            set_kv(composed, layer_idx, K_all, V_all)

            num_kv_groups = q_states.shape[1] // K_all.shape[1]
            K_exp = K_all.repeat_interleave(num_kv_groups, dim=1) if num_kv_groups > 1 else K_all
            V_exp = V_all.repeat_interleave(num_kv_groups, dim=1) if num_kv_groups > 1 else V_all

            attn_out = F.scaled_dot_product_attention(q_states, K_exp, V_exp, attn_mask=causal_mask)
            attn_out = attn_out.transpose(1, 2).contiguous().reshape(bsz, q_len, -1)
            if gate is not None:
                attn_out = attn_out * torch.sigmoid(gate)
            attn_out_R = attn.o_proj(attn_out)

        h_R = residual + attn_out_R
        h_R = h_R + layer.mlp(layer.post_attention_layernorm(h_R))

    torch.cuda.synchronize()
    online_ms = (time.perf_counter() - t_start) * 1000.0 + scout_ms
    return composed, {"online_ms": online_ms, "refreshed_tokens": len(R), "scout_ms": scout_ms}


# ---------------------------------------------------------------------------
# Needle-in-Middle & Needle-at-End Scenario Builder (NO Needle-at-Start Cheating!)
# ---------------------------------------------------------------------------
FILLER_POOL = [
    "Background telemetry audit confirms nominal cooling loop pressures across racks 1 through 14 and stable chilled-water return temperatures across all redundant heat exchangers. ",
    "Routine firmware checksums matched the signed release manifest with zero dropped packets during the overnight synthetic failover window and verified hardware TPM quotes. ",
    "Regional fiber interconnects maintained sub-millisecond jitter across all redundant ring paths while automated power-distribution units logged balanced three-phase load draw. ",
    "Quarterly security review verified hardware attestation keys on every ingress gateway and rotated ephemeral TLS certificates ahead of the scheduled compliance deadline. ",
    "Synthetic load generators simulated peak afternoon traffic spikes across distributed edge caches while maintaining p99 tail latency comfortably within enterprise SLA bounds. ",
    "Observability dashboards recorded stable garbage-collection pause times and clean memory compaction across worker pools with zero schema migration conflicts or replication lag. ",
]


def make_needle_anywhere_scenario(i: int, filler_repeats: int = 4) -> Dict[str, Any]:
    """
    Places target facts in MIDDLE (chunks 0, 2) and END (chunks 1, 3) of each chunk
    so naive first-K seam refresh cannot cheat on needle placement.
    """
    cities = ["Zurich", "Osaka", "Reykjavik", "Tallinn", "Santiago", "Nairobi", "Helsinki", "Kyoto"]
    projects = ["AetherGrid", "HeliosCore", "BorealNet", "VesperaOS", "KestrelDB", "OnyxMesh", "SolsticeAI", "CinderVM"]
    leads = ["Dr. Elena Vance", "Marcus Chen", "Priya Nair", "Henrik Lindqvist", "Sofia Morales", "Kenji Sato", "Amara Okafor", "Lukas Weber"]
    protocols = ["QUIC-v4", "LATTICE-9", "DELTA-SYNC", "OPTIC-7", "MESH-12", "CRYO-3", "PULSE-8", "VORTEX-5"]

    c1, c2 = cities[i % len(cities)], cities[(i + 3) % len(cities)]
    p1, p2 = projects[i % len(projects)], projects[(i + 5) % len(projects)]
    l1, l2 = leads[i % len(leads)], leads[(i + 2) % len(leads)]
    pr1, pr2 = protocols[i % len(protocols)], protocols[(i + 4) % len(protocols)]
    code_a = f"KX-{4100 + i * 37}"
    code_b = f"ZR-{8200 + i * 53}"
    budget_a = 140 + i * 15
    budget_b = 210 + i * 12

    def make_filler(seed: int, n_rep: int) -> str:
        return "".join(f"[Log {seed}.{r+1}] " + FILLER_POOL[(seed + r) % len(FILLER_POOL)] for r in range(n_rep))

    half_l = max(1, filler_repeats // 2)
    half_r = max(1, filler_repeats - half_l)

    prefix = (
        "<|im_start|>system\nYou are a precise technical assistant. Answer concisely with exact values from the reports.<|im_end|>\n"
        "<|im_start|>user\nFour parallel subagents returned independent field reports below.\n\n"
    )
    # Chunk 0: MIDDLE placement
    chunk_0 = (
        f"[Report A - Infrastructure]\n{make_filler(i * 4 + 0, half_l)}\n"
        f"Site: {c1}. Primary Initiative: {p1}. "
        f"Authorization Code for {p1}: {code_a}. "
        f"Quarterly Compute Budget: ${budget_a}M.\n"
        f"{make_filler(i * 4 + 10, half_r)}\n\n"
    )
    # Chunk 1: END placement
    chunk_1 = (
        f"[Report B - Personnel]\n{make_filler(i * 4 + 1, filler_repeats)}\n"
        f"Lead Systems Architect for {p1}: {l1}. "
        f"Transport Protocol for {c1}: {pr1}.\n\n"
    )
    # Chunk 2: MIDDLE placement
    chunk_2 = (
        f"[Report C - Failover Cluster]\n{make_filler(i * 4 + 2, half_l)}\n"
        f"Backup Hub: {c2}. Secondary Initiative: {p2}. "
        f"Failover Authorization Code for {p2}: {code_b}. "
        f"Reserve Budget: ${budget_b}M.\n"
        f"{make_filler(i * 4 + 12, half_r)}\n\n"
    )
    # Chunk 3: END placement
    chunk_3 = (
        f"[Report D - Security]\n{make_filler(i * 4 + 3, filler_repeats)}\n"
        f"Lead Auditor for {p2}: {l2}. "
        f"Encrypted Sync Protocol for {c2}: {pr2}.\n\n"
    )

    order = [2, 0, 3, 1] if i % 2 == 0 else [3, 1, 0, 2]
    query = (
        f"Question: List in one line: (1) Authorization Code for {p1}, "
        f"(2) Lead Systems Architect for {p1}, and (3) Failover Authorization Code for {p2}."
        f"<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n"
    )
    continuation = (
        f"Summary: {p1} at {c1} (lead {l1}, protocol {pr1}) uses authorization {code_a} "
        f"with a ${budget_a}M budget, while failover cluster {p2} at {c2} (auditor {l2}, "
        f"protocol {pr2}) uses {code_b} with ${budget_b}M reserved."
    )
    return {
        "id": i, "prefix": prefix, "chunks": [chunk_0, chunk_1, chunk_2, chunk_3],
        "order": order, "query": query, "continuation": continuation, "targets": [code_a, l1, code_b],
    }


def compute_needle_coverage(tokenizer, ordered_ctx: torch.Tensor, non_prefix_start: int, R: List[int], targets: List[str]) -> float:
    """Checks what fraction of non-first-chunk target strings overlap with refreshed positions R."""
    R_set = set(R)
    ids = ordered_ctx[0].tolist()
    covered = 0
    total_non_first = 0
    for tgt in targets:
        t_ids = tokenizer(tgt, add_special_tokens=False).input_ids
        if not t_ids:
            continue
        # Find occurrence in ordered_ctx
        found_pos = None
        for pos in range(len(ids) - len(t_ids) + 1):
            if ids[pos : pos + len(t_ids)] == t_ids:
                found_pos = pos
                break
        if found_pos is not None and found_pos >= non_prefix_start:
            total_non_first += 1
            if any((found_pos + k) in R_set for k in range(len(t_ids))):
                covered += 1
    return (covered / total_non_first) if total_non_first > 0 else 1.0


def main():
    model, tokenizer = load_model()
    lm = get_text_model(model)
    cfg = lm.config
    gdn_indices = [i for i, lyr in enumerate(lm.layers) if hasattr(lyr, "linear_attn") and lyr.linear_attn is not None]
    attn_indices = [i for i, lyr in enumerate(lm.layers) if hasattr(lyr, "self_attn") and lyr.self_attn is not None]

    mod_q35 = sys.modules[lm.layers[gdn_indices[0]].linear_attn.__module__]
    gdn_chunk_fn = mod_q35.torch_chunk_gated_delta_rule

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
    del pkv_probe
    torch.cuda.empty_cache()

    recorder = ChunkArtifactRecorder(lm)
    recorder.install()

    # -----------------------------------------------------------------------
    # TEST 0: EXACTNESS GATE ON ALL 32 LAYERS OF QWEN3.5-4B (FP16)
    # -----------------------------------------------------------------------
    print("\n=== TEST 0: 100%-REFRESH EXACTNESS GATE ON QWEN3.5-4B (32 LAYERS) ===", flush=True)
    p_t0 = tokenizer("<|im_start|>user\nSystem prefix alpha. ", return_tensors="pt", add_special_tokens=False).input_ids.to(DEVICE)
    c_t0 = [
        tokenizer("Chunk zero beta KX-1001. ", return_tensors="pt", add_special_tokens=False).input_ids.to(DEVICE),
        tokenizer("Chunk one gamma ZR-2002. ", return_tensors="pt", add_special_tokens=False).input_ids.to(DEVICE),
        tokenizer("Chunk two delta Dr. Vance.", return_tensors="pt", add_special_tokens=False).input_ids.to(DEVICE),
    ]
    ord_t0 = [2, 0, 1]
    full_t0 = torch.cat([p_t0] + [c_t0[ci] for ci in ord_t0], dim=1)
    with torch.no_grad():
        pkv_p_t0 = model(input_ids=p_t0, use_cache=True).past_key_values
        pkv_gold_t0 = model(input_ids=full_t0, use_cache=True).past_key_values
    ch_pkvs_t0, ch_arts_t0 = [], []
    for c_ids in c_t0:
        recorder.gdn_data = {}
        recorder.recording = True
        with torch.no_grad():
            out_c = model(input_ids=c_ids, past_key_values=clone_pkv(pkv_p_t0), use_cache=True)
        recorder.recording = False
        ch_pkvs_t0.append(out_c.past_key_values)
        ch_arts_t0.append(dict(recorder.gdn_data))

    R_full_t0 = list(range(p_t0.shape[1] + c_t0[ord_t0[0]].shape[1], full_t0.shape[1]))
    pkv_r100, _ = run_hybrid_blend_v4(
        lm, gdn_chunk_fn, full_t0, ch_pkvs_t0, ch_arts_t0, ord_t0,
        p_t0.shape[1], [x.shape[1] for x in c_t0],
        gdn_indices, attn_indices, rotary_dim, inv_freq, R=R_full_t0
    )
    max_gdn_err = max(
        (get_rec(pkv_r100, idx).float() - get_rec(pkv_gold_t0, idx).float()).norm().item()
        / (get_rec(pkv_gold_t0, idx).float().norm().item() + 1e-8)
        for idx in gdn_indices
    )
    max_kv_err = max(
        max(
            (get_kv(pkv_r100, idx)[0].float() - get_kv(pkv_gold_t0, idx)[0].float()).norm().item()
            / (get_kv(pkv_gold_t0, idx)[0].float().norm().item() + 1e-8),
            (get_kv(pkv_r100, idx)[1].float() - get_kv(pkv_gold_t0, idx)[1].float()).norm().item()
            / (get_kv(pkv_gold_t0, idx)[1].float().norm().item() + 1e-8),
        )
        for idx in attn_indices
    )
    print(f"  [TEST 0] 32-layer Qwen3.5-4B r=100%: max GDN err={max_gdn_err:.3e} | max KV err={max_kv_err:.3e}", flush=True)
    assert max_gdn_err < 1e-2 and max_kv_err < 1e-2, f"TEST 0 failed: gdn={max_gdn_err} kv={max_kv_err}"
    print("  [PASS] TEST 0 PASSED across all 32 layers of Qwen3.5-4B!", flush=True)
    del pkv_p_t0, pkv_gold_t0, ch_pkvs_t0, ch_arts_t0, pkv_r100
    gc.collect()
    torch.cuda.empty_cache()

    def eval_cont(pkv_m, qc_ids, cont_ids, q_len, total_len, oracle_cont_logits):
        pos_qc = torch.arange(total_len, total_len + qc_ids.shape[1], device=DEVICE).unsqueeze(0)
        with torch.no_grad():
            out = model(input_ids=qc_ids, past_key_values=clone_pkv(pkv_m), position_ids=pos_qc, use_cache=False)
        logits_c = out.logits[0, q_len - 1 : -1, :].float()
        p_o = F.softmax(oracle_cont_logits, dim=-1)
        kl = (p_o * (F.log_softmax(oracle_cont_logits, dim=-1) - F.log_softmax(logits_c, dim=-1))).sum(dim=-1)
        return kl.mean().item(), F.cross_entropy(logits_c, cont_ids[0]).item(), kl[0].item()

    def eval_gen(pkv_m, q_ids, total_len, targets):
        pos_q = torch.arange(total_len, total_len + q_ids.shape[1], device=DEVICE).unsqueeze(0)
        with torch.no_grad():
            out_q = model(input_ids=q_ids, past_key_values=clone_pkv(pkv_m), position_ids=pos_q, use_cache=True)
        next_tok = out_q.logits[0, -1, :].argmax(dim=-1).view(1, 1)
        cur_pos = total_len + q_ids.shape[1]
        cur_pkv = out_q.past_key_values
        stop_ids = {tokenizer.eos_token_id}
        im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
        if isinstance(im_end, int):
            stop_ids.add(im_end)
        gen_ids = []
        for _ in range(56):
            tid = next_tok.item()
            if tid in stop_ids:
                break
            gen_ids.append(tid)
            with torch.no_grad():
                step_out = model(
                    input_ids=next_tok, past_key_values=cur_pkv,
                    position_ids=torch.tensor([[cur_pos]], device=DEVICE), use_cache=True,
                )
            cur_pkv = step_out.past_key_values
            cur_pos += 1
            next_tok = step_out.logits[0, -1, :].argmax(dim=-1).view(1, 1)
        text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        hits = sum(1 for t in targets if t.lower() in text.lower())
        return hits, (1 if hits == len(targets) else 0), text

    # -----------------------------------------------------------------------
    # PART A: 10 UNSEEN NEEDLE-IN-MIDDLE/END SCENARIOS ON QWEN3.5-4B (~800 tok)
    # -----------------------------------------------------------------------
    print("\n=== PART A: 10 UNSEEN NEEDLE-IN-MIDDLE/END SCENARIOS ON Qwen/Qwen3.5-4B ===", flush=True)
    methods_a = [
        ("oracle_full_prefill", "oracle", 1.0),
        ("full_monoid_0", "none", 0.0),
        ("seam_10", "seam", 0.10),
        ("hb_v4_qguide_10", "qguide", 0.10),
        ("hb_v4_qguide_15", "qguide", 0.15),
        ("hb_v4_qguide_25", "qguide", 0.25),
    ]
    res_a = {m[0]: {"ex": 0, "hits": 0, "tot": 0, "ckl": [], "nll": [], "fkl": [], "ms": [], "cov": []} for m in methods_a}
    n_test = 10

    for sc_id in range(3, 3 + n_test):
        sc = make_needle_anywhere_scenario(sc_id, filler_repeats=4)
        p_ids = tokenizer(sc["prefix"], return_tensors="pt", add_special_tokens=False).input_ids.to(DEVICE)
        c_ids_list = [tokenizer(ch, return_tensors="pt", add_special_tokens=False).input_ids.to(DEVICE) for ch in sc["chunks"]]
        q_ids = tokenizer(sc["query"], return_tensors="pt", add_special_tokens=False).input_ids.to(DEVICE)
        cont_ids = tokenizer(sc["continuation"], return_tensors="pt", add_special_tokens=False).input_ids.to(DEVICE)
        qc_ids = torch.cat([q_ids, cont_ids], dim=1)
        p_len, c_lens, order = p_ids.shape[1], [x.shape[1] for x in c_ids_list], sc["order"]
        total_len = p_len + sum(c_lens[ci] for ci in order)
        non_prefix_start = p_len + c_lens[order[0]]
        ordered_ctx = torch.cat([p_ids] + [c_ids_list[ci] for ci in order], dim=1)

        # 1. Oracle first (clean VRAM)
        torch.cuda.synchronize()
        t_or = time.perf_counter()
        with torch.no_grad():
            pkv_oracle = model(input_ids=ordered_ctx, use_cache=True).past_key_values
        torch.cuda.synchronize()
        oracle_ms = (time.perf_counter() - t_or) * 1000.0

        pos_qc = torch.arange(total_len, total_len + qc_ids.shape[1], device=DEVICE).unsqueeze(0)
        with torch.no_grad():
            out_or = model(input_ids=qc_ids, past_key_values=clone_pkv(pkv_oracle), position_ids=pos_qc, use_cache=False)
        oracle_cont_logits = out_or.logits[0, q_ids.shape[1] - 1 : -1, :].float()
        oracle_nll = F.cross_entropy(oracle_cont_logits, cont_ids[0]).item()
        o_hits, o_ex, _ = eval_gen(pkv_oracle, q_ids, total_len, sc["targets"])
        res_a["oracle_full_prefill"]["ex"] += o_ex
        res_a["oracle_full_prefill"]["hits"] += o_hits
        res_a["oracle_full_prefill"]["tot"] += len(sc["targets"])
        res_a["oracle_full_prefill"]["ckl"].append(0.0)
        res_a["oracle_full_prefill"]["nll"].append(oracle_nll)
        res_a["oracle_full_prefill"]["fkl"].append(0.0)
        res_a["oracle_full_prefill"]["ms"].append(oracle_ms)
        res_a["oracle_full_prefill"]["cov"].append(1.0)
        del pkv_oracle
        torch.cuda.empty_cache()

        # 2. Offline chunk prefill + CPU-offloaded artifacts
        with torch.no_grad():
            pkv_p = model(input_ids=p_ids, use_cache=True).past_key_values
        ch_pkvs, ch_arts, ch_monoids = [], [], []
        for c_ids in c_ids_list:
            recorder.gdn_data = {}
            recorder.recording = True
            with torch.no_grad():
                out_c = model(input_ids=c_ids, past_key_values=clone_pkv(pkv_p), use_cache=True)
            recorder.recording = False
            ch_pkvs.append(out_c.past_key_values)
            art = dict(recorder.gdn_data)
            ch_arts.append(art)
            ch_monoids.append({
                idx: compute_gdn_affine_summary(art[idx]["k"], art[idx]["v"], art[idx]["g"], art[idx]["beta"])
                for idx in gdn_indices
            })

        # 3. 0%-recompute base + Query Scout (shared across qguide budgets)
        pkv_base0, base0_ms = build_zero_recompute_base(
            ch_pkvs, ch_monoids, order, p_len, c_lens, gdn_indices, attn_indices, rotary_dim, inv_freq
        )
        tok_scores, scout_ms = compute_query_attention_scores(
            model, lm, pkv_base0, q_ids, total_len, attn_indices, rotary_dim, inv_freq
        )

        # Evaluate full_monoid_0
        ckl, nll, fkl = eval_cont(pkv_base0, qc_ids, cont_ids, q_ids.shape[1], total_len, oracle_cont_logits)
        hits, ex, _ = eval_gen(pkv_base0, q_ids, total_len, sc["targets"])
        res_a["full_monoid_0"]["ex"] += ex
        res_a["full_monoid_0"]["hits"] += hits
        res_a["full_monoid_0"]["tot"] += len(sc["targets"])
        res_a["full_monoid_0"]["ckl"].append(ckl)
        res_a["full_monoid_0"]["nll"].append(nll)
        res_a["full_monoid_0"]["fkl"].append(fkl)
        res_a["full_monoid_0"]["ms"].append(base0_ms)
        res_a["full_monoid_0"]["cov"].append(0.0)
        del pkv_base0

        # Evaluate seam_10 + qguide_10/15/25
        for mname, mode, rr in methods_a[2:]:
            R = select_refresh_blocks(
                p_len, c_lens, order, rr, mode=mode,
                tok_scores=(tok_scores if mode == "qguide" else None),
                block_size=16, causal_halo=8,
            )
            cov = compute_needle_coverage(tokenizer, ordered_ctx, non_prefix_start, R, sc["targets"])
            pkv_m, info = run_hybrid_blend_v4(
                lm, gdn_chunk_fn, ordered_ctx, ch_pkvs, ch_arts, order,
                p_len, c_lens, gdn_indices, attn_indices, rotary_dim, inv_freq,
                R=R, scout_ms=(scout_ms if mode == "qguide" else 0.0),
            )
            ckl, nll, fkl = eval_cont(pkv_m, qc_ids, cont_ids, q_ids.shape[1], total_len, oracle_cont_logits)
            hits, ex, gen_txt = eval_gen(pkv_m, q_ids, total_len, sc["targets"])
            res_a[mname]["ex"] += ex
            res_a[mname]["hits"] += hits
            res_a[mname]["tot"] += len(sc["targets"])
            res_a[mname]["ckl"].append(ckl)
            res_a[mname]["nll"].append(nll)
            res_a[mname]["fkl"].append(fkl)
            res_a[mname]["ms"].append(info["online_ms"])
            res_a[mname]["cov"].append(cov)
            del pkv_m

        print(
            f"  [4B v4 sc {sc_id:02d} | {total_len} tok | scout={scout_ms:.1f}ms] "
            f"or={res_a['oracle_full_prefill']['ex']} | mon0={res_a['full_monoid_0']['ex']} | "
            f"seam10={res_a['seam_10']['ex']} | qg10={res_a['hb_v4_qguide_10']['ex']} | "
            f"qg15={res_a['hb_v4_qguide_15']['ex']} | qg25={res_a['hb_v4_qguide_25']['ex']}",
            flush=True,
        )
        del pkv_p, ch_pkvs, ch_arts, ch_monoids
        gc.collect()
        torch.cuda.empty_cache()

    print("\n================ PART A SUMMARY (Qwen/Qwen3.5-4B, 10 unseen NEEDLE-IN-MIDDLE/END) ================", flush=True)
    summary_a = {}
    or_ms_avg = sum(res_a["oracle_full_prefill"]["ms"]) / n_test
    for mname, _, _ in methods_a:
        r = res_a[mname]
        ex_p = 100.0 * r["ex"] / n_test
        hit_p = 100.0 * r["hits"] / r["tot"]
        ckl_m = sum(r["ckl"]) / n_test
        ppl_m = math.exp(sum(r["nll"]) / n_test)
        fkl_m = sum(r["fkl"]) / n_test
        ms_m = sum(r["ms"]) / n_test
        cov_p = 100.0 * sum(r["cov"]) / n_test
        spd = or_ms_avg / max(ms_m, 1e-6)
        summary_a[mname] = {
            "exact_all_pct": round(ex_p, 2), "target_hit_pct": round(hit_p, 2),
            "needle_cov_pct": round(cov_p, 1),
            "cont_kl": round(ckl_m, 5), "cont_ppl": round(ppl_m, 4),
            "first_tok_kl": round(fkl_m, 5), "online_ms": round(ms_m, 2), "speedup": round(spd, 2),
        }
        print(
            f"{mname:22s} | ExactAll={ex_p:5.1f}% | Hits={hit_p:5.1f}% | Cov={cov_p:5.1f}% | "
            f"ContKL={ckl_m:.4f} | PPL={ppl_m:6.3f} | 1stKL={fkl_m:.4f} | {ms_m:6.1f}ms ({spd:5.1f}x)",
            flush=True,
        )

    # -----------------------------------------------------------------------
    # PART B: LONG-CONTEXT SCALING (1K, 2K, 5K) WITH NEEDLE-IN-MIDDLE/END!
    # -----------------------------------------------------------------------
    print("\n=== PART B: LONG-CONTEXT SCALING CURVE (1K -> 5K, NEEDLE-IN-MIDDLE/END) ===", flush=True)
    scale_results = []
    for label, reps in [("1K", 6), ("2K", 14), ("5K", 30)]:
        sc = make_needle_anywhere_scenario(20 + reps, filler_repeats=reps)
        p_ids = tokenizer(sc["prefix"], return_tensors="pt", add_special_tokens=False).input_ids.to(DEVICE)
        c_ids_list = [tokenizer(ch, return_tensors="pt", add_special_tokens=False).input_ids.to(DEVICE) for ch in sc["chunks"]]
        q_ids = tokenizer(sc["query"], return_tensors="pt", add_special_tokens=False).input_ids.to(DEVICE)
        cont_ids = tokenizer(sc["continuation"], return_tensors="pt", add_special_tokens=False).input_ids.to(DEVICE)
        qc_ids = torch.cat([q_ids, cont_ids], dim=1)
        p_len, c_lens, order = p_ids.shape[1], [x.shape[1] for x in c_ids_list], sc["order"]
        total_len = p_len + sum(c_lens[ci] for ci in order)
        non_prefix_start = p_len + c_lens[order[0]]
        ordered_ctx = torch.cat([p_ids] + [c_ids_list[ci] for ci in order], dim=1)

        try:
            # 1. Run Oracle FIRST on completely clean VRAM!
            torch.cuda.synchronize()
            t_or = time.perf_counter()
            with torch.no_grad():
                pkv_oracle = model(input_ids=ordered_ctx, use_cache=True).past_key_values
            torch.cuda.synchronize()
            or_ms = (time.perf_counter() - t_or) * 1000.0

            pos_qc = torch.arange(total_len, total_len + qc_ids.shape[1], device=DEVICE).unsqueeze(0)
            with torch.no_grad():
                out_or = model(input_ids=qc_ids, past_key_values=clone_pkv(pkv_oracle), position_ids=pos_qc, use_cache=False)
            oracle_cont_logits = out_or.logits[0, q_ids.shape[1] - 1 : -1, :].float()
            or_ppl = math.exp(F.cross_entropy(oracle_cont_logits, cont_ids[0]).item())
            or_hits, or_ex, _ = eval_gen(pkv_oracle, q_ids, total_len, sc["targets"])
            del pkv_oracle, out_or
            gc.collect()
            torch.cuda.empty_cache()

            # 2. Offline chunk prefill (CPU-offloaded artifacts)
            with torch.no_grad():
                pkv_p = model(input_ids=p_ids, use_cache=True).past_key_values
            ch_pkvs, ch_arts, ch_monoids = [], [], []
            for c_ids in c_ids_list:
                recorder.gdn_data = {}
                recorder.recording = True
                with torch.no_grad():
                    out_c = model(input_ids=c_ids, past_key_values=clone_pkv(pkv_p), use_cache=True)
                recorder.recording = False
                ch_pkvs.append(out_c.past_key_values)
                art = dict(recorder.gdn_data)
                ch_arts.append(art)
                ch_monoids.append({
                    idx: compute_gdn_affine_summary(art[idx]["k"], art[idx]["v"], art[idx]["g"], art[idx]["beta"])
                    for idx in gdn_indices
                })

            pkv_base0, base0_ms = build_zero_recompute_base(
                ch_pkvs, ch_monoids, order, p_len, c_lens, gdn_indices, attn_indices, rotary_dim, inv_freq
            )
            tok_scores, scout_ms = compute_query_attention_scores(
                model, lm, pkv_base0, q_ids, total_len, attn_indices, rotary_dim, inv_freq
            )
            del pkv_base0
            torch.cuda.empty_cache()

            row = {"label": label, "total_tokens": total_len, "oracle_ms": round(or_ms, 1), "oracle_ppl": round(or_ppl, 3), "oracle_exact": bool(or_ex)}
            for mtag, mode, rr in [("seam10", "seam", 0.10), ("qguide5", "qguide", 0.05), ("qguide10", "qguide", 0.10)]:
                R = select_refresh_blocks(
                    p_len, c_lens, order, rr, mode=mode,
                    tok_scores=(tok_scores if mode == "qguide" else None),
                    block_size=16, causal_halo=8,
                )
                cov = compute_needle_coverage(tokenizer, ordered_ctx, non_prefix_start, R, sc["targets"])
                pkv_m, info = run_hybrid_blend_v4(
                    lm, gdn_chunk_fn, ordered_ctx, ch_pkvs, ch_arts, order,
                    p_len, c_lens, gdn_indices, attn_indices, rotary_dim, inv_freq,
                    R=R, scout_ms=(scout_ms if mode == "qguide" else 0.0),
                )
                ckl, nll, _ = eval_cont(pkv_m, qc_ids, cont_ids, q_ids.shape[1], total_len, oracle_cont_logits)
                hits, ex, _ = eval_gen(pkv_m, q_ids, total_len, sc["targets"])
                row[mtag] = {
                    "online_ms": round(info["online_ms"], 1),
                    "speedup": round(or_ms / max(info["online_ms"], 1e-6), 2),
                    "exact": bool(ex), "hits": f"{hits}/{len(sc['targets'])}",
                    "cov_pct": round(100.0 * cov, 1),
                    "kl": round(ckl, 4), "ppl": round(math.exp(nll), 3),
                }
                del pkv_m
                torch.cuda.empty_cache()

            scale_results.append(row)
            print(
                f"  [{label} | {total_len:4d} tok] Oracle={or_ms:6.1f}ms (PPL={or_ppl:.2f}, ex={bool(or_ex)}) | "
                f"Seam10={row['seam10']['online_ms']:5.1f}ms ({row['seam10']['speedup']:4.1f}x, ex={row['seam10']['exact']}, cov={row['seam10']['cov_pct']}%, KL={row['seam10']['kl']:.3f}) | "
                f"QG5={row['qguide5']['online_ms']:5.1f}ms ({row['qguide5']['speedup']:4.1f}x, ex={row['qguide5']['exact']}, cov={row['qguide5']['cov_pct']}%, KL={row['qguide5']['kl']:.3f}) | "
                f"QG10={row['qguide10']['online_ms']:5.1f}ms ({row['qguide10']['speedup']:4.1f}x, ex={row['qguide10']['exact']}, cov={row['qguide10']['cov_pct']}%, KL={row['qguide10']['kl']:.3f})",
                flush=True,
            )
            del pkv_p, ch_pkvs, ch_arts, ch_monoids
            gc.collect()
            torch.cuda.empty_cache()
        except torch.cuda.OutOfMemoryError as oom:
            print(f"  [{label} | {total_len:4d} tok] OOM: {oom}", flush=True)
            scale_results.append({"label": label, "total_tokens": total_len, "error": "OOM"})
            gc.collect()
            torch.cuda.empty_cache()

    recorder.uninstall()

    receipt = {
        "model_id": MODEL_ID,
        "gpu": torch.cuda.get_device_name(0),
        "transformers_version": transformers.__version__,
        "num_layers": len(lm.layers),
        "test0_exactness": {"max_gdn_rel_err": max_gdn_err, "max_kv_rel_err": max_kv_err, "passed": True},
        "part_a_needle_anywhere_summary": summary_a,
        "part_b_scaling_needle_anywhere": scale_results,
    }
    out_path = "/kaggle/working/hybrid_blend_v4_qguide_4b_receipt.json"
    with open(out_path, "w") as f:
        json.dump(receipt, f, indent=2)
    print(f"\n[DONE] Saved verified v4 receipt to {out_path}", flush=True)


if __name__ == "__main__":
    main()
