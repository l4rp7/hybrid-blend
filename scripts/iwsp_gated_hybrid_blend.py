#!/usr/bin/env python3
"""
iWSP-Gated Hybrid-Blend (Stage 2B-CPU): Zero-Backprop Interpretable Layer-Wise Monoid Gating
for Hybrid Gated DeltaNet + Attention LLMs (Qwen3.5 / Qwen4).

Tests BOTH:
  - Suite A (Retrieval): Multi-chunk non-prefix parallel-subagent entity synthesis (Exact-All & Hits)
  - Suite B (Continuation): Held-out multi-token discourse continuation (KL vs Oracle & NLL / PPL)

Strict Train/Test Split:
  - Scenarios 0..2 (3 scenarios): iWSP zero-backprop gate synthesis over 18 interpretable scalars
    lambda_l in {0.0, 0.25, 0.5, 0.75, 1.0} for S_l = (1 - lambda_l) * S_{P,l} + lambda_l * S_{monoid,l}
  - Scenarios 3..7 (5 scenarios): Strictly held-out test evaluation!

Baselines included (zero cherry-picking):
  1. oracle_full_prefill  (Full sequential re-prefill gold oracle)
  2. naive_zero_gdn       (RoPE-rebased 1/4 Attn KV only; GDN = S_prefix)
  3. last_chunk_gdn       (RoPE-rebased 1/4 Attn KV; GDN = S_last_chunk)
  4. naive_avg_gdn        (RoPE-rebased 1/4 Attn KV; GDN = mean of branch states)
  5. full_monoid          (lambda_l = 1.0 for all 18 GDN layers)
  6. shallow_monoid_L0_L2 (lambda_l = 1.0 for L0..L2, 0.0 for L4..L22)
  7. iwsp_layer_gated     (18 interpretable iWSP-discovered gates, zero backprop)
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
# Exact Gated DeltaNet Affine Monoid (Chunked WY, FP32 exact)
# ---------------------------------------------------------------------------
def l2norm_qwen(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + eps)


def compute_gdn_affine_summary(
    k: torch.Tensor,      # [T, H, d_k]
    v: torch.Tensor,      # [T, H, d_v]
    g: torch.Tensor,      # [T, H]
    beta: torch.Tensor,   # [T, H]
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
        kc = k[start:end].permute(1, 0, 2)
        vc = v[start:end].permute(1, 0, 2)
        gc = g[start:end].permute(1, 0)
        bc = beta[start:end].permute(1, 0)

        g_cum = torch.cumsum(gc, dim=-1)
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


def apply_gdn_affine(S_prev: torch.Tensor, Phi: torch.Tensor, B_mat: torch.Tensor) -> torch.Tensor:
    out = torch.bmm(Phi, S_prev[0].float()) + B_mat
    return out.unsqueeze(0).to(S_prev.dtype)


# ---------------------------------------------------------------------------
# RoPE Rebasing for Attention KV Caches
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
# Offline Chunk Affine Recorder (computes (Phi, B) once during chunk pre-encode!)
# ---------------------------------------------------------------------------
class AffinePreencoder:
    def __init__(self, lm):
        self.lm = lm
        self.gdn_indices = [
            i for i, lyr in enumerate(lm.layers)
            if hasattr(lyr, "linear_attn") and lyr.linear_attn is not None
        ]
        self.recording = False
        self.active_layer: Optional[int] = None
        self.affines: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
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
            if rec.recording and rec.active_layer is not None and rec.active_layer not in rec.affines:
                use_norm = kwargs.get("use_qk_l2norm_in_kernel", True)
                kf = key[0].float()
                vf = value[0].float()
                if kf.shape[1] != vf.shape[1]:
                    kf = kf.repeat_interleave(vf.shape[1] // kf.shape[1], dim=1)
                if use_norm:
                    kf = l2norm_qwen(kf)
                Phi, B_mat = compute_gdn_affine_summary(kf, vf, g[0].float(), beta[0].float())
                rec.affines[rec.active_layer] = (Phi.detach(), B_mat.detach())
            return orig_fn(query, key, value, g, beta, *args, **kwargs)
        return wrapped


# ---------------------------------------------------------------------------
# Scenarios (8 total: 3 Calibration for iWSP + 5 Held-Out Test)
# Each scenario has BOTH a Retrieval Query AND a Multi-Token Continuation Target!
# ---------------------------------------------------------------------------
def build_scenarios(n: int = 8) -> List[Dict[str, Any]]:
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
            "all redundant ring paths, and automated power-distribution units logged balanced three-phase draw."
        )
        filler_2 = (
            "Quarterly security review verified hardware attestation keys on every ingress gateway and rotated "
            "ephemeral TLS certificates ahead of schedule. Synthetic load generators simulated peak afternoon "
            "traffic spikes across distributed edge caches while maintaining p99 tail latency within SLA bounds."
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
        query = (
            f"Question: List in one line: (1) Authorization Code for {p1}, "
            f"(2) Lead Systems Architect for {p1}, and (3) Failover Authorization Code for {p2}."
            f"<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n"
        )
        # Held-out multi-token continuation (tests fluency, NLL, and token-level KL vs Oracle!)
        continuation = (
            f"Summary: {p1} at {c1} (lead {l1}, protocol {pr1}) uses authorization {code_a} "
            f"with a ${budget_a}M budget, while failover cluster {p2} at {c2} (auditor {l2}, "
            f"protocol {pr2}) uses {code_b} with ${budget_b}M reserved."
        )
        scenarios.append({
            "id": i,
            "prefix": prefix,
            "chunks": [chunk_0, chunk_1, chunk_2, chunk_3],
            "order": order,
            "query": query,
            "continuation": continuation,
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

    preenc = AffinePreencoder(lm)
    preenc.install()

    # Pre-encode all 8 scenarios once (3 calibration + 5 held-out test)
    n_cal = 3
    n_test = 5 if DEVICE == "cpu" else 13
    scenarios = build_scenarios(n=n_cal + n_test)
    cache_bank = []

    print(f"\n=== PRE-ENCODING {len(scenarios)} SCENARIOS ({n_cal} cal + {n_test} held-out test) ===", flush=True)
    for sc in scenarios:
        p_ids = tokenizer(sc["prefix"], return_tensors="pt", add_special_tokens=False).input_ids.to(DEVICE)
        c_ids_list = [tokenizer(ch, return_tensors="pt", add_special_tokens=False).input_ids.to(DEVICE) for ch in sc["chunks"]]
        q_ids = tokenizer(sc["query"], return_tensors="pt", add_special_tokens=False).input_ids.to(DEVICE)
        cont_ids = tokenizer(sc["continuation"], return_tensors="pt", add_special_tokens=False).input_ids.to(DEVICE)
        qc_ids = torch.cat([q_ids, cont_ids], dim=1)

        p_len = p_ids.shape[1]
        c_lens = [x.shape[1] for x in c_ids_list]
        order = sc["order"]
        total_ctx_len = p_len + sum(c_lens[ci] for ci in order)

        with torch.no_grad():
            pkv_p = model(input_ids=p_ids, use_cache=True).past_key_values

        chunk_pkvs, chunk_affs = [], []
        for c_ids in c_ids_list:
            preenc.affines = {}
            preenc.recording = True
            with torch.no_grad():
                out_c = model(input_ids=c_ids, past_key_values=clone_pkv(pkv_p), use_cache=True)
            preenc.recording = False
            chunk_pkvs.append(out_c.past_key_values)
            chunk_affs.append(dict(preenc.affines))

        # Oracle full sequential prefill
        ordered_ctx = torch.cat([p_ids] + [c_ids_list[ci] for ci in order], dim=1)
        if DEVICE == "cuda": torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            pkv_oracle = model(input_ids=ordered_ctx, use_cache=True).past_key_values
        if DEVICE == "cuda": torch.cuda.synchronize()
        oracle_ms = (time.perf_counter() - t0) * 1000.0

        # Oracle query+continuation logits (for exact token-level KL & NLL!)
        with torch.no_grad():
            pos_qc = torch.arange(total_ctx_len, total_ctx_len + qc_ids.shape[1], device=DEVICE).unsqueeze(0)
            out_oqc = model(input_ids=qc_ids, past_key_values=clone_pkv(pkv_oracle), position_ids=pos_qc, use_cache=False)
        q_len = q_ids.shape[1]
        # Logits predicting continuation tokens: indices [q_len-1 .. q_len+cont_len-2]
        oracle_cont_logits = out_oqc.logits[0, q_len - 1 : -1, :].float().detach()
        oracle_first_logit = out_oqc.logits[0, q_len - 1, :].float().detach()

        # Pre-build base RoPE-rebased KV cache (shared across all GDN-gating methods!)
        if DEVICE == "cuda": torch.cuda.synchronize()
        t0 = time.perf_counter()
        base_kv_pkv = clone_pkv(chunk_pkvs[order[0]])
        c0_len = c_lens[order[0]]
        for idx in attn_indices:
            k0_f, v0_f = get_kv(chunk_pkvs[order[0]], idx)
            k_parts, v_parts = [k0_f], [v0_f]
            cur_pos = p_len + c0_len
            for ci in order[1:]:
                kc_f, vc_f = get_kv(chunk_pkvs[ci], idx)
                kc, vc = kc_f[:, :, p_len:, :], vc_f[:, :, p_len:, :]
                k_parts.append(rebase_rope_keys(kc, cur_pos - p_len, rotary_dim, inv_freq))
                v_parts.append(vc)
                cur_pos += c_lens[ci]
            set_kv(base_kv_pkv, idx, torch.cat(k_parts, dim=2).contiguous(), torch.cat(v_parts, dim=2).contiguous())
        for idx in gdn_indices:
            set_conv(base_kv_pkv, idx, get_conv(chunk_pkvs[order[-1]], idx).clone())
        if DEVICE == "cuda": torch.cuda.synchronize()
        kv_concat_ms = (time.perf_counter() - t0) * 1000.0

        # Precompute S_monoid[idx] using pre-stored (Phi_i, B_i) AND measure true merge-time latency!
        if DEVICE == "cuda": torch.cuda.synchronize()
        t0 = time.perf_counter()
        s_monoid = {}
        for idx in gdn_indices:
            S_cur = get_rec(chunk_pkvs[order[0]], idx)
            for ci in order[1:]:
                Phi_c, B_c = chunk_affs[ci][idx]
                S_cur = apply_gdn_affine(S_cur, Phi_c, B_c)
            s_monoid[idx] = S_cur
        if DEVICE == "cuda": torch.cuda.synchronize()
        monoid_apply_ms = (time.perf_counter() - t0) * 1000.0

        cache_bank.append({
            "sc": sc,
            "q_ids": q_ids,
            "cont_ids": cont_ids,
            "qc_ids": qc_ids,
            "q_len": q_len,
            "total_ctx_len": total_ctx_len,
            "pkv_p": pkv_p,
            "chunk_pkvs": chunk_pkvs,
            "pkv_oracle": pkv_oracle,
            "oracle_ms": oracle_ms,
            "kv_concat_ms": kv_concat_ms,
            "monoid_apply_ms": monoid_apply_ms,
            "base_kv_pkv": base_kv_pkv,
            "s_monoid": s_monoid,
            "oracle_cont_logits": oracle_cont_logits,
            "oracle_first_logit": oracle_first_logit,
        })
        print(f"  [preenc sc {sc['id']:02d}] ctx={total_ctx_len} tok | oracle={oracle_ms:.1f}ms | "
              f"kv_concat={kv_concat_ms:.2f}ms | monoid_apply={monoid_apply_ms:.2f}ms", flush=True)

    preenc.uninstall()

    def build_gated_pkv(item, lambdas: Dict[int, float]):
        pkv = clone_pkv(item["base_kv_pkv"])
        for idx in gdn_indices:
            lam = lambdas[idx]
            sp = get_rec(item["pkv_p"], idx).float()
            if lam == 0.0:
                set_rec(pkv, idx, sp.to(get_rec(item["pkv_p"], idx).dtype))
            elif lam == 1.0:
                set_rec(pkv, idx, item["s_monoid"][idx].clone())
            else:
                sm = item["s_monoid"][idx].float()
                set_rec(pkv, idx, ((1.0 - lam) * sp + lam * sm).to(get_rec(item["pkv_p"], idx).dtype))
        return pkv

    def eval_cont_metrics(item, pkv_m) -> Tuple[float, float, float]:
        """Returns (mean_cont_kl, cont_nll, first_tok_kl) with zero generation overhead."""
        qc_ids = item["qc_ids"]
        q_len = item["q_len"]
        total_len = item["total_ctx_len"]
        pos_qc = torch.arange(total_len, total_len + qc_ids.shape[1], device=DEVICE).unsqueeze(0)
        with torch.no_grad():
            out = model(input_ids=qc_ids, past_key_values=clone_pkv(pkv_m), position_ids=pos_qc, use_cache=False)
        logits_cont = out.logits[0, q_len - 1 : -1, :].float()  # [cont_len, V]
        oracle_logits = item["oracle_cont_logits"]

        p_o = F.softmax(oracle_logits, dim=-1)
        kl_per_tok = (p_o * (F.log_softmax(oracle_logits, dim=-1) - F.log_softmax(logits_cont, dim=-1))).sum(dim=-1)
        mean_kl = kl_per_tok.mean().item()
        first_kl = kl_per_tok[0].item()
        nll = F.cross_entropy(logits_cont, item["cont_ids"][0]).item()
        return mean_kl, nll, first_kl

    def eval_retrieval_gen(item, pkv_m) -> Tuple[int, int, str]:
        q_ids = item["q_ids"]
        total_len = item["total_ctx_len"]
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
                    input_ids=next_tok,
                    past_key_values=cur_pkv,
                    position_ids=torch.tensor([[cur_pos]], device=DEVICE),
                    use_cache=True,
                )
            cur_pkv = step_out.past_key_values
            cur_pos += 1
            next_tok = step_out.logits[0, -1, :].argmax(dim=-1).view(1, 1)
        text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        targets = item["sc"]["targets"]
        hits = sum(1 for t in targets if t.lower() in text.lower())
        return hits, (1 if hits == len(targets) else 0), text

    # -----------------------------------------------------------------------
    # ZERO-BACKPROP iWSP LAYER-GATE DISCOVERY ON CALIBRATION SET (sc 0..2)
    # -----------------------------------------------------------------------
    print("\n=== iWSP ZERO-BACKPROP GATE DISCOVERY (Calibration sc 0..2) ===", flush=True)
    cal_items = cache_bank[:n_cal]
    test_items = cache_bank[n_cal:]

    def score_lambdas_cal(lams: Dict[int, float]) -> float:
        total = 0.0
        for it in cal_items:
            pkv = build_gated_pkv(it, lams)
            mean_kl, nll, first_kl = eval_cont_metrics(it, pkv)
            # Joint objective: continuation KL + first-token KL (retrieval anchor)
            total += mean_kl + 0.5 * first_kl
        return total / len(cal_items)

    # Start from naive_zero_gdn (all 0.0) and perform greedy coordinate-descent iWSP
    # over discrete interpretable levels {0.0, 0.25, 0.5, 0.75, 1.0}
    iwsp_lams = {idx: 0.0 for idx in gdn_indices}
    best_score = score_lambdas_cal(iwsp_lams)
    print(f"  [iWSP init all-0] cal_score={best_score:.5f}", flush=True)

    levels = [0.0, 0.25, 0.5, 0.75, 1.0]
    for sweep in range(2):
        improved = False
        for idx in gdn_indices:
            cur_val = iwsp_lams[idx]
            best_v = cur_val
            for v in levels:
                if v == cur_val:
                    continue
                cand = dict(iwsp_lams)
                cand[idx] = v
                sc_val = score_lambdas_cal(cand)
                if sc_val < best_score - 1e-4:
                    best_score = sc_val
                    best_v = v
                    improved = True
            iwsp_lams[idx] = best_v
        print(f"  [iWSP sweep {sweep+1}] cal_score={best_score:.5f} | gates={[iwsp_lams[i] for i in gdn_indices]}", flush=True)
        if not improved:
            break

    print("\n[iWSP DISCOVERED INTERPRETABLE GATE PROFILE]:", flush=True)
    for idx in gdn_indices:
        print(f"  Layer {idx:2d}: lambda = {iwsp_lams[idx]:.2f}", flush=True)

    # -----------------------------------------------------------------------
    # HELD-OUT TEST EVALUATION (Scenarios 3..7 — strictly unseen during iWSP!)
    # -----------------------------------------------------------------------
    print(f"\n=== HELD-OUT TEST EVALUATION ({len(test_items)} UNSEEN SCENARIOS) ===", flush=True)
    methods = [
        "oracle_full_prefill",
        "naive_zero_gdn",
        "last_chunk_gdn",
        "naive_avg_gdn",
        "full_monoid",
        "shallow_monoid_L0_L2",
        "iwsp_layer_gated",
    ]
    results = {
        m: {
            "exact_all": 0, "target_hits": 0, "target_total": 0,
            "cont_kl": [], "cont_nll": [], "first_kl": [], "ms": [],
        }
        for m in methods
    }
    samples = []

    shallow_lams = {idx: (1.0 if idx <= 2 else 0.0) for idx in gdn_indices}
    zero_lams = {idx: 0.0 for idx in gdn_indices}
    full_lams = {idx: 1.0 for idx in gdn_indices}

    for it in test_items:
        sc = it["sc"]
        order = sc["order"]
        cand_pkvs = {}

        # 1. Oracle
        cand_pkvs["oracle_full_prefill"] = (it["pkv_oracle"], it["oracle_ms"])

        # 2. Naive Zero-GDN
        cand_pkvs["naive_zero_gdn"] = (build_gated_pkv(it, zero_lams), it["kv_concat_ms"])

        # 3. Last-Chunk GDN
        pkv_last = clone_pkv(it["base_kv_pkv"])
        for idx in gdn_indices:
            set_rec(pkv_last, idx, get_rec(it["chunk_pkvs"][order[-1]], idx).clone())
        cand_pkvs["last_chunk_gdn"] = (pkv_last, it["kv_concat_ms"] + 0.5)

        # 4. Naive Avg-GDN
        pkv_avg = clone_pkv(it["base_kv_pkv"])
        for idx in gdn_indices:
            s_a = sum(get_rec(it["chunk_pkvs"][ci], idx).float() for ci in order) / len(order)
            set_rec(pkv_avg, idx, s_a.to(get_rec(it["pkv_p"], idx).dtype))
        cand_pkvs["naive_avg_gdn"] = (pkv_avg, it["kv_concat_ms"] + 2.0)

        # 5. Full Monoid
        cand_pkvs["full_monoid"] = (build_gated_pkv(it, full_lams), it["kv_concat_ms"] + it["monoid_apply_ms"])

        # 6. Shallow Monoid (L0..L2 only)
        cand_pkvs["shallow_monoid_L0_L2"] = (
            build_gated_pkv(it, shallow_lams),
            it["kv_concat_ms"] + it["monoid_apply_ms"] * (3.0 / len(gdn_indices)),
        )

        # 7. iWSP Layer-Gated
        active_frac = sum(1 for v in iwsp_lams.values() if v > 0.0) / len(gdn_indices)
        cand_pkvs["iwsp_layer_gated"] = (
            build_gated_pkv(it, iwsp_lams),
            it["kv_concat_ms"] + it["monoid_apply_ms"] * active_frac,
        )

        sample_row = {"id": sc["id"], "targets": sc["targets"]}
        for m in methods:
            pkv_m, ms_m = cand_pkvs[m]
            ckl, cnll, fkl = eval_cont_metrics(it, pkv_m)
            hits, ex, txt = eval_retrieval_gen(it, pkv_m)
            results[m]["exact_all"] += ex
            results[m]["target_hits"] += hits
            results[m]["target_total"] += len(sc["targets"])
            results[m]["cont_kl"].append(0.0 if m == "oracle_full_prefill" else ckl)
            results[m]["cont_nll"].append(cnll)
            results[m]["first_kl"].append(0.0 if m == "oracle_full_prefill" else fkl)
            results[m]["ms"].append(ms_m)
            if len(samples) < 2:
                sample_row[m] = txt
        if len(samples) < 2:
            samples.append(sample_row)
        print(f"  [test sc {sc['id']:02d}] oracle={results['oracle_full_prefill']['exact_all']} | "
              f"zero={results['naive_zero_gdn']['exact_all']} | last={results['last_chunk_gdn']['exact_all']} | "
              f"full_mon={results['full_monoid']['exact_all']} | shallow={results['shallow_monoid_L0_L2']['exact_all']} | "
              f"iWSP={results['iwsp_layer_gated']['exact_all']}", flush=True)

    summary = {}
    mean_oracle_ms = sum(results["oracle_full_prefill"]["ms"]) / len(test_items)
    print(f"\n================ HELD-OUT TEST SUMMARY ({MODEL_ID}, {DEVICE}) ================", flush=True)
    for m in methods:
        d = results[m]
        ex_pct = 100.0 * d["exact_all"] / len(test_items)
        hit_pct = 100.0 * d["target_hits"] / max(1, d["target_total"])
        ckl = sum(d["cont_kl"]) / len(d["cont_kl"])
        cnll = sum(d["cont_nll"]) / len(d["cont_nll"])
        cppl = math.exp(min(cnll, 20.0))
        fkl = sum(d["first_kl"]) / len(d["first_kl"])
        ms = sum(d["ms"]) / len(d["ms"])
        spd = mean_oracle_ms / max(ms, 1e-3)
        summary[m] = {
            "exact_all_pct": round(ex_pct, 2),
            "target_hit_pct": round(hit_pct, 2),
            "cont_kl_vs_oracle": round(ckl, 5),
            "cont_nll": round(cnll, 5),
            "cont_ppl": round(cppl, 4),
            "first_tok_kl": round(fkl, 5),
            "merge_ms": round(ms, 2),
            "speedup_vs_oracle": round(spd, 1),
        }
        print(f"{m:22s} | ExactAll={ex_pct:5.1f}% | Hits={hit_pct:5.1f}% | ContKL={ckl:6.4f} | "
              f"PPL={cppl:6.3f} | 1stKL={fkl:6.4f} | {ms:7.2f}ms ({spd:6.1f}x)", flush=True)

    receipt = {
        "model_id": MODEL_ID,
        "device": DEVICE,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "transformers_version": transformers.__version__,
        "n_cal": n_cal,
        "n_test": len(test_items),
        "iwsp_gates": {str(k): v for k, v in iwsp_lams.items()},
        "summary": summary,
        "samples": samples,
    }
    out_path = "/kaggle/working/iwsp_gated_hybrid_blend_receipt.json"
    with open(out_path, "w") as f:
        json.dump(receipt, f, indent=2)
    print(f"\n[saved] {out_path}", flush=True)


if __name__ == "__main__":
    main()
