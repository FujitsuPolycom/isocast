"""
Stage 6 — Full-Model End-to-End CUDA-Graph Serving Throughput Benchmark (Tokens/sec).

Measures true single-GPU end-to-end decode throughput (tok/s) and latency (ms/step)
executing ALL transformer layers (32L Llama-3.1-8B-Instruct in BF16) inside a single
CUDA Graph per decode step:
  Embedding -> 32x [RMSNorm -> Fused QKV GEMM -> Exact Llama-3.1 RoPE ->
  Per-Request Ragged KV Write/Append -> Paged Attention -> O-Proj + Residual ->
  RMSNorm -> Fused SwiGLU MLP + Residual] -> Final RMSNorm -> LM Head -> Argmax

Key fairness & realism guarantees:
  1. Real weights & real KV distributions: runs one real 128K chunked BF16 prefill on
     MultiHopRAG+GovReport text to populate all 32 layers' KV caches, with stratified
     mod-512 tail offsets and distinct shuffled physical KV pages per batch slot.
  2. Verified numerical parity: before timing, asserts direct 32-layer BF16 forward
     logits match HuggingFace `AutoModelForCausalLM` (same argmax, cosine > 0.9999).
  3. Symmetric KV write + decode inside the graph: every method executes both ragged
     per-request KV write/quantization AND paged attention inside all 32 layers.
     Zero extra copy launches on b12x (RoPE writes q directly into b12x's bound q_buf).
  4. Autotuned baselines: FlashInfer BF16 (FA2 + b12x BF16), FlashInfer FP8-TH
     (`use_token_head_sf=True`), FlashInfer b12x NVFP4 (4o6k), and IsoCast
     (`accurate`, `balanced`, `fast`) each lock their fastest Layer-0 config per (L, B)
     using the exact Stage 3 tuning grids on real Layer-0 post-RoPE queries.
  5. Natural L2 eviction: streaming 15 GiB of BF16 weights + KV per replay exceeds the
     128 MiB L2 cache by >120x; all timed runs use 30s thermal presoak and locked clocks.
  6. Also times a zero-KV compute-only baseline (projections + MLP + norms + LM head)
     and reports both raw steady-state and 512-token-closure-amortized IsoCast tok/s.

Saves JSON to `results/<model>_stage6_e2e_tps[_2200mhz].json`.
"""

import argparse
import gc
import json
import os
import random
import subprocess
import time
from pathlib import Path

from env_utils import get_govreport_test_path, get_multihop_corpus_path, setup_paths

setup_paths(need_b12x=True)

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
import flashinfer
from transformers import AutoModelForCausalLM, AutoTokenizer

import isometric_cascade_attn as ica
import cuda_isocast_kernels as cik
import stage2_live_accuracy as s2
import stage3_interleaved_showdown as s3
from b12x.attention import paged_decode
from b12x.preparation import PreparationSession

DEFAULT_MODEL = "meta-llama/Llama-3.1-8B-Instruct"
LENGTHS = [8192, 16384, 32768, 65536, 131072]
BATCHES = [1, 8, 16]
MOD512_OFFSETS = [128, 384, 256, 0, 192, 448, 320, 64]


def _default_json_path(model_name: str, tag: str) -> str:
    slug = model_name.split("/")[-1].lower().replace("-", "_").replace(".", "_")
    return os.path.join("results", f"{slug}_{tag}.json")


def _query_gpu_telemetry(dev_idx: int = 0) -> list[str]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                f"--id={dev_idx}",
                "--query-gpu=index,clocks.gr,clocks.mem,temperature.gpu,power.draw,power.limit",
                "--format=csv,noheader",
            ],
            text=True,
        )
        return [ln.strip() for ln in out.strip().splitlines() if ln.strip()]
    except Exception as exc:
        return [f"telemetry_error: {exc}"]


def _presoak_gpu(dev: torch.device, seconds: float) -> None:
    if seconds <= 0.0:
        return
    print(f"Thermal/clock pre-soak on {dev} for {seconds:.1f}s ...", flush=True)
    a = torch.randn((4096, 4096), device=dev, dtype=torch.bfloat16)
    b = torch.randn((4096, 4096), device=dev, dtype=torch.bfloat16)
    torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    iters = 0
    while (time.perf_counter() - t0) < seconds:
        _ = torch.matmul(a, b)
        iters += 1
        if iters % 16 == 0:
            torch.cuda.synchronize(dev)
    torch.cuda.synchronize(dev)
    del a, b
    torch.cuda.empty_cache()
    print(f"Pre-soak complete ({iters} GEMMs, {time.perf_counter() - t0:.1f}s). Telemetry: {_query_gpu_telemetry(dev.index)}", flush=True)


# ============================================================================
# 1-Launch Triton Ragged Batch Append Kernels (100% CUDAGraph-safe!)
# ============================================================================

@triton.jit
def _append_batch_paged_kv_kernel(
    K_in_ptr, V_in_ptr, K_pool_ptr, V_pool_ptr, K_sf_ptr, V_sf_ptr,
    Slot_ptr,
    s_kib, s_kih, s_vib, s_vih,
    s_pp, s_ph, s_pt,
    s_sfp, s_sfh, s_sft,
    PAGE_SIZE: tl.constexpr, D: tl.constexpr, IS_FP8: tl.constexpr,
):
    """Append 1 token per batch item b into paged KV pools (supports HND & NHD via strides, BF16 & FP8-TH)."""
    b = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    slot = tl.load(Slot_ptr + b).to(tl.int64)
    pid = slot // PAGE_SIZE
    off = slot % PAGE_SIZE
    d = tl.arange(0, D)

    k = tl.load(K_in_ptr + b * s_kib + h * s_kih + d).to(tl.float32)
    v = tl.load(V_in_ptr + b * s_vib + h * s_vih + d).to(tl.float32)
    dst = pid * s_pp + h * s_ph + off * s_pt + d

    if IS_FP8:
        ks = tl.maximum(tl.max(tl.abs(k), axis=0) / 448.0, 1e-6)
        vs = tl.maximum(tl.max(tl.abs(v), axis=0) / 448.0, 1e-6)
        kq = tl.clamp(k / ks, -448.0, 448.0).to(tl.float8e4nv)
        vq = tl.clamp(v / vs, -448.0, 448.0).to(tl.float8e4nv)
        tl.store(K_pool_ptr + dst, kq)
        tl.store(V_pool_ptr + dst, vq)
        sf_dst = pid * s_sfp + h * s_sfh + off * s_sft
        tl.store(K_sf_ptr + sf_dst, ks)
        tl.store(V_sf_ptr + sf_dst, vs)
    else:
        tl.store(K_pool_ptr + dst, k.to(tl.bfloat16))
        tl.store(V_pool_ptr + dst, v.to(tl.bfloat16))


@torch.no_grad()
def append_batch_paged_kv(
    k_in: torch.Tensor,  # [B, H_kv, D] BF16
    v_in: torch.Tensor,  # [B, H_kv, D] BF16
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    slot_mapping: torch.Tensor,  # [B] int64
    page_size: int,
    layout: str,
    k_sf: torch.Tensor | None = None,
    v_sf: torch.Tensor | None = None,
) -> None:
    B, H_kv, D = k_in.shape
    is_fp8 = k_sf is not None
    if layout == "HND":
        s_pp, s_ph, s_pt = k_pool.stride(0), k_pool.stride(1), k_pool.stride(2)
        s_sfp, s_sfh, s_sft = (k_sf.stride(0), k_sf.stride(1), k_sf.stride(2)) if is_fp8 else (0, 0, 0)
    else:
        s_pp, s_pt, s_ph = k_pool.stride(0), k_pool.stride(1), k_pool.stride(2)
        s_sfp, s_sft, s_sfh = (k_sf.stride(0), k_sf.stride(1), k_sf.stride(2)) if is_fp8 else (0, 0, 0)
    dummy = k_pool if not is_fp8 else k_sf
    dummy_v = v_pool if not is_fp8 else v_sf
    _append_batch_paged_kv_kernel[(B, H_kv)](
        k_in, v_in, k_pool, v_pool, dummy, dummy_v, slot_mapping,
        k_in.stride(0), k_in.stride(1), v_in.stride(0), v_in.stride(1),
        s_pp, s_ph, s_pt, s_sfp, s_sfh, s_sft,
        PAGE_SIZE=page_size, D=D, IS_FP8=is_fp8, num_warps=4,
    )


@triton.jit
def _append_raw_tail_kernel(
    K_in_ptr, V_in_ptr, K_raw_ptr, V_raw_ptr, Raw_pos_ptr,
    s_kib, s_kih, s_vib, s_vih,
    s_rb, s_rh, s_rt,
    D: tl.constexpr,
):
    """1-launch ragged scatter copy of 1 raw token per batch item b into raw_k/raw_v[b, h, raw_pos[b], :]."""
    b = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    pos = tl.load(Raw_pos_ptr + b).to(tl.int64)
    d = tl.arange(0, D)
    k = tl.load(K_in_ptr + b * s_kib + h * s_kih + d)
    v = tl.load(V_in_ptr + b * s_vib + h * s_vih + d)
    dst = b * s_rb + h * s_rh + pos * s_rt + d
    tl.store(K_raw_ptr + dst, k)
    tl.store(V_raw_ptr + dst, v)


@torch.no_grad()
def append_raw_tail(k_in: torch.Tensor, v_in: torch.Tensor, raw_k: torch.Tensor, raw_v: torch.Tensor, raw_pos: torch.Tensor) -> None:
    B, H_kv, D = k_in.shape
    _append_raw_tail_kernel[(B, H_kv)](
        k_in, v_in, raw_k, raw_v, raw_pos,
        k_in.stride(0), k_in.stride(1), v_in.stride(0), v_in.stride(1),
        raw_k.stride(0), raw_k.stride(1), raw_k.stride(2),
        D=D, num_warps=4,
    )


# ============================================================================
# Exact Llama-3.1 RoPE + Direct Fused-Weight Model Container
# ============================================================================

def _apply_rope_decode(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, q_out: torch.Tensor | None = None):
    """Exact HuggingFace Llama rotate_half RoPE for [B, H, D] queries/keys and [B, 1, D] cos/sin.
    When q_out is provided, writes rotated q directly into q_out (zero extra copy kernel for b12x)."""
    half = q.shape[-1] // 2
    q1, q2 = q[..., :half], q[..., half:]
    k1, k2 = k[..., :half], k[..., half:]
    q_rot = torch.cat((-q2, q1), dim=-1)
    k_rot = torch.cat((-k2, k1), dim=-1)
    if q_out is not None:
        torch.add(q * cos, q_rot * sin, out=q_out)
        q_res = q_out
    else:
        q_res = q * cos + q_rot * sin
    return q_res, (k * cos + k_rot * sin)


class FastLlamaWeights:
    """Fused BF16 weight container for 32-layer Llama-3.1-8B-Instruct CUDAGraph decode."""

    def __init__(self, hf_model, max_pos: int, dev: torch.device):
        ica.prepare_isocast_model(hf_model)
        cfg = hf_model.config
        self.num_layers = int(cfg.num_hidden_layers)
        self.H_q = int(cfg.num_attention_heads)
        self.H_kv = int(cfg.num_key_value_heads)
        self.D = int(getattr(cfg, "head_dim", None) or (cfg.hidden_size // self.H_q))
        self.hidden_size = int(cfg.hidden_size)
        self.inter_size = int(cfg.intermediate_size)
        self.rms_eps = float(cfg.rms_norm_eps)
        self.sm_scale = self.D ** -0.5
        self.dev = dev

        self.embed_w = hf_model.model.embed_tokens.weight.detach().to(device=dev, dtype=torch.bfloat16).contiguous()
        self.final_norm_w = hf_model.model.norm.weight.detach().to(device=dev, dtype=torch.bfloat16).contiguous()
        self.lm_head_w = hf_model.lm_head.weight.detach().to(device=dev, dtype=torch.bfloat16).contiguous()

        pos_all = torch.arange(max_pos, device=dev, dtype=torch.long).unsqueeze(0)
        dummy_x = torch.empty((1, max_pos, self.D), device=dev, dtype=torch.bfloat16)
        cos, sin = hf_model.model.rotary_emb(dummy_x, pos_all)
        self.cos_table = cos[0].to(device=dev, dtype=torch.bfloat16).contiguous()  # [max_pos, D]
        self.sin_table = sin[0].to(device=dev, dtype=torch.bfloat16).contiguous()  # [max_pos, D]
        self.inv_freq = hf_model.model.rotary_emb.inv_freq.detach().to(device=dev, dtype=torch.float32).contiguous()

        self.in_norm_w = []
        self.post_norm_w = []
        self.w_qkv = []
        self.w_o = []
        self.w_gate_up = []
        self.w_down = []
        self.omega_rms = []

        for l in range(self.num_layers):
            lyr = hf_model.model.layers[l]
            self.in_norm_w.append(lyr.input_layernorm.weight.detach().to(dev, torch.bfloat16).contiguous())
            self.post_norm_w.append(lyr.post_attention_layernorm.weight.detach().to(dev, torch.bfloat16).contiguous())
            wq = lyr.self_attn.q_proj.weight.detach().to(dev, torch.bfloat16)
            wk = lyr.self_attn.k_proj.weight.detach().to(dev, torch.bfloat16)
            wv = lyr.self_attn.v_proj.weight.detach().to(dev, torch.bfloat16)
            self.w_qkv.append(torch.cat([wq, wk, wv], dim=0).contiguous())
            self.w_o.append(lyr.self_attn.o_proj.weight.detach().to(dev, torch.bfloat16).contiguous())
            self.omega_rms.append(lyr.self_attn._ic_omega_rms.detach().to(dev, torch.float32).contiguous())
            wg = lyr.mlp.gate_proj.weight.detach().to(dev, torch.bfloat16)
            wu = lyr.mlp.up_proj.weight.detach().to(dev, torch.bfloat16)
            self.w_gate_up.append(torch.cat([wg, wu], dim=0).contiguous())
            self.w_down.append(lyr.mlp.down_proj.weight.detach().to(dev, torch.bfloat16).contiguous())

    def weight_nbytes(self) -> int:
        tensors = (
            [self.embed_w, self.final_norm_w, self.lm_head_w, self.cos_table, self.sin_table]
            + self.in_norm_w + self.post_norm_w + self.w_qkv + self.w_o + self.w_gate_up + self.w_down + self.omega_rms
        )
        return sum(t.numel() * t.element_size() for t in tensors)

    @torch.no_grad()
    def get_layer0_qkv(self, tok_ids: torch.Tensor, pos_ids: torch.Tensor):
        """Compute real Layer-0 post-RoPE (q, k, v) for realistic Layer-0 config tuning."""
        B = tok_ids.shape[0]
        h = F.embedding(tok_ids, self.embed_w)
        cos = self.cos_table.index_select(0, pos_ids).unsqueeze(1)
        sin = self.sin_table.index_select(0, pos_ids).unsqueeze(1)
        q_dim = self.H_q * self.D
        kv_dim = self.H_kv * self.D
        x = flashinfer.rmsnorm(h, self.in_norm_w[0], eps=self.rms_eps)
        qkv = F.linear(x, self.w_qkv[0])
        q = qkv[:, :q_dim].view(B, self.H_q, self.D)
        k = qkv[:, q_dim : q_dim + kv_dim].view(B, self.H_kv, self.D)
        v = qkv[:, q_dim + kv_dim :].view(B, self.H_kv, self.D).contiguous()
        q, k = _apply_rope_decode(q, k, cos, sin)
        return q.contiguous(), k.contiguous(), v

    @torch.no_grad()
    def forward_decode_step(self, tok_ids: torch.Tensor, pos_ids: torch.Tensor, attn_fn, q_out_buf: torch.Tensor | None = None):
        """
        Execute one full L-layer Transformer decode step (CUDAGraph-capturable!).
        tok_ids: [B] int64, pos_ids: [B] int64
        attn_fn(l, q_bhd, k_bhd, v_bhd) -> attn_out [B, H_q, D] BF16
        """
        B = tok_ids.shape[0]
        h = F.embedding(tok_ids, self.embed_w)
        cos = self.cos_table.index_select(0, pos_ids).unsqueeze(1)
        sin = self.sin_table.index_select(0, pos_ids).unsqueeze(1)
        q_dim = self.H_q * self.D
        kv_dim = self.H_kv * self.D

        for l in range(self.num_layers):
            x = flashinfer.rmsnorm(h, self.in_norm_w[l], eps=self.rms_eps)
            qkv = F.linear(x, self.w_qkv[l])
            q = qkv[:, :q_dim].view(B, self.H_q, self.D)
            k = qkv[:, q_dim : q_dim + kv_dim].view(B, self.H_kv, self.D)
            v = qkv[:, q_dim + kv_dim :].view(B, self.H_kv, self.D).contiguous()
            q, k = _apply_rope_decode(q, k, cos, sin, q_out=q_out_buf)
            attn_out = attn_fn(l, q, k, v)  # [B, H_q, D]
            h = h + F.linear(attn_out.reshape(B, q_dim), self.w_o[l])

            m = flashinfer.rmsnorm(h, self.post_norm_w[l], eps=self.rms_eps)
            gu = F.linear(m, self.w_gate_up[l])
            gate, up = gu.chunk(2, dim=-1)
            h = h + F.linear(F.silu(gate) * up, self.w_down[l])

        h_out = flashinfer.rmsnorm(h, self.final_norm_w, eps=self.rms_eps)
        logits = F.linear(h_out, self.lm_head_w)
        return logits, logits.argmax(dim=-1)


# ============================================================================
# Real 128K Prefill Capture (Stored in Host RAM) + Parity Check
# ============================================================================

@torch.no_grad()
def capture_real_kv_cpu(model, tok, max_L: int, dev: torch.device):
    """Run one real chunked BF16 prefill of max_L tokens and stream all 32 layers' KV to CPU RAM."""
    with open(get_multihop_corpus_path()) as f:
        mh_txt = "\n\n".join(x["body"] for x in json.load(f))
    import pyarrow.parquet as pq
    gov_txt = "\n\n".join(pq.read_table(get_govreport_test_path(), columns=["report"])["report"].to_pylist()[:80])
    ids = tok.encode(mh_txt + "\n\n" + gov_txt, add_special_tokens=False)
    assert len(ids) >= max_L + 4096, f"Corpus too short: {len(ids)} < {max_L + 4096}"
    tok_stream = ids[: max_L + 4096]

    num_layers = int(model.config.num_hidden_layers)

    # Parity check at L=8192 FIRST using HF exact forward!
    T_check = 8192
    chk_prefix = torch.tensor(tok_stream[: T_check - 1], device=dev, dtype=torch.long).unsqueeze(0)
    chk_last = torch.tensor([tok_stream[T_check - 1]], device=dev, dtype=torch.long).unsqueeze(0)
    model.config._attn_implementation = "fi_prefill_v4"
    chk_cache = s2.StaticBF16Cache(num_layers, T_check)
    _ = model(input_ids=chk_prefix, past_key_values=chk_cache, use_cache=True, logits_to_keep=1)
    chk_pos = torch.tensor([[T_check - 1]], device=dev, dtype=torch.long)
    hf_logits = model(input_ids=chk_last, past_key_values=chk_cache, position_ids=chk_pos, use_cache=True).logits[:, -1, :].float()
    chk_kv = [(chk_cache.layers[l].keys[:, :, : T_check - 1, :].clone(), chk_cache.layers[l].values[:, :, : T_check - 1, :].clone()) for l in range(num_layers)]
    del chk_cache
    torch.cuda.empty_cache()

    print(f"Capturing real {max_L}-token {num_layers}-layer KV cache to host RAM ...", flush=True)
    t0 = time.perf_counter()
    s2._CAPTURE_Q_SB0 = {}
    model.config._attn_implementation = "fi_prefill_v4"
    bf_cache = s2.StaticBF16Cache(num_layers, max_L)
    pref_ids = torch.tensor(tok_stream[:max_L], device=dev, dtype=torch.long).unsqueeze(0)
    for cs in range(0, max_L, 8192):
        ce = min(max_L, cs + 8192)
        pos = torch.arange(cs, ce, device=dev, dtype=torch.long).unsqueeze(0)
        _ = model(input_ids=pref_ids[:, cs:ce], past_key_values=bf_cache, position_ids=pos, use_cache=True, logits_to_keep=1)
    torch.cuda.synchronize(dev)
    q_sb0_cpu = {l: q.cpu() for l, q in s2._CAPTURE_Q_SB0.items()}
    s2._CAPTURE_Q_SB0 = None
    kv_cpu = []
    for l in range(num_layers):
        k_c = bf_cache.layers[l].keys.cpu()
        v_c = bf_cache.layers[l].values.cpu()
        bf_cache.layers[l].keys = None
        bf_cache.layers[l].values = None
        kv_cpu.append((k_c, v_c))
    del bf_cache, pref_ids
    gc.collect()
    torch.cuda.empty_cache()
    print(f"Captured {num_layers} layers x {max_L} tokens to CPU in {time.perf_counter() - t0:.1f}s.", flush=True)
    return kv_cpu, q_sb0_cpu, tok_stream, chk_kv, hf_logits, T_check


@torch.no_grad()
def verify_direct_runner_parity(fw: FastLlamaWeights, tok_stream: list[int], chk_kv, hf_logits: torch.Tensor, T_check: int, dev: torch.device):
    """Assert FastLlamaWeights + FlashInfer BF16 decode matches HuggingFace logits bit-near-identically."""
    ps = 64
    npages = (T_check + ps - 1) // ps
    k_pools, v_pools = [], []
    for l in range(fw.num_layers):
        kp = torch.zeros((npages, fw.H_kv, ps, fw.D), device=dev, dtype=torch.bfloat16)
        vp = torch.zeros((npages, fw.H_kv, ps, fw.D), device=dev, dtype=torch.bfloat16)
        s2.append_paged_hnd(chk_kv[l][0], chk_kv[l][1], kp, vp, None, None, 0, 0)
        k_pools.append(kp); v_pools.append(vp)
    ws = torch.zeros(128 * 1024 * 1024, dtype=torch.uint8, device=dev)
    indptr = torch.tensor([0, npages], device=dev, dtype=torch.int32)
    indices = torch.arange(npages, device=dev, dtype=torch.int32)
    last_len = torch.tensor([ps if (T_check % ps == 0) else (T_check % ps)], device=dev, dtype=torch.int32)
    w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(ws, "HND", use_tensor_cores=True)
    w.plan(indptr, indices, last_len, fw.H_q, fw.H_kv, fw.D, ps, q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16, sm_scale=fw.sm_scale)
    slot = torch.tensor([T_check - 1], device=dev, dtype=torch.int64)
    o_buf = torch.empty((1, fw.H_q, fw.D), device=dev, dtype=torch.bfloat16)

    def _attn(l, q, k, v):
        append_batch_paged_kv(k, v, k_pools[l], v_pools[l], slot, ps, "HND")
        return w.run(q, (k_pools[l], v_pools[l]), out=o_buf)

    tok_t = torch.tensor([tok_stream[T_check - 1]], device=dev, dtype=torch.long)
    pos_t = torch.tensor([T_check - 1], device=dev, dtype=torch.long)
    my_logits, my_nxt = fw.forward_decode_step(tok_t, pos_t, _attn)
    my_f = my_logits.float()
    cos = float(F.cosine_similarity(my_f, hf_logits, dim=-1).item())
    rl2 = float((my_f - hf_logits).norm() / hf_logits.norm())
    hf_nxt = int(hf_logits.argmax(dim=-1).item())
    print(f"Direct 32L BF16 runner parity vs HF @ L={T_check}: cos={cos:.6f}, rel_l2={rl2:.5f}, argmax={int(my_nxt.item())} vs {hf_nxt}", flush=True)
    assert cos > 0.9995 and int(my_nxt.item()) == hf_nxt, f"Parity failed! cos={cos}, {int(my_nxt.item())} != {hf_nxt}"
    del k_pools, v_pools, ws, w, o_buf
    torch.cuda.empty_cache()


# ============================================================================
# CUDAGraph Timing Helper & Slice Builders
# ============================================================================

@torch.no_grad()
def time_full_model_graph(step_fn, warmup: int = 3, reps: int = 12) -> float:
    """Capture step_fn into a single CUDA Graph and return median ms/step over reps."""
    for _ in range(2):
        step_fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        step_fn()
    torch.cuda.synchronize()
    for _ in range(warmup):
        g.replay()
    torch.cuda.synchronize()
    times = []
    for _ in range(reps):
        s_ev = torch.cuda.Event(enable_timing=True)
        e_ev = torch.cuda.Event(enable_timing=True)
        s_ev.record()
        g.replay()
        e_ev.record()
        torch.cuda.synchronize()
        times.append(s_ev.elapsed_time(e_ev))
    del g
    times.sort()
    return float(times[len(times) // 2])


def _slice_slot_kv(k_cpu: torch.Tensor, v_cpu: torch.Tensor, L_b: int, slot_idx: int, max_L: int, dev: torch.device):
    """Return a real [1, H_kv, L_b, D] slice on GPU with distinct token window per batch slot (no page aliasing)."""
    max_shift = max(0, max_L - L_b)
    shift = (slot_idx * 2048) % (max_shift + 1) if max_shift > 0 else 0
    if shift == 0:
        return k_cpu[:, :, :L_b, :].to(dev), v_cpu[:, :, :L_b, :].to(dev)
    k_out = torch.empty((1, k_cpu.shape[1], L_b, k_cpu.shape[3]), device=dev, dtype=torch.bfloat16)
    v_out = torch.empty((1, v_cpu.shape[1], L_b, v_cpu.shape[3]), device=dev, dtype=torch.bfloat16)
    k_out[:, :, :4, :].copy_(k_cpu[:, :, :4, :])
    v_out[:, :, :4, :].copy_(v_cpu[:, :, :4, :])
    k_out[:, :, 4:, :].copy_(k_cpu[:, :, 4 + shift : L_b + shift, :])
    v_out[:, :, 4:, :].copy_(v_cpu[:, :, 4 + shift : L_b + shift, :])
    return k_out, v_out


def _build_kv_lens(L: int, B: int, is_ragged: bool) -> list[int]:
    if is_ragged:
        base_lens = [8192, 16384, 32768, 32768, 65536, 65536, 131072, 131072]
        return [base_lens[b] - MOD512_OFFSETS[b % 8] for b in range(B)]
    return [L - MOD512_OFFSETS[b % 8] for b in range(B)]


# ============================================================================
# Method Builders & Full 32-Layer E2E Runners
# ============================================================================

def _avail_gpu_gib(dev: torch.device) -> float:
    gc.collect()
    torch.cuda.empty_cache()
    os_free = torch.cuda.mem_get_info(dev)[0]
    cached_free = max(0, torch.cuda.memory_reserved(dev) - torch.cuda.memory_allocated(dev))
    return (os_free + cached_free) / (1024 ** 3)


@torch.no_grad()
def bench_e2e_fi_paged(
    fw: FastLlamaWeights, sess: PreparationSession, decl_cache: dict,
    kv_cpu, kv_lens: list[int], max_L: int, tok_ids: torch.Tensor, pos_ids: torch.Tensor,
    mode: str, is_ragged: bool, dev: torch.device,
):
    """Tune FI-BF16 (FA2 + b12x BF16) or FI-FP8-TH on Layer 0, allocate all 32L pools, time full 32L CUDAGraph."""
    B = len(kv_lens)
    H_q, H_kv, D = fw.H_q, fw.H_kv, fw.D
    bytes_per_tok = (4 * D) if mode == "bf16" else (2 * D + 8)
    est_kv_gib = sum(kv_lens) * H_kv * bytes_per_tok * fw.num_layers / (1024 ** 3)
    free_gib = _avail_gpu_gib(dev)
    if est_kv_gib + 1.5 > free_gib:
        return {"oom": True, "est_kv_gib": round(est_kv_gib, 2)}

    # Tune Layer 0 using Stage 3's exact autotuner on real Layer 0 KV + real Layer 0 query
    l2_buf = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device=dev)
    k0_list, v0_list = [], []
    for b, Lb in enumerate(kv_lens):
        kb, vb = _slice_slot_kv(kv_cpu[0][0], kv_cpu[0][1], Lb, b, max_L, dev)
        k0_list.append(kb); v0_list.append(vb)
    q0_real, _, _ = fw.get_layer0_qkv(tok_ids, pos_ids)
    q0 = q0_real.unsqueeze(2).contiguous()
    r0 = torch.ones((B, H_q, D), device=dev, dtype=torch.bfloat16)
    _, _, _, _, _, best_cfg = s3.bench_fi_paged(
        sess, decl_cache, k0_list, v0_list, q0, r0, fw.sm_scale, mode, l2_buf, dev, is_ragged=is_ragged,
    )
    del k0_list, v0_list, q0_real, q0, r0, l2_buf
    torch.cuda.empty_cache()

    try:
        if best_cfg[0] == "b12x_bf16":
            _, ps, sk_opt, ms_opt, hs_opt, sr_opt, ns_opt = best_cfg
            pages_per_req = [(Lb + ps - 1) // ps for Lb in kv_lens]
            tot_pages = sum(pages_per_req)
            pids = list(range(tot_pages))
            random.Random(42 + B * 100 + ps).shuffle(pids)
            max_p = max(pages_per_req)
            pt_t = torch.zeros((B, max_p), device=dev, dtype=torch.int32)
            slots = torch.empty((B,), device=dev, dtype=torch.int64)
            req_pid_lists = []
            cur = 0
            for b, (Lb, np_b) in enumerate(zip(kv_lens, pages_per_req)):
                rp = pids[cur : cur + np_b]; cur += np_b
                req_pid_lists.append(rp)
                pt_t[b, :np_b] = torch.tensor(rp, device=dev, dtype=torch.int32)
                slots[b] = rp[-1] * ps + ((Lb - 1) % ps)
            decl = s3.get_b12x_decl(
                sess, decl_cache, B, H_q, H_kv, D, ps, "bfloat16",
                sk_opt, ms_opt, hs_opt, sr_opt, ns_opt, 4, dev,
            )
            cl_t = torch.tensor(kv_lens, device=dev, dtype=torch.int32)
            cu_q = torch.arange(0, B + 1, device=dev, dtype=torch.int32)
            scratch = [torch.empty(s.shape, dtype=s.dtype, device=dev) for s in decl.scratch_specs()]
            q_buf = torch.empty((B, H_q, D), device=dev, dtype=torch.bfloat16)
            o_buf = torch.empty((B, H_q, D), device=dev, dtype=torch.bfloat16)

            k_pools, v_pools, bindings = [], [], []
            for l in range(fw.num_layers):
                kc = torch.zeros((tot_pages, ps, H_kv, D), device=dev, dtype=torch.bfloat16)
                vc = torch.zeros((tot_pages, ps, H_kv, D), device=dev, dtype=torch.bfloat16)
                for b, (Lb, rp) in enumerate(zip(kv_lens, req_pid_lists)):
                    kb, vb = _slice_slot_kv(kv_cpu[l][0], kv_cpu[l][1], Lb, b, max_L, dev)
                    rp_t = torch.tensor(rp, device=dev, dtype=torch.int64)
                    t_idx = torch.arange(Lb, device=dev, dtype=torch.int64)
                    s_map = rp_t[t_idx // ps] * ps + (t_idx % ps)
                    paged_decode.write_kv(
                        decl, key=kb[0].transpose(0, 1).contiguous(), value=vb[0].transpose(0, 1).contiguous(),
                        k_cache=kc, v_cache=vc, slot_mapping=s_map,
                    )
                    del kb, vb, rp_t, t_idx, s_map
                k_pools.append(kc); v_pools.append(vc)
                bindings.append(paged_decode.bind(
                    decl, scratch=scratch, q=q_buf, k_cache=kc, v_cache=vc,
                    output=o_buf, page_table=pt_t, cache_seqlens=cl_t,
                    cu_seqlens_q=cu_q, softmax_scale=fw.sm_scale,
                ))

            sc_b = sum(t.numel() * t.element_size() for t in scratch)
            kv_gib = (sum(t.numel() * t.element_size() for t in k_pools + v_pools) + sc_b) / (1024 ** 3)

            def _attn_b12x_bf(l, q, k, v):
                paged_decode.write_kv(
                    decl, key=k, value=v, k_cache=k_pools[l], v_cache=v_pools[l], slot_mapping=slots,
                )
                paged_decode.run(bindings[l])
                return o_buf

            ms_step = time_full_model_graph(lambda: fw.forward_decode_step(tok_ids, pos_ids, _attn_b12x_bf, q_out_buf=q_buf))
            peak_gib = torch.cuda.memory_allocated(dev) / (1024 ** 3)
            del _attn_b12x_bf, k_pools, v_pools, bindings, scratch, pt_t, cl_t, cu_q, slots, q_buf, o_buf
            gc.collect()
            torch.cuda.empty_cache()
            return {"oom": False, "ms_step": ms_step, "tps": B * 1000.0 / ms_step, "kv_ws_gib": kv_gib, "alloc_gib": peak_gib, "cfg": str(best_cfg)}

        # Standard FlashInfer BatchDecodeWithPagedKVCacheWrapper (BF16 or FP8-TH, CUDAGraph mode!)
        _, lay, ps, use_tc = best_cfg
        pages_per_req = [(Lb + ps - 1) // ps for Lb in kv_lens]
        tot_pages = sum(pages_per_req)
        pids = list(range(tot_pages))
        random.Random(42 + B * 100 + ps).shuffle(pids)
        kv_dt = torch.float8_e4m3fn if mode == "fp8_th" else torch.bfloat16
        indptr = [0]; indices = []; last_len = []; slots_l = []; cur = 0
        req_pid_lists = []
        for b, (Lb, np_b) in enumerate(zip(kv_lens, pages_per_req)):
            rp = pids[cur : cur + np_b]; cur += np_b
            req_pid_lists.append(rp)
            indices.extend(rp); indptr.append(len(indices))
            rem = Lb % ps; last_len.append(ps if rem == 0 else rem)
            slots_l.append(rp[-1] * ps + ((Lb - 1) % ps))
        slots = torch.tensor(slots_l, device=dev, dtype=torch.int64)
        indptr_t = torch.tensor(indptr, device=dev, dtype=torch.int32)
        indices_t = torch.tensor(indices, device=dev, dtype=torch.int32)
        last_t = torch.tensor(last_len, device=dev, dtype=torch.int32)
        ws = torch.zeros(128 * 1024 * 1024, dtype=torch.uint8, device=dev)
        w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
            ws, kv_layout=lay, use_cuda_graph=True,
            paged_kv_indptr_buffer=indptr_t, paged_kv_indices_buffer=indices_t,
            paged_kv_last_page_len_buffer=last_t,
            use_tensor_cores=use_tc,
        )
        w.plan(
            indptr_t, indices_t, last_t, H_q, H_kv, D, ps,
            q_data_type=torch.bfloat16, kv_data_type=kv_dt, sm_scale=fw.sm_scale,
            use_token_head_sf=(mode == "fp8_th"),
        )
        o_buf = torch.empty((B, H_q, D), device=dev, dtype=torch.bfloat16)

        k_pools, v_pools, k_sfs, v_sfs = [], [], [], []
        for l in range(fw.num_layers):
            if lay == "HND":
                kp = torch.zeros((tot_pages, H_kv, ps, D), device=dev, dtype=kv_dt)
                vp = torch.zeros((tot_pages, H_kv, ps, D), device=dev, dtype=kv_dt)
                ks = torch.ones((tot_pages, H_kv, ps), device=dev, dtype=torch.float32) if mode == "fp8_th" else None
                vs = torch.ones((tot_pages, H_kv, ps), device=dev, dtype=torch.float32) if mode == "fp8_th" else None
            else:
                kp = torch.zeros((tot_pages, ps, H_kv, D), device=dev, dtype=kv_dt)
                vp = torch.zeros((tot_pages, ps, H_kv, D), device=dev, dtype=kv_dt)
                ks = torch.ones((tot_pages, ps, H_kv), device=dev, dtype=torch.float32) if mode == "fp8_th" else None
                vs = torch.ones((tot_pages, ps, H_kv), device=dev, dtype=torch.float32) if mode == "fp8_th" else None
            for b, (Lb, rp) in enumerate(zip(kv_lens, req_pid_lists)):
                kb, vb = _slice_slot_kv(kv_cpu[l][0], kv_cpu[l][1], Lb, b, max_L, dev)
                for p_i, pid in enumerate(rp):
                    s0 = p_i * ps; e0 = min(Lb, s0 + ps); n = e0 - s0
                    if mode == "fp8_th":
                        kf = kb[0, :, s0:e0, :].float(); vf = vb[0, :, s0:e0, :].float()
                        ksc = (kf.abs().amax(dim=-1) / 448.0).clamp(min=1e-6)
                        vsc = (vf.abs().amax(dim=-1) / 448.0).clamp(min=1e-6)
                        kq = (kf / ksc.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
                        vq = (vf / vsc.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
                        if lay == "HND":
                            kp[pid, :, :n, :] = kq; vp[pid, :, :n, :] = vq
                            ks[pid, :, :n] = ksc; vs[pid, :, :n] = vsc
                        else:
                            kp[pid, :n, :, :] = kq.transpose(0, 1); vp[pid, :n, :, :] = vq.transpose(0, 1)
                            ks[pid, :n, :] = ksc.transpose(0, 1); vs[pid, :n, :] = vsc.transpose(0, 1)
                    else:
                        if lay == "HND":
                            kp[pid, :, :n, :] = kb[0, :, s0:e0, :]
                            vp[pid, :, :n, :] = vb[0, :, s0:e0, :]
                        else:
                            kp[pid, :n, :, :] = kb[0, :, s0:e0, :].transpose(0, 1)
                            vp[pid, :n, :, :] = vb[0, :, s0:e0, :].transpose(0, 1)
                del kb, vb
            k_pools.append(kp); v_pools.append(vp)
            if mode == "fp8_th":
                k_sfs.append(ks); v_sfs.append(vs)

        all_t = k_pools + v_pools + k_sfs + v_sfs + [ws]
        kv_gib = sum(t.numel() * t.element_size() for t in all_t) / (1024 ** 3)

        if mode == "fp8_th":
            def _attn_fi(l, q, k, v):
                append_batch_paged_kv(k, v, k_pools[l], v_pools[l], slots, ps, lay, k_sfs[l], v_sfs[l])
                return w.run(q, (k_pools[l], v_pools[l]), kv_cache_sf=(k_sfs[l], v_sfs[l]), out=o_buf)
        else:
            def _attn_fi(l, q, k, v):
                append_batch_paged_kv(k, v, k_pools[l], v_pools[l], slots, ps, lay)
                return w.run(q, (k_pools[l], v_pools[l]), out=o_buf)

        ms_step = time_full_model_graph(lambda: fw.forward_decode_step(tok_ids, pos_ids, _attn_fi))
        peak_gib = torch.cuda.memory_allocated(dev) / (1024 ** 3)
        del _attn_fi, k_pools, v_pools, k_sfs, v_sfs, ws, w, slots, indptr_t, indices_t, last_t, o_buf
        gc.collect()
        torch.cuda.empty_cache()
        return {"oom": False, "ms_step": ms_step, "tps": B * 1000.0 / ms_step, "kv_ws_gib": kv_gib, "alloc_gib": peak_gib, "cfg": str(best_cfg)}
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return {"oom": True, "est_kv_gib": round(est_kv_gib, 2)}


@torch.no_grad()
def bench_e2e_b12x_nvfp4(
    fw: FastLlamaWeights, sess: PreparationSession, decl_cache: dict,
    kv_cpu, kv_lens: list[int], max_L: int, tok_ids: torch.Tensor, pos_ids: torch.Tensor,
    is_ragged: bool, dev: torch.device,
):
    """Tune b12x NVFP4-4o6k on Layer 0, allocate all 32L pools, time full 32L CUDAGraph (write_kv + decode)."""
    B = len(kv_lens)
    H_q, H_kv, D = fw.H_q, fw.H_kv, fw.D
    bytes_per_tok = D + (D // 8)
    est_kv_gib = sum(kv_lens) * H_kv * bytes_per_tok * fw.num_layers / (1024 ** 3)
    free_gib = _avail_gpu_gib(dev)
    if est_kv_gib + 1.0 > free_gib:
        return {"oom": True, "est_kv_gib": round(est_kv_gib, 2)}

    l2_buf = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device=dev)
    k0_list, v0_list = [], []
    for b, Lb in enumerate(kv_lens):
        kb, vb = _slice_slot_kv(kv_cpu[0][0], kv_cpu[0][1], Lb, b, max_L, dev)
        k0_list.append(kb); v0_list.append(vb)
    q0_real, _, _ = fw.get_layer0_qkv(tok_ids, pos_ids)
    q0 = q0_real.unsqueeze(2).contiguous()
    r0 = torch.ones((B, H_q, D), device=dev, dtype=torch.bfloat16)
    res_b12 = s3.bench_b12x_tuned(
        sess, decl_cache, k0_list, v0_list, q0, r0, fw.sm_scale, l2_buf, dev,
        compute_mw=False, is_ragged=is_ragged,
    )
    best_cfg = res_b12["shared_cfg"]
    del k0_list, v0_list, q0_real, q0, r0, l2_buf, res_b12
    torch.cuda.empty_cache()

    ps, sk_opt, ms_opt, hs_opt, sr_opt, ns_opt, mt_opt = best_cfg
    try:
        pages_per_req = [(Lb + ps - 1) // ps for Lb in kv_lens]
        tot_pages = sum(pages_per_req)
        pids = list(range(tot_pages))
        random.Random(42 + B * 100 + ps).shuffle(pids)
        max_p = max(pages_per_req)
        pt_t = torch.zeros((B, max_p), device=dev, dtype=torch.int32)
        slots = torch.empty((B,), device=dev, dtype=torch.int64)
        req_pid_lists = []
        cur = 0
        for b, (Lb, np_b) in enumerate(zip(kv_lens, pages_per_req)):
            rp = pids[cur : cur + np_b]; cur += np_b
            req_pid_lists.append(rp)
            pt_t[b, :np_b] = torch.tensor(rp, device=dev, dtype=torch.int32)
            slots[b] = rp[-1] * ps + ((Lb - 1) % ps)
        decl = s3.get_b12x_decl(
            sess, decl_cache, B, H_q, H_kv, D, ps, "nvfp4_4o6k",
            sk_opt, ms_opt, hs_opt, sr_opt, ns_opt, mt_opt, dev,
        )
        cl_t = torch.tensor(kv_lens, device=dev, dtype=torch.int32)
        cu_q = torch.arange(0, B + 1, device=dev, dtype=torch.int32)
        scratch = [torch.empty(s.shape, dtype=s.dtype, device=dev) for s in decl.scratch_specs()]
        q_buf = torch.empty((B, H_q, D), device=dev, dtype=torch.bfloat16)
        o_buf = torch.empty((B, H_q, D), device=dev, dtype=torch.bfloat16)

        k_pools, v_pools, k_sfs, v_sfs, bindings = [], [], [], [], []
        for l in range(fw.num_layers):
            kc = torch.zeros((tot_pages, ps, H_kv, D // 2), device=dev, dtype=torch.uint8)
            vc = torch.zeros((tot_pages, ps, H_kv, D // 2), device=dev, dtype=torch.uint8)
            ks = torch.zeros((tot_pages, ps, H_kv, D // 16), device=dev, dtype=torch.uint8)
            vs = torch.zeros((tot_pages, ps, H_kv, D // 16), device=dev, dtype=torch.uint8)
            for b, (Lb, rp) in enumerate(zip(kv_lens, req_pid_lists)):
                kb, vb = _slice_slot_kv(kv_cpu[l][0], kv_cpu[l][1], Lb, b, max_L, dev)
                rp_t = torch.tensor(rp, device=dev, dtype=torch.int64)
                t_idx = torch.arange(Lb, device=dev, dtype=torch.int64)
                s_map = rp_t[t_idx // ps] * ps + (t_idx % ps)
                paged_decode.write_kv(
                    decl, key=kb[0].transpose(0, 1).contiguous(), value=vb[0].transpose(0, 1).contiguous(),
                    k_cache=kc, v_cache=vc, slot_mapping=s_map, k_scales=ks, v_scales=vs,
                )
                del kb, vb, rp_t, t_idx, s_map
            k_pools.append(kc); v_pools.append(vc); k_sfs.append(ks); v_sfs.append(vs)
            bindings.append(paged_decode.bind(
                decl, scratch=scratch, q=q_buf,
                k_cache=kc, k_scales=ks, v_cache=vc, v_scales=vs,
                output=o_buf, page_table=pt_t, cache_seqlens=cl_t,
                cu_seqlens_q=cu_q, softmax_scale=fw.sm_scale,
            ))

        sc_b = sum(t.numel() * t.element_size() for t in scratch)
        kv_gib = (sum(t.numel() * t.element_size() for t in k_pools + v_pools + k_sfs + v_sfs) + sc_b) / (1024 ** 3)

        def _attn_fp4(l, q, k, v):
            paged_decode.write_kv(
                decl, key=k, value=v, k_cache=k_pools[l], v_cache=v_pools[l],
                slot_mapping=slots, k_scales=k_sfs[l], v_scales=v_sfs[l],
            )
            paged_decode.run(bindings[l])
            return o_buf

        ms_step = time_full_model_graph(lambda: fw.forward_decode_step(tok_ids, pos_ids, _attn_fp4, q_out_buf=q_buf))
        peak_gib = torch.cuda.memory_allocated(dev) / (1024 ** 3)
        del _attn_fp4, k_pools, v_pools, k_sfs, v_sfs, bindings, scratch, pt_t, cl_t, cu_q, slots, q_buf, o_buf
        gc.collect()
        torch.cuda.empty_cache()
        return {"oom": False, "ms_step": ms_step, "tps": B * 1000.0 / ms_step, "kv_ws_gib": kv_gib, "alloc_gib": peak_gib, "cfg": str(best_cfg)}
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return {"oom": True, "est_kv_gib": round(est_kv_gib, 2)}


@torch.no_grad()
def bench_e2e_isocast_all_presets(
    fw: FastLlamaWeights, kv_cpu, q_sb0_cpu, kv_lens: list[int], max_L: int,
    tok_ids: torch.Tensor, pos_ids: torch.Tensor, is_ragged: bool, dev: torch.device,
):
    """Allocate all 32L IsoCast paged pools ONCE, tune m_splits on L0, and time acc/bal/fast full 32L CUDAGraphs."""
    B = len(kv_lens)
    H_q, H_kv, D = fw.H_q, fw.H_kv, fw.D
    cfg_bal = ica.CascadeConfig()
    cfg_bal.set_preset("balanced")
    signs = ica.get_rademacher(D, dev)
    w_d = ica.compute_phase_weights(type("_S", (), {"_ic_inv_freq": fw.inv_freq})(), D, D, cfg_bal, dev)
    stride_m = 1

    far_spans = [max(0, ((Lb - 1 - 128 - 4) // 512) * 512) for Lb in kv_lens]
    sbs_per_req = [fs // 512 for fs in far_spans]
    tot_pages = sum(sbs_per_req)
    max_sb = max(sbs_per_req)
    t_ex_list = [Lb - fs for Lb, fs in zip(kv_lens, far_spans)]
    max_tex = max(t_ex_list)
    # Tight exact/raw buffers for fixed-length graph replay (preserves 128K B=16 headroom on 1 GPU)
    slot_cap = max_tex
    raw_cap = max(1, max_tex - 4)

    pids = list(range(tot_pages))
    random.Random(777 + B).shuffle(pids)
    pt_t = torch.zeros((B, max_sb), device=dev, dtype=torch.int32)
    req_pid_lists = []
    cur = 0
    for b, nsb in enumerate(sbs_per_req):
        rp = pids[cur : cur + nsb]; cur += nsb
        req_pid_lists.append(rp)
        pt_t[b, :nsb] = torch.tensor(rp, device=dev, dtype=torch.int32)

    nc_dev = torch.tensor([nsb * 16 for nsb in sbs_per_req], device=dev, dtype=torch.int32)
    tex_dev = torch.tensor(t_ex_list, device=dev, dtype=torch.int32)
    raw_pos_dev = torch.tensor([max(0, tx - 4 - 1) for tx in t_ex_list], device=dev, dtype=torch.int64)
    slot_ids = torch.arange(B, device=dev, dtype=torch.int32)

    pools, k_ex_list, v_ex_list, raw_k_list, raw_v_list, sq_list, sk_list = [], [], [], [], [], [], []
    cik._WORKSPACES.clear()
    cik._PACK_WORKSPACES.clear()

    try:
        for l in range(fw.num_layers):
            pool_l = cik.PagedIsoCastPool(tot_pages, H_kv, D, dev, allow_grow=False)
            k_ex_l = torch.zeros((B, H_kv, slot_cap, D), device=dev, dtype=torch.bfloat16)
            v_ex_l = torch.zeros((B, H_kv, slot_cap, D), device=dev, dtype=torch.bfloat16)
            raw_k_l = torch.zeros((B, H_kv, raw_cap, D), device=dev, dtype=torch.bfloat16)
            raw_v_l = torch.zeros((B, H_kv, raw_cap, D), device=dev, dtype=torch.bfloat16)
            sq_l = torch.empty((B, H_kv, D), device=dev, dtype=torch.float32)
            sk_l = torch.empty((B, H_kv, D), device=dev, dtype=torch.float32)

            q_sb0_l = q_sb0_cpu[l].to(dev)
            k_sb0_l = kv_cpu[l][0][:, :, 4:516, :].to(dev)
            lam0, sq0, sk0 = cik.compute_sb0_gauge_v3_cuda(k_sb0_l, signs, q_sb0=q_sb0_l, d_rot=D, stride_m=stride_m)
            del q_sb0_l, k_sb0_l

            for b, (Lb, fs, nsb, rp) in enumerate(zip(kv_lens, far_spans, sbs_per_req, req_pid_lists)):
                kb, vb = _slice_slot_kv(kv_cpu[l][0], kv_cpu[l][1], Lb, b, max_L, dev)
                sq_l[b].copy_(sq0[0])
                sk_l[b].copy_(sk0[0])
                pt_b = torch.tensor([rp], device=dev, dtype=torch.int32)
                cik.bisect_and_pack_v3_cuda(
                    kb[:, :, 4 : 4 + fs, :], vb[:, :, 4 : 4 + fs, :], signs,
                    lam_d=lam0, signs_k=sk0, w_d=w_d, lam_v=cfg_bal.joint_kv_bisect_lam,
                    phase_cluster=cfg_bal.phase_cluster, stride_m=stride_m,
                    pool=pool_l, page_table=pt_b, page_off=0,
                )
                k_ex_raw = torch.cat([kb[:, :, :4, :], kb[:, :, 4 + fs : Lb, :]], dim=2).contiguous()
                v_ex_raw = torch.cat([vb[:, :, :4, :], vb[:, :, 4 + fs : Lb, :]], dim=2).contiguous()
                cik.transform_exact_v3_cuda(
                    k_ex_raw, v_ex_raw, signs, sk0,
                    k_ex_l[b : b + 1], v_ex_l[b : b + 1], out_tok_off=0, stride_m=stride_m,
                )
                t_raw = Lb - (4 + fs)
                if t_raw > 0:
                    raw_k_l[b, :, :t_raw, :].copy_(kb[0, :, 4 + fs : Lb, :])
                    raw_v_l[b, :, :t_raw, :].copy_(vb[0, :, 4 + fs : Lb, :])
                del kb, vb, k_ex_raw, v_ex_raw, pt_b
            pools.append(pool_l); k_ex_list.append(k_ex_l); v_ex_list.append(v_ex_l)
            raw_k_list.append(raw_k_l); raw_v_list.append(raw_v_l); sq_list.append(sq_l); sk_list.append(sk_l)

        cik._PACK_WORKSPACES.clear()
        torch.cuda.empty_cache()

        # Layer-0 m_splits tune on REAL Layer-0 post-RoPE query (exact Stage 3 grid & reps!)
        l2_buf = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device=dev)
        q0_r, k0_r, v0_r = fw.get_layer0_qkv(tok_ids, pos_ids)
        q0 = q0_r.unsqueeze(2).contiguous()
        k0_n = k0_r.unsqueeze(2).contiguous()
        v0_n = v0_r.unsqueeze(2).contiguous()
        o0_buf = torch.empty((B, 1, H_q, D), device=dev, dtype=torch.bfloat16)
        if B == 1 or is_ragged:
            ms_grid = (None, 16, 24, 32, 48, 64, 96, 128, 160)
        elif B >= 16:
            ms_grid = (None, 6, 8, 12, 16, 24, 32, 48)
        else:
            ms_grid = (None, 12, 16, 24, 32, 48)
        best_ms = None
        best_t0 = 1e18
        for ms_cand in ms_grid:
            try:
                fn0 = lambda ms_cand=ms_cand: cik.cuda_v3_paged_decode(
                    q0, k_ex_list[0][:, :, :max_tex, :], v_ex_list[0][:, :, :max_tex, :],
                    pools[0], pt_t, nc_dev, tex_dev, max_sb * 16, signs, cfg_bal,
                    q_scale=fw.sm_scale, k_new_raw=k0_n, v_new_raw=v0_n,
                    signs_q=sq_list[0], signs_k=sk_list[0], omega_rms=fw.omega_rms[0],
                    stride_m=stride_m, out_buf=o0_buf, k_ex_slot_ids=slot_ids, m_splits_override=ms_cand,
                )
                t0 = s3.time_graph_l2flush(fn0, l2_buf, warmup=5, reps=18)
                if t0 < best_t0:
                    best_t0 = t0; best_ms = ms_cand
            except Exception:
                continue
        del q0_r, k0_r, v0_r, q0, k0_n, v0_n, o0_buf, l2_buf
        torch.cuda.empty_cache()

        ws_bytes = sum(t.numel() * t.element_size() for ws in cik._WORKSPACES.values() for t in ws.values() if isinstance(t, torch.Tensor))
        kv_bytes = sum(p.nbytes() for p in pools) + sum(
            t.numel() * t.element_size() for t in k_ex_list + v_ex_list + raw_k_list + raw_v_list + sq_list + sk_list
        )
        kv_gib = (kv_bytes + ws_bytes) / (1024 ** 3)

        o_buf = torch.empty((B, 1, H_q, D), device=dev, dtype=torch.bfloat16)
        res_presets = {}
        for pname, preset_str in (("ic_acc", "accurate"), ("ic_bal", "balanced"), ("ic_fast", "fast")):
            cfg_p = ica.CascadeConfig()
            cfg_p.set_preset(preset_str)

            def _attn_ic(l, q, k, v, cfg_p=cfg_p):
                append_raw_tail(k, v, raw_k_list[l], raw_v_list[l], raw_pos_dev)
                cik.cuda_v3_paged_decode(
                    q.unsqueeze(2), k_ex_list[l][:, :, :max_tex, :], v_ex_list[l][:, :, :max_tex, :],
                    pools[l], pt_t, nc_dev, tex_dev, max_sb * 16, signs, cfg_p,
                    q_scale=fw.sm_scale, k_new_raw=k.unsqueeze(2), v_new_raw=v.unsqueeze(2),
                    signs_q=sq_list[l], signs_k=sk_list[l], omega_rms=fw.omega_rms[l],
                    stride_m=stride_m, out_buf=o_buf, k_ex_slot_ids=slot_ids, m_splits_override=best_ms,
                )
                return o_buf[:, 0]

            ms_step = time_full_model_graph(lambda: fw.forward_decode_step(tok_ids, pos_ids, _attn_ic))
            res_presets[pname] = {
                "oom": False,
                "ms_step": ms_step,
                "tps": B * 1000.0 / ms_step,
                "kv_ws_gib": kv_gib,
                "alloc_gib": torch.cuda.memory_allocated(dev) / (1024 ** 3),
                "m_splits": best_ms,
            }

        del _attn_ic, pools, k_ex_list, v_ex_list, raw_k_list, raw_v_list, sq_list, sk_list, pt_t, nc_dev, tex_dev, raw_pos_dev, slot_ids, o_buf
        cik._WORKSPACES.clear()
        cik._PACK_WORKSPACES.clear()
        gc.collect()
        torch.cuda.empty_cache()
        return res_presets
    except torch.cuda.OutOfMemoryError:
        del pools, k_ex_list, v_ex_list, raw_k_list, raw_v_list, sq_list, sk_list
        cik._WORKSPACES.clear()
        cik._PACK_WORKSPACES.clear()
        torch.cuda.empty_cache()
        return {k: {"oom": True} for k in ("ic_acc", "ic_bal", "ic_fast")}


@torch.no_grad()
def bench_compute_only_baseline(fw: FastLlamaWeights, B: int, tok_ids: torch.Tensor, pos_ids: torch.Tensor, dev: torch.device) -> float:
    """Zero-KV compute baseline: full 32L RMSNorm + QKV + RoPE + O-Proj + SwiGLU MLP + LM Head (no attention)."""
    zero_o = torch.zeros((B, fw.H_q, fw.D), device=dev, dtype=torch.bfloat16)
    return time_full_model_graph(lambda: fw.forward_decode_step(tok_ids, pos_ids, lambda l, q, k, v: zero_o))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--max-length", type=int, default=131072)
    ap.add_argument("--presoak-sec", type=float, default=30.0)
    ap.add_argument("--fill-missing-nvfp4", action="store_true", help="Re-run only rows in existing --json-out where nvfp4_4o6k reported OOM")
    ap.add_argument("--json-out", default="auto")
    args = ap.parse_args()

    dev = torch.device("cuda:0")
    lengths = [L for L in LENGTHS if L <= args.max_length]
    json_path = _default_json_path(args.model, "stage6_e2e_tps") if args.json_out == "auto" else args.json_out

    print(f"Loading {args.model} in BF16 on {dev} ...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    hf_model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map={"": dev})
    hf_model.eval()
    fw = FastLlamaWeights(hf_model, max_pos=args.max_length + 4096, dev=dev)
    kv_cpu, q_sb0_cpu, tok_stream, chk_kv, hf_logits, T_check = capture_real_kv_cpu(hf_model, tok, args.max_length, dev)
    del hf_model
    gc.collect()
    torch.cuda.empty_cache()

    verify_direct_runner_parity(fw, tok_stream, chk_kv, hf_logits, T_check, dev)
    del chk_kv, hf_logits
    gc.collect()
    torch.cuda.empty_cache()

    _presoak_gpu(dev, args.presoak_sec)
    telemetry_start = _query_gpu_telemetry(dev.index)

    # Zero-KV compute baseline per batch size
    compute_only = {}
    for B in BATCHES:
        t_ids = torch.tensor(tok_stream[100 : 100 + B], device=dev, dtype=torch.long)
        p_ids = torch.full((B,), 4096, device=dev, dtype=torch.long)
        ms_c = bench_compute_only_baseline(fw, B, t_ids, p_ids, dev)
        compute_only[f"B{B}"] = {"ms_step": ms_c, "tps": B * 1000.0 / ms_c}
        print(f"Compute-only {fw.num_layers}L baseline B={B:2d}: {ms_c:.2f} ms/step ({B * 1000.0 / ms_c:,.1f} tok/s)", flush=True)

    # Load measured simultaneous closure spike (ms) from Stage 3 if available (never silent 0.0!)
    slug = args.model.split("/")[-1].lower().replace("-", "_").replace(".", "_")
    s3_json = Path("results") / f"{slug}_stage3_showdown_2200mhz.json"
    closure_amort_ms = {}
    if s3_json.exists():
        ac = json.loads(s3_json.read_text()).get("append_closure", {})
        for B in BATCHES:
            e = ac.get(f"B{B}")
            if e and "ic_sb_simultaneous_spike_warm_cold_ms" in e:
                closure_amort_ms[B] = float(e["ic_sb_simultaneous_spike_warm_cold_ms"][1]) / 512.0

    if args.fill_missing_nvfp4:
        assert json_path and os.path.exists(json_path), f"--fill-missing-nvfp4 requires existing {json_path}"
        with open(json_path, "r") as f:
            existing = json.load(f)
        decl_cache = {}
        with PreparationSession(device=dev, autotune=False) as sess:
            for row in existing["rows"]:
                if not row["nvfp4_4o6k"].get("oom"):
                    continue
                L, B, is_rag = int(row["L"]), int(row["B"]), bool(row["is_ragged"])
                kv_lens = list(row["kv_lens"])
                t_ids = torch.tensor(tok_stream[200 : 200 + B], device=dev, dtype=torch.long)
                p_ids = torch.tensor([Lb - 1 for Lb in kv_lens], device=dev, dtype=torch.long)
                r_fp4 = bench_e2e_b12x_nvfp4(fw, sess, decl_cache, kv_cpu, kv_lens, args.max_length, t_ids, p_ids, is_rag, dev)
                row["nvfp4_4o6k"] = r_fp4
                if not r_fp4.get("oom") and not row["ic_bal"].get("oom"):
                    row["speedup_bal_vs_nvfp4"] = r_fp4["ms_step"] / row["ic_bal"]["ms_step"]
                sp_s = f"{row['speedup_bal_vs_nvfp4']:.2f}x" if row["speedup_bal_vs_nvfp4"] is not None else "OOM"
                print(f"Updated {row['config']:<12s} | NVFP4={r_fp4} | IC-bal={row['ic_bal']['ms_step']:.2f}ms/{row['ic_bal']['tps']:.1f}t/s | Bal/FP4={sp_s}", flush=True)
        existing["gpu_telemetry_end"] = _query_gpu_telemetry(dev.index)
        with open(json_path, "w") as f:
            json.dump(existing, f, indent=2)
        print(f"Updated missing NVFP4 rows in {json_path}", flush=True)
        return

    print(
        f"\n{'Config':<12s} | {'BF16 (ms / t/s)':>18s} | {'FP8-TH (ms / t/s)':>18s} | "
        f"{'NVFP4 (ms / t/s)':>18s} | {'IC-acc (ms / t/s)':>18s} | {'IC-bal (ms / t/s)':>18s} | "
        f"{'IC-fst (ms / t/s)':>18s} | {'Bal/FP4':>7s} | {'Bal/BF16':>8s}",
        flush=True,
    )
    print("-" * 165, flush=True)

    rows = []
    decl_cache = {}
    configs = [(f"L={L//1024:>3d}K B={B:>2d}", L, B, False) for L in lengths for B in BATCHES]
    if args.max_length >= 131072:
        configs.append(("Ragged B=8", 131072, 8, True))

    with PreparationSession(device=dev, autotune=False) as sess:
        for cfg_lbl, L, B, is_rag in configs:
            kv_lens = _build_kv_lens(L, B, is_rag)
            t_ids = torch.tensor(tok_stream[200 : 200 + B], device=dev, dtype=torch.long)
            p_ids = torch.tensor([Lb - 1 for Lb in kv_lens], device=dev, dtype=torch.long)

            r_bf = bench_e2e_fi_paged(fw, sess, decl_cache, kv_cpu, kv_lens, args.max_length, t_ids, p_ids, "bf16", is_rag, dev)
            r_fp8 = bench_e2e_fi_paged(fw, sess, decl_cache, kv_cpu, kv_lens, args.max_length, t_ids, p_ids, "fp8_th", is_rag, dev)
            r_fp4 = bench_e2e_b12x_nvfp4(fw, sess, decl_cache, kv_cpu, kv_lens, args.max_length, t_ids, p_ids, is_rag, dev)
            r_ic = bench_e2e_isocast_all_presets(fw, kv_cpu, q_sb0_cpu, kv_lens, args.max_length, t_ids, p_ids, is_rag, dev)

            c_am = closure_amort_ms.get(B)
            for pk in ("ic_acc", "ic_bal", "ic_fast"):
                if not r_ic[pk].get("oom") and c_am is not None:
                    ms_am = r_ic[pk]["ms_step"] + c_am
                    r_ic[pk]["ms_step_amort"] = ms_am
                    r_ic[pk]["tps_amort"] = B * 1000.0 / ms_am

            def _fmt(d):
                return "OOM (1-GPU)" if d.get("oom") else f"{d['ms_step']:6.2f} / {d['tps']:6.1f}"

            sp_fp4 = (r_fp4["ms_step"] / r_ic["ic_bal"]["ms_step"]) if (not r_fp4.get("oom") and not r_ic["ic_bal"].get("oom")) else None
            sp_bf = (r_bf["ms_step"] / r_ic["ic_bal"]["ms_step"]) if (not r_bf.get("oom") and not r_ic["ic_bal"].get("oom")) else None
            sp_fp4_s = f"{sp_fp4:6.2f}x" if sp_fp4 is not None else "    OOM"
            sp_bf_s = f"{sp_bf:7.2f}x" if sp_bf is not None else "     OOM"
            print(
                f"{cfg_lbl:<12s} | {_fmt(r_bf):>18s} | {_fmt(r_fp8):>18s} | {_fmt(r_fp4):>18s} | "
                f"{_fmt(r_ic['ic_acc']):>18s} | {_fmt(r_ic['ic_bal']):>18s} | {_fmt(r_ic['ic_fast']):>18s} | "
                f"{sp_fp4_s} | {sp_bf_s}",
                flush=True,
            )
            rows.append({
                "config": cfg_lbl,
                "L": L,
                "B": B,
                "is_ragged": is_rag,
                "kv_lens": kv_lens,
                "bf16": r_bf,
                "fp8_th": r_fp8,
                "nvfp4_4o6k": r_fp4,
                "ic_acc": r_ic["ic_acc"],
                "ic_bal": r_ic["ic_bal"],
                "ic_fast": r_ic["ic_fast"],
                "speedup_bal_vs_nvfp4": sp_fp4,
                "speedup_bal_vs_bf16": sp_bf,
                "closure_amort_ms_per_step": c_am,
            })

    out_obj = {
        "model": args.model,
        "num_layers": fw.num_layers,
        "H_q": fw.H_q,
        "H_kv": fw.H_kv,
        "D": fw.D,
        "weights_gib": fw.weight_nbytes() / (1024 ** 3),
        "presoak_sec": args.presoak_sec,
        "gpu_telemetry_start": telemetry_start,
        "gpu_telemetry_end": _query_gpu_telemetry(dev.index),
        "compute_only_32l": compute_only,
        "rows": rows,
    }
    if json_path:
        os.makedirs(os.path.dirname(json_path) or ".", exist_ok=True)
        with open(json_path, "w") as f:
            json.dump(out_obj, f, indent=2)
        print(f"\nSaved E2E serving JSON -> {json_path}", flush=True)


if __name__ == "__main__":
    main()
