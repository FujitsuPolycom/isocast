"""
Stage 2 — Complete Apples-to-Apples Live Multi-Layer Accuracy Across Mod-512 Offsets
Evaluates live multi-layer decode accuracy on 21 strictly disjoint unseen spans (8K..256K,
1,323 scored transitions, starting at corpus offset 2,500,000 — disjoint from Stage 0 & Stage 1!):

Core 3 x 3 Methods:
  - FlashInfer: BF16 Exact, FI-FP8-TH, b12x NVFP4-4o6k, b12x NVFP4-4o6kv
  - IsoCast v3: accurate, balanced, fast

Diagnostic Controls (enabled by default; disable with --no-diagnostics for minimal 3x3):
  - MW-FP8-TH*    : exact BF16 4 sinks + exact live IsoCast local window + per-(tok,head) FP8 far
  - MW-NVFP4-4k*  : exact BF16 4 sinks + exact live IsoCast local window + b12x `write_kv(4o6k)` far
  - MW-NVFP4-4kv* : exact BF16 4 sinks + exact live IsoCast local window + b12x `write_kv(4o6kv)` far
  - MW-NVFP4-s6*  : exact BF16 4 sinks + exact live IsoCast local window + standard block-16 amax/6 NVFP4 far
  - IsoCast eps=0 : dense 4-bit IsoCast (`set_preset("ceiling")`, zero pruning/monopole)
  (* = matched-window diagnostic control whose far boundary updates on the exact same SB-closure step as IsoCast)

Fixes every audit finding:
  1. Uses `num_sb` / `page_table` / `used_pages` (NOT nonexistent `page_ids`/`num_cells`) in `restore_isocast_preset`.
  2. Uses `ica.get_module_d_rot(attn, D)` and `ica.should_use_stride(D, d_rot, cfg)` symmetrically across pack & decode.
  3. Stratified mod-512 offsets `[294, 351, 174, 54, 446]` place post-closure (`init_tail=150`) at di=0
     and live cross-closure (`init_tail=605 -> 157`) at di=1 so EVERY length 8K..256K crosses a real SB closure!
  4. Vectorized `_repack_mw_sb`, O(L) `StaticBF16Cache` (zero quadratic DynamicCache cat), per-layer `attn.scaling`,
     and optional `--json-out` export.
"""
import argparse
import gc
import json
import math
import os
import sys
import time
from env_utils import get_govreport_test_path, get_multihop_corpus_path, setup_paths

setup_paths(need_b12x=True)

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
import flashinfer
from b12x.attention import paged_decode
from b12x.preparation import PreparationSession, PreparedCall
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import Cache, CacheLayerMixin
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS

import isometric_cascade_attn as ica
import cuda_isocast_kernels as cik

DEFAULT_MODEL = "Qwen/Qwen3-30B-A3B-Instruct-2507"
CHUNK_SIZE = 8192
DEC_STEPS = 64
PAGE_SIZE_FI = 64
PAGE_SIZE_FP4 = 128

EVAL_PLAN = [
    (8192,   5),
    (16384,  5),
    (32768,  4),
    (65536,  3),
    (131072, 2),
    (262144, 2),
]
# Stratified mod-512 offsets for L = 8192*k, DEC_STEPS = 64 (closure triggers at T_k mod 512 == 133):
#   di=0 (294): init_tail = 150 -> 214 (hardest post-closure small tail!)
#   di=1 (351): init_tail = 605 -> 640 -> 129 -> 157 (CROSSES LIVE SB CLOSURE at EVERY L 8K..256K!)
#   di=2 (174): init_tail = 270 -> 334
#   di=3 ( 54): init_tail = 390 -> 454
#   di=4 (446): init_tail = 510 -> 574
#   di=5 (118): init_tail = 326 -> 390 (6th uniform residue for n>=6 runs; di=0..4 identical to original!)
STRATIFIED_OFFSETS = [294, 351, 174, 54, 446, 118]

_E2M1_LUT = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]
_E2M1_DEV = {}


def _get_e2m1_lut(dev):
    d = dev.index
    if d not in _E2M1_DEV:
        _E2M1_DEV[d] = torch.tensor(_E2M1_LUT, device=dev, dtype=torch.float32)
    return _E2M1_DEV[d]


class StaticBF16Layer(CacheLayerMixin):
    is_sliding = False

    def __init__(self, total_len: int):
        super().__init__()
        self.total_len = int(total_len)
        self._seq_len = 0
        self.keys = None
        self.values = None

    def lazy_initialization(self, key_states: torch.Tensor, value_states=None):
        _, H_kv, _, D = key_states.shape
        dev = key_states.device
        self.dtype = key_states.dtype
        self.device = dev
        self.keys = torch.empty((1, H_kv, self.total_len, D), device=dev, dtype=torch.bfloat16)
        self.values = torch.empty((1, H_kv, self.total_len, D), device=dev, dtype=torch.bfloat16)
        self.is_initialized = True

    def update(self, key_states, value_states, *args, **kwargs):
        if not self.is_initialized:
            self.lazy_initialization(key_states)
        s = self._seq_len
        e = s + key_states.shape[2]
        self.keys[:, :, s:e, :] = key_states
        self.values[:, :, s:e, :] = value_states
        self._seq_len = e
        return self.keys[:, :, :e, :], self.values[:, :, :e, :]

    def get_seq_length(self) -> int:
        return self._seq_len

    def get_max_length(self) -> int:
        return self.total_len

    def get_mask_sizes(self, query_length: int) -> tuple[int, int]:
        return self._seq_len + query_length, 0

    def get_max_cache_shape(self) -> int:
        return self.total_len


class StaticBF16Cache(Cache):
    def __init__(self, num_layers: int, total_len: int):
        super().__init__(layer_class_to_replicate=lambda: StaticBF16Layer(total_len))
        self.layers = [StaticBF16Layer(total_len) for _ in range(num_layers)]


@torch.no_grad()
def dequant_b12x_nvfp4_to_bf16(data_u8: torch.Tensor, scales_u8: torch.Tensor, n_tokens: int) -> torch.Tensor:
    _, _, H_kv, d2 = data_u8.shape
    D = d2 * 2
    lut = _get_e2m1_lut(data_u8.device)
    flat_d = data_u8.reshape(-1, H_kv, d2)[:n_tokens]
    flat_s = scales_u8.reshape(-1, H_kv, D // 16)[:n_tokens].view(torch.float8_e4m3fn).float()
    lo = lut[(flat_d & 0x0F).to(torch.int64)]
    hi = lut[((flat_d >> 4) & 0x0F).to(torch.int64)]
    vals = torch.stack([lo, hi], dim=-1).reshape(n_tokens, H_kv, D // 16, 16)
    deq = (vals * flat_s.unsqueeze(-1)).reshape(n_tokens, H_kv, D).to(torch.bfloat16)
    return deq.transpose(0, 1).unsqueeze(0).contiguous()


@torch.no_grad()
def quant_dequant_s6_nvfp4_bf16(x_bf: torch.Tensor) -> torch.Tensor:
    _, H_kv, T, D = x_bf.shape
    if T == 0:
        return x_bf
    out = torch.empty_like(x_bf)
    pos_grid = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=x_bf.device, dtype=torch.float32)
    mids = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], device=x_bf.device, dtype=torch.float32)
    for cs in range(0, T, 8192):
        ce = min(T, cs + 8192)
        xf = x_bf[:, :, cs:ce, :].float().reshape(H_kv, ce - cs, D // 16, 16)
        amax = xf.abs().amax(dim=-1, keepdim=True)
        sf = torch.where(
            amax > 0.0,
            (amax / 6.0).clamp(min=2.0 ** -9, max=448.0),
            torch.zeros_like(amax),
        ).to(torch.float8_e4m3fn).float()
        inv_sf = torch.where(sf > 0.0, 1.0 / sf, torch.zeros_like(sf))
        xn = xf * inv_sf
        ax = xn.abs()
        idx = (ax.unsqueeze(-1) >= mids).sum(dim=-1)
        q = torch.copysign(pos_grid[idx], xn) * sf
        out[:, :, cs:ce, :] = q.reshape(1, H_kv, ce - cs, D).to(torch.bfloat16)
    return out


@triton.jit
def _append_paged_hnd_kernel(
    K_in_ptr, V_in_ptr, K_pool_ptr, V_pool_ptr, K_sf_ptr, V_sf_ptr,
    s_kih, s_kit, s_vih, s_vit, s_pp, s_ph, s_pt, s_sfp, s_sfh,
    start_pos, PAGE_SIZE: tl.constexpr, D: tl.constexpr, MODE: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    pos = t + start_pos
    pid = pos // PAGE_SIZE
    poff = pos - pid * PAGE_SIZE
    d = tl.arange(0, D).to(tl.int64)
    kv = tl.load(K_in_ptr + h * s_kih + t * s_kit + d)
    vv = tl.load(V_in_ptr + h * s_vih + t * s_vit + d)
    out_off = pid * s_pp + h * s_ph + poff * s_pt + d
    if MODE == 0:
        tl.store(K_pool_ptr + out_off, kv)
        tl.store(V_pool_ptr + out_off, vv)
    else:
        kf = kv.to(tl.float32); vf = vv.to(tl.float32)
        ks = tl.maximum(tl.max(tl.abs(kf)) / 448.0, 1e-6)
        vs = tl.maximum(tl.max(tl.abs(vf)) / 448.0, 1e-6)
        kq = tl.minimum(tl.maximum(kf / ks, -448.0), 448.0).to(tl.float8e4nv)
        vq = tl.minimum(tl.maximum(vf / vs, -448.0), 448.0).to(tl.float8e4nv)
        tl.store(K_pool_ptr + out_off, kq)
        tl.store(V_pool_ptr + out_off, vq)
        sf_off = pid * s_sfp + h * s_sfh + poff
        tl.store(K_sf_ptr + sf_off, ks)
        tl.store(V_sf_ptr + sf_off, vs)


@triton.jit
def _mw_fp8_th_roundtrip_kernel(
    K_in, V_in, K_pool, V_pool,
    s_kih, s_kit, s_vih, s_vit, s_pp, s_ph, s_pt,
    start_pos, far_end, PAGE_SIZE: tl.constexpr, D: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    pos = t + start_pos
    pid = pos // PAGE_SIZE
    poff = pos - pid * PAGE_SIZE
    d = tl.arange(0, D).to(tl.int64)
    kv = tl.load(K_in + h * s_kih + t * s_kit + d)
    vv = tl.load(V_in + h * s_vih + t * s_vit + d)
    out_off = pid * s_pp + h * s_ph + poff * s_pt + d
    if (pos >= 4) & (pos < far_end):
        kf = kv.to(tl.float32); vf = vv.to(tl.float32)
        ks = tl.maximum(tl.max(tl.abs(kf)) / 448.0, 1e-6)
        vs = tl.maximum(tl.max(tl.abs(vf)) / 448.0, 1e-6)
        kr = (tl.minimum(tl.maximum(kf / ks, -448.0), 448.0).to(tl.float8e4nv).to(tl.float32) * ks).to(tl.bfloat16)
        vr = (tl.minimum(tl.maximum(vf / vs, -448.0), 448.0).to(tl.float8e4nv).to(tl.float32) * vs).to(tl.bfloat16)
        tl.store(K_pool + out_off, kr)
        tl.store(V_pool + out_off, vr)
    else:
        tl.store(K_pool + out_off, kv)
        tl.store(V_pool + out_off, vv)


def append_paged_hnd(k_in, v_in, k_pool, v_pool, k_sf, v_sf, start_pos, mode_id):
    _, H_kv, n, D = k_in.shape
    if n == 0:
        return
    with torch.cuda.device(k_in.device):
        _append_paged_hnd_kernel[(n, H_kv)](
            k_in, v_in, k_pool, v_pool, (k_sf if k_sf is not None else k_pool), (v_sf if v_sf is not None else v_pool),
            k_in.stride(1), k_in.stride(2), v_in.stride(1), v_in.stride(2),
            k_pool.stride(0), k_pool.stride(1), k_pool.stride(2),
            (k_sf.stride(0) if k_sf is not None else 0), (k_sf.stride(1) if k_sf is not None else 0),
            start_pos, PAGE_SIZE=PAGE_SIZE_FI, D=D, MODE=mode_id, num_warps=4,
        )


def sync_all():
    for d in range(torch.cuda.device_count()):
        torch.cuda.synchronize(d)


def load_disjoint_unseen_pool(tok, start_offset=2500000, needed=1300000):
    corpus = json.load(open(get_multihop_corpus_path()))
    ids = []
    for art in corpus:
        txt = f"\n\n### {art.get('title', '')}\n{art.get('body', '')}"
        ids.extend(tok.encode(txt, add_special_tokens=(len(ids) == 0)))
        if len(ids) >= start_offset + needed:
            break
    if len(ids) < start_offset + needed:
        import pyarrow.parquet as pq
        reps = pq.read_table(get_govreport_test_path(), columns=["report"])["report"].to_pylist()
        for r in reps:
            ids.extend(tok.encode("\n\n" + r, add_special_tokens=False))
            if len(ids) >= start_offset + needed:
                break
    assert len(ids) >= start_offset + needed, f"Corpus too short: {len(ids)} < {start_offset + needed}"
    return torch.tensor(ids[start_offset : start_offset + needed], dtype=torch.long)


# ---- Attention backends ----
_CAPTURE_Q_SB0 = None
_DEV_FI = {}
_FI_ACTIVE = {"mode": "bf16", "state": {}, "H_q": 32, "H_kv": 4, "D": 128}
_B12X_SESSIONS = {}
_B12X_DEV = {}
_NVFP4_ACTIVE = {"kv_dtype": "nvfp4_4o6k", "state": {}}
MAX_FI_PAGES = (262144 + DEC_STEPS + PAGE_SIZE_FI - 1) // PAGE_SIZE_FI
MAX_FP4_PAGES = (262144 + DEC_STEPS + PAGE_SIZE_FP4 - 1) // PAGE_SIZE_FP4


def _get_fi_wrapper(dev, mode, total_len, sm_scale, H_q, H_kv, D):
    key = (dev.index, mode)
    sh = _DEV_FI.get(key)
    if sh is None:
        with torch.cuda.device(dev):
            ws = torch.zeros(128 * 1024 * 1024, dtype=torch.uint8, device=dev)
            w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
                ws, kv_layout="HND", use_cuda_graph=False, use_tensor_cores=True,
            )
            sh = {"ws": ws, "w": w, "indices": torch.arange(MAX_FI_PAGES, device=dev, dtype=torch.int32), "planned": None}
            _DEV_FI[key] = sh
    if sh["planned"] != (total_len, sm_scale):
        npages = (total_len + PAGE_SIZE_FI - 1) // PAGE_SIZE_FI
        rem = total_len % PAGE_SIZE_FI
        last_len = PAGE_SIZE_FI if rem == 0 else rem
        kv_dt = torch.float8_e4m3fn if mode == "fp8_th" else torch.bfloat16
        with torch.cuda.device(dev):
            sh["w"].plan(
                torch.tensor([0, npages], dtype=torch.int32),
                sh["indices"][:npages],
                torch.tensor([last_len], dtype=torch.int32),
                H_q, H_kv, D, PAGE_SIZE_FI,
                q_data_type=torch.bfloat16, kv_data_type=kv_dt, sm_scale=sm_scale,
                use_token_head_sf=(mode == "fp8_th"),
            )
        sh["planned"] = (total_len, sm_scale)
    return sh["w"]


def fi_prefill_fwd(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    if _CAPTURE_Q_SB0 is not None:
        li = module.layer_idx
        if li not in _CAPTURE_Q_SB0 and key.shape[2] == query.shape[2] and query.shape[2] >= 516:
            _CAPTURE_Q_SB0[li] = query[:, :, 4:516, :].detach().contiguous().clone()
    with torch.cuda.device(query.device):
        out = flashinfer.single_prefill_with_kv_cache(
            query[0].transpose(0, 1).contiguous(),
            key[0].contiguous(), value[0].contiguous(),
            causal=True, kv_layout="HND", sm_scale=scaling,
        )
    return out.unsqueeze(0), None


def _repack_mw_sb(st, mode, new_far_end, dev):
    """Vectorized SB-boundary quantization mirroring IsoCast's exact live 512-token SB closure."""
    old_far_end = st["far_end"]
    if new_far_end <= old_far_end:
        return
    n_sb = new_far_end - old_far_end
    pos = torch.arange(old_far_end, new_far_end, device=dev, dtype=torch.long)
    pid = pos // PAGE_SIZE_FI
    poff = pos - pid * PAGE_SIZE_FI
    # Vectorized gather: k_pool[pid, :, poff, :] -> [n_sb, H_kv, D] -> [1, H_kv, n_sb, D]
    k_sb = st["k_pool"][pid, :, poff, :].transpose(0, 1).unsqueeze(0).contiguous()
    v_sb = st["v_pool"][pid, :, poff, :].transpose(0, 1).unsqueeze(0).contiguous()
    if mode == "mw_fp8_th":
        with torch.cuda.device(dev):
            _mw_fp8_th_roundtrip_kernel[(n_sb, st["H_kv"])](
                k_sb, v_sb, st["k_pool"], st["v_pool"],
                k_sb.stride(1), k_sb.stride(2), v_sb.stride(1), v_sb.stride(2),
                st["k_pool"].stride(0), st["k_pool"].stride(1), st["k_pool"].stride(2),
                old_far_end, new_far_end, PAGE_SIZE=PAGE_SIZE_FI, D=st["D"], num_warps=4,
            )
    elif mode in ("mw_nvfp4_4o6k", "mw_nvfp4_4o6kv"):
        kv_dt = "nvfp4_4o6k" if mode == "mw_nvfp4_4o6k" else "nvfp4_4o6kv"
        entry = _B12X_DEV[(dev.index, kv_dt)]
        np_tmp = (n_sb + PAGE_SIZE_FP4 - 1) // PAGE_SIZE_FP4
        with torch.cuda.device(dev):
            kc = torch.zeros((np_tmp, PAGE_SIZE_FP4, st["H_kv"], st["D"] // 2), device=dev, dtype=torch.uint8)
            vc = torch.zeros((np_tmp, PAGE_SIZE_FP4, st["H_kv"], st["D"] // 2), device=dev, dtype=torch.uint8)
            ks = torch.zeros((np_tmp, PAGE_SIZE_FP4, st["H_kv"], st["D"] // 16), device=dev, dtype=torch.uint8)
            vs = torch.zeros((np_tmp, PAGE_SIZE_FP4, st["H_kv"], st["D"] // 16), device=dev, dtype=torch.uint8)
            slots = torch.arange(n_sb, device=dev, dtype=torch.int64)
            paged_decode.write_kv(
                entry["decl"], key=k_sb[0].transpose(0, 1).contiguous(), value=v_sb[0].transpose(0, 1).contiguous(),
                k_cache=kc, v_cache=vc, slot_mapping=slots, k_scales=ks, v_scales=vs,
            )
            kq = dequant_b12x_nvfp4_to_bf16(kc, ks, n_sb)
            vq = dequant_b12x_nvfp4_to_bf16(vc, vs, n_sb)
            append_paged_hnd(kq, vq, st["k_pool"], st["v_pool"], None, None, old_far_end, 0)
    elif mode == "mw_nvfp4_s6":
        kq = quant_dequant_s6_nvfp4_bf16(k_sb)
        vq = quant_dequant_s6_nvfp4_bf16(v_sb)
        append_paged_hnd(kq, vq, st["k_pool"], st["v_pool"], None, None, old_far_end, 0)
    st["far_end"] = new_far_end


def fi_live_fwd(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    li = module.layer_idx
    mode = _FI_ACTIVE["mode"]
    st = _FI_ACTIVE["state"][li]
    pos = st["seq_len"]
    dev = query.device
    if mode == "fp8_th":
        append_paged_hnd(key, value, st["k_pool"], st["v_pool"], st["k_sf"], st["v_sf"], pos, 2)
    else:
        append_paged_hnd(key, value, st["k_pool"], st["v_pool"], None, None, pos, 0)
    pos += 1
    st["seq_len"] = pos
    if mode.startswith("mw_"):
        new_far_end = 4 + max(0, ((pos - 1 - 128 - 4) // 512) * 512)
        if new_far_end > st["far_end"]:
            _repack_mw_sb(st, mode, new_far_end, dev)
    q_2d = query[:, :, 0, :].contiguous()
    if "out_buf" not in st:
        st["out_buf"] = torch.empty_like(q_2d)
    w = _get_fi_wrapper(dev, "fp8_th" if mode == "fp8_th" else "bf16", pos, scaling, _FI_ACTIVE["H_q"], _FI_ACTIVE["H_kv"], _FI_ACTIVE["D"])
    with torch.cuda.device(dev):
        if mode == "fp8_th":
            w.run(q_2d, (st["k_pool"], st["v_pool"]), kv_cache_sf=(st["k_sf"], st["v_sf"]), out=st["out_buf"])
        else:
            w.run(q_2d, (st["k_pool"], st["v_pool"]), out=st["out_buf"])
    return st["out_buf"].unsqueeze(1), None


def b12x_live_fwd(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    li = module.layer_idx
    st = _NVFP4_ACTIVE["state"][li]
    pos = st["seq_len"]
    dev = query.device
    entry = _B12X_DEV[(dev.index, _NVFP4_ACTIVE["kv_dtype"])]
    with torch.cuda.device(dev):
        entry["slot_1"].fill_(pos)
        paged_decode.write_kv(
            entry["decl"],
            key=key[0, :, 0, :].unsqueeze(0).contiguous(),
            value=value[0, :, 0, :].unsqueeze(0).contiguous(),
            k_cache=st["k_cache"], v_cache=st["v_cache"],
            slot_mapping=entry["slot_1"], k_scales=st["k_scales"], v_scales=st["v_scales"],
        )
        pos += 1
        st["seq_len"] = pos
        entry["seqlens"].fill_(pos)
        st["q_buf"].copy_(query[:, :, 0, :])
        paged_decode.run(st["binding"])
    return st["out_buf"].unsqueeze(1), None


ALL_ATTENTION_FUNCTIONS.register("fi_prefill_v4", fi_prefill_fwd)
ALL_MASK_ATTENTION_FUNCTIONS.register("fi_prefill_v4", lambda **kwargs: None)
ALL_ATTENTION_FUNCTIONS.register("fi_live_v4", fi_live_fwd)
ALL_MASK_ATTENTION_FUNCTIONS.register("fi_live_v4", lambda **kwargs: None)
ALL_ATTENTION_FUNCTIONS.register("b12x_live_v4", b12x_live_fwd)
ALL_MASK_ATTENTION_FUNCTIONS.register("b12x_live_v4", lambda **kwargs: None)


class DummyDecodeLayer(ica.CascadeCacheLayer):
    def __init__(self, init_len: int):
        super().__init__()
        self._seq_len = int(init_len)
        self.is_initialized = True
        self.dtype = torch.bfloat16

    def update(self, key_states, value_states, cache_kwargs=None, **kwargs):
        self._seq_len += key_states.shape[-2]
        return key_states, value_states


class DummyDecodeCache(ica.Cache):
    def __init__(self, init_len: int, num_layers: int):
        super().__init__(layer_class_to_replicate=lambda: DummyDecodeLayer(init_len))
        self.layers = [DummyDecodeLayer(init_len) for _ in range(num_layers)]


def _init_b12x(H_q, H_kv, D):
    for d in range(torch.cuda.device_count()):
        dev = torch.device(f"cuda:{d}")
        sess = PreparationSession(device=dev, autotune=False)
        sess.__enter__()
        _B12X_SESSIONS[d] = sess
        with torch.cuda.device(dev):
            pt = torch.arange(MAX_FP4_PAGES, device=dev, dtype=torch.int32).view(1, MAX_FP4_PAGES)
            cu_q = torch.tensor([0, 1], device=dev, dtype=torch.int32)
            seqlens = torch.empty((1,), device=dev, dtype=torch.int32)
            slot_1 = torch.empty((1,), device=dev, dtype=torch.int64)
            for kv_dt in ("nvfp4_4o6k", "nvfp4_4o6kv"):
                caps = paged_decode.Caps(
                    device=dev, num_q_heads=H_q, num_kv_heads=H_kv,
                    head_dim_qk=D, head_dim_vo=D, page_size=PAGE_SIZE_FP4,
                    max_batch=1, max_q_per_req=1, kv_dtype=kv_dt,
                    window_left=-1, causal=True, has_sinks=False,
                )
                decl = paged_decode.plan(caps)
                sess.prepare((decl.request(name=f"s2_{kv_dt}_d{d}", prepare_call=lambda st: PreparedCall(run=lambda: None)),))
                scratch = [torch.empty(s.shape, dtype=s.dtype, device=dev) for s in decl.scratch_specs()]
                _B12X_DEV[(d, kv_dt)] = {
                    "decl": decl, "scratch": scratch, "page_table": pt, "cu_q": cu_q, "seqlens": seqlens, "slot_1": slot_1,
                }


def _close_b12x():
    for s in _B12X_SESSIONS.values():
        s.close()
    _B12X_SESSIONS.clear()
    _B12X_DEV.clear()


@torch.no_grad()
def run_decode_loop(model, tail, T_pre, cache_obj, vocab_size):
    logits_gpu = torch.empty((DEC_STEPS, vocab_size), device=model.lm_head.weight.device, dtype=torch.bfloat16)
    pos_buf = torch.empty((1, 1), device=tail.device, dtype=torch.long)
    for s in range(DEC_STEPS):
        pos_buf.fill_(T_pre + s)
        o = model(input_ids=tail[:, s : s + 1], past_key_values=cache_obj, position_ids=pos_buf, use_cache=True, logits_to_keep=1)
        logits_gpu[s] = o.logits[0, -1]
    sync_all()
    out = logits_gpu.float().cpu()
    del logits_gpu
    return out


@torch.no_grad()
def build_isocast_base(model, bf_cache, q_sb0_map, cfg):
    """Build packed IsoCast base state using exact `get_module_d_rot` & `should_use_stride` matching live decode."""
    H_kv = int(model.config.num_key_value_heads)
    D = int(getattr(model.config, "head_dim", None) or (model.config.hidden_size // model.config.num_attention_heads))
    buf_cap = cfg.sink_tokens + cfg.local_exact_tokens + cfg.super_block + 64
    base = {}
    for li, lyr in enumerate(model.model.layers):
        k_all = bf_cache.layers[li].keys
        v_all = bf_cache.layers[li].values
        dev = k_all.device
        T_k = k_all.shape[2]
        d_rot = ica.get_module_d_rot(lyr.self_attn, D)
        use_stride = ica.should_use_stride(D, d_rot, cfg)
        stride_m = (D // 64) if use_stride else 1
        signs = ica.get_rademacher(D, dev)
        w_d = ica.compute_phase_weights(lyr.self_attn, D, d_rot, cfg, dev) if cfg.phase_cluster else None
        far_span = max(0, ((T_k - 1 - cfg.local_exact_tokens - cfg.sink_tokens) // 512) * 512)
        lam_d, s_q, s_k = cik.compute_sb0_gauge_v3_cuda(
            k_all[:, :, 4:516, :].contiguous(), signs, q_sb0=q_sb0_map[li], d_rot=d_rot, stride_m=stride_m
        )
        paged_cells = cik.bisect_and_pack_paged_v3_cuda(
            k_all[:, :, 4 : 4 + far_span, :], v_all[:, :, 4 : 4 + far_span, :], signs,
            lam_d=lam_d, signs_k=s_k, w_d=w_d, lam_v=cfg.joint_kv_bisect_lam,
            phase_cluster=cfg.phase_cluster, stride_m=stride_m, extra_pages_per_req=2,
        )
        k_ex_buf = torch.empty((1, H_kv, buf_cap, D), device=dev, dtype=torch.bfloat16)
        v_ex_buf = torch.empty((1, H_kv, buf_cap, D), device=dev, dtype=torch.bfloat16)
        cik.transform_exact_v3_cuda(k_all[:, :, :4, :], v_all[:, :, :4, :], signs, s_k, k_ex_buf, v_ex_buf, 0, stride_m)
        tail_len = T_k - 4 - far_span
        if tail_len > 0:
            cik.transform_exact_v3_cuda(k_all[:, :, 4 + far_span :, :], v_all[:, :, 4 + far_span :, :], signs, s_k, k_ex_buf, v_ex_buf, 4, stride_m)
        base[li] = {
            "B": 1, "H_kv": H_kv, "D": D, "device": dev,
            "last_T_k": T_k, "far_span": far_span, "cells": paged_cells,
            "init_num_sb": int(paged_cells["num_sb"]),
            "init_v_ref_state": (paged_cells["v_ref_state"][0].clone(), int(paged_cells["v_ref_state"][1])),
            "k_ex_buf": k_ex_buf, "v_ex_buf": v_ex_buf,
            "tail_len": tail_len, "has_sink": True, "ex_is_raw": False,
            "lam_d": lam_d, "s_q": s_q, "s_k": s_k,
        }
    return base


def restore_isocast_preset(model, base):
    """Restore clean IsoCast state, reclaiming any extra SB pages appended by a prior preset's live closure."""
    sig = ica.CFG.sig()
    for li, lyr in enumerate(model.model.layers):
        bs = base[li]
        pc = bs["cells"]
        pool = pc["pool"]
        n0 = bs["init_num_sb"]
        cur_sb = int(pc["num_sb"])
        if cur_sb > n0:
            extra_pids = pc["page_table"][0, n0:cur_sb].tolist()
            pool.free_pages(extra_pids)
            pc["num_sb"] = n0
            pc["used_pages"] = bs["B"] * n0
            pc["num_cells_dev"].fill_(n0 * 16)
            pc["page_table"][:, n0:].zero_()
            pc["v_ref_state"] = (bs["init_v_ref_state"][0].clone(), bs["init_v_ref_state"][1])
        lyr.self_attn._ic_cell_cache = {
            "B": bs["B"], "H_kv": bs["H_kv"], "D": bs["D"], "device": bs["device"],
            "cfg_sig": sig, "key_fp": None,
            "last_T_k": bs["last_T_k"], "far_span": bs["far_span"], "cells": pc,
            "k_ex_buf": bs["k_ex_buf"].clone(), "v_ex_buf": bs["v_ex_buf"].clone(),
            "tail_len": bs["tail_len"], "has_sink": True, "ex_is_raw": False,
            "lam_d": bs["lam_d"], "s_q": bs["s_q"], "s_k": bs["s_k"],
            "q_sq_sum": None, "q_sq_cnt": 0, "pack_done_event": None,
        }


@torch.no_grad()
def eval_span(model, seq_ids, H_q, H_kv, D, include_diagnostics: bool):
    global _CAPTURE_Q_SB0
    L = seq_ids.shape[1]
    T_pre = L - DEC_STEPS
    prefix = seq_ids[:, :T_pre]
    tail = seq_ids[:, T_pre:]
    vocab_size = model.config.vocab_size
    num_layers = len(model.model.layers)

    # Shared O(L) StaticBF16Cache prefill (zero quadratic DynamicCache cat!)
    _CAPTURE_Q_SB0 = {}
    model.config._attn_implementation = "fi_prefill_v4"
    bf_cache = StaticBF16Cache(num_layers, T_pre)
    if T_pre <= 32768:
        _ = model(input_ids=prefix, past_key_values=bf_cache, use_cache=True, logits_to_keep=1)
    else:
        for cs in range(0, T_pre, CHUNK_SIZE):
            ce = min(T_pre, cs + CHUNK_SIZE)
            pos = torch.arange(cs, ce, device=prefix.device, dtype=torch.long).unsqueeze(0)
            _ = model(input_ids=prefix[:, cs:ce], past_key_values=bf_cache, position_ids=pos, use_cache=True, logits_to_keep=1)
    sync_all()
    q_sb0_map = dict(_CAPTURE_Q_SB0)
    _CAPTURE_Q_SB0 = None

    tgt = tail[0, 1:].cpu()
    npages_fi = (L + PAGE_SIZE_FI - 1) // PAGE_SIZE_FI
    init_far_end = 4 + max(0, ((T_pre - 1 - 128 - 4) // 512) * 512)
    end_far_end = 4 + max(0, (((L - 1) - 1 - 128 - 4) // 512) * 512)
    crossed_sb = (end_far_end > init_far_end)
    metrics = {"crossed_sb": crossed_sb, "init_tail": T_pre - init_far_end}

    def _score(logits, bf_ref=None):
        assert torch.isfinite(logits).all()
        nll = F.cross_entropy(logits[:-1], tgt).item()
        ppl = math.exp(nll)
        if bf_ref is None:
            return {"nll": nll, "ppl": ppl, "dppl": 0.0, "kl": 0.0, "top1": 100.0}
        kl = F.kl_div(F.log_softmax(logits[:-1], dim=-1), bf_ref["p"], reduction="batchmean").item()
        t1 = (logits[:-1].argmax(dim=-1) == bf_ref["top1"]).float().mean().item() * 100.0
        return {"nll": nll, "ppl": ppl, "dppl": ppl - bf_ref["ppl"], "kl": kl, "top1": t1}

    fi_modes = ("bf16", "fp8_th", "mw_fp8_th", "mw_nvfp4_4o6k", "mw_nvfp4_4o6kv", "mw_nvfp4_s6") if include_diagnostics else ("bf16", "fp8_th")
    bf_ref = None
    for fi_mode in fi_modes:
        st_map = {}
        for li in range(num_layers):
            k_all = bf_cache.layers[li].keys
            v_all = bf_cache.layers[li].values
            dev = k_all.device
            if fi_mode == "fp8_th":
                kp = torch.empty((npages_fi, H_kv, PAGE_SIZE_FI, D), device=dev, dtype=torch.float8_e4m3fn)
                vp = torch.empty((npages_fi, H_kv, PAGE_SIZE_FI, D), device=dev, dtype=torch.float8_e4m3fn)
                ks = torch.ones((npages_fi, H_kv, PAGE_SIZE_FI), device=dev, dtype=torch.float32)
                vs = torch.ones((npages_fi, H_kv, PAGE_SIZE_FI), device=dev, dtype=torch.float32)
                append_paged_hnd(k_all, v_all, kp, vp, ks, vs, 0, 2)
                st_map[li] = {"k_pool": kp, "v_pool": vp, "k_sf": ks, "v_sf": vs, "seq_len": T_pre}
            else:
                kp = torch.empty((npages_fi, H_kv, PAGE_SIZE_FI, D), device=dev, dtype=torch.bfloat16)
                vp = torch.empty((npages_fi, H_kv, PAGE_SIZE_FI, D), device=dev, dtype=torch.bfloat16)
                if fi_mode == "bf16":
                    append_paged_hnd(k_all, v_all, kp, vp, None, None, 0, 0)
                elif fi_mode == "mw_fp8_th":
                    with torch.cuda.device(dev):
                        _mw_fp8_th_roundtrip_kernel[(T_pre, H_kv)](
                            k_all, v_all, kp, vp,
                            k_all.stride(1), k_all.stride(2), v_all.stride(1), v_all.stride(2),
                            kp.stride(0), kp.stride(1), kp.stride(2),
                            0, init_far_end, PAGE_SIZE=PAGE_SIZE_FI, D=D, num_warps=4,
                        )
                elif fi_mode in ("mw_nvfp4_4o6k", "mw_nvfp4_4o6kv"):
                    kv_dt = "nvfp4_4o6k" if fi_mode == "mw_nvfp4_4o6k" else "nvfp4_4o6kv"
                    append_paged_hnd(k_all[:, :, :4, :], v_all[:, :, :4, :], kp, vp, None, None, 0, 0)
                    n_far = init_far_end - 4
                    if n_far > 0:
                        entry = _B12X_DEV[(dev.index, kv_dt)]
                        np_f = (n_far + PAGE_SIZE_FP4 - 1) // PAGE_SIZE_FP4
                        with torch.cuda.device(dev):
                            kc = torch.zeros((np_f, PAGE_SIZE_FP4, H_kv, D // 2), device=dev, dtype=torch.uint8)
                            vc = torch.zeros((np_f, PAGE_SIZE_FP4, H_kv, D // 2), device=dev, dtype=torch.uint8)
                            ks = torch.zeros((np_f, PAGE_SIZE_FP4, H_kv, D // 16), device=dev, dtype=torch.uint8)
                            vs = torch.zeros((np_f, PAGE_SIZE_FP4, H_kv, D // 16), device=dev, dtype=torch.uint8)
                            slots = torch.arange(n_far, device=dev, dtype=torch.int64)
                            paged_decode.write_kv(
                                entry["decl"],
                                key=k_all[0, :, 4:init_far_end, :].transpose(0, 1).contiguous(),
                                value=v_all[0, :, 4:init_far_end, :].transpose(0, 1).contiguous(),
                                k_cache=kc, v_cache=vc, slot_mapping=slots, k_scales=ks, v_scales=vs,
                            )
                            kq = dequant_b12x_nvfp4_to_bf16(kc, ks, n_far)
                            vq = dequant_b12x_nvfp4_to_bf16(vc, vs, n_far)
                            append_paged_hnd(kq, vq, kp, vp, None, None, 4, 0)
                    append_paged_hnd(k_all[:, :, init_far_end:T_pre, :], v_all[:, :, init_far_end:T_pre, :], kp, vp, None, None, init_far_end, 0)
                elif fi_mode == "mw_nvfp4_s6":
                    append_paged_hnd(k_all[:, :, :4, :], v_all[:, :, :4, :], kp, vp, None, None, 0, 0)
                    if init_far_end > 4:
                        kq = quant_dequant_s6_nvfp4_bf16(k_all[:, :, 4:init_far_end, :])
                        vq = quant_dequant_s6_nvfp4_bf16(v_all[:, :, 4:init_far_end, :])
                        append_paged_hnd(kq, vq, kp, vp, None, None, 4, 0)
                    append_paged_hnd(k_all[:, :, init_far_end:T_pre, :], v_all[:, :, init_far_end:T_pre, :], kp, vp, None, None, init_far_end, 0)
                st_map[li] = {"k_pool": kp, "v_pool": vp, "seq_len": T_pre, "far_end": init_far_end, "H_kv": H_kv, "D": D}

        _FI_ACTIVE.update({"mode": fi_mode, "state": st_map, "H_q": H_q, "H_kv": H_kv, "D": D})
        model.config._attn_implementation = "fi_live_v4"
        logits = run_decode_loop(model, tail, T_pre, DummyDecodeCache(T_pre, num_layers), vocab_size)
        _FI_ACTIVE["state"] = {}
        del st_map
        gc.collect(); torch.cuda.empty_cache()
        if fi_mode == "bf16":
            sc = _score(logits)
            bf_ref = {"ppl": sc["ppl"], "p": F.softmax(logits[:-1], dim=-1), "top1": logits[:-1].argmax(dim=-1)}
            metrics["bf16"] = sc
        else:
            metrics[fi_mode] = _score(logits, bf_ref)

    # Native all-token b12x NVFP4 (using each layer's true attn.scaling!)
    npages_fp4 = (L + PAGE_SIZE_FP4 - 1) // PAGE_SIZE_FP4
    for kv_dt in ("nvfp4_4o6k", "nvfp4_4o6kv"):
        fp4_st = {}
        for li in range(num_layers):
            k_all = bf_cache.layers[li].keys[0].transpose(0, 1).contiguous()
            v_all = bf_cache.layers[li].values[0].transpose(0, 1).contiguous()
            dev = k_all.device
            sm_sc = float(getattr(model.model.layers[li].self_attn, "scaling", D ** -0.5))
            entry = _B12X_DEV[(dev.index, kv_dt)]
            with torch.cuda.device(dev):
                kc = torch.zeros((npages_fp4, PAGE_SIZE_FP4, H_kv, D // 2), device=dev, dtype=torch.uint8)
                vc = torch.zeros((npages_fp4, PAGE_SIZE_FP4, H_kv, D // 2), device=dev, dtype=torch.uint8)
                ks = torch.zeros((npages_fp4, PAGE_SIZE_FP4, H_kv, D // 16), device=dev, dtype=torch.uint8)
                vs = torch.zeros((npages_fp4, PAGE_SIZE_FP4, H_kv, D // 16), device=dev, dtype=torch.uint8)
                slots = torch.arange(T_pre, device=dev, dtype=torch.int64)
                paged_decode.write_kv(entry["decl"], key=k_all, value=v_all, k_cache=kc, v_cache=vc, slot_mapping=slots, k_scales=ks, v_scales=vs)
                q_buf = torch.empty((1, H_q, D), device=dev, dtype=torch.bfloat16)
                out_buf = torch.empty((1, H_q, D), device=dev, dtype=torch.bfloat16)
                binding = paged_decode.bind(
                    entry["decl"], scratch=entry["scratch"], q=q_buf,
                    k_cache=kc, k_scales=ks, v_cache=vc, v_scales=vs, output=out_buf,
                    page_table=entry["page_table"][:, :npages_fp4], cache_seqlens=entry["seqlens"],
                    cu_seqlens_q=entry["cu_q"], softmax_scale=sm_sc,
                )
            fp4_st[li] = {"k_cache": kc, "v_cache": vc, "k_scales": ks, "v_scales": vs, "q_buf": q_buf, "out_buf": out_buf, "binding": binding, "seq_len": T_pre}
        _NVFP4_ACTIVE.update({"kv_dtype": kv_dt, "state": fp4_st})
        model.config._attn_implementation = "b12x_live_v4"
        logits = run_decode_loop(model, tail, T_pre, DummyDecodeCache(T_pre, num_layers), vocab_size)
        _NVFP4_ACTIVE["state"] = {}
        del fp4_st
        gc.collect(); torch.cuda.empty_cache()
        metrics[kv_dt] = _score(logits, bf_ref)

    # IsoCast v3 presets (ceiling + accurate + balanced + fast)
    ica.CFG.set_preset("balanced")
    ic_base = build_isocast_base(model, bf_cache, q_sb0_map, ica.CFG)
    del bf_cache, q_sb0_map
    gc.collect(); torch.cuda.empty_cache()

    model.config._attn_implementation = "isometric_cascade"
    ic_runs = [("ic_ceil", "ceiling"), ("ic_acc", "accurate"), ("ic_bal", "balanced"), ("ic_fast", "fast")] if include_diagnostics else [("ic_acc", "accurate"), ("ic_bal", "balanced"), ("ic_fast", "fast")]
    for key, preset_name in ic_runs:
        ica.CFG.set_preset(preset_name)
        restore_isocast_preset(model, ic_base)
        logits = run_decode_loop(model, tail, T_pre, DummyDecodeCache(T_pre, num_layers), vocab_size)
        metrics[key] = _score(logits, bf_ref)

    for lyr in model.model.layers:
        lyr.self_attn._ic_cell_cache = None
    del ic_base
    gc.collect(); torch.cuda.empty_cache()
    return metrics


def mean_se(vals):
    m = sum(vals) / len(vals)
    if len(vals) <= 1:
        return m, 0.0
    return m, math.sqrt(sum((x - m) ** 2 for x in vals) / (len(vals) - 1) / len(vals))


def _default_json_path(model_name: str, stage_tag: str) -> str:
    slug = model_name.split("/")[-1].lower().replace("-", "_").replace(".", "_")
    return os.path.join("results", f"{slug}_{stage_tag}.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--start-offset", type=int, default=2500000)
    ap.add_argument("--lengths", default="", help="Optional comma-separated lengths override (e.g. 131072,262144)")
    ap.add_argument("--n-docs", default="", help="Optional comma-separated doc counts matching --lengths (e.g. 6,6)")
    ap.add_argument("--no-diagnostics", action="store_true", help="Run only core 3x3 methods (omit MW-* and eps=0 controls)")
    ap.add_argument("--json-out", default="auto", help="JSON output path (default: results/<model>_stage2_accuracy.json; pass '' to disable)")
    args = ap.parse_args()
    inc_diag = not args.no_diagnostics
    json_path = _default_json_path(args.model, "stage2_accuracy") if args.json_out == "auto" else args.json_out

    if args.lengths:
        ls = [int(x) for x in args.lengths.split(",")]
        ns = [int(x) for x in args.n_docs.split(",")] if args.n_docs else [2] * len(ls)
        assert len(ls) == len(ns), "--lengths and --n-docs must have the same number of entries"
        eval_plan = list(zip(ls, ns))
    else:
        eval_plan = list(EVAL_PLAN)

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="balanced", local_files_only=True
    ).eval()
    ica.prepare_isocast_model(model)
    H_q = int(model.config.num_attention_heads)
    H_kv = int(model.config.num_key_value_heads)
    D = int(getattr(model.config, "head_dim", None) or (model.config.hidden_size // H_q))

    tot_needed = sum(L * n for L, n in eval_plan)
    pool = load_disjoint_unseen_pool(tok, start_offset=args.start_offset, needed=tot_needed)

    methods = [
        ("bf16", "BF16 Exact"),
        ("fp8_th", "FI-FP8-TH"),
        *( [("mw_fp8_th", "MW-FP8-TH*")] if inc_diag else [] ),
        ("nvfp4_4o6k", "b12x NVFP4-4k"),
        ("nvfp4_4o6kv", "b12x NVFP4-4kv"),
        *( [("mw_nvfp4_4o6k", "MW-NVFP4-4k*"), ("mw_nvfp4_4o6kv", "MW-NVFP4-4kv*"), ("mw_nvfp4_s6", "MW-NVFP4-s6*"), ("ic_ceil", "IsoCast eps=0")] if inc_diag else [] ),
        ("ic_acc", "IsoCast acc"),
        ("ic_bal", "IsoCast bal"),
        ("ic_fast", "IsoCast fast"),
    ]

    tot_spans = sum(n for _, n in eval_plan)
    print(f"=== TABLE 1 (Live Accuracy — Stratified Mod-512 Offsets): {args.model} ===", flush=True)
    print(f"{tot_spans} disjoint unseen spans (offset={args.start_offset:,}, 63 scored transitions/span = {tot_spans*63:,} total), stratified mod-512 offsets {STRATIFIED_OFFSETS}.", flush=True)
    if inc_diag:
        print("* = Matched-Window diagnostic control (exact BF16 4 sinks + live IsoCast local window, repacked on exact SB-closure step).", flush=True)
    print(f"{'Len':>5s} {'N':>2s} {'SBx':>3s} | {'Method':<15s} | {'BF16 PPL':>8s} | {'dPPL (mean+/-SE)':>17s} | {'KL (mean+/-SE)':>20s} | {'Top-1 (mean+/-SE)':>17s}", flush=True)
    print("-" * 102, flush=True)

    json_out = {"model": args.model, "start_offset": args.start_offset, "offsets": STRATIFIED_OFFSETS, "results": []}
    try:
        _init_b12x(H_q, H_kv, D)
        cur = 0
        for L, n_docs in eval_plan:
            per_m = {k: [] for k, _ in methods}
            n_crossed = 0
            for di in range(n_docs):
                off = STRATIFIED_OFFSETS[di % len(STRATIFIED_OFFSETS)]
                L_eff = L - off
                seq = pool[cur : cur + L_eff].unsqueeze(0).to("cuda:0")
                cur += L
                res = eval_span(model, seq, H_q, H_kv, D, include_diagnostics=inc_diag)
                if res["crossed_sb"]:
                    n_crossed += 1
                for k, _ in methods:
                    per_m[k].append(res[k])

            bf_ppl, _ = mean_se([x["ppl"] for x in per_m["bf16"]])
            len_rec = {"L": L, "n_docs": n_docs, "sb_closures": n_crossed, "bf16_ppl": bf_ppl, "methods": {}}
            for idx, (k, label) in enumerate(methods):
                dp_m, dp_se = mean_se([x["dppl"] for x in per_m[k]])
                kl_m, kl_se = mean_se([x["kl"] for x in per_m[k]])
                t1_m, t1_se = mean_se([x["top1"] for x in per_m[k]])
                len_rec["methods"][k] = {"label": label, "dppl_mean": dp_m, "dppl_se": dp_se, "kl_mean": kl_m, "kl_se": kl_se, "top1_mean": t1_m, "top1_se": t1_se}
                if idx == 0:
                    print(f"{L//1024:4d}K {n_docs:2d} {n_crossed:3d} | {label:<15s} | {bf_ppl:8.4f} | {'0.0000':>17s} | {'0.00e+00':>20s} | {'100.00%':>17s}", flush=True)
                else:
                    print(
                        f"{'':5s} {'':2s} {'':3s} | {label:<15s} | {'':8s} | {dp_m:+7.4f}+/-{dp_se:.4f} | "
                        f"{kl_m:8.2e}+/-{kl_se:7.2e} | {t1_m:6.2f}%+/-{t1_se:5.2f}%",
                        flush=True,
                    )
            json_out["results"].append(len_rec)
            print("-" * 102, flush=True)
    finally:
        _close_b12x()

    if json_path:
        os.makedirs(os.path.dirname(json_path) or ".", exist_ok=True)
        with open(json_path, "w") as f:
            json.dump(json_out, f, indent=2)
        print(f"Saved JSON results to {json_path}", flush=True)
    print(f"Stage 2 (Live Accuracy) complete in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
