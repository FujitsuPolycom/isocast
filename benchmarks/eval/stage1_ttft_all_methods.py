"""
Stage 1 — Full TTFT + Peak/Steady VRAM Across ALL 5 Methods
End-to-end multi-layer FlashInfer prefill + KV cache build benchmark across L in {8K..256K}:
  1. FI-BF16               (512 B/tok)
  2. FI-FP8-TH             (264 B/tok, 1-launch fused Triton quant+append)
  3. b12x NVFP4-4o6k       (144 B/tok, public paged_decode.write_kv, persistent PreparationSession)
  4. b12x NVFP4-4o6kv      (144 B/tok, public paged_decode.write_kv)
  5. IsoCast v3 DirectPool (150.25 B/tok packed + ExactTailPool, zero-copy bisect_and_pack_paged_v3_cuda)

Symmetric & Audit-Clean Design:
  - At L <= 32768 (single-pass prefill), ALL 4 compressed methods (`fp8_th`, `nvfp4_4o6k`, `nvfp4_4o6kv`,
    `isocast`) drop the temporary BF16 layer KV immediately inside `update()` (matching real serving!).
  - At L >= 65536 (8K chunked BF16 prefill), all 5 methods share the identical O(L) StaticBF16ScratchCache
    shadow buffer during prefill (explicitly disclosed in Peak GiB footnote).
  - Measures true `Pack/Write ms` for EVERY compressed method using per-layer CUDA events (never misleading 0.0!).
  - Steady KV+WS GiB includes FULL allocated pools + ExactTailPool + raw_tail + `num_gpus * workspace` for ALL 5
    methods (including FI-BF16's 128 MiB/GPU FlashInfer decode workspace!).
  - Uses `ica.get_module_d_rot` and `ica.should_use_stride` cleanly for full-RoPE & partial-RoPE portability.
  - Emits optional `--json-out` for automated report auditing.
"""
import argparse
import gc
import json
import os
import subprocess
import sys
import time
from env_utils import get_multihop_corpus_path, setup_paths

setup_paths(need_b12x=True)

import torch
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
LENGTHS = [8192, 16384, 32768, 65536, 131072, 262144]
PAGE_SIZE_FP4 = 128

_CAPTURE_Q_SB0 = None
_SLOTS_CACHE = {}


def _get_slots(dev: torch.device, L: int) -> torch.Tensor:
    key = (dev.index, int(L))
    t = _SLOTS_CACHE.get(key)
    if t is None:
        t = torch.arange(L, device=dev, dtype=torch.int64)
        _SLOTS_CACHE[key] = t
    return t


def _query_gpu_telemetry():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,clocks.gr,clocks.mem,temperature.gpu,power.draw,power.limit", "--format=csv,noheader"],
            text=True, timeout=5,
        )
        return [line.strip() for line in out.strip().splitlines() if line.strip()]
    except Exception:
        return []


@torch.no_grad()
def presoak_gpus(seconds: float):
    if seconds <= 0:
        return
    devs = [torch.device(f"cuda:{d}") for d in range(torch.cuda.device_count())]
    mats = [(torch.randn((4096, 4096), device=d, dtype=torch.bfloat16), torch.randn((4096, 4096), device=d, dtype=torch.bfloat16)) for d in devs]
    t0 = time.perf_counter()
    print(f"Pre-soaking {len(devs)} GPU(s) for {seconds:.0f}s to stabilize clocks & thermals...", flush=True)
    while time.perf_counter() - t0 < seconds:
        for (a, b), d in zip(mats, devs):
            with torch.cuda.device(d):
                _ = a @ b
        for d in devs:
            torch.cuda.synchronize(d)
    del mats
    gc.collect(); torch.cuda.empty_cache()
    print(f"Post-soak GPU telemetry: {_query_gpu_telemetry()}", flush=True)


def _default_json_path(model_name: str, stage_tag: str) -> str:
    slug = model_name.split("/")[-1].lower().replace("-", "_").replace(".", "_")
    return os.path.join("results", f"{slug}_{stage_tag}.json")


@triton.jit
def _quant_fp8_th_prefill_kernel(
    K_in, V_in, K_out, V_out, K_sf, V_sf,
    s_kih, s_kit, s_vih, s_vit, s_oh, s_ot, s_sfh,
    start_pos, D: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    pos = t + start_pos
    d = tl.arange(0, D).to(tl.int64)
    kf = tl.load(K_in + h * s_kih + t * s_kit + d).to(tl.float32)
    vf = tl.load(V_in + h * s_vih + t * s_vit + d).to(tl.float32)
    ks = tl.maximum(tl.max(tl.abs(kf)) / 448.0, 1e-6)
    vs = tl.maximum(tl.max(tl.abs(vf)) / 448.0, 1e-6)
    kq = tl.minimum(tl.maximum(kf / ks, -448.0), 448.0).to(tl.float8e4nv)
    vq = tl.minimum(tl.maximum(vf / vs, -448.0), 448.0).to(tl.float8e4nv)
    tl.store(K_out + h * s_oh + pos * s_ot + d, kq)
    tl.store(V_out + h * s_oh + pos * s_ot + d, vq)
    tl.store(K_sf + h * s_sfh + pos, ks)
    tl.store(V_sf + h * s_sfh + pos, vs)


def fi_causal_prefill_forward(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    if _CAPTURE_Q_SB0 is not None:
        li = module.layer_idx
        if li not in _CAPTURE_Q_SB0 and key.shape[2] == query.shape[2] and query.shape[2] >= 516:
            _CAPTURE_Q_SB0[li] = query[:, :, 4:516, :].detach().contiguous().clone()
    with torch.cuda.device(query.device):
        out = flashinfer.single_prefill_with_kv_cache(
            query[0].transpose(0, 1).contiguous(),
            key[0].contiguous(),
            value[0].contiguous(),
            causal=True,
            kv_layout="HND",
            sm_scale=scaling,
        )
    return out.unsqueeze(0), None


ALL_ATTENTION_FUNCTIONS.register("fi_prefill_causal", fi_causal_prefill_forward)
ALL_MASK_ATTENTION_FUNCTIONS.register("fi_prefill_causal", lambda **kwargs: None)


class StaticPrefillScratchLayer(CacheLayerMixin):
    is_sliding = False

    def __init__(self, layer_idx: int, total_len: int, mode: str, drop_single_pass: bool, b12x_decls: dict, ic_ctx: dict):
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.total_len = int(total_len)
        self.mode = mode  # "bf16", "fp8_th", "nvfp4_4o6k", "nvfp4_4o6kv", "isocast"
        self.drop_single_pass = bool(drop_single_pass)
        self.b12x_decls = b12x_decls
        self.ic_ctx = ic_ctx
        self._seq_len = 0
        self.keys = None
        self.values = None
        self.k_fp8 = self.v_fp8 = self.k_sf = self.v_sf = None
        self.kc_fp4 = self.vc_fp4 = self.ks_fp4 = self.vs_fp4 = None
        self.ic_packed = None
        self.pack_events = []  # list of (start_event, end_event) for exact Pack/Write timing

    def _pack_isocast_full(self, k_all: torch.Tensor, v_all: torch.Tensor):
        ctx = self.ic_ctx
        cfg = ctx["cfg"]
        attn = ctx["model"].model.layers[self.layer_idx].self_attn
        _, H_kv, L, D = k_all.shape
        dev = k_all.device
        d_rot = ica.get_module_d_rot(attn, D)
        use_stride = ica.should_use_stride(D, d_rot, cfg)
        stride_m = (D // 64) if use_stride else 1
        signs = ica.get_rademacher(D, dev)
        w_d = ica.compute_phase_weights(attn, D, d_rot, cfg, dev) if cfg.phase_cluster else None
        far_span = max(0, ((L - 1 - cfg.local_exact_tokens - cfg.sink_tokens) // 512) * 512)
        num_sb = far_span // 512
        buf_cap = cfg.sink_tokens + cfg.local_exact_tokens + cfg.super_block + 64
        raw_cap = cfg.local_exact_tokens + cfg.super_block + 64
        # Pre-allocate exact output pools BEFORE e0.record() (100% symmetric with _pack_fp8_full & _pack_nvfp4_full,
        # and allocates exact num_sb pages with zero spare unused page!).
        pool = cik.PagedIsoCastPool(num_pages=max(1, num_sb), H_kv=H_kv, D=D, device=dev, allow_grow=False)
        page_table = torch.arange(num_sb, device=dev, dtype=torch.int32).view(1, num_sb) if num_sb > 0 else None
        k_ex = torch.empty((1, H_kv, buf_cap, D), device=dev, dtype=torch.bfloat16)
        v_ex = torch.empty((1, H_kv, buf_cap, D), device=dev, dtype=torch.bfloat16)
        raw_k = torch.empty((1, H_kv, raw_cap, D), device=dev, dtype=torch.bfloat16)
        raw_v = torch.empty((1, H_kv, raw_cap, D), device=dev, dtype=torch.bfloat16)
        q_sb0 = _CAPTURE_Q_SB0.get(self.layer_idx) if _CAPTURE_Q_SB0 is not None else None
        with torch.cuda.device(dev):
            e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            lam_d, s_q, s_k = cik.compute_sb0_gauge_v3_cuda(
                k_all[:, :, 4:516, :], signs,
                q_sb0=q_sb0, d_rot=d_rot, stride_m=stride_m,
            )
            if num_sb > 0:
                cik.bisect_and_pack_v3_cuda(
                    k_all[:, :, 4 : 4 + far_span, :], v_all[:, :, 4 : 4 + far_span, :], signs,
                    lam_d=lam_d, signs_k=s_k, w_d=w_d,
                    lam_v=cfg.joint_kv_bisect_lam, phase_cluster=cfg.phase_cluster,
                    stride_m=stride_m, pool=pool, page_table=page_table, page_off=0,
                )
            cik.transform_exact_v3_cuda(k_all[:, :, :4, :], v_all[:, :, :4, :], signs, s_k, k_ex, v_ex, 0, stride_m)
            tail_len = L - 4 - far_span
            if tail_len > 0:
                cik.transform_exact_v3_cuda(k_all[:, :, 4 + far_span :, :], v_all[:, :, 4 + far_span :, :], signs, s_k, k_ex, v_ex, 4, stride_m)
                raw_k[:, :, :tail_len, :].copy_(k_all[:, :, 4 + far_span :, :])
                raw_v[:, :, :tail_len, :].copy_(v_all[:, :, 4 + far_span :, :])
            e1.record()
        self.pack_events.append((e0, e1))
        self.ic_packed = (pool, k_ex, v_ex, raw_k, raw_v, s_q, s_k)

    def _pack_fp8_full(self, k_all: torch.Tensor, v_all: torch.Tensor):
        _, H_kv, L, D = k_all.shape
        dev = k_all.device
        self.k_fp8 = torch.empty((1, H_kv, L, D), device=dev, dtype=torch.float8_e4m3fn)
        self.v_fp8 = torch.empty((1, H_kv, L, D), device=dev, dtype=torch.float8_e4m3fn)
        self.k_sf = torch.empty((1, H_kv, L), device=dev, dtype=torch.float32)
        self.v_sf = torch.empty((1, H_kv, L), device=dev, dtype=torch.float32)
        with torch.cuda.device(dev):
            e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            _quant_fp8_th_prefill_kernel[(L, H_kv)](
                k_all, v_all, self.k_fp8, self.v_fp8, self.k_sf, self.v_sf,
                k_all.stride(1), k_all.stride(2),
                v_all.stride(1), v_all.stride(2),
                self.k_fp8.stride(1), self.k_fp8.stride(2), self.k_sf.stride(1),
                0, D=D, num_warps=4,
            )
            e1.record()
        self.pack_events.append((e0, e1))

    def _pack_nvfp4_full(self, k_all: torch.Tensor, v_all: torch.Tensor):
        _, H_kv, L, D = k_all.shape
        dev = k_all.device
        npages = (L + PAGE_SIZE_FP4 - 1) // PAGE_SIZE_FP4
        self.kc_fp4 = torch.empty((npages, PAGE_SIZE_FP4, H_kv, D // 2), device=dev, dtype=torch.uint8)
        self.vc_fp4 = torch.empty((npages, PAGE_SIZE_FP4, H_kv, D // 2), device=dev, dtype=torch.uint8)
        self.ks_fp4 = torch.empty((npages, PAGE_SIZE_FP4, H_kv, D // 16), device=dev, dtype=torch.uint8)
        self.vs_fp4 = torch.empty((npages, PAGE_SIZE_FP4, H_kv, D // 16), device=dev, dtype=torch.uint8)
        decl = self.b12x_decls[(dev.index, self.mode)]
        need_contig = ((D * 2) % 16 != 0)
        k_nhd = k_all[0].transpose(0, 1).contiguous() if need_contig else k_all[0].transpose(0, 1)
        v_nhd = v_all[0].transpose(0, 1).contiguous() if need_contig else v_all[0].transpose(0, 1)
        slots = _get_slots(dev, L)
        with torch.cuda.device(dev):
            e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            paged_decode.write_kv(
                decl, key=k_nhd, value=v_nhd,
                k_cache=self.kc_fp4, v_cache=self.vc_fp4,
                slot_mapping=slots, k_scales=self.ks_fp4, v_scales=self.vs_fp4,
            )
            e1.record()
        self.pack_events.append((e0, e1))

    def _pack_compressed_full(self, k_all: torch.Tensor, v_all: torch.Tensor):
        if self.mode == "fp8_th":
            self._pack_fp8_full(k_all, v_all)
        elif self.mode in ("nvfp4_4o6k", "nvfp4_4o6kv"):
            self._pack_nvfp4_full(k_all, v_all)
        elif self.mode == "isocast":
            self._pack_isocast_full(k_all, v_all)

    def lazy_initialization(self, key_states: torch.Tensor, value_states=None):
        _, H_kv, T_new, D = key_states.shape
        dev = key_states.device
        self.dtype = key_states.dtype
        self.device = dev
        # Single-pass (L <= 32K): ALL compressed modes skip persistent BF16 scratch symmetrically.
        # Chunked (L >= 64K): ALL compressed modes hold ONLY the identical BF16 shadow cache during prefill,
        # then pack-and-drop BF16 per layer in the exact same post-prefill loop (symmetric Peak GiB & GPU scheduling!).
        if not (self.drop_single_pass and self.mode != "bf16" and T_new == self.total_len):
            self.keys = torch.empty((1, H_kv, self.total_len, D), device=dev, dtype=torch.bfloat16)
            self.values = torch.empty((1, H_kv, self.total_len, D), device=dev, dtype=torch.bfloat16)
        self.is_initialized = True

    def update(self, key_states, value_states, *args, **kwargs):
        if not self.is_initialized:
            self.lazy_initialization(key_states)
        _, H_kv, T_new, D = key_states.shape
        s = self._seq_len
        e = s + T_new
        if self.keys is not None:
            self.keys[:, :, s:e, :] = key_states
            self.values[:, :, s:e, :] = value_states
        elif self.mode == "isocast":
            # Defer single-pass IsoCast pack until right after attention (once _CAPTURE_Q_SB0 is populated).
            self._single_pass_kv = (key_states, value_states)
        elif self.mode in ("fp8_th", "nvfp4_4o6k", "nvfp4_4o6kv"):
            # Single-pass FP8 / NVFP4 packs & drops BF16 immediately per layer inside update().
            self._pack_compressed_full(key_states, value_states)
        self._seq_len = e
        if self.keys is not None:
            return self.keys[:, :, :e, :], self.values[:, :, :e, :]
        return key_states, value_states

    def get_seq_length(self) -> int:
        return self._seq_len

    def get_max_length(self) -> int:
        return self.total_len

    def get_mask_sizes(self, query_length: int) -> tuple[int, int]:
        return self._seq_len + query_length, 0

    def get_max_cache_shape(self) -> int:
        return self.total_len


class StaticPrefillScratchCache(Cache):
    def __init__(self, num_layers: int, total_len: int, mode: str, drop_single_pass: bool, b12x_decls: dict, ic_ctx: dict):
        super().__init__(
            layer_class_to_replicate=lambda: StaticPrefillScratchLayer(0, total_len, mode, drop_single_pass, b12x_decls, ic_ctx)
        )
        self.layers = [
            StaticPrefillScratchLayer(li, total_len, mode, drop_single_pass, b12x_decls, ic_ctx)
            for li in range(num_layers)
        ]


def sync_all():
    for d in range(torch.cuda.device_count()):
        torch.cuda.synchronize(d)


def reset_peaks():
    for d in range(torch.cuda.device_count()):
        torch.cuda.reset_peak_memory_stats(d)


def total_peak_gib():
    return sum(torch.cuda.max_memory_allocated(d) for d in range(torch.cuda.device_count())) / (1024 ** 3)


def load_prompt(tok, L):
    corpus = json.load(open(get_multihop_corpus_path()))
    ids = []
    for art in corpus:
        txt = f"\n\n### {art.get('title', '')}\n{art.get('body', '')}"
        ids.extend(tok.encode(txt, add_special_tokens=(len(ids) == 0)))
        if len(ids) >= L:
            break
    assert len(ids) >= L
    return torch.tensor(ids[:L], dtype=torch.long)


@torch.no_grad()
def run_prefill(model, ids, mode, cfg, b12x_decls, b12x_scratch_bytes_per_gpu):
    global _CAPTURE_Q_SB0
    L = ids.shape[1]
    num_layers = len(model.model.layers)
    num_gpus = torch.cuda.device_count()
    H_q = int(model.config.num_attention_heads)
    H_kv = int(model.config.num_key_value_heads)
    D = int(getattr(model.config, "head_dim", None) or (model.config.hidden_size // H_q))
    single_pass = (L <= 32768)
    drop_bf = single_pass and (mode != "bf16")

    _CAPTURE_Q_SB0 = {} if mode == "isocast" else None
    ic_ctx = {"model": model, "cfg": cfg}
    cache = StaticPrefillScratchCache(num_layers, L, mode, drop_bf, b12x_decls, ic_ctx)
    model.config._attn_implementation = "fi_prefill_causal"

    # For single-pass IsoCast, attach a lightweight per-layer post-attention hook to pack & free BF16 KV immediately
    # after FlashInfer prefill finishes for that layer (symmetric with FP8/NVFP4 per-layer single-pass memory!).
    hooks = []
    if mode == "isocast" and single_pass:
        def _make_post_hook(li):
            def _post(mod, inp, out):
                lyr_c = cache.layers[li]
                if hasattr(lyr_c, "_single_pass_kv"):
                    k_s, v_s = lyr_c._single_pass_kv
                    lyr_c._pack_isocast_full(k_s, v_s)
                    del lyr_c._single_pass_kv
                    _CAPTURE_Q_SB0.pop(li, None)
            return _post
        hooks = [model.model.layers[li].self_attn.register_forward_hook(_make_post_hook(li)) for li in range(num_layers)]

    gc.collect(); torch.cuda.empty_cache(); sync_all(); reset_peaks()
    t0 = time.perf_counter()
    try:
        if single_pass:
            _ = model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
        else:
            for s in range(0, L, CHUNK_SIZE):
                e = min(L, s + CHUNK_SIZE)
                pos = torch.arange(s, e, device=ids.device, dtype=torch.long).unsqueeze(0)
                _ = model(input_ids=ids[:, s:e], past_key_values=cache, position_ids=pos, use_cache=True, logits_to_keep=1)
        if mode != "bf16" and not single_pass:
            # Symmetric per-layer post-prefill pack-and-drop-BF16 across ALL 4 compressed methods!
            for li in range(num_layers):
                lyr_c = cache.layers[li]
                lyr_c._pack_compressed_full(lyr_c.keys, lyr_c.values)
                lyr_c.keys = None
                lyr_c.values = None
                if _CAPTURE_Q_SB0 is not None:
                    _CAPTURE_Q_SB0.pop(li, None)
        sync_all()
        total_ms = (time.perf_counter() - t0) * 1000.0
    finally:
        for h in hooks:
            h.remove()
        _CAPTURE_Q_SB0 = None

    peak_gib = total_peak_gib()
    per_gpu_pack = {}
    for l in cache.layers:
        d_idx = l.device.index if l.device is not None else 0
        per_gpu_pack[d_idx] = per_gpu_pack.get(d_idx, 0.0) + sum(e0.elapsed_time(e1) for (e0, e1) in l.pack_events)
    pack_gpu_sum_ms = sum(per_gpu_pack.values())
    # On single-pass prefill (<=32K), GPUs run sequentially during forward so wall pack == sum;
    # on chunked post-prefill (>=64K), GPUs pack concurrently so wall pack == max across GPUs.
    pack_wall_ms = pack_gpu_sum_ms if single_pass else max(per_gpu_pack.values(), default=0.0)

    # Full steady-state KV + per-GPU decode workspace across ALL GPUs symmetrically!
    # Note: FI-BF16/FI-FP8-TH use FlashInfer's standard 128 MiB/GPU float_workspace_buffer (consistent with Stage 2/3).
    fi_ws_all_gpus = num_gpus * 128 * 1024 * 1024
    if mode == "bf16":
        steady_kv_bytes = sum(l.keys.numel() * 2 + l.values.numel() * 2 for l in cache.layers) + fi_ws_all_gpus
    elif mode == "fp8_th":
        steady_kv_bytes = sum(l.k_fp8.numel() + l.v_fp8.numel() + l.k_sf.numel() * 4 + l.v_sf.numel() * 4 for l in cache.layers) + fi_ws_all_gpus
    elif mode in ("nvfp4_4o6k", "nvfp4_4o6kv"):
        steady_kv_bytes = sum(
            l.kc_fp4.numel() + l.vc_fp4.numel() + l.ks_fp4.numel() + l.vs_fp4.numel() for l in cache.layers
        ) + num_gpus * b12x_scratch_bytes_per_gpu
    elif mode == "isocast":
        steady_kv_bytes = 0
        for l in cache.layers:
            pool, k_ex, v_ex, raw_k, raw_v, s_q, s_k = l.ic_packed
            steady_kv_bytes += (
                pool.nbytes()
                + (k_ex.numel() + v_ex.numel() + raw_k.numel() + raw_v.numel()) * 2
                + (s_q.numel() + s_k.numel()) * 4
            )
        far_span = max(0, ((L - 1 - cfg.local_exact_tokens - cfg.sink_tokens) // 512) * 512)
        C = max(1, far_span // 32)
        num_sms = int(torch.cuda.get_device_properties(0).multi_processor_count)
        M_sp, _, _, K_l = cik._select_splits(H_kv, C, 644, D, num_sms=num_sms)
        ws_b1 = cik._get_workspace(torch.device("cuda:0"), H_kv, H_q // H_kv, D, C, M_sp, K_l)
        ws_per_gpu = sum(t.numel() * t.element_size() for t in ws_b1.values() if isinstance(t, torch.Tensor))
        steady_kv_bytes += num_gpus * ws_per_gpu
        cik._WORKSPACES.clear()

    steady_gib = steady_kv_bytes / (1024 ** 3)
    del cache
    gc.collect(); torch.cuda.empty_cache()
    return total_ms, pack_wall_ms, pack_gpu_sum_ms, peak_gib, steady_gib


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--max-length", type=int, default=262144, help="Maximum context length to benchmark (e.g. 131072 or 32768)")
    ap.add_argument("--presoak-sec", type=float, default=30.0, help="GPU thermal/clock pre-soak duration in seconds")
    ap.add_argument("--json-out", default="auto", help="JSON output path (default: results/<model>_stage1_ttft.json; pass '' to disable)")
    args = ap.parse_args()
    lengths = [L for L in LENGTHS if L <= args.max_length]
    assert lengths, f"No lengths <= {args.max_length}"
    json_path = _default_json_path(args.model, "stage1_ttft") if args.json_out == "auto" else args.json_out

    t0 = time.time()
    presoak_gpus(args.presoak_sec)
    telemetry_start = _query_gpu_telemetry()
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="balanced", local_files_only=True
    ).eval()
    ica.prepare_isocast_model(model)
    cfg = ica.CascadeConfig(); cfg.set_preset("balanced")
    prompt_max = load_prompt(tok, max(lengths))
    H_q = int(model.config.num_attention_heads)
    H_kv = int(model.config.num_key_value_heads)
    D = int(getattr(model.config, "head_dim", None) or (model.config.hidden_size // H_q))

    sessions = {}
    b12x_decls = {}
    b12x_scratch_per_gpu = 0
    for d in range(torch.cuda.device_count()):
        dev = torch.device(f"cuda:{d}")
        s = PreparationSession(device=dev, autotune=False)
        s.__enter__()
        sessions[d] = s
        for kv_dt in ("nvfp4_4o6k", "nvfp4_4o6kv"):
            caps = paged_decode.Caps(
                device=dev, num_q_heads=H_q, num_kv_heads=H_kv,
                head_dim_qk=D, head_dim_vo=D, page_size=PAGE_SIZE_FP4,
                max_batch=1, max_q_per_req=1, kv_dtype=kv_dt,
                window_left=-1, causal=True, has_sinks=False,
            )
            decl = paged_decode.plan(caps)
            s.prepare((decl.request(name=f"ttft_{kv_dt}_d{d}", prepare_call=lambda st: PreparedCall(run=lambda: None)),))
            b12x_decls[(d, kv_dt)] = decl
            if d == 0 and kv_dt == "nvfp4_4o6k":
                b12x_scratch_per_gpu = sum(
                    torch.empty(sp.shape, dtype=sp.dtype, device="meta").numel() * torch.tensor([], dtype=sp.dtype).element_size()
                    for sp in decl.scratch_specs()
                )

    print(f"=== TABLE 4 (TTFT & Full VRAM): {args.model} ({lengths[0]//1024}K..{lengths[-1]//1024}K) ===", flush=True)
    print("ALL 5 methods timed symmetrically: single-pass per-layer pack at L<=32K; chunked BF16 prefill shadow cache at L>=64K.", flush=True)
    print("Pack/Write ms is measured via CUDA events for ALL compressed methods; FullKV+WS GiB includes num_gpus * decode workspace for ALL 5 methods.", flush=True)
    print(f"{'Len':>5s} | {'Method':<18s} | {'TTFT ms':>9s} | {'Pack/Wr ms':>10s} | {'vs BF16':>8s} | {'Peak GiB':>8s} | {'FullKV+WS GiB':>13s}", flush=True)
    print("-" * 89, flush=True)

    json_rows = []
    try:
        w_ids = prompt_max[:8192].unsqueeze(0).to("cuda:0")
        for m in ("bf16", "fp8_th", "nvfp4_4o6k", "nvfp4_4o6kv", "isocast"):
            run_prefill(model, w_ids, m, cfg, b12x_decls, b12x_scratch_per_gpu)

        for L in lengths:
            ids = prompt_max[:L].unsqueeze(0).to("cuda:0")
            n_reps = 3 if L <= 65536 else 1
            bf_ms = None
            for m, label in [
                ("bf16", "FI-BF16"),
                ("fp8_th", "FI-FP8-TH"),
                ("nvfp4_4o6k", "b12x NVFP4-4o6k"),
                ("nvfp4_4o6kv", "b12x NVFP4-4o6kv"),
                ("isocast", "IsoCast DirectPool"),
            ]:
                runs = [run_prefill(model, ids, m, cfg, b12x_decls, b12x_scratch_per_gpu) for _ in range(n_reps)]
                runs.sort(key=lambda x: x[0])
                tot_ms, pk_wall_ms, pk_sum_ms, peak_g, st_g = runs[len(runs) // 2]
                if bf_ms is None:
                    bf_ms = tot_ms
                json_rows.append({
                    "L": L, "method": m, "label": label,
                    "ttft_ms": tot_ms, "pack_write_wall_ms": pk_wall_ms, "pack_write_gpu_sum_ms": pk_sum_ms,
                    "vs_bf16": tot_ms / bf_ms, "peak_gib": peak_g, "full_kv_ws_gib": st_g,
                })
                print(
                    f"{L//1024:4d}K | {label:<18s} | {tot_ms:8.1f}  | {pk_wall_ms:9.1f}  | {tot_ms/bf_ms:7.3f}x | {peak_g:8.2f} | {st_g:13.3f}",
                    flush=True,
                )
            print("-" * 89, flush=True)
    finally:
        for s in sessions.values():
            s.close()

    if json_path:
        os.makedirs(os.path.dirname(json_path) or ".", exist_ok=True)
        with open(json_path, "w") as f:
            json.dump({
                "model": args.model, "presoak_sec": args.presoak_sec,
                "gpu_telemetry_start": telemetry_start, "gpu_telemetry_end": _query_gpu_telemetry(),
                "rows": json_rows,
            }, f, indent=2)
        print(f"Saved JSON results to {json_path}", flush=True)
    print(f"Stage 1 (TTFT) complete in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
