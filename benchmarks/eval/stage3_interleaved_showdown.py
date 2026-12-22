"""
Stage 3 — Same-Process Interleaved Showdown: Tuned b12x NVFP4 vs FI-FP8-TH vs IsoCast
Tables 2 & 3 (Latency, Head Rel-L2, Full Allocated VRAM, and Wall-Clock Append/Closure Overhead).

Fixes EVERY audit finding:
  1. PyTorch `torch.float8_e4m3fn` cast in `bench_fi_paged` (fixed `float8e4nv` typo).
  2. `assemble_batch` indexes from END of `q_positions` so `B=1` evaluates exact full `L_doc` (not 200K at 256K!).
  3. Proper `d_rot`, per-layer `inv_freq`, `scaling`, and `ica.should_use_stride(D, d_rot, cfg)` everywhere
     (fixes `stride_m=2` vs `stride_m=1` mismatch on `D=128` full-RoPE models).
  4. True `H_q = int(snap0["H_q"])` in `bench_e2e_closure_and_writekv`, preallocated `slots` outside timed loop
     (no extra `fill_` launch charged to `b12x`), plus explicit timing of IsoCast's 1-token raw-tail copy on the
     511 non-closure steps for complete symmetry.
  5. Bidirectional static-locked tuning on layer 0 (zero per-layer min-of-configs or best-of-2 bias!):
     - b12x NVFP4: tunes ONE shared static serving config on layer 0 (used identically for both `4o6k` & `4o6kv`,
       since both run the same decode kernel) over page_size in {64, 128} x split_kv x batch/ragged-aware max_splits
       (using `_split_budget(q, head_splits)`) x head_splits in {1, 2, 4} x 2-CTA/SM (stage_rows, num_stages) x min_tiles.
     - FI-BF16 / FI-FP8-TH: sweeps kv_layout in {HND, NHD} x ps in {16, 64, 128} x TC (+ tuned b12x BF16).
     - IsoCast v3: matching layer-0 static lock over `m_splits_override` (preventing ragged straggler under-splitting).
  6. `Ragged B=8` uses 8 genuinely distinct independent documents covering ALL 8 mod-512 offsets (~3.5 GB CPU RAM).
  7. Table 2 times PURE READ-ONLY paged decode symmetrically on ALL 4 families; Table 3 times CUDAGraph-captured
     append/closure under BOTH L2-warm and L2-cold for `b12x write_kv` (both `4o6k` & `4o6kv`) vs IsoCast steady
     append (`raw_copy` + unfused `transform_exact`) and 512-tok SB closure (staggered B=1 & simultaneous-B spikes).
  8. Includes BOTH `MW-NVFP4-4o6k*` and `MW-NVFP4-4o6kv*` + `IsoCast eps=0` (`--no-diagnostics` for core 3x3),
     and auto-saves JSON results under `results/<model>_stage3_showdown.json`.
"""
import argparse
import gc
import json
import math
import os
import random
import subprocess
import sys
import time
from env_utils import default_kv_dir, setup_paths

setup_paths(need_b12x=True)

import torch
import flashinfer
from b12x.attention import paged_decode
from b12x.attention.paged_decode._tuning import (
    PagedDecodeConfig,
    PagedDecodeQuery,
    SMEM_LIMIT,
    _split_budget,
    _stage_bytes,
    default_config,
    validate_config,
)
from b12x.preparation import PreparationSession, PreparedCall

import isometric_cascade_attn as ica
import cuda_isocast_kernels as cik

LENGTHS = [8192, 16384, 32768, 65536, 131072, 262144]
BATCHES = [1, 8, 16]

_E2M1_LUT = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]


def flush_l2(buf: torch.Tensor):
    buf.add_(1)


@torch.no_grad()
def time_graph_l2flush(fn, l2_buf: torch.Tensor, warmup: int = 5, reps: int = 18) -> float:
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    for _ in range(warmup):
        flush_l2(l2_buf)
        g.replay()
    torch.cuda.synchronize()
    times = []
    for _ in range(reps):
        flush_l2(l2_buf)
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        g.replay()
        e1.record()
        e1.synchronize()
        times.append(e0.elapsed_time(e1) * 1000.0)
    times.sort()
    del g
    return times[len(times) // 2]


@torch.no_grad()
def time_graph_gpu(fn, warmup: int = 5, reps: int = 25) -> float:
    """Pure CUDAGraph-captured GPU execution time in us (zero Python dispatch overhead)."""
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    for _ in range(warmup):
        g.replay()
    torch.cuda.synchronize()
    times = []
    for _ in range(reps):
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        g.replay()
        e1.record()
        e1.synchronize()
        times.append(e0.elapsed_time(e1) * 1000.0)
    times.sort()
    del g
    return times[len(times) // 2]


def head_rel_l2(out: torch.Tensor, ref: torch.Tensor):
    diff = (out.float() - ref.float()).norm(dim=-1)
    ref_n = ref.float().norm(dim=-1).clamp(min=1e-6)
    rl2 = diff / ref_n
    return rl2.mean().item(), rl2.max().item()


def _sm_count(dev: torch.device) -> int:
    return int(torch.cuda.get_device_properties(dev).multi_processor_count)


def _query_gpu_telemetry(dev_idx: int = 0):
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "-i", str(dev_idx), "--query-gpu=index,clocks.gr,clocks.mem,temperature.gpu,power.draw,power.limit", "--format=csv,noheader"],
            text=True, timeout=5,
        )
        return [line.strip() for line in out.strip().splitlines() if line.strip()]
    except Exception:
        return []


@torch.no_grad()
def presoak_gpu(dev: torch.device, seconds: float):
    if seconds <= 0:
        return
    with torch.cuda.device(dev):
        a = torch.randn((4096, 4096), device=dev, dtype=torch.bfloat16)
        b = torch.randn((4096, 4096), device=dev, dtype=torch.bfloat16)
        t0 = time.perf_counter()
        print(f"Pre-soaking {dev} for {seconds:.0f}s to stabilize clocks & thermals...", flush=True)
        while time.perf_counter() - t0 < seconds:
            _ = a @ b
            torch.cuda.synchronize(dev)
        del a, b
    gc.collect(); torch.cuda.empty_cache()
    print(f"Post-soak GPU telemetry: {_query_gpu_telemetry(dev.index)}", flush=True)


def _default_json_path(model_name: str, stage_tag: str) -> str:
    slug = model_name.split("/")[-1].lower().replace("-", "_").replace(".", "_")
    return os.path.join("results", f"{slug}_{stage_tag}.json")


@torch.no_grad()
def get_b12x_decl(
    sess: PreparationSession, cache: dict, B: int, H_q: int, H_kv: int, D: int,
    page_size: int, kv_dtype: str, split_kv_opt: bool, max_splits_opt, head_splits_opt: int,
    stage_rows_opt: int, num_stages_opt, min_tiles_opt: int, dev: torch.device,
):
    ckey = (B, page_size, kv_dtype, split_kv_opt, max_splits_opt, head_splits_opt, stage_rows_opt, num_stages_opt, min_tiles_opt)
    if ckey in cache:
        return cache[ckey]
    caps = paged_decode.Caps(
        device=dev, num_q_heads=H_q, num_kv_heads=H_kv,
        head_dim_qk=D, head_dim_vo=D, page_size=page_size,
        max_batch=B, max_q_per_req=1, kv_dtype=kv_dtype,
        window_left=-1, causal=True, has_sinks=False,
    )
    override = None
    is_default_call = (
        split_kv_opt and max_splits_opt is None and head_splits_opt == 1
        and stage_rows_opt == 16 and num_stages_opt is None and min_tiles_opt == 4
    )
    if not is_default_call:
        q = PagedDecodeQuery(
            kv_dtype=kv_dtype, num_q_heads=H_q, num_kv_heads=H_kv,
            head_dim_qk=D, head_dim_vo=D, page_size=page_size,
            max_batch=B, max_q_per_req=1, window_left=-1, causal=True,
            has_sinks=False, descale_layout="tensor", sm_count=_sm_count(dev),
        )
        base = default_config(q)
        sr = int(stage_rows_opt)
        hs = int(head_splits_opt)
        if num_stages_opt is not None:
            ns = int(num_stages_opt)
        else:
            ns = base.num_stages
            # Preserve 2 CTAs/SM occupancy when stage_rows=32 (avoid silent 1-CTA/SM drop!)
            if sr == 32:
                while ns > 2 and 2 * (_stage_bytes(q, sr, ns) + 2048) > SMEM_LIMIT:
                    ns -= 1
        while ns > 2 and _stage_bytes(q, sr, ns) + 2048 > SMEM_LIMIT:
            ns -= 1
        if not split_kv_opt:
            ms = 1
        elif max_splits_opt is None:
            ms = _split_budget(q, hs)
        else:
            ms = int(max_splits_opt)
        cand = PagedDecodeConfig(
            split_kv=bool(split_kv_opt), max_splits=ms, head_splits=hs,
            stage_rows=sr, num_stages=ns,
            min_tiles_per_split=int(min_tiles_opt),
        )
        try:
            validate_config(q, cand)
        except ValueError:
            cache[ckey] = None
            return None
        override = cand
    decl = paged_decode.plan(caps, override=override)
    tag = f"b12x_B{B}_ps{page_size}_{kv_dtype}_sk{int(split_kv_opt)}_ms{max_splits_opt}_hs{head_splits_opt}_sr{stage_rows_opt}_ns{num_stages_opt}_mt{min_tiles_opt}"
    sess.prepare((decl.request(name=tag, prepare_call=lambda st: PreparedCall(run=lambda: None)),))
    cache[ckey] = decl
    return decl


def _b12x_ms_candidates(B: int, is_ragged: bool):
    if is_ragged:
        return (None, 12, 16, 24, 32, 48, 64, 96, 128)
    if B == 1:
        return (None, 16, 32, 48, 64, 96, 128)
    if B <= 8:
        return (None, 4, 6, 8, 12, 16, 24, 32)
    return (None, 2, 3, 4, 6, 8, 12, 16)


@torch.no_grad()
def bench_fi_paged(
    sess: PreparationSession, decl_cache: dict,
    k_list, v_list, q_batch, ref_batch, sm_scale: float, mode: str,
    l2_buf: torch.Tensor, dev: torch.device, is_ragged: bool = False, locked_cfg=None,
):
    """Un-handicapped FI-BF16 / FI-FP8-TH benchmark: sweeps HND/NHD x ps in {16, 64, 128} x TC
    (plus b12x BF16 for mode=='bf16') on layer 0, then locks one static serving config across layers."""
    B = len(k_list)
    H_kv, D = k_list[0].shape[1], k_list[0].shape[3]
    H_q = q_batch.shape[1]
    q_2d = q_batch.squeeze(2).contiguous()
    ws = torch.zeros(128 * 1024 * 1024, dtype=torch.uint8, device=dev)
    best_t = 1e18
    best = None

    # 1. Standard FlashInfer BatchDecodeWithPagedKVCacheWrapper (HND & NHD, ps in {16, 64, 128})
    if locked_cfg is None:
        fi_cands = [
            ("fi", lay, ps, use_tc)
            for lay in ("HND", "NHD")
            for ps in (16, 64, 128)
            for use_tc in ((True,) if mode == "fp8_th" else (False, True))
        ]
    elif locked_cfg[0] == "fi":
        fi_cands = [locked_cfg]
    else:
        fi_cands = []

    by_lay_ps = {}
    for _, lay, ps, use_tc in fi_cands:
        by_lay_ps.setdefault((lay, ps), []).append(use_tc)

    for (lay, ps), tc_opts in by_lay_ps.items():
        pages_per_req = [(k.shape[2] + ps - 1) // ps for k in k_list]
        tot_pages = sum(pages_per_req)
        pids = list(range(tot_pages))
        random.Random(42 + B * 100 + ps).shuffle(pids)
        kv_dt = torch.float8_e4m3fn if mode == "fp8_th" else torch.bfloat16
        if lay == "HND":
            k_pool = torch.zeros((tot_pages, H_kv, ps, D), device=dev, dtype=kv_dt)
            v_pool = torch.zeros((tot_pages, H_kv, ps, D), device=dev, dtype=kv_dt)
            k_sf = torch.ones((tot_pages, H_kv, ps), device=dev, dtype=torch.float32) if mode == "fp8_th" else None
            v_sf = torch.ones((tot_pages, H_kv, ps), device=dev, dtype=torch.float32) if mode == "fp8_th" else None
        else:
            k_pool = torch.zeros((tot_pages, ps, H_kv, D), device=dev, dtype=kv_dt)
            v_pool = torch.zeros((tot_pages, ps, H_kv, D), device=dev, dtype=kv_dt)
            k_sf = torch.ones((tot_pages, ps, H_kv), device=dev, dtype=torch.float32) if mode == "fp8_th" else None
            v_sf = torch.ones((tot_pages, ps, H_kv), device=dev, dtype=torch.float32) if mode == "fp8_th" else None
        indptr = [0]; indices = []; last_len = []; cur = 0
        for b in range(B):
            np_b = pages_per_req[b]; L_b = k_list[b].shape[2]
            req_pids = pids[cur : cur + np_b]; cur += np_b
            indices.extend(req_pids); indptr.append(len(indices))
            rem = L_b % ps; last_len.append(ps if rem == 0 else rem)
            for p_i, pid in enumerate(req_pids):
                s = p_i * ps; e = min(L_b, s + ps); n = e - s
                if mode == "fp8_th":
                    kf = k_list[b][0, :, s:e, :].float(); vf = v_list[b][0, :, s:e, :].float()
                    ks = (kf.abs().amax(dim=-1) / 448.0).clamp(min=1e-6)
                    vs = (vf.abs().amax(dim=-1) / 448.0).clamp(min=1e-6)
                    kq = (kf / ks.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
                    vq = (vf / vs.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
                    if lay == "HND":
                        k_pool[pid, :, :n, :] = kq; v_pool[pid, :, :n, :] = vq
                        k_sf[pid, :, :n] = ks; v_sf[pid, :, :n] = vs
                    else:
                        k_pool[pid, :n, :, :] = kq.transpose(0, 1); v_pool[pid, :n, :, :] = vq.transpose(0, 1)
                        k_sf[pid, :n, :] = ks.transpose(0, 1); v_sf[pid, :n, :] = vs.transpose(0, 1)
                else:
                    if lay == "HND":
                        k_pool[pid, :, :n, :] = k_list[b][0, :, s:e, :]
                        v_pool[pid, :, :n, :] = v_list[b][0, :, s:e, :]
                    else:
                        k_pool[pid, :n, :, :] = k_list[b][0, :, s:e, :].transpose(0, 1)
                        v_pool[pid, :n, :, :] = v_list[b][0, :, s:e, :].transpose(0, 1)
        indptr_t = torch.tensor(indptr, device=dev, dtype=torch.int32)
        indices_t = torch.tensor(indices, device=dev, dtype=torch.int32)
        last_t = torch.tensor(last_len, device=dev, dtype=torch.int32)
        out_buf = torch.empty((B, H_q, D), device=dev, dtype=torch.bfloat16)
        for use_tc in tc_opts:
            ws.zero_()
            w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
                ws, kv_layout=lay, use_cuda_graph=True,
                paged_kv_indptr_buffer=indptr_t, paged_kv_indices_buffer=indices_t,
                paged_kv_last_page_len_buffer=last_t,
                use_tensor_cores=use_tc,
            )
            w.plan(indptr_t, indices_t, last_t, H_q, H_kv, D, ps,
                   q_data_type=torch.bfloat16, kv_data_type=kv_dt, sm_scale=sm_scale,
                   use_token_head_sf=(mode == "fp8_th"))
            if mode == "fp8_th":
                fn = lambda: w.run(q_2d, (k_pool, v_pool), kv_cache_sf=(k_sf, v_sf), out=out_buf)
            else:
                fn = lambda: w.run(q_2d, (k_pool, v_pool), out=out_buf)
            t_us = time_graph_l2flush(fn, l2_buf)
            mn, mx = head_rel_l2(out_buf, ref_batch)
            kv_b = k_pool.numel() * k_pool.element_size() + v_pool.numel() * v_pool.element_size()
            if k_sf is not None:
                kv_b += k_sf.numel() * 4 + v_sf.numel() * 4
            if t_us < best_t:
                best_t = t_us
                best = (t_us, kv_b, ws.numel(), mn, mx, ("fi", lay, ps, use_tc))
        del k_pool, v_pool, k_sf, v_sf, indptr_t, indices_t, last_t, out_buf
        torch.cuda.empty_cache()

    # 2. Also test SM120 b12x BF16 paged_decode for FI-BF16 so BF16 is never handicapped on Blackwell!
    if mode == "bf16" and (locked_cfg is None or locked_cfg[0] == "b12x_bf16"):
        cache_seqlens = torch.tensor([k.shape[2] for k in k_list], device=dev, dtype=torch.int32)
        cu_seqlens_q = torch.arange(0, B + 1, device=dev, dtype=torch.int32)
        need_contig = ((D * 2) % 16 != 0)
        b12_ps_list = (locked_cfg[1],) if locked_cfg is not None else (64, 128)
        b12_ms_list = _b12x_ms_candidates(B, is_ragged)
        b12_hs_list = (1, 2) if (B <= 8) else (1,)
        for ps in b12_ps_list:
            pages_per_req = [(k.shape[2] + ps - 1) // ps for k in k_list]
            max_pages = max(pages_per_req); tot_pages = sum(pages_per_req)
            pids = list(range(tot_pages))
            random.Random(42 + B * 100 + ps).shuffle(pids)
            k_cache = torch.zeros((tot_pages, ps, H_kv, D), device=dev, dtype=torch.bfloat16)
            v_cache = torch.zeros((tot_pages, ps, H_kv, D), device=dev, dtype=torch.bfloat16)
            page_table = torch.zeros((B, max_pages), device=dev, dtype=torch.int32)
            out_buf = torch.empty((B, H_q, D), device=dev, dtype=torch.bfloat16)
            base_decl = get_b12x_decl(sess, decl_cache, B, H_q, H_kv, D, ps, "bfloat16", True, None, 1, 16, None, 4, dev)
            cur = 0
            for b in range(B):
                np_b = pages_per_req[b]; L_b = k_list[b].shape[2]
                req_pids_t = torch.tensor(pids[cur : cur + np_b], device=dev, dtype=torch.int32)
                cur += np_b
                page_table[b, :np_b] = req_pids_t
                t_idx = torch.arange(L_b, device=dev, dtype=torch.int64)
                slots = req_pids_t.to(torch.int64)[t_idx // ps] * ps + (t_idx % ps)
                kb_nhd = k_list[b][0].transpose(0, 1).contiguous() if need_contig else k_list[b][0].transpose(0, 1)
                vb_nhd = v_list[b][0].transpose(0, 1).contiguous() if need_contig else v_list[b][0].transpose(0, 1)
                paged_decode.write_kv(base_decl, key=kb_nhd, value=vb_nhd, k_cache=k_cache, v_cache=v_cache, slot_mapping=slots)
            kv_b = k_cache.numel() * 2 + v_cache.numel() * 2

            def _eval_bf(sk, ms, hs, sr, ns):
                nonlocal best_t, best
                decl = get_b12x_decl(sess, decl_cache, B, H_q, H_kv, D, ps, "bfloat16", sk, ms, hs, sr, ns, 4, dev)
                if decl is None:
                    return None
                scratch = [torch.empty(s.shape, dtype=s.dtype, device=dev) for s in decl.scratch_specs()]
                sc_b = sum(t.numel() * t.element_size() for t in scratch)
                binding = paged_decode.bind(
                    decl, scratch=scratch, q=q_2d, k_cache=k_cache, v_cache=v_cache,
                    output=out_buf, page_table=page_table, cache_seqlens=cache_seqlens,
                    cu_seqlens_q=cu_seqlens_q, softmax_scale=sm_scale,
                )
                t_us = time_graph_l2flush(lambda: paged_decode.run(binding), l2_buf)
                mn, mx = head_rel_l2(out_buf, ref_batch)
                if t_us < best_t:
                    best_t = t_us
                    best = (t_us, kv_b, sc_b, mn, mx, ("b12x_bf16", ps, sk, ms, hs, sr, ns))
                del binding, scratch
                return t_us

            if locked_cfg is not None:
                _, _, l_sk, l_ms, l_hs, l_sr, l_ns = locked_cfg
                _eval_bf(l_sk, l_ms, l_hs, l_sr, l_ns)
            else:
                pa = []
                if B >= 8:
                    for hs in b12_hs_list:
                        tu = _eval_bf(False, 1, hs, 16, None)
                        if tu is not None:
                            pa.append((tu, False, 1, hs))
                for ms in b12_ms_list:
                    for hs in b12_hs_list:
                        tu = _eval_bf(True, ms, hs, 16, None)
                        if tu is not None:
                            pa.append((tu, True, ms, hs))
                pa.sort(key=lambda x: x[0])
                for _, sk, ms, hs in pa[:2]:
                    _eval_bf(sk, ms, hs, 32, None)
            del k_cache, v_cache, page_table, out_buf
            torch.cuda.empty_cache()

    del ws
    return best


@torch.no_grad()
def compute_mw_nvfp4_rl2(decl_mw, k_list, v_list, q_batch, ref_batch, sm_scale: float, ps: int, dev: torch.device):
    """Exact Matched-Window b12x NVFP4 Rel-L2 (exact 4 BF16 sinks + exact IsoCast SB-aligned local window)."""
    B = len(k_list)
    H_kv, D = k_list[0].shape[1], k_list[0].shape[3]
    H_q = q_batch.shape[1]
    G = H_q // H_kv
    lut = torch.tensor(_E2M1_LUT, device=dev, dtype=torch.float32)
    outs = []
    for b in range(B):
        kb = k_list[b]; vb = v_list[b]; L_b = kb.shape[2]
        far_span = max(0, ((L_b - 1 - 128 - 4) // 512) * 512)
        far_end = 4 + far_span
        k_eff = kb.clone(); v_eff = vb.clone()
        if far_span > 0:
            np_f = (far_span + ps - 1) // ps
            kc = torch.zeros((np_f, ps, H_kv, D // 2), device=dev, dtype=torch.uint8)
            vc = torch.zeros((np_f, ps, H_kv, D // 2), device=dev, dtype=torch.uint8)
            ks = torch.zeros((np_f, ps, H_kv, D // 16), device=dev, dtype=torch.uint8)
            vs = torch.zeros((np_f, ps, H_kv, D // 16), device=dev, dtype=torch.uint8)
            slots = torch.arange(far_span, device=dev, dtype=torch.int64)
            paged_decode.write_kv(
                decl_mw,
                key=kb[0, :, 4:far_end, :].transpose(0, 1).contiguous(),
                value=vb[0, :, 4:far_end, :].transpose(0, 1).contiguous(),
                k_cache=kc, v_cache=vc, slot_mapping=slots, k_scales=ks, v_scales=vs,
            )
            for arr, sc_arr, dst in [(kc, ks, k_eff), (vc, vs, v_eff)]:
                fd = arr.reshape(-1, H_kv, D // 2)[:far_span]
                fs = sc_arr.reshape(-1, H_kv, D // 16)[:far_span].view(torch.float8_e4m3fn).float()
                lo = lut[(fd & 0x0F).to(torch.int64)]
                hi = lut[((fd >> 4) & 0x0F).to(torch.int64)]
                deq = (torch.stack([lo, hi], dim=-1).reshape(far_span, H_kv, D // 16, 16) * fs.unsqueeze(-1)).reshape(far_span, H_kv, D)
                dst[0, :, 4:far_end, :] = deq.transpose(0, 1).to(torch.bfloat16)
        m_run = torch.full((1, H_kv, G, 1), float("-inf"), device=dev, dtype=torch.float32)
        l_run = torch.zeros((1, H_kv, G, 1), device=dev, dtype=torch.float32)
        o_run = torch.zeros((1, H_kv, G, D), device=dev, dtype=torch.float32)
        qg = q_batch[b : b + 1].float().view(1, H_kv, G, D) * sm_scale
        for cs in range(0, L_b, 16384):
            ce = min(L_b, cs + 16384)
            sc = torch.einsum("bhgd,bhnd->bhgn", qg, k_eff[:, :, cs:ce, :].float())
            bm = sc.amax(dim=-1, keepdim=True)
            mn = torch.maximum(m_run, bm)
            fix = torch.exp(m_run - mn)
            w = torch.exp(sc - mn)
            l_run = l_run * fix + w.sum(dim=-1, keepdim=True)
            o_run = o_run * fix + torch.einsum("bhgn,bhnd->bhgd", w, v_eff[:, :, cs:ce, :].float())
            m_run = mn
        outs.append((o_run / l_run).reshape(1, H_q, D))
        del k_eff, v_eff
    return head_rel_l2(torch.cat(outs, dim=0), ref_batch)


@torch.no_grad()
def bench_b12x_tuned(
    sess: PreparationSession, decl_cache: dict, k_list, v_list, q_batch, ref_batch,
    sm_scale: float, l2_buf: torch.Tensor, dev: torch.device, compute_mw: bool,
    is_ragged: bool = False, locked_cfg=None,
):
    """Static-config b12x benchmark: tunes ONE shared static serving config on layer 0 (`nvfp4_4o6k`), then applies that
    exact same locked config to both `nvfp4_4o6k` and `nvfp4_4o6kv` across all layers (zero best-of-2 jitter bias!)."""
    B = len(k_list)
    H_kv, D = k_list[0].shape[1], k_list[0].shape[3]
    H_q = q_batch.shape[1]
    max_L = max(k.shape[2] for k in k_list)
    q_2d = q_batch.squeeze(2).contiguous()
    cache_seqlens = torch.tensor([k.shape[2] for k in k_list], device=dev, dtype=torch.int32)
    cu_seqlens_q = torch.arange(0, B + 1, device=dev, dtype=torch.int32)
    need_contig = ((D * 2) % 16 != 0)

    ms_candidates = _b12x_ms_candidates(B, is_ragged)
    hs_candidates = (1, 2, 4) if (B <= 8) else (1,)
    mt_candidates = (1, 2, 4) if (max_L <= 16384) else (4,)

    res = {}
    mw_rl2 = {"nvfp4_4o6k": (0.0, 0.0), "nvfp4_4o6kv": (0.0, 0.0)}
    shared_cfg = locked_cfg
    for kv_dtype in ("nvfp4_4o6k", "nvfp4_4o6kv"):
        best_t = 1e18
        best = None
        ps_list = (shared_cfg[0],) if shared_cfg is not None else (64, 128)
        mw_done = False

        for ps in ps_list:
            pages_per_req = [(k.shape[2] + ps - 1) // ps for k in k_list]
            max_pages = max(pages_per_req)
            tot_pages = sum(pages_per_req)
            pids = list(range(tot_pages))
            random.Random(42 + B * 100 + ps).shuffle(pids)

            k_cache = torch.zeros((tot_pages, ps, H_kv, D // 2), device=dev, dtype=torch.uint8)
            v_cache = torch.zeros((tot_pages, ps, H_kv, D // 2), device=dev, dtype=torch.uint8)
            k_scales = torch.zeros((tot_pages, ps, H_kv, D // 16), device=dev, dtype=torch.uint8)
            v_scales = torch.zeros((tot_pages, ps, H_kv, D // 16), device=dev, dtype=torch.uint8)
            page_table = torch.zeros((B, max_pages), device=dev, dtype=torch.int32)
            out_buf = torch.empty((B, H_q, D), device=dev, dtype=torch.bfloat16)

            base_decl = get_b12x_decl(sess, decl_cache, B, H_q, H_kv, D, ps, kv_dtype, True, None, 1, 16, None, 4, dev)
            cur = 0
            for b in range(B):
                np_b = pages_per_req[b]; L_b = k_list[b].shape[2]
                req_pids_t = torch.tensor(pids[cur : cur + np_b], device=dev, dtype=torch.int32)
                cur += np_b
                page_table[b, :np_b] = req_pids_t
                t_idx = torch.arange(L_b, device=dev, dtype=torch.int64)
                slots = req_pids_t.to(torch.int64)[t_idx // ps] * ps + (t_idx % ps)
                kb_nhd = k_list[b][0].transpose(0, 1).contiguous() if need_contig else k_list[b][0].transpose(0, 1)
                vb_nhd = v_list[b][0].transpose(0, 1).contiguous() if need_contig else v_list[b][0].transpose(0, 1)
                paged_decode.write_kv(
                    base_decl, key=kb_nhd, value=vb_nhd,
                    k_cache=k_cache, v_cache=v_cache, slot_mapping=slots,
                    k_scales=k_scales, v_scales=v_scales,
                )
            if compute_mw and not mw_done:
                mw_rl2[kv_dtype] = compute_mw_nvfp4_rl2(base_decl, k_list, v_list, q_batch, ref_batch, sm_scale, ps, dev)
                mw_done = True

            kv_bytes = k_cache.numel() + v_cache.numel() + k_scales.numel() + v_scales.numel()

            def _eval_one(sk, ms, hs, sr, ns, mt):
                nonlocal best_t, best
                decl = get_b12x_decl(sess, decl_cache, B, H_q, H_kv, D, ps, kv_dtype, sk, ms, hs, sr, ns, mt, dev)
                if decl is None:
                    return None
                scratch = [torch.empty(s.shape, dtype=s.dtype, device=dev) for s in decl.scratch_specs()]
                sc_bytes = sum(t.numel() * t.element_size() for t in scratch)
                binding = paged_decode.bind(
                    decl, scratch=scratch, q=q_2d,
                    k_cache=k_cache, k_scales=k_scales, v_cache=v_cache, v_scales=v_scales,
                    output=out_buf, page_table=page_table,
                    cache_seqlens=cache_seqlens, cu_seqlens_q=cu_seqlens_q,
                    softmax_scale=sm_scale,
                )
                t_us = time_graph_l2flush(lambda: paged_decode.run(binding), l2_buf)
                assert torch.isfinite(out_buf).all()
                mn, mx = head_rel_l2(out_buf, ref_batch)
                if t_us < best_t:
                    best_t = t_us
                    best = (t_us, (ps, sk, ms, hs, sr, ns, mt), kv_bytes, sc_bytes, mn, mx)
                del binding, scratch
                return t_us

            if shared_cfg is not None:
                _, l_sk, l_ms, l_hs, l_sr, l_ns, l_mt = shared_cfg
                _eval_one(l_sk, l_ms, l_hs, l_sr, l_ns, l_mt)
            else:
                # Pass A: sweep split_kv x max_splits x head_splits at (sr=16, ns=def, mt=4)
                pass_a = []
                if B >= 8:
                    for hs in hs_candidates:
                        t_u = _eval_one(False, 1, hs, 16, None, 4)
                        if t_u is not None:
                            pass_a.append((t_u, False, 1, hs))
                for ms in ms_candidates:
                    for hs in hs_candidates:
                        t_u = _eval_one(True, ms, hs, 16, None, 4)
                        if t_u is not None:
                            pass_a.append((t_u, True, ms, hs))
                # Pass B: refine top-2 (sk, ms, hs) over 2-CTA/SM occupancy-preserving (sr, ns) & min_tiles
                pass_a.sort(key=lambda x: x[0])
                for _, sk, ms, hs in pass_a[:2]:
                    for sr, ns in ((16, 16), (32, 8)):
                        _eval_one(sk, ms, hs, sr, ns, 4)
                    if sk:
                        for mt in mt_candidates:
                            if mt != 4:
                                _eval_one(sk, ms, hs, 16, None, mt)
                                _eval_one(sk, ms, hs, 32, 8, mt)

            del k_cache, v_cache, k_scales, v_scales, page_table, out_buf
            torch.cuda.empty_cache()
        res[kv_dtype] = best
        if shared_cfg is None:
            shared_cfg = best[1]  # Lock the same decode kernel config for 4o6kv as well!
    res["shared_cfg"] = shared_cfg
    res["mw_4o6k_rl2"] = mw_rl2["nvfp4_4o6k"]
    res["mw_4o6kv_rl2"] = mw_rl2["nvfp4_4o6kv"]
    return res


@torch.no_grad()
def bench_isocast_all_presets(
    k_list, v_list, lam_list, q_batch, ref_batch, omega_rms, lmeta: dict,
    l2_buf: torch.Tensor, dev: torch.device, include_ceiling: bool,
    is_ragged: bool = False, locked_ms=None, tune_ms: bool = False,
):
    """Interleaved pure read-only IsoCast v3 decode (symmetric with read-only FI/b12x in Table 2!)
    with matching layer-0 static lock on `m_splits_override` and FULL allocated VRAM accounting."""
    B = len(k_list)
    H_kv, D = k_list[0].shape[1], k_list[0].shape[3]
    H_q = q_batch.shape[1]
    G = H_q // H_kv
    d_rot = int(lmeta["d_rot"])
    inv_freq = lmeta["inv_freq"]
    sm_scale = float(lmeta["scaling"])

    cfg = ica.CascadeConfig(); cfg.set_preset("balanced")
    use_stride = ica.should_use_stride(D, d_rot, cfg)
    stride_m = (D // 64) if use_stride else 1
    signs = ica.get_rademacher(D, dev)
    w_d = None
    if cfg.phase_cluster:
        class _Stub:
            pass
        stub = _Stub()
        if inv_freq is not None:
            stub._ic_inv_freq = inv_freq.to(dev).float().contiguous()
        w_d = ica.compute_phase_weights(stub, D, d_rot, cfg, dev)

    far_spans = [max(0, ((k.shape[2] - 1 - cfg.local_exact_tokens - cfg.sink_tokens) // 512) * 512) for k in k_list]
    sbs_per_req = [fs // 512 for fs in far_spans]
    tot_pages = max(1, sum(sbs_per_req))
    max_pages = max(1, max(sbs_per_req))
    pool = cik.PagedIsoCastPool(tot_pages, H_kv, D, dev, allow_grow=False)

    pids = list(range(tot_pages))
    random.Random(123 + B * 17).shuffle(pids)
    pt = torch.zeros((B, max_pages), device=dev, dtype=torch.int32)
    nc = torch.tensor([n * 16 for n in sbs_per_req], device=dev, dtype=torch.int32)

    slot_cap = cfg.sink_tokens + cfg.local_exact_tokens + cfg.super_block + 64
    raw_cap = cfg.local_exact_tokens + cfg.super_block + 64
    k_ex_pool = torch.zeros((B, H_kv, slot_cap, D), device=dev, dtype=torch.bfloat16)
    v_ex_pool = torch.zeros((B, H_kv, slot_cap, D), device=dev, dtype=torch.bfloat16)
    s_q_all = torch.empty((B, H_kv, D), device=dev, dtype=torch.float32)
    s_k_all = torch.empty((B, H_kv, D), device=dev, dtype=torch.float32)
    tex_list = []

    cur = 0
    for b in range(B):
        lam_b = lam_list[b].to(dev)
        lam_perm = ica.stride_interleave(lam_b) if use_stride else lam_b
        sq_b = (signs.view(1, 1, D) * lam_perm).contiguous()
        sk_b = (signs.view(1, 1, D) / lam_perm).contiguous()
        s_q_all[b].copy_(sq_b[0]); s_k_all[b].copy_(sk_b[0])

        nsb = sbs_per_req[b]; fs = far_spans[b]; L_b = k_list[b].shape[2]
        if nsb > 0:
            req_pids = pids[cur : cur + nsb]; cur += nsb
            pt_1 = torch.tensor([req_pids], device=dev, dtype=torch.int32)
            pt[b, :nsb] = pt_1[0]
            cik.bisect_and_pack_v3_cuda(
                k_list[b][:, :, 4 : 4 + fs, :].contiguous(),
                v_list[b][:, :, 4 : 4 + fs, :].contiguous(),
                signs, lam_d=lam_b, signs_k=sk_b, w_d=w_d, lam_v=cfg.joint_kv_bisect_lam,
                phase_cluster=cfg.phase_cluster, stride_m=stride_m,
                pool=pool, page_table=pt_1, page_off=0,
            )
        tail_len = L_b - 4 - fs
        cik.transform_exact_v3_cuda(k_list[b][:, :, :4, :].contiguous(), v_list[b][:, :, :4, :].contiguous(), signs, sk_b, k_ex_pool[b:b+1], v_ex_pool[b:b+1], 0, stride_m)
        if tail_len > 0:
            cik.transform_exact_v3_cuda(k_list[b][:, :, 4 + fs :, :].contiguous(), v_list[b][:, :, 4 + fs :, :].contiguous(), signs, sk_b, k_ex_pool[b:b+1], v_ex_pool[b:b+1], 4, stride_m)
        tex_list.append(4 + tail_len)

    max_tex = max(tex_list)
    tex_dev = torch.tensor(tex_list, device=dev, dtype=torch.int32)
    slot_ids = torch.arange(B, device=dev, dtype=torch.int32)
    out_buf = torch.empty((B, 1, H_q, D), device=dev, dtype=torch.bfloat16)
    max_C = max_pages * 16

    # Matching layer-0 static lock on m_splits_override (especially critical for Ragged B=8 straggler!)
    chosen_ms = locked_ms
    if tune_ms:
        if is_ragged:
            ic_ms_grid = (None, 48, 64, 96, 128, 160)
        elif B == 1:
            ic_ms_grid = (None, 16, 32, 48, 64, 96, 128)
        elif B <= 8:
            ic_ms_grid = (None, 12, 16, 24, 32, 48)
        else:
            ic_ms_grid = (None, 6, 8, 12, 16, 24, 32, 48)
        best_ic_t = 1e18
        c_bal = ica.CascadeConfig(); c_bal.set_preset("balanced")
        for ms_cand in ic_ms_grid:
            t_c = time_graph_l2flush(
                lambda ms_cand=ms_cand: cik.cuda_v3_paged_decode(
                    q_batch, k_ex_pool[:, :, :max_tex, :], v_ex_pool[:, :, :max_tex, :],
                    pool, pt, nc, tex_dev, max_C, signs, c_bal, q_scale=sm_scale,
                    signs_q=s_q_all, signs_k=s_k_all, omega_rms=omega_rms,
                    stride_m=stride_m, m_splits_override=ms_cand, out_buf=out_buf, k_ex_slot_ids=slot_ids,
                ),
                l2_buf,
            )
            if t_c < best_ic_t:
                best_ic_t = t_c
                chosen_ms = ms_cand

    presets = [("ceil", "ceiling"), ("acc", "accurate"), ("bal", "balanced"), ("fast", "fast")] if include_ceiling else [("acc", "accurate"), ("bal", "balanced"), ("fast", "fast")]
    out = {}
    for key, preset in presets:
        c = ica.CascadeConfig(); c.set_preset(preset)
        t_us = time_graph_l2flush(
            lambda c=c: cik.cuda_v3_paged_decode(
                q_batch, k_ex_pool[:, :, :max_tex, :], v_ex_pool[:, :, :max_tex, :],
                pool, pt, nc, tex_dev, max_C, signs, c, q_scale=sm_scale,
                signs_q=s_q_all, signs_k=s_k_all, omega_rms=omega_rms,
                stride_m=stride_m, m_splits_override=chosen_ms, out_buf=out_buf, k_ex_slot_ids=slot_ids,
            ),
            l2_buf,
        )
        mn, mx = head_rel_l2(out_buf.squeeze(1), ref_batch)
        out[key] = (t_us, mn, mx)

    BH = B * H_kv
    M_sp, _, _, K_l = cik._select_splits(BH, max(1, max_C), max_tex, D, num_sms=_sm_count(dev))
    if chosen_ms is not None:
        M_sp = int(chosen_ms)
        K_l = min(M_sp, max(1, K_l))
    ws = cik._get_workspace(dev, BH, G, D, max(1, max_C), M_sp, K_l)
    ws_bytes = sum(t.numel() * t.element_size() for t in ws.values() if isinstance(t, torch.Tensor))
    full_alloc_layer_bytes = (
        pool.nbytes()
        + B * H_kv * (slot_cap * 2 + raw_cap * 2) * D * 2
        + B * H_kv * D * 8
    )
    out["chosen_ms"] = chosen_ms
    out["full_alloc_layer_bytes"] = full_alloc_layer_bytes
    out["ws_bytes"] = ws_bytes

    del pool, pt, nc, k_ex_pool, v_ex_pool, s_q_all, s_k_all, tex_dev, slot_ids, out_buf
    torch.cuda.empty_cache()
    return out


@torch.no_grad()
def bench_e2e_closure_and_writekv(
    sess, decl_cache, k_sample, v_sample, lam_sample, H_q: int, lmeta: dict,
    num_model_layers: int, l2_buf: torch.Tensor, dev: torch.device,
):
    """Symmetric CUDAGraph GPU append/closure comparison across B in {1, 8, 16} under BOTH L2-warm and L2-cold!"""
    H_kv, D = k_sample.shape[1], k_sample.shape[3]
    d_rot = int(lmeta["d_rot"])
    inv_freq = lmeta["inv_freq"]

    cfg = ica.CascadeConfig(); cfg.set_preset("balanced")
    use_stride = ica.should_use_stride(D, d_rot, cfg)
    stride_m = (D // 64) if use_stride else 1
    signs = ica.get_rademacher(D, dev)
    class _Stub:
        pass
    stub = _Stub()
    if inv_freq is not None:
        stub._ic_inv_freq = inv_freq.to(dev).float().contiguous()
    w_d = ica.compute_phase_weights(stub, D, d_rot, cfg, dev)
    lam_b = lam_sample.to(dev)
    sk_b = (signs.view(1, 1, D) / (ica.stride_interleave(lam_b) if use_stride else lam_b)).contiguous()

    print(f"\n=== CUDAGraph GPU Append / Closure Overhead ({num_model_layers}L, H_q={H_q}, H_kv={H_kv}, D={D}) — Symmetric L2-Warm & L2-Cold ===", flush=True)
    print("Note: Both b12x write_kv (4o6k & 4o6kv) and IsoCast append/closure are timed under identical L2-warm and L2-cold regimes.", flush=True)
    print("Note: Staggered-serving ITL closure spike = B=1 closure; simultaneous-batch worst-case spike = B-request closure.", flush=True)
    out_stats = {}
    b1_spike_warm_ms = b1_spike_cold_ms = 0.0
    for B in (1, 8, 16):
        # 1. b12x write_kv for BOTH nvfp4_4o6k AND nvfp4_4o6kv (L2-warm & L2-cold)
        kc = torch.zeros((max(8, B), 128, H_kv, D // 2), device=dev, dtype=torch.uint8)
        vc = torch.zeros((max(8, B), 128, H_kv, D // 2), device=dev, dtype=torch.uint8)
        ks = torch.zeros((max(8, B), 128, H_kv, D // 16), device=dev, dtype=torch.uint8)
        vs = torch.zeros((max(8, B), 128, H_kv, D // 16), device=dev, dtype=torch.uint8)
        kB = k_sample[0, :, :B, :].transpose(0, 1).contiguous()
        vB = v_sample[0, :, :B, :].transpose(0, 1).contiguous()
        slots_B = torch.arange(B, device=dev, dtype=torch.int64) * 128

        b12x_times = {}
        for kv_dt in ("nvfp4_4o6k", "nvfp4_4o6kv"):
            decl = get_b12x_decl(sess, decl_cache, B, H_q, H_kv, D, 128, kv_dt, True, None, 1, 16, None, 4, dev)
            w_fn = lambda decl=decl: paged_decode.write_kv(
                decl, key=kB, value=vB, k_cache=kc, v_cache=vc, slot_mapping=slots_B, k_scales=ks, v_scales=vs
            )
            b12x_times[kv_dt] = (time_graph_gpu(w_fn), time_graph_l2flush(w_fn, l2_buf, warmup=3, reps=15))

        # 2. IsoCast: fused 1-kernel steady append AND cross-layer batched + 1-layer staggered 512-tok SB closure!
        # Single-layer views for steady 1-tok fused append & 1-layer-per-step staggered closure (uses 64-tok slack in ExactTailPool)
        pool_1l = cik.PagedIsoCastPool(max(4, B * 2), H_kv, D, dev, allow_grow=False)
        pt_1l = torch.arange(B, device=dev, dtype=torch.int32).view(B, 1)
        vref_1l = (torch.ones((B, H_kv, 1), device=dev, dtype=torch.float32) * 10.0, 4)
        k_sb_1l = k_sample[:, :, 4:516, :].expand(B, -1, -1, -1).contiguous()
        v_sb_1l = v_sample[:, :, 4:516, :].expand(B, -1, -1, -1).contiguous()
        k_ex_1l = torch.empty((B, H_kv, 768, D), device=dev, dtype=torch.bfloat16)
        v_ex_1l = torch.empty((B, H_kv, 768, D), device=dev, dtype=torch.bfloat16)
        raw_k_1l = torch.empty((B, H_kv, 704, D), device=dev, dtype=torch.bfloat16)
        raw_v_1l = torch.empty((B, H_kv, 704, D), device=dev, dtype=torch.bfloat16)
        raw_k_1l[:, :, :640, :].copy_(k_sample[:, :, 4:644, :].expand(B, -1, -1, -1))
        raw_v_1l[:, :, :640, :].copy_(v_sample[:, :, 4:644, :].expand(B, -1, -1, -1))
        k1_b = k_sample[:, :, 0:1, :].expand(B, -1, -1, -1).contiguous()
        v1_b = v_sample[:, :, 0:1, :].expand(B, -1, -1, -1).contiguous()
        lam_1l = lam_b.expand(B, -1, -1).contiguous()
        sk_1l = sk_b.expand(B, -1, -1).contiguous()
        nc_dev = torch.full((B,), 16, device=dev, dtype=torch.int32)
        tex_dev = torch.full((B,), 644, device=dev, dtype=torch.int32)

        # Fused 1-kernel steady append (writes raw_k/raw_v[128] + transformed k_ex/v_ex[132] in ONE launch!)
        fused_append_fn = lambda: cik.transform_exact_v3_cuda(
            k1_b, v1_b, signs, sk_1l, k_ex_1l, v_ex_1l, 132, stride_m,
            k_raw_out=raw_k_1l, v_raw_out=raw_v_1l, raw_tok_off=128,
        )
        ic_fused_w = time_graph_gpu(fused_append_fn)
        ic_fused_c = time_graph_l2flush(fused_append_fn, l2_buf, warmup=3, reps=15)

        # Single-layer closure (used for 1-layer-per-step staggered closure inside ExactTailPool's 64-tok slack)
        def _do_closure_1l():
            cik.bisect_and_pack_v3_cuda(
                k_sb_1l, v_sb_1l, signs, lam_d=lam_1l, signs_k=sk_1l, w_d=w_d,
                lam_v=cfg.joint_kv_bisect_lam, phase_cluster=cfg.phase_cluster,
                v_ref_state=vref_1l, stride_m=stride_m, pool=pool_1l, page_table=pt_1l, page_off=0,
            )
            cik.transform_exact_v3_cuda(
                raw_k_1l[:, :, 512:640, :], raw_v_1l[:, :, 512:640, :], signs, sk_1l, k_ex_1l, v_ex_1l, 4, stride_m,
                k_raw_out=raw_k_1l, v_raw_out=raw_v_1l, raw_tok_off=0,
            )
            nc_dev.fill_(32)
            tex_dev.fill_(132)

        sb_1l_w = time_graph_gpu(_do_closure_1l, warmup=3, reps=15)
        sb_1l_c = time_graph_l2flush(_do_closure_1l, l2_buf, warmup=3, reps=15)

        # Cross-layer batched closure: pack ALL num_model_layers in ONE GPU wave into a unified multi-layer pool!
        BL = num_model_layers * B
        pool_all = cik.PagedIsoCastPool(BL, H_kv, D, dev, allow_grow=False)
        pt_all = torch.arange(BL, device=dev, dtype=torch.int32).view(BL, 1)
        vref_all = (torch.ones((BL, H_kv, 1), device=dev, dtype=torch.float32) * 10.0, 4)
        k_sb_all = k_sample[:, :, 4:516, :].expand(BL, -1, -1, -1).contiguous()
        v_sb_all = v_sample[:, :, 4:516, :].expand(BL, -1, -1, -1).contiguous()
        k_ex_all = torch.empty((BL, H_kv, 768, D), device=dev, dtype=torch.bfloat16)
        v_ex_all = torch.empty((BL, H_kv, 768, D), device=dev, dtype=torch.bfloat16)
        raw_k_all = torch.empty((BL, H_kv, 704, D), device=dev, dtype=torch.bfloat16)
        raw_v_all = torch.empty((BL, H_kv, 704, D), device=dev, dtype=torch.bfloat16)
        raw_k_all[:, :, :640, :].copy_(k_sample[:, :, 4:644, :].expand(BL, -1, -1, -1))
        raw_v_all[:, :, :640, :].copy_(v_sample[:, :, 4:644, :].expand(BL, -1, -1, -1))
        lam_all = lam_b.expand(BL, -1, -1).contiguous()
        sk_all = sk_b.expand(BL, -1, -1).contiguous()

        def _do_closure_batched_all_layers():
            cik.bisect_and_pack_v3_cuda(
                k_sb_all, v_sb_all, signs, lam_d=lam_all, signs_k=sk_all, w_d=w_d,
                lam_v=cfg.joint_kv_bisect_lam, phase_cluster=cfg.phase_cluster,
                v_ref_state=vref_all, stride_m=stride_m, pool=pool_all, page_table=pt_all, page_off=0,
            )
            cik.transform_exact_v3_cuda(
                raw_k_all[:, :, 512:640, :], raw_v_all[:, :, 512:640, :], signs, sk_all, k_ex_all, v_ex_all, 4, stride_m,
                k_raw_out=raw_k_all, v_raw_out=raw_v_all, raw_tok_off=0,
            )
            nc_dev.fill_(32)
            tex_dev.fill_(132)

        sb_batched_all_w_us = time_graph_gpu(_do_closure_batched_all_layers, warmup=3, reps=15)
        sb_batched_all_c_us = time_graph_l2flush(_do_closure_batched_all_layers, l2_buf, warmup=3, reps=15)
        sb_batched_1l_w = sb_batched_all_w_us / num_model_layers
        sb_batched_1l_c = sb_batched_all_c_us / num_model_layers

        if B == 1:
            b1_spike_warm_ms = sb_batched_all_w_us / 1000.0
            b1_spike_cold_ms = sb_batched_all_c_us / 1000.0
        sim_spike_warm_ms = sb_batched_all_w_us / 1000.0
        sim_spike_cold_ms = sb_batched_all_c_us / 1000.0
        ic_amort_w = ic_fused_w + sb_batched_1l_w / 512.0
        ic_amort_c = ic_fused_c + sb_batched_1l_c / 512.0

        print(
            f"  B={B:2d} | b12x 4k/4kv (warm|cold): {b12x_times['nvfp4_4o6k'][0]:5.2f}/{b12x_times['nvfp4_4o6kv'][0]:5.2f}u | "
            f"{b12x_times['nvfp4_4o6k'][1]:5.2f}/{b12x_times['nvfp4_4o6kv'][1]:5.2f}u | "
            f"IC fused+sb/512 (warm|cold): {ic_amort_w:5.2f}u | {ic_amort_c:5.2f}u | "
            f"SB batched {num_model_layers}L stag/simul (cold): {b1_spike_cold_ms:.2f}/{sim_spike_cold_ms:.2f} ms "
            f"(1L-staggered: {sb_1l_c/1000.0:.2f} ms)",
            flush=True,
        )
        out_stats[f"B{B}"] = {
            "b12x_4o6k_warm_cold_us_1l": b12x_times["nvfp4_4o6k"],
            "b12x_4o6kv_warm_cold_us_1l": b12x_times["nvfp4_4o6kv"],
            "ic_fused_append_warm_cold_us_1l": (ic_fused_w, ic_fused_c),
            "ic_sb_closure_1l_warm_cold_us": (sb_1l_w, sb_1l_c),
            "ic_sb_closure_batched_warm_cold_us_1l": (sb_batched_1l_w, sb_batched_1l_c),
            "ic_sb_staggered_spike_warm_cold_ms": (b1_spike_warm_ms, b1_spike_cold_ms),
            "ic_sb_simultaneous_spike_warm_cold_ms": (sim_spike_warm_ms, sim_spike_cold_ms),
            "ic_sb_1layer_stagger_spike_warm_cold_ms": (sb_1l_w / 1000.0, sb_1l_c / 1000.0),
            "ic_total_amort_fused_warm_cold_us_1l": (ic_amort_w, ic_amort_c),
        }
        del kc, vc, ks, vs, pool_1l, pt_1l, nc_dev, tex_dev, k_sb_1l, v_sb_1l, k_ex_1l, v_ex_1l, raw_k_1l, raw_v_1l
        del pool_all, pt_all, k_sb_all, v_sb_all, k_ex_all, v_ex_all, raw_k_all, raw_v_all, lam_all, sk_all
        cik._PACK_WORKSPACES.clear()
        torch.cuda.empty_cache()
    return out_stats


def assemble_batch(snap: dict, li: int, B: int, dev: torch.device):
    """Build B requests from independent streams, indexing q_positions from the END so B=1 uses exact full L_doc!"""
    streams = snap["streams"]
    n_docs = len(streams)
    k_list, v_list, lam_list, q_l, r_l = [], [], [], [], []
    for b in range(B):
        d_i = b % n_docs
        ld = streams[d_i]["layers"][li]
        q_i = (len(ld["kv_lens"]) - 1) - (b // n_docs)
        L_qi = ld["kv_lens"][q_i]
        k_list.append(ld["k"][:, :, :L_qi, :].to(dev))
        v_list.append(ld["v"][:, :, :L_qi, :].to(dev))
        lam_list.append(ld["lam_v3"])
        q_l.append(ld["q_list"][q_i : q_i + 1].to(dev))
        r_l.append(ld["out_sdpa_list"][q_i : q_i + 1].squeeze(1).to(dev))
    return k_list, v_list, lam_list, torch.cat(q_l, dim=0).contiguous(), torch.cat(r_l, dim=0).contiguous()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kv-dir", default=default_kv_dir())
    ap.add_argument("--max-length", type=int, default=262144, help="Maximum context length to benchmark (e.g. 131072 or 32768)")
    ap.add_argument("--presoak-sec", type=float, default=30.0, help="GPU thermal/clock pre-soak duration in seconds")
    ap.add_argument("--no-diagnostics", action="store_true", help="Omit MW-NVFP4 and IsoCast eps=0 ceiling diagnostic rows")
    ap.add_argument("--append-only-update", action="store_true", help="Re-benchmark only append_closure and update existing --json-out in place")
    ap.add_argument("--json-out", default="auto", help="JSON output path (default: results/<model>_stage3_showdown.json; pass '' to disable)")
    args = ap.parse_args()
    lengths = [L for L in LENGTHS if L <= args.max_length]
    assert lengths, f"No lengths <= {args.max_length}"
    inc_diag = not args.no_diagnostics

    snap0 = torch.load(os.path.join(args.kv_dir, f"indep_kv_{LENGTHS[0]}.pt"), map_location="cpu", weights_only=False)
    num_model_layers = int(snap0["num_model_layers"])
    save_layers = list(snap0["save_layers"])
    layer_meta = snap0["layer_meta"]
    model_name = snap0["model"]
    H_q = int(snap0["H_q"])
    json_path = _default_json_path(model_name, "stage3_showdown") if args.json_out == "auto" else args.json_out

    if args.append_only_update:
        assert json_path and os.path.exists(json_path), f"--append-only-update requires existing {json_path}"
        with open(json_path, "r") as f:
            existing_check = json.load(f)
        assert existing_check.get("model") == model_name, (
            f"--append-only-update model mismatch: {existing_check.get('model')} vs {model_name}"
        )
        assert int(existing_check.get("num_model_layers", -1)) == num_model_layers, (
            f"--append-only-update layer mismatch: {existing_check.get('num_model_layers')} vs {num_model_layers}"
        )

    dev = torch.device("cuda:0")
    presoak_gpu(dev, args.presoak_sec)
    telemetry_start = _query_gpu_telemetry(dev.index)
    l2_buf = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device=dev)

    print(f"=== INTERLEAVED SHOWDOWN: {model_name} ({num_model_layers}L, H_q={H_q}, H_kv={snap0['H_kv']}, D={snap0['D']}) ===", flush=True)
    print("ALL methods timed INTERLEAVED in the SAME run on independent document streams + stratified mod-512 offsets + 2x L2 flush.", flush=True)
    print("FI-BF16/FP8-TH sweep HND/NHD x ps{16,64,128} (+ b12x BF16); b12x NVFP4 tunes ps/split_kv/ms/hs/sr/ns/mt on L0, locked statically.", flush=True)
    print(f"FullVRAM = full {num_model_layers}L allocated KV pools (+ ExactTailPool + raw_tail for IsoCast) + 1x decode workspace scratchpad.", flush=True)
    print(
        f"{'Config':<12s} {'Docs':>4s} | {'FI-BF16':>7s} | {'FI-FP8T':>7s} | {'FP4-4k':>7s} | {'FP4-4kv':>7s} {'(ps/ms/h/r)':>11s} | "
        f"{'IC-e=0':>7s} | {'IC-acc':>7s} | {'IC-bal':>7s} | {'IC-fst':>7s} | {'Bal/FP4':>7s} | "
        f"{'FullVRAM FP4/IC(WS)':>19s} | {'RL2 FP8T / 4k / MW4k / MW4kv / ICb':>34s}",
        flush=True,
    )
    print("-" * 178, flush=True)

    json_out = {
        "model": model_name, "num_model_layers": num_model_layers, "save_layers": save_layers,
        "presoak_sec": args.presoak_sec, "gpu_telemetry_start": telemetry_start, "rows": [],
    }
    decl_cache = {}
    with PreparationSession(device=dev, autotune=False) as sess:
        ld0 = snap0["streams"][0]["layers"][save_layers[0]]
        json_out["append_closure"] = bench_e2e_closure_and_writekv(
            sess, decl_cache, ld0["k"].to(dev), ld0["v"].to(dev), ld0["lam_v3"], H_q,
            layer_meta[save_layers[0]], num_model_layers, l2_buf, dev,
        )
        print("", flush=True)
        del snap0
        gc.collect()

        if args.append_only_update:
            with open(json_path, "r") as f:
                existing = json.load(f)
            existing["append_closure"] = json_out["append_closure"]
            existing["append_closure_presoak_sec"] = args.presoak_sec
            existing["append_closure_telemetry_start"] = telemetry_start
            existing["append_closure_telemetry_end"] = _query_gpu_telemetry(dev.index)
            with open(json_path, "w") as f:
                json.dump(existing, f, indent=2)
            print(f"Updated append_closure in {json_path}", flush=True)
            return

        def _run_batch_across_layers(cfg_label, n_docs_used, get_layer_batch_fn, is_ragged: bool = False):
            cik._WORKSPACES.clear()
            t_bf = []; t_fp8 = []; t_4k = []; t_4kv = []
            t_e0 = []; t_acc = []; t_bal = []; t_fst = []
            rl_fp8 = []; rl_4k = []; rl_4kv = []; rl_mw4k = []; rl_mw4kv = []; rl_e0 = []; rl_acc = []; rl_bal = []; rl_fst = []
            locked_bf = None
            locked_fp8 = None
            locked_b12x = None
            locked_ic_ms = None
            vram_fp4_g = vram_ic_full_g = ws_ic_mb = 0.0
            for idx_l, li in enumerate(save_layers):
                k_list, v_list, lam_list, q_b, ref_b, om = get_layer_batch_fn(li)
                lm = layer_meta[li]
                sm_sc = float(lm["scaling"])
                bf_r = bench_fi_paged(sess, decl_cache, k_list, v_list, q_b, ref_b, sm_sc, "bf16", l2_buf, dev, is_ragged=is_ragged, locked_cfg=locked_bf)
                fp8_r = bench_fi_paged(sess, decl_cache, k_list, v_list, q_b, ref_b, sm_sc, "fp8_th", l2_buf, dev, is_ragged=is_ragged, locked_cfg=locked_fp8)
                fp4_r = bench_b12x_tuned(sess, decl_cache, k_list, v_list, q_b, ref_b, sm_sc, l2_buf, dev, compute_mw=inc_diag, is_ragged=is_ragged, locked_cfg=locked_b12x)
                ic_r = bench_isocast_all_presets(
                    k_list, v_list, lam_list, q_b, ref_b, om, lm, l2_buf, dev,
                    include_ceiling=inc_diag, is_ragged=is_ragged,
                    locked_ms=locked_ic_ms, tune_ms=(idx_l == 0),
                )

                if idx_l == 0:
                    locked_bf = bf_r[5]
                    locked_fp8 = fp8_r[5]
                    locked_b12x = fp4_r["shared_cfg"]
                    locked_ic_ms = ic_r["chosen_ms"]

                t_bf.append(bf_r[0]); t_fp8.append(fp8_r[0])
                t_4k.append(fp4_r["nvfp4_4o6k"][0]); t_4kv.append(fp4_r["nvfp4_4o6kv"][0])
                if inc_diag:
                    t_e0.append(ic_r["ceil"][0]); rl_e0.append((ic_r["ceil"][1], ic_r["ceil"][2]))
                t_acc.append(ic_r["acc"][0]); t_bal.append(ic_r["bal"][0]); t_fst.append(ic_r["fast"][0])
                rl_fp8.append((fp8_r[3], fp8_r[4]))
                rl_4k.append((fp4_r["nvfp4_4o6k"][4], fp4_r["nvfp4_4o6k"][5]))
                rl_4kv.append((fp4_r["nvfp4_4o6kv"][4], fp4_r["nvfp4_4o6kv"][5]))
                rl_mw4k.append(fp4_r["mw_4o6k_rl2"])
                rl_mw4kv.append(fp4_r["mw_4o6kv_rl2"])
                rl_acc.append((ic_r["acc"][1], ic_r["acc"][2]))
                rl_bal.append((ic_r["bal"][1], ic_r["bal"][2]))
                rl_fst.append((ic_r["fast"][1], ic_r["fast"][2]))

                # Both 4o6k and 4o6kv share the exact same locked config -> identical KV + scratch VRAM!
                vram_fp4_g = (fp4_r["nvfp4_4o6k"][2] * num_model_layers + fp4_r["nvfp4_4o6k"][3]) / (1024 ** 3)
                vram_ic_full_g = (ic_r["full_alloc_layer_bytes"] * num_model_layers + ic_r["ws_bytes"]) / (1024 ** 3)
                ws_ic_mb = ic_r["ws_bytes"] / (1024 ** 2)
                del k_list, v_list, lam_list, q_b, ref_b
                torch.cuda.empty_cache()

            def _avg(a): return sum(a) / len(a)
            def _pair(a): return (_avg([x[0] for x in a]), max(x[1] for x in a))
            # Shared locked decode kernel -> average of 4o6k & 4o6kv eliminates best-of-2 min jitter bias!
            m_fp4 = 0.5 * (_avg(t_4k) + _avg(t_4kv))
            w_ps, w_sk, w_ms, w_hs, w_sr, w_ns, w_mt = locked_b12x
            ms_s = "ns" if (not w_sk) else ("def" if w_ms is None else str(w_ms))
            cfg_str = f"{w_ps}/{ms_s}/{w_hs}/{w_sr}"
            e0_str = f"{_avg(t_e0):6.1f}u" if inc_diag else "   n/a "
            mw4k_s = f"{_pair(rl_mw4k)[0]:.3f}" if inc_diag else "  n/a"
            mw4kv_s = f"{_pair(rl_mw4kv)[0]:.3f}" if inc_diag else "  n/a"
            print(
                f"{cfg_label:<12s} {n_docs_used:2d}d | {_avg(t_bf):6.1f}u | {_avg(t_fp8):6.1f}u | "
                f"{_avg(t_4k):6.1f}u | {_avg(t_4kv):6.1f}u {cfg_str:>11s} | "
                f"{e0_str} | {_avg(t_acc):6.1f}u | {_avg(t_bal):6.1f}u | {_avg(t_fst):6.1f}u | "
                f"{m_fp4/_avg(t_bal):6.2f}x | {vram_fp4_g:5.1f}/{vram_ic_full_g:5.1f}G({ws_ic_mb:3.0f}M) | "
                f"{_pair(rl_fp8)[0]:.3f}/{_pair(rl_4k)[0]:.3f}/{mw4k_s}/{mw4kv_s}/{_pair(rl_bal)[0]:.3f}",
                flush=True,
            )
            json_out["rows"].append({
                "config": cfg_label, "n_indep_docs": n_docs_used,
                "fi_bf16_cfg": str(locked_bf), "fi_fp8_cfg": str(locked_fp8), "ic_locked_ms": locked_ic_ms,
                "b12x_shared_cfg": {"ps": w_ps, "split_kv": w_sk, "max_splits": w_ms, "head_splits": w_hs, "stage_rows": w_sr, "num_stages": w_ns, "min_tiles": w_mt},
                "us": {
                    "bf16": _avg(t_bf), "fp8_th": _avg(t_fp8), "fp4_4o6k": _avg(t_4k), "fp4_4o6kv": _avg(t_4kv),
                    "fp4_mean": m_fp4,
                    "ic_ceil": _avg(t_e0) if inc_diag else None, "ic_acc": _avg(t_acc), "ic_bal": _avg(t_bal), "ic_fast": _avg(t_fst),
                },
                "vram_gib": {"fp4_full": vram_fp4_g, "ic_full": vram_ic_full_g, "ic_ws_mb": ws_ic_mb},
                "rl2_mean_max": {
                    "fp8_th": _pair(rl_fp8), "fp4_4o6k": _pair(rl_4k), "fp4_4o6kv": _pair(rl_4kv),
                    "mw_4o6k": _pair(rl_mw4k) if inc_diag else None,
                    "mw_4o6kv": _pair(rl_mw4kv) if inc_diag else None,
                    "ic_ceil": _pair(rl_e0) if inc_diag else None,
                    "ic_acc": _pair(rl_acc), "ic_bal": _pair(rl_bal), "ic_fast": _pair(rl_fst),
                },
            })

        for L in lengths:
            snap = torch.load(os.path.join(args.kv_dir, f"indep_kv_{L}.pt"), map_location="cpu", weights_only=False)
            n_docs = int(snap["n_indep_docs"])
            for B in BATCHES:
                def _get_u(li, _snap=snap, _B=B):
                    kl, vl, ll, qb, rb = assemble_batch(_snap, li, _B, dev)
                    om = _snap["streams"][0]["layers"][li]["omega_rms"].to(dev)
                    return kl, vl, ll, qb, rb, om
                _run_batch_across_layers(f"L={L//1024:3d}K B={B:2d}", min(B, n_docs), _get_u, is_ragged=False)
            del snap
            gc.collect()

        # Ragged B=8: 8 genuinely distinct independent documents covering ALL 8 mod-512 offsets (low CPU RAM!)
        max_L = lengths[-1]
        if max_L >= 262144:
            rag_specs = [(8192, 7), (16384, 3), (32768, 4), (32768, 5), (65536, 6), (131072, 1), (131072, 2), (262144, 0)]
        elif max_L >= 131072:
            rag_specs = [(8192, 7), (16384, 3), (32768, 4), (32768, 5), (65536, 6), (65536, 2), (131072, 1), (131072, 0)]
        elif max_L >= 32768:
            rag_specs = [(8192, 7), (8192, 6), (16384, 3), (16384, 4), (16384, 5), (32768, 2), (32768, 1), (32768, 0)]
        else:
            rag_specs = []
        if rag_specs:
            print(f"\n=== Ragged B=8 ({[L//1024 for L, _ in rag_specs]}K; 8 Independent Docs Covering All 8 Mod-512 Offsets) ===", flush=True)
            rag_streams = []
            om_by_layer = {}
            for L_need in sorted({x[0] for x in rag_specs}):
                sp = torch.load(os.path.join(args.kv_dir, f"indep_kv_{L_need}.pt"), map_location="cpu", weights_only=False)
                if not om_by_layer:
                    for li in save_layers:
                        om_by_layer[li] = sp["streams"][0]["layers"][li]["omega_rms"]
                for Lb, d_i in rag_specs:
                    if Lb == L_need:
                        rag_streams.append((Lb, d_i, sp["streams"][d_i]))
                del sp
                gc.collect()
            order_map = {(Lb, d_i): st for Lb, d_i, st in rag_streams}
            ordered_rag = [order_map[k] for k in rag_specs]

            def _get_rag(li):
                k_l, v_l, lam_l, q_l, r_l = [], [], [], [], []
                for st in ordered_rag:
                    ld = st["layers"][li]
                    L_eff = ld["kv_lens"][-1]
                    k_l.append(ld["k"][:, :, :L_eff, :].to(dev))
                    v_l.append(ld["v"][:, :, :L_eff, :].to(dev))
                    lam_l.append(ld["lam_v3"])
                    q_l.append(ld["q_list"][-1:].to(dev))
                    r_l.append(ld["out_sdpa_list"][-1:].squeeze(1).to(dev))
                return k_l, v_l, lam_l, torch.cat(q_l, dim=0).contiguous(), torch.cat(r_l, dim=0).contiguous(), om_by_layer[li].to(dev)

            _run_batch_across_layers("Ragged B=8", 8, _get_rag, is_ragged=True)

    json_out["gpu_telemetry_end"] = _query_gpu_telemetry(dev.index)
    if json_path:
        os.makedirs(os.path.dirname(json_path) or ".", exist_ok=True)
        with open(json_path, "w") as f:
            json.dump(json_out, f, indent=2)
        print(f"Saved JSON results to {json_path}", flush=True)


if __name__ == "__main__":
    main()
