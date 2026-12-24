"""
Phase 3 — Track 2: IsoCast Adversarial Lost-Token & Per-Layer Softmax Mass Benchmark
across Qwen3-30B-A3B (48L), Llama-3.1-8B-Instruct (32L), and Mistral-7B-Instruct-v0.3 (32L).

Evaluates all Track 2 methods on identical BF16 prefills/histories:
  1. Dense Baselines & Controls:
     - bf16, fp8_th (264 B/tok), nvfp4_4o6k (144 B/tok),
       mw_nvfp4_4o6k (MW-NVFP4*), mw_nvfp4_4o6k_h64 (MW-NVFP4* + H64, lambda=1, WITH live multi-layer KL!)
  2. IsoCast Presets & Zero-Byte Outlier-Guard Variant:
     - ic_dense (eps=0), ic_acc (0.03), ic_bal (0.10), ic_fast (0.20)
     - ic_maxe_bal (0.10) & ic_maxe_fast (0.20): replaces cell RMS rho_{1,c} with zero-extra-byte
       max_{i in I_c} e_i in the Tier-2 promotion inequality!
  3. Sparse & Permanent-Eviction Competitors:
     - quest_gqa_12 (~77.5 B/tok), quest_gqa_25 (~144 B/tok)
     - multipole_gqa_10 (~66.4 B/tok), multipole_gqa_25 (~142 B/tok)
     - snapkv_30 & h2o_30 (Permanent eviction at matched ~3.3x memory compression = 30% retained KV budget,
       with dedicated Turn-1 vs Turn-2 tracking on S3_GraphWalks_TwoTurn & S1_MRCR_Crowding!)

Outputs tidy Parquet + CSV logs and JSON summaries in `results/lost_token_study/isocast/<model_slug>/`.
ZERO modifications to timed kernel fast paths in `isocast_cutedsl.py` or `isometric_cascade_attn.py`.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
WORKTREE_ROOT = SCRIPT_DIR.parent.parent
EVAL_DIR = SCRIPT_DIR.parent / "eval"
for p in (str(WORKTREE_ROOT), str(SCRIPT_DIR), str(EVAL_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import isometric_cascade_attn as ica
from lost_token_common import (
    MAX_GEN_BY_SLICE,
    SLICES,
    assert_strict_far_placement,
    default_results_dir,
    default_suite_dir,
    get_model_spec,
    isocast_far_end,
    score_slice_output,
)
from build_lost_token_suite import load_shard_examples
from metrics_lost_mass import (
    TiledSoftmaxRef,
    bisect_cells_with_perm,
    compute_isocast_layer_metrics,
    compute_tiled_softmax_ref_fp64,
    compute_token_eviction_layer_metrics,
)

TF_KL_STEPS = 32
OBS_WINDOW = 32
H2O_SAMPLE_Q = 64
EVICT_RETENTION_FRAC = 0.30

ALL_ISOCAST_METHODS = [
    "bf16",
    "fp8_th",
    "nvfp4_4o6k",
    "mw_nvfp4_4o6k",
    "mw_nvfp4_4o6k_h64",
    "ic_dense",
    "ic_acc",
    "ic_bal",
    "ic_fast",
    "ic_maxe_bal",
    "ic_maxe_fast",
    "quest_gqa_12",
    "quest_gqa_25",
    "multipole_gqa_10",
    "multipole_gqa_25",
    "snapkv_30",
    "h2o_30",
]

SMOKE_METHODS = ["bf16", "ic_bal"]

_E2M1_POS = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


# =============================================================================
# 1. Pure-PyTorch Quantizer, Eviction Mask, & Per-Layer Method Simulators
#    (CPU & GPU Compatible, Zero [H_q, T_k] Materialization!)
# =============================================================================

def compute_p_tight(ell: torch.Tensor, U: torch.Tensor, m_est: torch.Tensor, l_est: torch.Tensor) -> torch.Tensor:
    a_l = ell - m_est
    b_u = U - m_est
    m_loc = torch.clamp(b_u, min=0.0)
    num = torch.exp((a_l - m_loc).clamp(min=-80.0)) + torch.exp((b_u - m_loc).clamp(min=-80.0))
    den = l_est * torch.exp((-m_loc).clamp(min=-80.0)) + torch.exp((b_u - m_loc).clamp(min=-80.0)) + 1e-12
    return num / den


@torch.no_grad()
def quant_dequant_nvfp4_4o6(x: torch.Tensor, tile_n: int = 4096, use_4o6: bool = True) -> torch.Tensor:
    """Exact block-16 E2M1 FP4 with optional adaptive 4/6 min-MSE scale (matches b12x NVFP4 4o6k/4o6kv)."""
    dev = x.device
    pos_grid = torch.tensor(_E2M1_POS, device=dev, dtype=torch.float32)
    mids = 0.5 * (pos_grid[:-1] + pos_grid[1:])
    orig_shape = x.shape
    flat = x.float().reshape(-1, 16)
    out = torch.empty_like(flat)
    n_blk = flat.shape[0]
    step = tile_n * 8

    def _q_div(xb: torch.Tensor, div_val: float) -> torch.Tensor:
        amax = xb.abs().amax(dim=-1, keepdim=True)
        sc = (amax / div_val).clamp(min=2.0 ** -9, max=448.0).to(torch.float8_e4m3fn).float()
        u = (xb / sc).clamp(-6.0, 6.0)
        idx = torch.bucketize(u.abs(), mids)
        qmag = pos_grid[idx]
        q = torch.where(u >= 0.0, qmag, -qmag) * sc
        return torch.where(amax > 0.0, q, torch.zeros_like(q))

    for s in range(0, n_blk, step):
        e = min(n_blk, s + step)
        xb = flat[s:e]
        q6 = _q_div(xb, 6.0)
        if use_4o6:
            q4 = _q_div(xb, 4.0)
            e6 = (xb - q6).pow(2).sum(dim=-1, keepdim=True)
            e4 = (xb - q4).pow(2).sum(dim=-1, keepdim=True)
            out[s:e] = torch.where(e4 < e6, q4, q6)
        else:
            out[s:e] = q6
    return out.reshape(orig_shape)


@torch.no_grad()
def quant_dequant_fp8_th(x: torch.Tensor) -> torch.Tensor:
    """Exact per-(token, head) FP8 E4M3FN quant-dequant."""
    xf = x.float()
    sc = (xf.abs().amax(dim=-1, keepdim=True) / 448.0).clamp(min=1e-6)
    return (xf / sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() * sc


@torch.no_grad()
def tiled_sdpa_raw_fp32(
    q_raw: torch.Tensor,    # [H_q, D]
    k_raw: torch.Tensor,    # [H_kv, T_k, D]
    v_raw: torch.Tensor,    # [H_kv, T_k, D]
    scale: float,
    tile_k: int = 4096,
    keep_mask: torch.Tensor | None = None,  # Optional [H_kv, T_k] bool (True = kept)
) -> torch.Tensor:
    """Memory-bounded exact online-softmax attention [H_q, D] without [H_q, T_k] allocation."""
    H_q, D = q_raw.shape
    H_kv, T_k, _ = k_raw.shape
    G = H_q // H_kv
    dev = q_raw.device
    q_g = (q_raw.float() * float(scale)).view(H_kv, G, D)
    m_r = torch.full((H_kv, G, 1), -float("inf"), device=dev, dtype=torch.float32)
    l_r = torch.zeros((H_kv, G, 1), device=dev, dtype=torch.float32)
    o_r = torch.zeros((H_kv, G, D), device=dev, dtype=torch.float32)
    for ts in range(0, T_k, tile_k):
        te = min(T_k, ts + tile_k)
        sc = torch.einsum("hgd,hnd->hgn", q_g, k_raw[:, ts:te].float())
        if keep_mask is not None:
            sc = sc.masked_fill(~keep_mask[:, ts:te].unsqueeze(1), -float("inf"))
        m_b = sc.amax(dim=-1, keepdim=True)
        m_n = torch.maximum(m_r, m_b)
        alpha = torch.where(torch.isfinite(m_r), torch.exp((m_r - m_n).clamp(min=-80.0)), torch.zeros_like(m_r))
        w = torch.where(torch.isfinite(sc), torch.exp((sc - m_n).clamp(min=-80.0)), torch.zeros_like(sc))
        l_r = l_r * alpha + w.sum(dim=-1, keepdim=True)
        o_r = o_r * alpha + torch.einsum("hgn,hnd->hgd", w, v_raw[:, ts:te].float())
        m_r = m_n
    return (o_r / l_r.clamp(min=1e-12)).reshape(H_q, D)


@torch.no_grad()
def compute_eviction_mask_tiled(
    q_queries: torch.Tensor,    # [W, H_q, D] (observation window for SnapKV, strided queries for H2O)
    q_positions: torch.Tensor,  # [W] int64 causal positions of those queries
    k_raw: torch.Tensor,        # [H_kv, T_k, D]
    scale: float,
    far_start: int,
    far_end: int,
    retention_frac: float = EVICT_RETENTION_FRAC,
    algo: str = "snapkv",       # "snapkv" (1D pool k=7) or "h2o" (cumulative causal mass)
    tile_k: int = 4096,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Memory-bounded tiled computation of permanent eviction mask (zero [W, H_q, T_k] allocation!).
    Always keeps 4 attention sinks [0..4) and trailing uncompressed local window [far_end..T_k),
    and retains top far tokens so TOTAL retained tokens == round(retention_frac * T_k) (~30%, 3.3x compression).
    Returns:
      evicted_mask: [H_kv, T_k] bool (True = PERMANENTLY EVICTED)
      keep_indices: [H_kv, K_keep] int64 sorted retained token indices per KV head
    """
    dev = k_raw.device
    W, H_q, D = q_queries.shape
    H_kv, T_k, _ = k_raw.shape
    G = H_q // H_kv
    far_span = max(0, far_end - far_start)
    fixed_keep = far_start + (T_k - far_end)
    total_budget = max(fixed_keep + 32, int(round(retention_frac * T_k)))
    far_keep = min(far_span, max(0, total_budget - fixed_keep))

    evicted = torch.zeros((H_kv, T_k), device=dev, dtype=torch.bool)
    if far_span == 0 or far_keep >= far_span:
        keep_idx = torch.arange(T_k, device=dev, dtype=torch.long).unsqueeze(0).expand(H_kv, -1).contiguous()
        return evicted, keep_idx

    q_g = (q_queries.float() * float(scale)).view(W, H_kv, G, D)
    q_pos = q_positions.to(dev)

    # Pass 1: tiled exact LSE per query (causal!)
    lse_q = torch.full((W, H_kv, G), -float("inf"), device=dev, dtype=torch.float32)
    for ts in range(0, T_k, tile_k):
        te = min(T_k, ts + tile_k)
        k_t = k_raw[:, ts:te].float()
        s_t = torch.einsum("whgd,hnd->whgn", q_g, k_t)
        pos_t = torch.arange(ts, te, device=dev, dtype=torch.long)
        causal = pos_t[None, :] <= q_pos[:, None]  # [W, nt]
        s_t = s_t.masked_fill(~causal[:, None, None, :], -float("inf"))
        lse_q = torch.logaddexp(lse_q, torch.logsumexp(s_t, dim=-1))

    # Pass 2: accumulate far-token importance scores [H_kv, far_span]
    scores_far = torch.zeros((H_kv, far_span), device=dev, dtype=torch.float32)
    for ts in range(far_start, far_end, tile_k):
        te = min(far_end, ts + tile_k)
        k_t = k_raw[:, ts:te].float()
        s_t = torch.einsum("whgd,hnd->whgn", q_g, k_t)
        pos_t = torch.arange(ts, te, device=dev, dtype=torch.long)
        causal = pos_t[None, :] <= q_pos[:, None]
        w_t = torch.where(
            causal[:, None, None, :],
            torch.exp((s_t - lse_q.unsqueeze(-1)).clamp(min=-80.0)),
            torch.zeros_like(s_t),
        )
        # Sum over observation queries & GQA query heads -> [H_kv, nt]
        scores_far[:, ts - far_start : te - far_start] = w_t.sum(dim=(0, 2))

    if algo == "snapkv":
        # SnapKV 1D pooling (kernel=7) preserves contiguous local phrase/needle clusters
        scores_far = F.avg_pool1d(scores_far.unsqueeze(1), kernel_size=7, stride=1, padding=3).squeeze(1)

    _, top_far = torch.topk(scores_far, k=far_keep, dim=-1, largest=True, sorted=False)
    top_far_abs = top_far + far_start  # [H_kv, far_keep]

    evicted[:, far_start:far_end] = True
    evicted.scatter_(1, top_far_abs, False)

    # Assemble sorted retained indices per KV head [H_kv, K_keep]
    sinks = torch.arange(0, far_start, device=dev, dtype=torch.long).unsqueeze(0).expand(H_kv, -1)
    locals_i = torch.arange(far_end, T_k, device=dev, dtype=torch.long).unsqueeze(0).expand(H_kv, -1)
    top_far_sorted, _ = torch.sort(top_far_abs, dim=-1)
    keep_idx = torch.cat([sinks, top_far_sorted, locals_i], dim=-1).contiguous()
    return evicted, keep_idx


@torch.no_grad()
def evaluate_isocast_layer_all_methods(
    q_raw: torch.Tensor,               # [H_q, D]
    k_raw: torch.Tensor,               # [H_kv, T_k, D]
    v_raw: torch.Tensor,               # [H_kv, T_k, D]
    lam_d: torch.Tensor,               # [1, H_kv, D]
    omega_rms: torch.Tensor,           # [H_kv, G]
    w_d: torch.Tensor,                 # [D]
    scale: float,
    d_rot: int,
    use_stride: bool,
    o_proj_weight: torch.Tensor | None,
    methods: list[str],
    gt_target_token_ids: list[int],
    *,
    far_end_override: int | None = None,
    eviction_masks: dict[str, torch.Tensor] | None = None,  # precomputed [H_kv, T_k] bool for snapkv_30 / h2o_30
) -> dict[str, dict[str, Any]]:
    """
    Evaluates ALL requested Track 2 methods on ONE layer with ONE exact tiled FP64 dense reference
    and ONE IsoCast cell pack! Returns dict[method -> Phase 2B metrics dict].
    """
    dev = q_raw.device
    H_q, D = q_raw.shape
    H_kv, T_k, _ = k_raw.shape
    G = H_q // H_kv
    N = 32
    S = 512

    far_end = far_end_override if far_end_override is not None else isocast_far_end(T_k - 1)
    far_span = max(0, far_end - 4)
    C = far_span // N

    # Exact tiled FP64 dense reference (zero [H_q, T_k]!)
    ref = compute_tiled_softmax_ref_fp64(
        q_raw, k_raw, v_raw, scale=scale, far_start=4, far_end=far_end, tile_k=4096
    )
    out_by_method: dict[str, dict[str, Any]] = {}
    method_set = set(methods)

    # Dummy empty cell index for dense baselines (0 pruned, 0 monopole)
    zero_mask = torch.zeros((H_kv, max(1, C)), device=dev, dtype=torch.bool)
    one_mask = torch.ones((H_kv, max(1, C)), device=dev, dtype=torch.bool)

    # ---- (A) IsoCast & IsoCast-MaxE ----
    need_ic = any(m.startswith("ic_") for m in method_set)
    if need_ic and C > 0:
        lam_1 = lam_d.to(dev).float()  # [1, H_kv, D]
        k_4d = k_raw.unsqueeze(0).float()
        v_4d = v_raw.unsqueeze(0).float()
        k_gauged = k_4d / lam_1.unsqueeze(2)
        q_gauged = (q_raw.float().view(1, H_q, 1, D) * lam_1.repeat_interleave(G, dim=1).unsqueeze(2)) * scale
        k_h = ica._rot_fwd(k_gauged, use_stride)
        v_h = ica._rot_fwd(v_4d, use_stride)
        q_h = ica._rot_fwd(q_gauged, use_stride)
        q_g = q_h.view(H_kv, G, D)
        q_norm = q_g.norm(dim=-1, keepdim=True)  # [H_kv, G, 1]

        # Exact anchor E = 4 sinks + trailing [far_end..T_k)
        k_ex = torch.cat([k_h[:, :, :4, :], k_h[:, :, far_end:T_k, :]], dim=2)[0]
        v_ex = torch.cat([v_h[:, :, :4, :], v_h[:, :, far_end:T_k, :]], dim=2)[0]
        s_ex = torch.einsum("hgd,hnd->hgn", q_g, k_ex)
        m_ex = s_ex.amax(dim=-1, keepdim=True)
        w_ex = torch.exp(s_ex - m_ex)
        l_ex = w_ex.sum(dim=-1, keepdim=True)
        o_ex = torch.einsum("hgn,hnd->hgd", w_ex, v_ex)

        # Phase-coherent bisection WITH exact token permutation tracking!
        k_cells, v_cells, tok_idx_4d = bisect_cells_with_perm(
            k_h[:, :, 4:far_end, :], v_h[:, :, 4:far_end, :],
            cell_size=N, super_block=S, lam_v=0.75,
            k_raw=k_gauged[:, :, 4:far_end, :],
            phase_cluster=True, d_rot=d_rot, use_stride=use_stride, w_d=w_d.to(dev),
            far_start=4,
        )
        k_f = k_cells[0].float()
        v_f = v_cells[0].float()
        tok_idx = tok_idx_4d[0]  # [H_kv, C, N]

        c_B = k_f.mean(dim=-2).to(torch.bfloat16).float()
        v_bar = v_f.mean(dim=-2).to(torch.bfloat16).float()
        v_bar_raw = ica._rot_inv(v_bar.unsqueeze(0), use_stride)[0]  # [H_kv, C, D]
        k_delta = k_f - c_B.unsqueeze(-2)
        v_delta = v_f - v_bar.unsqueeze(-2)

        k_msb_p, k_lsb_p, k_rms, k_err = ica.pack_tree_k(k_delta, use_fp8_codebooks=True)
        v_q4_p, v_scale = ica.pack_lm4_v(v_delta, use_fp8_codebooks=True)

        cells_per_sb = 16
        num_sb = C // cells_per_sb
        v_tot2 = v_f.pow(2).sum(dim=-1).mean(dim=-1)
        sb_tot2 = v_tot2.reshape(H_kv, num_sb, cells_per_sb).mean(dim=-1)
        cum_sum = sb_tot2.cumsum(dim=-1)
        sb_cnts = torch.arange(1, num_sb + 1, device=dev, dtype=torch.float32).view(1, num_sb)
        v_ref_cell = (cum_sum / sb_cnts).sqrt().clamp(min=1e-6).repeat_interleave(cells_per_sb, dim=-1)

        nu_max = (v_f.norm(dim=-1).amax(dim=-1) / v_ref_cell).to(torch.float16).float()
        nu1 = (v_delta.norm(dim=-1).pow(2).mean(dim=-1).sqrt() / v_ref_cell).to(torch.float16).float()
        k_err_f = k_err.float()
        rho1 = k_err_f.pow(2).mean(dim=-1).sqrt().to(torch.float16).float()
        max_e = k_err_f.amax(dim=-1).to(torch.float16).float()  # Zero-extra-byte IsoCast-MaxE guard!

        s_cent = torch.einsum("hgd,hcd->hgc", q_g, c_B)
        ell1 = torch.empty((H_kv, G, C), device=dev, dtype=torch.float32)
        U1 = torch.empty((H_kv, G, C), device=dev, dtype=torch.float32)
        disp2_1 = torch.empty((H_kv, G, C), device=dev, dtype=torch.float32)
        v_att_t1 = torch.empty((H_kv, G, C, D), device=dev, dtype=torch.float32)
        ell2 = torch.empty((H_kv, G, C), device=dev, dtype=torch.float32)
        v_att_t2 = torch.empty((H_kv, G, C, D), device=dev, dtype=torch.float32)

        for cs in range(0, C, 256):
            ce = min(C, cs + 256)
            k_q2_c = ica.unpack_2bit_k(k_msb_p[:, cs:ce], k_rms[:, cs:ce], use_fp8_codebooks=True)
            k_q4_c = ica.unpack_4bit_tree_k(k_msb_p[:, cs:ce], k_lsb_p[:, cs:ce], k_rms[:, cs:ce], use_fp8_codebooks=True)
            v_q4_c = v_bar[:, cs:ce].unsqueeze(-2) + ica.unpack_lm4_v(v_q4_p[:, cs:ce], v_scale[:, cs:ce], use_fp8_codebooks=True)

            s_q2_c = s_cent[:, :, cs:ce].unsqueeze(-1) + torch.einsum("hgd,hcnd->hgcn", q_g, k_q2_c)
            sig_c = q_norm.unsqueeze(-1) * k_err_f[:, cs:ce].unsqueeze(1)
            s_t1_c = s_q2_c + (0.5 * sig_c.pow(2)).clamp(max=1.0)
            U1[:, :, cs:ce] = (s_q2_c + 3.5 * sig_c).amax(dim=-1)
            lse1_c = torch.logsumexp(s_t1_c, dim=-1)
            ell1[:, :, cs:ce] = lse1_c
            p_in1 = torch.exp((s_t1_c - lse1_c.unsqueeze(-1)).clamp(min=-80.0))
            disp2_1[:, :, cs:ce] = (N * (p_in1 - 1.0 / N).pow(2).sum(dim=-1)).clamp(min=0.0).to(torch.float16).float()
            v_att_t1[:, :, cs:ce] = torch.einsum("hgcn,hcnd->hgcd", p_in1, v_q4_c)

            s_t2_c = s_cent[:, :, cs:ce].unsqueeze(-1) + torch.einsum("hgd,hcnd->hgcn", q_g, k_q4_c)
            lse2_c = torch.logsumexp(s_t2_c, dim=-1)
            ell2[:, :, cs:ce] = lse2_c
            p_in2 = torch.exp((s_t2_c - lse2_c.unsqueeze(-1)).clamp(min=-80.0))
            v_att_t2[:, :, cs:ce] = torch.einsum("hgcn,hcnd->hgcd", p_in2, v_q4_c)

        m_est = torch.maximum(m_ex, ell1.amax(dim=-1, keepdim=True))
        l_est = l_ex * torch.exp((m_ex - m_est).clamp(min=-80.0)) + torch.exp((ell1 - m_est).clamp(min=-80.0)).sum(dim=-1, keepdim=True)
        p_cell = torch.exp((ell1 - m_est).clamp(min=-80.0)) / (l_est + 1e-12)
        p_tight = compute_p_tight(ell1, U1, m_est, l_est)

        sig1_rms = q_norm * rho1.unsqueeze(1)
        sig1_maxe = q_norm * max_e.unsqueeze(1)
        # Match unmodified Pass2V3Kernel exactly: replacing cell_stats[..., 2] with max_e
        # feeds sig1 = qn * max_e into BOTH t2_g AND gamma = min(sqrt(d2 + sig1^2), 1.0)!
        gamma1_rms = (disp2_1 + sig1_rms.pow(2)).sqrt().clamp(max=1.0)
        gamma1_maxe = (disp2_1 + sig1_maxe.pow(2)).sqrt().clamp(max=1.0)
        om3 = omega_rms.to(dev).float().unsqueeze(-1)
        wp = om3 * p_cell
        pc_gqa = wp.pow(2).mean(dim=1).sqrt()
        pcg_gqa_rms = (wp * gamma1_rms).pow(2).mean(dim=1).sqrt()
        pcg_gqa_maxe = (wp * gamma1_maxe).pow(2).mean(dim=1).sqrt()
        pu_max_prn = (om3 * p_tight).amax(dim=1)
        p_tilde = wp.mean(dim=1)
        kappa_t2 = 2.0 * math.sqrt(2.0 * math.log(N))
        t2_score_rms = (om3 * p_tight * sig1_rms * (nu1.unsqueeze(1) + 2.0 * (1.0 - p_cell) * nu_max.unsqueeze(1))).amax(dim=1) * kappa_t2
        t2_score_maxe = (om3 * p_tight * sig1_maxe * (nu1.unsqueeze(1) + 2.0 * (1.0 - p_cell) * nu_max.unsqueeze(1))).amax(dim=1) * kappa_t2

        b_f1 = (2.0 * D + 6.0) / N + 0.25 * D + 4.0
        b_vbar = (2.0 * D) / N
        b_v4 = 0.5 * D + 2.0
        b_t2_krn = 0.5 * D + 2.0
        m_neg = torch.tensor(-float("inf"), device=dev, dtype=torch.float32)

        ic_specs = [
            ("ic_dense", 0.0, False),
            ("ic_acc", 0.03, False),
            ("ic_bal", 0.10, False),
            ("ic_fast", 0.20, False),
            ("ic_maxe_bal", 0.10, True),
            ("ic_maxe_fast", 0.20, True),
        ]
        for m_name, eps, use_maxe in ic_specs:
            if m_name not in method_set:
                continue
            if eps <= 0.0:
                prn = torch.zeros((H_kv, C), dtype=torch.bool, device=dev)
                mo = torch.zeros_like(prn)
                t1 = torch.zeros_like(prn)
                t2 = torch.ones_like(prn)
            else:
                prn = ((pc_gqa * nu_max) <= (0.25 * eps / max(1, C))) & ((pu_max_prn * nu_max) <= (0.25 * eps))
                rem = ~prn
                t2_sc = t2_score_maxe if use_maxe else t2_score_rms
                pcg_gqa_use = pcg_gqa_maxe if use_maxe else pcg_gqa_rms
                t2 = rem & (t2_sc > eps)
                mo = rem & (~t2) & ((pcg_gqa_use * nu1) <= (eps * (p_tilde + 1.0 / max(1, C))))
                t1 = rem & (~mo) & (~t2)

            lse_act = torch.where((mo | t1).unsqueeze(1), ell1, m_neg)
            lse_act = torch.where(t2.unsqueeze(1), ell2, lse_act)
            m_glob = torch.maximum(m_ex, lse_act.amax(dim=-1, keepdim=True))
            fix_ex = torch.exp((m_ex - m_glob).clamp(min=-80.0))
            w_mo = torch.where(mo.unsqueeze(1), torch.exp((ell1 - m_glob).clamp(min=-80.0)), torch.zeros_like(ell1))
            w_t1 = torch.where(t1.unsqueeze(1), torch.exp((ell1 - m_glob).clamp(min=-80.0)), torch.zeros_like(ell1))
            w_t2 = torch.where(t2.unsqueeze(1), torch.exp((ell2 - m_glob).clamp(min=-80.0)), torch.zeros_like(ell2))
            l_tot = l_ex * fix_ex + (w_mo + w_t1 + w_t2).sum(dim=-1, keepdim=True)
            o_num = (
                o_ex * fix_ex
                + torch.einsum("hgc,hcd->hgd", w_mo, v_bar)
                + torch.einsum("hgc,hgcd->hgd", w_t1, v_att_t1)
                + torch.einsum("hgc,hgcd->hgd", w_t2, v_att_t2)
            )
            o_meth = ica._rot_inv((o_num / (l_tot + 1e-12)).reshape(1, H_q, 1, D), use_stride).reshape(H_q, D)
            p_prn_f = float(prn.float().mean().item())
            p_t1_f = float(t1.float().mean().item())
            p_t2_f = float(t2.float().mean().item())
            b_far = b_f1 + (1.0 - p_prn_f) * b_vbar + (p_t1_f + p_t2_f) * b_v4 + p_t2_f * b_t2_krn

            out_by_method[m_name] = compute_isocast_layer_metrics(
                q_raw=q_raw, k_raw=k_raw, v_raw=v_raw, scale=scale, ref=ref,
                o_method=o_meth, prn_mask=prn, mo_mask=mo, t1_mask=t1, t2_mask=t2,
                token_indices=tok_idx, v_bar_raw=v_bar_raw, k_err=k_err_f, rho1=rho1,
                p_cell_hat=p_cell, o_proj_weight=o_proj_weight,
                gt_target_token_ids=gt_target_token_ids, effective_far_b_tok=b_far,
            )

        del k_f, v_f, k_delta, v_delta, k_msb_p, k_lsb_p, k_rms, k_err, v_q4_p, v_scale, v_att_t1, v_att_t2

    # ---- (B) Dense Baselines & Quantization Controls ----
    contig_tok_idx = (
        torch.arange(4, far_end, device=dev, dtype=torch.long).view(1, C, N).expand(H_kv, C, N).contiguous()
        if C > 0
        else torch.empty((H_kv, 0, N), device=dev, dtype=torch.long)
    )

    if "bf16" in method_set:
        out_by_method["bf16"] = compute_isocast_layer_metrics(
            q_raw=q_raw, k_raw=k_raw, v_raw=v_raw, scale=scale, ref=ref,
            o_method=ref.o_ref.float(), prn_mask=zero_mask[:, :C], mo_mask=zero_mask[:, :C],
            t1_mask=zero_mask[:, :C], t2_mask=one_mask[:, :C], token_indices=contig_tok_idx,
            o_proj_weight=o_proj_weight, gt_target_token_ids=gt_target_token_ids,
            effective_far_b_tok=4.0 * D,
        )

    for dense_m, b_far_d in [
        ("fp8_th", 2.0 * D + 8.0),
        ("nvfp4_4o6k", 1.125 * D),
        ("mw_nvfp4_4o6k", 1.125 * D),
        ("mw_nvfp4_4o6k_h64", 1.125 * D),
    ]:
        if dense_m not in method_set:
            continue
        if dense_m == "fp8_th":
            kq = quant_dequant_fp8_th(k_raw)
            vq = quant_dequant_fp8_th(v_raw)
            o_d = tiled_sdpa_raw_fp32(q_raw, kq, vq, scale)
        elif dense_m == "nvfp4_4o6k":
            kq = quant_dequant_nvfp4_4o6(k_raw, use_4o6=True)
            vq = quant_dequant_nvfp4_4o6(v_raw, use_4o6=False)
            o_d = tiled_sdpa_raw_fp32(q_raw, kq, vq, scale)
        elif dense_m == "mw_nvfp4_4o6k":
            kq = k_raw.float().clone()
            vq = v_raw.float().clone()
            if far_span > 0:
                kq[:, 4:far_end] = quant_dequant_nvfp4_4o6(k_raw[:, 4:far_end], use_4o6=True)
                vq[:, 4:far_end] = quant_dequant_nvfp4_4o6(v_raw[:, 4:far_end], use_4o6=False)
            o_d = tiled_sdpa_raw_fp32(q_raw, kq, vq, scale)
        else:
            # MW-NVFP4 (4o6k)* + H64 (lambda=1)
            k_rot = ica._rot_fwd(k_raw.unsqueeze(0).float(), use_stride)[0]
            v_rot = ica._rot_fwd(v_raw.unsqueeze(0).float(), use_stride)[0]
            q_rot = ica._rot_fwd(q_raw.view(1, H_q, 1, D).float(), use_stride).reshape(H_q, D)
            if far_span > 0:
                k_rot[:, 4:far_end] = quant_dequant_nvfp4_4o6(k_rot[:, 4:far_end], use_4o6=True)
                v_rot[:, 4:far_end] = quant_dequant_nvfp4_4o6(v_rot[:, 4:far_end], use_4o6=False)
            o_rot = tiled_sdpa_raw_fp32(q_rot, k_rot, v_rot, scale)
            o_d = ica._rot_inv(o_rot.view(1, H_q, 1, D), use_stride).reshape(H_q, D)
            del k_rot, v_rot

        out_by_method[dense_m] = compute_isocast_layer_metrics(
            q_raw=q_raw, k_raw=k_raw, v_raw=v_raw, scale=scale, ref=ref,
            o_method=o_d, prn_mask=zero_mask[:, :C], mo_mask=zero_mask[:, :C],
            t1_mask=zero_mask[:, :C], t2_mask=one_mask[:, :C], token_indices=contig_tok_idx,
            o_proj_weight=o_proj_weight, gt_target_token_ids=gt_target_token_ids,
            effective_far_b_tok=b_far_d,
        )

    # ---- (C) Quest-GQA & Multipole-GQA ----
    need_quest = any(m.startswith("quest_gqa_") for m in method_set)
    need_mp = any(m.startswith("multipole_gqa_") for m in method_set)
    if (need_quest or need_mp) and C > 0:
        q_raw_g = (q_raw.float() * scale).view(H_kv, G, D)
        k_ex_r = torch.cat([k_raw[:, :4].float(), k_raw[:, far_end:T_k].float()], dim=1)
        v_ex_r = torch.cat([v_raw[:, :4].float(), v_raw[:, far_end:T_k].float()], dim=1)
        s_ex_r = torch.einsum("hgd,hnd->hgn", q_raw_g, k_ex_r)
        m_ex_r = s_ex_r.amax(dim=-1, keepdim=True)
        w_ex_r = torch.exp(s_ex_r - m_ex_r)
        l_ex_r = w_ex_r.sum(dim=-1, keepdim=True)
        o_ex_r = torch.einsum("hgn,hnd->hgd", w_ex_r, v_ex_r)
        m_neg = torch.tensor(-float("inf"), device=dev, dtype=torch.float32)

        if need_quest:
            k_pg = k_raw[:, 4:far_end].float().reshape(H_kv, C, N, D)
            v_pg = v_raw[:, 4:far_end].float().reshape(H_kv, C, N, D)
            k_pmin = k_pg.amin(dim=-2).to(torch.bfloat16).float()
            k_pmax = k_pg.amax(dim=-2).to(torch.bfloat16).float()
            q_sc = torch.einsum("hgd,hcd->hgc", q_raw_g, 0.5 * (k_pmin + k_pmax)) + torch.einsum(
                "hgd,hcd->hgc", q_raw_g.abs(), 0.5 * (k_pmax - k_pmin)
            )
            lse_pg = torch.empty((H_kv, G, C), device=dev, dtype=torch.float32)
            vo_pg = torch.empty((H_kv, G, C, D), device=dev, dtype=torch.float32)
            for cs in range(0, C, 256):
                ce = min(C, cs + 256)
                sc = torch.einsum("hgd,hcnd->hgcn", q_raw_g, k_pg[:, cs:ce])
                ls = torch.logsumexp(sc, dim=-1)
                lse_pg[:, :, cs:ce] = ls
                p = torch.exp((sc - ls.unsqueeze(-1)).clamp(min=-80.0))
                vo_pg[:, :, cs:ce] = torch.einsum("hgcn,hcnd->hgcd", p, v_pg[:, cs:ce])

            b_meta = (4.0 * D) / N
            for pct, m_name in [(12, "quest_gqa_12"), (25, "quest_gqa_25")]:
                if m_name not in method_set:
                    continue
                k_keep = max(1, int(round(C * pct / 100.0)))
                anchor = torch.maximum(m_ex_r, q_sc.amax(dim=-1, keepdim=True))
                gqa_idx = torch.topk((q_sc - anchor).amax(dim=1), k_keep, dim=-1).indices
                keep_m = torch.zeros((H_kv, C), dtype=torch.bool, device=dev)
                keep_m.scatter_(1, gqa_idx, True)
                prn_m = ~keep_m
                lse_m = torch.where(keep_m.unsqueeze(1), lse_pg, m_neg)
                mg = torch.maximum(m_ex_r, lse_m.amax(dim=-1, keepdim=True))
                fx = torch.exp((m_ex_r - mg).clamp(min=-80.0))
                wp = torch.where(keep_m.unsqueeze(1), torch.exp((lse_pg - mg).clamp(min=-80.0)), torch.zeros_like(lse_pg))
                o_q = ((o_ex_r * fx + torch.einsum("hgc,hgcd->hgd", wp, vo_pg)) / (l_ex_r * fx + wp.sum(dim=-1, keepdim=True) + 1e-12)).reshape(H_q, D)
                b_far = b_meta + (k_keep / float(C)) * (4.0 * D)
                out_by_method[m_name] = compute_isocast_layer_metrics(
                    q_raw=q_raw, k_raw=k_raw, v_raw=v_raw, scale=scale, ref=ref,
                    o_method=o_q, prn_mask=prn_m, mo_mask=zero_mask[:, :C],
                    t1_mask=zero_mask[:, :C], t2_mask=keep_m, token_indices=contig_tok_idx,
                    o_proj_weight=o_proj_weight, gt_target_token_ids=gt_target_token_ids,
                    effective_far_b_tok=b_far,
                )
            del lse_pg, vo_pg

        if need_mp:
            k_gauged_mp = k_raw.unsqueeze(0).float() / lam_d.to(dev).float().unsqueeze(2)
            kc_t, vc_t, mp_tok_idx_4d = bisect_cells_with_perm(
                k_raw.unsqueeze(0).float()[:, :, 4:far_end], v_raw.unsqueeze(0).float()[:, :, 4:far_end],
                cell_size=N, super_block=S, lam_v=0.75, k_raw=k_gauged_mp[:, :, 4:far_end],
                phase_cluster=True, d_rot=d_rot, use_stride=False, w_d=w_d.to(dev), far_start=4,
            )
            kc_mp, vc_mp, mp_tok_idx = kc_t[0], vc_t[0], mp_tok_idx_4d[0]
            kbar_mp = kc_mp.mean(dim=-2).to(torch.bfloat16).float()
            vbar_mp = vc_mp.mean(dim=-2).to(torch.bfloat16).float()
            ell_cent = math.log(N) + torch.einsum("hgd,hcd->hgc", q_raw_g, kbar_mp)
            lse_mp = torch.empty((H_kv, G, C), device=dev, dtype=torch.float32)
            vo_mp = torch.empty((H_kv, G, C, D), device=dev, dtype=torch.float32)
            for cs in range(0, C, 256):
                ce = min(C, cs + 256)
                sc = torch.einsum("hgd,hcnd->hgcn", q_raw_g, kc_mp[:, cs:ce])
                ls = torch.logsumexp(sc, dim=-1)
                lse_mp[:, :, cs:ce] = ls
                p = torch.exp((sc - ls.unsqueeze(-1)).clamp(min=-80.0))
                vo_mp[:, :, cs:ce] = torch.einsum("hgcn,hcnd->hgcd", p, vc_mp[:, cs:ce])

            b_kbar = (2.0 * D) / N
            b_vbar = (2.0 * D) / N
            for pct, m_name in [(10, "multipole_gqa_10"), (25, "multipole_gqa_25")]:
                if m_name not in method_set:
                    continue
                k_keep = max(1, int(round(C * pct / 100.0)))
                anchor = torch.maximum(m_ex_r, ell_cent.amax(dim=-1, keepdim=True))
                gqa_idx = torch.topk((ell_cent - anchor).amax(dim=1), k_keep, dim=-1).indices
                keep_m = torch.zeros((H_kv, C), dtype=torch.bool, device=dev)
                keep_m.scatter_(1, gqa_idx, True)
                mo_m = ~keep_m
                m3 = keep_m.unsqueeze(1)
                lse_comb = torch.where(m3, lse_mp, ell_cent)
                mg = torch.maximum(m_ex_r, lse_comb.amax(dim=-1, keepdim=True))
                fx = torch.exp((m_ex_r - mg).clamp(min=-80.0))
                w_ex_c = torch.where(m3, torch.exp((lse_mp - mg).clamp(min=-80.0)), torch.zeros_like(lse_mp))
                w_ct_c = torch.where(~m3, torch.exp((ell_cent - mg).clamp(min=-80.0)), torch.zeros_like(ell_cent))
                num = o_ex_r * fx + torch.einsum("hgc,hgcd->hgd", w_ex_c, vo_mp) + torch.einsum("hgc,hcd->hgd", w_ct_c, vbar_mp)
                den = l_ex_r * fx + (w_ex_c + w_ct_c).sum(dim=-1, keepdim=True) + 1e-12
                o_mp = (num / den).reshape(H_q, D)
                f_ex = k_keep / float(C)
                b_far = b_kbar + (1.0 - f_ex) * b_vbar + f_ex * (4.0 * D)
                out_by_method[m_name] = compute_isocast_layer_metrics(
                    q_raw=q_raw, k_raw=k_raw, v_raw=v_raw, scale=scale, ref=ref,
                    o_method=o_mp, prn_mask=zero_mask[:, :C], mo_mask=mo_m,
                    t1_mask=zero_mask[:, :C], t2_mask=keep_m, token_indices=mp_tok_idx,
                    v_bar_raw=vbar_mp, o_proj_weight=o_proj_weight,
                    gt_target_token_ids=gt_target_token_ids, effective_far_b_tok=b_far,
                )
            del kc_mp, vc_mp, lse_mp, vo_mp

    # ---- (D) Permanent Eviction Baselines (SnapKV & H2O at ~30% retained KV budget) ----
    if eviction_masks:
        for ev_m in ("snapkv_30", "h2o_30"):
            if ev_m not in method_set or ev_m not in eviction_masks:
                continue
            ev_mask = eviction_masks[ev_m].to(dev)  # [H_kv, T_k] bool (True = evicted!)
            o_ev = tiled_sdpa_raw_fp32(q_raw, k_raw, v_raw, scale, keep_mask=(~ev_mask))
            ret_frac = float((~ev_mask[:, 4:far_end]).float().mean().item()) if far_span > 0 else 1.0
            out_by_method[ev_m] = compute_token_eviction_layer_metrics(
                q_raw=q_raw, k_raw=k_raw, v_raw=v_raw, scale=scale, ref=ref,
                o_method=o_ev, evicted_mask=ev_mask, o_proj_weight=o_proj_weight,
                gt_target_token_ids=gt_target_token_ids,
                effective_far_b_tok=ret_frac * (4.0 * D),
            )

    return out_by_method


# =============================================================================
# 2. Live Multi-Layer Decode Backends (IsoCast-MaxE, MW-NVFP4*+H64, Quest, Multipole, SnapKV/H2O)
# =============================================================================

_LT_SPARSE_STATE: dict[str, Any] = {"mode": None, "layers": {}}
_LT_EVICT_STATE: dict[str, Any] = {"layers": {}}
_LT_CAPTURE_HOOK: dict[str, Any] = {"enabled": False, "q_sb0": {}, "q_obs": {}, "q_h2o": {}, "q_h2o_pos": None, "T_pre": 0}
_LT_Q_GRAB_STATE: dict[str, Any] = {"dst": None}


@torch.no_grad()
def _b12x_roundtrip_nvfp4_4o6k(k_bhnd: torch.Tensor, v_bhnd: torch.Tensor, s2_mod) -> tuple[torch.Tensor, torch.Tensor]:
    """Hardware-faithful b12x NVFP4 (4o6k) quantize-dequantize roundtrip on [1, H_kv, n, D] BF16."""
    _, H_kv, n_tok, D = k_bhnd.shape
    if n_tok == 0:
        return k_bhnd, v_bhnd
    dev = k_bhnd.device
    entry = s2_mod._B12X_DEV[(dev.index, "nvfp4_4o6k")]
    np_tmp = (n_tok + s2_mod.PAGE_SIZE_FP4 - 1) // s2_mod.PAGE_SIZE_FP4
    with torch.cuda.device(dev):
        kc = torch.zeros((np_tmp, s2_mod.PAGE_SIZE_FP4, H_kv, D // 2), device=dev, dtype=torch.uint8)
        vc = torch.zeros((np_tmp, s2_mod.PAGE_SIZE_FP4, H_kv, D // 2), device=dev, dtype=torch.uint8)
        ks = torch.zeros((np_tmp, s2_mod.PAGE_SIZE_FP4, H_kv, D // 16), device=dev, dtype=torch.uint8)
        vs = torch.zeros((np_tmp, s2_mod.PAGE_SIZE_FP4, H_kv, D // 16), device=dev, dtype=torch.uint8)
        slots = torch.arange(n_tok, device=dev, dtype=torch.int64)
        s2_mod.paged_decode.write_kv(
            entry["decl"],
            key=k_bhnd[0].transpose(0, 1).contiguous(),
            value=v_bhnd[0].transpose(0, 1).contiguous(),
            k_cache=kc, v_cache=vc, slot_mapping=slots, k_scales=ks, v_scales=vs,
        )
        kq = s2_mod.dequant_b12x_nvfp4_to_bf16(kc, ks, n_tok)
        vq = s2_mod.dequant_b12x_nvfp4_to_bf16(vc, vs, n_tok)
    return kq, vq


def _register_custom_live_backends():
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
    import flashinfer
    import stage2_live_accuracy as s2

    if "lt_prefill_cap" not in ALL_ATTENTION_FUNCTIONS:
        def lt_prefill_cap(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
            li = module.layer_idx
            if _LT_CAPTURE_HOOK["enabled"]:
                T_cur_end = key.shape[2]
                T_q = query.shape[2]
                s0 = T_cur_end - T_q
                if li not in _LT_CAPTURE_HOOK["q_sb0"] and s0 <= 4 and T_cur_end >= 516:
                    _LT_CAPTURE_HOOK["q_sb0"][li] = query[:, :, 4 - s0 : 516 - s0, :].detach().contiguous().clone()
                T_pre = _LT_CAPTURE_HOOK["T_pre"]
                obs_s = max(0, T_pre - OBS_WINDOW)
                o_lo = max(s0, obs_s)
                o_hi = min(T_cur_end, T_pre)
                if o_hi > o_lo:
                    sl = query[0, :, o_lo - s0 : o_hi - s0, :].transpose(0, 1).detach().cpu().clone()  # [n, H_q, D]
                    _LT_CAPTURE_HOOK["q_obs"].setdefault(li, []).append(sl)
                # Sample strided H2O queries across prefill
                h2o_pos = _LT_CAPTURE_HOOK["q_h2o_pos"]
                if h2o_pos is not None:
                    hits = [p for p in h2o_pos if s0 <= p < T_cur_end]
                    if hits:
                        idx_loc = torch.tensor([p - s0 for p in hits], device=query.device, dtype=torch.long)
                        sl_h = query[0, :, idx_loc, :].transpose(0, 1).detach().cpu().clone()
                        _LT_CAPTURE_HOOK["q_h2o"].setdefault(li, []).append((hits, sl_h))
            with torch.cuda.device(query.device):
                out = flashinfer.single_prefill_with_kv_cache(
                    query[0].transpose(0, 1).contiguous(),
                    key[0].contiguous(), value[0].contiguous(),
                    causal=True, kv_layout="HND", sm_scale=scaling,
                )
            return out.unsqueeze(0), None

        def lt_sparse_live(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
            """Live multi-layer Quest-GQA / Multipole-GQA decode attention."""
            li = module.layer_idx
            st = _LT_SPARSE_STATE["layers"][li]
            mode = _LT_SPARSE_STATE["mode"]
            dev = query.device
            H_q = int(query.shape[1])
            H_kv = int(key.shape[1])
            D = int(query.shape[-1])
            G = H_q // H_kv
            scale = float(scaling if scaling is not None else (D ** -0.5))

            # Append incoming token to exact local tail buffer
            pos_t = st["tail_len"]
            st["k_ex"][:, pos_t : pos_t + 1].copy_(key[0, :, -1:, :])
            st["v_ex"][:, pos_t : pos_t + 1].copy_(value[0, :, -1:, :])
            st["tail_len"] = pos_t + 1
            t_ex = pos_t + 1

            q_g = (query[0, :, 0, :].float() * scale).view(H_kv, G, D)
            k_ex = st["k_ex"][:, :t_ex].float()
            v_ex = st["v_ex"][:, :t_ex].float()
            s_ex = torch.einsum("hgd,hnd->hgn", q_g, k_ex)
            m_ex = s_ex.amax(dim=-1, keepdim=True)
            w_ex = torch.exp(s_ex - m_ex)
            l_ex = w_ex.sum(dim=-1, keepdim=True)
            o_ex = torch.einsum("hgn,hnd->hgd", w_ex, v_ex)

            C = st["C"]
            if C == 0:
                out = (o_ex / (l_ex + 1e-12)).reshape(1, 1, H_q, D).to(query.dtype)
                return out, None

            k_keep = st["k_keep"]
            if mode.startswith("quest_"):
                q_sc = torch.einsum("hgd,hcd->hgc", q_g, st["k_pmid"]) + torch.einsum("hgd,hcd->hgc", q_g.abs(), st["k_phalf"])
                anchor = torch.maximum(m_ex, q_sc.amax(dim=-1, keepdim=True))
                sel_c = torch.topk((q_sc - anchor).amax(dim=1), k_keep, dim=-1).indices  # [H_kv, k_keep]
                h_idx = torch.arange(H_kv, device=dev, dtype=torch.long).unsqueeze(1)
                k_sel = st["k_cells"][h_idx, sel_c].float().reshape(H_kv, k_keep * 32, D)
                v_sel = st["v_cells"][h_idx, sel_c].float().reshape(H_kv, k_keep * 32, D)
                s_far = torch.einsum("hgd,hnd->hgn", q_g, k_sel)
                m_far = s_far.amax(dim=-1, keepdim=True)
                mg = torch.maximum(m_ex, m_far)
                fx = torch.exp((m_ex - mg).clamp(min=-80.0))
                wf = torch.exp((s_far - mg).clamp(min=-80.0))
                out = ((o_ex * fx + torch.einsum("hgn,hnd->hgd", wf, v_sel)) / (l_ex * fx + wf.sum(dim=-1, keepdim=True) + 1e-12))
                return out.reshape(1, 1, H_q, D).to(query.dtype), None
            else:
                # Multipole-GQA: exact top-k% cells + centroid fallback on remaining cells
                ell_c = math.log(32.0) + torch.einsum("hgd,hcd->hgc", q_g, st["k_bar"])
                anchor = torch.maximum(m_ex, ell_c.amax(dim=-1, keepdim=True))
                sel_c = torch.topk((ell_c - anchor).amax(dim=1), k_keep, dim=-1).indices
                keep_m = torch.zeros((H_kv, C), device=dev, dtype=torch.bool)
                keep_m.scatter_(1, sel_c, True)
                h_idx = torch.arange(H_kv, device=dev, dtype=torch.long).unsqueeze(1)
                k_sel = st["k_cells"][h_idx, sel_c].float().reshape(H_kv, k_keep * 32, D)
                v_sel = st["v_cells"][h_idx, sel_c].float().reshape(H_kv, k_keep * 32, D)
                s_sel = torch.einsum("hgd,hnd->hgn", q_g, k_sel)
                m_sel = s_sel.amax(dim=-1, keepdim=True)
                ell_cent_only = ell_c.masked_fill(keep_m.unsqueeze(1), -float("inf"))
                m_cent = ell_cent_only.amax(dim=-1, keepdim=True)
                mg = torch.maximum(m_ex, torch.maximum(m_sel, m_cent))
                fx = torch.exp((m_ex - mg).clamp(min=-80.0))
                ws = torch.exp((s_sel - mg).clamp(min=-80.0))
                wc = torch.where(~keep_m.unsqueeze(1), torch.exp((ell_c - mg).clamp(min=-80.0)), torch.zeros_like(ell_c))
                num = o_ex * fx + torch.einsum("hgn,hnd->hgd", ws, v_sel) + torch.einsum("hgc,hcd->hgd", wc, st["v_bar"])
                den = l_ex * fx + ws.sum(dim=-1, keepdim=True) + wc.sum(dim=-1, keepdim=True) + 1e-12
                return (num / den).reshape(1, 1, H_q, D).to(query.dtype), None

        def lt_evict_live(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
            """Live multi-layer physically compacted permanent-eviction KV attention (SnapKV / H2O)."""
            li = module.layer_idx
            st = _LT_EVICT_STATE["layers"][li]
            pos = st["cur_len"]
            st["k_comp"][:, pos : pos + 1].copy_(key[0, :, -1:, :])
            st["v_comp"][:, pos : pos + 1].copy_(value[0, :, -1:, :])
            pos += 1
            st["cur_len"] = pos
            scale = float(scaling if scaling is not None else (query.shape[-1] ** -0.5))
            o = F.scaled_dot_product_attention(
                query,
                st["k_comp"][:, :pos].unsqueeze(0),
                st["v_comp"][:, :pos].unsqueeze(0),
                is_causal=False, scale=scale, enable_gqa=(query.shape[1] != key.shape[1]),
            )
            return o.transpose(1, 2).contiguous(), None

        def lt_mw_nvfp4_h64_live(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
            """Live MW-NVFP4 (4o6k)* + H64 decode: rotates & NVFP4-4o6k quantizes newly closed 512-token SBs!"""
            li = module.layer_idx
            st = s2._FI_ACTIVE["state"][li]
            pos = st["seq_len"]
            dev = query.device
            s2.append_paged_hnd(key, value, st["k_pool"], st["v_pool"], None, None, pos, 0)
            pos += 1
            st["seq_len"] = pos
            new_far_end = 4 + max(0, ((pos - 1 - 128 - 4) // 512) * 512)
            if new_far_end > st["far_end"]:
                old_far_end = st["far_end"]
                p_idx = torch.arange(old_far_end, new_far_end, device=dev, dtype=torch.long)
                pid = p_idx // s2.PAGE_SIZE_FI
                poff = p_idx - pid * s2.PAGE_SIZE_FI
                k_sb = st["k_pool"][pid, :, poff, :].transpose(0, 1).unsqueeze(0).contiguous()
                v_sb = st["v_pool"][pid, :, poff, :].transpose(0, 1).unsqueeze(0).contiguous()
                us = bool(st["use_stride"])
                kr = ica._rot_fwd(k_sb.float(), us).to(torch.bfloat16)
                vr = ica._rot_fwd(v_sb.float(), us).to(torch.bfloat16)
                kq_r, vq_r = _b12x_roundtrip_nvfp4_4o6k(kr, vr, s2)
                kq = ica._rot_inv(kq_r.float(), us).to(torch.bfloat16)
                vq = ica._rot_inv(vq_r.float(), us).to(torch.bfloat16)
                s2.append_paged_hnd(kq, vq, st["k_pool"], st["v_pool"], None, None, old_far_end, 0)
                st["far_end"] = new_far_end
            q_2d = query[:, :, 0, :].contiguous()
            if "out_buf" not in st:
                st["out_buf"] = torch.empty_like(q_2d)
            w = s2._get_fi_wrapper(dev, "bf16", pos, scaling, s2._FI_ACTIVE["H_q"], s2._FI_ACTIVE["H_kv"], s2._FI_ACTIVE["D"])
            with torch.cuda.device(dev):
                w.run(q_2d, (st["k_pool"], st["v_pool"]), out=st["out_buf"])
            return st["out_buf"].unsqueeze(1), None

        def lt_q_grab(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
            if _LT_Q_GRAB_STATE["dst"] is not None:
                _LT_Q_GRAB_STATE["dst"][module.layer_idx] = query[0, :, -1, :].detach().clone()
            with torch.cuda.device(query.device):
                out = flashinfer.single_prefill_with_kv_cache(
                    query[0].transpose(0, 1).contiguous(),
                    key[0].contiguous(), value[0].contiguous(),
                    causal=True, kv_layout="HND", sm_scale=scaling,
                )
            return out.unsqueeze(0), None

        ALL_ATTENTION_FUNCTIONS.register("lt_prefill_cap", lt_prefill_cap)
        ALL_MASK_ATTENTION_FUNCTIONS.register("lt_prefill_cap", lambda **kw: None)
        ALL_ATTENTION_FUNCTIONS.register("lt_q_grab", lt_q_grab)
        ALL_MASK_ATTENTION_FUNCTIONS.register("lt_q_grab", lambda **kw: None)
        ALL_ATTENTION_FUNCTIONS.register("lt_sparse_live", lt_sparse_live)
        ALL_MASK_ATTENTION_FUNCTIONS.register("lt_sparse_live", lambda **kw: None)
        ALL_ATTENTION_FUNCTIONS.register("lt_evict_live", lt_evict_live)
        ALL_MASK_ATTENTION_FUNCTIONS.register("lt_evict_live", lambda **kw: None)
        ALL_ATTENTION_FUNCTIONS.register("lt_mw_nvfp4_h64_live", lt_mw_nvfp4_h64_live)
        ALL_MASK_ATTENTION_FUNCTIONS.register("lt_mw_nvfp4_h64_live", lambda **kw: None)


def _apply_maxe_cell_stats(ic_base: dict[int, dict[str, Any]], D: int) -> dict[int, torch.Tensor]:
    """
    Zero-extra-byte IsoCast-MaxE hook: extracts max_{i in I_c} k_err directly from
    `pool.plane_p1[..., 10*D+64 : 10*D+128]` and replaces `pool.cell_stats[..., 2]`
    (returning saved original `cell_stats` per layer so standard IsoCast restores cleanly!).
    """
    saved = {}
    kerr_lo = 10 * D + 64
    kerr_hi = 10 * D + 128
    for li, bs in ic_base.items():
        pool = bs["cells"]["pool"]
        saved[li] = pool.cell_stats.clone()
        k_err_f16 = pool.plane_p1[..., kerr_lo:kerr_hi].contiguous().view(torch.float16)  # (pages, H_kv, 16, 32)
        max_e = k_err_f16.amax(dim=-1)
        pool.cell_stats[..., 2].copy_(max_e)
    return saved


def _restore_cell_stats(ic_base: dict[int, dict[str, Any]], saved: dict[int, torch.Tensor]):
    for li, orig in saved.items():
        ic_base[li]["cells"]["pool"].cell_stats.copy_(orig)


# =============================================================================
# 3. End-to-End Trial Driver (Shared Exact Prefill -> All Layers Diag + Live E2E)
# =============================================================================

@torch.no_grad()
def evaluate_isocast_trial(
    model,
    tok,
    ex: dict[str, Any],
    methods: list[str],
    H_q: int,
    H_kv: int,
    D: int,
    *,
    skip_live_gen: bool = False,
) -> dict[str, Any]:
    import stage2_live_accuracy as s2
    import stage5_niah_needle as s5
    import isocast_cutedsl as cik

    slice_name = ex["slice_name"]
    prompt_ids = ex["input_ids"]
    L_prompt = len(prompt_ids)
    T_pre = L_prompt - 1
    meta = ex["meta"]
    gt_t1 = ex["gt_target_token_ids"]
    gt_t2 = ex["gt_target_token_ids_turn2"]
    num_layers = len(model.model.layers)
    in_dev = model.get_input_embeddings().weight.device
    G = H_q // H_kv
    far_end_t1 = isocast_far_end(T_pre)

    assert_strict_far_placement(gt_t1, L_prompt, track="both", context_label=ex["example_id"])
    if slice_name == "S3_GraphWalks_TwoTurn":
        assert_strict_far_placement(gt_t2, L_prompt, track="both", context_label=f"{ex['example_id']}_T2")

    # Canonical TF target tokens for live multi-layer KL
    if slice_name == "S1_MRCR_Crowding":
        tf_txt = meta["expected_answer"]
    elif slice_name == "S2_UUID_Overflow":
        tf_txt = meta["expected_uuid"]
    elif slice_name == "S3_GraphWalks_TwoTurn":
        tf_txt = meta["canonical_turn1_answer"]
    elif slice_name == "S4_NoLiMa_KinkBand":
        tf_txt = meta["expected_char"]
    else:
        tf_txt = f"BUG: {meta['bug_expr']} -> FIX: {meta['fix_expr']}"
    tf_target_ids = tok.encode(tf_txt, add_special_tokens=False)[:TF_KL_STEPS]
    t2_cont = meta.get("canonical_turn2_continuation_ids", []) if slice_name == "S3_GraphWalks_TwoTurn" else []

    # ---- Step 1: Shared O(L) BF16 Prefill of prompt[:-1] + Capture q_sb0, q_obs, q_h2o ----
    h2o_pos = [int(round(4 + (T_pre - 5) * (i / max(1, H2O_SAMPLE_Q - 1)))) for i in range(H2O_SAMPLE_Q)]
    _LT_CAPTURE_HOOK.update({
        "enabled": True, "q_sb0": {}, "q_obs": {}, "q_h2o": {},
        "q_h2o_pos": sorted(set(h2o_pos)), "T_pre": T_pre,
    })
    model.config._attn_implementation = "lt_prefill_cap"
    bf_cache = s2.StaticBF16Cache(num_layers, L_prompt + len(t2_cont) + 4)
    prefix_t = torch.tensor(prompt_ids[:T_pre], dtype=torch.long, device=in_dev).unsqueeze(0)
    if T_pre <= 32768:
        _ = model(input_ids=prefix_t, past_key_values=bf_cache, use_cache=True, logits_to_keep=1)
    else:
        for cs in range(0, T_pre, s2.CHUNK_SIZE):
            ce = min(T_pre, cs + s2.CHUNK_SIZE)
            pos = torch.arange(cs, ce, device=in_dev, dtype=torch.long).unsqueeze(0)
            _ = model(input_ids=prefix_t[:, cs:ce], past_key_values=bf_cache, position_ids=pos, use_cache=True, logits_to_keep=1)
    s2.sync_all()
    q_sb0_map = dict(_LT_CAPTURE_HOOK["q_sb0"])
    q_obs_map = {li: torch.cat(vs, dim=0) for li, vs in _LT_CAPTURE_HOOK["q_obs"].items()}
    q_h2o_map = {}
    for li, pairs in _LT_CAPTURE_HOOK["q_h2o"].items():
        ps = [p for hp, _ in pairs for p in hp]
        qs = torch.cat([qt for _, qt in pairs], dim=0)
        q_h2o_map[li] = (torch.tensor(ps, dtype=torch.long), qs)
    _LT_CAPTURE_HOOK["enabled"] = False

    # Capture Turn-1 decode query (at T_pre) and optional Turn-2 decode query via module-level _LT_Q_GRAB_STATE
    captured_q_t1: dict[int, torch.Tensor] = {}
    captured_q_t2: dict[int, torch.Tensor] = {}
    _LT_Q_GRAB_STATE["dst"] = captured_q_t1

    model.config._attn_implementation = "lt_q_grab"
    last_tok_t = torch.tensor([[prompt_ids[T_pre]]], dtype=torch.long, device=in_dev)
    _ = model(input_ids=last_tok_t, past_key_values=bf_cache, position_ids=torch.tensor([[T_pre]], device=in_dev), use_cache=True, logits_to_keep=1)
    s2.sync_all()

    T_k_t2 = None
    if t2_cont:
        _LT_Q_GRAB_STATE["dst"] = captured_q_t2
        t2_t = torch.tensor(t2_cont, dtype=torch.long, device=in_dev).unsqueeze(0)
        pos2 = torch.arange(L_prompt, L_prompt + len(t2_cont), device=in_dev, dtype=torch.long).unsqueeze(0)
        _ = model(input_ids=t2_t, past_key_values=bf_cache, position_ids=pos2, use_cache=True, logits_to_keep=1)
        s2.sync_all()
        T_k_t2 = L_prompt + len(t2_cont)
    _LT_Q_GRAB_STATE["dst"] = None

    # ---- Step 2: Per-Layer Diagnostics Across ALL 48 / 32 Layers ----
    per_layer_rows: list[dict[str, Any]] = []
    outlier_traces: list[dict[str, Any]] = []
    evict_keep_maps: dict[str, dict[int, torch.Tensor]] = {"snapkv_30": {}, "h2o_30": {}}
    evict_mask_maps: dict[str, dict[int, torch.Tensor]] = {"snapkv_30": {}, "h2o_30": {}}
    need_snapkv = "snapkv_30" in methods
    need_h2o = "h2o_30" in methods

    cfg_ref = ica.CascadeConfig()
    cfg_ref.set_preset("balanced")

    for li, lyr in enumerate(model.model.layers):
        attn = lyr.self_attn
        dev = bf_cache.layers[li].keys.device
        scale = float(getattr(attn, "scaling", D ** -0.5))
        d_rot = ica.get_module_d_rot(attn, D)
        use_stride = ica.should_use_stride(D, d_rot, cfg_ref)
        stride_m = (D // 64) if use_stride else 1
        signs = ica.get_rademacher(D, dev)
        w_d = ica.compute_phase_weights(attn, D, d_rot, cfg_ref, dev)
        omega_rms = ica._get_module_omega_rms(attn, H_kv, G, D, dev)
        o_proj_w = attn.o_proj.weight.detach()

        k_t1 = bf_cache.layers[li].keys[0, :, :L_prompt, :]  # [H_kv, L_prompt, D]
        v_t1 = bf_cache.layers[li].values[0, :, :L_prompt, :]
        lam_d, _, _ = cik.compute_sb0_gauge_v3_cuda(
            k_t1[:, 4:516, :].unsqueeze(0).contiguous(), signs,
            q_sb0=q_sb0_map[li], d_rot=d_rot, stride_m=stride_m,
        )

        # Precompute Turn-1 permanent eviction masks (FROZEN before Turn 2!)
        # Include the final prompt token at T_pre = L_prompt - 1 (assistant-trigger query!)
        ev_t1_dict: dict[str, torch.Tensor] = {}
        if need_snapkv:
            q_o_pre = q_obs_map[li].to(dev)
            if q_o_pre.shape[0] >= OBS_WINDOW:
                q_o_pre = q_o_pre[-(OBS_WINDOW - 1):]
            q_o = torch.cat([q_o_pre, captured_q_t1[li].to(dev).unsqueeze(0)], dim=0)
            pos_o = torch.arange(L_prompt - q_o.shape[0], L_prompt, device=dev, dtype=torch.long)
            ev_m_l, keep_i_l = compute_eviction_mask_tiled(
                q_o, pos_o, k_t1, scale, far_start=4, far_end=far_end_t1, algo="snapkv"
            )
            # Live decode starts at T_pre and appends token T_pre on step 0 -> strip trailing T_pre slot
            keep_i_pre = keep_i_l[:, :-1].contiguous()
            ev_t1_dict["snapkv_30"] = ev_m_l
            evict_mask_maps["snapkv_30"][li] = ev_m_l[:, :T_pre].cpu()
            evict_keep_maps["snapkv_30"][li] = keep_i_pre.cpu()
        if need_h2o:
            pos_h, q_h = q_h2o_map[li]
            q_h_full = torch.cat([q_h.to(dev), captured_q_t1[li].to(dev).unsqueeze(0)], dim=0)
            pos_h_full = torch.cat([pos_h.to(dev), torch.tensor([T_pre], device=dev, dtype=torch.long)], dim=0)
            ev_m_l, keep_i_l = compute_eviction_mask_tiled(
                q_h_full, pos_h_full, k_t1, scale, far_start=4, far_end=far_end_t1, algo="h2o"
            )
            keep_i_pre = keep_i_l[:, :-1].contiguous()
            ev_t1_dict["h2o_30"] = ev_m_l
            evict_mask_maps["h2o_30"][li] = ev_m_l[:, :T_pre].cpu()
            evict_keep_maps["h2o_30"][li] = keep_i_pre.cpu()

        # Evaluate Turn 1 diagnostics on layer li
        res_t1 = evaluate_isocast_layer_all_methods(
            q_raw=captured_q_t1[li], k_raw=k_t1, v_raw=v_t1,
            lam_d=lam_d, omega_rms=omega_rms, w_d=w_d, scale=scale,
            d_rot=d_rot, use_stride=use_stride, o_proj_weight=o_proj_w,
            methods=methods, gt_target_token_ids=gt_t1, far_end_override=far_end_t1,
            eviction_masks=ev_t1_dict,
        )
        for m_name, m_dict in res_t1.items():
            pos_bins = m_dict.pop("outlier_ratio_pos_bins", None)
            if pos_bins is not None and m_name == "ic_bal" and (slice_name == "S5_Chimera_Shift" or li == 25):
                outlier_traces.append({
                    "example_id": ex["example_id"], "model_slug": ex["model_slug"],
                    "slice_name": slice_name, "L": int(ex["target_length"]),
                    "layer": int(li), "outlier_ratio_pos_bins": pos_bins,
                })
            per_layer_rows.append({
                "example_id": ex["example_id"], "model_slug": ex["model_slug"],
                "slice_name": slice_name, "L": int(ex["target_length"]),
                "trial_idx": int(ex["trial_idx"]), "turn": 1, "layer": int(li),
                "method": m_name, **m_dict,
            })

        # For S3_GraphWalks_TwoTurn: ALSO evaluate Turn 2 on SAME KV cache (with FROZEN Turn-1 eviction masks!)
        if T_k_t2 is not None:
            k_t2 = bf_cache.layers[li].keys[0, :, :T_k_t2, :]
            v_t2 = bf_cache.layers[li].values[0, :, :T_k_t2, :]
            far_end_t2 = isocast_far_end(T_k_t2 - 1)
            ev_t2_dict = {}
            for ev_m_name, ev_base in ev_t1_dict.items():
                pad_new = torch.zeros((H_kv, T_k_t2 - L_prompt), device=dev, dtype=torch.bool)
                ev_t2_dict[ev_m_name] = torch.cat([ev_base, pad_new], dim=1)
            res_t2 = evaluate_isocast_layer_all_methods(
                q_raw=captured_q_t2[li], k_raw=k_t2, v_raw=v_t2,
                lam_d=lam_d, omega_rms=omega_rms, w_d=w_d, scale=scale,
                d_rot=d_rot, use_stride=use_stride, o_proj_weight=o_proj_w,
                methods=methods, gt_target_token_ids=gt_t2, far_end_override=far_end_t2,
                eviction_masks=ev_t2_dict,
            )
            for m_name, m_dict in res_t2.items():
                m_dict.pop("outlier_ratio_pos_bins", None)
                per_layer_rows.append({
                    "example_id": ex["example_id"], "model_slug": ex["model_slug"],
                    "slice_name": slice_name, "L": int(ex["target_length"]),
                    "trial_idx": int(ex["trial_idx"]), "turn": 2, "layer": int(li),
                    "method": m_name, **m_dict,
                })

    # Rewind bf_cache back to exact T_pre; offload to CPU RAM during Step 3 ONLY when GPU lacks headroom
    # for a second KV buffer (e.g. Qwen3-30B-A3B at 128K-256K on 1 GPU; Mistral-7B & Llama-3.1-8B stay on GPU!).
    layer_devs = {li: bf_cache.layers[li].keys.device for li in range(num_layers)}
    bf_kv_bytes = num_layers * H_kv * T_pre * D * 4
    free_vram_b, _ = torch.cuda.mem_get_info(in_dev)
    offload_bf_to_cpu = (torch.cuda.device_count() == 1) and (free_vram_b < bf_kv_bytes + 6 * 1024 * 1024 * 1024)
    bf_cpu_kv: dict[int, tuple[torch.Tensor, torch.Tensor]] | None = None
    if offload_bf_to_cpu:
        bf_cpu_kv = {}
        for li in range(num_layers):
            bf_cpu_kv[li] = (
                bf_cache.layers[li].keys[:, :, :T_pre, :].contiguous().cpu(),
                bf_cache.layers[li].values[:, :, :T_pre, :].contiguous().cpu(),
            )
            bf_cache.layers[li].keys = None
            bf_cache.layers[li].values = None
            bf_cache.layers[li]._seq_len = 0
        gc.collect()
        torch.cuda.empty_cache()
    else:
        for li in range(num_layers):
            bf_cache.layers[li]._seq_len = T_pre
            bf_cache.layers[li].keys = bf_cache.layers[li].keys[:, :, :T_pre, :]
            bf_cache.layers[li].values = bf_cache.layers[li].values[:, :, :T_pre, :]

    def _get_kv_gpu(li: int) -> tuple[torch.Tensor, torch.Tensor]:
        if bf_cpu_kv is not None:
            dev = layer_devs[li]
            return bf_cpu_kv[li][0].to(dev), bf_cpu_kv[li][1].to(dev)
        return bf_cache.layers[li].keys, bf_cache.layers[li].values

    # ---- Step 3: Live Multi-Layer Teacher-Forced KL & Free-Running Downstream Accuracy ----
    trial_rows: list[dict[str, Any]] = []
    if not skip_live_gen:
        from lost_token_common import format_turn2_continuation_ids
        live_t2_suffix = (
            format_turn2_continuation_ids(tok, ex["model_slug"], "", meta["turn2_user_prompt"])
            if slice_name == "S3_GraphWalks_TwoTurn"
            else []
        )
        max_gen = MAX_GEN_BY_SLICE[slice_name]
        max_gen_t2 = MAX_GEN_BY_SLICE["S3_GraphWalks_TwoTurn"]
        L_max_live = L_prompt + max_gen + (len(live_t2_suffix) + max_gen_t2 if live_t2_suffix else 0) + TF_KL_STEPS + 32
        npages_fi = (L_max_live + s2.PAGE_SIZE_FI - 1) // s2.PAGE_SIZE_FI
        npages_fp4 = (L_max_live + s2.PAGE_SIZE_FP4 - 1) // s2.PAGE_SIZE_FP4
        vocab_size = model.config.vocab_size
        tf_tail = torch.tensor([prompt_ids[T_pre]] + tf_target_ids, dtype=torch.long, device=in_dev).unsqueeze(0)
        last_tok_dev = torch.tensor([[prompt_ids[T_pre]]], dtype=torch.long, device=in_dev)

        bf_tf_logits = None

        def _run_tf_and_gen(make_cache_fn, rewind_cache_fn, attn_impl: str):
            model.config._attn_implementation = attn_impl
            # (a) Teacher-forced KL (TF_KL_STEPS) — builds cache ONCE
            c_tf = make_cache_fn()
            tf_steps = tf_tail.shape[1] - 1
            logits_tf = torch.empty((tf_steps, vocab_size), device=model.lm_head.weight.device, dtype=torch.bfloat16)
            pos_b = torch.empty((1, 1), device=in_dev, dtype=torch.long)
            for s in range(tf_steps):
                pos_b.fill_(T_pre + s)
                o = model(input_ids=tf_tail[:, s : s + 1], past_key_values=c_tf, position_ids=pos_b, use_cache=True, logits_to_keep=1)
                logits_tf[s] = o.logits[0, -1]
            s2.sync_all()
            tf_cpu = logits_tf.float().cpu()
            del logits_tf, c_tf

            # (b) Rewind cache back to T_pre cleanly (zero re-quantization / zero re-bisection!) and run free-running gen
            c_gen = rewind_cache_fn()
            txt1 = s5.run_greedy_decode(model, tok, last_tok_dev, T_pre, c_gen, max_gen)
            txt2 = None
            if live_t2_suffix:
                cur_pos = c_gen.get_seq_length()
                for tid in live_t2_suffix[:-1]:
                    _ = model(
                        input_ids=torch.tensor([[tid]], device=in_dev, dtype=torch.long),
                        past_key_values=c_gen,
                        position_ids=torch.tensor([[cur_pos]], device=in_dev, dtype=torch.long),
                        use_cache=True, logits_to_keep=1,
                    )
                    cur_pos += 1
                last_t2 = torch.tensor([[live_t2_suffix[-1]]], device=in_dev, dtype=torch.long)
                txt2 = s5.run_greedy_decode(model, tok, last_t2, cur_pos, c_gen, max_gen_t2)
            del c_gen
            return tf_cpu, txt1, txt2

        def _record_trial(m_name: str, tf_cpu: torch.Tensor, txt1: str, txt2: str | None, dt_s: float, vram_b_tok: float):
            nonlocal bf_tf_logits
            if m_name == "bf16":
                bf_tf_logits = tf_cpu
                kl, top1 = 0.0, 1.0
            elif bf_tf_logits is None:
                kl, top1 = float("nan"), float("nan")
            else:
                ref_d = bf_tf_logits.double()
                cur_d = tf_cpu.double()
                p_ref = F.softmax(ref_d, dim=-1)
                kl = max(0.0, float((p_ref * (F.log_softmax(ref_d, dim=-1) - F.log_softmax(cur_d, dim=-1))).sum(dim=-1).mean().item()))
                top1 = float((tf_cpu.argmax(dim=-1) == bf_tf_logits.argmax(dim=-1)).float().mean().item())
            sc1 = score_slice_output(slice_name, txt1, meta, turn=1)
            sc2 = score_slice_output(slice_name, txt2, meta, turn=2) if (slice_name == "S3_GraphWalks_TwoTurn" and txt2 is not None) else None
            cache_vram_mib = (num_layers * H_kv * L_prompt * vram_b_tok) / (1024.0 * 1024.0)
            trial_rows.append({
                "example_id": ex["example_id"], "model_slug": ex["model_slug"],
                "slice_name": slice_name, "L": int(ex["target_length"]), "trial_idx": int(ex["trial_idx"]),
                "method": m_name, "kl_vs_bf16": kl, "top1_agree": top1,
                "turn1_primary_score": float(sc1["primary_score"]),
                "turn2_primary_score": float(sc2["primary_score"]) if sc2 is not None else None,
                "turn1_scores_json": json.dumps(sc1),
                "turn2_scores_json": json.dumps(sc2) if sc2 is not None else None,
                "turn1_pred_preview": txt1[:240],
                "turn2_pred_preview": (txt2[:240] if txt2 is not None else ""),
                "cache_vram_mib": float(cache_vram_mib), "wall_s": float(dt_s),
            })

        # 3a. FlashInfer methods: bf16, fp8_th, mw_nvfp4_4o6k, mw_nvfp4_4o6k_h64
        fi_live_modes = [
            ("bf16", "bf16", 4.0 * D),
            ("fp8_th", "fp8_th", 2.0 * D + 8.0),
            ("mw_nvfp4_4o6k", "mw_nvfp4_4o6k", 1.125 * D),
            ("mw_nvfp4_4o6k_h64", "mw_nvfp4_4o6k_h64", 1.125 * D),
        ]
        for m_name, fi_mode, vb in fi_live_modes:
            if m_name not in methods:
                continue
            t0 = time.perf_counter()

            def _build_fi_state(fi_mode=fi_mode):
                st_map = {}
                for li in range(num_layers):
                    k_all, v_all = _get_kv_gpu(li)
                    dev = k_all.device
                    if fi_mode == "fp8_th":
                        kp = torch.empty((npages_fi, H_kv, s2.PAGE_SIZE_FI, D), device=dev, dtype=torch.float8_e4m3fn)
                        vp = torch.empty((npages_fi, H_kv, s2.PAGE_SIZE_FI, D), device=dev, dtype=torch.float8_e4m3fn)
                        ks = torch.ones((npages_fi, H_kv, s2.PAGE_SIZE_FI), device=dev, dtype=torch.float32)
                        vs = torch.ones((npages_fi, H_kv, s2.PAGE_SIZE_FI), device=dev, dtype=torch.float32)
                        s2.append_paged_hnd(k_all, v_all, kp, vp, ks, vs, 0, 2)
                        st_map[li] = {"k_pool": kp, "v_pool": vp, "k_sf": ks, "v_sf": vs, "seq_len": T_pre}
                    else:
                        kp = torch.empty((npages_fi, H_kv, s2.PAGE_SIZE_FI, D), device=dev, dtype=torch.bfloat16)
                        vp = torch.empty((npages_fi, H_kv, s2.PAGE_SIZE_FI, D), device=dev, dtype=torch.bfloat16)
                        if fi_mode == "bf16":
                            s2.append_paged_hnd(k_all, v_all, kp, vp, None, None, 0, 0)
                        elif fi_mode == "mw_nvfp4_4o6k":
                            s2.append_paged_hnd(k_all[:, :, :4], v_all[:, :, :4], kp, vp, None, None, 0, 0)
                            if far_end_t1 > 4:
                                kq, vq = _b12x_roundtrip_nvfp4_4o6k(k_all[:, :, 4:far_end_t1], v_all[:, :, 4:far_end_t1], s2)
                                s2.append_paged_hnd(kq, vq, kp, vp, None, None, 4, 0)
                            s2.append_paged_hnd(k_all[:, :, far_end_t1:T_pre], v_all[:, :, far_end_t1:T_pre], kp, vp, None, None, far_end_t1, 0)
                            st_map[li] = {"k_pool": kp, "v_pool": vp, "seq_len": T_pre, "far_end": far_end_t1, "H_kv": H_kv, "D": D}
                            continue
                        else:
                            # MW-NVFP4 (4o6k)* + H64 (lambda=1): rotate -> b12x NVFP4 4o6k -> inverse rotate!
                            d_rot = ica.get_module_d_rot(model.model.layers[li].self_attn, D)
                            us = ica.should_use_stride(D, d_rot, cfg_ref)
                            s2.append_paged_hnd(k_all[:, :, :4], v_all[:, :, :4], kp, vp, None, None, 0, 0)
                            if far_end_t1 > 4:
                                kr = ica._rot_fwd(k_all[:, :, 4:far_end_t1].float(), us).to(torch.bfloat16)
                                vr = ica._rot_fwd(v_all[:, :, 4:far_end_t1].float(), us).to(torch.bfloat16)
                                kq_r, vq_r = _b12x_roundtrip_nvfp4_4o6k(kr, vr, s2)
                                kq = ica._rot_inv(kq_r.float(), us).to(torch.bfloat16)
                                vq = ica._rot_inv(vq_r.float(), us).to(torch.bfloat16)
                                s2.append_paged_hnd(kq, vq, kp, vp, None, None, 4, 0)
                                del kr, vr, kq_r, vq_r
                            s2.append_paged_hnd(k_all[:, :, far_end_t1:T_pre], v_all[:, :, far_end_t1:T_pre], kp, vp, None, None, far_end_t1, 0)
                            st_map[li] = {
                                "k_pool": kp, "v_pool": vp, "seq_len": T_pre,
                                "far_end": far_end_t1, "H_kv": H_kv, "D": D, "use_stride": us,
                            }
                            continue
                        st_map[li] = {"k_pool": kp, "v_pool": vp, "seq_len": T_pre, "far_end": far_end_t1, "H_kv": H_kv, "D": D}
                return st_map

            # mw_nvfp4_4o6k_h64 uses lt_mw_nvfp4_h64_live so newly closed decode SBs are also rotated+quantized!
            attn_impl_fi = "lt_mw_nvfp4_h64_live" if fi_mode == "mw_nvfp4_4o6k_h64" else "fi_live_v4"

            def _mk_fi():
                s2._FI_ACTIVE.update({"mode": fi_mode, "state": _build_fi_state(), "H_q": H_q, "H_kv": H_kv, "D": D})
                return s2.DummyDecodeCache(T_pre, num_layers)

            def _rw_fi():
                st_map = s2._FI_ACTIVE["state"]
                for li in range(num_layers):
                    st = st_map[li]
                    st["seq_len"] = T_pre
                    # If a 512-tok SB closed during TF steps in mw_*, restore the touched tail slots from bf_cache!
                    if fi_mode.startswith("mw_") and st.get("far_end", far_end_t1) > far_end_t1:
                        k_all, v_all = _get_kv_gpu(li)
                        s2.append_paged_hnd(
                            k_all[:, :, far_end_t1:T_pre], v_all[:, :, far_end_t1:T_pre],
                            st["k_pool"], st["v_pool"], None, None, far_end_t1, 0,
                        )
                        st["far_end"] = far_end_t1
                return s2.DummyDecodeCache(T_pre, num_layers)

            tf_c, txt1, txt2 = _run_tf_and_gen(_mk_fi, _rw_fi, attn_impl_fi)
            s2._FI_ACTIVE["state"] = {}
            gc.collect(); torch.cuda.empty_cache()
            _record_trial(m_name, tf_c, txt1, txt2, time.perf_counter() - t0, vb)

        # 3b. Native b12x NVFP4 (4o6k)
        if "nvfp4_4o6k" in methods:
            t0 = time.perf_counter()

            def _mk_nvfp4():
                fp4_st = {}
                for li in range(num_layers):
                    k_g, v_g = _get_kv_gpu(li)
                    k_all = k_g[0].transpose(0, 1).contiguous()
                    v_all = v_g[0].transpose(0, 1).contiguous()
                    del k_g, v_g
                    dev = k_all.device
                    sm_sc = float(getattr(model.model.layers[li].self_attn, "scaling", D ** -0.5))
                    entry = s2._B12X_DEV[(dev.index, "nvfp4_4o6k")]
                    with torch.cuda.device(dev):
                        kc = torch.zeros((npages_fp4, s2.PAGE_SIZE_FP4, H_kv, D // 2), device=dev, dtype=torch.uint8)
                        vc = torch.zeros((npages_fp4, s2.PAGE_SIZE_FP4, H_kv, D // 2), device=dev, dtype=torch.uint8)
                        ks = torch.zeros((npages_fp4, s2.PAGE_SIZE_FP4, H_kv, D // 16), device=dev, dtype=torch.uint8)
                        vs = torch.zeros((npages_fp4, s2.PAGE_SIZE_FP4, H_kv, D // 16), device=dev, dtype=torch.uint8)
                        slots = torch.arange(T_pre, device=dev, dtype=torch.int64)
                        s2.paged_decode.write_kv(entry["decl"], key=k_all, value=v_all, k_cache=kc, v_cache=vc, slot_mapping=slots, k_scales=ks, v_scales=vs)
                        q_buf = torch.empty((1, H_q, D), device=dev, dtype=torch.bfloat16)
                        out_buf = torch.empty((1, H_q, D), device=dev, dtype=torch.bfloat16)
                        binding = s2.paged_decode.bind(
                            entry["decl"], scratch=entry["scratch"], q=q_buf,
                            k_cache=kc, k_scales=ks, v_cache=vc, v_scales=vs, output=out_buf,
                            page_table=entry["page_table"][:, :npages_fp4], cache_seqlens=entry["seqlens"],
                            cu_seqlens_q=entry["cu_q"], softmax_scale=sm_sc,
                        )
                    fp4_st[li] = {"k_cache": kc, "v_cache": vc, "k_scales": ks, "v_scales": vs, "q_buf": q_buf, "out_buf": out_buf, "binding": binding, "seq_len": T_pre}
                s2._NVFP4_ACTIVE.update({"kv_dtype": "nvfp4_4o6k", "state": fp4_st})
                return s2.DummyDecodeCache(T_pre, num_layers)

            def _rw_nvfp4():
                for st in s2._NVFP4_ACTIVE["state"].values():
                    st["seq_len"] = T_pre
                return s2.DummyDecodeCache(T_pre, num_layers)

            tf_c, txt1, txt2 = _run_tf_and_gen(_mk_nvfp4, _rw_nvfp4, "b12x_live_v4")
            s2._NVFP4_ACTIVE["state"] = {}
            gc.collect(); torch.cuda.empty_cache()
            _record_trial("nvfp4_4o6k", tf_c, txt1, txt2, time.perf_counter() - t0, 1.125 * D)

        # 3c. Quest-GQA & Multipole-GQA live multi-layer decode (build cells ONCE per family & rewind!)
        C_t1 = max(0, (far_end_t1 - 4) // 32)
        t_rem = T_pre - far_end_t1
        init_tail_len = 4 + t_rem
        tail_cap = init_tail_len + max_gen + (len(live_t2_suffix) + max_gen_t2 if live_t2_suffix else 0) + TF_KL_STEPS + 32

        for fam_prefix, fam_variants in [
            ("quest_", [("quest_gqa_12", 12), ("quest_gqa_25", 25)]),
            ("multipole_", [("multipole_gqa_10", 10), ("multipole_gqa_25", 25)]),
        ]:
            active_vars = [(m, pct) for m, pct in fam_variants if m in methods]
            if not active_vars:
                continue
            t_build0 = time.perf_counter()
            st_layers = {}
            for li, lyr in enumerate(model.model.layers):
                k_g, v_g = _get_kv_gpu(li)
                k_all, v_all = k_g[0], v_g[0]
                dev = k_all.device
                k_ex_b = torch.empty((H_kv, tail_cap, D), device=dev, dtype=torch.bfloat16)
                v_ex_b = torch.empty((H_kv, tail_cap, D), device=dev, dtype=torch.bfloat16)
                k_ex_b[:, :4].copy_(k_all[:, :4])
                v_ex_b[:, :4].copy_(v_all[:, :4])
                if t_rem > 0:
                    k_ex_b[:, 4 : 4 + t_rem].copy_(k_all[:, far_end_t1:T_pre])
                    v_ex_b[:, 4 : 4 + t_rem].copy_(v_all[:, far_end_t1:T_pre])
                entry = {"k_ex": k_ex_b, "v_ex": v_ex_b, "tail_len": init_tail_len, "C": C_t1, "k_keep": 0}
                if C_t1 > 0:
                    if fam_prefix == "quest_":
                        kc = k_all[:, 4:far_end_t1].reshape(H_kv, C_t1, 32, D).contiguous()
                        vc = v_all[:, 4:far_end_t1].reshape(H_kv, C_t1, 32, D).contiguous()
                        kmin = kc.amin(dim=-2).float()
                        kmax = kc.amax(dim=-2).float()
                        entry.update({"k_cells": kc, "v_cells": vc, "k_pmid": 0.5 * (kmin + kmax), "k_phalf": 0.5 * (kmax - kmin)})
                    else:
                        d_rot = ica.get_module_d_rot(lyr.self_attn, D)
                        w_d = ica.compute_phase_weights(lyr.self_attn, D, d_rot, cfg_ref, dev)
                        kc_t, vc_t = ica.bisect_cells(
                            k_all[:, 4:far_end_t1].unsqueeze(0), v_all[:, 4:far_end_t1].unsqueeze(0),
                            32, 512, lam_v=0.75, k_raw=k_all[:, 4:far_end_t1].unsqueeze(0),
                            phase_cluster=True, d_rot=d_rot, use_stride=False, w_d=w_d,
                        )
                        kc, vc = kc_t[0].to(torch.bfloat16).contiguous(), vc_t[0].to(torch.bfloat16).contiguous()
                        entry.update({"k_cells": kc, "v_cells": vc, "k_bar": kc.float().mean(dim=-2), "v_bar": vc.float().mean(dim=-2)})
                st_layers[li] = entry
            dt_build = time.perf_counter() - t_build0

            for sp_m, pct in active_vars:
                t0 = time.perf_counter()
                k_keep_c = max(1, int(round(C_t1 * pct / 100.0))) if C_t1 > 0 else 0

                def _reset_sp(sp_m=sp_m, k_keep_c=k_keep_c):
                    for st in st_layers.values():
                        st["tail_len"] = init_tail_len
                        st["k_keep"] = k_keep_c
                    _LT_SPARSE_STATE.update({"mode": sp_m, "layers": st_layers})
                    return s2.DummyDecodeCache(T_pre, num_layers)

                tf_c, txt1, txt2 = _run_tf_and_gen(_reset_sp, _reset_sp, "lt_sparse_live")
                _record_trial(sp_m, tf_c, txt1, txt2, (time.perf_counter() - t0) + dt_build / len(active_vars), 4.0 * D + (4.0 * D) / 32.0)

            _LT_SPARSE_STATE["layers"] = {}
            del st_layers
            gc.collect(); torch.cuda.empty_cache()

        # 3d. Permanent Eviction live multi-layer decode (SnapKV & H2O at 30% retained KV budget!)
        for ev_m in ("snapkv_30", "h2o_30"):
            if ev_m not in methods:
                continue
            t0 = time.perf_counter()
            extra_cap = max_gen + (len(live_t2_suffix) + max_gen_t2 if live_t2_suffix else 0) + TF_KL_STEPS + 32

            def _mk_evict(ev_m=ev_m):
                ev_layers = {}
                for li in range(num_layers):
                    k_g, v_g = _get_kv_gpu(li)
                    k_all, v_all = k_g[0], v_g[0]
                    dev = k_all.device
                    keep_i = evict_keep_maps[ev_m][li].to(dev)  # [H_kv, K_keep]
                    K_keep = keep_i.shape[1]
                    h_idx = torch.arange(H_kv, device=dev, dtype=torch.long).unsqueeze(1)
                    k_comp = torch.empty((H_kv, K_keep + extra_cap, D), device=dev, dtype=torch.bfloat16)
                    v_comp = torch.empty((H_kv, K_keep + extra_cap, D), device=dev, dtype=torch.bfloat16)
                    k_comp[:, :K_keep].copy_(k_all[h_idx, keep_i])
                    v_comp[:, :K_keep].copy_(v_all[h_idx, keep_i])
                    ev_layers[li] = {"k_comp": k_comp, "v_comp": v_comp, "cur_len": K_keep, "init_len": K_keep}
                _LT_EVICT_STATE["layers"] = ev_layers
                return s2.DummyDecodeCache(T_pre, num_layers)

            def _rw_evict():
                for st in _LT_EVICT_STATE["layers"].values():
                    st["cur_len"] = st["init_len"]
                return s2.DummyDecodeCache(T_pre, num_layers)

            tf_c, txt1, txt2 = _run_tf_and_gen(_mk_evict, _rw_evict, "lt_evict_live")
            _LT_EVICT_STATE["layers"] = {}
            gc.collect(); torch.cuda.empty_cache()
            _record_trial(ev_m, tf_c, txt1, txt2, time.perf_counter() - t0, EVICT_RETENTION_FRAC * (4.0 * D))

        # 3e. IsoCast v3 presets + Zero-Byte IsoCast-MaxE (via unmodified SM120 CuTeDSL!)
        ic_live_specs = [
            ("ic_dense", "ceiling", False),
            ("ic_acc", "accurate", False),
            ("ic_bal", "balanced", False),
            ("ic_fast", "fast", False),
            ("ic_maxe_bal", "balanced", True),
            ("ic_maxe_fast", "fast", True),
        ]
        if any(m in methods for m, _, _ in ic_live_specs):
            ica.CFG.set_preset("balanced")
            # Always build layer-by-layer with extra_pages_per_req=4 (handles S3 Turn-1+Turn-2 SB closures safely!)
            ic_base = {}
            buf_cap_ic = 4 + ica.CFG.local_exact_tokens + ica.CFG.super_block + 64
            for li, lyr in enumerate(model.model.layers):
                k_all, v_all = _get_kv_gpu(li)
                dev = k_all.device
                T_k_ic = k_all.shape[2]
                d_rot = ica.get_module_d_rot(lyr.self_attn, D)
                use_stride = ica.should_use_stride(D, d_rot, ica.CFG)
                stride_m = (D // 64) if use_stride else 1
                signs = ica.get_rademacher(D, dev)
                w_d = ica.compute_phase_weights(lyr.self_attn, D, d_rot, ica.CFG, dev) if ica.CFG.phase_cluster else None
                far_span_ic = max(0, ((T_k_ic - 1 - ica.CFG.local_exact_tokens - ica.CFG.sink_tokens) // 512) * 512)
                lam_d, s_q, s_k = cik.compute_sb0_gauge_v3_cuda(
                    k_all[:, :, 4:516, :].contiguous(), signs, q_sb0=q_sb0_map[li], d_rot=d_rot, stride_m=stride_m
                )
                paged_cells = cik.bisect_and_pack_paged_v3_cuda(
                    k_all[:, :, 4 : 4 + far_span_ic, :], v_all[:, :, 4 : 4 + far_span_ic, :], signs,
                    lam_d=lam_d, signs_k=s_k, w_d=w_d, lam_v=ica.CFG.joint_kv_bisect_lam,
                    phase_cluster=ica.CFG.phase_cluster, stride_m=stride_m, extra_pages_per_req=4,
                )
                k_ex_buf = torch.empty((1, H_kv, buf_cap_ic, D), device=dev, dtype=torch.bfloat16)
                v_ex_buf = torch.empty((1, H_kv, buf_cap_ic, D), device=dev, dtype=torch.bfloat16)
                cik.transform_exact_v3_cuda(k_all[:, :, :4, :], v_all[:, :, :4, :], signs, s_k, k_ex_buf, v_ex_buf, 0, stride_m)
                tail_len_ic = T_k_ic - 4 - far_span_ic
                if tail_len_ic > 0:
                    cik.transform_exact_v3_cuda(
                        k_all[:, :, 4 + far_span_ic :, :], v_all[:, :, 4 + far_span_ic :, :],
                        signs, s_k, k_ex_buf, v_ex_buf, 4, stride_m,
                    )
                ic_base[li] = {
                    "B": 1, "H_kv": H_kv, "D": D, "device": dev,
                    "last_T_k": T_k_ic, "far_span": far_span_ic, "cells": paged_cells,
                    "init_num_sb": int(paged_cells["num_sb"]),
                    "init_v_ref_state": (paged_cells["v_ref_state"][0].clone(), int(paged_cells["v_ref_state"][1])),
                    "k_ex_buf": k_ex_buf, "v_ex_buf": v_ex_buf,
                    "tail_len": tail_len_ic, "has_sink": True, "ex_is_raw": False,
                    "lam_d": lam_d, "s_q": s_q, "s_k": s_k,
                }
                del k_all, v_all
            for m_name, preset_name, use_maxe in ic_live_specs:
                if m_name not in methods:
                    continue
                t0 = time.perf_counter()
                ica.CFG.set_preset(preset_name)
                saved_cs = _apply_maxe_cell_stats(ic_base, D) if use_maxe else None
                orig_append_fn = ica._CUDA_V3_APPEND_PAGED_FN
                if use_maxe and orig_append_fn is not None:
                    kerr_lo = 10 * D + 64
                    kerr_hi = 10 * D + 128

                    def _maxe_append_wrapper(old_c, new_c):
                        prev_sb = int(old_c["num_sb"])
                        res_c = orig_append_fn(old_c, new_c)
                        cur_sb = int(res_c["num_sb"])
                        if cur_sb > prev_sb:
                            pool = res_c["pool"]
                            for sb_i in range(prev_sb, cur_sb):
                                pid = int(res_c["page_table"][0, sb_i].item())
                                k_err_f16 = pool.plane_p1[pid, :, :, kerr_lo:kerr_hi].contiguous().view(torch.float16)
                                pool.cell_stats[pid, :, :, 2].copy_(k_err_f16.amax(dim=-1))
                        return res_c

                    ica._CUDA_V3_APPEND_PAGED_FN = _maxe_append_wrapper
                try:
                    def _mk_ic():
                        s2.restore_isocast_preset(model, ic_base)
                        if use_maxe:
                            _apply_maxe_cell_stats(ic_base, D)
                        return s2.DummyDecodeCache(T_pre, num_layers)

                    tf_c, txt1, txt2 = _run_tf_and_gen(_mk_ic, _mk_ic, "isometric_cascade")
                finally:
                    ica._CUDA_V3_APPEND_PAGED_FN = orig_append_fn
                    if saved_cs is not None:
                        _restore_cell_stats(ic_base, saved_cs)
                _record_trial(m_name, tf_c, txt1, txt2, time.perf_counter() - t0, 1.125 * D + 6.25)

            for lyr in model.model.layers:
                lyr.self_attn._ic_cell_cache = None
            del ic_base

    del bf_cache, bf_cpu_kv, q_sb0_map, q_obs_map, q_h2o_map, captured_q_t1, captured_q_t2
    gc.collect()
    torch.cuda.empty_cache()
    return {"per_layer_rows": per_layer_rows, "trial_rows": trial_rows, "outlier_traces": outlier_traces}


def _write_tidy_tables(rows: list[dict[str, Any]], base_path: Path):
    if not rows:
        return
    base_path.parent.mkdir(parents=True, exist_ok=True)
    cols = list(dict.fromkeys(k for r in rows for k in r.keys()))
    tbl = pa.Table.from_pylist(rows)
    pq.write_table(tbl, base_path.with_suffix(".parquet"), compression="zstd")
    with open(base_path.with_suffix(".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description="Track 2: IsoCast Adversarial Lost-Token Benchmark")
    ap.add_argument("--model", default="qwen3_30b_a3b", help="Model slug or HF ID (qwen3_30b_a3b, llama31_8b, mistral_7b)")
    ap.add_argument("--suite-dir", type=Path, default=default_suite_dir())
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--slices", nargs="*", default=list(SLICES))
    ap.add_argument("--lengths", type=int, nargs="*", default=None)
    ap.add_argument("--trials", type=int, default=12)
    ap.add_argument("--methods", nargs="*", default=None)
    ap.add_argument("--smoke", action="store_true", help="Gate B: 2-trial x 32K smoke pass across all 5 slices (bf16 + ic_bal)")
    ap.add_argument("--skip-live-gen", action="store_true")
    ap.add_argument("--resume", action="store_true", help="Resume from existing parquet checkpoints in out_dir")
    args = ap.parse_args()

    spec = get_model_spec(args.model)
    assert spec.track == "isocast", f"{spec.model_id} belongs to track {spec.track}, not isocast"
    base_out = args.out_dir if args.out_dir else (default_results_dir() / "isocast" / spec.slug)
    if args.smoke:
        lengths = [32768]
        n_trials = 2
        methods = list(SMOKE_METHODS)
        out_dir = base_out / "smoke"
    else:
        lengths = args.lengths if args.lengths else list(spec.lengths)
        n_trials = args.trials
        methods = args.methods if args.methods else list(ALL_ISOCAST_METHODS)
        out_dir = base_out
    out_dir.mkdir(parents=True, exist_ok=True)

    if not os.environ.get("FLASHINFER_PATH") and os.path.isdir("/home/repne/flashinfer"):
        os.environ["FLASHINFER_PATH"] = "/home/repne/flashinfer"
    from env_utils import setup_paths
    setup_paths(need_b12x=True)
    import stage2_live_accuracy as s2
    from transformers import AutoModelForCausalLM, AutoTokenizer

    _register_custom_live_backends()
    t_start = time.perf_counter()
    print(f"=== TRACK 2 (IsoCast): {spec.model_id} ({spec.slug}) | smoke={args.smoke} | lengths={lengths} | trials={n_trials} ===", flush=True)

    tok = AutoTokenizer.from_pretrained(spec.model_id, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        spec.model_id, dtype=torch.bfloat16, device_map="balanced", local_files_only=True
    ).eval()
    ica.prepare_isocast_model(model)
    H_q = int(model.config.num_attention_heads)
    H_kv = int(model.config.num_key_value_heads)
    D = int(getattr(model.config, "head_dim", None) or (model.config.hidden_size // H_q))

    # Ensure stage2 page table caps accommodate 256K + Turn-2 continuation + generation
    max_total_len = max(lengths) + 2560
    s2.MAX_FI_PAGES = max(s2.MAX_FI_PAGES, (max_total_len + s2.PAGE_SIZE_FI - 1) // s2.PAGE_SIZE_FI)
    s2.MAX_FP4_PAGES = max(s2.MAX_FP4_PAGES, (max_total_len + s2.PAGE_SIZE_FP4 - 1) // s2.PAGE_SIZE_FP4)

    all_layer_rows: list[dict[str, Any]] = []
    all_trial_rows: list[dict[str, Any]] = []
    all_traces: list[dict[str, Any]] = []
    done_ex_ids: set[str] = set()
    if args.resume and (out_dir / "isocast_per_layer.parquet").exists():
        all_layer_rows = pq.read_table(out_dir / "isocast_per_layer.parquet").to_pylist()
        if (out_dir / "isocast_trials.parquet").exists():
            all_trial_rows = pq.read_table(out_dir / "isocast_trials.parquet").to_pylist()
        if (out_dir / "isocast_traces.json").exists():
            all_traces = json.loads((out_dir / "isocast_traces.json").read_text())
        done_ex_ids = {r["example_id"] for r in (all_trial_rows or all_layer_rows)}
        print(f"  [RESUME] Loaded {len(done_ex_ids)} completed examples from {out_dir}", flush=True)

    if "bf16" not in methods and not args.skip_live_gen:
        print("[WARN] 'bf16' omitted from --methods: kl_vs_bf16 and top1_agree will be NaN (no silent fallback).", flush=True)

    need_b12x = any(m in methods for m in ("nvfp4_4o6k", "mw_nvfp4_4o6k", "mw_nvfp4_4o6k_h64"))
    if need_b12x:
        s2._init_b12x(H_q, H_kv, D)
    try:
        for s_name in args.slices:
            for L in lengths:
                examples = load_shard_examples(args.suite_dir, spec.slug, s_name, L)[:n_trials]
                for ex in examples:
                    if ex["example_id"] in done_ex_ids:
                        continue
                    t_tr = time.perf_counter()
                    res = evaluate_isocast_trial(
                        model, tok, ex, methods, H_q, H_kv, D, skip_live_gen=args.skip_live_gen
                    )
                    all_layer_rows.extend(res["per_layer_rows"])
                    all_trial_rows.extend(res["trial_rows"])
                    all_traces.extend(res["outlier_traces"])
                    done_ex_ids.add(ex["example_id"])
                    dt_tr = time.perf_counter() - t_tr
                    t1_str = " | ".join(
                        f"{r['method']}={r['turn1_primary_score']:.3f}" for r in res["trial_rows"][:5]
                    )
                    print(f"  [{ex['example_id']}] ({dt_tr:.1f}s) | {t1_str}", flush=True)

                    _write_tidy_tables(all_layer_rows, out_dir / "isocast_per_layer")
                    _write_tidy_tables(all_trial_rows, out_dir / "isocast_trials")
                    (out_dir / "isocast_traces.json").write_text(json.dumps(all_traces, indent=2))
    finally:
        if need_b12x:
            s2._close_b12x()

    summary = {
        "track": "isocast",
        "model_slug": spec.slug,
        "model_id": spec.model_id,
        "smoke": bool(args.smoke),
        "slices": args.slices,
        "lengths": lengths,
        "trials_per_slice": n_trials,
        "methods": methods,
        "n_layer_rows": len(all_layer_rows),
        "n_trial_rows": len(all_trial_rows),
        "wall_seconds": round(time.perf_counter() - t_start, 2),
    }
    (out_dir / "isocast_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nTRACK 2 ({spec.slug}) COMPLETE in {summary['wall_seconds']:.1f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
