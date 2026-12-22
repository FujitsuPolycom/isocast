"""
Stage 4 — Tier Occupancy, 5-Component Ablation, and Missing Baselines
(Rotated MW-NVFP4*, Quest Page-Box Sparse, Multipole-Style Centroid Fallback).

Reuses the exact captured independent-stream KV snapshots from Stage 0
(`$ISOCAST_KV_DIR/indep_kv_{L}.pt`, B=8 streams covering all 8 mod-512
offsets uniformly across 6 sampled layers [0, 9, 19, 28, 38, 47]).

Outputs:
  - Part A: Tier occupancy (%Prn / %Mo / %T1 / %T2), effective far & total B/tok
    read per KV head, and head Rel-L2 / min-cos across 8K..256K x eps={0.03, 0.10, 0.20}
    (+ per-layer breakdown at 256K eps=0.10).
  - Part B: One-at-a-time component ablation at 64K & 256K (B=8, eps=0.10):
      Full IsoCast, w/o Dual-Gauge (lam=1), w/o Clustering (contiguous 32-tok),
      w/o Joint V Clustering (lam_v=0), w/o Phase Weights (w_d=1),
      w/o Esscher (0.5*sig^2=0), w/o W_O GQA Weights (om=1),
      w/o Monopole Tier (3-tier: Prn/T1/T2), w/o Prune Tier (Mo/T1/T2).
  - Part C: Missing literature baselines at 64K & 256K (B=8, identical FP32 refs):
      - MW-NVFP4* (s6 & 4o6k): unrotated vs +H_64 vs +DualGauge+H_64
      - Quest (page_size=32): GQA-shared & per-head at 12% (matched traffic) & 25%
      - Multipole-style centroid fallback (32-tok clustered cells): GQA & per-head at 10% & 25%

Saves structured JSON to `results/<model>_stage4_ablations_occupancy.json`.
"""
import argparse
import gc
import json
import math
import os
import sys
import time
from env_utils import default_kv_dir, setup_paths

setup_paths(need_b12x=False)

import torch
import torch.nn.functional as F

import isometric_cascade_attn as ica

LENGTHS = [8192, 16384, 32768, 65536, 131072, 262144]
ABLATION_LENGTHS = [65536, 262144]
PRESETS = [("ic_acc", 0.03), ("ic_bal", 0.10), ("ic_fast", 0.20)]
_E2M1_POS = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


def _default_json_path(model_name: str, tag: str) -> str:
    slug = model_name.split("/")[-1].lower().replace("-", "_").replace(".", "_")
    return os.path.join("results", f"{slug}_{tag}.json")


def compute_p_tight(ell: torch.Tensor, U: torch.Tensor, m_est: torch.Tensor, l_est: torch.Tensor) -> torch.Tensor:
    """Overflow-safe v3 self-normalized single-needle posterior mass bound in (0, 1]."""
    a_l = ell - m_est
    b_u = U - m_est
    m_loc = torch.clamp(b_u, min=0.0)
    num = torch.exp((a_l - m_loc).clamp(min=-80.0)) + torch.exp((b_u - m_loc).clamp(min=-80.0))
    den = l_est * torch.exp((-m_loc).clamp(min=-80.0)) + torch.exp((b_u - m_loc).clamp(min=-80.0)) + 1e-12
    return num / den


def quant_dequant_nvfp4_block16(x: torch.Tensor, mode: str = "s6") -> torch.Tensor:
    """
    Exact block-16 E2M1 FP4 with FP8 E4M3 block scales (matching b12x NVFP4).
    mode='s6': standard amax / 6.0 scaling.
    mode='4o6': adaptive min-MSE choice between amax / 6.0 and amax / 4.0 per 16-elem block.
    Input x: [..., D] where D % 16 == 0. Returns FP32 tensor of same shape.
    """
    orig_shape = x.shape
    dev = x.device
    xb = x.float().reshape(-1, 16)
    pos_grid = torch.tensor(_E2M1_POS, device=dev, dtype=torch.float32)  # [8]
    # Midpoints between consecutive E2M1 magnitudes
    mids = 0.5 * (pos_grid[:-1] + pos_grid[1:])                          # [7]

    def _q_with_div(div_val: float):
        amax = xb.abs().amax(dim=-1, keepdim=True)
        # FP8 E4M3FN block scale (min positive subnormal is 2^-9, matching stage2_live_accuracy.py!)
        sc = (amax / div_val).clamp(min=2.0 ** -9, max=448.0).to(torch.float8_e4m3fn).float()
        u = (xb / sc).clamp(-6.0, 6.0)
        mag = u.abs()
        idx = torch.bucketize(mag, mids)  # [M, 16] in 0..7
        qmag = pos_grid[idx]
        q = torch.where(u >= 0.0, qmag, -qmag) * sc
        q = torch.where(amax > 0.0, q, torch.zeros_like(q))
        return q

    q6 = _q_with_div(6.0)
    if mode == "s6":
        return q6.reshape(orig_shape)
    q4 = _q_with_div(4.0)
    err6 = (xb - q6).pow(2).sum(dim=-1, keepdim=True)
    err4 = (xb - q4).pow(2).sum(dim=-1, keepdim=True)
    best = torch.where(err4 < err6, q4, q6)
    return best.reshape(orig_shape)


def assemble_stream_indices(snap: dict, B: int):
    """Exact Stage-3 batch assembly order covering all 8 mod-512 offsets uniformly at B=8."""
    n_docs = len(snap["streams"])
    pairs = []
    for b in range(B):
        d_i = b % n_docs
        n_q = len(snap["streams"][d_i]["layers"][snap["save_layers"][0]]["kv_lens"])
        q_i = (n_q - 1) - (b // n_docs)
        pairs.append((d_i, q_i))
    return pairs


@torch.no_grad()
def eval_isocast_stream(
    k_raw: torch.Tensor,
    v_raw: torch.Tensor,
    q_one: torch.Tensor,
    o_ref: torch.Tensor,
    lam_d: torch.Tensor,
    om: torch.Tensor,
    w_d: torch.Tensor,
    scale: float,
    d_rot: int,
    use_stride: bool,
    eps_list: list[float],
    *,
    use_dual_gauge: bool = True,
    use_clustering: bool = True,
    lam_v: float = 0.75,
    phase_cluster: bool = True,
    uniform_phase_weights: bool = False,
    use_esscher: bool = True,
    use_wo_weights: bool = True,
    disable_monopole: bool = False,
    disable_prune: bool = False,
):
    """
    Exact FP32 IsoCast v3 reference evaluation for one stream (1, H_kv, L_doc, D).
    Packs cells ONCE and evaluates every eps in `eps_list`.
    Returns dict[eps -> metrics].
    """
    dev = k_raw.device
    H_kv = int(k_raw.shape[1])
    L_doc = int(k_raw.shape[2])
    D = int(k_raw.shape[3])
    H_q = int(q_one.shape[1])
    G = H_q // H_kv
    N = 32
    S = 512

    far_span = max(0, ((L_doc - 1 - 128 - 4) // S) * S)
    far_end = 4 + far_span
    C = far_span // N
    L_ex = L_doc - far_span

    lam_use = lam_d if use_dual_gauge else torch.ones_like(lam_d)
    om_use = om if use_wo_weights else torch.ones_like(om)

    k_gauged = k_raw.float() / lam_use.unsqueeze(2)                                      # [1, H_kv, L_doc, D]
    q_gauged = (q_one.float() * lam_use.repeat_interleave(G, dim=1).unsqueeze(2)) * scale
    k_h = ica._rot_fwd(k_gauged, use_stride)
    v_h = ica._rot_fwd(v_raw.float(), use_stride)
    q_h = ica._rot_fwd(q_gauged, use_stride)
    q_g = q_h.view(H_kv, G, D)
    q_norm = q_g.norm(dim=-1, keepdim=True)                                              # [H_kv, G, 1]

    # Exact BF16 sink+local anchor E
    k_ex = torch.cat([k_h[:, :, :4, :], k_h[:, :, far_end:L_doc, :]], dim=2)[0]
    v_ex = torch.cat([v_h[:, :, :4, :], v_h[:, :, far_end:L_doc, :]], dim=2)[0]
    s_ex = torch.einsum("hgd,hnd->hgn", q_g, k_ex)
    m_ex = s_ex.amax(dim=-1, keepdim=True)
    w_ex = torch.exp(s_ex - m_ex)
    l_ex = w_ex.sum(dim=-1, keepdim=True)
    o_ex = torch.einsum("hgn,hnd->hgd", w_ex, v_ex)

    # Partition far super-blocks into 32-token cells
    k_far_h = k_h[:, :, 4:far_end, :]
    v_far_h = v_h[:, :, 4:far_end, :]
    if use_clustering:
        k_far_gauged = k_gauged[:, :, 4:far_end, :]
        w_use = torch.ones_like(w_d) if uniform_phase_weights else (w_d if phase_cluster else None)
        k_cells, v_cells = ica.bisect_cells(
            k_far_h, v_far_h, N, S,
            lam_v=lam_v, k_raw=k_far_gauged,
            phase_cluster=phase_cluster, d_rot=d_rot, use_stride=use_stride,
            w_d=w_use,
        )
        k_f = k_cells[0].float()
        v_f = v_cells[0].float()
    else:
        k_f = k_far_h[0].reshape(H_kv, C, N, D).float()
        v_f = v_far_h[0].reshape(H_kv, C, N, D).float()

    c_B = k_f.mean(dim=-2).to(torch.bfloat16).float()
    v_bar = v_f.mean(dim=-2).to(torch.bfloat16).float()
    k_delta = k_f - c_B.unsqueeze(-2)
    v_delta = v_f - v_bar.unsqueeze(-2)

    k_msb_p, k_lsb_p, k_rms, k_err = ica.pack_tree_k(k_delta, use_fp8_codebooks=True)
    v_q4_p, v_scale = ica.pack_lm4_v(v_delta, use_fp8_codebooks=True)

    # Causal cumulative SB v_ref + FP16 cell stats
    cells_per_sb = 16
    num_sb = C // cells_per_sb
    v_tot2 = v_f.pow(2).sum(dim=-1).mean(dim=-1)
    sb_tot2 = v_tot2.reshape(H_kv, num_sb, cells_per_sb).mean(dim=-1)
    cum_sum = sb_tot2.cumsum(dim=-1)
    sb_cnts = torch.arange(1, num_sb + 1, device=dev, dtype=torch.float32).view(1, num_sb)
    v_ref_cell = (cum_sum / sb_cnts).sqrt().clamp(min=1e-6).repeat_interleave(cells_per_sb, dim=-1)

    nu_max = (v_f.norm(dim=-1).amax(dim=-1) / v_ref_cell).to(torch.float16).float()
    nu1 = (v_delta.norm(dim=-1).pow(2).mean(dim=-1).sqrt() / v_ref_cell).to(torch.float16).float()
    rho1 = k_err.float().pow(2).mean(dim=-1).sqrt().to(torch.float16).float()

    s_cent = torch.einsum("hgd,hcd->hgc", q_g, c_B)
    ell1 = torch.empty((H_kv, G, C), device=dev, dtype=torch.float32)
    U1 = torch.empty((H_kv, G, C), device=dev, dtype=torch.float32)
    disp2_1 = torch.empty((H_kv, G, C), device=dev, dtype=torch.float32)
    v_att_t1 = torch.empty((H_kv, G, C, D), device=dev, dtype=torch.float32)
    ell2 = torch.empty((H_kv, G, C), device=dev, dtype=torch.float32)
    v_att_t2 = torch.empty((H_kv, G, C, D), device=dev, dtype=torch.float32)

    ev_z = 3.5
    for cs in range(0, C, 256):
        ce = min(C, cs + 256)
        k_q2_c = ica.unpack_2bit_k(k_msb_p[:, cs:ce], k_rms[:, cs:ce], use_fp8_codebooks=True)
        k_q4_c = ica.unpack_4bit_tree_k(k_msb_p[:, cs:ce], k_lsb_p[:, cs:ce], k_rms[:, cs:ce], use_fp8_codebooks=True)
        v_q4_c = v_bar[:, cs:ce].unsqueeze(-2) + ica.unpack_lm4_v(v_q4_p[:, cs:ce], v_scale[:, cs:ce], use_fp8_codebooks=True)

        s_q2_c = s_cent[:, :, cs:ce].unsqueeze(-1) + torch.einsum("hgd,hcnd->hgcn", q_g, k_q2_c)
        sig_c = q_norm.unsqueeze(-1) * k_err[:, cs:ce].float().unsqueeze(1)
        ess_c = (0.5 * sig_c.pow(2)).clamp(max=1.0) if use_esscher else torch.zeros_like(sig_c)
        s_t1_c = s_q2_c + ess_c
        U1[:, :, cs:ce] = (s_q2_c + ev_z * sig_c).amax(dim=-1)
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

    sig1 = q_norm * rho1.unsqueeze(1)
    gamma1 = (disp2_1 + sig1.pow(2)).sqrt().clamp(max=1.0)

    # Pass-1 global normalizer
    m_est = torch.maximum(m_ex, ell1.amax(dim=-1, keepdim=True))
    l_est = l_ex * torch.exp((m_ex - m_est).clamp(min=-80.0)) + torch.exp((ell1 - m_est).clamp(min=-80.0)).sum(dim=-1, keepdim=True)
    p_cell = torch.exp((ell1 - m_est).clamp(min=-80.0)) / (l_est + 1e-12)
    p_tight = compute_p_tight(ell1, U1, m_est, l_est)

    om3 = om_use.unsqueeze(-1)
    wp = om3 * p_cell
    wpg = wp * gamma1
    pc_gqa = wp.pow(2).mean(dim=1).sqrt()
    pcg_gqa = wpg.pow(2).mean(dim=1).sqrt()
    pu_max_prn = (om3 * p_tight).amax(dim=1)
    p_tilde = wp.mean(dim=1)
    kappa_t2 = 2.0 * math.sqrt(2.0 * math.log(N))
    t2_score = (om3 * p_tight * sig1 * (nu1.unsqueeze(1) + 2.0 * (1.0 - p_cell) * nu_max.unsqueeze(1))).amax(dim=1) * kappa_t2

    # Exact Table-1 per-KV-head read bytes (logical & actual kernel reload)
    b_f1 = (2.0 * D + 6.0) / N + 0.25 * D + 4.0       # 44.1875 at D=128
    b_vbar = (2.0 * D) / N                             # 8.0 at D=128
    b_v4 = 0.5 * D + 2.0                               # 66.0 at D=128
    b_t2_log = 0.25 * D                                # 32.0 at D=128
    b_t2_krn = 0.25 * D + 0.25 * D + 2.0               # 66.0 at D=128 (k_lsb + reload k_msb + s_K)
    b_ex_bf16 = 4.0 * D                                # 512.0 at D=128
    far_frac = far_span / float(L_doc)
    ex_frac = L_ex / float(L_doc)

    ref_n = o_ref.norm(dim=-1).clamp(min=1e-6)
    results = {}
    for eps in eps_list:
        if eps <= 0.0:
            prn = torch.zeros((H_kv, C), dtype=torch.bool, device=dev)
            mo = torch.zeros_like(prn)
            t1 = torch.zeros_like(prn)
            t2 = torch.ones_like(prn)
        else:
            prn = ((pc_gqa * nu_max) <= (0.25 * eps / max(1, C))) & ((pu_max_prn * nu_max) <= (0.25 * eps))
            if disable_prune:
                prn = torch.zeros_like(prn)
            rem = ~prn
            t2 = rem & (t2_score > eps)
            mono_rhs = (2.0 * eps) * (0.5 * p_tilde + 0.5 / max(1, C))
            mo = rem & (~t2) & ((pcg_gqa * nu1) <= mono_rhs)
            if disable_monopole:
                mo = torch.zeros_like(mo)
            t1 = rem & (~mo) & (~t2)

        # Final softmax assembly
        m_neg = torch.tensor(float("-inf"), device=dev, dtype=torch.float32)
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
        out = ica._rot_inv((o_num / (l_tot + 1e-12)).reshape(1, H_q, 1, D), use_stride).reshape(H_q, D)
        rl2 = (out - o_ref).norm(dim=-1) / ref_n
        cos = F.cosine_similarity(out, o_ref, dim=-1)

        tot_c = float(H_kv * C)
        p_prn = prn.float().sum().item() / tot_c
        p_mo = mo.float().sum().item() / tot_c
        p_t1 = t1.float().sum().item() / tot_c
        p_t2 = t2.float().sum().item() / tot_c
        b_far_log = b_f1 + (1.0 - p_prn) * b_vbar + (p_t1 + p_t2) * b_v4 + p_t2 * b_t2_log
        b_far_krn = b_f1 + (1.0 - p_prn) * b_vbar + (p_t1 + p_t2) * b_v4 + p_t2 * b_t2_krn
        b_tot_krn = far_frac * b_far_krn + ex_frac * b_ex_bf16

        results[eps] = {
            "rl2": rl2.cpu(), "cos": cos.cpu(),
            "p_prn": p_prn, "p_mo": p_mo, "p_t1": p_t1, "p_t2": p_t2,
            "b_far_log": b_far_log, "b_far_krn": b_far_krn, "b_tot_krn": b_tot_krn,
        }

    del k_f, v_f, k_delta, v_delta, k_msb_p, k_lsb_p, k_rms, k_err, v_q4_p, v_scale, v_att_t1, v_att_t2
    return results


@torch.no_grad()
def eval_extra_baselines_stream(
    k_raw: torch.Tensor,
    v_raw: torch.Tensor,
    q_one: torch.Tensor,
    o_ref: torch.Tensor,
    lam_d: torch.Tensor,
    w_d: torch.Tensor,
    scale: float,
    d_rot: int,
    use_stride: bool,
):
    """
    Evaluate missing literature baselines on the exact same stream & FP32 reference:
      1. Rotated MW-NVFP4* (s6 & 4o6k): unrotated, +H_64, +DualGauge+H_64
      2. Quest page-box sparse (page_size=32): GQA-shared & per-head at 12% and 25%
      3. Multipole-style centroid fallback (32-tok phase-clustered cells): GQA & per-head at 10% and 25%
    """
    H_kv = int(k_raw.shape[1])
    L_doc = int(k_raw.shape[2])
    D = int(k_raw.shape[3])
    H_q = int(q_one.shape[1])
    G = H_q // H_kv
    N = 32
    S = 512
    far_span = max(0, ((L_doc - 1 - 128 - 4) // S) * S)
    far_end = 4 + far_span
    C = far_span // N
    L_ex = L_doc - far_span
    far_frac = far_span / float(L_doc)
    ex_frac = L_ex / float(L_doc)
    ref_n = o_ref.norm(dim=-1).clamp(min=1e-6)
    out_map = {}

    def _score_out(out_q: torch.Tensor, b_far: float, stor_b: float, union_frac: float = None):
        rl2 = (out_q - o_ref).norm(dim=-1) / ref_n
        cos = F.cosine_similarity(out_q, o_ref, dim=-1)
        b_tot = far_frac * b_far + ex_frac * (4.0 * D)
        rec = {"rl2": rl2.cpu(), "cos": cos.cpu(), "b_far_krn": b_far, "b_tot_krn": b_tot, "stor_b": stor_b}
        if union_frac is not None:
            rec["gqa_union_frac"] = union_frac
        return rec

    def _chunked_sdpa(q_g_in, k_all_in, v_all_in):
        """Exact FP32 chunked attention: q_g_in [H_kv, G, D], k_all_in/v_all_in [H_kv, L, D]."""
        m_r = torch.full((H_kv, G, 1), float("-inf"), device=q_g_in.device, dtype=torch.float32)
        l_r = torch.zeros((H_kv, G, 1), device=q_g_in.device, dtype=torch.float32)
        o_r = torch.zeros((H_kv, G, D), device=q_g_in.device, dtype=torch.float32)
        for ts in range(0, k_all_in.shape[1], 8192):
            te = min(k_all_in.shape[1], ts + 8192)
            sc = torch.einsum("hgd,hnd->hgn", q_g_in, k_all_in[:, ts:te])
            m_b = sc.amax(dim=-1, keepdim=True)
            m_n = torch.maximum(m_r, m_b)
            a = torch.exp((m_r - m_n).clamp(min=-80.0))
            w = torch.exp((sc - m_n).clamp(min=-80.0))
            l_r = l_r * a + w.sum(dim=-1, keepdim=True)
            o_r = o_r * a + torch.einsum("hgn,hnd->hgd", w, v_all_in[:, ts:te])
            m_r = m_n
        return o_r / (l_r + 1e-12)

    # --- 1. MW-NVFP4* (unrotated, +H_64, +DualGauge+H_64) ---
    # NVFP4 far storage/read per KV head: 2*(D/2 + D/16) = 1.125*D = 144 B/tok at D=128
    b_nvfp4 = 1.125 * D
    for tag, use_rot, use_dg in [
        ("MW-NVFP4 (s6, unrot)", False, False),
        ("MW-NVFP4 (s6) + H64", True, False),
        ("MW-NVFP4 (s6) + DG+H64", True, True),
        ("MW-NVFP4 (4o6k, unrot)", False, False),
        ("MW-NVFP4 (4o6k) + H64", True, False),
        ("MW-NVFP4 (4o6k) + DG+H64", True, True),
    ]:
        k_mode = "4o6" if "4o6k" in tag else "s6"
        lam_u = lam_d if use_dg else torch.ones_like(lam_d)
        k_g = k_raw.float() / lam_u.unsqueeze(2)
        q_g = (q_one.float() * lam_u.repeat_interleave(G, dim=1).unsqueeze(2)) * scale
        v_g = v_raw.float()
        if use_rot:
            k_g = ica._rot_fwd(k_g, use_stride)
            v_g = ica._rot_fwd(v_g, use_stride)
            q_g = ica._rot_fwd(q_g, use_stride)
        k_hat = k_g[0].clone()
        v_hat = v_g[0].clone()
        for ts in range(4, far_end, 8192):
            te = min(far_end, ts + 8192)
            k_hat[:, ts:te] = quant_dequant_nvfp4_block16(k_g[0, :, ts:te], mode=k_mode)
            v_hat[:, ts:te] = quant_dequant_nvfp4_block16(v_g[0, :, ts:te], mode="s6")
        o_rot = _chunked_sdpa(q_g.view(H_kv, G, D), k_hat, v_hat).reshape(1, H_q, 1, D)
        out_q = ica._rot_inv(o_rot, use_stride).reshape(H_q, D) if use_rot else o_rot.reshape(H_q, D)
        out_map[tag] = _score_out(out_q, b_nvfp4, b_nvfp4)
        del k_hat, v_hat

    # Precompute exact BF16 anchor E and per-page raw cell LSE + exact cell outputs for Quest
    q_raw_g = (q_one.float() * scale).view(H_kv, G, D)
    k_raw_0 = k_raw[0].float()
    v_raw_0 = v_raw[0].float()
    k_ex_r = torch.cat([k_raw_0[:, :4], k_raw_0[:, far_end:L_doc]], dim=1)
    v_ex_r = torch.cat([v_raw_0[:, :4], v_raw_0[:, far_end:L_doc]], dim=1)
    s_ex_r = torch.einsum("hgd,hnd->hgn", q_raw_g, k_ex_r)
    m_ex_r = s_ex_r.amax(dim=-1, keepdim=True)
    w_ex_r = torch.exp(s_ex_r - m_ex_r)
    l_ex_r = w_ex_r.sum(dim=-1, keepdim=True)
    o_ex_r = torch.einsum("hgn,hnd->hgd", w_ex_r, v_ex_r)

    k_pages = k_raw_0[:, 4:far_end].reshape(H_kv, C, N, D)
    v_pages = v_raw_0[:, 4:far_end].reshape(H_kv, C, N, D)
    k_pmin = k_pages.amin(dim=-2).to(torch.bfloat16).float()
    k_pmax = k_pages.amax(dim=-2).to(torch.bfloat16).float()
    # Quest upper bound: sum_j max(q_j * k_min_j, q_j * k_max_j) = <q, mid> + <|q|, half>
    k_pmid = 0.5 * (k_pmin + k_pmax)
    k_phalf = 0.5 * (k_pmax - k_pmin)
    quest_score = torch.einsum("hgd,hcd->hgc", q_raw_g, k_pmid) + torch.einsum("hgd,hcd->hgc", q_raw_g.abs(), k_phalf)

    # Precompute exact BF16 page LSE and page value output (for both Quest & exact checks)
    lse_pg = torch.empty((H_kv, G, C), device=q_raw_g.device, dtype=torch.float32)
    v_pg = torch.empty((H_kv, G, C, D), device=q_raw_g.device, dtype=torch.float32)
    for cs in range(0, C, 256):
        ce = min(C, cs + 256)
        sc = torch.einsum("hgd,hcnd->hgcn", q_raw_g, k_pages[:, cs:ce])
        ls = torch.logsumexp(sc, dim=-1)
        lse_pg[:, :, cs:ce] = ls
        p = torch.exp((sc - ls.unsqueeze(-1)).clamp(min=-80.0))
        v_pg[:, :, cs:ce] = torch.einsum("hgcn,hcnd->hgcd", p, v_pages[:, cs:ce])

    # Quest metadata = 2 * D * 2 B / 32 = 16 B/tok/head at D=128; storage = 512 + 16 = 528 B/tok/head
    b_quest_meta = (4.0 * D) / N
    stor_quest = 4.0 * D + b_quest_meta
    m_neg = torch.tensor(float("-inf"), device=q_raw_g.device, dtype=torch.float32)

    for pct in (12, 25):
        k_keep = max(1, int(round(C * pct / 100.0)))
        # (a) Quest-GQA (normalize against max(m_ex_r, max_c quest_score) so sink/local heads don't steal budget!)
        q_anchor = torch.maximum(m_ex_r, quest_score.amax(dim=-1, keepdim=True))
        q_sc_norm = quest_score - q_anchor
        gqa_idx = torch.topk(q_sc_norm.amax(dim=1), k_keep, dim=-1).indices  # [H_kv, k_keep]
        mask_gqa = torch.zeros((H_kv, C), dtype=torch.bool, device=q_raw_g.device)
        mask_gqa.scatter_(1, gqa_idx, True)
        lse_m = torch.where(mask_gqa.unsqueeze(1), lse_pg, m_neg)
        mg = torch.maximum(m_ex_r, lse_m.amax(dim=-1, keepdim=True))
        fx = torch.exp((m_ex_r - mg).clamp(min=-80.0))
        wp = torch.where(mask_gqa.unsqueeze(1), torch.exp((lse_pg - mg).clamp(min=-80.0)), torch.zeros_like(lse_pg))
        out_q = ((o_ex_r * fx + torch.einsum("hgc,hgcd->hgd", wp, v_pg)) / (l_ex_r * fx + wp.sum(dim=-1, keepdim=True) + 1e-12)).reshape(H_q, D)
        b_far = b_quest_meta + (k_keep / float(C)) * (4.0 * D)
        out_map[f"Quest-GQA top{pct:2d}%"] = _score_out(out_q, b_far, stor_quest, union_frac=k_keep / float(C))

        # (b) Quest-PerHead (independent top-k% per query head g -> measure true GQA-8 union read!)
        ph_idx = torch.topk(quest_score, k_keep, dim=-1).indices             # [H_kv, G, k_keep]
        mask_ph = torch.zeros((H_kv, G, C), dtype=torch.bool, device=q_raw_g.device)
        mask_ph.scatter_(2, ph_idx, True)
        union_frac = mask_ph.any(dim=1).float().mean().item()
        lse_m = torch.where(mask_ph, lse_pg, m_neg)
        mg = torch.maximum(m_ex_r, lse_m.amax(dim=-1, keepdim=True))
        fx = torch.exp((m_ex_r - mg).clamp(min=-80.0))
        wp = torch.where(mask_ph, torch.exp((lse_pg - mg).clamp(min=-80.0)), torch.zeros_like(lse_pg))
        out_q = ((o_ex_r * fx + torch.einsum("hgc,hgcd->hgd", wp, v_pg)) / (l_ex_r * fx + wp.sum(dim=-1, keepdim=True) + 1e-12)).reshape(H_q, D)
        b_far_u = b_quest_meta + union_frac * (4.0 * D)
        out_map[f"Quest-PerHead top{pct:2d}%"] = _score_out(out_q, b_far_u, stor_quest, union_frac=union_frac)

    del lse_pg, v_pg

    # --- 3. Multipole-style Centroid Fallback (clustered 32-tok cells, BF16 exact top-k% + BF16 centroid tail) ---
    k_gauged_mp = k_raw.float() / lam_d.unsqueeze(2)
    k_cl_t, v_cl_t = ica.bisect_cells(
        k_raw.float()[:, :, 4:far_end], v_raw.float()[:, :, 4:far_end], N, S,
        lam_v=0.75, k_raw=k_gauged_mp[:, :, 4:far_end],
        phase_cluster=True, d_rot=d_rot, use_stride=False, w_d=w_d,
    )
    kc_mp = k_cl_t[0].float()
    vc_mp = v_cl_t[0].float()
    kbar_mp = kc_mp.mean(dim=-2).to(torch.bfloat16).float()
    vbar_mp = vc_mp.mean(dim=-2).to(torch.bfloat16).float()
    sc_cent_mp = torch.einsum("hgd,hcd->hgc", q_raw_g, kbar_mp)
    ell_cent_mp = math.log(N) + sc_cent_mp

    lse_mp = torch.empty((H_kv, G, C), device=q_raw_g.device, dtype=torch.float32)
    v_mp = torch.empty((H_kv, G, C, D), device=q_raw_g.device, dtype=torch.float32)
    for cs in range(0, C, 256):
        ce = min(C, cs + 256)
        sc = torch.einsum("hgd,hcnd->hgcn", q_raw_g, kc_mp[:, cs:ce])
        ls = torch.logsumexp(sc, dim=-1)
        lse_mp[:, :, cs:ce] = ls
        p = torch.exp((sc - ls.unsqueeze(-1)).clamp(min=-80.0))
        v_mp[:, :, cs:ce] = torch.einsum("hgcn,hcnd->hgcd", p, vc_mp[:, cs:ce])

    # Multipole metadata: BF16 k_bar_c (8 B/tok) + BF16 v_bar_c (8 B/tok) = 16 B/tok; storage = 512 + 16 = 528 B/tok
    b_kbar = (2.0 * D) / N
    b_vbar = (2.0 * D) / N
    stor_mp = 4.0 * D + b_kbar + b_vbar
    for pct in (10, 25):
        k_keep = max(1, int(round(C * pct / 100.0)))
        # Normalize against max(m_ex_r, max_c ell_cent_mp) so sink/local heads don't hijack GQA top-k!
        mp_anchor = torch.maximum(m_ex_r, ell_cent_mp.amax(dim=-1, keepdim=True))
        sc_norm = ell_cent_mp - mp_anchor
        # (a) Multipole-GQA
        gqa_idx = torch.topk(sc_norm.amax(dim=1), k_keep, dim=-1).indices
        mask_gqa = torch.zeros((H_kv, C), dtype=torch.bool, device=q_raw_g.device)
        mask_gqa.scatter_(1, gqa_idx, True)
        m3 = mask_gqa.unsqueeze(1)
        lse_comb = torch.where(m3, lse_mp, ell_cent_mp)
        mg = torch.maximum(m_ex_r, lse_comb.amax(dim=-1, keepdim=True))
        fx = torch.exp((m_ex_r - mg).clamp(min=-80.0))
        w_ex_c = torch.where(m3, torch.exp((lse_mp - mg).clamp(min=-80.0)), torch.zeros_like(lse_mp))
        w_ct_c = torch.where(~m3, torch.exp((ell_cent_mp - mg).clamp(min=-80.0)), torch.zeros_like(ell_cent_mp))
        num = o_ex_r * fx + torch.einsum("hgc,hgcd->hgd", w_ex_c, v_mp) + torch.einsum("hgc,hcd->hgd", w_ct_c, vbar_mp)
        den = l_ex_r * fx + (w_ex_c + w_ct_c).sum(dim=-1, keepdim=True) + 1e-12
        out_q = (num / den).reshape(H_q, D)
        f_ex = k_keep / float(C)
        b_far = b_kbar + (1.0 - f_ex) * b_vbar + f_ex * (4.0 * D)
        out_map[f"Multipole-GQA top{pct:2d}%"] = _score_out(out_q, b_far, stor_mp, union_frac=f_ex)

        # (b) Multipole-PerHead
        ph_idx = torch.topk(sc_cent_mp, k_keep, dim=-1).indices
        mask_ph = torch.zeros((H_kv, G, C), dtype=torch.bool, device=q_raw_g.device)
        mask_ph.scatter_(2, ph_idx, True)
        union_frac = mask_ph.any(dim=1).float().mean().item()
        inter_frac = mask_ph.all(dim=1).float().mean().item()
        lse_comb = torch.where(mask_ph, lse_mp, ell_cent_mp)
        mg = torch.maximum(m_ex_r, lse_comb.amax(dim=-1, keepdim=True))
        fx = torch.exp((m_ex_r - mg).clamp(min=-80.0))
        w_ex_c = torch.where(mask_ph, torch.exp((lse_mp - mg).clamp(min=-80.0)), torch.zeros_like(lse_mp))
        w_ct_c = torch.where(~mask_ph, torch.exp((ell_cent_mp - mg).clamp(min=-80.0)), torch.zeros_like(ell_cent_mp))
        num = o_ex_r * fx + torch.einsum("hgc,hgcd->hgd", w_ex_c, v_mp) + torch.einsum("hgc,hcd->hgd", w_ct_c, vbar_mp)
        den = l_ex_r * fx + (w_ex_c + w_ct_c).sum(dim=-1, keepdim=True) + 1e-12
        out_q = (num / den).reshape(H_q, D)
        # Partially-selected cells need BOTH exact BF16 (for active heads) AND v_bar (for fallback heads) -> (1 - inter_frac)
        b_far_u = b_kbar + (1.0 - inter_frac) * b_vbar + union_frac * (4.0 * D)
        out_map[f"Multipole-PH  top{pct:2d}%"] = _score_out(out_q, b_far_u, stor_mp, union_frac=union_frac)

    del kc_mp, vc_mp, lse_mp, v_mp
    return out_map


def _agg_records(recs: list[dict]) -> dict:
    rl2_all = torch.cat([r["rl2"] for r in recs])
    cos_all = torch.cat([r["cos"] for r in recs])
    out = {
        "mean_rl2": rl2_all.mean().item(),
        "max_rl2": rl2_all.max().item(),
        "min_cos": cos_all.min().item(),
        "b_far_krn": sum(r["b_far_krn"] for r in recs) / len(recs),
        "b_tot_krn": sum(r["b_tot_krn"] for r in recs) / len(recs),
    }
    if "b_far_log" in recs[0]:
        out["b_far_log"] = sum(r["b_far_log"] for r in recs) / len(recs)
    if "p_prn" in recs[0]:
        for k in ("p_prn", "p_mo", "p_t1", "p_t2"):
            out[k] = 100.0 * sum(r[k] for r in recs) / len(recs)
    if "stor_b" in recs[0]:
        out["stor_b"] = recs[0]["stor_b"]
    if "gqa_union_frac" in recs[0]:
        out["gqa_union_pct"] = 100.0 * sum(r["gqa_union_frac"] for r in recs) / len(recs)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kv-dir", default=default_kv_dir())
    ap.add_argument("--max-length", type=int, default=262144, help="Maximum context length to evaluate (e.g. 131072 or 32768)")
    ap.add_argument("--ablation-lengths", default="", help="Optional comma-separated lengths for Part B/C ablations & baselines")
    ap.add_argument("--batch-size", type=int, default=8, help="Number of stratified streams per length (default: 8)")
    ap.add_argument("--json-out", default="auto")
    args = ap.parse_args()

    lengths = [L for L in LENGTHS if L <= args.max_length]
    assert lengths, f"No lengths <= {args.max_length}"
    max_L = lengths[-1]
    if args.ablation_lengths:
        ablation_lengths = [int(x) for x in args.ablation_lengths.split(",")]
    else:
        ablation_lengths = [65536, max_L] if max_L >= 131072 else [max_L]

    t0 = time.time()
    dev = torch.device("cuda:0")
    snap0 = torch.load(os.path.join(args.kv_dir, f"indep_kv_{lengths[0]}.pt"), map_location="cpu", weights_only=False)
    model_name = snap0["model"]
    save_layers = list(snap0["save_layers"])
    H_q = int(snap0["H_q"])
    H_kv = int(snap0["H_kv"])
    D = int(snap0["D"])
    del snap0

    json_path = _default_json_path(model_name, "stage4_ablations_occupancy") if args.json_out == "auto" else args.json_out
    cfg = ica.CascadeConfig()
    cfg.set_preset("balanced")

    class _Stub:
        pass

    per_layer_key = "part_a_per_layer_256k_bal" if max_L == 262144 else f"part_a_per_layer_{max_L//1024}k_bal"
    json_out = {
        "model": model_name, "save_layers": save_layers, "batch_size": args.batch_size,
        "H_q": H_q, "H_kv": H_kv, "D": D, "max_length": max_L,
        "part_a_occupancy": [], per_layer_key: [],
        "part_b_ablations": {}, "part_c_baselines": {},
    }

    print(f"=== PART A: Tier Occupancy & Effective Read Traffic ({model_name}, B={args.batch_size}, 6 layers) ===", flush=True)
    print(f"{'Len':>5s} {'Preset':<8s} | {'%Prn':>5s} {'%Mo':>5s} {'%T1':>5s} {'%T2':>5s} | {'FarLog':>6s} {'FarKrn':>6s} {'TotKrn':>6s} | {'mnRL2':>6s} {'mxRL2':>6s} {'minCos':>6s}", flush=True)
    print("-" * 92, flush=True)

    for L in lengths:
        snap = torch.load(os.path.join(args.kv_dir, f"indep_kv_{L}.pt"), map_location="cpu", weights_only=False)
        pairs = assemble_stream_indices(snap, args.batch_size)
        eps_vals = [e for _, e in PRESETS]
        occ_by_eps = {e: [] for e in eps_vals}
        per_layer_max = {li: [] for li in save_layers}

        do_ablation = (L in ablation_lengths)
        abl_specs = [
            ("Full IsoCast (bal)",          dict()),
            ("w/o Dual-Gauge (lam=1)",      dict(use_dual_gauge=False)),
            ("w/o Clustering (contig 32)",  dict(use_clustering=False)),
            ("w/o Joint V (K-only lam_v=0)",dict(lam_v=0.0)),
            ("w/o Phase Weights (w_d=1)",   dict(uniform_phase_weights=True)),
            ("w/o Esscher (0.5*sig^2=0)",   dict(use_esscher=False)),
            ("w/o W_O GQA Weights (om=1)",  dict(use_wo_weights=False)),
            ("w/o Monopole (3-tier)",       dict(disable_monopole=True)),
            ("w/o Prune (Mo/T1/T2)",        dict(disable_prune=True)),
        ]
        abl_recs = {name: [] for name, _ in abl_specs} if do_ablation else None
        base_recs = {} if do_ablation else None

        for li in save_layers:
            lmeta = snap["layer_meta"][li]
            d_rot = int(lmeta["d_rot"])
            inv_freq = lmeta["inv_freq"]
            scale = float(lmeta["scaling"])
            use_stride = ica.should_use_stride(D, d_rot, cfg)
            stub = _Stub()
            if inv_freq is not None:
                stub._ic_inv_freq = inv_freq.to(dev).float().contiguous()
            w_d = ica.compute_phase_weights(stub, D, d_rot, cfg, dev)

            for d_i, q_i in pairs:
                ld = snap["streams"][d_i]["layers"][li]
                L_doc = int(ld["kv_lens"][q_i])
                k_raw = ld["k"][:, :, :L_doc, :].to(dev)
                v_raw = ld["v"][:, :, :L_doc, :].to(dev)
                q_one = ld["q_list"][q_i : q_i + 1].to(dev)
                o_ref = ld["out_sdpa_list"][q_i].squeeze(0).to(dev)
                lam_d = ld["lam_v3"].to(dev).float()
                om = ld["omega_rms"].to(dev).float()

                # Part A (all 3 presets in one pack!)
                res_a = eval_isocast_stream(k_raw, v_raw, q_one, o_ref, lam_d, om, w_d, scale, d_rot, use_stride, eps_vals)
                for e in eps_vals:
                    occ_by_eps[e].append(res_a[e])
                if L == max_L:
                    per_layer_max[li].append(res_a[0.10])

                if do_ablation:
                    abl_recs["Full IsoCast (bal)"].append(res_a[0.10])
                    for name, kw in abl_specs[1:]:
                        r_ab = eval_isocast_stream(k_raw, v_raw, q_one, o_ref, lam_d, om, w_d, scale, d_rot, use_stride, [0.10], **kw)[0.10]
                        abl_recs[name].append(r_ab)
                    res_b = eval_extra_baselines_stream(k_raw, v_raw, q_one, o_ref, lam_d, w_d, scale, d_rot, use_stride)
                    for bname, brec in res_b.items():
                        base_recs.setdefault(bname, []).append(brec)

                del k_raw, v_raw, q_one, o_ref

        for pname, e in PRESETS:
            agg = _agg_records(occ_by_eps[e])
            json_out["part_a_occupancy"].append({"L": L, "preset": pname, "eps": e, **agg})
            print(
                f"{L//1024:4d}K {pname:<8s} | {agg['p_prn']:5.1f} {agg['p_mo']:5.1f} {agg['p_t1']:5.1f} {agg['p_t2']:5.1f} | "
                f"{agg['b_far_log']:6.1f} {agg['b_far_krn']:6.1f} {agg['b_tot_krn']:6.1f} | "
                f"{agg['mean_rl2']:6.4f} {agg['max_rl2']:6.4f} {agg['min_cos']:6.4f}",
                flush=True,
            )

        if L == max_L:
            for li in save_layers:
                agg_l = _agg_records(per_layer_max[li])
                json_out[per_layer_key].append({"layer": li, **agg_l})

        if do_ablation:
            lkey = f"{L//1024}K"
            json_out["part_b_ablations"][lkey] = []
            json_out["part_c_baselines"][lkey] = []
            for name, _ in abl_specs:
                agg = _agg_records(abl_recs[name])
                json_out["part_b_ablations"][lkey].append({"name": name, **agg})
            for bname, recs in base_recs.items():
                agg = _agg_records(recs)
                json_out["part_c_baselines"][lkey].append({"name": bname, **agg})

        del snap
        gc.collect(); torch.cuda.empty_cache()

    print(f"\n=== Per-Layer Occupancy at {max_L//1024}K (IsoCast balanced, eps=0.10) ===", flush=True)
    for rec in json_out[per_layer_key]:
        print(
            f"  L{rec['layer']:02d} | Prn={rec['p_prn']:5.1f}% Mo={rec['p_mo']:5.1f}% T1={rec['p_t1']:5.1f}% T2={rec['p_t2']:4.1f}% | "
            f"FarKrn={rec['b_far_krn']:5.1f} B/tok | mnRL2={rec['mean_rl2']:.4f} mxRL2={rec['max_rl2']:.4f}",
            flush=True,
        )

    for lkey in [f"{L//1024}K" for L in ablation_lengths]:
        print(f"\n=== PART B: Component Ablation at {lkey} (B={args.batch_size}, eps=0.10) ===", flush=True)
        print(f"{'Ablation':<30s} | {'%Prn':>5s} {'%Mo':>5s} {'%T1':>5s} {'%T2':>5s} | {'FarKrn':>6s} {'TotKrn':>6s} | {'mnRL2':>6s} {'mxRL2':>6s} {'minCos':>6s}", flush=True)
        print("-" * 102, flush=True)
        for rec in json_out["part_b_ablations"][lkey]:
            print(
                f"{rec['name']:<30s} | {rec['p_prn']:5.1f} {rec['p_mo']:5.1f} {rec['p_t1']:5.1f} {rec['p_t2']:5.1f} | "
                f"{rec['b_far_krn']:6.1f} {rec['b_tot_krn']:6.1f} | "
                f"{rec['mean_rl2']:6.4f} {rec['max_rl2']:6.4f} {rec['min_cos']:6.4f}",
                flush=True,
            )

        print(f"\n=== PART C: Rotated MW-NVFP4* & Sparse Baselines at {lkey} (B={args.batch_size}) ===", flush=True)
        print(f"{'Baseline':<26s} | {'StorB':>5s} {'FarKrn':>6s} {'TotKrn':>6s} {'GQA-U%':>6s} | {'mnRL2':>6s} {'mxRL2':>6s} {'minCos':>6s}", flush=True)
        print("-" * 82, flush=True)
        for rec in json_out["part_c_baselines"][lkey]:
            u_s = f"{rec['gqa_union_pct']:5.1f}%" if "gqa_union_pct" in rec else "   -  "
            print(
                f"{rec['name']:<26s} | {rec['stor_b']:5.1f} {rec['b_far_krn']:6.1f} {rec['b_tot_krn']:6.1f} {u_s:>6s} | "
                f"{rec['mean_rl2']:6.4f} {rec['max_rl2']:6.4f} {rec['min_cos']:6.4f}",
                flush=True,
            )

    if json_path:
        os.makedirs(os.path.dirname(json_path) or ".", exist_ok=True)
        with open(json_path, "w") as f:
            json.dump(json_out, f, indent=2)
        print(f"\nSaved JSON results to {json_path}", flush=True)
    print(f"Stage 4 complete in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
