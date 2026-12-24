"""
Phase 2: On-the-Fly GPU-Tiled FP64 Log-Domain Softmax Mass & Lost-Token Diagnostics
for both IsoIndex (QSA) and IsoCast (Dense/GQA Four-Tier Cascade).

Ground Rule 4 Guarantees:
  - NEVER materializes full [H_q, T_k] attention weight tensors on host or GPU.
  - Computes all reference log-normalizers (LSE) and one-sided missed-set probability
    sums in float64 log-domain accumulators via tiled streaming over keys so tail
    masses down to 1e-9 (and far below) never underflow.
  - Emits only compact per-layer, per-head scalar summaries.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import torch
import torch.nn.functional as F

import isometric_cascade_attn as ica


# =============================================================================
# 1. Exact Tiled FP64 Log-Domain Softmax Reference Engine (Zero [H_q, T_k] Alloc)
# =============================================================================

@dataclass
class TiledSoftmaxRef:
    """Compact per-layer exact FP64 softmax reference (O(H_q * D) memory, never O(H_q * T_k))."""
    lse_global: torch.Tensor       # [H_q] float64
    lse_far: torch.Tensor          # [H_q] float64 (NaN/-inf if far_end <= far_start)
    o_ref: torch.Tensor            # [H_q, D] float64
    top64_idx: torch.Tensor        # [H_q, K] int64 (K = min(64, T_k))
    top64_logits: torch.Tensor     # [H_q, K] float64
    sink_mass_share: torch.Tensor  # [H_q] float64
    far_mass_share: torch.Tensor   # [H_q] float64
    T_k: int
    far_start: int
    far_end: int


def _logaddexp_pair(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.logaddexp(a, b)


@torch.no_grad()
def compute_tiled_softmax_ref_fp64(
    q: torch.Tensor,        # [H_q, D]
    k: torch.Tensor,        # [H_kv, T_k, D]
    v: torch.Tensor,        # [H_kv, T_k, D]
    scale: float,
    far_start: int = 4,
    far_end: int | None = None,
    tile_k: int = 4096,
    topk: int = 64,
) -> TiledSoftmaxRef:
    """
    Exact two-pass tiled FP64 log-domain softmax over [0, T_k).
    Matches naive dense float64 softmax within < 1e-12 while keeping peak scratch O(H_q * tile_k).
    """
    assert q.ndim == 2 and k.ndim == 3 and v.ndim == 3
    H_q, D = q.shape
    H_kv, T_k, Dk = k.shape
    assert Dk == D and v.shape == (H_kv, T_k, D) and H_q % H_kv == 0
    G = H_q // H_kv
    dev = q.device
    if far_end is None:
        far_end = T_k
    far_start = max(0, min(far_start, T_k))
    far_end = max(far_start, min(far_end, T_k))
    K_top = min(topk, T_k)

    q_g = (q.to(torch.float64) * float(scale)).view(H_kv, G, D)

    # Pass 1: exact streaming FP64 LSE (global & far-only) + streaming exact Top-K indices
    lse_global = torch.full((H_kv, G), -float("inf"), device=dev, dtype=torch.float64)
    lse_far = torch.full((H_kv, G), -float("inf"), device=dev, dtype=torch.float64)
    lse_sink = torch.full((H_kv, G), -float("inf"), device=dev, dtype=torch.float64)
    top_vals: torch.Tensor | None = None
    top_idx: torch.Tensor | None = None

    for ts in range(0, T_k, tile_k):
        te = min(T_k, ts + tile_k)
        k_t = k[:, ts:te, :].to(torch.float64)  # [H_kv, nt, D]
        s_t = torch.einsum("hgd,hnd->hgn", q_g, k_t)  # [H_kv, G, nt]

        # Global LSE update
        lse_tile = torch.logsumexp(s_t, dim=-1)
        lse_global = _logaddexp_pair(lse_global, lse_tile)

        # Sink [0, min(4, T_k)) LSE update
        s_lo, s_hi = max(ts, 0), min(te, min(far_start, T_k))
        if s_hi > s_lo:
            lse_s = torch.logsumexp(s_t[:, :, s_lo - ts : s_hi - ts], dim=-1)
            lse_sink = _logaddexp_pair(lse_sink, lse_s)

        # Far [far_start, far_end) LSE update
        f_lo, f_hi = max(ts, far_start), min(te, far_end)
        if f_hi > f_lo:
            lse_f = torch.logsumexp(s_t[:, :, f_lo - ts : f_hi - ts], dim=-1)
            lse_far = _logaddexp_pair(lse_far, lse_f)

        # Streaming Top-K merge
        s_flat = s_t.reshape(H_q, te - ts)
        k_cur = min(K_top, te - ts)
        tv, ti = torch.topk(s_flat, k=k_cur, dim=-1, largest=True, sorted=False)
        ti = ti + ts
        if top_vals is None:
            top_vals, top_idx = tv, ti
        else:
            cat_v = torch.cat([top_vals, tv], dim=-1)
            cat_i = torch.cat([top_idx, ti], dim=-1)
            keep_k = min(K_top, cat_v.shape[-1])
            new_v, pos = torch.topk(cat_v, k=keep_k, dim=-1, largest=True, sorted=False)
            top_vals = new_v
            top_idx = torch.gather(cat_i, -1, pos)

    assert top_vals is not None and top_idx is not None
    # Final sort of top-K descending
    order = torch.argsort(top_vals, dim=-1, descending=True)
    top_vals = torch.gather(top_vals, -1, order)
    top_idx = torch.gather(top_idx, -1, order)

    # Pass 2: exact FP64 reference attention output o_ref
    o_ref = torch.zeros((H_kv, G, D), device=dev, dtype=torch.float64)
    for ts in range(0, T_k, tile_k):
        te = min(T_k, ts + tile_k)
        k_t = k[:, ts:te, :].to(torch.float64)
        v_t = v[:, ts:te, :].to(torch.float64)
        s_t = torch.einsum("hgd,hnd->hgn", q_g, k_t)
        w_t = torch.exp(s_t - lse_global.unsqueeze(-1))
        o_ref = o_ref + torch.einsum("hgn,hnd->hgd", w_t, v_t)

    lse_g_1d = lse_global.reshape(H_q)
    lse_f_1d = lse_far.reshape(H_q)
    lse_s_1d = lse_sink.reshape(H_q)
    sink_share = torch.where(torch.isfinite(lse_s_1d), torch.exp(lse_s_1d - lse_g_1d), torch.zeros_like(lse_g_1d))
    far_share = torch.where(torch.isfinite(lse_f_1d), torch.exp(lse_f_1d - lse_g_1d), torch.zeros_like(lse_g_1d))

    return TiledSoftmaxRef(
        lse_global=lse_g_1d,
        lse_far=lse_f_1d,
        o_ref=o_ref.reshape(H_q, D),
        top64_idx=top_idx,
        top64_logits=top_vals,
        sink_mass_share=sink_share,
        far_mass_share=far_share,
        T_k=T_k,
        far_start=far_start,
        far_end=far_end,
    )


@torch.no_grad()
def compute_subset_softmax_mass_fp64(
    q: torch.Tensor,          # [H_q, D]
    k: torch.Tensor,          # [H_kv, T_k, D]
    scale: float,
    lse_ref: torch.Tensor,    # [H_q] float64
    token_indices: Sequence[int] | torch.Tensor,
    tile_k: int = 4096,
) -> torch.Tensor:
    """
    Exact FP64 one-sided probability mass sum:
        sum_{i in token_indices} exp(s_{h,i} - lse_ref[h])
    Computed directly in log-domain (logsumexp of subset logits minus lse_ref) so
    tiny masses down to 1e-300 never underflow! Returns [H_q] float64 in [0, 1].
    """
    H_q, D = q.shape
    H_kv = k.shape[0]
    G = H_q // H_kv
    dev = q.device
    if isinstance(token_indices, torch.Tensor):
        idx_t = token_indices.to(device=dev, dtype=torch.long).reshape(-1)
    else:
        if len(token_indices) == 0:
            return torch.zeros((H_q,), device=dev, dtype=torch.float64)
        idx_t = torch.tensor(list(token_indices), device=dev, dtype=torch.long)
    if idx_t.numel() == 0:
        return torch.zeros((H_q,), device=dev, dtype=torch.float64)

    q_g = (q.to(torch.float64) * float(scale)).view(H_kv, G, D)
    lse_sub = torch.full((H_kv, G), -float("inf"), device=dev, dtype=torch.float64)
    n_idx = idx_t.numel()
    for ts in range(0, n_idx, tile_k):
        te = min(n_idx, ts + tile_k)
        sub_i = idx_t[ts:te]
        k_t = k[:, sub_i, :].to(torch.float64)
        s_t = torch.einsum("hgd,hnd->hgn", q_g, k_t)
        lse_sub = _logaddexp_pair(lse_sub, torch.logsumexp(s_t, dim=-1))

    lse_sub_1d = lse_sub.reshape(H_q)
    valid = torch.isfinite(lse_sub_1d) & torch.isfinite(lse_ref)
    mass = torch.where(valid, torch.exp((lse_sub_1d - lse_ref).clamp(max=0.0)), torch.zeros_like(lse_ref))
    return mass.clamp(min=0.0, max=1.0)


# =============================================================================
# 2. IsoIndex Per-Layer Lost-Token & Softmax Mass Diagnostics (Phase 2A)
# =============================================================================

def expand_qsa_groups_to_tokens(groups: Sequence[int], T_k: int, group_size: int = 4) -> list[int]:
    """Expand closed r=4 group IDs plus trailing raw-ring tokens [G_closed*4 .. T_k) to sorted unique token IDs."""
    G_closed = T_k // group_size
    toks: list[int] = []
    seen = set()
    for g in groups:
        gi = int(g)
        if 0 <= gi < G_closed and gi not in seen:
            seen.add(gi)
            base = gi * group_size
            toks.extend((base, base + 1, base + 2, base + 3))
    for t in range(G_closed * group_size, T_k):
        toks.append(t)
    toks.sort()
    return toks


@torch.no_grad()
def compute_isoindex_layer_metrics(
    q_main: torch.Tensor,                       # [16, 256] BF16/FP32
    k_main: torch.Tensor,                       # [2, T_k, 256] BF16/FP32
    v_main: torch.Tensor,                       # [2, T_k, 256] BF16/FP32
    exact_groups_ranked: Sequence[int],         # length <= 512, ordered DESCENDING by exact BF16 Stage-1 score!
    method_groups: Sequence[int],               # length <= 512
    T_k: int,
    scale: float,
    *,
    pass1_survived_groups: set[int] | None = None,
    gt_target_token_ids: Sequence[int] = (),
    group_size: int = 4,
    o_method_nvfp4: torch.Tensor | None = None,  # Optional [16, 256] Stage-2 output under NVFP4 main KV
    dense_ref: TiledSoftmaxRef | None = None,    # Optional full-context O(L) dense softmax ref (32-step subsample)
    compute_dense_oracle: bool = False,          # If True and dense_ref is None, computes tiled FP64 dense ref now
    cal_telemetry: dict[str, float] | None = None,
    tile_k: int = 4096,
) -> dict[str, Any]:
    """
    Compute complete Phase 2A per-layer diagnostics for IsoIndex (or any Stage-1 QSA indexer):
      - Tokens lost total, Pass-1 false prunes (U_g < tau_L), Pass-2 boundary displacements
      - heavy_hitter_lost@64, gt_target_tokens_lost, recall stratified by BF16 rank [1..64], [65..256], [257..512]
      - One-sided missed-set softmax mass lost (Global mean & max_h, Far-Only [4, T_k-128) mean & max_h)
      - Optional Dense O(L) Oracle comparison (native QSA omitted mass vs incremental indexer lost mass)
      - Value-weighted mass lost (mean & max_h) and exact Stage-2 output RL2 (BF16 & NVFP4)
      - Calibration telemetry (e2_ratio, z_std on prefix vs body)
    """
    dev = q_main.device
    H_q, D = q_main.shape
    H_kv = k_main.shape[0]
    G = H_q // H_kv
    far_start = 4
    far_end = max(far_start, T_k - 128)

    exact_list = [int(g) for g in exact_groups_ranked if int(g) >= 0]
    method_list = [int(g) for g in method_groups if int(g) >= 0]
    exact_g_set = set(exact_list)
    method_g_set = set(method_list)

    ref_tokens = expand_qsa_groups_to_tokens(exact_list, T_k, group_size=group_size)
    meth_tokens = expand_qsa_groups_to_tokens(method_list, T_k, group_size=group_size)
    ref_t_set = set(ref_tokens)
    meth_t_set = set(meth_tokens)
    missed_tokens = sorted(ref_t_set - meth_t_set)
    missed_t_set = set(missed_tokens)

    # 1. Tokens lost & Pass-1 vs Pass-2 stage breakdown
    tokens_lost_total = len(missed_tokens)
    if pass1_survived_groups is None:
        tokens_lost_pass1 = 0
        tokens_lost_pass2 = tokens_lost_total
    else:
        tokens_lost_pass1 = sum(1 for t in missed_tokens if (t // group_size) not in pass1_survived_groups)
        tokens_lost_pass2 = tokens_lost_total - tokens_lost_pass1

    # Ground-truth target token misses
    gt_set = {int(t) for t in gt_target_token_ids}
    gt_in_ref = gt_set & ref_t_set
    gt_lost = gt_in_ref & missed_t_set

    # Rank-stratified Stage-1 group recall ([1..64], [65..256], [257..512]) + 16-bin curve
    def _bucket_recall(lo: int, hi: int) -> float:
        sub = exact_list[lo:hi]
        if not sub:
            return 1.0
        return sum(1 for g in sub if g in method_g_set) / float(len(sub))

    recall_1_64 = _bucket_recall(0, 64)
    recall_65_256 = _bucket_recall(64, 256)
    recall_257_512 = _bucket_recall(256, 512)
    recall_all = _bucket_recall(0, len(exact_list))

    # 16 fine rank buckets of 32 groups each (for Figure 4)
    rank_bins_miss: list[float] = []
    for b0 in range(0, 512, 32):
        sub = exact_list[b0 : b0 + 32]
        if not sub:
            rank_bins_miss.append(0.0)
        else:
            rank_bins_miss.append(sum(1 for g in sub if g not in method_g_set) / float(len(sub)))

    # 2. Exact FP64 Stage-2 logits & weights over I_star (at most 2,051 tokens -> ~260 KB!)
    ref_idx_t = torch.tensor(ref_tokens, device=dev, dtype=torch.long)
    meth_idx_t = torch.tensor(meth_tokens, device=dev, dtype=torch.long)
    q_g = (q_main.to(torch.float64) * float(scale)).view(H_kv, G, D)

    k_ref = k_main[:, ref_idx_t, :].to(torch.float64)  # [2, M_ref, 256]
    v_ref = v_main[:, ref_idx_t, :].to(torch.float64)
    s_ref = torch.einsum("hgd,hnd->hgn", q_g, k_ref)   # [2, 8, M_ref]
    lse_ref = torch.logsumexp(s_ref, dim=-1)           # [2, 8]
    p_ref = torch.exp(s_ref - lse_ref.unsqueeze(-1))   # [2, 8, M_ref]
    o_ref = torch.einsum("hgn,hnd->hgd", p_ref, v_ref).reshape(H_q, D)  # [16, 256] f64

    # Heavy-hitter lost@64: max_h |Top-64(p_star_{l,h}) \ I_hat_l|
    p_ref_flat = p_ref.reshape(H_q, len(ref_tokens))
    k_hh = min(64, len(ref_tokens))
    hh_local = torch.topk(s_ref.reshape(H_q, len(ref_tokens)), k=k_hh, dim=-1).indices  # [H_q, k_hh]
    hh_global = ref_idx_t[hh_local].cpu().tolist()
    hh_lost_per_h = [sum(1 for t in row if t not in meth_t_set) for row in hh_global]
    heavy_hitter_lost_at_64 = int(max(hh_lost_per_h)) if hh_lost_per_h else 0
    heavy_hitter_lost_mean_h = float(sum(hh_lost_per_h) / max(1, len(hh_lost_per_h)))

    # Cumulative Stage-2 softmax mass across exact Stage-1 ranks 1..512 (16 bins of 32 groups, for Figure 4)
    tok_to_ref_pos = {t: idx for idx, t in enumerate(ref_tokens)}
    p_mean_h = p_ref_flat.mean(dim=0)  # [M_ref]
    rank_bins_mass: list[float] = []
    for b0 in range(0, 512, 32):
        sub = exact_list[b0 : b0 + 32]
        pos_list = []
        for g in sub:
            base = g * group_size
            for r in range(group_size):
                rp = tok_to_ref_pos.get(base + r)
                if rp is not None:
                    pos_list.append(rp)
        if pos_list:
            rank_bins_mass.append(float(p_mean_h[pos_list].sum().item()))
        else:
            rank_bins_mass.append(0.0)

    # One-sided missed-set probability mass (Global & Far-Only [4, T_k - 128)) in FP64 log-domain!
    ref_is_missed = torch.tensor([t in missed_t_set for t in ref_tokens], device=dev, dtype=torch.bool)
    ref_is_far = torch.tensor([(far_start <= t < far_end) for t in ref_tokens], device=dev, dtype=torch.bool)

    if ref_is_missed.any():
        s_missed_g = s_ref.masked_fill(~ref_is_missed.view(1, 1, -1), -float("inf"))
        lse_missed_g = torch.logsumexp(s_missed_g, dim=-1)
        m_lost_global = torch.exp((lse_missed_g - lse_ref).clamp(max=0.0)).reshape(H_q).clamp(0.0, 1.0)
    else:
        m_lost_global = torch.zeros((H_q,), device=dev, dtype=torch.float64)

    if ref_is_far.any():
        s_far_all = s_ref.masked_fill(~ref_is_far.view(1, 1, -1), -float("inf"))
        lse_far_ref = torch.logsumexp(s_far_all, dim=-1)
        far_and_missed = ref_is_far & ref_is_missed
        if far_and_missed.any():
            s_far_missed = s_ref.masked_fill(~far_and_missed.view(1, 1, -1), -float("inf"))
            lse_far_missed = torch.logsumexp(s_far_missed, dim=-1)
            m_lost_far = torch.exp((lse_far_missed - lse_far_ref).clamp(max=0.0)).reshape(H_q).clamp(0.0, 1.0)
        else:
            m_lost_far = torch.zeros((H_q,), device=dev, dtype=torch.float64)
    else:
        m_lost_far = torch.zeros((H_q,), device=dev, dtype=torch.float64)

    # 3. Value-weighted mass lost: sum_{i in missed} p_star_{l,h,i} * ||v_i - o_star_{l,h}||_2 / ||o_star_{l,h}||_2
    o_ref_norm = o_ref.norm(dim=-1).clamp(min=1e-12)  # [H_q]
    if ref_is_missed.any():
        m_idx_local = torch.nonzero(ref_is_missed, as_tuple=False).squeeze(-1)  # [M_miss]
        p_miss = p_ref[:, :, m_idx_local]  # [H_kv, G, M_miss]
        v_miss = v_ref[:, m_idx_local, :]  # [H_kv, M_miss, D]
        o_ref_g = o_ref.view(H_kv, G, 1, D)
        v_diff_norm = (v_miss.unsqueeze(1) - o_ref_g).norm(dim=-1)  # [H_kv, G, M_miss]
        vw_mass = (p_miss * v_diff_norm).sum(dim=-1).reshape(H_q) / o_ref_norm
    else:
        vw_mass = torch.zeros((H_q,), device=dev, dtype=torch.float64)

    # Exact Stage-2 output under method's selected tokens with BF16 main KV
    if tokens_lost_total == 0 and ref_t_set == meth_t_set:
        o_meth_bf16 = o_ref
    else:
        k_meth = k_main[:, meth_idx_t, :].to(torch.float64)
        v_meth = v_main[:, meth_idx_t, :].to(torch.float64)
        s_meth = torch.einsum("hgd,hnd->hgn", q_g, k_meth)
        p_meth = torch.softmax(s_meth, dim=-1)
        o_meth_bf16 = torch.einsum("hgn,hnd->hgd", p_meth, v_meth).reshape(H_q, D)
    rl2_bf16 = (o_meth_bf16 - o_ref).norm(dim=-1) / o_ref_norm

    if o_method_nvfp4 is not None:
        rl2_nvfp4 = (o_method_nvfp4.to(torch.float64) - o_ref).norm(dim=-1) / o_ref_norm
        rl2_nvfp4_mean = float(rl2_nvfp4.mean().item())
        rl2_nvfp4_max = float(rl2_nvfp4.max().item())
    else:
        rl2_nvfp4_mean = None
        rl2_nvfp4_max = None

    # 4. Optional Dense O(L) Oracle comparison (tiled GPU FP64, zero [H_q, T_k] materialization!)
    dense_metrics: dict[str, float | None] = {
        "dense_oracle_qsa_omitted_global_mean": None,
        "dense_oracle_qsa_omitted_global_max_h": None,
        "dense_oracle_qsa_omitted_far_mean": None,
        "dense_oracle_qsa_omitted_far_max_h": None,
        "dense_oracle_iso_incremental_global_mean": None,
        "dense_oracle_iso_incremental_global_max_h": None,
        "dense_oracle_iso_incremental_far_mean": None,
        "dense_oracle_iso_incremental_far_max_h": None,
    }
    if dense_ref is None and compute_dense_oracle:
        dense_ref = compute_tiled_softmax_ref_fp64(
            q_main, k_main, v_main, scale=scale, far_start=far_start, far_end=far_end, tile_k=tile_k
        )
    if dense_ref is not None:
        # Native QSA kept mass vs dense oracle -> omitted = 1 - kept_mass
        ref_kept_global = compute_subset_softmax_mass_fp64(
            q_main, k_main, scale, dense_ref.lse_global, ref_idx_t, tile_k=tile_k
        )
        qsa_omit_global = (1.0 - ref_kept_global).clamp(0.0, 1.0)
        ref_far_idx = [t for t in ref_tokens if far_start <= t < far_end]
        ref_kept_far = compute_subset_softmax_mass_fp64(
            q_main, k_main, scale, dense_ref.lse_far, ref_far_idx, tile_k=tile_k
        )
        qsa_omit_far = (1.0 - ref_kept_far).clamp(0.0, 1.0)

        # Incremental dense mass lost by indexer (I_star \ I_hat weighted by dense softmax!)
        iso_inc_global = compute_subset_softmax_mass_fp64(
            q_main, k_main, scale, dense_ref.lse_global, missed_tokens, tile_k=tile_k
        )
        missed_far = [t for t in missed_tokens if far_start <= t < far_end]
        iso_inc_far = compute_subset_softmax_mass_fp64(
            q_main, k_main, scale, dense_ref.lse_far, missed_far, tile_k=tile_k
        )
        dense_metrics = {
            "dense_oracle_qsa_omitted_global_mean": float(qsa_omit_global.mean().item()),
            "dense_oracle_qsa_omitted_global_max_h": float(qsa_omit_global.max().item()),
            "dense_oracle_qsa_omitted_far_mean": float(qsa_omit_far.mean().item()),
            "dense_oracle_qsa_omitted_far_max_h": float(qsa_omit_far.max().item()),
            "dense_oracle_iso_incremental_global_mean": float(iso_inc_global.mean().item()),
            "dense_oracle_iso_incremental_global_max_h": float(iso_inc_global.max().item()),
            "dense_oracle_iso_incremental_far_mean": float(iso_inc_far.mean().item()),
            "dense_oracle_iso_incremental_far_max_h": float(iso_inc_far.max().item()),
        }

    out = {
        "tokens_lost_total": int(tokens_lost_total),
        "tokens_lost_pass1_pruned": int(tokens_lost_pass1),
        "tokens_lost_pass2_boundary": int(tokens_lost_pass2),
        "heavy_hitter_lost_at_64": int(heavy_hitter_lost_at_64),
        "heavy_hitter_lost_mean_h": float(heavy_hitter_lost_mean_h),
        "gt_target_tokens_total": int(len(gt_set)),
        "gt_target_tokens_in_ref": int(len(gt_in_ref)),
        "gt_target_tokens_lost": int(len(gt_lost)),
        "recall_all": float(recall_all),
        "recall_rank_1_64": float(recall_1_64),
        "recall_rank_65_256": float(recall_65_256),
        "recall_rank_257_512": float(recall_257_512),
        "mass_lost_global_mean": float(m_lost_global.mean().item()),
        "mass_lost_global_max_h": float(m_lost_global.max().item()),
        "mass_lost_far_mean": float(m_lost_far.mean().item()),
        "mass_lost_far_max_h": float(m_lost_far.max().item()),
        "value_weighted_mass_lost_mean": float(vw_mass.mean().item()),
        "value_weighted_mass_lost_max_h": float(vw_mass.max().item()),
        "stage2_rl2_bf16_mean": float(rl2_bf16.mean().item()),
        "stage2_rl2_bf16_max_h": float(rl2_bf16.max().item()),
        "stage2_rl2_nvfp4_mean": rl2_nvfp4_mean,
        "stage2_rl2_nvfp4_max_h": rl2_nvfp4_max,
        "rank_bins_miss_rate_16": rank_bins_miss,
        "rank_bins_stage2_mass_16": rank_bins_mass,
        **dense_metrics,
    }
    if cal_telemetry:
        out.update(cal_telemetry)
    return out


@torch.no_grad()
def compute_isoindex_calibration_telemetry(
    k_tilde: torch.Tensor,         # [G_tot, 128] float32 (transformed keys)
    k_2b: torch.Tensor,            # [G_tot, 128] float32 (2-bit reconstructed keys)
    s2: torch.Tensor,              # [G_tot] float32 (per-group RMS scale)
    exact_scores: torch.Tensor,    # [Q, G_tot] float32 (exact QSA scores)
    mu_S: torch.Tensor,            # [Q, G_tot] float32 (Pass-1 Bachelier mean)
    sigma_S: torch.Tensor,         # [Q, G_tot] float32 (Pass-1 Bachelier-Stein std)
    shift_token_pos: int = 8192,
    group_size: int = 4,
    n_pos_bins: int = 16,
) -> dict[str, Any]:
    """
    Compute IsoIndex calibration telemetry on prefix (0..shift_pos) vs body (shift_pos..L):
      - e2_ratio = RMS(r_g) / (0.3428 * s2)
      - z_std    = SD((S - mu_S) / sigma_S)
    Plus position-binned traces for Figure 4 (Chimera domain-shift trace).
    """
    G_tot = int(k_tilde.shape[0])
    shift_g = max(1, min(G_tot, shift_token_pos // group_size))
    e2_const = 0.3428

    res_rms = (k_tilde.float() - k_2b.float()).pow(2).mean(dim=-1).sqrt()
    e2_rat_g = res_rms / (e2_const * s2.float().clamp(min=1e-8))

    e2_prefix = float(e2_rat_g[:shift_g].mean().item())
    e2_body = float(e2_rat_g[shift_g:].mean().item()) if shift_g < G_tot else e2_prefix

    def _z_std_slice(g0: int, g1: int) -> float:
        if g1 <= g0:
            return float("nan")
        sig = sigma_S[:, g0:g1].float()
        active = sig > 1e-4
        if active.sum().item() < 2:
            return float("nan")
        z = (exact_scores[:, g0:g1].float()[active] - mu_S[:, g0:g1].float()[active]) / sig[active]
        return float(z.std(unbiased=True).item())

    z_prefix = _z_std_slice(0, shift_g)
    z_body = _z_std_slice(shift_g, G_tot) if shift_g < G_tot else z_prefix

    # Position-binned trace across [0..G_tot) for Figure 4
    bin_e2: list[float] = []
    bin_z: list[float] = []
    bin_edges = [int(round(i * G_tot / n_pos_bins)) for i in range(n_pos_bins + 1)]
    for bi in range(n_pos_bins):
        g0, g1 = bin_edges[bi], bin_edges[bi + 1]
        if g1 > g0:
            bin_e2.append(float(e2_rat_g[g0:g1].mean().item()))
            bin_z.append(_z_std_slice(g0, g1))
        else:
            bin_e2.append(float("nan"))
            bin_z.append(float("nan"))

    return {
        "e2_ratio_prefix": e2_prefix,
        "e2_ratio_body": e2_body,
        "z_std_prefix": z_prefix,
        "z_std_body": z_body,
        "pos_bins_e2_ratio": bin_e2,
        "pos_bins_z_std": bin_z,
        "shift_token_pos": int(shift_token_pos),
    }


# =============================================================================
# 3. IsoCast Cell Permutation Tracker & Per-Layer Diagnostics (Phase 2B)
# =============================================================================

@torch.no_grad()
def bisect_cells_with_perm(
    k_h: torch.Tensor,
    v_h: torch.Tensor,
    cell_size: int = 32,
    super_block: int = 512,
    lam_v: float = 0.75,
    k_raw: torch.Tensor | None = None,
    phase_cluster: bool = False,
    d_rot: int | None = None,
    use_stride: bool = False,
    w_d: torch.Tensor | None = None,
    far_start: int = 4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Bit-exact mirror of `isometric_cascade_attn.bisect_cells` that ALSO returns
    `token_indices: [B, H_kv, C, N]` (global token position in [far_start, far_start + span)
    for every slot in every 32-token cell), without altering `isometric_cascade_attn.py`.
    """
    B, H_kv, span, D = k_h.shape
    num_sb = span // super_block
    cells_per_sb = super_block // cell_size
    num_cells = num_sb * cells_per_sb

    if cells_per_sb == 1:
        tok_idx = (
            torch.arange(far_start, far_start + span, device=k_h.device, dtype=torch.long)
            .view(1, 1, num_cells, cell_size)
            .expand(B, H_kv, num_cells, cell_size)
            .contiguous()
        )
        return (
            k_h.reshape(B, H_kv, num_cells, cell_size, D),
            v_h.reshape(B, H_kv, num_cells, cell_size, D),
            tok_idx,
        )

    if phase_cluster:
        k_src = k_raw if k_raw is not None else ica._rot_inv(k_h, use_stride)
        if w_d is not None:
            w_vec = w_d.to(device=k_h.device, dtype=torch.float32)
        else:
            dr = D if d_rot is None else d_rot
            if dr > 0:
                hr = dr // 2
                p_idx = torch.arange(hr, device=k_h.device, dtype=torch.float32)
                w_rot = 0.25 + 1.5 * (p_idx / max(1, hr - 1))
                if dr < D:
                    w_nope = torch.full((D - dr,), 1.75, device=k_h.device, dtype=torch.float32)
                    w_vec = torch.cat([w_rot, w_rot, w_nope], dim=0)
                else:
                    w_vec = torch.cat([w_rot, w_rot], dim=0)
            else:
                w_vec = torch.ones((D,), device=k_h.device, dtype=torch.float32)
        k_feat_src = k_src.float() * w_vec.view(1, 1, 1, D)
    else:
        k_feat_src = k_h

    k_sb = k_h.reshape(B, H_kv, num_sb, super_block, D)
    v_sb = v_h.reshape(B, H_kv, num_sb, super_block, D)
    kf_sb = k_feat_src.reshape(B, H_kv, num_sb, super_block, D)

    if k_h.is_cuda:
        if lam_v > 0.0:
            k_bf = kf_sb.to(torch.bfloat16)
            v_bf = v_sb.to(torch.bfloat16)
            k_rms = k_bf.pow(2).mean(dim=(-1, -2), keepdim=True).sqrt().clamp(min=1e-6)
            v_rms = v_bf.pow(2).mean(dim=(-1, -2), keepdim=True).sqrt().clamp(min=1e-6)
            feat = torch.cat([k_bf / k_rms, v_bf * (lam_v / v_rms)], dim=-1)
            Df = 2 * D
        else:
            feat = kf_sb.to(torch.bfloat16)
            Df = D
        ax_base = ica.get_bisect_axis(Df, k_h.device).to(torch.bfloat16)
    else:
        kf_f = kf_sb.float()
        if lam_v > 0.0:
            k_rms = kf_f.pow(2).mean(dim=(-1, -2), keepdim=True).sqrt().clamp(min=1e-6)
            v_rms = v_sb.float().pow(2).mean(dim=(-1, -2), keepdim=True).sqrt().clamp(min=1e-6)
            feat = torch.cat([kf_f / k_rms, (lam_v * v_sb.float()) / v_rms], dim=-1)
            Df = 2 * D
        else:
            feat = kf_f
            Df = D
        ax_base = ica.get_bisect_axis(Df, k_h.device)

    perm = (
        torch.arange(super_block, device=k_h.device, dtype=torch.long)
        .view(1, 1, 1, super_block)
        .expand(B, H_kv, num_sb, super_block)
        .contiguous()
    )
    for _ in range(cells_per_sb.bit_length() - 1):
        cent = feat - feat.mean(dim=-2, keepdim=True)
        ax = ax_base.expand(*feat.shape[:-2], Df, 1)
        for _ in range(2):
            if k_h.is_cuda:
                ax = torch.matmul(cent.transpose(-1, -2), torch.matmul(cent, ax))
                ax = F.normalize(ax.float(), dim=-2).to(torch.bfloat16)
            else:
                ax = F.normalize(torch.matmul(cent.transpose(-1, -2), torch.matmul(cent, ax)), dim=-2)
        idx = torch.matmul(cent, ax).squeeze(-1).argsort(dim=-1)
        feat = torch.gather(feat, -2, idx.unsqueeze(-1).expand_as(feat))
        perm = torch.gather(perm, -1, idx)
        half_n = feat.shape[-2] // 2
        feat = torch.stack([feat[..., :half_n, :], feat[..., half_n:, :]], dim=-3).flatten(-4, -3)
        perm = torch.stack([perm[..., :half_n], perm[..., half_n:]], dim=-2).flatten(-3, -2)

    perm_sb = perm.reshape(B, H_kv, num_sb, super_block)
    perm_flat = perm_sb.unsqueeze(-1)
    k_cells = torch.gather(k_sb, -2, perm_flat.expand_as(k_sb)).reshape(B, H_kv, num_cells, cell_size, D)
    v_cells = torch.gather(v_sb, -2, perm_flat.expand_as(v_sb)).reshape(B, H_kv, num_cells, cell_size, D)
    sb_offsets = (
        far_start + torch.arange(num_sb, device=k_h.device, dtype=torch.long) * super_block
    ).view(1, 1, num_sb, 1)
    tok_idx = (perm_sb + sb_offsets).reshape(B, H_kv, num_cells, cell_size)
    return k_cells, v_cells, tok_idx


@torch.no_grad()
def compute_isocast_layer_metrics(
    q_raw: torch.Tensor,                        # [H_q, D]
    k_raw: torch.Tensor,                        # [H_kv, T_k, D]
    v_raw: torch.Tensor,                        # [H_kv, T_k, D]
    scale: float,
    ref: TiledSoftmaxRef,                       # Exact tiled FP64 dense ref with ref.far_start=4, ref.far_end=T_far
    o_method: torch.Tensor,                     # [H_q, D] method output in RAW space
    prn_mask: torch.Tensor,                     # [H_kv, C] or [H_kv, G, C] bool
    mo_mask: torch.Tensor,                      # [H_kv, C] or [H_kv, G, C] bool
    t1_mask: torch.Tensor,                      # [H_kv, C] or [H_kv, G, C] bool
    t2_mask: torch.Tensor,                      # [H_kv, C] or [H_kv, G, C] bool
    token_indices: torch.Tensor,                # [H_kv, C, N] int64 global token indices in [4, T_far)
    *,
    v_bar_raw: torch.Tensor | None = None,      # [H_kv, C, D] centroid values in raw space (computed from v_raw if None)
    k_err: torch.Tensor | None = None,          # [H_kv, C, N] per-token coarse residual RMSE e_i
    rho1: torch.Tensor | None = None,           # [H_kv, C] cell RMS rho_{1,c}
    p_cell_hat: torch.Tensor | None = None,     # [H_kv, G, C] coarse Pass-1 cell probabilities
    o_proj_weight: torch.Tensor | None = None,  # [D_out, H_q * D] layer W_O weight
    gt_target_token_ids: Sequence[int] = (),
    effective_far_b_tok: float | None = None,
    cell_tile: int = 128,
    n_pos_bins: int = 16,
) -> dict[str, Any]:
    """
    Compute complete Phase 2B per-layer diagnostics for IsoCast (and cell-based baselines
    Quest-GQA, Multipole-GQA, IsoCast-MaxE) without materializing [H_q, T_k] tensors!
    """
    dev = q_raw.device
    H_q, D = q_raw.shape
    H_kv, C, N = token_indices.shape
    G = H_q // H_kv
    q_g = (q_raw.to(torch.float64) * float(scale)).view(H_kv, G, D)

    # Normalize masks to [H_kv, G, C] for uniform per-head accounting + [H_kv, C] for KV-head accounting
    def _to_hgc(m: torch.Tensor) -> torch.Tensor:
        if m.ndim == 2:
            return m.unsqueeze(1).expand(H_kv, G, C)
        return m

    prn_3 = _to_hgc(prn_mask).to(dev)
    mo_3 = _to_hgc(mo_mask).to(dev)
    t1_3 = _to_hgc(t1_mask).to(dev)
    t2_3 = _to_hgc(t2_mask).to(dev)
    prn_kv = prn_mask.to(dev) if prn_mask.ndim == 2 else prn_mask.to(dev).all(dim=1)
    mo_kv = mo_mask.to(dev) if mo_mask.ndim == 2 else mo_mask.to(dev).any(dim=1)

    # 1. Pruned token count & tier occupancy
    tokens_pruned_per_kv = prn_kv.sum(dim=-1).to(torch.float64) * float(N)  # [H_kv]
    tot_cells = float(max(1, H_kv * G * C))
    pct_prn = 100.0 * float(prn_3.sum().item()) / tot_cells
    pct_mo = 100.0 * float(mo_3.sum().item()) / tot_cells
    pct_t1 = 100.0 * float(t1_3.sum().item()) / tot_cells
    pct_t2 = 100.0 * float(t2_3.sum().item()) / tot_cells

    # 2. Ground-truth target tokens pruned / in Monopole & heavy_hitter_pruned@64
    # Computed on CPU to avoid 40+ tiny dynamic boolean-mask / searchsorted GPU launches per layer!
    tok_idx_dev = token_indices.to(dev)  # [H_kv, C, N]
    tok_idx_cpu = token_indices.detach().cpu()  # [H_kv, C, N]
    prn_kv_cpu = prn_kv.detach().cpu()          # [H_kv, C]
    mo_kv_cpu = mo_kv.detach().cpu()            # [H_kv, C]
    gt_set = {int(t) for t in gt_target_token_ids}
    gt_prn_per_kv: list[int] = []
    gt_mo_per_kv: list[int] = []
    gt_prn_union: set[int] = set()
    gt_mo_union: set[int] = set()
    gt_cell_mask = torch.zeros((H_kv, C), device=dev, dtype=torch.bool)

    if gt_set and C > 0:
        gt_t_cpu = torch.tensor(sorted(gt_set), dtype=torch.long)
        pos_s = torch.searchsorted(gt_t_cpu, tok_idx_cpu)
        pos_c = pos_s.clamp(max=gt_t_cpu.numel() - 1)
        is_gt_slot_cpu = gt_t_cpu[pos_c] == tok_idx_cpu  # [H_kv, C, N]
        gt_cell_mask = is_gt_slot_cpu.any(dim=-1).to(dev)
        for h in range(H_kv):
            prn_hits = tok_idx_cpu[h][is_gt_slot_cpu[h] & prn_kv_cpu[h].unsqueeze(-1)].tolist()
            mo_hits = tok_idx_cpu[h][is_gt_slot_cpu[h] & mo_kv_cpu[h].unsqueeze(-1)].tolist()
            gt_prn_per_kv.append(len(set(prn_hits)))
            gt_mo_per_kv.append(len(set(mo_hits)))
            gt_prn_union.update(prn_hits)
            gt_mo_union.update(mo_hits)

    # Heavy-hitter pruned@64: max_g |Top-64(p_ref_{l,g}) cap T_prn|
    hh_pruned_per_g: list[int] = []
    if C > 0 and bool(prn_3.any().item()):
        prn_3_cpu = prn_3.detach().cpu()
        top64_cpu = ref.top64_idx.view(H_kv, G, -1).detach().cpu()
        for h in range(H_kv):
            for g in range(G):
                m_c = prn_3_cpu[h, g]
                if not bool(m_c.any().item()):
                    hh_pruned_per_g.append(0)
                    continue
                prn_toks = set(tok_idx_cpu[h, m_c].reshape(-1).tolist())
                hh_g = top64_cpu[h, g].tolist()
                hh_pruned_per_g.append(sum(1 for t in hh_g if t in prn_toks))
    else:
        hh_pruned_per_g = [0] * H_q

    # 3. Tiled FP64 streaming pass over far cells for:
    #    - mass_pruned (global & far-only)
    #    - mass_monopole (global & far-only)
    #    - Monopole value-tilt vector: sum_{c in T_mo} sum_{i in I_c} p_ref_{g,i} * (v_i - v_bar_c)
    #    - Coarse-key mass shift: 0.5 * sum_c |p_cell_hat - p_cell_ref|
    lse_g_3 = ref.lse_global.view(H_kv, G)
    lse_f_3 = ref.lse_far.view(H_kv, G)

    lse_prn = torch.full((H_kv, G), -float("inf"), device=dev, dtype=torch.float64)
    lse_mo = torch.full((H_kv, G), -float("inf"), device=dev, dtype=torch.float64)
    tilt_vec = torch.zeros((H_kv, G, D), device=dev, dtype=torch.float64)
    tv_shift_acc = torch.zeros((H_kv, G), device=dev, dtype=torch.float64)

    for cs in range(0, C, cell_tile):
        ce = min(C, cs + cell_tile)
        nc = ce - cs
        t_blk = tok_idx_dev[:, cs:ce, :]  # [H_kv, nc, N]
        # Gather k_raw, v_raw for each KV head cleanly (zero [H_q, T_k]!)
        t_flat = t_blk.reshape(H_kv, nc * N)
        h_idx = torch.arange(H_kv, device=dev, dtype=torch.long).unsqueeze(1)
        k_c = k_raw[h_idx, t_flat, :].to(torch.float64).view(H_kv, nc, N, D)
        v_c = v_raw[h_idx, t_flat, :].to(torch.float64).view(H_kv, nc, N, D)
        vb_c = (
            v_bar_raw[:, cs:ce, :].to(torch.float64)
            if v_bar_raw is not None
            else v_c.mean(dim=-2)
        )

        # Exact FP64 logits for this tile of cells: [H_kv, G, nc, N]
        s_c = torch.einsum("hgd,hcnd->hgcn", q_g, k_c)
        cell_lse_ref = torch.logsumexp(s_c, dim=-1)  # [H_kv, G, nc]

        # Pruned LSE accumulation
        m_prn_c = prn_3[:, :, cs:ce]
        if m_prn_c.any():
            lse_p_blk = torch.logsumexp(cell_lse_ref.masked_fill(~m_prn_c, -float("inf")), dim=-1)
            lse_prn = _logaddexp_pair(lse_prn, lse_p_blk)

        # Monopole LSE & Value-Tilt vector accumulation
        m_mo_c = mo_3[:, :, cs:ce]
        if m_mo_c.any():
            lse_m_blk = torch.logsumexp(cell_lse_ref.masked_fill(~m_mo_c, -float("inf")), dim=-1)
            lse_mo = _logaddexp_pair(lse_mo, lse_m_blk)
            p_tok_c = torch.exp(s_c - lse_g_3.unsqueeze(-1).unsqueeze(-1))  # [H_kv, G, nc, N]
            p_tok_mo = torch.where(m_mo_c.unsqueeze(-1), p_tok_c, torch.zeros_like(p_tok_c))
            v_diff_c = v_c - vb_c.unsqueeze(-2)  # [H_kv, nc, N, D]
            tilt_vec = tilt_vec + torch.einsum("hgcn,hcnd->hgd", p_tok_mo, v_diff_c)

        # Coarse-key cell mass shift (L1 / 2 TV distance)
        if p_cell_hat is not None:
            p_cell_ref = torch.exp(cell_lse_ref - lse_g_3.unsqueeze(-1))
            tv_shift_acc = tv_shift_acc + 0.5 * (p_cell_hat[:, :, cs:ce].to(torch.float64) - p_cell_ref).abs().sum(dim=-1)

    def _safe_mass(lse_num: torch.Tensor, lse_den: torch.Tensor) -> torch.Tensor:
        valid = torch.isfinite(lse_num) & torch.isfinite(lse_den)
        return torch.where(valid, torch.exp((lse_num - lse_den).clamp(max=0.0)), torch.zeros_like(lse_den)).clamp(0.0, 1.0)

    mass_prn_glob = _safe_mass(lse_prn, lse_g_3).reshape(H_q)
    mass_prn_far = _safe_mass(lse_prn, lse_f_3).reshape(H_q)
    mass_mo_glob = _safe_mass(lse_mo, lse_g_3).reshape(H_q)
    mass_mo_far = _safe_mass(lse_mo, lse_f_3).reshape(H_q)

    # Monopole Value-Tilt Error
    o_ref_norm = ref.o_ref.norm(dim=-1).clamp(min=1e-12)  # [H_q]
    mo_tilt_err = tilt_vec.reshape(H_q, D).norm(dim=-1) / o_ref_norm

    # Head output RL2 & cosine & W_O-weighted residual-stream RL2
    o_meth_f64 = o_method.to(torch.float64)
    delta_o = o_meth_f64 - ref.o_ref
    head_rl2 = delta_o.norm(dim=-1) / o_ref_norm
    head_cos = F.cosine_similarity(o_meth_f64, ref.o_ref, dim=-1)

    if o_proj_weight is not None:
        w_o = o_proj_weight.to(device=dev, dtype=torch.float32)
        y_ref = F.linear(ref.o_ref.reshape(1, -1).float(), w_o)
        y_del = F.linear(delta_o.reshape(1, -1).float(), w_o)
        wo_rl2 = float((y_del.norm() / y_ref.norm().clamp(min=1e-12)).item())
    else:
        wo_rl2 = None

    # Intra-cell key-residual outlier ratio: max_{i in I_c} e_i / rho_{1,c}
    outlier_max = outlier_p99 = outlier_mean = outlier_gt_max = None
    outlier_pos_bins: list[float] | None = None
    if k_err is not None and C > 0:
        ke_f = k_err.to(dev).float()  # [H_kv, C, N]
        r1_f = (
            rho1.to(dev).float()
            if rho1 is not None
            else ke_f.pow(2).mean(dim=-1).sqrt()
        )
        max_e = ke_f.amax(dim=-1)
        valid_r = r1_f > 1e-6
        ratio = torch.where(valid_r, max_e / r1_f.clamp(min=1e-6), torch.ones_like(r1_f))
        ratio_flat = ratio.reshape(-1)
        outlier_max = float(ratio_flat.max().item())
        outlier_p99 = float(torch.quantile(ratio_flat, 0.99).item())
        outlier_mean = float(ratio_flat.mean().item())
        if gt_cell_mask.any():
            outlier_gt_max = float(ratio[gt_cell_mask].max().item())
        # Position-binned max outlier ratio across super-block order [0..C) for Figure 4
        outlier_pos_bins = []
        edges = [int(round(i * C / n_pos_bins)) for i in range(n_pos_bins + 1)]
        for bi in range(n_pos_bins):
            c0, c1 = edges[bi], edges[bi + 1]
            outlier_pos_bins.append(float(ratio[:, c0:c1].max().item()) if c1 > c0 else float("nan"))

    return {
        "tokens_pruned_mean_kv": float(tokens_pruned_per_kv.mean().item()),
        "tokens_pruned_max_kv": float(tokens_pruned_per_kv.max().item()),
        "heavy_hitter_pruned_at_64": int(max(hh_pruned_per_g)) if hh_pruned_per_g else 0,
        "heavy_hitter_pruned_mean_g": float(sum(hh_pruned_per_g) / max(1, len(hh_pruned_per_g))),
        "gt_target_tokens_total": int(len(gt_set)),
        "gt_target_tokens_pruned": int(len(gt_prn_union)),
        "gt_target_tokens_pruned_mean_kv": float(sum(gt_prn_per_kv) / max(1, len(gt_prn_per_kv))) if gt_prn_per_kv else 0.0,
        "gt_target_tokens_in_monopole": int(len(gt_mo_union)),
        "gt_target_tokens_in_monopole_mean_kv": float(sum(gt_mo_per_kv) / max(1, len(gt_mo_per_kv))) if gt_mo_per_kv else 0.0,
        "mass_pruned_global_mean": float(mass_prn_glob.mean().item()),
        "mass_pruned_global_max_g": float(mass_prn_glob.max().item()),
        "mass_pruned_far_mean": float(mass_prn_far.mean().item()),
        "mass_pruned_far_max_g": float(mass_prn_far.max().item()),
        "mass_monopole_global_mean": float(mass_mo_glob.mean().item()),
        "mass_monopole_global_max_g": float(mass_mo_glob.max().item()),
        "mass_monopole_far_mean": float(mass_mo_far.mean().item()),
        "mass_monopole_far_max_g": float(mass_mo_far.max().item()),
        "monopole_value_tilt_mean": float(mo_tilt_err.mean().item()),
        "monopole_value_tilt_max_g": float(mo_tilt_err.max().item()),
        "coarse_key_mass_shift_mean": float(tv_shift_acc.mean().item()) if p_cell_hat is not None else None,
        "coarse_key_mass_shift_max_g": float(tv_shift_acc.max().item()) if p_cell_hat is not None else None,
        "head_rl2_mean": float(head_rl2.mean().item()),
        "head_rl2_max_g": float(head_rl2.max().item()),
        "head_min_cos": float(head_cos.min().item()),
        "wo_projected_rl2": wo_rl2,
        "outlier_ratio_max": outlier_max,
        "outlier_ratio_p99": outlier_p99,
        "outlier_ratio_mean": outlier_mean,
        "outlier_ratio_gt_cells_max": outlier_gt_max,
        "outlier_ratio_pos_bins": outlier_pos_bins,
        "pct_prn": float(pct_prn),
        "pct_mo": float(pct_mo),
        "pct_t1": float(pct_t1),
        "pct_t2": float(pct_t2),
        "effective_far_b_tok": effective_far_b_tok,
        "sink_mass_share_mean": float(ref.sink_mass_share.mean().item()),
        "far_mass_share_mean": float(ref.far_mass_share.mean().item()),
    }


@torch.no_grad()
def compute_token_eviction_layer_metrics(
    q_raw: torch.Tensor,                        # [H_q, D]
    k_raw: torch.Tensor,                        # [H_kv, T_k, D]
    v_raw: torch.Tensor,                        # [H_kv, T_k, D]
    scale: float,
    ref: TiledSoftmaxRef,                       # Exact tiled FP64 dense ref
    o_method: torch.Tensor,                     # [H_q, D]
    evicted_mask: torch.Tensor,                 # [H_kv, T_k] bool (True = permanently evicted!)
    *,
    o_proj_weight: torch.Tensor | None = None,
    gt_target_token_ids: Sequence[int] = (),
    effective_far_b_tok: float | None = None,
    tile_k: int = 4096,
) -> dict[str, Any]:
    """
    Matching Phase 2B per-layer diagnostic schema for token-level Permanent Eviction baselines
    (SnapKV / H2O at ~30% retained KV budget). Streams in FP64 without materializing [H_q, T_k]!
    """
    dev = q_raw.device
    H_q, D = q_raw.shape
    H_kv, T_k = evicted_mask.shape
    G = H_q // H_kv
    ev_m = evicted_mask.to(dev)
    q_g = (q_raw.to(torch.float64) * float(scale)).view(H_kv, G, D)

    lse_g_3 = ref.lse_global.view(H_kv, G)
    lse_f_3 = ref.lse_far.view(H_kv, G)
    lse_ev_glob = torch.full((H_kv, G), -float("inf"), device=dev, dtype=torch.float64)
    lse_ev_far = torch.full((H_kv, G), -float("inf"), device=dev, dtype=torch.float64)

    for ts in range(0, T_k, tile_k):
        te = min(T_k, ts + tile_k)
        ev_t = ev_m[:, ts:te]  # [H_kv, nt]
        if not ev_t.any():
            continue
        k_t = k_raw[:, ts:te, :].to(torch.float64)
        s_t = torch.einsum("hgd,hnd->hgn", q_g, k_t)
        s_ev = s_t.masked_fill(~ev_t.unsqueeze(1), -float("inf"))
        lse_ev_glob = _logaddexp_pair(lse_ev_glob, torch.logsumexp(s_ev, dim=-1))

        f_lo, f_hi = max(ts, ref.far_start), min(te, ref.far_end)
        if f_hi > f_lo:
            s_ev_f = s_ev[:, :, f_lo - ts : f_hi - ts]
            lse_ev_far = _logaddexp_pair(lse_ev_far, torch.logsumexp(s_ev_f, dim=-1))

    def _safe_mass(lse_num: torch.Tensor, lse_den: torch.Tensor) -> torch.Tensor:
        valid = torch.isfinite(lse_num) & torch.isfinite(lse_den)
        return torch.where(valid, torch.exp((lse_num - lse_den).clamp(max=0.0)), torch.zeros_like(lse_den)).clamp(0.0, 1.0)

    mass_prn_glob = _safe_mass(lse_ev_glob, lse_g_3).reshape(H_q)
    mass_prn_far = _safe_mass(lse_ev_far, lse_f_3).reshape(H_q)

    # Heavy-hitter pruned@64 & gt_target_tokens_pruned
    top64_3 = ref.top64_idx.view(H_kv, G, -1).to(dev)
    hh_pruned = []
    for h in range(H_kv):
        for g in range(G):
            hh_pruned.append(int(ev_m[h, top64_3[h, g]].sum().item()))

    gt_set = sorted({int(t) for t in gt_target_token_ids if 0 <= int(t) < T_k})
    if gt_set:
        gt_t = torch.tensor(gt_set, device=dev, dtype=torch.long)
        gt_ev = ev_m[:, gt_t]  # [H_kv, n_gt]
        gt_prn_union = int(gt_ev.any(dim=0).sum().item())
        gt_prn_mean_kv = float(gt_ev.sum(dim=1).float().mean().item())
    else:
        gt_prn_union = 0
        gt_prn_mean_kv = 0.0

    o_ref_norm = ref.o_ref.norm(dim=-1).clamp(min=1e-12)
    o_meth_f64 = o_method.to(torch.float64)
    delta_o = o_meth_f64 - ref.o_ref
    head_rl2 = delta_o.norm(dim=-1) / o_ref_norm
    head_cos = F.cosine_similarity(o_meth_f64, ref.o_ref, dim=-1)

    wo_rl2 = None
    if o_proj_weight is not None:
        w_o = o_proj_weight.to(device=dev, dtype=torch.float32)
        y_ref = F.linear(ref.o_ref.reshape(1, -1).float(), w_o)
        y_del = F.linear(delta_o.reshape(1, -1).float(), w_o)
        wo_rl2 = float((y_del.norm() / y_ref.norm().clamp(min=1e-12)).item())

    ev_far_cnt = ev_m[:, ref.far_start : ref.far_end].sum(dim=-1).to(torch.float64)
    far_tot = float(max(1, ref.far_end - ref.far_start))
    pct_prn = 100.0 * float(ev_far_cnt.mean().item()) / far_tot

    return {
        "tokens_pruned_mean_kv": float(ev_m.sum(dim=-1).to(torch.float64).mean().item()),
        "tokens_pruned_max_kv": float(ev_m.sum(dim=-1).to(torch.float64).max().item()),
        "heavy_hitter_pruned_at_64": int(max(hh_pruned)) if hh_pruned else 0,
        "heavy_hitter_pruned_mean_g": float(sum(hh_pruned) / max(1, len(hh_pruned))),
        "gt_target_tokens_total": int(len(gt_set)),
        "gt_target_tokens_pruned": int(gt_prn_union),
        "gt_target_tokens_pruned_mean_kv": float(gt_prn_mean_kv),
        "gt_target_tokens_in_monopole": 0,
        "gt_target_tokens_in_monopole_mean_kv": 0.0,
        "mass_pruned_global_mean": float(mass_prn_glob.mean().item()),
        "mass_pruned_global_max_g": float(mass_prn_glob.max().item()),
        "mass_pruned_far_mean": float(mass_prn_far.mean().item()),
        "mass_pruned_far_max_g": float(mass_prn_far.max().item()),
        "mass_monopole_global_mean": 0.0,
        "mass_monopole_global_max_g": 0.0,
        "mass_monopole_far_mean": 0.0,
        "mass_monopole_far_max_g": 0.0,
        "monopole_value_tilt_mean": 0.0,
        "monopole_value_tilt_max_g": 0.0,
        "coarse_key_mass_shift_mean": None,
        "coarse_key_mass_shift_max_g": None,
        "head_rl2_mean": float(head_rl2.mean().item()),
        "head_rl2_max_g": float(head_rl2.max().item()),
        "head_min_cos": float(head_cos.min().item()),
        "wo_projected_rl2": wo_rl2,
        "outlier_ratio_max": None,
        "outlier_ratio_p99": None,
        "outlier_ratio_mean": None,
        "outlier_ratio_gt_cells_max": None,
        "outlier_ratio_pos_bins": None,
        "pct_prn": float(pct_prn),
        "pct_mo": 0.0,
        "pct_t1": 0.0,
        "pct_t2": float(100.0 - pct_prn),
        "effective_far_b_tok": effective_far_b_tok,
        "sink_mass_share_mean": float(ref.sink_mass_share.mean().item()),
        "far_mass_share_mean": float(ref.far_mass_share.mean().item()),
    }
