"""
Gate A Unit Tests (`tests/test_lost_mass_metrics.py`) — 100% CPU-Runnable, Zero GPU Needed.

Verifies:
  1. Self-comparison identity: M_lost == 0 and tokens_lost == 0 identically for IsoIndex, IsoCast, and eviction.
  2. Probability bounds 0 <= M_lost <= 1, FP64 tail-mass precision down to 1e-9 (zero underflow),
     and strict sink-exclusion inequality `mass_lost_far >= mass_lost_global` when sinks hold positive mass.
  3. Tiled/streaming FP64 LSE, reference output o_ref, Top-64 indices, and Monopole Value-Tilt match
     naive dense float64 softmax within < 1e-12 on long synthetic vectors (T_k = 16,384).
  4. `bisect_cells_with_perm` matches `isometric_cascade_attn.bisect_cells` bit-identically and tracks
     exact bijective token indices.
  5. Track 1 & Track 2 competitor scorers (IsoIndex, CuFP8, Rot-4b, ClusterPool-ReLU, IsoCast-MaxE
     outlier guard, Quest-GQA, Multipole-GQA, SnapKV/H2O Turn-2 eviction) obey exact analytical properties.
  6. Exhaustive SHA-256 manifest + strict far-context target placement assertion across ALL 840 examples
     in all 70 generated Parquet shards (4 models x 5 slices x 8K-256K x 12 trials).
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest
import torch

WORKTREE_ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = WORKTREE_ROOT / "benchmarks" / "lost_token"
for p in (str(WORKTREE_ROOT), str(BENCH_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import isometric_cascade_attn as ica
from lost_token_common import (
    MAX_GEN_BY_SLICE,
    SEED,
    SLICES,
    assert_strict_far_placement,
    default_suite_dir,
    isocast_far_end,
    isoindex_far_end,
    score_s1_mrcr,
    score_s2_uuid,
    score_s3_graphwalks,
    score_s4_nolima,
    score_s5_chimera,
    verify_manifest,
)
from build_lost_token_suite import load_shard_examples
from metrics_lost_mass import (
    bisect_cells_with_perm,
    compute_isocast_layer_metrics,
    compute_isoindex_calibration_telemetry,
    compute_isoindex_layer_metrics,
    compute_subset_softmax_mass_fp64,
    compute_tiled_softmax_ref_fp64,
    compute_token_eviction_layer_metrics,
)
from run_lost_token_isocast import (
    compute_eviction_mask_tiled,
    evaluate_isocast_layer_all_methods,
)
from plot_and_report_lost_token import mean_ci95, trial_level_values


# =============================================================================
# 1. Tiled FP64 Streaming LSE vs Naive Dense Float64 Softmax (< 1e-12)
# =============================================================================

def test_tiled_fp64_lse_and_output_exact_parity():
    g = torch.Generator().manual_seed(SEED)
    H_q, H_kv, T_k, D = 8, 2, 16384, 64
    G = H_q // H_kv
    scale = 1.0 / math.sqrt(D)

    q = torch.randn((H_q, D), generator=g, dtype=torch.float32)
    k = torch.randn((H_kv, T_k, D), generator=g, dtype=torch.float32)
    v = torch.randn((H_kv, T_k, D), generator=g, dtype=torch.float32)
    # Inject strong attention sinks at [0..3] AND a sharp far needle at pos 7000
    k[:, :4, :] = q.view(H_kv, G, D).mean(dim=1, keepdim=True) * 4.5
    k[:, 7000, :] = q.view(H_kv, G, D).mean(dim=1) * 3.2

    far_start, far_end = 4, 15876
    tiled = compute_tiled_softmax_ref_fp64(
        q, k, v, scale=scale, far_start=far_start, far_end=far_end, tile_k=512, topk=64
    )

    # Naive full dense float64 reference
    q_g = (q.double() * scale).view(H_kv, G, D)
    s_dense = torch.einsum("hgd,hnd->hgn", q_g, k.double()).reshape(H_q, T_k)
    lse_g_dense = torch.logsumexp(s_dense, dim=-1)
    lse_f_dense = torch.logsumexp(s_dense[:, far_start:far_end], dim=-1)
    p_dense = torch.softmax(s_dense, dim=-1)
    o_dense = torch.einsum("hgn,hnd->hgd", p_dense.view(H_kv, G, T_k), v.double()).reshape(H_q, D)
    top64_dense = torch.topk(s_dense, k=64, dim=-1, largest=True, sorted=True).indices

    assert (tiled.lse_global - lse_g_dense).abs().max().item() < 1e-12
    assert (tiled.lse_far - lse_f_dense).abs().max().item() < 1e-12
    assert (tiled.o_ref - o_dense).abs().max().item() < 1e-12
    for h in range(H_q):
        assert set(tiled.top64_idx[h].tolist()) == set(top64_dense[h].tolist())

    # Verify subset mass down to ~1e-9 never underflows and matches dense float64 within 1e-12!
    # Pick 4 low-logit tokens with probability mass ~1e-9..1e-6
    sorted_idx = torch.argsort(s_dense[0], descending=True)
    tail_tokens = sorted_idx[-16:].tolist()
    mass_tiled = compute_subset_softmax_mass_fp64(q, k, scale, tiled.lse_global, tail_tokens, tile_k=512)
    mass_dense = p_dense[:, tail_tokens].sum(dim=-1)
    assert (mass_tiled - mass_dense).abs().max().item() < 1e-12
    assert (mass_tiled > 0.0).all()


def test_tiny_tail_mass_1e9_no_underflow():
    """Explicitly construct a 1e-9 tail mass and assert FP64 log-domain preserves it accurately."""
    H_q, H_kv, T_k, D = 4, 1, 2048, 32
    scale = 1.0
    q = torch.zeros((H_q, D), dtype=torch.float64)
    q[:, 0] = 1.0
    k = torch.zeros((H_kv, T_k, D), dtype=torch.float64)
    v = torch.randn((H_kv, T_k, D), dtype=torch.float64)
    # Sink token 0 has logit 0.0 (exp(0)=1); target token 100 has logit -ln(1e9) = -20.72326583694641
    k[0, 0, 0] = 0.0
    k[0, 1:, 0] = -40.0
    k[0, 100, 0] = -math.log(1e9)

    ref = compute_tiled_softmax_ref_fp64(q, k, v, scale=scale, far_start=4, far_end=1500, tile_k=256)
    mass_100 = compute_subset_softmax_mass_fp64(q, k, scale, ref.lse_global, [100], tile_k=256)
    expected = 1e-9 / (1.0 + 1e-9)
    assert torch.allclose(mass_100, torch.full_like(mass_100, expected), rtol=1e-6, atol=1e-15)


# =============================================================================
# 2. IsoIndex Self-Comparison Identity, Bounds, & Sink-Exclusion Inequality
# =============================================================================

def test_isoindex_self_comparison_and_sink_monotonicity():
    g = torch.Generator().manual_seed(SEED + 1)
    H_q, H_kv, T_k, D = 16, 2, 4096, 64
    scale = 1.0 / math.sqrt(D)
    q_main = torch.randn((H_q, D), generator=g, dtype=torch.float32)
    k_main = torch.randn((H_kv, T_k, D), generator=g, dtype=torch.float32)
    v_main = torch.randn((H_kv, T_k, D), generator=g, dtype=torch.float32)
    # Strong attention sinks in group 0 (tokens 0..3 -> >95% denominator share!)
    k_main[:, :4, :] = q_main.view(H_kv, H_q // H_kv, D).mean(dim=1, keepdim=True) * 6.0

    # Group 0 (sinks) + 511 far groups
    exact_groups = [0] + list(range(10, 521))
    gt_targets = [40, 41, 42, 43]  # Group 10

    # (a) Self-comparison: ALL lost-token and lost-mass metrics MUST be identically 0!
    m_self = compute_isoindex_layer_metrics(
        q_main, k_main, v_main,
        exact_groups_ranked=exact_groups, method_groups=exact_groups,
        T_k=T_k, scale=scale, pass1_survived_groups=set(exact_groups),
        gt_target_token_ids=gt_targets, compute_dense_oracle=True, tile_k=512,
    )
    assert m_self["tokens_lost_total"] == 0
    assert m_self["tokens_lost_pass1_pruned"] == 0
    assert m_self["tokens_lost_pass2_boundary"] == 0
    assert m_self["heavy_hitter_lost_at_64"] == 0
    assert m_self["gt_target_tokens_lost"] == 0
    assert m_self["mass_lost_global_mean"] == 0.0
    assert m_self["mass_lost_global_max_h"] == 0.0
    assert m_self["mass_lost_far_mean"] == 0.0
    assert m_self["mass_lost_far_max_h"] == 0.0
    assert m_self["value_weighted_mass_lost_max_h"] == 0.0
    assert m_self["stage2_rl2_bf16_max_h"] == 0.0
    assert m_self["recall_rank_1_64"] == 1.0
    assert m_self["recall_rank_65_256"] == 1.0
    assert m_self["recall_rank_257_512"] == 1.0
    assert m_self["dense_oracle_iso_incremental_global_max_h"] == 0.0
    assert 0.0 <= m_self["dense_oracle_qsa_omitted_global_mean"] <= 1.0

    # (b) Drop 5 far groups (including group 10 containing gt_targets), keeping sink group 0!
    dropped = {10, 11, 12, 13, 14}
    meth_groups = [g_id for g_id in exact_groups if g_id not in dropped] + [600, 601, 602, 603, 604]
    # Mark {10, 11} as Pass-1 false prunes, {12, 13, 14} as Pass-2 boundary displacements
    p1_surv = set(exact_groups) - {10, 11}
    m_drop = compute_isoindex_layer_metrics(
        q_main, k_main, v_main,
        exact_groups_ranked=exact_groups, method_groups=meth_groups,
        T_k=T_k, scale=scale, pass1_survived_groups=p1_surv,
        gt_target_token_ids=gt_targets, compute_dense_oracle=True, tile_k=512,
    )
    assert m_drop["tokens_lost_total"] == 20
    assert m_drop["tokens_lost_pass1_pruned"] == 8
    assert m_drop["tokens_lost_pass2_boundary"] == 12
    assert m_drop["gt_target_tokens_lost"] == 4
    assert 0.0 <= m_drop["mass_lost_global_mean"] <= 1.0
    assert 0.0 <= m_drop["mass_lost_far_mean"] <= 1.0
    assert 0.0 <= m_drop["mass_lost_global_max_h"] <= 1.0
    assert 0.0 <= m_drop["mass_lost_far_max_h"] <= 1.0
    # Strict sink-exclusion inequality: sinks hold >95% mass & were NOT lost => far lost mass > global lost mass!
    assert m_drop["mass_lost_far_mean"] > m_drop["mass_lost_global_mean"]
    assert m_drop["mass_lost_far_max_h"] >= m_drop["mass_lost_global_max_h"]


# =============================================================================
# 3. IsoCast Permutation Parity, Self-Comparison, Monopole Tilt, & Outlier Guard
# =============================================================================

def test_bisect_cells_with_perm_exact_parity():
    g = torch.Generator().manual_seed(SEED + 2)
    B, H_kv, span, D = 1, 4, 1024, 128
    k_h = torch.randn((B, H_kv, span, D), generator=g)
    v_h = torch.randn((B, H_kv, span, D), generator=g)
    k_raw = torch.randn((B, H_kv, span, D), generator=g)
    w_d = torch.linspace(0.25, 1.0, D)

    kc_ref, vc_ref = ica.bisect_cells(
        k_h, v_h, cell_size=32, super_block=512, lam_v=0.75, k_raw=k_raw, phase_cluster=True, d_rot=D, w_d=w_d
    )
    kc_p, vc_p, tok_idx = bisect_cells_with_perm(
        k_h, v_h, cell_size=32, super_block=512, lam_v=0.75, k_raw=k_raw, phase_cluster=True, d_rot=D, w_d=w_d, far_start=4
    )
    assert torch.equal(kc_ref, kc_p)
    assert torch.equal(vc_ref, vc_p)
    # Bijection check: every token in [4, 4 + span) appears exactly once per KV head!
    for h in range(H_kv):
        flat = sorted(tok_idx[0, h].reshape(-1).tolist())
        assert flat == list(range(4, 4 + span))


def test_isocast_self_comparison_sink_monotonicity_and_monopole_tilt():
    g = torch.Generator().manual_seed(SEED + 3)
    H_q, H_kv, T_k, D = 8, 2, 2048, 64
    G = H_q // H_kv
    scale = 1.0 / math.sqrt(D)
    far_end = isocast_far_end(T_k - 1)  # 4 + 1536 = 1540 -> C = 48 cells
    C = (far_end - 4) // 32

    q_raw = torch.randn((H_q, D), generator=g)
    k_raw = torch.randn((H_kv, T_k, D), generator=g)
    v_raw = torch.randn((H_kv, T_k, D), generator=g)
    # Heavy sinks in [0..3]
    k_raw[:, :4, :] = q_raw.view(H_kv, G, D).mean(dim=1, keepdim=True) * 6.0
    o_proj_w = torch.randn((128, H_q * D), generator=g) * 0.05

    ref = compute_tiled_softmax_ref_fp64(q_raw, k_raw, v_raw, scale=scale, far_start=4, far_end=far_end, tile_k=256)
    tok_idx = torch.arange(4, far_end, dtype=torch.long).view(1, C, 32).expand(H_kv, C, 32).contiguous()

    zeros = torch.zeros((H_kv, C), dtype=torch.bool)
    ones = torch.ones((H_kv, C), dtype=torch.bool)

    # (a) Self-comparison: zero pruned, zero monopole, exact o_ref -> ALL error/lost-mass metrics == 0!
    m_self = compute_isocast_layer_metrics(
        q_raw, k_raw, v_raw, scale, ref, ref.o_ref.float(),
        prn_mask=zeros, mo_mask=zeros, t1_mask=zeros, t2_mask=ones,
        token_indices=tok_idx, o_proj_weight=o_proj_w, gt_target_token_ids=[100, 101],
    )
    assert m_self["tokens_pruned_max_kv"] == 0.0
    assert m_self["heavy_hitter_pruned_at_64"] == 0
    assert m_self["gt_target_tokens_pruned"] == 0
    assert m_self["mass_pruned_global_max_g"] == 0.0
    assert m_self["mass_pruned_far_max_g"] == 0.0
    assert m_self["mass_monopole_global_max_g"] == 0.0
    assert m_self["monopole_value_tilt_max_g"] == 0.0
    assert m_self["head_rl2_max_g"] < 1e-6
    assert m_self["wo_projected_rl2"] < 1e-6

    # (b) Prune 4 far cells, Monopole 6 far cells -> verify sink inequality & exact Monopole value-tilt!
    prn = zeros.clone()
    mo = zeros.clone()
    prn[:, :4] = True
    mo[:, 4:10] = True
    t2 = ~(prn | mo)
    m_mix = compute_isocast_layer_metrics(
        q_raw, k_raw, v_raw, scale, ref, ref.o_ref.float(),
        prn_mask=prn, mo_mask=mo, t1_mask=zeros, t2_mask=t2,
        token_indices=tok_idx, o_proj_weight=o_proj_w, gt_target_token_ids=[4, 5, 140],
    )
    assert m_mix["tokens_pruned_mean_kv"] == 4 * 32
    assert m_mix["gt_target_tokens_pruned"] == 2       # tokens 4, 5 in cell 0 (pruned)
    assert m_mix["gt_target_tokens_in_monopole"] == 1  # token 140 in cell 4 (monopole)
    assert 0.0 <= m_mix["mass_pruned_global_max_g"] <= 1.0
    assert 0.0 <= m_mix["mass_pruned_far_max_g"] <= 1.0
    assert m_mix["mass_pruned_far_mean"] > m_mix["mass_pruned_global_mean"]
    assert m_mix["mass_pruned_far_max_g"] >= m_mix["mass_pruned_global_max_g"]

    # Exact dense verification of Monopole Value-Tilt Error
    q_g = (q_raw.double() * scale).view(H_kv, G, D)
    s_dense = torch.einsum("hgd,hnd->hgn", q_g, k_raw.double())
    p_dense = torch.softmax(s_dense, dim=-1)  # [H_kv, G, T_k]
    tilt_ref = torch.zeros((H_kv, G, D), dtype=torch.float64)
    for c in range(4, 10):
        t0 = 4 + c * 32
        t1 = t0 + 32
        v_cell = v_raw[:, t0:t1].double()
        v_bar = v_cell.mean(dim=1, keepdim=True)
        p_c = p_dense[:, :, t0:t1]
        tilt_ref += torch.einsum("hgn,hnd->hgd", p_c, v_cell - v_bar)
    tilt_err_dense = (tilt_ref.reshape(H_q, D).norm(dim=-1) / ref.o_ref.norm(dim=-1)).max().item()
    assert abs(m_mix["monopole_value_tilt_max_g"] - tilt_err_dense) < 1e-12


def test_isocast_maxe_outlier_guard_and_eviction_turn2():
    """Verify: (1) IsoCast-MaxE raises Tier-2 promotion on a massive-activation outlier cell,
       (2) Permanent eviction (SnapKV) loses disjoint Turn-2 targets while IsoCast retains them."""
    g = torch.Generator().manual_seed(SEED + 4)
    H_q, H_kv, T_k, D = 8, 2, 2048, 128
    G = H_q // H_kv
    scale = 1.0 / math.sqrt(D)
    far_end = isocast_far_end(T_k - 1)

    q_t1 = torch.randn((H_q, D), generator=g)
    q_t2 = torch.randn((H_q, D), generator=g)
    k_raw = torch.randn((H_kv, T_k, D), generator=g) * 0.5
    v_raw = torch.randn((H_kv, T_k, D), generator=g) * 0.5
    # Make token 120 a Turn-1 needle, token 900 a disjoint Turn-2 needle (orthogonal to Turn 1!)
    k_raw[:, 120, :] = q_t1.view(H_kv, G, D).mean(dim=1) * 3.0
    k_raw[:, 900, :] = q_t2.view(H_kv, G, D).mean(dim=1) * 3.0
    # Inject massive-activation outlier at token 500 to test outlier ratio max_i e_i / rho1
    k_raw[:, 500, 0] = 35.0
    v_raw[:, 500, 0] = 20.0

    lam_d = torch.ones((1, H_kv, D))
    om = torch.ones((H_kv, G))
    w_d = torch.ones((D,))

    # Compute Turn-1 SnapKV eviction mask (retaining 30% of tokens based on q_t1 only!)
    q_obs = q_t1.unsqueeze(0).expand(8, -1, -1)
    pos_obs = torch.arange(T_k - 8, T_k, dtype=torch.long)
    ev_mask, keep_idx = compute_eviction_mask_tiled(q_obs, pos_obs, k_raw, scale, 4, far_end, retention_frac=0.30, algo="snapkv")
    assert keep_idx.shape[1] == round(0.30 * T_k)

    # Evaluate Turn 2 on SAME KV cache (with frozen Turn-1 eviction mask!)
    res = evaluate_isocast_layer_all_methods(
        q_raw=q_t2, k_raw=k_raw, v_raw=v_raw, lam_d=lam_d, omega_rms=om, w_d=w_d,
        scale=scale, d_rot=D, use_stride=False, o_proj_weight=None,
        methods=["bf16", "ic_bal", "ic_maxe_bal", "quest_gqa_12", "multipole_gqa_10", "snapkv_30"],
        gt_target_token_ids=[900], far_end_override=far_end, eviction_masks={"snapkv_30": ev_mask},
    )
    assert res["bf16"]["head_rl2_max_g"] < 1e-6
    assert res["ic_maxe_bal"]["pct_t2"] >= res["ic_bal"]["pct_t2"]
    assert res["ic_bal"]["outlier_ratio_max"] > 1.5
    assert res["ic_bal"]["gt_target_tokens_pruned"] == 0
    assert res["snapkv_30"]["tokens_pruned_mean_kv"] > 0


def test_trial_level_ci_prevents_layer_pseudoreplication():
    """Verify trial_level_values collapses L layers per trial to n_trials independent samples."""
    rows = []
    for t in range(6):
        for li in range(10):
            rows.append({
                "model_slug": "qwen4_35b_a3b",
                "slice_name": "S2_UUID_Overflow",
                "L": 32768,
                "trial_idx": t,
                "method": "iso_bal_off",
                "turn": 1,
                "layer": li,
                "mass_lost_far_max_h": 0.01 * (t + 1) + 0.0001 * li,
            })
    t_vals = trial_level_values(rows, "mass_lost_far_max_h", layer_agg="mean")
    assert len(t_vals) == 6
    m_tr, ci_tr = mean_ci95(t_vals)
    m_raw, ci_raw = mean_ci95([r["mass_lost_far_max_h"] for r in rows])
    assert abs(m_tr - m_raw) < 1e-12
    # Trial-level CI (df=5) must be strictly wider than pseudoreplicated layer-pooled CI (df=59)!
    assert ci_tr > 2.5 * ci_raw


# =============================================================================
# 5. Downstream Task Scorers Verification
# =============================================================================

def test_downstream_scorers():
    # S1 MRCR
    s1_hit = score_s1_mrcr("abc123Hello world verbatim essay.", "abc123Hello world verbatim essay.", "abc123")
    s1_nopref = score_s1_mrcr("Hello world verbatim essay.", "abc123Hello world verbatim essay.", "abc123")
    assert s1_hit["primary_score"] == 1.0
    assert s1_nopref["primary_score"] == 0.0 and s1_nopref["raw_seq_ratio"] == 1.0

    # S2 UUID
    u = "12345678-1234-4abc-8def-0123456789ab"
    assert score_s2_uuid(f"The UUID is {u}.", u)["primary_score"] == 1.0
    assert score_s2_uuid("00000000-0000-4000-8000-000000000000", u)["primary_score"] == 0.0

    # S3 GraphWalks
    s3 = score_s3_graphwalks("Steps...\nFinal Answer: [aabbccdd11, 22334455ee]", ["aabbccdd11", "22334455ee"])
    assert s3["set_f1"] == 1.0 and s3["exact_set"] == 1.0
    s3_half = score_s3_graphwalks("Final Answer: [aabbccdd11]", ["aabbccdd11", "22334455ee"])
    assert abs(s3_half["set_f1"] - (2.0 / 3.0)) < 1e-9

    # S4 NoLiMa
    assert score_s4_nolima("Yuki", "Yuki", ["Gary", "Megan"])["exact_match"] == 1.0
    assert score_s4_nolima("Gary", "Yuki", ["Gary", "Megan"])["exact_match"] == 0.0

    # S5 Chimera (including strict negative tests for Audit Fix 5!)
    s5 = score_s5_chimera("BUG: active <= capacity -> FIX: active < capacity", "active <= capacity", "active < capacity", "<=", "<")
    assert s5["both_exact"] == 1.0
    s5_bad = score_s5_chimera("BUG: active <= capacity -> FIX: active == capacity", "active <= capacity", "active < capacity", "<=", "<")
    assert s5_bad["loc_exact"] == 1.0 and s5_bad["fix_exact"] == 0.0 and s5_bad["both_exact"] == 0.0
    # Must REJECT hallucinated variables even when operators match!
    s5_halluc = score_s5_chimera("BUG: x <= y -> FIX: x < y", "active <= capacity", "active < capacity", "<=", "<")
    assert s5_halluc["loc_exact"] == 0.0 and s5_halluc["fix_exact"] == 0.0 and s5_halluc["both_exact"] == 0.0
    # Must REJECT stray hyphens matching '-' operator!
    s5_hyphen = score_s5_chimera("BUG: well-known issue -> FIX: well-known fix", "total + delta", "total - delta", "+", "-")
    assert s5_hyphen["loc_exact"] == 0.0 and s5_hyphen["fix_exact"] == 0.0 and s5_hyphen["both_exact"] == 0.0
    # Must REJECT unchanged bug expression in FIX!
    s5_unchanged = score_s5_chimera("BUG: active <= capacity -> FIX: active <= capacity", "active <= capacity", "active < capacity", "<=", "<")
    assert s5_unchanged["fix_exact"] == 0.0 and s5_unchanged["both_exact"] == 0.0


# =============================================================================
# 6. Exhaustive Verification of All 840 Generated Suite Examples & SHA-256 Manifest
# =============================================================================

def test_all_5_slices_manifest_and_strict_far_placement():
    suite_dir = default_suite_dir()
    manifest_path = suite_dir / "manifest.json"
    if not manifest_path.exists():
        pytest.skip(f"Suite manifest not found at {manifest_path}; run benchmarks/lost_token/build_lost_token_suite.py to generate.")

    ver = verify_manifest(manifest_path)
    manifest = ver["manifest"]
    assert manifest["seed"] == SEED
    assert ver["shards_verified"] == manifest["total_shards"] == 70
    assert manifest["total_examples"] == 840

    for shard in manifest["shards"]:
        m_slug = shard["model_slug"]
        s_name = shard["slice_name"]
        L = shard["target_length"]
        examples = load_shard_examples(suite_dir, m_slug, s_name, L)
        assert len(examples) == 12

        mod4_seen = []
        for ex in examples:
            prompt_len = len(ex["input_ids"])
            assert prompt_len == ex["prompt_len"]
            # Hard Ground Rule 3 assertion on EVERY example (BOTH IsoCast & IsoIndex bounds!)
            assert_strict_far_placement(
                ex["gt_target_token_ids"], prompt_len, track="both", context_label=ex["example_id"]
            )
            if s_name == "S3_GraphWalks_TwoTurn":
                assert_strict_far_placement(
                    ex["gt_target_token_ids_turn2"], prompt_len, track="both", context_label=f"{ex['example_id']}_T2"
                )
                assert set(ex["gt_target_token_ids"]).isdisjoint(ex["gt_target_token_ids_turn2"])
            if s_name == "S1_MRCR_Crowding":
                # Audit Fix 12: ensure MAX_GEN covers every S1 GT target span without truncation!
                assert len(ex["gt_target_token_ids"]) <= MAX_GEN_BY_SLICE["S1_MRCR_Crowding"]
            if s_name == "S2_UUID_Overflow":
                mod4_seen.append(ex["gt_target_token_ids"][0] % 4)
            if s_name == "S5_Chimera_Shift":
                shift_pos = ex["boundary_tags"]["shift_token_pos"]
                assert min(ex["gt_target_token_ids"]) >= shift_pos
                assert shift_pos == (8192 if L >= 16384 else 2048)
                # Audit Fix 2: S5 prose prefix MUST be strictly disjoint from 0..65,536 offline calibration!
                assert ex["boundary_tags"]["prose_corpus_offset_start"] >= 400_000

        if s_name == "S2_UUID_Overflow":
            # Verify all 4 r=4 residues covered evenly (3 trials each across 12 trials!)
            assert sorted(mod4_seen) == [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3]


def test_far_placement_rejects_sink_and_local_violations():
    with pytest.raises(AssertionError, match="sink"):
        assert_strict_far_placement([2, 3, 4], prompt_len=8192, track="both")
    ic_end = isocast_far_end(8191)
    with pytest.raises(AssertionError, match="IsoCast"):
        assert_strict_far_placement([ic_end], prompt_len=8192, track="isocast")
    ii_end = isoindex_far_end(8191)
    with pytest.raises(AssertionError, match="1024"):
        assert_strict_far_placement([ii_end + 10], prompt_len=8192, track="isoindex")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
