"""
Comprehensive Verification Suite for Pure-CuTeDSL IsoCast v3 (`isocast_cutedsl.py`).

Validates all 10 SM120 pure-CuTeDSL kernels against the FP32 reference (`isometric_cascade_attn.py`),
exact FP32 attention, and cross-path invariants (contiguous vs paged, fused vs non-fused, eager vs CUDAGraph):
  1. `compute_sb0_gauge_v3_cutedsl` & `transform_exact_v3_cutedsl` (with/without q_sb0, partial RoPE d_rot < D,
     stride_m > 1, with/without signs_k, fused raw copy, T_ex=0 no-op) vs FP32 reference formulas.
  2. `pack_cells_v3_cutedsl`, `bisect_and_pack_v3_cutedsl`, `bisect_and_pack_paged_v3_cutedsl`,
     `init_paged_cells_v3_cutedsl`, `append_paged_cells_v3_cutedsl`, `PagedIsoCastPool.from_views/slice_view`,
     `cap_1cta_sm` (> 376 SBs), `prewarm_cutedsl_kernels` (contiguous vs paged bit-exactness + FP32 ref invariants).
  3. `cutedsl_v3_decode` & `cutedsl_v3_paged_decode` across D in {64, 128, 256}, G in {1, 4, 5, 8}, B in {1, 2},
     H_q=128 with omega_rms=None, M1 <= 32 & M1 > 32, all 4 presets (ceiling/accurate/balanced/fast),
     omega_rms, fused k_new_raw/v_new_raw, t_ex_dev, t_ex_override, k_loc_override, T_ex=0, out_buf,
     return_lse=True, record_tiers=True, shuffled physical pages, non-sequential k_ex_slot_ids,
     max_C=0, ragged C_b=0 mixed with C_b>0, empty (C_b=0, T_ex=0 -> lse=-1e30), and page-tiled p2_step=4.
  4. End-to-end streaming SB0 closure (T0=400 -> 650) and subsequent SB closure (T0=1665 -> 1675)
     via `isometric_cascade_forward` against FP32 reference, plus auto-registration and `use_cutedsl_backend`.
  5. Production `PagedIsoCastEngine` multi-turn prefill + ragged `decode_batch` parity vs exact FP32 attention.
  6. CUDAGraph capture & replay for BOTH `cutedsl_v3_decode` and `cutedsl_v3_paged_decode`.
  7. Pruned `tier == 0` cell softmax denominator mass & `return_lse` preservation (contig, paged,
     `page_tiled`, high `m_ref - mg`, and PyTorch reference `isometric_cascade_forward`).
"""
from __future__ import annotations

import copy
import math
import torch
import torch.nn.functional as F

import isometric_cascade_attn as ica
import isocast_cutedsl as icd
from paged_isocast_engine import PagedIsoCastEngine


@torch.no_grad()
def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.float(), b.float()
    return float((af - bf).norm() / bf.norm().clamp(min=1e-6))


@torch.no_grad()
def _min_head_cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a.float(), b.float(), dim=-1).min().item())


@torch.no_grad()
def _max_head_rl2(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.float(), b.float()
    return float(((af - bf).norm(dim=-1) / bf.norm(dim=-1).clamp(min=1e-6)).max().item())


@torch.no_grad()
def _assert_bit_exact(a: torch.Tensor, b: torch.Tensor, label: str) -> None:
    if not torch.equal(a, b):
        diff = (a.float() - b.float()).abs()
        max_abs = float(diff.max().item()) if diff.numel() > 0 else 0.0
        n_diff = int((a != b).sum().item())
        raise AssertionError(
            f"Bit-exactness mismatch on {label}: {n_diff}/{a.numel()} elements differ (max_abs={max_abs:.6e})"
        )


@torch.no_grad()
def _exact_fp32_attn_and_lse(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float):
    """q: [B, H_q, 1, D], k/v: [B, H_kv, T, D] -> out [B, 1, H_q, D], lse [B, H_q]."""
    H_q = q.shape[1]
    H_kv = k.shape[1]
    G = H_q // H_kv
    k_rep = k.repeat_interleave(G, dim=1).float() if G > 1 else k.float()
    v_rep = v.repeat_interleave(G, dim=1).float() if G > 1 else v.float()
    scores = torch.matmul(q.float(), k_rep.transpose(-1, -2)) * scale
    lse = torch.logsumexp(scores, dim=-1).squeeze(-1)
    w = torch.softmax(scores, dim=-1)
    out = torch.matmul(w, v_rep).transpose(1, 2)
    return out, lse


@torch.no_grad()
def test_gauge_and_transform_parity(dev: torch.device):
    print("[1/7] Testing compute_sb0_gauge_v3_cutedsl & transform_exact_v3_cutedsl vs FP32 reference...", flush=True)
    torch.manual_seed(11)
    for (B, H_kv, G, D, d_rot, stride_m, use_q) in [
        (1, 4, 4, 64, 64, 1, True),
        (2, 4, 8, 128, 128, 1, True),
        (1, 4, 4, 128, 64, 2, False),
        (2, 2, 4, 256, 64, 4, True),
    ]:
        signs = ica.get_rademacher(D, dev)
        k_sb0 = torch.randn((B, H_kv, 512, D), device=dev, dtype=torch.bfloat16) * 0.5
        q_sb0 = torch.randn((B, H_kv * G, 512, D), device=dev, dtype=torch.bfloat16) * 0.5 if use_q else None

        lam_dsl, sq_dsl, sk_dsl = icd.compute_sb0_gauge_v3_cutedsl(k_sb0, signs, q_sb0=q_sb0, d_rot=d_rot, stride_m=stride_m)
        assert torch.isfinite(lam_dsl).all() and torch.isfinite(sq_dsl).all() and torch.isfinite(sk_dsl).all()
        assert (lam_dsl > 0).all()
        # Dual-gauge exact isometry invariant: signs_q * signs_k == signs^2 == 1.0 (everywhere!)
        prod = sq_dsl * sk_dsl
        assert (prod - 1.0).abs().max().item() < 1e-5, f"Dual-gauge product drifted: max_err={(prod - 1.0).abs().max().item()}"
        # Verify against reference FP32 gauge formula (ica.compute_act_sb0_gauge)
        use_stride = (stride_m > 1)
        lam_ref = ica.compute_act_sb0_gauge(k_sb0, q_sb0=q_sb0, d_rot=d_rot)
        lam_perm = ica.stride_interleave(lam_ref) if use_stride else lam_ref
        sq_ref = signs.view(1, 1, D) * lam_perm
        sk_ref = signs.view(1, 1, D) / lam_perm
        assert _rel_l2(lam_dsl, lam_ref) < 2e-2, f"lam_d mismatch D={D}: rl2={_rel_l2(lam_dsl, lam_ref)}"
        assert _rel_l2(sq_dsl, sq_ref) < 2e-2, f"sq mismatch D={D}: rl2={_rel_l2(sq_dsl, sq_ref)}"
        assert _rel_l2(sk_dsl, sk_ref) < 2e-2, f"sk mismatch D={D}: rl2={_rel_l2(sk_dsl, sk_ref)}"

        for use_sk, use_raw in [(True, True), (False, False)]:
            T_ex = 19
            k_in = torch.randn((B, H_kv, T_ex, D), device=dev, dtype=torch.bfloat16) * 0.5
            v_in = torch.randn((B, H_kv, T_ex, D), device=dev, dtype=torch.bfloat16) * 0.5
            k_out_dsl = torch.zeros((B, H_kv, T_ex + 8, D), device=dev, dtype=torch.bfloat16)
            v_out_dsl = torch.zeros_like(k_out_dsl)
            k_raw_dsl = torch.zeros_like(k_out_dsl) if use_raw else None
            v_raw_dsl = torch.zeros_like(k_out_dsl) if use_raw else None

            icd.transform_exact_v3_cutedsl(
                k_in, v_in, signs, (sk_dsl if use_sk else None), k_out_dsl, v_out_dsl,
                out_tok_off=4, stride_m=stride_m, k_raw_out=k_raw_dsl, v_raw_out=v_raw_dsl, raw_tok_off=3,
            )
            # Reference FWHT transform: _rot_fwd applies stride_interleave (if use_stride), signs, and H_64
            k_scaled = (k_in.float() / lam_ref.unsqueeze(2)) if use_sk else k_in.float()
            k_ref = ica._rot_fwd(k_scaled, use_stride)
            v_ref = ica._rot_fwd(v_in.float(), use_stride)
            assert _max_head_rl2(k_out_dsl[:, :, 4 : 4 + T_ex], k_ref) < 1e-2
            assert _max_head_rl2(v_out_dsl[:, :, 4 : 4 + T_ex], v_ref) < 1e-2
            if use_raw:
                _assert_bit_exact(k_raw_dsl[:, :, 3 : 3 + T_ex], k_in, f"transform_exact.k_raw D={D}")
                _assert_bit_exact(v_raw_dsl[:, :, 3 : 3 + T_ex], v_in, f"transform_exact.v_raw D={D}")

        # T_ex == 0 no-op check
        k_empty = torch.empty((B, H_kv, 0, D), device=dev, dtype=torch.bfloat16)
        v_empty = torch.empty((B, H_kv, 0, D), device=dev, dtype=torch.bfloat16)
        k_sentinel = torch.full((B, H_kv, 4, D), 1.5, device=dev, dtype=torch.bfloat16)
        v_sentinel = torch.full((B, H_kv, 4, D), -1.5, device=dev, dtype=torch.bfloat16)
        icd.transform_exact_v3_cutedsl(k_empty, v_empty, signs, None, k_sentinel, v_sentinel, 0, stride_m)
        assert (k_sentinel == 1.5).all() and (v_sentinel == -1.5).all()
    print("  PASS: compute_sb0_gauge & transform_exact match FP32 reference & isometry invariants.")


@torch.no_grad()
def test_pack_and_bisect_parity(dev: torch.device):
    print("[2/7] Testing pack_cells, bisect_and_pack (contig/paged/cap_1cta), pool helpers...", flush=True)
    torch.manual_seed(23)
    cfg = ica.CascadeConfig()
    cfg.set_preset("balanced")

    icd.prewarm_cutedsl_kernels(dev, dims=(64, 128, 256), include_paged=True)

    for D, stride_m in [(64, 1), (128, 1), (128, 2), (256, 4)]:
        B, H_kv, far_span = 2, 2, 1024
        signs = ica.get_rademacher(D, dev)
        w_ph = ica.compute_phase_weights(None, D, 64 if stride_m > 1 else D, cfg, dev)
        k_far = torch.randn((B, H_kv, far_span, D), device=dev, dtype=torch.bfloat16) * 0.4
        v_far = torch.randn((B, H_kv, far_span, D), device=dev, dtype=torch.bfloat16) * 0.4
        lam_d, _, sk = icd.compute_sb0_gauge_v3_cutedsl(
            k_far[:, :, :512, :].contiguous(), signs, d_rot=64 if stride_m > 1 else D, stride_m=stride_m
        )

        # 2a. pack_cells_v3 (both fp32 and bf16 inputs produce identical planes on bf16-representable data,
        #     plus chained v_ref_state prev_sb_cnt > 0 and concat_cells_v3_cutedsl)
        kc = k_far.view(B, H_kv, 32, 32, D)
        vc = v_far.view(B, H_kv, 32, 32, D)
        c0_bf16 = icd.pack_cells_v3_cutedsl(kc[:, :, :16], vc[:, :, :16])
        c0_fp32 = icd.pack_cells_v3_cutedsl(kc[:, :, :16].float(), vc[:, :, :16].float())
        c1_bf16 = icd.pack_cells_v3_cutedsl(kc[:, :, 16:], vc[:, :, 16:], v_ref_state=c0_bf16["v_ref_state"])
        c1_fp32 = icd.pack_cells_v3_cutedsl(kc[:, :, 16:].float(), vc[:, :, 16:].float(), v_ref_state=c0_fp32["v_ref_state"])
        for tag, d_a, d_b in [("sb0", c0_bf16, c0_fp32), ("chained", c1_bf16, c1_fp32)]:
            for k in ("plane_p1", "plane_mo", "plane_v", "s_V", "plane_k_lsb", "cell_stats"):
                _assert_bit_exact(d_a[k], d_b[k], f"pack_cells[{tag}_bf16_vs_fp32].{k} D={D}")
            _assert_bit_exact(d_a["v_ref_state"][0], d_b["v_ref_state"][0], f"pack_cells[{tag}].v_ref D={D}")
            assert d_a["v_ref_state"][1] == d_b["v_ref_state"][1]
        cat_c = icd.concat_cells_v3_cutedsl(c0_bf16, c1_bf16)
        assert cat_c["plane_p1"].shape[2] == 32 and cat_c["v_ref_state"][1] == 2

        # 2b. bisect_and_pack_v3 (both full gauge+phase AND nogauge/nophase/lam_v=0.0)
        for mode_tag, use_g, use_ph, lv in [
            ("full", True, True, cfg.joint_kv_bisect_lam),
            ("nogauge_nophase", False, False, 0.0),
        ]:
            bp_dsl = icd.bisect_and_pack_v3_cutedsl(
                k_far, v_far, signs,
                lam_d=(lam_d if use_g else None), signs_k=(sk if use_g else None),
                w_d=(w_ph if use_ph else None), lam_v=lv, phase_cluster=use_ph, stride_m=stride_m,
            )
            assert torch.isfinite(bp_dsl["plane_mo"]).all() and torch.isfinite(bp_dsl["cell_stats"]).all()
            assert torch.isfinite(bp_dsl["v_ref_state"][0]).all() and bp_dsl["v_ref_state"][1] == 2

            # 2c. Direct-to-pool bisect_and_pack_paged_v3_cutedsl MUST be bit-exact with contiguous + write_packed_cells!
            pg_dsl = icd.bisect_and_pack_paged_v3_cutedsl(
                k_far, v_far, signs,
                lam_d=(lam_d if use_g else None), signs_k=(sk if use_g else None),
                w_d=(w_ph if use_ph else None), lam_v=lv, phase_cluster=use_ph, stride_m=stride_m,
            )
            assert pg_dsl["is_v3_paged"] and isinstance(pg_dsl["pool"], icd.PagedIsoCastPool)
            _assert_bit_exact(pg_dsl["v_ref_state"][0], bp_dsl["v_ref_state"][0], f"contig_vs_paged[{mode_tag}].v_ref D={D}")

            init_store = icd.init_paged_cells_v3_cutedsl(bp_dsl, extra_pages_per_req=2)
            assert isinstance(init_store["pool"], icd.PagedIsoCastPool)
            used_p = pg_dsl["used_pages"]
            for k in ("plane_p1", "plane_mo", "plane_v", "s_V", "plane_k_lsb", "cell_stats"):
                _assert_bit_exact(
                    getattr(pg_dsl["pool"], k)[:used_p],
                    getattr(init_store["pool"], k)[:used_p],
                    f"contig_vs_paged[{mode_tag}].{k} D={D}",
                )

            sv_pool = init_store["pool"].slice_view(0, 2)
            assert isinstance(sv_pool, icd.PagedIsoCastPool)
            fv_pool = icd.PagedIsoCastPool.from_views(
                sv_pool.plane_p1, sv_pool.cell_stats, sv_pool.plane_mo,
                sv_pool.plane_v, sv_pool.s_V, sv_pool.plane_k_lsb,
            )
            assert isinstance(fv_pool, icd.PagedIsoCastPool)

            # append_paged_cells_v3_cutedsl geometric growth check
            app_store = icd.append_paged_cells_v3_cutedsl(init_store, bp_dsl)
            assert app_store["num_sb"] == 4 and int(app_store["num_cells_dev"][0].item()) == 64

    # 2d. cap_1cta_sm > 376 SBs path (D=128, B=1, H_kv=8, 48 SBs -> 384 SBs > 376 -> smem=65536)
    D_cap, H_cap, n_sb_cap = 128, 8, 48
    signs_128 = ica.get_rademacher(D_cap, dev)
    w_ph_128 = ica.compute_phase_weights(None, D_cap, D_cap, cfg, dev)
    k_big = torch.randn((1, H_cap, n_sb_cap * 512, D_cap), device=dev, dtype=torch.bfloat16) * 0.4
    v_big = torch.randn((1, H_cap, n_sb_cap * 512, D_cap), device=dev, dtype=torch.bfloat16) * 0.4
    bp_big = icd.bisect_and_pack_v3_cutedsl(k_big, v_big, signs_128, w_d=w_ph_128, lam_v=0.75, phase_cluster=True)
    assert torch.isfinite(bp_big["plane_mo"]).all() and torch.isfinite(bp_big["cell_stats"]).all()
    assert bp_big["v_ref_state"][1] == n_sb_cap and torch.isfinite(bp_big["v_ref_state"][0]).all()
    print("  PASS: pack_cells, bisect_and_pack (contig/paged bit-exact, cap_1cta=384SB), and pool helpers passed.")


@torch.no_grad()
def test_decode_and_paged_decode_parity(dev: torch.device):
    print("[3/7] Testing cutedsl_v3_decode & cutedsl_v3_paged_decode (D=64/128/256, G=1/4/5/8, ragged, p2_step=4)...", flush=True)
    torch.manual_seed(37)
    cfg = ica.CascadeConfig()

    # 3a. Deterministic C=16, T_ex=0: contiguous vs paged MUST be bit-exact AND match exact FP32 attention tightly!
    for D, G, preset in [(64, 4, "balanced"), (128, 8, "accurate"), (256, 4, "ceiling")]:
        cfg.set_math_version("v3")
        cfg.set_preset(preset)
        H_kv = 2
        signs = ica.get_rademacher(D, dev)
        w_ph = ica.compute_phase_weights(None, D, D, cfg, dev)
        q = torch.randn((1, H_kv * G, 1, D), device=dev, dtype=torch.bfloat16) * 0.45
        k_sb = torch.randn((1, H_kv, 512, D), device=dev, dtype=torch.bfloat16) * 0.45
        v_sb = torch.randn((1, H_kv, 512, D), device=dev, dtype=torch.bfloat16) * 0.45
        k_sb[:, :, 17, :] = q[:, ::G, 0, :] * 2.5
        lam_d, s_q, s_k = icd.compute_sb0_gauge_v3_cutedsl(k_sb, signs, d_rot=D, stride_m=1)
        cells = icd.bisect_and_pack_v3_cutedsl(k_sb, v_sb, signs, lam_d=lam_d, signs_k=s_k, w_d=w_ph)
        pg_cells = icd.init_paged_cells_v3_cutedsl(cells, extra_pages_per_req=1)
        k_ex0 = torch.empty((1, H_kv, 0, D), device=dev, dtype=torch.bfloat16)
        v_ex0 = torch.empty((1, H_kv, 0, D), device=dev, dtype=torch.bfloat16)
        tex0 = torch.zeros((1,), device=dev, dtype=torch.int32)

        o_c, lse_c = icd.cutedsl_v3_decode(
            q, k_ex0, v_ex0, cells, 16, signs, cfg,
            signs_q=s_q, signs_k=s_k, record_tiers=True, return_lse=True,
        )
        tf_c = icd.get_last_tier_fractions()
        o_p, lse_p = icd.cutedsl_v3_paged_decode(
            q, k_ex0, v_ex0, pg_cells["pool"], pg_cells["page_table"], pg_cells["num_cells_dev"], tex0, 16,
            signs, cfg, signs_q=s_q, signs_k=s_k, record_tiers=True, return_lse=True,
        )
        tf_p = icd.get_last_tier_fractions()
        _assert_bit_exact(o_p, o_c, f"contig_vs_paged(C=16,T_ex=0).out D={D} G={G} {preset}")
        _assert_bit_exact(lse_p, lse_c, f"contig_vs_paged(C=16,T_ex=0).lse D={D} G={G} {preset}")
        assert tf_c == tf_p and abs(sum(tf_c) - 100.0) < 1e-4

        o_exact, lse_exact = _exact_fp32_attn_and_lse(q, k_sb, v_sb, D ** -0.5)
        cos_min = 0.99 if preset == "ceiling" else 0.97
        assert _min_head_cos(o_c, o_exact) >= cos_min, f"FP32 exact parity D={D} G={G} {preset}: cos={_min_head_cos(o_c, o_exact)}"
        assert torch.isfinite(lse_c).all()
        if preset == "ceiling":
            assert (lse_c - lse_exact).abs().max().item() < 0.25, f"ceiling lse err={(lse_c - lse_exact).abs().max().item()}"

    # 3b. Multi-wave decode & paged decode across D=64/128/256, G=1/4/5/8, B=1/2, H_q=128 w/ omega_rms=None, all presets
    for (B, H_kv, G, D, d_rot, preset, use_om, force_m1_big) in [
        (1, 4, 4, 64, 64, "balanced", False, False),
        (1, 4, 1, 128, 128, "accurate", True, False),
        (2, 4, 5, 128, 64, "balanced", True, False),
        (1, 16, 8, 128, 128, "ceiling", False, True),   # H_q=128 > 64 with omega_rms=None + M1=40 (BS=256 reducer)
        (1, 2, 8, 256, 64, "fast", True, False),
    ]:
        cfg.set_math_version("v3")
        cfg.set_preset(preset)
        H_q = H_kv * G
        stride_m = (D // 64) if ica.should_use_stride(D, d_rot, cfg) else 1
        signs = ica.get_rademacher(D, dev)
        w_ph = ica.compute_phase_weights(None, D, d_rot, cfg, dev)

        T_far = 1536  # 3 SBs = 48 cells
        T_ex = 135
        T_tot = 4 + T_far + (T_ex - 4)
        q = torch.randn((B, H_q, 1, D), device=dev, dtype=torch.bfloat16) * 0.45
        k_full = torch.randn((B, H_kv, T_tot, D), device=dev, dtype=torch.bfloat16) * 0.45
        v_full = torch.randn((B, H_kv, T_tot, D), device=dev, dtype=torch.bfloat16) * 0.45
        k_full[:, :, :4, :] *= 2.0
        k_full[:, :, 50, :] = q[:, ::G, 0, :] * 2.5

        lam_d, s_q, s_k = icd.compute_sb0_gauge_v3_cutedsl(
            k_full[:, :, 4:516, :].contiguous(), signs, d_rot=d_rot, stride_m=stride_m
        )
        om = (torch.rand(H_kv, G, device=dev, dtype=torch.float32) * 0.6 + 0.7).contiguous() if use_om else None
        cells = icd.bisect_and_pack_v3_cutedsl(
            k_full[:, :, 4 : 4 + T_far, :].contiguous(),
            v_full[:, :, 4 : 4 + T_far, :].contiguous(),
            signs, lam_d=lam_d, signs_k=s_k, w_d=w_ph,
            lam_v=cfg.joint_kv_bisect_lam, phase_cluster=True, stride_m=stride_m,
        )
        k_ex = torch.empty((B, H_kv, T_ex + 8, D), device=dev, dtype=torch.bfloat16)
        v_ex = torch.empty((B, H_kv, T_ex + 8, D), device=dev, dtype=torch.bfloat16)
        icd.transform_exact_v3_cutedsl(k_full[:, :, :4, :].contiguous(), v_full[:, :, :4, :].contiguous(), signs, s_k, k_ex, v_ex, 0, stride_m)
        icd.transform_exact_v3_cutedsl(k_full[:, :, 4 + T_far :, :].contiguous(), v_full[:, :, 4 + T_far :, :].contiguous(), signs, s_k, k_ex, v_ex, 4, stride_m)

        m_ov = 40 if force_m1_big else None
        k_ov = 2 if (D == 128 and G == 5) else None
        t_ex_dev_t = torch.full((B,), T_ex, device=dev, dtype=torch.int32) if (D == 128 and G == 5) else None
        out_b = torch.empty((B, 1, H_q, D), device=dev, dtype=torch.bfloat16)

        o_dsl, lse_dsl = icd.cutedsl_v3_decode(
            q, k_ex, v_ex, cells, T_far // 32, signs, cfg,
            signs_q=s_q, signs_k=s_k, omega_rms=om, stride_m=stride_m,
            t_ex_dev=t_ex_dev_t, t_ex_override=T_ex, m_splits_override=m_ov, k_loc_override=k_ov,
            record_tiers=True, out_buf=out_b, return_lse=True,
        )
        assert o_dsl.data_ptr() == out_b.data_ptr()
        tf_dsl = icd.get_last_tier_fractions()
        assert abs(sum(tf_dsl) - 100.0) < 1e-4

        o_exact, lse_exact = _exact_fp32_attn_and_lse(q, k_full, v_full, D ** -0.5)
        cos_ex = _min_head_cos(o_dsl, o_exact)
        cos_gate = 0.99 if preset in ("ceiling", "accurate") else 0.95
        assert cos_ex >= cos_gate, f"Decode vs exact FP32 D={D} G={G} preset={preset}: cos={cos_ex:.6f}"
        assert torch.isfinite(lse_dsl).all()
        if preset == "ceiling":
            assert (lse_dsl - lse_exact).abs().max().item() < 0.25, f"ceiling lse err={(lse_dsl - lse_exact).abs().max().item()}"

        # Non-paged fused k_new_raw/v_new_raw decode check (poison last slot first!)
        k_ex_kn = k_ex[:, :, :T_ex, :].clone()
        v_ex_kn = v_ex[:, :, :T_ex, :].clone()
        k_ex_kn[:, :, T_ex - 1, :].fill_(77.0)
        v_ex_kn[:, :, T_ex - 1, :].fill_(77.0)
        o_kn, lse_kn = icd.cutedsl_v3_decode(
            q, k_ex_kn, v_ex_kn, cells, T_far // 32, signs, cfg,
            k_new_raw=k_full[:, :, -1:, :].contiguous(),
            v_new_raw=v_full[:, :, -1:, :].contiguous(),
            signs_q=s_q, signs_k=s_k, omega_rms=om, stride_m=stride_m,
            m_splits_override=m_ov, k_loc_override=k_ov, return_lse=True,
        )
        assert _min_head_cos(o_kn, o_dsl) >= 0.99999 and (lse_kn - lse_dsl).abs().max().item() <= 5e-4

        # Paged decode with shuffled physical pages + non-sequential k_ex_slot_ids + fused k_new_raw + record_tiers
        pool = icd.PagedIsoCastPool(10, H_kv, D, dev, allow_grow=False)
        pt_rows = []
        for bi in range(B):
            pids = [9 - 3 * bi, 8 - 3 * bi, 7 - 3 * bi]
            pool.write_packed_cells(cells, pids, batch_idx=bi)
            pt_rows.append(pids)
        pt = torch.tensor(pt_rows, device=dev, dtype=torch.int32)
        nc = torch.full((B,), T_far // 32, device=dev, dtype=torch.int32)
        tex = torch.full((B,), T_ex, device=dev, dtype=torch.int32)
        slots = [5, 2][:B]
        k_ex_p = torch.randn((7, H_kv, T_ex + 8, D), device=dev, dtype=torch.bfloat16) * 5.0
        v_ex_p = torch.randn((7, H_kv, T_ex + 8, D), device=dev, dtype=torch.bfloat16) * 5.0
        sq_p = torch.randn((7, H_kv, D), device=dev, dtype=torch.float32) * 5.0
        sk_p = torch.randn((7, H_kv, D), device=dev, dtype=torch.float32) * 5.0
        for bi, sid in enumerate(slots):
            k_ex_p[sid, :, :T_ex, :].copy_(k_ex[bi, :, :T_ex, :])
            v_ex_p[sid, :, :T_ex, :].copy_(v_ex[bi, :, :T_ex, :])
            k_ex_p[sid, :, T_ex - 1, :].fill_(77.0)
            v_ex_p[sid, :, T_ex - 1, :].fill_(77.0)
            sq_p[sid].copy_(s_q[bi])
            sk_p[sid].copy_(s_k[bi])
        sl_t = torch.tensor(slots, device=dev, dtype=torch.int32)

        o_pg, lse_pg = icd.cutedsl_v3_paged_decode(
            q, k_ex_p[:, :, :T_ex, :], v_ex_p[:, :, :T_ex, :],
            pool, pt, nc, tex, T_far // 32, signs, cfg,
            k_new_raw=k_full[:, :, -1:, :].contiguous(),
            v_new_raw=v_full[:, :, -1:, :].contiguous(),
            signs_q=sq_p, signs_k=sk_p, omega_rms=om, stride_m=stride_m,
            m_splits_override=m_ov, k_ex_slot_ids=sl_t, record_tiers=True, return_lse=True,
        )
        assert _min_head_cos(o_pg, o_dsl) >= 0.99999 and (lse_pg - lse_dsl).abs().max().item() <= 5e-4
        assert icd.get_last_tier_fractions() == tf_dsl

    # 3c. Ragged edge cases: C_b=16 mixed with C_b=0 (exact-only) and empty (C_b=0, T_ex=0), plus max_C=0
    H_kv, G, D = 4, 4, 128
    cfg.set_preset("balanced")
    signs = ica.get_rademacher(D, dev)
    w_ph = ica.compute_phase_weights(None, D, D, cfg, dev)
    pool = icd.PagedIsoCastPool(4, H_kv, D, dev, allow_grow=False)
    k_p2 = torch.randn((1, H_kv, 512, D), device=dev, dtype=torch.bfloat16) * 0.4
    v_p2 = torch.randn((1, H_kv, 512, D), device=dev, dtype=torch.bfloat16) * 0.4
    pool.pack_into_pages(k_p2, v_p2, signs, [2], w_d=w_ph, stride_m=1)
    q3 = torch.randn((3, H_kv * G, 1, D), device=dev, dtype=torch.bfloat16) * 0.4
    k_b1 = torch.randn((1, H_kv, 32, D), device=dev, dtype=torch.bfloat16) * 0.4
    v_b1 = torch.randn((1, H_kv, 32, D), device=dev, dtype=torch.bfloat16) * 0.4
    k_ex_p = torch.zeros((4, H_kv, 32, D), device=dev, dtype=torch.bfloat16)
    v_ex_p = torch.zeros((4, H_kv, 32, D), device=dev, dtype=torch.bfloat16)
    icd.transform_exact_v3_cutedsl(k_b1, v_b1, signs, None, k_ex_p[1:2], v_ex_p[1:2], 0, 1)
    icd.transform_exact_v3_cutedsl(k_b1, v_b1, signs, None, k_ex_p[3:4], v_ex_p[3:4], 0, 1)

    pt3 = torch.tensor([[2], [0], [0]], device=dev, dtype=torch.int32)
    nc3 = torch.tensor([16, 0, 0], device=dev, dtype=torch.int32)
    tx3 = torch.tensor([32, 32, 0], device=dev, dtype=torch.int32)
    sl3 = torch.tensor([3, 1, 0], device=dev, dtype=torch.int32)

    o3, lse3 = icd.cutedsl_v3_paged_decode(
        q3, k_ex_p, v_ex_p, pool, pt3, nc3, tx3, 16, signs, cfg, stride_m=1, k_ex_slot_ids=sl3, return_lse=True,
    )
    assert torch.isfinite(o3).all() and torch.isfinite(lse3).all()
    assert (lse3[2] == -1e30).all() and (o3[2] == 0.0).all()
    o_b1_ex, lse_b1_ex = _exact_fp32_attn_and_lse(q3[1:2], k_b1, v_b1, D ** -0.5)
    assert _max_head_rl2(o3[1:2], o_b1_ex) < 1e-2 and (lse3[1:2] - lse_b1_ex).abs().max().item() < 1e-2

    # max_C == 0 exact-only paged decode
    nc0 = torch.zeros((3,), device=dev, dtype=torch.int32)
    o0, lse0 = icd.cutedsl_v3_paged_decode(
        q3, k_ex_p, v_ex_p, pool, pt3, nc0, tx3, 0, signs, cfg, stride_m=1, k_ex_slot_ids=sl3, return_lse=True,
    )
    assert (lse0[2] == -1e30).all() and (o0[2] == 0.0).all()
    _assert_bit_exact(o0[1], o3[1], "paged_decode(max_C=0 vs ragged C_b=0).out")
    _assert_bit_exact(lse0[1], lse3[1], "paged_decode(max_C=0 vs ragged C_b=0).lse")

    # 3d. Page-tiled p2_step=4 path (B=256, H_kv=8 => BH=2048 >= p2_wave, C=16, ragged C_b=0/1/11/15/16)
    B_pg4, H_kv4, G4, D4 = 256, 8, 4, 128
    q_pg4 = torch.randn((B_pg4, H_kv4 * G4, 1, D4), device=dev, dtype=torch.bfloat16) * 0.5
    k_sb4 = torch.randn((2, H_kv4, 512, D4), device=dev, dtype=torch.bfloat16) * 0.45
    v_sb4 = torch.randn((2, H_kv4, 512, D4), device=dev, dtype=torch.bfloat16) * 0.45
    k_sb4[:, :, 0:32, :] = q_pg4[:2, ::G4, 0, :].unsqueeze(2) * 1.5
    c2 = icd.bisect_and_pack_v3_cutedsl(k_sb4, v_sb4, signs, w_d=w_ph)
    pool4 = icd.PagedIsoCastPool(4, H_kv4, D4, dev, allow_grow=False)
    pool4.write_packed_cells(c2, [3], batch_idx=0)
    pool4.write_packed_cells(c2, [1], batch_idx=1)
    pt4 = torch.where((torch.arange(B_pg4, device=dev) % 2) == 0, 3, 1).to(torch.int32).view(B_pg4, 1).contiguous()
    nc4 = torch.full((B_pg4,), 16, device=dev, dtype=torch.int32)
    nc4[0], nc4[1], nc4[2], nc4[3] = 0, 1, 11, 15
    tex4 = torch.zeros((B_pg4,), device=dev, dtype=torch.int32)
    k_ex4 = torch.empty((B_pg4, H_kv4, 0, D4), device=dev, dtype=torch.bfloat16)
    v_ex4 = torch.empty((B_pg4, H_kv4, 0, D4), device=dev, dtype=torch.bfloat16)
    o_pg4, lse_pg4 = icd.cutedsl_v3_paged_decode(
        q_pg4, k_ex4, v_ex4, pool4, pt4, nc4, tex4, 16, signs, cfg, return_lse=True,
    )
    assert torch.isfinite(o_pg4).all() and torch.isfinite(lse_pg4).all()
    assert (lse_pg4[0] == -1e30).all() and (o_pg4[0] == 0.0).all()
    # Row 4 (C_b=16, page 3) must be bit-exact with single-request p2_step=1 decode!
    o_pg1, lse_pg1 = icd.cutedsl_v3_paged_decode(
        q_pg4[4:5], k_ex4[4:5], v_ex4[4:5], pool4, pt4[4:5], nc4[4:5], tex4[4:5], 16, signs, cfg, return_lse=True,
    )
    _assert_bit_exact(o_pg4[4:5], o_pg1, "p2_step=4_vs_p2_step=1.out")
    _assert_bit_exact(lse_pg4[4:5], lse_pg1, "p2_step=4_vs_p2_step=1.lse")
    print("  PASS: Contiguous & paged decode (incl. bit-exact C=16, H_q=128, max_C=0, ragged, p2_step=4) passed.")


@torch.no_grad()
def test_streaming_fp32_reference_parity(dev: torch.device):
    print("[4/7] Testing streaming SB0 & SB closure + auto-registration & use_cutedsl_backend...", flush=True)
    torch.manual_seed(55)

    class DummyMod(torch.nn.Module):
        is_causal = True
        training = False

    # Verify importing isocast_cutedsl auto-registered pure-CuTeDSL in isometric_cascade_attn
    assert ica._CUDA_V3_DECODE_FN is icd.cutedsl_v3_decode
    assert ica.CFG.use_cuda_v3 is True

    # Verify use_cutedsl_backend restores cleanly on normal and exception exit
    orig_use_cuda_v3 = ica.CFG.use_cuda_v3
    ica.CFG.use_cuda_v3 = False
    with icd.use_cutedsl_backend():
        assert ica.CFG.use_cuda_v3 is True
        assert ica._CUDA_V3_DECODE_FN is icd.cutedsl_v3_decode
    assert ica.CFG.use_cuda_v3 is False
    try:
        with icd.use_cutedsl_backend():
            raise RuntimeError("intentional_restore_test")
    except RuntimeError as exc:
        assert "intentional_restore_test" in str(exc)
    assert ica.CFG.use_cuda_v3 is False
    ica.CFG.use_cuda_v3 = orig_use_cuda_v3

    saved_cfg = copy.deepcopy(ica.CFG.__dict__)
    try:
        for D, H_q, H_kv, d_rot, T0, T_tot in [
            (128, 16, 4, 128, 400, 650),
            (256, 8, 2, 64, 400, 650),
            (128, 16, 4, 128, 1665, 1675),  # crosses SB boundary with prev_sb_cnt > 0 (append_paged_cells)
        ]:
            mod_ref = DummyMod()
            mod_dsl = DummyMod()
            if d_rot < D:
                mod_ref.rotary_ndims = d_rot
                mod_dsl.rotary_ndims = d_rot
            q_all = torch.randn((1, H_q, T_tot, D), device=dev, dtype=torch.bfloat16) * 0.45
            k_all = torch.randn((1, H_kv, T_tot, D), device=dev, dtype=torch.bfloat16) * 0.45
            v_all = torch.randn((1, H_kv, T_tot, D), device=dev, dtype=torch.bfloat16) * 0.45

            ica.CFG.set_math_version("v3")
            ica.CFG.set_preset("balanced")
            ica.CFG.use_cuda_v3 = False
            ica.CFG.q_tile_size = 1
            out_ref, _ = ica.isometric_cascade_forward(mod_ref, q_all, k_all, v_all, None, use_cache=False)

            with icd.use_cutedsl_backend():
                ica.CFG.fast_prefill = True
                ica.clear_cascade_cache(mod_dsl)
                _ = ica.isometric_cascade_forward(mod_dsl, q_all[:, :, :T0], k_all[:, :, :T0], v_all[:, :, :T0], None, use_cache=True)
                for t in range(T0, T_tot):
                    out_dsl, _ = ica.isometric_cascade_forward(
                        mod_dsl, q_all[:, :, t : t + 1], k_all[:, :, : t + 1], v_all[:, :, : t + 1], None, use_cache=True
                    )

            cos_dsl_ref = _min_head_cos(out_dsl, out_ref[:, -1:, :, :])
            rl2_dsl_ref = _max_head_rl2(out_dsl, out_ref[:, -1:, :, :])
            assert cos_dsl_ref >= 0.99 and rl2_dsl_ref <= 0.15, (
                f"Streaming vs FP32 ref T0={T0}->{T_tot} D={D}: cos={cos_dsl_ref:.6f} rl2={rl2_dsl_ref:.5f}"
            )
    finally:
        ica.CFG.__dict__.clear()
        ica.CFG.__dict__.update(saved_cfg)
    print("  PASS: Streaming SB0 & SB closure match FP32 reference and context manager restores cleanly.")


@torch.no_grad()
def test_paged_engine_e2e_cutedsl(dev: torch.device):
    print("[5/7] Testing PagedIsoCastEngine multi-turn prefill + ragged decode_batch vs exact FP32 attention...", flush=True)
    torch.manual_seed(77)
    cfg = ica.CascadeConfig()
    cfg.set_preset("balanced")

    L1, L2, L_short = 700, 120, 300
    toks1 = list(range(100, 100 + L1))
    toks2 = list(range(100 + L1, 100 + L1 + L2))
    toks_s = list(range(5000, 5000 + L_short))

    q1 = torch.randn((2, 1, 16, L1, 128), device=dev, dtype=torch.bfloat16) * 0.4
    k1 = torch.randn((2, 1, 4, L1, 128), device=dev, dtype=torch.bfloat16) * 0.4
    v1 = torch.randn((2, 1, 4, L1, 128), device=dev, dtype=torch.bfloat16) * 0.4
    q2 = torch.randn((2, 1, 16, L2, 128), device=dev, dtype=torch.bfloat16) * 0.4
    k2 = torch.randn((2, 1, 4, L2, 128), device=dev, dtype=torch.bfloat16) * 0.4
    v2 = torch.randn((2, 1, 4, L2, 128), device=dev, dtype=torch.bfloat16) * 0.4
    qs = torch.randn((2, 1, 16, L_short, 128), device=dev, dtype=torch.bfloat16) * 0.4
    ks = torch.randn((2, 1, 4, L_short, 128), device=dev, dtype=torch.bfloat16) * 0.4
    vs = torch.randn((2, 1, 4, L_short, 128), device=dev, dtype=torch.bfloat16) * 0.4
    qd = torch.randn((2, 2, 16, 1, 128), device=dev, dtype=torch.bfloat16) * 0.4
    kd = torch.randn((2, 2, 4, 1, 128), device=dev, dtype=torch.bfloat16) * 0.4
    vd = torch.randn((2, 2, 4, 1, 128), device=dev, dtype=torch.bfloat16) * 0.4

    eng = PagedIsoCastEngine(num_layers=2, H_q=16, H_kv=4, D=128, device=dev, cfg=cfg, num_pages=16, max_active_seqs=4)
    for l in range(2):
        _ = eng.prefill_chunk(l, "r0", toks1, q1[l], k1[l], v1[l])
    for l in range(2):
        _ = eng.prefill_chunk(l, "r0", toks2, q2[l], k2[l], v2[l])
    for l in range(2):
        _ = eng.prefill_chunk(l, "r1", toks_s, qs[l], ks[l], vs[l])
    o_dec = []
    for l in range(2):
        o_dec.append(eng.decode_batch(l, ["r0", "r1"], [9999, 9998], qd[l], kd[l], vd[l]))
    eng.release_request("r0")
    eng.release_request("r1")

    for l in range(2):
        k_r0 = torch.cat([k1[l], k2[l], kd[l, 0:1]], dim=2)
        v_r0 = torch.cat([v1[l], v2[l], vd[l, 0:1]], dim=2)
        o_r0_ex, _ = _exact_fp32_attn_and_lse(qd[l, 0:1], k_r0, v_r0, 128 ** -0.5)
        k_r1 = torch.cat([ks[l], kd[l, 1:2]], dim=2)
        v_r1 = torch.cat([vs[l], vd[l, 1:2]], dim=2)
        o_r1_ex, _ = _exact_fp32_attn_and_lse(qd[l, 1:2], k_r1, v_r1, 128 ** -0.5)
        assert _min_head_cos(o_dec[l][0:1], o_r0_ex) >= 0.97
        assert _min_head_cos(o_dec[l][1:2], o_r1_ex) >= 0.9999 and _max_head_rl2(o_dec[l][1:2], o_r1_ex) < 1e-2
    print("  PASS: PagedIsoCastEngine prefill + ragged decode_batch matches exact FP32 attention.")


@torch.no_grad()
def test_cudagraph_capture(dev: torch.device):
    print("[6/7] Testing CUDAGraph capture & replay for BOTH cutedsl_v3_decode & cutedsl_v3_paged_decode...", flush=True)
    torch.manual_seed(91)
    B, H_kv, G, D = 1, 4, 4, 128
    H_q = H_kv * G
    cfg = ica.CascadeConfig()
    cfg.set_preset("balanced")
    signs = ica.get_rademacher(D, dev)
    w_ph = ica.compute_phase_weights(None, D, D, cfg, dev)

    icd.prewarm_cutedsl_kernels(dev, dims=(D,), include_paged=True)

    q = torch.randn((B, H_q, 1, D), device=dev, dtype=torch.bfloat16) * 0.4
    k_far = torch.randn((B, H_kv, 1024, D), device=dev, dtype=torch.bfloat16) * 0.4
    v_far = torch.randn((B, H_kv, 1024, D), device=dev, dtype=torch.bfloat16) * 0.4
    k_ex = torch.randn((B, H_kv, 64, D), device=dev, dtype=torch.bfloat16) * 0.4
    v_ex = torch.randn((B, H_kv, 64, D), device=dev, dtype=torch.bfloat16) * 0.4
    cells = icd.bisect_and_pack_v3_cutedsl(k_far, v_far, signs, w_d=w_ph)
    out_buf = torch.empty((B, 1, H_q, D), device=dev, dtype=torch.bfloat16)

    # 6a. Contiguous decode CUDAGraph
    o_eager = icd.cutedsl_v3_decode(q, k_ex, v_ex, cells, 32, signs, cfg, out_buf=out_buf.clone())
    torch.cuda.synchronize(dev)
    g1 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g1):
        icd.cutedsl_v3_decode(q, k_ex, v_ex, cells, 32, signs, cfg, out_buf=out_buf)
    out_buf.zero_()
    g1.replay()
    torch.cuda.synchronize(dev)
    assert _min_head_cos(out_buf, o_eager) >= 0.99999 and _max_head_rl2(out_buf, o_eager) <= 1e-3

    # 6b. Paged decode CUDAGraph
    pg = icd.bisect_and_pack_paged_v3_cutedsl(k_far, v_far, signs, w_d=w_ph)
    t_ex_dev = torch.tensor([64], device=dev, dtype=torch.int32)
    out_buf_p = torch.empty((B, 1, H_q, D), device=dev, dtype=torch.bfloat16)
    o_pg_eager = icd.cutedsl_v3_paged_decode(
        q, k_ex, v_ex, pg["pool"], pg["page_table"], pg["num_cells_dev"], t_ex_dev,
        32, signs, cfg, out_buf=out_buf_p.clone(),
    )
    torch.cuda.synchronize(dev)
    g2 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g2):
        icd.cutedsl_v3_paged_decode(
            q, k_ex, v_ex, pg["pool"], pg["page_table"], pg["num_cells_dev"], t_ex_dev,
            32, signs, cfg, out_buf=out_buf_p,
        )
    out_buf_p.zero_()
    g2.replay()
    torch.cuda.synchronize(dev)
    assert _min_head_cos(out_buf_p, o_pg_eager) >= 0.99999 and _max_head_rl2(out_buf_p, o_pg_eager) <= 1e-3
    print("  PASS: CUDAGraph capture & replay verified for both contiguous and paged decode.")


@torch.no_grad()
def test_pruned_cell_denominator_mass(dev: torch.device):
    """Regression test: pruned tier==0 cells must retain Pass-1 coarse softmax denominator mass."""
    print("[7/7] Testing tier==0 pruned-cell denominator mass preservation (contig, paged, page_tiled, high m_ref-mg, PyTorch ref)...", flush=True)
    B, H_kv, G, D = 1, 1, 4, 128
    H_q = H_kv * G
    T_far, T_loc, C = 128, 128, 4
    signs = torch.ones((D,), device=dev, dtype=torch.float32)

    def _rot64(x: torch.Tensor) -> torch.Tensor:
        h = (x.float() * signs).reshape(-1, 64)
        st = 1
        while st < 64:
            h = h.view(-1, 64 // (2 * st), 2, st)
            h = torch.stack([h[:, :, 0, :] + h[:, :, 1, :], h[:, :, 0, :] - h[:, :, 1, :]], dim=2).reshape(-1, 64)
            st *= 2
        return (h / 8.0).reshape(x.shape).to(torch.bfloat16).contiguous()

    Q = torch.zeros((B, H_q, 1, D), device=dev, dtype=torch.bfloat16)
    K_far = torch.zeros((B, H_kv, C, 32, D), device=dev, dtype=torch.bfloat16)
    V_far = torch.zeros((B, H_kv, C, 32, D), device=dev, dtype=torch.bfloat16)
    V_far[:, :, 1:, :, 0] = 1.0  # cell 0 has V=0 (pruned at eps=0.10), cells 1..3 have V=e0
    K_loc = torch.zeros((B, H_kv, T_loc, D), device=dev, dtype=torch.bfloat16)
    V_loc = torch.zeros((B, H_kv, T_loc, D), device=dev, dtype=torch.bfloat16)
    V_loc[:, :, :, 0] = 1.0

    K_far_g, V_far_g = _rot64(K_far), _rot64(V_far)
    K_loc_g, V_loc_g = _rot64(K_loc), _rot64(V_loc)
    cells = icd.pack_cells_v3_cutedsl(K_far_g, V_far_g, cells_per_sb=C)
    expected_out = torch.zeros((B, 1, H_q, D), device=dev, dtype=torch.float32)
    expected_out[:, :, :, 0] = 224.0 / 256.0  # 0.875
    expected_lse = math.log(256.0)

    # 7a. Contiguous decode at eps=0.0 and eps=0.10
    for eps_val in (0.0, 0.10):
        cfg = ica.CascadeConfig(eps=eps_val)
        out, lse = icd.cutedsl_v3_decode(
            Q, K_loc_g, V_loc_g, cells, C, signs, cfg, record_tiers=True, return_lse=True,
        )
        rel_err = (out.float() - expected_out).norm().item() / expected_out.norm().item()
        lse_err = (lse.float() - expected_lse).abs().max().item()
        tf = icd.get_last_tier_fractions()
        assert rel_err < 1e-4 and lse_err < 1e-3, f"Contig eps={eps_val}: rel_err={rel_err}, lse_err={lse_err}"
        if eps_val > 0.0:
            assert tf[0] == 25.0, f"Expected 25% pruned at eps={eps_val}, got {tf}"

    # 7b. Paged decode (page_tiled=False)
    pool1 = icd.PagedIsoCastPool(num_pages=1, H_kv=H_kv, D=D, device=dev)
    pool1.plane_p1[0, 0, :C].copy_(cells["plane_p1"][0, 0])
    pool1.cell_stats[0, 0, :C].copy_(cells["cell_stats"][0, 0])
    pool1.plane_mo[0, 0, :C].copy_(cells["plane_mo"][0, 0])
    pool1.plane_v[0, 0, :C].copy_(cells["plane_v"][0, 0])
    pool1.s_V[0, 0, :C].copy_(cells["s_V"][0, 0])
    pool1.plane_k_lsb[0, 0, :C].copy_(cells["plane_k_lsb"][0, 0])
    cfg10 = ica.CascadeConfig(eps=0.10)
    out_p1, lse_p1 = icd.cutedsl_v3_paged_decode(
        Q, K_loc_g, V_loc_g, pool1,
        torch.zeros((1, 1), device=dev, dtype=torch.int32),
        torch.full((1,), C, device=dev, dtype=torch.int32),
        torch.full((1,), T_loc, device=dev, dtype=torch.int32),
        C, signs, cfg10, record_tiers=True, return_lse=True,
    )
    assert (out_p1.float() - expected_out).norm().item() / expected_out.norm().item() < 1e-4
    assert (lse_p1.float() - expected_lse).abs().max().item() < 1e-3
    assert icd.get_last_tier_fractions()[0] == 25.0

    # 7c. Paged decode (page_tiled=True: BH * pages >= 5 * 8 * SMs, hardware-independent)
    B_pt, H_kv_pt, G_pt = 8, 8, 4
    num_sms = icd._get_sm_count(dev.index if dev.index is not None else torch.cuda.current_device())
    pages_pt = max(128, (5 * 8 * num_sms + (B_pt * H_kv_pt) - 1) // (B_pt * H_kv_pt))
    C_pt = pages_pt * 16
    K_pr = torch.zeros((1, H_kv_pt, 16, 32, D), device=dev, dtype=torch.bfloat16)
    V_pr = torch.zeros((1, H_kv_pt, 16, 32, D), device=dev, dtype=torch.bfloat16)
    V_pr[:, :, 4:, :, 0] = 1.0
    c_pr = icd.pack_cells_v3_cutedsl(_rot64(K_pr), _rot64(V_pr), cells_per_sb=16)
    pool_pt = icd.PagedIsoCastPool(num_pages=1, H_kv=H_kv_pt, D=D, device=dev)
    for k_f in ("plane_p1", "cell_stats", "plane_mo", "plane_v", "s_V", "plane_k_lsb"):
        getattr(pool_pt, k_f)[0].copy_(c_pr[k_f][0])
    V_loc_pt = torch.zeros((B_pt, H_kv_pt, T_loc, D), device=dev, dtype=torch.bfloat16)
    V_loc_pt[:, :, :, 0] = 1.0
    out_pt, lse_pt = icd.cutedsl_v3_paged_decode(
        torch.zeros((B_pt, H_kv_pt * G_pt, 1, D), device=dev, dtype=torch.bfloat16),
        torch.zeros((B_pt, H_kv_pt, T_loc, D), device=dev, dtype=torch.bfloat16),
        _rot64(V_loc_pt), pool_pt,
        torch.zeros((B_pt, pages_pt), device=dev, dtype=torch.int32),
        torch.full((B_pt,), C_pt, device=dev, dtype=torch.int32),
        torch.full((B_pt,), T_loc, device=dev, dtype=torch.int32),
        C_pt, signs, cfg10, record_tiers=True, return_lse=True,
    )
    exp_pt = torch.zeros((B_pt, 1, H_kv_pt * G_pt, D), device=dev, dtype=torch.float32)
    exp_pt[:, :, :, 0] = (pages_pt * 12 * 32 + T_loc) / (pages_pt * 16 * 32 + T_loc)
    assert (out_pt.float() - exp_pt).norm().item() / exp_pt.norm().item() < 2e-3
    assert (lse_pt.float() - math.log(pages_pt * 16 * 32 + T_loc)).abs().max().item() < 5e-3
    assert abs(icd.get_last_tier_fractions()[0] - 25.0) < 1e-3

    # 7d. High-radius m_ref - mg > 30 edge case (ensures no premature ell - m_ref cutoff!)
    Q_hi = torch.zeros((B, H_q, 1, D), device=dev, dtype=torch.bfloat16)
    Q_hi[:, :, :, 0] = 20.0
    Q_hi[:, :, :, 1] = -20.0
    K_hi = torch.zeros((B, H_kv, C, 32, D), device=dev, dtype=torch.bfloat16)
    K_hi[:, :, 3, :, 0] = -12.0
    K_hi[:, :, 3, :, 1] = 12.0
    K_hi[:, :, 3, :16, 64:128] = 8.0
    K_hi[:, :, 3, 16:, 64:128] = -8.0
    cells_hi = icd.pack_cells_v3_cutedsl(_rot64(K_hi), V_far_g, cells_per_sb=C)
    out_hi, lse_hi = icd.cutedsl_v3_decode(
        Q_hi, K_loc_g, V_loc_g, cells_hi, C, signs, cfg10, record_tiers=True, return_lse=True,
    )
    ws_hi = icd._WORKSPACES[(dev.index if dev.index is not None else torch.cuda.current_device(), 1, G, D)]
    mref_shift = (ws_hi["head_stats"][0, :G, 2] - ws_hi["head_stats"][0, :G, 0]).min().item()
    assert mref_shift > 30.0, f"Expected m_ref - mg > 30.0 to stress high-radius shift, got {mref_shift}"
    K_all = torch.cat([K_hi.reshape(1, 1, T_far, D), K_loc], dim=2).float()
    V_all = torch.cat([V_far.reshape(1, 1, T_far, D), V_loc], dim=2).float()
    sc = torch.einsum("bgd,btd->bgt", Q_hi[:, :, 0].float(), K_all[:, 0]) / math.sqrt(D)
    ref_lse = torch.logsumexp(sc, dim=-1)
    ref_out = torch.einsum("bgt,btd->bgd", torch.softmax(sc, dim=-1), V_all[:, 0]).unsqueeze(1)
    assert (out_hi.float() - ref_out).norm().item() / ref_out.norm().item() < 5e-3
    assert (lse_hi.float() - ref_lse).abs().max().item() < 1e-2
    assert icd.get_last_tier_fractions()[0] >= 25.0

    # 7e. PyTorch reference isometric_cascade_forward
    saved_cfg = dict(ica.CFG.__dict__)
    try:
        ica.CFG = ica.CascadeConfig(
            cell_size=32, super_block=128, local_exact_tokens=127, sink_tokens=0,
            eps=0.10, use_v3_tier2=True, use_fp8_codebooks=False, use_cuda_v3=False,
            use_act_cs=False, use_live_q_sb0=False, use_stride_interleave=False, phase_cluster=False,
        )
        out_py, _ = ica.isometric_cascade_forward(
            module=torch.nn.Module(), query=Q,
            key=torch.cat([K_far.reshape(1, 1, T_far, D), K_loc], dim=2),
            value=torch.cat([V_far.reshape(1, 1, T_far, D), V_loc], dim=2),
            attention_mask=None, scaling=1.0 / math.sqrt(D),
        )
        assert (out_py.float() - expected_out).norm().item() / expected_out.norm().item() < 1e-4
        assert ica.CFG.pruned > 0
    finally:
        ica.CFG = ica.CascadeConfig()
        ica.CFG.__dict__.update(saved_cfg)
    print("  PASS: tier==0 pruned cells preserve exact denominator mass and return_lse across all paths.")


def main():
    dev = torch.device("cuda:0")
    test_gauge_and_transform_parity(dev)
    test_pack_and_bisect_parity(dev)
    test_decode_and_paged_decode_parity(dev)
    test_streaming_fp32_reference_parity(dev)
    test_paged_engine_e2e_cutedsl(dev)
    test_cudagraph_capture(dev)
    test_pruned_cell_denominator_mass(dev)
    print("\nALL ISOCAST CUTEDSL TESTS PASSED!")


if __name__ == "__main__":
    main()
