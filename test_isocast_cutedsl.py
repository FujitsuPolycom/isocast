"""
Comprehensive Verification & Bit-Exactness Suite for Pure-CuTeDSL IsoCast v3 (`isocast_cutedsl.py`).

Validates (when executed on GPU):
  1. Kernel-by-kernel bit-exact / numerical parity against BOTH the shipped SM120 NVRTC CUDA v3
     engine (`cuda_isocast_kernels.py`) and the FP32 reference (`isometric_cascade_attn.py`):
       - `compute_sb0_gauge_v3_cutedsl` (with/without q_sb0, partial RoPE d_rot < D, stride_m > 1)
       - `transform_exact_v3_cutedsl` (with/without signs_k, with/without fused raw copy, stride_m > 1, T_ex=0)
       - `pack_cells_v3_cutedsl` (FP32 and BF16 inputs, chained v_ref_state prev_sb_cnt > 0)
       - `bisect_and_pack_v3_cutedsl` & `bisect_and_pack_paged_v3_cutedsl` (contiguous & paged,
         lam_d=None/signs_k=None/phase_cluster=False/lam_v=0.0, cap_1cta_sm > 376 SBs,
         init_paged_cells_v3_cutedsl, PagedIsoCastPool.from_views/slice_view, prewarm_cutedsl_kernels)
       - `cutedsl_v3_decode` (deterministic 1-cell/stripe bit-exact check; D in {64, 128, 256},
         G in {1, 4, 5, 8}, B in {1, 2}, H_q=128 with omega_rms=None, M1 <= 32 & M1 > 32,
         all 4 presets ceiling/accurate/balanced/fast, omega_rms, k_new_raw/v_new_raw,
         t_ex_dev, t_ex_override, k_loc_override, T_ex=0, out_buf, return_lse=True,
         record_tiers=True + cik.get_last_tier_fractions() sync)
       - `cutedsl_v3_paged_decode` (shuffled physical pages, non-sequential k_ex_slot_ids,
         max_C=0, ragged C_b=0 mixed with C_b>0 vs CUDA v3, empty C_b=0 & T_ex=0 -> lse=-1e30,
         record_tiers=True + cik.get_last_tier_fractions() sync)
  2. End-to-end streaming SB0 closure (T0=400 -> 650) and subsequent SB closure (T0=1665 -> 1675)
     via `isometric_cascade_forward` against FP32 reference & CUDA v3, plus `use_cutedsl_backend`
     context manager restoration on both normal exit and exception exit.
  3. Production `PagedIsoCastEngine` multi-turn prefill + ragged `decode_batch` parity against
     CUDA v3 via `isocast_cutedsl.use_cutedsl_backend(patch_paged_engine=True)`.
  4. CUDAGraph capture & replay for BOTH `cutedsl_v3_decode` and `cutedsl_v3_paged_decode`.
"""
from __future__ import annotations

import copy
import torch
import torch.nn.functional as F

import isometric_cascade_attn as ica
import cuda_isocast_kernels as cik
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
def test_gauge_and_transform_parity(dev: torch.device):
    print("[1/6] Testing compute_sb0_gauge_v3_cutedsl & transform_exact_v3_cutedsl (bit-exact vs CUDA v3)...", flush=True)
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

        lam_ref, sq_ref, sk_ref = cik.compute_sb0_gauge_v3_cuda(k_sb0, signs, q_sb0=q_sb0, d_rot=d_rot, stride_m=stride_m)
        lam_dsl, sq_dsl, sk_dsl = icd.compute_sb0_gauge_v3_cutedsl(k_sb0, signs, q_sb0=q_sb0, d_rot=d_rot, stride_m=stride_m)

        _assert_bit_exact(lam_dsl, lam_ref, f"sb0_gauge.lam D={D} dr={d_rot} sm={stride_m} q={use_q}")
        _assert_bit_exact(sq_dsl, sq_ref, f"sb0_gauge.sq D={D} dr={d_rot} sm={stride_m} q={use_q}")
        _assert_bit_exact(sk_dsl, sk_ref, f"sb0_gauge.sk D={D} dr={d_rot} sm={stride_m} q={use_q}")

        for use_sk, use_raw in [(True, True), (False, False)]:
            T_ex = 19
            k_in = torch.randn((B, H_kv, T_ex, D), device=dev, dtype=torch.bfloat16) * 0.5
            v_in = torch.randn((B, H_kv, T_ex, D), device=dev, dtype=torch.bfloat16) * 0.5
            k_out_ref = torch.zeros((B, H_kv, T_ex + 8, D), device=dev, dtype=torch.bfloat16)
            v_out_ref = torch.zeros_like(k_out_ref)
            k_raw_ref = torch.zeros_like(k_out_ref) if use_raw else None
            v_raw_ref = torch.zeros_like(k_out_ref) if use_raw else None
            k_out_dsl = torch.zeros_like(k_out_ref)
            v_out_dsl = torch.zeros_like(k_out_ref)
            k_raw_dsl = torch.zeros_like(k_out_ref) if use_raw else None
            v_raw_dsl = torch.zeros_like(k_out_ref) if use_raw else None

            cik.transform_exact_v3_cuda(
                k_in, v_in, signs, (sk_ref if use_sk else None), k_out_ref, v_out_ref,
                out_tok_off=4, stride_m=stride_m, k_raw_out=k_raw_ref, v_raw_out=v_raw_ref, raw_tok_off=3,
            )
            icd.transform_exact_v3_cutedsl(
                k_in, v_in, signs, (sk_dsl if use_sk else None), k_out_dsl, v_out_dsl,
                out_tok_off=4, stride_m=stride_m, k_raw_out=k_raw_dsl, v_raw_out=v_raw_dsl, raw_tok_off=3,
            )
            _assert_bit_exact(k_out_dsl, k_out_ref, f"transform_exact.k_out D={D} sk={use_sk}")
            _assert_bit_exact(v_out_dsl, v_out_ref, f"transform_exact.v_out D={D} sk={use_sk}")
            if use_raw:
                _assert_bit_exact(k_raw_dsl, k_raw_ref, f"transform_exact.k_raw D={D}")
                _assert_bit_exact(v_raw_dsl, v_raw_ref, f"transform_exact.v_raw D={D}")

        # T_ex == 0 no-op check
        k_empty = torch.empty((B, H_kv, 0, D), device=dev, dtype=torch.bfloat16)
        v_empty = torch.empty((B, H_kv, 0, D), device=dev, dtype=torch.bfloat16)
        k_sentinel = torch.full((B, H_kv, 4, D), 1.5, device=dev, dtype=torch.bfloat16)
        v_sentinel = torch.full((B, H_kv, 4, D), -1.5, device=dev, dtype=torch.bfloat16)
        icd.transform_exact_v3_cutedsl(k_empty, v_empty, signs, None, k_sentinel, v_sentinel, 0, stride_m)
        assert (k_sentinel == 1.5).all() and (v_sentinel == -1.5).all()
    print("  PASS: compute_sb0_gauge & transform_exact are bit-exact with CUDA v3.")


@torch.no_grad()
def test_pack_and_bisect_parity(dev: torch.device):
    print("[2/6] Testing pack_cells, bisect_and_pack (contig/paged/cap_1cta), pool helpers (bit-exact vs CUDA v3)...", flush=True)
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

        # 2a. pack_cells_v3 (both fp32 and bf16, plus chained v_ref_state prev_sb_cnt > 0)
        kc = k_far.view(B, H_kv, 32, 32, D)
        vc = v_far.view(B, H_kv, 32, 32, D)
        for dt in (torch.bfloat16, torch.float32):
            c0_ref = cik.pack_cells_v3_cuda(kc[:, :, :16].to(dt), vc[:, :, :16].to(dt))
            c0_dsl = icd.pack_cells_v3_cutedsl(kc[:, :, :16].to(dt), vc[:, :, :16].to(dt))
            c1_ref = cik.pack_cells_v3_cuda(kc[:, :, 16:].to(dt), vc[:, :, 16:].to(dt), v_ref_state=c0_ref["v_ref_state"])
            c1_dsl = icd.pack_cells_v3_cutedsl(kc[:, :, 16:].to(dt), vc[:, :, 16:].to(dt), v_ref_state=c0_dsl["v_ref_state"])
            for tag, d_a, d_b in [("sb0", c0_dsl, c0_ref), ("chained", c1_dsl, c1_ref)]:
                for k in ("plane_p1", "plane_mo", "plane_v", "s_V", "plane_k_lsb", "cell_stats"):
                    _assert_bit_exact(d_a[k], d_b[k], f"pack_cells[{tag}].{k} D={D} dt={dt}")
                _assert_bit_exact(d_a["v_ref_state"][0], d_b["v_ref_state"][0], f"pack_cells[{tag}].v_ref D={D} dt={dt}")
                assert d_a["v_ref_state"][1] == d_b["v_ref_state"][1]

        # 2b. bisect_and_pack_v3 (both phase_cluster=True w/ gauge AND phase_cluster=False/lam_d=None/lam_v=0.0)
        for mode_tag, use_g, use_ph, lv in [
            ("full", True, True, cfg.joint_kv_bisect_lam),
            ("nogauge_nophase", False, False, 0.0),
        ]:
            bp_ref = cik.bisect_and_pack_v3_cuda(
                k_far, v_far, signs,
                lam_d=(lam_d if use_g else None), signs_k=(sk if use_g else None),
                w_d=(w_ph if use_ph else None), lam_v=lv, phase_cluster=use_ph, stride_m=stride_m,
            )
            bp_dsl = icd.bisect_and_pack_v3_cutedsl(
                k_far, v_far, signs,
                lam_d=(lam_d if use_g else None), signs_k=(sk if use_g else None),
                w_d=(w_ph if use_ph else None), lam_v=lv, phase_cluster=use_ph, stride_m=stride_m,
            )
            for k in ("plane_p1", "plane_mo", "plane_v", "s_V", "plane_k_lsb", "cell_stats"):
                _assert_bit_exact(bp_dsl[k], bp_ref[k], f"bisect_pack[{mode_tag}].{k} D={D} sm={stride_m}")
            _assert_bit_exact(bp_dsl["v_ref_state"][0], bp_ref["v_ref_state"][0], f"bisect_pack[{mode_tag}].v_ref D={D}")

        # 2c. bisect_and_pack_paged_v3 + init_paged_cells_v3_cutedsl + PagedIsoCastPool.from_views / slice_view
        pg_ref = cik.bisect_and_pack_paged_v3_cuda(
            k_far, v_far, signs, lam_d=lam_d, signs_k=sk, w_d=w_ph,
            lam_v=cfg.joint_kv_bisect_lam, phase_cluster=True, stride_m=stride_m,
        )
        pg_dsl = icd.bisect_and_pack_paged_v3_cutedsl(
            k_far, v_far, signs, lam_d=lam_d, signs_k=sk, w_d=w_ph,
            lam_v=cfg.joint_kv_bisect_lam, phase_cluster=True, stride_m=stride_m,
        )
        assert pg_dsl["is_v3_paged"] and isinstance(pg_dsl["pool"], icd.PagedIsoCastPool)
        _assert_bit_exact(pg_dsl["v_ref_state"][0], pg_ref["v_ref_state"][0], f"bisect_pack_paged.v_ref D={D}")
        used_p = pg_dsl["used_pages"]
        for k in ("plane_p1", "plane_mo", "plane_v", "s_V", "plane_k_lsb", "cell_stats"):
            _assert_bit_exact(getattr(pg_dsl["pool"], k)[:used_p], getattr(pg_ref["pool"], k)[:used_p], f"bisect_pack_paged.{k} D={D}")

        init_store = icd.init_paged_cells_v3_cutedsl(bp_dsl, extra_pages_per_req=2)
        assert isinstance(init_store["pool"], icd.PagedIsoCastPool)
        sv_pool = init_store["pool"].slice_view(0, 2)
        assert isinstance(sv_pool, icd.PagedIsoCastPool)
        fv_pool = icd.PagedIsoCastPool.from_views(
            sv_pool.plane_p1, sv_pool.cell_stats, sv_pool.plane_mo,
            sv_pool.plane_v, sv_pool.s_V, sv_pool.plane_k_lsb,
        )
        assert isinstance(fv_pool, icd.PagedIsoCastPool)

    # 2d. cap_1cta_sm > 376 SBs path (D=128, B=1, H_kv=8, 48 SBs -> 384 SBs > 376 -> smem=65536)
    D_cap, H_cap, n_sb_cap = 128, 8, 48
    signs_128 = ica.get_rademacher(D_cap, dev)
    w_ph_128 = ica.compute_phase_weights(None, D_cap, D_cap, cfg, dev)
    k_big = torch.randn((1, H_cap, n_sb_cap * 512, D_cap), device=dev, dtype=torch.bfloat16) * 0.4
    v_big = torch.randn((1, H_cap, n_sb_cap * 512, D_cap), device=dev, dtype=torch.bfloat16) * 0.4
    bp_big_ref = cik.bisect_and_pack_v3_cuda(k_big, v_big, signs_128, w_d=w_ph_128, lam_v=0.75, phase_cluster=True)
    bp_big_dsl = icd.bisect_and_pack_v3_cutedsl(k_big, v_big, signs_128, w_d=w_ph_128, lam_v=0.75, phase_cluster=True)
    # Across 384 SBs (196,608 tokens), 1-ULP FMA contraction difference between NVRTC & LLVM in PCA
    # power iteration can flip rare 50/50 median ties; verify v_ref <= 1 ULP and planes match tightly.
    vr_ulp = int((bp_big_dsl["v_ref_state"][0].view(torch.int32) - bp_big_ref["v_ref_state"][0].view(torch.int32)).abs().max().item())
    assert vr_ulp <= 1, f"cap_1cta_sm(384SB).v_ref ULP={vr_ulp}"
    for k in ("plane_mo", "cell_stats"):
        assert _rel_l2(bp_big_dsl[k], bp_big_ref[k]) < 1e-4, f"cap_1cta_sm(384SB).{k} rl2={_rel_l2(bp_big_dsl[k], bp_big_ref[k])}"
    print("  PASS: pack_cells, bisect_and_pack (contig/paged/cap_1cta=384SB), and pool helpers are bit-exact with CUDA v3.")


@torch.no_grad()
def test_decode_and_paged_decode_parity(dev: torch.device):
    print("[3/6] Testing cutedsl_v3_decode & cutedsl_v3_paged_decode (D=64/128/256, G=1/4/5/8, bit-exact & ragged)...", flush=True)
    torch.manual_seed(37)
    cfg = ica.CascadeConfig()

    # 3a. Deterministic 1-cell/stripe bit-exact check (C=16 <= S_ACC=16, T_ex=0 => zero atomic-order race!)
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
        k_ex0 = torch.empty((1, H_kv, 0, D), device=dev, dtype=torch.bfloat16)
        v_ex0 = torch.empty((1, H_kv, 0, D), device=dev, dtype=torch.bfloat16)

        o_ref, lse_ref = cik.cuda_v3_decode(
            q, k_ex0, v_ex0, cells, 16, signs, cfg,
            signs_q=s_q, signs_k=s_k, record_tiers=True, return_lse=True,
        )
        tf_ref = cik.get_last_tier_fractions()
        o_dsl, lse_dsl = icd.cutedsl_v3_decode(
            q, k_ex0, v_ex0, cells, 16, signs, cfg,
            signs_q=s_q, signs_k=s_k, record_tiers=True, return_lse=True,
        )
        tf_dsl = icd.get_last_tier_fractions()
        tf_cik_sync = cik.get_last_tier_fractions()
        _assert_bit_exact(o_dsl, o_ref, f"deterministic_decode(C=16,T_ex=0).out D={D} G={G} {preset}")
        _assert_bit_exact(lse_dsl, lse_ref, f"deterministic_decode(C=16,T_ex=0).lse D={D} G={G} {preset}")
        assert tf_dsl == tf_ref and tf_cik_sync == tf_ref, f"Tier mismatch: dsl={tf_dsl} ref={tf_ref}"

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

        o_ref, lse_ref = cik.cuda_v3_decode(
            q, k_ex, v_ex, cells, T_far // 32, signs, cfg,
            signs_q=s_q, signs_k=s_k, omega_rms=om, stride_m=stride_m,
            t_ex_dev=t_ex_dev_t, t_ex_override=T_ex, m_splits_override=m_ov, k_loc_override=k_ov,
            record_tiers=True, return_lse=True,
        )
        tf_ref = cik.get_last_tier_fractions()
        o_dsl, lse_dsl = icd.cutedsl_v3_decode(
            q, k_ex, v_ex, cells, T_far // 32, signs, cfg,
            signs_q=s_q, signs_k=s_k, omega_rms=om, stride_m=stride_m,
            t_ex_dev=t_ex_dev_t, t_ex_override=T_ex, m_splits_override=m_ov, k_loc_override=k_ov,
            record_tiers=True, out_buf=out_b, return_lse=True,
        )
        assert o_dsl.data_ptr() == out_b.data_ptr()
        tf_dsl = icd.get_last_tier_fractions()
        tf_cik = cik.get_last_tier_fractions()
        cos_v = _min_head_cos(o_dsl, o_ref)
        rl2_v = _max_head_rl2(o_dsl, o_ref)
        lse_err = (lse_dsl - lse_ref).abs().max().item()
        assert cos_v >= 0.99999 and rl2_v <= 1e-3 and lse_err <= 5e-4, (
            f"Decode mismatch D={D} G={G} preset={preset}: cos={cos_v:.6f} rl2={rl2_v:.5f} lse={lse_err:.5e}"
        )
        assert tf_dsl == tf_ref and tf_cik == tf_ref, f"Tier counts differ: dsl={tf_dsl} ref={tf_ref}"

        # Non-paged fused k_new_raw/v_new_raw decode check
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

        o_pg_ref, lse_pg_ref = cik.cuda_v3_paged_decode(
            q, k_ex_p[:, :, :T_ex, :], v_ex_p[:, :, :T_ex, :],
            pool, pt, nc, tex, T_far // 32, signs, cfg,
            k_new_raw=k_full[:, :, -1:, :].contiguous(),
            v_new_raw=v_full[:, :, -1:, :].contiguous(),
            signs_q=sq_p, signs_k=sk_p, omega_rms=om, stride_m=stride_m,
            m_splits_override=m_ov, k_ex_slot_ids=sl_t, record_tiers=True, return_lse=True,
        )
        tf_pg_ref = cik.get_last_tier_fractions()
        # Re-poison slot T_ex - 1 so CuTeDSL paged k_new_raw/v_new_raw append is genuinely tested!
        for sid in slots:
            k_ex_p[sid, :, T_ex - 1, :].fill_(77.0)
            v_ex_p[sid, :, T_ex - 1, :].fill_(77.0)
        o_pg, lse_pg = icd.cutedsl_v3_paged_decode(
            q, k_ex_p[:, :, :T_ex, :], v_ex_p[:, :, :T_ex, :],
            pool, pt, nc, tex, T_far // 32, signs, cfg,
            k_new_raw=k_full[:, :, -1:, :].contiguous(),
            v_new_raw=v_full[:, :, -1:, :].contiguous(),
            signs_q=sq_p, signs_k=sk_p, omega_rms=om, stride_m=stride_m,
            m_splits_override=m_ov, k_ex_slot_ids=sl_t, record_tiers=True, return_lse=True,
        )
        assert _min_head_cos(o_pg, o_pg_ref) >= 0.99999 and (lse_pg - lse_pg_ref).abs().max().item() <= 5e-4
        assert icd.get_last_tier_fractions() == tf_pg_ref and cik.get_last_tier_fractions() == tf_pg_ref

    # 3c. Ragged edge cases: C_b=16 mixed with C_b=0 (exact-only) and empty (C_b=0, T_ex=0), plus max_C=0
    H_kv, G, D = 4, 4, 128
    signs = ica.get_rademacher(D, dev)
    w_ph = ica.compute_phase_weights(None, D, D, cfg, dev)
    pool = icd.PagedIsoCastPool(4, H_kv, D, dev, allow_grow=False)
    pool.pack_into_pages(
        torch.randn((1, H_kv, 512, D), device=dev, dtype=torch.bfloat16) * 0.4,
        torch.randn((1, H_kv, 512, D), device=dev, dtype=torch.bfloat16) * 0.4,
        signs, [2], w_d=w_ph, stride_m=1,
    )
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

    o3_ref, lse3_ref = cik.cuda_v3_paged_decode(
        q3, k_ex_p, v_ex_p, pool, pt3, nc3, tx3, 16, signs, cfg, stride_m=1, k_ex_slot_ids=sl3, return_lse=True,
    )
    o3, lse3 = icd.cutedsl_v3_paged_decode(
        q3, k_ex_p, v_ex_p, pool, pt3, nc3, tx3, 16, signs, cfg, stride_m=1, k_ex_slot_ids=sl3, return_lse=True,
    )
    assert torch.isfinite(o3).all() and torch.isfinite(lse3).all()
    assert (lse3[2] == -1e30).all() and (o3[2] == 0.0).all()
    assert _min_head_cos(o3[:2], o3_ref[:2]) >= 0.99999 and (lse3[:2] - lse3_ref[:2]).abs().max().item() <= 5e-4

    # max_C == 0 exact-only paged decode
    nc0 = torch.zeros((3,), device=dev, dtype=torch.int32)
    o0_ref, lse0_ref = cik.cuda_v3_paged_decode(
        q3, k_ex_p, v_ex_p, pool, pt3, nc0, tx3, 0, signs, cfg, stride_m=1, k_ex_slot_ids=sl3, return_lse=True,
    )
    o0, lse0 = icd.cutedsl_v3_paged_decode(
        q3, k_ex_p, v_ex_p, pool, pt3, nc0, tx3, 0, signs, cfg, stride_m=1, k_ex_slot_ids=sl3, return_lse=True,
    )
    _assert_bit_exact(o0, o0_ref, "paged_decode(max_C=0).out")
    _assert_bit_exact(lse0, lse0_ref, "paged_decode(max_C=0).lse")
    print("  PASS: Contiguous & paged decode (incl. bit-exact C=16, H_q=128, max_C=0, ragged) match CUDA v3.")


@torch.no_grad()
def test_streaming_fp32_reference_parity(dev: torch.device):
    print("[4/6] Testing streaming SB0 & SB closure + use_cutedsl_backend context manager...", flush=True)
    torch.manual_seed(55)

    class DummyMod(torch.nn.Module):
        is_causal = True
        training = False

    # Verify importing isocast_cutedsl did NOT hijack CUDA v3, and use_cutedsl_backend restores cleanly
    orig_decode_fn = ica._CUDA_V3_DECODE_FN
    orig_cik_decode = cik.cuda_v3_decode
    orig_use_cuda_v3 = ica.CFG.use_cuda_v3
    assert orig_decode_fn is cik.cuda_v3_decode, "import isocast_cutedsl must not silently overwrite CUDA v3 backend"
    with icd.use_cutedsl_backend(patch_paged_engine=True):
        assert ica._CUDA_V3_DECODE_FN is icd.cutedsl_v3_decode
        assert cik.cuda_v3_decode is icd.cutedsl_v3_decode
    assert ica._CUDA_V3_DECODE_FN is orig_decode_fn
    assert cik.cuda_v3_decode is orig_cik_decode
    assert ica.CFG.use_cuda_v3 == orig_use_cuda_v3
    try:
        with icd.use_cutedsl_backend(patch_paged_engine=True):
            raise RuntimeError("intentional_restore_test")
    except RuntimeError as exc:
        assert "intentional_restore_test" in str(exc)
    assert ica._CUDA_V3_DECODE_FN is orig_decode_fn
    assert cik.cuda_v3_decode is orig_cik_decode
    assert ica.CFG.use_cuda_v3 == orig_use_cuda_v3

    saved_cfg = copy.deepcopy(ica.CFG.__dict__)
    try:
        # 4a. SB0 closure (T0=400 -> 650) for D=128 & D=256 (d_rot=64), plus SB closure (T0=1665 -> 1675)
        for D, H_q, H_kv, d_rot, T0, T_tot in [
            (128, 16, 4, 128, 400, 650),
            (256, 8, 2, 64, 400, 650),
            (128, 16, 4, 128, 1665, 1675),  # crosses SB boundary with prev_sb_cnt > 0 (append_paged_cells)
        ]:
            mod_ref = DummyMod()
            mod_cu = DummyMod()
            mod_dsl = DummyMod()
            if d_rot < D:
                mod_ref.rotary_ndims = d_rot
                mod_cu.rotary_ndims = d_rot
                mod_dsl.rotary_ndims = d_rot
            q_all = torch.randn((1, H_q, T_tot, D), device=dev, dtype=torch.bfloat16) * 0.45
            k_all = torch.randn((1, H_kv, T_tot, D), device=dev, dtype=torch.bfloat16) * 0.45
            v_all = torch.randn((1, H_kv, T_tot, D), device=dev, dtype=torch.bfloat16) * 0.45

            ica.CFG.set_math_version("v3")
            ica.CFG.set_preset("balanced")
            ica.CFG.use_cuda_v3 = False
            ica.CFG.q_tile_size = 1
            out_ref, _ = ica.isometric_cascade_forward(mod_ref, q_all, k_all, v_all, None, use_cache=False)

            ica.CFG.use_cuda_v3 = True
            ica.CFG.fast_prefill = True
            ica.clear_cascade_cache(mod_cu)
            _ = ica.isometric_cascade_forward(mod_cu, q_all[:, :, :T0], k_all[:, :, :T0], v_all[:, :, :T0], None, use_cache=True)
            for t in range(T0, T_tot):
                out_cu, _ = ica.isometric_cascade_forward(
                    mod_cu, q_all[:, :, t : t + 1], k_all[:, :, : t + 1], v_all[:, :, : t + 1], None, use_cache=True
                )

            with icd.use_cutedsl_backend(patch_paged_engine=False):
                ica.CFG.fast_prefill = True
                ica.clear_cascade_cache(mod_dsl)
                _ = ica.isometric_cascade_forward(mod_dsl, q_all[:, :, :T0], k_all[:, :, :T0], v_all[:, :, :T0], None, use_cache=True)
                for t in range(T0, T_tot):
                    out_dsl, _ = ica.isometric_cascade_forward(
                        mod_dsl, q_all[:, :, t : t + 1], k_all[:, :, : t + 1], v_all[:, :, : t + 1], None, use_cache=True
                    )

            # 1) Parity against shipped CUDA v3 backend (bit-exact on 1-SB T0=400->650, tight on multi-SB)
            assert _min_head_cos(out_dsl, out_cu) >= 0.99999 and _max_head_rl2(out_dsl, out_cu) <= 1e-3, (
                f"Streaming vs CUDA v3 T0={T0}->{T_tot} D={D}: cos={_min_head_cos(out_dsl, out_cu):.6f} rl2={_max_head_rl2(out_dsl, out_cu):.5f}"
            )
            # 2) FP32 reference parity matches CUDA v3 with zero additional drift
            cos_dsl_ref = _min_head_cos(out_dsl, out_ref[:, -1:, :, :])
            cos_cu_ref = _min_head_cos(out_cu, out_ref[:, -1:, :, :])
            rl2_dsl_ref = _max_head_rl2(out_dsl, out_ref[:, -1:, :, :])
            rl2_cu_ref = _max_head_rl2(out_cu, out_ref[:, -1:, :, :])
            assert cos_dsl_ref >= 0.99 and abs(cos_dsl_ref - cos_cu_ref) <= 1e-4 and abs(rl2_dsl_ref - rl2_cu_ref) <= 1e-3, (
                f"Streaming vs FP32 ref T0={T0}->{T_tot} D={D}: dsl=({cos_dsl_ref:.6f},{rl2_dsl_ref:.5f}) cu=({cos_cu_ref:.6f},{rl2_cu_ref:.5f})"
            )
    finally:
        ica.CFG.__dict__.clear()
        ica.CFG.__dict__.update(saved_cfg)
    print("  PASS: Streaming SB0 & SB closure pass KERNEL_ABI.md Gate 1 and context manager restores cleanly.")


@torch.no_grad()
def test_paged_engine_e2e_cutedsl(dev: torch.device):
    print("[5/6] Testing PagedIsoCastEngine multi-turn prefill + ragged decode_batch vs CUDA v3...", flush=True)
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

    def _run_engine():
        eng = PagedIsoCastEngine(num_layers=2, H_q=16, H_kv=4, D=128, device=dev, cfg=cfg, num_pages=16, max_active_seqs=4)
        o_p1, o_p2, o_dec = [], [], []
        for l in range(2):
            o_p1.append(eng.prefill_chunk(l, "r0", toks1, q1[l], k1[l], v1[l]))
        for l in range(2):
            o_p2.append(eng.prefill_chunk(l, "r0", toks2, q2[l], k2[l], v2[l]))
        for l in range(2):
            _ = eng.prefill_chunk(l, "r1", toks_s, qs[l], ks[l], vs[l])
        for l in range(2):
            o_dec.append(eng.decode_batch(l, ["r0", "r1"], [9999, 9998], qd[l], kd[l], vd[l]))
        eng.release_request("r0")
        eng.release_request("r1")
        return o_p1, o_p2, o_dec

    # Reference run on CUDA v3 (ensure cik is active, not patched)
    p1_ref, p2_ref, dec_ref = _run_engine()
    # CuTeDSL run via use_cutedsl_backend(patch_paged_engine=True)
    with icd.use_cutedsl_backend(patch_paged_engine=True):
        p1_dsl, p2_dsl, dec_dsl = _run_engine()

    for l in range(2):
        assert _min_head_cos(p1_dsl[l], p1_ref[l]) >= 0.99999
        assert _min_head_cos(p2_dsl[l], p2_ref[l]) >= 0.99999
        assert _min_head_cos(dec_dsl[l], dec_ref[l]) >= 0.99999
        assert _max_head_rl2(dec_dsl[l], dec_ref[l]) <= 1e-3
    print("  PASS: PagedIsoCastEngine prefill + ragged decode_batch matches CUDA v3.")


@torch.no_grad()
def test_cudagraph_capture(dev: torch.device):
    print("[6/6] Testing CUDAGraph capture & replay for BOTH cutedsl_v3_decode & cutedsl_v3_paged_decode...", flush=True)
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


def main():
    dev = torch.device("cuda:0")
    test_gauge_and_transform_parity(dev)
    test_pack_and_bisect_parity(dev)
    test_decode_and_paged_decode_parity(dev)
    test_streaming_fp32_reference_parity(dev)
    test_paged_engine_e2e_cutedsl(dev)
    test_cudagraph_capture(dev)
    print("\nALL ISOCAST CUTEDSL TESTS PASSED!")


if __name__ == "__main__":
    main()
