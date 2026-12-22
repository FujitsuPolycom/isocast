"""
Comprehensive verification suite for production PagedIsoCastEngine (Items 3.1, 3.2, 3.3):
  1. Direct CUDA `return_lse=True` & `k_ex_slot_ids` Parity Gate:
     - Verifies BOTH `cuda_v3_decode` and `cuda_v3_paged_decode` `return_lse=True` directly against
       exact FP32 `logsumexp` across `D in {64, 128, 256}`, `G in {4, 8}`, `B in {1, 2}`,
       `use_act_cs in {True, False}`, `omega_rms is not None`, non-sequential `k_ex_slot_ids`,
       ragged `C_b == 0` mixed with `C_b > 0`, and empty `C_b == 0, T_ex == 0` (`lse == -1e30`, 0 NaNs).
     - Verifies power-of-2 `_WORKSPACES` bucketing (zero 31-key workspace explosion).
  2. StaticLayerPoolManager (`vram_budget_bytes` & `allow_grow=False`) + PrefixBlockManager:
     - True LRU ordering test (`[A, B, C]`, touch `A` -> `B` evicted first, NOT `A` or `C`),
     - Atomic partial-OOM rollback & zero cache poisoning (match 1 cached prefix + need 2 new pages
       with only 1 free -> clean OOM, 0 leaked pages/refcounts/slots, `_hash_to_node` unpoisoned),
     - Multi-turn prefix hit (`old_sb > 0`) verifying live pinned pages are NOT overwritten in-place,
     - Request ID reuse & freeing `C == 0` requests cleanly,
     - Shared-prefix decode accuracy vs fresh unshared engine (`rel_l2 < 1e-3`).
  3. Multi-Turn & Chunked Prefill over Packed PagedIsoCastPool Pages (Item 3.3):
     - Multi-layer (`num_layers=2`) multi-turn prefill (`1200 + 550 + 120`, `T_q > q_tile_past`)
       verifying ALL turns (`rl2_t1`, `rl2_t2`, `rl2_t3`, needle min-cos, multi-tile LSE merge),
     - Real Qwen3-30B-A3B 8K chunked prefill (`4K + 2K + 2K`) with ZERO query leakage into SB0,
     - Short Turn 1 (`C == 0` raw) -> Turn 2 crossing SB0 -> Turn 3 over packed pages.
  4. Ragged Batched Decode (`B=4`, mixed `C=0/16/32/48`, prefix sharing, live SB0/SB1 closure,
     pooled slots, non-sequential recycled slot IDs) vs isolated solo engines (`rel_l2 < 1e-3`).
"""

import os
import torch
import torch.nn.functional as F

import isometric_cascade_attn as ica
import cuda_isocast_kernels as cik
from paged_isocast_engine import PagedIsoCastEngine, StaticLayerPoolManager


@torch.no_grad()
def _exact_fp32_attn_and_lse(q, k, v, scale):
    B, H_q, _, D = q.shape
    H_kv = k.shape[1]
    G = H_q // H_kv
    k_rep = k.repeat_interleave(G, dim=1).float() if G > 1 else k.float()
    v_rep = v.repeat_interleave(G, dim=1).float() if G > 1 else v.float()
    scores = torch.matmul(q.float(), k_rep.transpose(-1, -2)) * scale  # [B, H_q, 1, T]
    lse = torch.logsumexp(scores, dim=-1).squeeze(-1)  # [B, H_q]
    w = torch.softmax(scores, dim=-1)
    out = torch.matmul(w, v_rep).transpose(1, 2)  # [B, 1, H_q, D]
    return out, lse


@torch.no_grad()
def test_direct_lse_and_paged_kernel_edge_cases(dev: torch.device):
    print("=== Test 1: Direct return_lse=True & k_ex_slot_ids Kernel Parity (D=64/128/256, G=4/8, C=0/empty) ===")
    torch.manual_seed(101)
    cfg = ica.CascadeConfig()
    cfg.set_preset("balanced")
    cfg.eps = 1e-6  # 100% Tier-2 so kernel matches FP32 reference tightly

    worst_lse_err = 0.0
    worst_out_rl2 = 0.0
    for (B, H_kv, G, D, use_cs, use_om) in [
        (1, 4, 8, 128, True, False),
        (2, 4, 4, 64, True, True),
        (1, 2, 8, 256, True, False),
        (2, 4, 4, 128, False, False),
    ]:
        H_q = H_kv * G
        scale = D ** -0.5
        stride_m = (D // 64) if ica.should_use_stride(D, D, cfg) else 1
        signs = ica.get_rademacher(D, dev)
        w_ph = ica.compute_phase_weights(None, D, D, cfg, dev)

        T_far = 1024  # 2 SBs = 32 cells
        T_ex = 137
        T_tot = 4 + T_far + (T_ex - 4)
        q = torch.randn(B, H_q, 1, D, device=dev, dtype=torch.bfloat16) * 0.45
        k_full = torch.randn(B, H_kv, T_tot, D, device=dev, dtype=torch.bfloat16) * 0.45
        v_full = torch.randn(B, H_kv, T_tot, D, device=dev, dtype=torch.bfloat16) * 0.45
        k_full[:, :, :4, :] *= 2.0
        k_full[:, :, 40, :] = q[:, ::G, 0, :] * 2.5

        lam_d = s_q = s_k = None
        if use_cs:
            lam_d, s_q, s_k = cik.compute_sb0_gauge_v3_cuda(
                k_full[:, :, 4:516, :].contiguous(), signs, d_rot=D, stride_m=stride_m
            )
        om = (torch.rand(H_kv, G, device=dev, dtype=torch.float32) * 0.6 + 0.7).contiguous() if use_om else None
        use_stride = (stride_m > 1)

        # Bisect + pack contiguous cells via identical cell partition for strict FP32 reference LSE & output parity!
        k_far_raw = k_full[:, :, 4 : 4 + T_far, :].float()
        if lam_d is not None:
            k_far_raw = k_far_raw / lam_d.unsqueeze(2)
        k_far_h = ica._rot_fwd(k_far_raw, use_stride).to(torch.bfloat16)
        v_far_h = ica._rot_fwd(v_full[:, :, 4 : 4 + T_far, :], use_stride).to(torch.bfloat16)
        k_cells_b, v_cells_b = ica.bisect_cells(
            k_far_h, v_far_h, 32, 512, lam_v=cfg.joint_kv_bisect_lam,
            k_raw=k_far_raw, d_rot=D, phase_cluster=cfg.phase_cluster, w_d=w_ph,
        )
        cells = cik.pack_cells_v3_cuda(k_cells_b, v_cells_b)
        k_ex = torch.empty((B, H_kv, T_ex, D), device=dev, dtype=torch.bfloat16)
        v_ex = torch.empty((B, H_kv, T_ex, D), device=dev, dtype=torch.bfloat16)
        cik.transform_exact_v3_cuda(k_full[:, :, :4, :].contiguous(), v_full[:, :, :4, :].contiguous(), signs, s_k, k_ex, v_ex, 0, stride_m)
        cik.transform_exact_v3_cuda(k_full[:, :, 4 + T_far :, :].contiguous(), v_full[:, :, 4 + T_far :, :].contiguous(), signs, s_k, k_ex, v_ex, 4, stride_m)

        # 1a. Non-paged cuda_v3_decode(..., return_lse=True)
        o_c, lse_c = cik.cuda_v3_decode(
            q, k_ex, v_ex, cells, T_far // 32, signs, cfg, q_scale=scale,
            signs_q=s_q, signs_k=s_k, omega_rms=om, stride_m=stride_m, return_lse=True,
        )

        # 1b. Paged cuda_v3_paged_decode(..., k_ex_slot_ids=non_seq, return_lse=True)
        pool = cik.PagedIsoCastPool(8, H_kv, D, dev, allow_grow=False)
        pt_rows = []
        for b in range(B):
            pids = [6 - 2 * b, 7 - 2 * b]  # non-sequential shuffled physical pages
            pool.write_packed_cells(cells, pids, batch_idx=b)
            pt_rows.append(pids)
        pt = torch.tensor(pt_rows, device=dev, dtype=torch.int32)
        nc = torch.full((B,), T_far // 32, device=dev, dtype=torch.int32)
        tex = torch.full((B,), T_ex, device=dev, dtype=torch.int32)

        # Place exact buffers AND s_q/s_k at non-sequential slots [5, 2] inside a 7-slot pool (poison unused slots!)
        slots = [5, 2][:B]
        k_ex_pool = torch.randn((7, H_kv, T_ex + 16, D), device=dev, dtype=torch.bfloat16) * 5.0
        v_ex_pool = torch.randn((7, H_kv, T_ex + 16, D), device=dev, dtype=torch.bfloat16) * 5.0
        s_q_pool = torch.randn((7, H_kv, D), device=dev, dtype=torch.float32) * 10.0 if use_cs else None
        s_k_pool = torch.randn((7, H_kv, D), device=dev, dtype=torch.float32) * 10.0 if use_cs else None
        for b, sid in enumerate(slots):
            k_ex_pool[sid, :, :T_ex, :].copy_(k_ex[b])
            v_ex_pool[sid, :, :T_ex, :].copy_(v_ex[b])
            if use_cs:
                s_q_pool[sid].copy_(s_q[b])
                s_k_pool[sid].copy_(s_k[b])
        sl_t = torch.tensor(slots, device=dev, dtype=torch.int32)

        o_p, lse_p = cik.cuda_v3_paged_decode(
            q, k_ex_pool[:, :, :T_ex, :], v_ex_pool[:, :, :T_ex, :],
            pool, pt, nc, tex, T_far // 32, signs, cfg, q_scale=scale,
            signs_q=s_q_pool, signs_k=s_k_pool, omega_rms=om, stride_m=stride_m,
            k_ex_slot_ids=sl_t, return_lse=True,
        )
        # Also exercise fused k_new_raw/v_new_raw append against poisoned s_k_pool (unit-tests ex_bh on sk_ptr!)
        if use_cs:
            k_ex_pool_app = k_ex_pool.clone()
            v_ex_pool_app = v_ex_pool.clone()
            for b, sid in enumerate(slots):
                k_ex_pool_app[sid, :, T_ex - 1, :].fill_(99.0)  # poison last slot; fused append must overwrite it!
                v_ex_pool_app[sid, :, T_ex - 1, :].fill_(99.0)
            o_app, lse_app = cik.cuda_v3_paged_decode(
                q, k_ex_pool_app[:, :, :T_ex, :], v_ex_pool_app[:, :, :T_ex, :],
                pool, pt, nc, tex, T_far // 32, signs, cfg, q_scale=scale,
                k_new_raw=k_full[:, :, -1:, :].contiguous(), v_new_raw=v_full[:, :, -1:, :].contiguous(),
                signs_q=s_q_pool, signs_k=s_k_pool, omega_rms=om, stride_m=stride_m,
                k_ex_slot_ids=sl_t, return_lse=True,
            )
            assert (lse_app - lse_p).abs().max().item() < 1e-4, f"k_new_raw ex_bh sk_ptr LSE diff: {(lse_app - lse_p).abs().max()}"
            assert (o_app.float() - o_p.float()).abs().max().item() < 2e-3

        # Strict contig vs paged LSE & output check + strict FP32 100%-T2 IsoCast reference LSE & output parity!
        assert (lse_c - lse_p).abs().max().item() < 1e-4, f"contig vs paged LSE diff: {(lse_c - lse_p).abs().max()}"
        assert (o_c.float() - o_p.float()).abs().max().item() < 2e-3
        q_g_raw = q.float().view(B, H_kv, G, D) * (lam_d.unsqueeze(2) if lam_d is not None else 1.0)
        q_g = ica._rot_fwd(q_g_raw, use_stride) * scale
        c_B = k_cells_b.float().mean(dim=-2).to(torch.bfloat16)
        v_mean = v_cells_b.float().mean(dim=-2).to(torch.bfloat16)
        k_msb_p, k_lsb_p, k_rms, _ = ica.pack_tree_k(k_cells_b.float() - c_B.float().unsqueeze(-2), use_fp8_codebooks=True)
        v_q4_p, v_scale = ica.pack_lm4_v(v_cells_b.float() - v_mean.float().unsqueeze(-2), use_fp8_codebooks=True)
        s_ex = torch.einsum("bhgd,bhtd->bhgt", q_g, k_ex.float())
        s_cent = torch.einsum("bhgd,bhcd->bhgc", q_g, c_B.float())
        k4 = ica.unpack_4bit_tree_k(k_msb_p, k_lsb_p, k_rms, use_fp8_codebooks=True)
        v4 = v_mean.float().unsqueeze(-2) + ica.unpack_lm4_v(v_q4_p, v_scale, use_fp8_codebooks=True)
        s_f = (s_cent.unsqueeze(-1) + torch.einsum("bhgd,bhcnd->bhgcn", q_g, k4)).reshape(B, H_kv, G, -1)
        s_all = torch.cat([s_ex, s_f], dim=-1)
        lse_ref = torch.logsumexp(s_all, dim=-1).reshape(B, H_q)
        v_all = torch.cat([v_ex.float(), v4.reshape(B, H_kv, -1, D)], dim=2)
        o_ref = ica._rot_inv(torch.einsum("bhgt,bhtd->bhgd", torch.softmax(s_all, dim=-1), v_all).view(B, H_q, 1, D), use_stride).transpose(1, 2)
        lse_err = (lse_p - lse_ref).abs().max().item()
        out_rl2 = ((o_p.float() - o_ref).norm() / o_ref.norm()).item()
        worst_lse_err = max(worst_lse_err, lse_err)
        worst_out_rl2 = max(worst_out_rl2, out_rl2)
        assert lse_err < 3e-3 and out_rl2 < 5e-3, f"D={D} G={G} cs={use_cs}: lse_err={lse_err} out_rl2={out_rl2}"

    # 1c. Direct ragged cuda_v3_paged_decode with C_b == 0 mixed with C_b > 0 AND empty (C_b == 0, T_ex == 0)!
    H_kv, G, D = 4, 4, 128
    H_q = H_kv * G
    signs = ica.get_rademacher(D, dev)
    pool = cik.PagedIsoCastPool(4, H_kv, D, dev, allow_grow=False)
    k_far = torch.randn(1, H_kv, 512, D, device=dev, dtype=torch.bfloat16) * 0.4
    v_far = torch.randn(1, H_kv, 512, D, device=dev, dtype=torch.bfloat16) * 0.4
    w_ph128 = ica.compute_phase_weights(None, D, D, cfg, dev)
    pool.pack_into_pages(k_far, v_far, signs, [2], w_d=w_ph128, stride_m=2)
    q3 = torch.randn(3, H_q, 1, D, device=dev, dtype=torch.bfloat16) * 0.4
    # b=0: C=16, T_ex=32; b=1: C=0, T_ex=48 (exact only!); b=2: C=0, T_ex=0 (completely empty!)
    k_raw_b1 = torch.randn(1, H_kv, 48, D, device=dev, dtype=torch.bfloat16) * 0.4
    v_raw_b1 = torch.randn(1, H_kv, 48, D, device=dev, dtype=torch.bfloat16) * 0.4
    k_ex_p = torch.zeros((6, H_kv, 64, D), device=dev, dtype=torch.bfloat16)
    v_ex_p = torch.zeros((6, H_kv, 64, D), device=dev, dtype=torch.bfloat16)
    cik.transform_exact_v3_cuda(k_raw_b1[:, :, :32, :].contiguous(), v_raw_b1[:, :, :32, :].contiguous(), signs, None, k_ex_p[4:5], v_ex_p[4:5], 0, 2)
    cik.transform_exact_v3_cuda(k_raw_b1, v_raw_b1, signs, None, k_ex_p[1:2], v_ex_p[1:2], 0, 2)
    pt3 = torch.tensor([[2], [0], [0]], device=dev, dtype=torch.int32)
    nc3 = torch.tensor([16, 0, 0], device=dev, dtype=torch.int32)
    tex3 = torch.tensor([32, 48, 0], device=dev, dtype=torch.int32)
    sl3 = torch.tensor([4, 1, 5], device=dev, dtype=torch.int32)
    o3, lse3 = cik.cuda_v3_paged_decode(
        q3, k_ex_p[:, :, :48, :], v_ex_p[:, :, :48, :],
        pool, pt3, nc3, tex3, 16, signs, cfg, q_scale=D ** -0.5,
        stride_m=2, k_ex_slot_ids=sl3, return_lse=True,
    )
    assert torch.isfinite(o3).all() and torch.isfinite(lse3).all()
    # b=1 has C=0 (exact-only): must match FP32 exact attention & exact LSE to BF16 precision!
    o_b1_ref, lse_b1_ref = _exact_fp32_attn_and_lse(q3[1:2], k_raw_b1, v_raw_b1, D ** -0.5)
    b1_lse_err = (lse3[1:2] - lse_b1_ref).abs().max().item()
    b1_rl2 = ((o3[1:2].float() - o_b1_ref).norm() / o_b1_ref.norm()).item()
    assert b1_lse_err < 2e-3 and b1_rl2 < 5e-3, f"C==0 paged decode mismatch: lse={b1_lse_err}, rl2={b1_rl2}"
    # b=2 has C=0, T_ex=0: must return finite -1e30 LSE and zero output (no NaNs!)
    assert (lse3[2] == -1e30).all() and (o3[2] == 0.0).all()

    # 1d. Verify power-of-2 _WORKSPACES bucketing across varied tail sizes bt=1..31
    cik._WORKSPACES.clear()
    for bt in (1, 3, 7, 13, 19, 25, 31):
        qb = torch.randn(bt, H_q, 1, D, device=dev, dtype=torch.bfloat16) * 0.3
        cik.cuda_v3_paged_decode(
            qb, k_ex_p[:, :, :32, :], v_ex_p[:, :, :32, :],
            pool, pt3[:1].expand(bt, 1).contiguous(),
            torch.full((bt,), 16, device=dev, dtype=torch.int32),
            torch.full((bt,), 32, device=dev, dtype=torch.int32),
            16, signs, cfg, q_scale=D ** -0.5, stride_m=2,
            k_ex_slot_ids=torch.full((bt,), 4, device=dev, dtype=torch.int32), return_lse=True,
        )
    assert len(cik._WORKSPACES) <= 6, f"Expected <= 6 power-of-2 workspace buckets, got {len(cik._WORKSPACES)}"
    print(f"  Direct return_lse & ragged C=0/empty/slot_ids/buckets: PASS (exact C=0 lse_err={b1_lse_err:.2e}, rl2={b1_rl2:.4f}, 4b worst_lse={worst_lse_err:.4f}, ws_buckets={len(cik._WORKSPACES)})")


@torch.no_grad()
def test_static_pool_lru_oom_and_multiturn_hits(dev: torch.device):
    print("=== Test 2: Static VRAM Budget + True LRU + Atomic OOM Rollback + Multi-Turn Prefix Hit ===")
    # 2a. Test StaticLayerPoolManager(vram_budget_bytes=...) directly & mutual-exclusion guard
    mgr_budget = StaticLayerPoolManager(num_layers=2, H_kv=4, D=128, device=dev, vram_budget_bytes=2 * 1024 * 1024)
    assert mgr_budget.num_pages >= 2 and all(not p.allow_grow for p in mgr_budget.pools)
    try:
        StaticLayerPoolManager(num_layers=2, H_kv=4, D=128, device=dev, num_pages=4, vram_budget_bytes=1024 * 1024)
        raise AssertionError("Should reject specifying both num_pages and vram_budget_bytes")
    except ValueError:
        pass

    cfg = ica.CascadeConfig(); cfg.set_preset("balanced")
    # 3-page static pool to test TRUE LRU ordering (not FIFO/LIFO!)
    eng_lru = PagedIsoCastEngine(num_layers=2, H_q=32, H_kv=4, D=128, device=dev, cfg=cfg, num_pages=3, max_active_seqs=4)
    torch.manual_seed(7)
    def _mk_seq(base, L):
        toks = list(range(base, base + L))
        q = torch.randn(2, 1, 32, L, 128, device=dev, dtype=torch.bfloat16) * 0.4
        k = torch.randn(2, 1, 4, L, 128, device=dev, dtype=torch.bfloat16) * 0.4
        v = torch.randn(2, 1, 4, L, 128, device=dev, dtype=torch.bfloat16) * 0.4
        k[:, :, :, :4, :] *= 2.0
        return toks, q, k, v

    tokA, qA, kA, vA = _mk_seq(1000, 700)   # 1 SB
    tokB, qB, kB, vB = _mk_seq(3000, 700)   # 1 SB
    tokC, qC, kC, vC = _mk_seq(5000, 700)   # 1 SB
    tokD, qD, kD, vD = _mk_seq(7000, 700)   # 1 SB

    for rid, (tk, q, k, v) in [("A", (tokA, qA, kA, vA)), ("B", (tokB, qB, kB, vB)), ("C", (tokC, qC, kC, vC))]:
        for l in range(2):
            eng_lru.prefill_chunk(l, rid, tk, q[l], k[l], v[l])
    pidA, pidB, pidC = eng_lru.requests["A"].page_ids[0], eng_lru.requests["B"].page_ids[0], eng_lru.requests["C"].page_ids[0]
    # Release in order A, B, C -> LRU queue is [A (oldest), B, C (newest)]
    eng_lru.release_request("A"); eng_lru.release_request("B"); eng_lru.release_request("C")
    # Touch A (prefix hit!) and release -> LRU queue MUST become [B (oldest), C, A (newest)]!
    for l in range(2):
        eng_lru.prefill_chunk(l, "A_reuse", tokA, qA[l], kA[l], vA[l])
    assert eng_lru.prefix_cache_hits == 1 and eng_lru.requests["A_reuse"].page_ids == [pidA]
    eng_lru.release_request("A_reuse")
    # Allocate D (needs 1 page) -> MUST evict B (NOT A or C)!
    for l in range(2):
        eng_lru.prefill_chunk(l, "D", tokD, qD[l], kD[l], vD[l])
    assert eng_lru.requests["D"].page_ids == [pidB], f"Expected LRU to evict B={pidB}, got {eng_lru.requests['D'].page_ids}"
    # Verify A and C are still cached!
    assert eng_lru.block_mgr.num_cached_evictable == 2
    eng_lru.release_request("D")

    # 2b. Atomic Partial-OOM Rollback & Zero Cache Poisoning Test!
    # Pin 2 pages (C + D -> 1 page evictable = A). Now request E matches A (1 hit) + needs 2 NEW pages
    # (only 0 free + 0 remaining evictable!) -> MUST fail OOM atomically with ZERO leaked pages/refcounts/poison!
    for l in range(2):
        eng_lru.prefill_chunk(l, "pinC", tokC, qC[l], kC[l], vC[l])
        eng_lru.prefill_chunk(l, "pinD", tokD, qD[l], kD[l], vD[l])
    # Also test partial OOM when 1 free page exists and request needs 2 new pages:
    # Unpin D so 1 page is evictable + A is hit -> still needs 2 new pages with only 1 available -> OOM!
    eng_lru.release_request("pinD")
    tokE = tokA[:516] + list(range(90000, 90000 + 1200))  # matches SB0(A) + needs SB1, SB2 (2 new pages, only 1 available!)
    qE = torch.cat([qA[:, :, :, :516], torch.randn(2, 1, 32, 1200, 128, device=dev, dtype=torch.bfloat16) * 0.4], dim=3)
    kE = torch.cat([kA[:, :, :, :516], torch.randn(2, 1, 4, 1200, 128, device=dev, dtype=torch.bfloat16) * 0.4], dim=3)
    vE = torch.cat([vA[:, :, :, :516], torch.randn(2, 1, 4, 1200, 128, device=dev, dtype=torch.bfloat16) * 0.4], dim=3)
    oom_raised = False
    try:
        eng_lru.prefill_chunk(0, "req_E_oom", tokE, qE[0], kE[0], vE[0])
    except RuntimeError as e:
        assert "OOM" in str(e)
        oom_raised = True
    assert oom_raised, "Expected atomic partial-OOM!"
    assert "req_E_oom" not in eng_lru.requests, "Failed auto-created request leaked in self.requests!"
    assert len(eng_lru.exact_pool._free) == 3, f"ExactTailPool slot leaked on OOM: free={len(eng_lru.exact_pool._free)}"
    # Verify A's refcount is STILL 0 (in LRU), D is STILL 0 (in LRU), C is pinned, and NO poisoned hashes exist!
    assert eng_lru.block_mgr.num_cached_evictable == 2 and eng_lru.block_mgr.num_free_pages == 0
    assert len(eng_lru.block_mgr._hash_to_node) == 3
    # Verify req_id reuse works immediately & A still hits cleanly!
    for l in range(2):
        eng_lru.prefill_chunk(l, "req_E_oom", tokA, qA[l], kA[l], vA[l])
    assert eng_lru.requests["req_E_oom"].page_ids == [pidA]
    # Also test freeing a C == 0 request cleanly!
    for l in range(2):
        eng_lru.prefill_chunk(l, "short_c0", tokA[:200], qA[l, :, :, :200], kA[l, :, :, :200], vA[l, :, :, :200])
    assert eng_lru.requests["short_c0"].page_ids == []
    eng_lru.release_request("short_c0")
    eng_lru.release_request("req_E_oom")
    eng_lru.release_request("pinC")
    assert eng_lru.block_mgr.num_cached_evictable == 3 and len(eng_lru.exact_pool._free) == 4
    print("  Static VRAM budget + True LRU order + Atomic partial-OOM rollback + C==0 free: PASS")

    # 2c. Multi-Turn Prefix Hit (old_sb > 0) MUST NOT overwrite Request A's live pinned pages!
    eng = PagedIsoCastEngine(num_layers=2, H_q=32, H_kv=4, D=128, device=dev, cfg=cfg, num_pages=8, max_active_seqs=4)
    # Full 3-SB prefix (4 + 1536 + 200 = 1740 tokens)
    tok_long, qL, kL, vL = _mk_seq(50000, 1740)
    for l in range(2):
        eng.prefill_chunk(l, "req_A", tok_long, qL[l], kL[l], vL[l])
    assert len(eng.requests["req_A"].page_ids) == 3 and eng.prefix_cache_misses == 3
    # Snapshot physical page bytes for SB1 and SB2 of req_A to prove they are NOT overwritten!
    pid1, pid2 = eng.requests["req_A"].page_ids[1], eng.requests["req_A"].page_ids[2]
    snap_p1_l0 = eng.pool_mgr.pools[0].plane_p1[[pid1, pid2]].clone()
    snap_p1_l1 = eng.pool_mgr.pools[1].plane_p1[[pid1, pid2]].clone()

    # req_B arrives chunked: Turn 1 = first 700 tokens (1 SB hit on SB0), Turn 2 = remaining 1040 tokens (closes SB1, SB2 -> MUST HIT req_A's live pages!)
    for l in range(2):
        eng.prefill_chunk(l, "req_B", tok_long[:700], qL[l, :, :, :700], kL[l, :, :, :700], vL[l, :, :, :700])
    assert eng.prefix_cache_hits == 1 and eng.requests["req_B"].page_ids == eng.requests["req_A"].page_ids[:1]
    for l in range(2):
        eng.prefill_chunk(l, "req_B", tok_long[700:], qL[l, :, :, 700:], kL[l, :, :, 700:], vL[l, :, :, 700:])
    assert eng.prefix_cache_hits == 3 and eng.prefix_cache_misses == 3, (
        f"Expected multi-turn old_sb>0 prefix hits! hits={eng.prefix_cache_hits}, misses={eng.prefix_cache_misses}"
    )
    assert eng.requests["req_B"].page_ids == eng.requests["req_A"].page_ids
    # Physical bytes of pid1, pid2 MUST be byte-for-byte untouched!
    assert torch.equal(eng.pool_mgr.pools[0].plane_p1[[pid1, pid2]], snap_p1_l0)
    assert torch.equal(eng.pool_mgr.pools[1].plane_p1[[pid1, pid2]], snap_p1_l1)

    # Verify shared decode on req_B matches an independent unshared engine within BF16 atomic tolerance (rel_l2 < 1e-3)
    eng_fresh = PagedIsoCastEngine(num_layers=2, H_q=32, H_kv=4, D=128, device=dev, cfg=cfg, num_pages=8, max_active_seqs=2)
    for l in range(2):
        eng_fresh.prefill_chunk(l, "fresh_B", tok_long, qL[l], kL[l], vL[l])
    q_d = torch.randn(2, 1, 32, 1, 128, device=dev, dtype=torch.bfloat16) * 0.4
    k_d = torch.randn(2, 1, 4, 1, 128, device=dev, dtype=torch.bfloat16) * 0.4
    v_d = torch.randn(2, 1, 4, 1, 128, device=dev, dtype=torch.bfloat16) * 0.4
    worst_sh_rl2 = 0.0
    for l in range(2):
        o_sh = eng.decode_batch(l, ["req_B"], [88888], q_d[l], k_d[l], v_d[l])
        o_fr = eng_fresh.decode_batch(l, ["fresh_B"], [88888], q_d[l], k_d[l], v_d[l])
        rl2 = ((o_sh.float() - o_fr.float()).norm() / o_fr.float().norm().clamp(min=1e-6)).item()
        worst_sh_rl2 = max(worst_sh_rl2, rl2)
        assert rl2 < 1e-3, f"Layer {l} shared vs fresh rel_l2={rl2}"
    assert all(p._generation == 0 for p in eng.pool_mgr.pools)
    print(f"  Multi-turn (old_sb>0) prefix hit + zero overwrite + fresh parity: PASS (rel_l2={worst_sh_rl2:.2e})")


@torch.no_grad()
def test_multiturn_and_chunked_prefill(dev: torch.device):
    print("=== Test 3: Multi-Layer Multi-Turn & Chunked Prefill (FlashAttn LSE Merge over Packed Pages) ===")
    cfg = ica.CascadeConfig(); cfg.set_preset("balanced"); cfg.eps = 1e-6  # 100% T2 for tight parity
    H_q, H_kv, D = 32, 4, 128
    torch.manual_seed(11)

    eng = PagedIsoCastEngine(num_layers=2, H_q=H_q, H_kv=H_kv, D=D, device=dev, cfg=cfg, num_pages=16, max_active_seqs=4)
    T1, T2, T3 = 1200, 550, 120  # T2 & T3 both > q_tile_past=32 (multi-tile past attend!)
    T_tot = T1 + T2 + T3
    toks = list(range(1000, 1000 + T_tot))
    Q = torch.randn(2, 1, H_q, T_tot, D, device=dev, dtype=torch.bfloat16) * 0.4
    K = torch.randn(2, 1, H_kv, T_tot, D, device=dev, dtype=torch.bfloat16) * 0.4
    V = torch.randn(2, 1, H_kv, T_tot, D, device=dev, dtype=torch.bfloat16) * 0.4
    for l in range(2):
        K[l, :, :, :4, :] *= 2.0
        V[l, :, :, :4, :] *= 1.5
        # Needles in Turn 1 (far page), Turn 2 (tile 0 and tile 3!), and Turn 3 (tile 2!)
        K[l, :, :, 40, :] = Q[l, :, ::8, T1 + 10, :] * 3.0
        K[l, :, :, T1 + 5, :] = Q[l, :, ::8, T1 + 10, :] * 3.0
        K[l, :, :, 300, :] = Q[l, :, ::8, T1 + 100, :] * 3.0
        K[l, :, :, 800, :] = Q[l, :, ::8, T1 + T2 + 75, :] * 3.0

    o1_l, o2_l, o3_l = [], [], []
    for l in range(2):
        o1_l.append(eng.prefill_chunk(l, "mt", toks[:T1], Q[l, :, :, :T1], K[l, :, :, :T1], V[l, :, :, :T1]))
    assert len(eng.requests["mt"].page_ids) == 2
    for l in range(2):
        o2_l.append(eng.prefill_chunk(l, "mt", toks[T1 : T1 + T2], Q[l, :, :, T1 : T1 + T2], K[l, :, :, T1 : T1 + T2], V[l, :, :, T1 : T1 + T2]))
    assert len(eng.requests["mt"].page_ids) == 3
    for l in range(2):
        o3_l.append(eng.prefill_chunk(l, "mt", toks[T1 + T2 :], Q[l, :, :, T1 + T2 :], K[l, :, :, T1 + T2 :], V[l, :, :, T1 + T2 :]))
    assert len(eng.requests["mt"].page_ids) == 3

    # Verify ALL layers, ALL turns (rl2_t1, rl2_t2, rl2_t3 vs unquantized BF16 SDPA — on isotropic zero-mean
    # Gaussian V, 4-bit Lloyd-Max MSE=0.0095 gives ~0.08-0.10 theoretical floor), AND multi-tile needle min-cosine!
    for l in range(2):
        out_sdpa = F.scaled_dot_product_attention(Q[l], K[l], V[l], is_causal=True, scale=D ** -0.5, enable_gqa=True).transpose(1, 2)
        rl2_t1 = ((o1_l[l].float() - out_sdpa[:, :T1].float()).norm() / out_sdpa[:, :T1].float().norm()).item()
        rl2_t2 = ((o2_l[l].float() - out_sdpa[:, T1 : T1 + T2].float()).norm() / out_sdpa[:, T1 : T1 + T2].float().norm()).item()
        rl2_t3 = ((o3_l[l].float() - out_sdpa[:, T1 + T2 :].float()).norm() / out_sdpa[:, T1 + T2 :].float().norm()).item()
        c1_all = F.cosine_similarity(o2_l[l][:, 10].float(), out_sdpa[:, T1 + 10].float(), dim=-1)
        c2_all = F.cosine_similarity(o2_l[l][:, 100].float(), out_sdpa[:, T1 + 100].float(), dim=-1)
        c3_all = F.cosine_similarity(o3_l[l][:, 75].float(), out_sdpa[:, T1 + T2 + 75].float(), dim=-1)
        c_n1, c_n2, c_n3 = c1_all.min().item(), c2_all.min().item(), c3_all.min().item()
        assert rl2_t1 < 1e-3 and rl2_t2 < 0.12 and rl2_t3 < 0.12, f"L{l} rl2_t1={rl2_t1}, t2={rl2_t2}, t3={rl2_t3}"
        assert min(c_n1, c_n2, c_n3) > 0.988 and min(c1_all.mean().item(), c2_all.mean().item(), c3_all.mean().item()) > 0.994, (
            f"L{l} needle cos min=({c_n1:.4f}, {c_n2:.4f}, {c_n3:.4f})"
        )

    # Verify BOTH tile-0 (tok 0) AND tile-2 (tok 75 > q_tile_past=32) LSE merge match direct 1-step decode (< 3e-3)!
    eng_cmp = PagedIsoCastEngine(num_layers=2, H_q=H_q, H_kv=H_kv, D=D, device=dev, cfg=cfg, num_pages=16, max_active_seqs=4)
    for l in range(2):
        eng_cmp.prefill_chunk(l, "cmp", toks[: T1 + T2], Q[l, :, :, : T1 + T2], K[l, :, :, : T1 + T2], V[l, :, :, : T1 + T2])
    eng_cmp75 = PagedIsoCastEngine(num_layers=2, H_q=H_q, H_kv=H_kv, D=D, device=dev, cfg=cfg, num_pages=16, max_active_seqs=4)
    for l in range(2):
        eng_cmp75.prefill_chunk(l, "cmp75", toks[: T1 + T2 + 75], Q[l, :, :, : T1 + T2 + 75], K[l, :, :, : T1 + T2 + 75], V[l, :, :, : T1 + T2 + 75])
    max_merge_err = 0.0
    max_tile2_err = 0.0
    for l in range(2):
        o_dec0 = eng_cmp.decode_batch(l, ["cmp"], [toks[T1 + T2]], Q[l, :, :, T1 + T2 : T1 + T2 + 1],
                                      K[l, :, :, T1 + T2 : T1 + T2 + 1], V[l, :, :, T1 + T2 : T1 + T2 + 1])
        err0 = ((o3_l[l][:, :1].float() - o_dec0.float()).norm() / o_dec0.float().norm().clamp(min=1e-6)).item()
        o_dec75 = eng_cmp75.decode_batch(l, ["cmp75"], [toks[T1 + T2 + 75]], Q[l, :, :, T1 + T2 + 75 : T1 + T2 + 76],
                                         K[l, :, :, T1 + T2 + 75 : T1 + T2 + 76], V[l, :, :, T1 + T2 + 75 : T1 + T2 + 76])
        err75 = ((o3_l[l][:, 75:76].float() - o_dec75.float()).norm() / o_dec75.float().norm().clamp(min=1e-6)).item()
        max_merge_err = max(max_merge_err, err0)
        max_tile2_err = max(max_tile2_err, err75)
        assert err0 < 3e-3 and err75 < 3e-3, f"L{l} LSE merge vs decode err0={err0} err75={err75}"
    print(f"  2L Multi-turn (1200+550+120, multi-tile): T1={rl2_t1:.5f} T2={rl2_t2:.4f} T3={rl2_t3:.4f} needle_minCos={min(c_n1,c_n2,c_n3):.5f} merge_t0={max_merge_err:.5f} merge_t75={max_tile2_err:.5f}")

    # Optional real Qwen3-30B-A3B 8K chunked prefill check (set ISOCAST_QWEN_8K_SNAPSHOT to enable)
    qwen_8k = os.environ.get("ISOCAST_QWEN_8K_SNAPSHOT", "")
    if qwen_8k and os.path.exists(qwen_8k):
        snap = torch.load(qwen_8k, map_location="cpu", weights_only=False)
        ld = snap["layers"][19]
        kr = ld["k"].to(dev).contiguous()
        vr = ld["v"].to(dev).contiguous()
        qr = ld["q"].to(dev).contiguous()
        # Independent random non-leaking queries for positions 0..8190; real captured query ONLY at pos 8191!
        # (Also disable live_q_sb0 here? No, keep live_q_sb0 enabled with non-leaking isotropic Q so SB0 gauge
        # sees ZERO information about qr, strictly testing causal zero-leakage chunked prefill!)
        q_nonleak = torch.randn(1, H_q, 8191, D, device=dev, dtype=torch.bfloat16) * qr.float().std().item()
        qr_seq = torch.cat([q_nonleak, qr], dim=2).contiguous()
        cfg_real = ica.CascadeConfig(); cfg_real.set_preset("balanced")
        eng_r = PagedIsoCastEngine(num_layers=1, H_q=H_q, H_kv=H_kv, D=D, device=dev, cfg=cfg_real, num_pages=24, max_active_seqs=2)
        toks_r = list(range(8192))
        eng_r.prefill_chunk(0, "qwen_mt", toks_r[:4096], qr_seq[:, :, :4096], kr[:, :, :4096], vr[:, :, :4096])
        eng_r.prefill_chunk(0, "qwen_mt", toks_r[4096:6144], qr_seq[:, :, 4096:6144], kr[:, :, 4096:6144], vr[:, :, 4096:6144])
        o_r3 = eng_r.prefill_chunk(0, "qwen_mt", toks_r[6144:8192], qr_seq[:, :, 6144:8192], kr[:, :, 6144:8192], vr[:, :, 6144:8192])
        o_exact_last = F.scaled_dot_product_attention(qr, kr, vr, scale=D ** -0.5, enable_gqa=True).transpose(1, 2)
        rl2_real = (o_r3[:, -1:].float() - o_exact_last.float()).norm(dim=-1) / o_exact_last.float().norm(dim=-1).clamp(min=1e-6)
        print(f"  Real Qwen3 8K chunked (4K+2K+2K, zero query leak) balanced: mean_rl2={rl2_real.mean().item():.4f}, max_rl2={rl2_real.max().item():.4f}")
        assert rl2_real.mean().item() < 0.03 and rl2_real.max().item() < 0.14

    # Short Turn 1 (C==0 raw) -> Turn 2 crossing SB0 -> Turn 3 over packed pages!
    cfg_bal = ica.CascadeConfig(); cfg_bal.set_preset("balanced")
    eng2 = PagedIsoCastEngine(num_layers=1, H_q=H_q, H_kv=H_kv, D=D, device=dev, cfg=cfg_bal, num_pages=16, max_active_seqs=4)
    o_a = eng2.prefill_chunk(0, "short_mt", toks[:300], Q[0, :, :, :300], K[0, :, :, :300], V[0, :, :, :300])
    assert len(eng2.requests["short_mt"].page_ids) == 0 and eng2.requests["short_mt"].ex_is_raw is True
    o_b = eng2.prefill_chunk(0, "short_mt", toks[300:900], Q[0, :, :, 300:900], K[0, :, :, 300:900], V[0, :, :, 300:900])
    assert len(eng2.requests["short_mt"].page_ids) == 1 and eng2.requests["short_mt"].ex_is_raw is False
    o_c = eng2.prefill_chunk(0, "short_mt", toks[900:1300], Q[0, :, :, 900:1300], K[0, :, :, 900:1300], V[0, :, :, 900:1300])
    assert len(eng2.requests["short_mt"].page_ids) == 2
    out_sdpa0 = F.scaled_dot_product_attention(Q[0], K[0], V[0], is_causal=True, scale=D ** -0.5, enable_gqa=True).transpose(1, 2)
    rl2_a = ((o_a.float() - out_sdpa0[:, :300].float()).norm() / out_sdpa0[:, :300].float().norm()).item()
    rl2_b = ((o_b.float() - out_sdpa0[:, 300:900].float()).norm() / out_sdpa0[:, 300:900].float().norm()).item()
    eng2_cmp = PagedIsoCastEngine(num_layers=1, H_q=H_q, H_kv=H_kv, D=D, device=dev, cfg=cfg_bal, num_pages=16, max_active_seqs=4)
    eng2_cmp.prefill_chunk(0, "s_cmp", toks[:900], Q[0, :, :, :900], K[0, :, :, :900], V[0, :, :, :900])
    o_c_dec0 = eng2_cmp.decode_batch(0, ["s_cmp"], [toks[900]], Q[0, :, :, 900:901], K[0, :, :, 900:901], V[0, :, :, 900:901])
    err_c0 = ((o_c[:, :1].float() - o_c_dec0.float()).norm() / o_c_dec0.float().norm().clamp(min=1e-6)).item()
    print(f"  Short->SB0->Multi-turn (300+600+400) balanced: T1={rl2_a:.5f}, T2={rl2_b:.5f}, T3_tok0_vs_decode={err_c0:.5f}")
    assert rl2_a < 2e-3 and rl2_b < 5e-3 and err_c0 < 4e-3
    print("  Multi-turn & chunked prefill directly over packed pages: PASS")


@torch.no_grad()
def test_ragged_batched_decode_with_pooled_slots_and_sb_closure(dev: torch.device):
    print("=== Test 4: Ragged Batched Decode (B=4, Mixed C=0/16/32/48, Live SB Closure, Recycled Slots) ===")
    cfg = ica.CascadeConfig(); cfg.set_preset("balanced")
    H_q, H_kv, D = 32, 4, 128
    eng = PagedIsoCastEngine(num_layers=2, H_q=H_q, H_kv=H_kv, D=D, device=dev, cfg=cfg, num_pages=24, max_active_seqs=8)
    torch.manual_seed(99)

    # Create & release dummy slots first so active requests receive non-sequential recycled slot IDs!
    for i in range(5):
        eng.create_request(f"d{i}")
    eng.release_request("d1"); eng.release_request("d3")

    base_prefix = list(range(100, 1128))
    tok_lists = [
        list(range(10000, 10000 + 642)),          # r0: C=0 -> crosses SB0 closure on step 2 (0-indexed)!
        list(range(20000, 20000 + 1154)),         # r1: C=16 -> crosses SB1 closure on step 2 (0-indexed)!
        base_prefix + list(range(30000, 30672)),  # r2: C=48 steady-state
        base_prefix + list(range(40000, 40200)),  # r3: shares r2's 2 SBs -> C=32 steady-state
    ]
    rids = ["r0", "r1", "r2", "r3"]
    q_pfx = torch.randn(2, 1, H_q, len(base_prefix), D, device=dev, dtype=torch.bfloat16) * 0.4
    k_pfx = torch.randn(2, 1, H_kv, len(base_prefix), D, device=dev, dtype=torch.bfloat16) * 0.4
    v_pfx = torch.randn(2, 1, H_kv, len(base_prefix), D, device=dev, dtype=torch.bfloat16) * 0.4
    k_pfx[:, :, :, :4, :] *= 2.5
    v_pfx[:, :, :, :4, :] *= 2.0

    solo_engs = [
        PagedIsoCastEngine(num_layers=2, H_q=H_q, H_kv=H_kv, D=D, device=dev, cfg=cfg, num_pages=8, max_active_seqs=2)
        for _ in range(4)
    ]

    for bi, (rid, toks) in enumerate(zip(rids, tok_lists)):
        L = len(toks)
        for l in range(2):
            if bi in (2, 3):
                rem = L - len(base_prefix)
                q = torch.cat([q_pfx[l], torch.randn(1, H_q, rem, D, device=dev, dtype=torch.bfloat16) * 0.4], dim=2)
                k = torch.cat([k_pfx[l], torch.randn(1, H_kv, rem, D, device=dev, dtype=torch.bfloat16) * 0.4], dim=2)
                v = torch.cat([v_pfx[l], torch.randn(1, H_kv, rem, D, device=dev, dtype=torch.bfloat16) * 0.4], dim=2)
            else:
                q = torch.randn(1, H_q, L, D, device=dev, dtype=torch.bfloat16) * 0.4
                k = torch.randn(1, H_kv, L, D, device=dev, dtype=torch.bfloat16) * 0.4
                v = torch.randn(1, H_kv, L, D, device=dev, dtype=torch.bfloat16) * 0.4
                k[:, :, :4, :] *= 2.5
                v[:, :, :4, :] *= 2.0
            eng.prefill_chunk(l, rid, toks, q, k, v)
            solo_engs[bi].prefill_chunk(l, rid, toks, q, k, v)

    slot_ids = [eng.requests[r].slot_id for r in rids]
    assert slot_ids != [0, 1, 2, 3], f"Expected non-sequential recycled slot IDs, got {slot_ids}"
    assert eng.prefix_cache_hits == 2
    assert [len(eng.requests[r].page_ids) for r in rids] == [0, 1, 3, 2]

    # Run 8 ragged decode steps (steps 0..1: r0 raw C=0; step 2: r0 SB0 & r1 SB1 closure; steps 3..7: ALL 4 steady-state!)
    worst_batch_vs_solo = 0.0
    for step in range(8):
        new_toks = [90000 + step * 10 + b for b in range(4)]
        for l in range(2):
            q_d = torch.randn(4, H_q, 1, D, device=dev, dtype=torch.bfloat16) * 0.4
            k_d = torch.randn(4, H_kv, 1, D, device=dev, dtype=torch.bfloat16) * 0.4
            v_d = torch.randn(4, H_kv, 1, D, device=dev, dtype=torch.bfloat16) * 0.4
            out_b = eng.decode_batch(l, rids, new_toks, q_d, k_d, v_d)
            for b in range(4):
                o_solo = solo_engs[b].decode_batch(
                    l, [rids[b]], [new_toks[b]], q_d[b : b + 1], k_d[b : b + 1], v_d[b : b + 1]
                )
                diff = ((out_b[b : b + 1].float() - o_solo.float()).norm() / o_solo.float().norm().clamp(min=1e-6)).item()
                worst_batch_vs_solo = max(worst_batch_vs_solo, diff)
                assert diff < 1e-3, f"Ragged vs solo mismatch step={step} layer={l} b={b} diff={diff}"

    assert [len(eng.requests[r].page_ids) for r in rids] == [1, 2, 3, 2]
    for d in ("d0", "d2", "d4"):
        eng.release_request(d)
    for r in rids:
        eng.release_request(r)
    assert eng.block_mgr.num_free_pages + eng.block_mgr.num_cached_evictable == 24
    assert len(eng.exact_pool._free) == 8
    assert all(p._generation == 0 for p in eng.pool_mgr.pools)
    print(f"  Ragged B=4 (slots={slot_ids}, C=0/16/32/48 -> all_steady, SB0/SB1 closure): PASS (batch_vs_solo={worst_batch_vs_solo:.2e})")


@torch.no_grad()
def test_adversarial_edge_cases(dev: torch.device):
    print("=== Test 5: Adversarial Edge Cases (decode_batch OOM, RoPE Config, Concurrent Dup, Mid-Layer Err, D=256) ===")
    cfg = ica.CascadeConfig(); cfg.set_preset("balanced")
    torch.manual_seed(777)

    # 5a. decode_batch OOM on a boundary-crossing request MUST NOT corrupt surviving steady-state requests!
    # Pool has 2 pages: req_steady pins 1 page (T=700), req_cross pins 1 page (T=1156 -> next step crosses SB1 = needs 3rd page -> OOM!)
    eng = PagedIsoCastEngine(num_layers=2, H_q=32, H_kv=4, D=128, device=dev, cfg=cfg, num_pages=2, max_active_seqs=4)
    solo = PagedIsoCastEngine(num_layers=2, H_q=32, H_kv=4, D=128, device=dev, cfg=cfg, num_pages=4, max_active_seqs=2)
    t_st = list(range(1000, 1700))
    t_cr = list(range(5000, 6156))  # 1156 tokens -> 1 SB, next token 1157 closes SB1!
    qs = torch.randn(2, 1, 32, 700, 128, device=dev, dtype=torch.bfloat16) * 0.4
    ks = torch.randn(2, 1, 4, 700, 128, device=dev, dtype=torch.bfloat16) * 0.4
    vs = torch.randn(2, 1, 4, 700, 128, device=dev, dtype=torch.bfloat16) * 0.4
    ks[:, :, :, :4, :] *= 2.0
    qc = torch.randn(2, 1, 32, 1156, 128, device=dev, dtype=torch.bfloat16) * 0.4
    kc = torch.randn(2, 1, 4, 1156, 128, device=dev, dtype=torch.bfloat16) * 0.4
    vc = torch.randn(2, 1, 4, 1156, 128, device=dev, dtype=torch.bfloat16) * 0.4
    for l in range(2):
        eng.prefill_chunk(l, "steady", t_st, qs[l], ks[l], vs[l])
        solo.prefill_chunk(l, "steady", t_st, qs[l], ks[l], vs[l])
        eng.prefill_chunk(l, "cross", t_cr, qc[l], kc[l], vc[l])
    assert eng.block_mgr.num_free_pages == 0 and eng.block_mgr.num_cached_evictable == 0
    qd = torch.randn(2, 2, 32, 1, 128, device=dev, dtype=torch.bfloat16) * 0.4
    kd = torch.randn(2, 2, 4, 1, 128, device=dev, dtype=torch.bfloat16) * 0.4
    vd = torch.randn(2, 2, 4, 1, 128, device=dev, dtype=torch.bfloat16) * 0.4
    oom_hit = False
    try:
        eng.decode_batch(0, ["steady", "cross"], [9001, 9002], qd[0], kd[0], vd[0])
    except RuntimeError as e:
        assert "OOM" in str(e)
        oom_hit = True
    assert oom_hit and eng._decode_step_plan is None
    # Verify steady request's _layer_t_ex was NOT incremented on layer 0!
    assert eng.requests["steady"]._layer_t_ex[0] == eng.requests["steady"]._layer_t_ex[1]
    assert eng.requests["cross"]._pending_plan is None
    # Preempt/release cross, then decode steady for 3 steps and verify EXACT match vs solo across BOTH layers!
    eng.release_request("cross")
    for step in range(3):
        for l in range(2):
            o_surv = eng.decode_batch(l, ["steady"], [9100 + step], qd[l, :1], kd[l, :1], vd[l, :1])
            o_ref = solo.decode_batch(l, ["steady"], [9100 + step], qd[l, :1], kd[l, :1], vd[l, :1])
            rl2 = ((o_surv.float() - o_ref.float()).norm() / o_ref.float().norm().clamp(min=1e-6)).item()
            assert rl2 < 1e-3, f"Surviving steady request corrupted after batch OOM: step={step} l={l} rl2={rl2}"
    eng.release_request("steady")

    # 5b. rope_theta and custom inv_freq MUST actually affect w_phase!
    e_def = PagedIsoCastEngine(num_layers=1, H_q=16, H_kv=4, D=128, device=dev, cfg=cfg, num_pages=2, max_active_seqs=2)
    e_10k = PagedIsoCastEngine(num_layers=1, H_q=16, H_kv=4, D=128, device=dev, cfg=cfg, num_pages=2, max_active_seqs=2, rope_theta=10000.0)
    custom_inv = torch.linspace(1.0, 1e-4, 64, device=dev, dtype=torch.float32)
    e_inv = PagedIsoCastEngine(num_layers=1, H_q=16, H_kv=4, D=128, device=dev, cfg=cfg, num_pages=2, max_active_seqs=2, inv_freq=custom_inv)
    assert not torch.allclose(e_def.w_phase, e_10k.w_phase), "rope_theta was silently ignored!"
    assert not torch.allclose(e_def.w_phase, e_inv.w_phase), "inv_freq was silently ignored!"

    # 5c. Concurrent duplicate prefix prefill (req1 & req2 both run layer 0 before either commits at layer 1)
    eng_dup = PagedIsoCastEngine(num_layers=2, H_q=32, H_kv=4, D=128, device=dev, cfg=cfg, num_pages=4, max_active_seqs=4)
    eng_dup.prefill_chunk(0, "dup1", t_st, qs[0], ks[0], vs[0])
    eng_dup.prefill_chunk(0, "dup2", t_st, qs[0], ks[0], vs[0])
    eng_dup.prefill_chunk(1, "dup1", t_st, qs[1], ks[1], vs[1])
    eng_dup.prefill_chunk(1, "dup2", t_st, qs[1], ks[1], vs[1])
    assert eng_dup.requests["dup1"].page_ids != eng_dup.requests["dup2"].page_ids
    eng_dup.release_request("dup1")
    eng_dup.release_request("dup2")
    # dup1's page is published (in LRU), dup2's private page went straight to _free_pages -> total 4 pages conserved!
    assert eng_dup.block_mgr.num_free_pages + eng_dup.block_mgr.num_cached_evictable == 4
    assert eng_dup.block_mgr.num_cached_evictable == 1 and eng_dup.block_mgr.num_free_pages == 3

    # 5d. Mid-layer failure (layer_idx=1) on existing multi-turn request cleanly evicts with zero page/slot leaks!
    eng_err = PagedIsoCastEngine(num_layers=2, H_q=32, H_kv=4, D=128, device=dev, cfg=cfg, num_pages=4, max_active_seqs=2)
    for l in range(2):
        eng_err.prefill_chunk(l, "victim", t_st, qs[l], ks[l], vs[l])
    # Start Turn 2 on layer 0 (allocates SB1 unpublished), then trigger failure on layer 1 (bad omega_rms shape)
    t_t2 = list(range(8000, 8600))
    q2 = torch.randn(2, 1, 32, 600, 128, device=dev, dtype=torch.bfloat16) * 0.4
    k2 = torch.randn(2, 1, 4, 600, 128, device=dev, dtype=torch.bfloat16) * 0.4
    v2 = torch.randn(2, 1, 4, 600, 128, device=dev, dtype=torch.bfloat16) * 0.4
    eng_err.prefill_chunk(0, "victim", t_t2, q2[0], k2[0], v2[0])
    err_caught = False
    try:
        eng_err.prefill_chunk(1, "victim", t_t2, q2[1], k2[1], v2[1], omega_rms=torch.ones(1, 1, device=dev))
    except AssertionError:
        err_caught = True
    assert err_caught and "victim" not in eng_err.requests
    assert len(eng_err.exact_pool._free) == 2
    assert eng_err.block_mgr.num_free_pages + eng_err.block_mgr.num_cached_evictable == 4

    # 5d-2. decode_batch mid-layer failure (layer_idx=1) cleanly evicts mutated steady & fallback requests with zero leaks!
    eng_db_err = PagedIsoCastEngine(num_layers=2, H_q=32, H_kv=4, D=128, device=dev, cfg=cfg, num_pages=6, max_active_seqs=4)
    for l in range(2):
        eng_db_err.prefill_chunk(l, "st_req", t_st, qs[l], ks[l], vs[l])
        eng_db_err.prefill_chunk(l, "cr_req", t_cr, qc[l], kc[l], vc[l])
    eng_db_err.decode_batch(0, ["st_req", "cr_req"], [9201, 9202], qd[0], kd[0], vd[0])
    db_err_caught = False
    try:
        eng_db_err.decode_batch(1, ["st_req", "cr_req"], [9201, 9202], qd[1], kd[1], vd[1], omega_rms=torch.ones(1, 1, device=dev))
    except AssertionError:
        db_err_caught = True
    assert db_err_caught and len(eng_db_err.requests) == 0 and eng_db_err._decode_step_plan is None
    assert len(eng_db_err.exact_pool._free) == 4
    assert eng_db_err.block_mgr.num_free_pages + eng_db_err.block_mgr.num_cached_evictable == 6

    # 5e. End-to-end D=256 PagedIsoCastEngine with non-16B-aligned input slice + old_sb>0 multi-turn chunked prefill!
    eng256 = PagedIsoCastEngine(num_layers=2, H_q=16, H_kv=2, D=256, device=dev, cfg=cfg, num_pages=6, max_active_seqs=2)
    # Shift by 1 element in flat view -> 2-byte misalignment (non-16B aligned!)
    q256 = torch.randn(2, 1, 16, 700, 256, device=dev, dtype=torch.bfloat16) * 0.3
    k256_flat = torch.randn(2 * 2 * 700 * 256 + 1, device=dev, dtype=torch.bfloat16) * 0.3
    v256_flat = torch.randn(2 * 2 * 700 * 256 + 1, device=dev, dtype=torch.bfloat16) * 0.3
    k256 = k256_flat[1:].view(2, 1, 2, 700, 256)
    v256 = v256_flat[1:].view(2, 1, 2, 700, 256)
    assert k256[0].data_ptr() % 16 != 0, "Expected non-16B-aligned input slice for D=256 alignment test"
    for l in range(2):
        o_p = eng256.prefill_chunk(l, "d256", t_st, q256[l], k256[l], v256[l])
        assert torch.isfinite(o_p).all()
    # Turn 2 (old_sb=1 -> 2) over packed D=256 pages + FlashAttention LSE merge!
    q256_t2 = torch.randn(2, 1, 16, 550, 256, device=dev, dtype=torch.bfloat16) * 0.3
    k256_t2 = torch.randn(2, 1, 2, 550, 256, device=dev, dtype=torch.bfloat16) * 0.3
    v256_t2 = torch.randn(2, 1, 2, 550, 256, device=dev, dtype=torch.bfloat16) * 0.3
    for l in range(2):
        o_p2 = eng256.prefill_chunk(l, "d256", list(range(20000, 20550)), q256_t2[l], k256_t2[l], v256_t2[l])
        assert torch.isfinite(o_p2).all()
    assert len(eng256.requests["d256"].page_ids) == 2
    for l in range(2):
        o_d = eng256.decode_batch(l, ["d256"], [9999], q256[l, :, :, :1], k256[l, :, :, :1], v256[l, :, :, :1])
        assert torch.isfinite(o_d).all()
    eng256.release_request("d256")

    # Partial-RoPE D=128, d_rot=64 -> verifies should_use_stride selects stride_m=2 cleanly inside PagedIsoCastEngine!
    eng_pr = PagedIsoCastEngine(num_layers=1, H_q=16, H_kv=4, D=128, device=dev, cfg=cfg, num_pages=4, max_active_seqs=2, d_rot=64)
    assert eng_pr.use_stride and eng_pr.stride_m == 2
    q_pr = torch.randn(1, 16, 660, 128, device=dev, dtype=torch.bfloat16) * 0.3
    k_pr = torch.randn(1, 4, 660, 128, device=dev, dtype=torch.bfloat16) * 0.3
    v_pr = torch.randn(1, 4, 660, 128, device=dev, dtype=torch.bfloat16) * 0.3
    assert torch.isfinite(eng_pr.prefill_chunk(0, "pr", list(range(660)), q_pr, k_pr, v_pr)).all()
    assert torch.isfinite(eng_pr.decode_batch(0, ["pr"], [660], q_pr[:, :, :1], k_pr[:, :, :1], v_pr[:, :, :1])).all()
    eng_pr.release_request("pr")
    print("  decode_batch OOM & mid-layer isolation + RoPE config + concurrent dup + D=256/partial-RoPE align: PASS")


if __name__ == "__main__":
    dev = torch.device("cuda:0")
    test_direct_lse_and_paged_kernel_edge_cases(dev)
    test_static_pool_lru_oom_and_multiturn_hits(dev)
    test_multiturn_and_chunked_prefill(dev)
    test_ragged_batched_decode_with_pooled_slots_and_sb_closure(dev)
    test_adversarial_edge_cases(dev)
    print("\nALL PRODUCTION PAGED KV TESTS PASSED!")
