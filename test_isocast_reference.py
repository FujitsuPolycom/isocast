"""
IsoCast v3 (Martingale Posterior Attention) Verification & Stress-Test Suite.
Validates:
  1. Exact IEEE FP8 E4M3 hex bytes & monotone prmt.b32 (0x4234B4C2) nibble-interleaved round-trip.
  2. Exact far-cell byte storage (78.1875 / 150.1875 / 294.1875 B/tok at D=64/128/256; zero pre-unpack leak).
  3. Streaming incremental decode parity across sb0 live-q_sq_sum closure (T0=400 -> 650) and
     super-block closure (T0=1665 -> 1675), plus CascadeCache v3-ABI guard and use_gqa_l2=False path.
  4. All 4 adversarial stress tests (Low-nu1 multi-needle cluster, Canceling-V, 64K uniform diffuse,
     64K semi-diffuse).
  5. Held-out natural-language 8-needle retrieval (16K fast_prefill=True/False, 32K, 64K) on frozen
     Llama-3.1-8B-Instruct using the production v3 FP32 reference across accurate/balanced/fast.
"""

import argparse
import math
import os
import time
import warnings

warnings.filterwarnings("ignore")

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

import isometric_cascade_attn as ica

MODEL_ID = "meta-llama/Llama-3.1-8B-Instruct"


def _get_govreport_val_path() -> str:
    override = os.environ.get("ISOCAST_GOVREPORT_VAL_PATH", "").strip()
    if override:
        return override
    from huggingface_hub import hf_hub_download

    return hf_hub_download(
        repo_id="ccdv/govreport-summarization",
        filename="document/validation-00000-of-00001.parquet",
        repo_type="dataset",
    )


def _prmt_b32_sim(lut_u32: int, sel_u32: int) -> int:
    """Exact software simulation of PTX prmt.b32(lut_u32, 0, sel_u32) for 4 byte selectors in nibbles 0..3."""
    out = 0
    for lane in range(4):
        idx = (sel_u32 >> (4 * lane)) & 0x3
        byte_val = (lut_u32 >> (8 * idx)) & 0xFF
        out |= byte_val << (8 * lane)
    return out


def _pack_nibble_interleaved_16x2b(codes_16) -> int:
    """Packs 16 2-bit codes into uint32 in KERNEL_ABI.md nibble-interleaved order for 1-inst prmt.b32."""
    w = 0
    for i in range(4):
        w |= (int(codes_16[i]) & 3) << (4 * i)
        w |= (int(codes_16[4 + i]) & 3) << (4 * i + 2)
        w |= (int(codes_16[8 + i]) & 3) << (16 + 4 * i)
        w |= (int(codes_16[12 + i]) & 3) << (16 + 4 * i + 2)
    return w


def test_fp8_codebooks_and_prmt():
    print("\n[TEST 1] Exact IEEE FP8 E4M3 Hex Bytes & prmt.b32 (0x4234B4C2) Nibble-Interleaved Round-Trip")
    c2_expected = [(-2.5, 0xC2), (-0.75, 0xB4), (0.75, 0x34), (2.5, 0x42)]
    t_c2 = torch.tensor([v for v, _ in c2_expected], dtype=torch.float32)
    f8_c2 = t_c2.to(torch.float8_e4m3fn)
    assert f8_c2.float().tolist() == [v for v, _ in c2_expected]
    assert f8_c2.view(torch.uint8).tolist() == [h for _, h in c2_expected]

    tree_expected_hex = [0x1F, 0x2B, 0x31, 0x36, 0x39, 0x3C, 0x40, 0x43]
    t_tree = torch.tensor(ica.TREE_POS_MAGS_FP8, dtype=torch.float32)
    f8_tree = t_tree.to(torch.float8_e4m3fn)
    assert f8_tree.float().tolist() == list(ica.TREE_POS_MAGS_FP8)
    assert f8_tree.view(torch.uint8).tolist() == tree_expected_hex

    v_expected_hex = [0x20, 0x2C, 0x32, 0x37, 0x3A, 0x3D, 0x40, 0x43]
    t_v = torch.tensor(ica.C4_POS_MAGS_FP8, dtype=torch.float32)
    f8_v = t_v.to(torch.float8_e4m3fn)
    assert f8_v.float().tolist() == list(ica.C4_POS_MAGS_FP8)
    assert f8_v.view(torch.uint8).tolist() == v_expected_hex

    # Verify nibble-interleaved 2-bit pack + prmt.b32(0x4234B4C2, 0, sel_k) exact FP8 decode
    lut = 0x4234B4C2
    torch.manual_seed(7)
    k_delta = torch.randn(4, 128, dtype=torch.float32) * 0.7
    k_msb_p, k_lsb_p, s_k, k_err = ica.pack_tree_k(k_delta, use_fp8_codebooks=True)
    k_hat1_ref = ica.unpack_2bit_k(k_msb_p, s_k, use_fp8_codebooks=True)
    k_hat2_ref = ica.unpack_4bit_tree_k(k_msb_p, k_lsb_p, s_k, use_fp8_codebooks=True)

    # Check single-ALPHA_2 absorption: s_k stores rms / ALPHA_2 (no double-divide!)
    rms_true = k_delta.pow(2).mean(dim=-1, keepdim=True).sqrt()
    assert (s_k.float() - (rms_true / ica.ALPHA_2).to(torch.float16).float()).abs().max().item() == 0.0
    # Check 4-bit reconstruction strictly improves MSE over 2-bit coarse reconstruction
    mse1 = (k_delta - k_hat1_ref).pow(2).mean().item()
    mse2 = (k_delta - k_hat2_ref).pow(2).mean().item()
    assert mse2 < 0.25 * mse1, f"Expected 4-bit MSE << 2-bit MSE, got {mse2:.5f} vs {mse1:.5f}"

    # Re-pack row 0 codes into nibble-interleaved uint32 and decode via prmt.b32 simulation
    shifts = torch.arange(16, dtype=torch.int32) * 2
    c0_row0 = ((k_msb_p[0].unsqueeze(-1) >> shifts) & 3).reshape(-1).tolist()
    decoded_vals = []
    for grp in range(0, 128, 16):
        w = _pack_nibble_interleaved_16x2b(c0_row0[grp : grp + 16])
        sels = [w & 0x3333, (w >> 2) & 0x3333, (w >> 16) & 0x3333, (w >> 18) & 0x3333]
        for sel in sels:
            packed_fp8 = _prmt_b32_sim(lut, sel)
            bytes4 = torch.tensor([(packed_fp8 >> (8 * b)) & 0xFF for b in range(4)], dtype=torch.uint8)
            decoded_vals.extend(bytes4.view(torch.float8_e4m3fn).float().tolist())
    k_hat1_prmt = torch.tensor(decoded_vals, dtype=torch.float32) * s_k[0, 0].float()
    max_diff = (k_hat1_prmt - k_hat1_ref[0]).abs().max().item()
    assert max_diff == 0.0, f"prmt.b32 mismatch: {max_diff}"
    print(f"  PASS: All 20 FP8 E4M3 hex bytes exact | prmt.b32 max_diff={max_diff:.1e} | MSE 2b={mse1:.5f} -> 4b={mse2:.5f}")


def test_storage_and_streaming_parity(device: torch.device):
    print("\n[TEST 2] Exact Storage Accounting, Streaming sb0/Super-Block Parity, & ABI Guards")
    ica.CFG.set_math_version("v3")
    ica.CFG.set_preset("balanced")

    # 1) Exact storage bytes per far token across D in {64, 128, 256}
    for D, expected_bpt in [(64, 78.1875), (128, 150.1875), (256, 294.1875)]:
        k_h = torch.randn(1, 4, 1024, D, device=device, dtype=torch.float32) * 0.5
        v_h = torch.randn(1, 4, 1024, D, device=device, dtype=torch.float32) * 0.5
        cells = ica.build_packed_cells(k_h, v_h, ica.CFG)
        # Exclude v_ref_state (1 float per KV head, constant O(1) across sequence length)
        nbytes = sum(
            v.numel() * v.element_size()
            for k, v in cells.items()
            if torch.is_tensor(v) and k not in ("k_rms_1d", "v_scale_1d")
        )
        bpt = nbytes / (4 * 1024)
        assert abs(bpt - expected_bpt) < 1e-6, f"D={D}: expected {expected_bpt} B/tok, got {bpt}"
        assert "k_q2_all" not in cells and "k_q4_all" not in cells and "v_full_all" not in cells

    # 2) CascadeCache must cleanly reject v3 ABI (no silent dispatch to legacy v2 Triton kernel)
    cc_layer = ica.CascadeCacheLayer()
    ica.CFG.use_triton_decode = True
    try:
        cc_layer.update(
            torch.randn(1, 4, 8, 128, device=device, dtype=torch.bfloat16),
            torch.randn(1, 4, 8, 128, device=device, dtype=torch.bfloat16),
        )
        raise AssertionError("CascadeCacheLayer.update should have raised RuntimeError under v3 ABI!")
    except RuntimeError as exc:
        assert "KERNEL_ABI.md" in str(exc) or "v2" in str(exc)

    # 3) Streaming incremental parity: short prefill T0=400 crossing sb0 closure (T=645..650),
    #    plus super-block closure T0=1665 crossing 1669..1674, AND use_gqa_l2=False sanity check.
    class DummyMod(torch.nn.Module):
        is_causal = True
        training = False

    torch.manual_seed(123)
    for D, H_q, H_kv, d_rot in [(128, 16, 4, 128), (256, 8, 2, 64)]:
        mod_full = DummyMod()
        mod_stream = DummyMod()
        if d_rot < D:
            mod_full.rotary_ndims = d_rot
            mod_stream.rotary_ndims = d_rot
        G = H_q // H_kv
        om = torch.linspace(0.6, 1.4, G, device=device).unsqueeze(0).expand(H_kv, -1).contiguous()
        om = om / om.pow(2).mean(dim=-1, keepdim=True).sqrt()
        mod_full._ic_omega_rms = om
        mod_stream._ic_omega_rms = om

        # Short prefill T0=400 -> stream to T=650 (crosses token 515 freeze & token 645 sb0 closure!)
        T_tot = 650
        T0 = 400
        q_all = torch.randn(1, H_q, T_tot, D, device=device, dtype=torch.bfloat16) * 0.5
        k_all = torch.randn(1, H_kv, T_tot, D, device=device, dtype=torch.bfloat16) * 0.5
        v_all = torch.randn(1, H_kv, T_tot, D, device=device, dtype=torch.bfloat16) * 0.5

        ica.CFG.set_math_version("v3")
        ica.CFG.set_preset("balanced")
        ica.CFG.fast_prefill = True
        ica.clear_cascade_cache(mod_stream)
        _ = ica.isometric_cascade_forward(mod_stream, q_all[:, :, :T0], k_all[:, :, :T0], v_all[:, :, :T0], None, use_cache=True)
        for t in range(T0, T_tot):
            out_s, _ = ica.isometric_cascade_forward(
                mod_stream, q_all[:, :, t : t + 1], k_all[:, :, : t + 1], v_all[:, :, : t + 1], None, use_cache=True
            )
            if t == T_tot - 1:
                out_last_stream = out_s
        # Full-sequence reference with q_tile_size=1 so exact window matches single-token decode at T_tot-1
        old_qt = ica.CFG.q_tile_size
        ica.CFG.q_tile_size = 1
        out_full, _ = ica.isometric_cascade_forward(mod_full, q_all, k_all, v_all, None, use_cache=False)
        ica.CFG.q_tile_size = old_qt
        diff_sb0 = (out_last_stream.float() - out_full[:, -1:, :, :].float()).abs().max().item()
        assert diff_sb0 < 1e-4, f"sb0 closure mismatch (D={D}, d_rot={d_rot}): {diff_sb0}"

        # Also test super-block closure T0=1665 -> 1675 (far_span 1024 -> 1536)
        T_sb = 1675
        T0_sb = 1665
        q_sb = torch.randn(1, H_q, T_sb, D, device=device, dtype=torch.bfloat16) * 0.5
        k_sb = torch.randn(1, H_kv, T_sb, D, device=device, dtype=torch.bfloat16) * 0.5
        v_sb = torch.randn(1, H_kv, T_sb, D, device=device, dtype=torch.bfloat16) * 0.5
        ica.clear_cascade_cache(mod_stream)
        _ = ica.isometric_cascade_forward(mod_stream, q_sb[:, :, :T0_sb], k_sb[:, :, :T0_sb], v_sb[:, :, :T0_sb], None, use_cache=True)
        for t in range(T0_sb, T_sb):
            out_s2, _ = ica.isometric_cascade_forward(
                mod_stream, q_sb[:, :, t : t + 1], k_sb[:, :, : t + 1], v_sb[:, :, : t + 1], None, use_cache=True
            )
        ica.CFG.q_tile_size = 1
        out_full2, _ = ica.isometric_cascade_forward(mod_full, q_sb, k_sb, v_sb, None, use_cache=False)
        ica.CFG.q_tile_size = old_qt
        diff_sb2 = (out_s2.float() - out_full2[:, -1:, :, :].float()).abs().max().item()
        assert diff_sb2 < 1e-4, f"SB closure mismatch (D={D}, d_rot={d_rot}): {diff_sb2}"

    # 4) Verify non-GQA fallback branch (use_gqa_l2=False) runs cleanly under v3
    ica.CFG.use_gqa_l2 = False
    out_ng, _ = ica.isometric_cascade_forward(mod_full, q_sb[:, :, -1:], k_sb, v_sb, None, use_cache=False)
    ica.CFG.use_gqa_l2 = True
    assert torch.isfinite(out_ng).all().item()

    # 5) Verify multi-layer-type linear-scaled RoPE (e.g. Gemma-3 factor=8.0) in get_module_inv_freq
    class MockGemma3Cfg:
        head_dim = 128
        rope_parameters = {
            "full_attention": {"rope_type": "linear", "factor": 8.0, "rope_theta": 1000000.0},
            "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
        }
    mod_g3_full = DummyMod()
    mod_g3_full.config = MockGemma3Cfg()
    mod_g3_full.layer_type = "full_attention"
    inv_g3 = ica.get_module_inv_freq(mod_g3_full, 128, 128, device)
    assert abs(inv_g3[0].item() - 0.125) < 1e-6, f"Expected Gemma-3 8x-scaled inv_freq[0]=0.125, got {inv_g3[0].item()}"
    print(f"  PASS: Storage exact (78.19 / 150.19 / 294.19 B/t) | sb0 & SB-closure diff < 1e-4 | ABI & Gemma-3 RoPE guards OK")


@torch.no_grad()
def test_four_adversarial_stresses(device: torch.device):
    print("\n[TEST 3] Four Adversarial Stress Tests (v3 vs Old v2 on Low-nu1 Multi-Needle)")

    class DummyMod(torch.nn.Module):
        is_causal = True
        training = False

    def run_single_q(q, k, v, math_ver: str, preset: str = "balanced"):
        mod = DummyMod()
        ica.CFG.set_math_version(math_ver)
        ica.CFG.set_preset(preset)
        ica.CFG.use_triton_decode = False
        ica.CFG.reset()
        out, _ = ica.isometric_cascade_forward(mod, q, k, v, None, use_cache=False)
        out_exact = F.scaled_dot_product_attention(q.float(), k.float(), v.float(), scale=q.shape[-1] ** -0.5, enable_gqa=True).transpose(1, 2)
        cos = F.cosine_similarity(out_exact, out.float(), dim=-1)
        rl2 = (out_exact - out.float()).norm(dim=-1) / out_exact.norm(dim=-1).clamp(min=1e-6)
        t = max(1, ica.CFG.total_pairs)
        b_read = ica.CFG.hbm_bytes_read / (t * ica.CFG.cell_size)
        return (
            cos.min().item(),
            rl2.max().item(),
            100.0 * ica.CFG.pruned / t,
            100.0 * ica.CFG.mono_tail / t,
            100.0 * ica.CFG.tier1_tail / t,
            100.0 * ica.CFG.tier2_active / t,
            b_read,
        )

    # Stress 1: Low-nu1 multi-needle cluster (2 pure nu1==0 cells per KV head, orthogonal v_A perp v_B)
    torch.manual_seed(42)
    B, H_q, H_kv, D, T = 1, 16, 4, 128, 4096
    G = H_q // H_kv
    q = torch.randn(B, H_q, 1, D, device=device, dtype=torch.bfloat16) * 0.6
    q[:, 0::G, :, :] = F.normalize(q[:, 0::G, :, :].float(), dim=-1).to(torch.bfloat16) * 18.0
    k = torch.randn(B, H_kv, T, D, device=device, dtype=torch.bfloat16) * 0.25
    v = torch.randn(B, H_kv, T, D, device=device, dtype=torch.bfloat16) * 0.15
    q0 = F.normalize(q[:, 0::G, 0:1, :].float(), dim=-1)
    u1 = F.normalize(torch.randn(B, H_kv, 1, D, device=device), dim=-1)
    u1 = F.normalize(u1 - (u1 * q0).sum(dim=-1, keepdim=True) * q0, dim=-1)
    v_a = F.normalize(torch.randn(B, H_kv, 1, D, device=device), dim=-1) * 2.5
    v_b = torch.randn(B, H_kv, 1, D, device=device)
    v_b = F.normalize(v_b - (v_b * v_a).sum(dim=-1, keepdim=True) / v_a.pow(2).sum(dim=-1, keepdim=True) * v_a, dim=-1) * 2.5
    noise1 = torch.randn(B, H_kv, 32, D, device=device) * 0.9
    noise2 = torch.randn(B, H_kv, 32, D, device=device) * 0.9
    noise1 = noise1 - (noise1 * u1).sum(dim=-1, keepdim=True) * u1
    noise2 = noise2 - (noise2 * u1).sum(dim=-1, keepdim=True) * u1
    k[:, :, 516:548] = (7.2 * q0 + 22.0 * u1 + noise1).to(torch.bfloat16)
    v[:, :, 516:548] = v_a.expand(-1, -1, 32, -1).to(torch.bfloat16)
    k[:, :, 548:580] = (7.2 * q0 - 22.0 * u1 + noise2).to(torch.bfloat16)
    v[:, :, 548:580] = v_b.expand(-1, -1, 32, -1).to(torch.bfloat16)
    u_big1 = torch.randn(B, H_kv, 1, D, device=device)
    u_big1 = F.normalize(u_big1 - (u_big1 * q0).sum(-1, keepdim=True) * q0 - (u_big1 * u1).sum(-1, keepdim=True) * u1, dim=-1)
    u_big2 = torch.randn(B, H_kv, 1, D, device=device)
    u_big2 = F.normalize(u_big2 - (u_big2 * q0).sum(-1, keepdim=True) * q0 - (u_big2 * u1).sum(-1, keepdim=True) * u1, dim=-1)
    k[:, :, 516:517] = (11.2 * q0 + 22.0 * u1 + 14.0 * u_big1).to(torch.bfloat16)
    k[:, :, 548:549] = (10.4 * q0 - 22.0 * u1 + 14.0 * u_big2).to(torch.bfloat16)

    # Verify Stress 1 actually forms 2 pure zero-variance (nu1 ~= 0) cells per KV head after bisection!
    ica.CFG.set_math_version("v3")
    ica.CFG.set_preset("balanced")
    mod_chk = DummyMod()
    w_chk = ica.compute_phase_weights(mod_chk, D, D, ica.CFG, device)
    lam_chk = ica.compute_act_sb0_gauge(k[:, :, 4:516], D=D, d_rot=D)
    kf_chk = k.float() / lam_chk.unsqueeze(2)
    far_span_chk = ((T - 1 - 128 - 4) // 512) * 512
    _, vc_chk = ica.bisect_cells(
        ica.fwht_rad(kf_chk[:, :, 4 : 4 + far_span_chk]),
        ica.fwht_rad(v[:, :, 4 : 4 + far_span_chk]),
        32, 512, lam_v=0.75, k_raw=kf_chk[:, :, 4 : 4 + far_span_chk],
        phase_cluster=True, d_rot=D, use_stride=False, w_d=w_chk,
    )
    v_std_chk = (vc_chk - vc_chk.mean(dim=-2, keepdim=True)).norm(dim=-1).amax(dim=-1)
    pure_zero_vstd = int((v_std_chk < 1e-4).sum().item())
    cells_chk = ica.build_packed_cells(
        ica.fwht_rad(kf_chk[:, :, 4 : 4 + far_span_chk]),
        ica.fwht_rad(v[:, :, 4 : 4 + far_span_chk]),
        ica.CFG, k_raw=kf_chk[:, :, 4 : 4 + far_span_chk], d_rot=D, use_stride=False, w_d=w_chk,
    )
    pure_zero_nu1 = int((cells_chk["nu1"] < 0.01).sum().item())
    assert pure_zero_vstd == 2 * H_kv and pure_zero_nu1 == 2 * H_kv, (
        f"Expected {2*H_kv} pure zero-variance cells, got v_std={pure_zero_vstd}, nu1<0.01={pure_zero_nu1}"
    )

    def run_slice_q(q_in, k_in, v_in, math_ver: str, head_slice, preset: str = "balanced"):
        mod = DummyMod()
        ica.CFG.set_math_version(math_ver)
        ica.CFG.set_preset(preset)
        ica.CFG.use_triton_decode = False
        ica.CFG.reset()
        out, _ = ica.isometric_cascade_forward(mod, q_in, k_in, v_in, None, use_cache=False)
        out_exact = F.scaled_dot_product_attention(
            q_in.float(), k_in.float(), v_in.float(), scale=q_in.shape[-1] ** -0.5, enable_gqa=True
        ).transpose(1, 2)
        oh, rh = out.float()[:, :, head_slice, :], out_exact[:, :, head_slice, :]
        cos = F.cosine_similarity(oh, rh, dim=-1)
        rl2 = (oh - rh).norm(dim=-1) / rh.norm(dim=-1).clamp(min=1e-6)
        t = max(1, ica.CFG.total_pairs)
        b_read = ica.CFG.hbm_bytes_read / (t * ica.CFG.cell_size)
        return (
            cos.min().item(), rl2.max().item(),
            100.0 * ica.CFG.pruned / t, 100.0 * ica.CFG.mono_tail / t,
            100.0 * ica.CFG.tier1_tail / t, 100.0 * ica.CFG.tier2_active / t, b_read,
        )

    old_s1 = run_slice_q(q, k, v, "v2", slice(0, None, G), "balanced")
    new_s1 = run_slice_q(q, k, v, "v3", slice(0, None, G), "balanced")
    print(f"  Stress 1 (Low-nu1 Multi-Needle, {pure_zero_nu1} pure cells)")
    print(f"    Old v2: minCos={old_s1[0]:.4f} maxRL2={old_s1[1]:.4f} T2={old_s1[5]:4.1f}% B={old_s1[6]:5.1f} B/t")
    print(f"    New v3: minCos={new_s1[0]:.4f} maxRL2={new_s1[1]:.4f} T2={new_s1[5]:4.1f}% B={new_s1[6]:5.1f} B/t")
    assert old_s1[0] < 0.75 and new_s1[0] > 0.99 and new_s1[1] < 0.10

    # Stress 2: Canceling-value needle (single pure cell with exact ||v_mean|| == 0, high nu_max)
    torch.manual_seed(43)
    q2 = torch.randn(1, 16, 1, 128, device=device, dtype=torch.bfloat16) * 0.5
    q2[:, 1::4] = F.normalize(q2[:, 1::4].float(), dim=-1).to(torch.bfloat16) * 16.0
    k2 = torch.randn(1, 4, 4096, 128, device=device, dtype=torch.bfloat16) * 0.5
    v2 = torch.randn(1, 4, 4096, 128, device=device, dtype=torch.bfloat16) * 0.15
    q1_dir = F.normalize(q2[:, 1::4, 0:1].float(), dim=-1)
    u_sep = torch.randn(1, 4, 1, 128, device=device)
    u_sep = F.normalize(u_sep - (u_sep * q1_dir).sum(-1, keepdim=True) * q1_dir, dim=-1)
    u_v = F.normalize(torch.randn(1, 4, 1, 128, device=device), dim=-1)
    k2[:, :, 1500:1532] = (6.0 * q1_dir + 35.0 * u_sep).to(torch.bfloat16)
    k2[:, :, 1500:1501] = (10.5 * q1_dir + 35.0 * u_sep).to(torch.bfloat16)
    v_alt = (u_v * 3.5).expand(-1, -1, 32, -1).clone()
    v_alt[:, :, 1::2, :] = -v_alt[:, :, 1::2, :]
    v2[:, :, 1500:1532] = v_alt.to(torch.bfloat16)

    # Verify Stress 2 actually forms a pure canceling-V cell (||v_mean|| == 0, nu_max > 1.5) per KV head!
    mod_s2_chk = DummyMod()
    ica.CFG.set_math_version("v3")
    ica.CFG.set_preset("balanced")
    ica.CFG.use_triton_decode = False
    _ = ica.isometric_cascade_forward(mod_s2_chk, q2, k2, v2, None, use_cache=True)
    c_s2 = mod_s2_chk._ic_cell_cache["cells"]
    vm_norm_s2 = c_s2["v_mean"][0].float().norm(dim=-1)
    nm_s2 = c_s2["nu_max"][0].float()
    pure_canc = int(((vm_norm_s2 < 1e-4) & (nm_s2 > 1.5)).sum().item())
    assert pure_canc >= 4, f"Expected >= 4 pure canceling-V cells (||v_mean||==0, nu_max>1.5), got {pure_canc}"

    new_s2 = run_slice_q(q2, k2, v2, "v3", slice(1, None, 4), "balanced")
    print(f"  Stress 2 (Canceling-V, {pure_canc} pure)  | New v3: minCos={new_s2[0]:.4f} maxRL2={new_s2[1]:.4f} Prn={new_s2[2]:4.1f}% B={new_s2[6]:5.1f} B/t")
    assert new_s2[0] > 0.99

    # Stress 3: 64K uniform diffuse (sigma_logit ~= 0.05 -> 100% Monopole at 52.2 B/t)
    torch.manual_seed(44)
    T64 = 65536
    q3 = torch.randn(1, 16, 1, 128, device=device, dtype=torch.bfloat16) * 0.1
    k3 = torch.randn(1, 4, T64, 128, device=device, dtype=torch.bfloat16) * 0.5
    v3 = (
        torch.randn(1, 4, T64, 128, device=device) * 0.5
        + torch.randn(1, 4, 1, 128, device=device) * 0.2
    ).to(torch.bfloat16)
    new_s3 = run_single_q(q3, k3, v3, "v3", "balanced")
    print(f"  Stress 3 (64K Uniform Diffuse)  | New v3: minCos={new_s3[0]:.4f} maxRL2={new_s3[1]:.4f} Mo={new_s3[3]:5.1f}% B={new_s3[6]:5.1f} B/t")
    assert new_s3[0] > 0.999 and new_s3[1] < 0.01 and new_s3[3] > 99.0 and new_s3[6] <= 53.0

    # Stress 4: 64K semi-diffuse (sigma_logit ~= 0.8 -> genuinely exercises high-nu1 Tier-1 path!)
    q4 = torch.randn(1, 16, 1, 128, device=device, dtype=torch.bfloat16) * 0.8
    new_s4 = run_single_q(q4, k3, v3, "v3", "balanced")
    print(f"  Stress 4 (64K Semi-Diffuse)     | New v3: minCos={new_s4[0]:.4f} maxRL2={new_s4[1]:.4f} T1={new_s4[4]:5.1f}% B={new_s4[6]:5.1f} B/t")
    assert new_s4[0] > 0.99 and new_s4[1] < 0.02 and new_s4[4] > 90.0
    del q3, q4, k3, v3
    torch.cuda.empty_cache()


@torch.no_grad()
def test_heldout_8needle_v3(device: torch.device):
    print("\n[TEST 4] Held-Out Natural-Language 8-Needle Retrieval (16K fast_prefill=T/F, 32K, 64K) — Production v3")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(device).eval()
    ica.prepare_isocast_model(model)

    tbl = pq.read_table(_get_govreport_val_path(), columns=["report"])
    reports = tbl["report"].to_pylist()
    dev_long_r_idx = [i for i, r in enumerate(reports) if len(r) > 85000]
    excluded_idx = {15} | set(dev_long_r_idx[:8])
    big_heldout_ids = []
    for i, r in enumerate(reports):
        if i in excluded_idx or len(r) < 30000:
            continue
        big_heldout_ids.extend(tokenizer.encode(r, add_special_tokens=False))
        if len(big_heldout_ids) >= 120000:
            break

    needles = [
        ("Project Aurora", "394821"), ("Project Beacon", "718204"), ("Project Cascade", "562913"), ("Project Delta", "840176"),
        ("Project Eclipse", "209485"), ("Project Falcon", "631749"), ("Project Glacier", "485092"), ("Project Horizon", "917364"),
    ]
    depths = [0.07, 0.19, 0.31, 0.43, 0.55, 0.67, 0.79, 0.90]
    hay_pool = big_heldout_ids[2000:]

    for ctx_k, test_slow_prefill in [(16, True), (32, False), (64, False)]:
        hay_len = ctx_k * 1000 - 800
        hay_ids = hay_pool[:hay_len]
        cuts = [0] + [int(d * len(hay_ids)) for d in depths] + [len(hay_ids)]
        parts = []
        for i, (proj, code) in enumerate(needles):
            parts.append(tokenizer.decode(hay_ids[cuts[i] : cuts[i + 1]], skip_special_tokens=True))
            parts.append(f" Note from internal audit memo: the authorization number assigned to {proj} is {code}. ")
        parts.append(tokenizer.decode(hay_ids[cuts[-2] : cuts[-1]], skip_special_tokens=True))
        msgs = [
            {"role": "system", "content": "Extract exact facts from the document."},
            {"role": "user", "content": "".join(parts) + "\n\nList the 8 projects (Project Aurora through Project Horizon) and their exact 6-digit authorization numbers, one per line."},
        ]
        inp_n = tokenizer(tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True), return_tensors="pt").to(device)
        T_p = inp_n.input_ids.shape[1]

        model.config._attn_implementation = "sdpa"
        model.model.config._attn_implementation = "sdpa"
        gen_b = model.generate(**inp_n, max_new_tokens=130, do_sample=False, temperature=None, top_p=None, pad_token_id=tokenizer.eos_token_id)
        base_txt = tokenizer.decode(gen_b[0, T_p:], skip_special_tokens=True).strip()
        base_hits = sum(1 for _, c in needles if c in base_txt)
        print(f"\n--- Held-out {ctx_k}K 8-Needle (T_prompt={T_p}) | BF16 SDPA Recall={base_hits}/8 ---")
        assert base_hits == 8

        model.config._attn_implementation = "isometric_cascade"
        model.model.config._attn_implementation = "isometric_cascade"
        ica.CFG.set_math_version("v3")
        ica.CFG.use_triton_decode = False
        fp_modes = [True, False] if test_slow_prefill else [True]
        for fp_flag in fp_modes:
            for p in ["accurate", "balanced", "fast"]:
                ica.CFG.set_preset(p)
                ica.CFG.fast_prefill = fp_flag
                ica.CFG.reset()
                ica.clear_cascade_cache(model)
                t0 = time.perf_counter()
                gen_v3 = model.generate(
                    **inp_n,
                    past_key_values=DynamicCache(),
                    max_new_tokens=130, do_sample=False, temperature=None, top_p=None, pad_token_id=tokenizer.eos_token_id,
                )
                dt = time.perf_counter() - t0
                txt = tokenizer.decode(gen_v3[0, T_p:], skip_special_tokens=True).strip()
                hits = sum(1 for _, c in needles if c in txt)
                t_tot = max(1, ica.CFG.total_pairs)
                b_read = ica.CFG.hbm_bytes_read / (t_tot * ica.CFG.cell_size)
                print(
                    f"  [IsoCast v3 {p:8s} fast_prefill={str(fp_flag):5s}] Recall={hits}/8 | "
                    f"exact_vs_SDPA={str(txt == base_txt):5s} | B_idl={b_read:5.1f} B/t | {dt:5.1f}s"
                )
                assert hits == 8, f"8-needle recall failed on {ctx_k}K {p} fp={fp_flag}: {hits}/8\n{txt}"
        ica.CFG.fast_prefill = True
        ica.clear_cascade_cache(model)
        torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-8needle", action="store_true", help="Skip Llama-3.1 16K-64K 8-needle LLM run")
    args = ap.parse_args()
    device = torch.device("cuda")
    print(f"GPU: {torch.cuda.get_device_name(0)} | PyTorch {torch.__version__}")

    test_fp8_codebooks_and_prmt()
    test_storage_and_streaming_parity(device)
    test_four_adversarial_stresses(device)

    if not args.skip_8needle:
        test_heldout_8needle_v3(device)

    print("\nALL ISOCAST v3 TESTS PASSED!")


if __name__ == "__main__":
    main()
