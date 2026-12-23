"""
IsoCast: Isometric Cascade Attention (v3 — Martingale Posterior Attention)
Drop-in, zero-fine-tuning attention replacement for frozen long-context LLMs.

Unified Architecture (1 Isometry, 1 FP8-Snapped Codec, 1 Local Stopping Rule):
  1. Causal Dual-Gauge Block-H_64 Isometric Preconditioning (any D % 64 == 0: 64, 128, 192, 256):
       - Live-sb0 causal Cauchy-Schwarz (Q, K) dual gauge (zero weight inspection, partial-RoPE aware)
       - Conditional stride-M interleave across H_64 blocks (D_rot < D or D > 128)
       - Orthogonal block-H_64 Rademacher-Hadamard rotation preserving all inner products
  2. Gaussian Phase-Coherence Joint (K, V) Energy Bisection (512 -> 32-token cells)
       using physical rotary phase coherence w_j = max(exp(-0.5 * (theta_j * sigma_t)^2), w_min)
       + 3 dimensionless causal cell scalars [nu_max, nu1, rho1] (0.19 B/tok).
  3. One FP8 E4M3-Snapped Progressive Gaussian Lloyd-Max Codec (150.19 B/tok at D=128, 294.19 B/tok at D=256):
       - K: Nested 2+2-bit tree Lloyd-Max sharing ONE per-token FP16 s_K = k_rms / alpha_2 (alpha_2 = 1.6553):
            Pass-1 MSB centroids {-2.5, -0.75, +0.75, +2.5} in monotone 2-bit order (0xC2, 0xB4, 0x34, 0x42),
            Pass-2 LSB 8 positive FP8 E4M3 magnitudes {0x1F, 0x2B, 0x31, 0x36, 0x39, 0x3C, 0x40, 0x43}.
       - V: Centered 4-bit symmetric FP8 E4M3 Gaussian Lloyd-Max {0x20, 0x2C, 0x32, 0x37, 0x3A, 0x3D, 0x40, 0x43}
            with ONE least-squares per-token FP16 s_V.
  4. One Esscher Logit Formula & One Strictly Local Single-Epsilon Stopping Rule (zero C_act barrier, zero sorting):
       s_tilde_i^(r) = <q, k_hat_i^(r)> + min(0.5 * (sigma_i^(r))^2, 1.0)
       - Level 0 (Prune):    (p_hat_GQA * nu_max <= 0.25 * eps / C) & (max_g(omega_g * p_tight) * nu_max <= 0.25 * eps)
       - Level 3 (Tier-2):   max_g(omega_g * p_tight * sigma1 * (nu1 + 2*(1 - p_hat)*nu_max)) * kappa_T2 > eps
       - Level 1 (Monopole): m_hat_GQA * nu1 <= eps_mo * (alpha * p_tilde_GQA + (1 - alpha) / C)
       - Level 2 (Tier-1):   otherwise
"""

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn.functional as F
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

try:
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
except ImportError:
    ROPE_INIT_FUNCTIONS = {}

try:
    from transformers.cache_utils import Cache, CacheLayerMixin
    HAS_HF_CACHE = True
except ImportError:
    HAS_HF_CACHE = False

try:
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, sdpa_mask as _SDPA_MASK_FN
    HAS_MASK_REGISTRY = True
except ImportError:
    try:
        from transformers.masking_utils import (
            ALL_MASK_ATTENTION_FUNCTIONS,
            sdpa_mask_recent_torch as _SDPA_MASK_FN,
        )
        HAS_MASK_REGISTRY = True
    except ImportError:
        HAS_MASK_REGISTRY = False
        _SDPA_MASK_FN = None


# ============================================================================
# 1. Exact Gaussian Lloyd-Max & IEEE FP8 E4M3-Snapped Codebooks
# ============================================================================

# Legacy v2 FP32/BF16 Gaussian Lloyd-Max (c0: bit1=sign, bit0=outer)
C2_THR_OUTER = 0.981599
C2_MAG_INNER = 0.452780
C2_MAG_OUTER = 1.510418

# Nested 2+2-bit Tree K positive magnitudes (mag_idx = (outer << 2) | c1 in 0..7)
TREE_POS_MAGS = (0.116119, 0.350568, 0.591724, 0.845040, 1.144817, 1.519106, 1.982805, 2.661138)
TREE_IN_THR = (0.233344, 0.471146, 0.718382)
TREE_OUT_THR = (1.331962, 1.750956, 2.321971)

# 4-bit Gaussian Lloyd-Max V positive magnitudes (code4 = (sgn << 3) | mag_idx, mag_idx in 0..7)
C4_POS_MAGS = (0.123764, 0.373964, 0.634170, 0.912985, 1.222918, 1.583071, 2.034537, 2.701788)
C4_POS_THR = (0.248864, 0.504067, 0.773578, 1.067952, 1.402995, 1.808804, 2.368162)

# v3 Exact IEEE FP8 E4M3-Snapped Codebooks (KERNEL_ABI.md):
# - 2-bit MSB monotone LUT = 0x4234B4C2 -> {00: -2.5 (0xC2), 01: -0.75 (0xB4), 10: +0.75 (0x34), 11: +2.5 (0x42)}
#   with alpha_2 = 1.6553 absorbed at encode time into stored FP16 s_K = k_rms / alpha_2.
# - 4-bit Nested Tree K pos hex: {0x1F, 0x2B, 0x31, 0x36, 0x39, 0x3C, 0x40, 0x43}
# - 4-bit Centered V pos hex:    {0x20, 0x2C, 0x32, 0x37, 0x3A, 0x3D, 0x40, 0x43}
ALPHA_2 = 1.6553
C2_FP8_MONOTONE = (-2.5, -0.75, 0.75, 2.5)
TREE_POS_MAGS_FP8 = (0.1171875, 0.34375, 0.5625, 0.875, 1.125, 1.5, 2.0, 2.75)
C4_POS_MAGS_FP8 = (0.125, 0.375, 0.625, 0.9375, 1.25, 1.625, 2.0, 2.75)

_CODEBOOK_CACHE = {}


def _get_codebooks(device: torch.device, use_fp8_codebooks: bool = False) -> dict:
    key = (device, bool(use_fp8_codebooks))
    cb = _CODEBOOK_CACHE.get(key)
    if cb is None:
        if use_fp8_codebooks:
            tree_mags = torch.tensor(TREE_POS_MAGS_FP8, device=device, dtype=torch.float32)
            c4_mags = torch.tensor(C4_POS_MAGS_FP8, device=device, dtype=torch.float32)
            cb = {
                "c2_lut": torch.tensor(C2_FP8_MONOTONE, device=device, dtype=torch.float32),
                "tree_mags": tree_mags,
                "tree_in_thr": 0.5 * (tree_mags[:3] + tree_mags[1:4]),
                "tree_out_thr": 0.5 * (tree_mags[4:7] + tree_mags[5:8]),
                "c4_mags": c4_mags,
                "c4_thr": 0.5 * (c4_mags[:-1] + c4_mags[1:]),
            }
        else:
            tree_mags = torch.tensor(TREE_POS_MAGS, device=device, dtype=torch.bfloat16).float()
            c4_mags = torch.tensor(C4_POS_MAGS, device=device, dtype=torch.bfloat16).float()
            cb = {
                "c2_lut": torch.tensor(
                    [-C2_MAG_INNER, -C2_MAG_OUTER, C2_MAG_INNER, C2_MAG_OUTER],
                    device=device, dtype=torch.float32,
                ),
                "tree_mags": tree_mags,
                "tree_in_thr": torch.tensor(TREE_IN_THR, device=device, dtype=torch.float32),
                "tree_out_thr": torch.tensor(TREE_OUT_THR, device=device, dtype=torch.float32),
                "c4_mags": c4_mags,
                "c4_thr": torch.tensor(C4_POS_THR, device=device, dtype=torch.float32),
            }
        _CODEBOOK_CACHE[key] = cb
    return cb


# ============================================================================
# 2. Block-Diagonal H_64 Isometric Preconditioning (Any D % 64 == 0)
# ============================================================================

_RADEMACHER_CACHE = {}
_BISECT_AXIS_CACHE = {}
_W_RAD_H64_CACHE = {}
_HADAMARD_BLOCK = 64


def get_rademacher(d: int, device: torch.device) -> torch.Tensor:
    key = (d, device)
    if key not in _RADEMACHER_CACHE:
        gen = torch.Generator(device="cpu").manual_seed(1337)
        signs = (torch.randint(0, 2, (d,), generator=gen, dtype=torch.float32) * 2.0 - 1.0).to(device)
        _RADEMACHER_CACHE[key] = signs
    return _RADEMACHER_CACHE[key]


def get_w_rad(d: int, device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Cached orthogonal block-diagonal Rademacher-H_64 matrix Q = diag(s) (I_{D/64} kron H_64 / 8)."""
    key = (d, device, dtype)
    if key not in _W_RAD_H64_CACHE:
        blk = _HADAMARD_BLOCK if d % _HADAMARD_BLOCK == 0 else d
        H = torch.ones((1, 1), dtype=torch.float32, device=device)
        while H.shape[0] < blk:
            H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
        H = H * (1.0 / math.sqrt(blk))
        signs = get_rademacher(d, device)
        W = torch.zeros((d, d), dtype=torch.float32, device=device)
        for bi in range(d // blk):
            sl = slice(bi * blk, (bi + 1) * blk)
            W[sl, sl] = signs[sl, None] * H
        _W_RAD_H64_CACHE[key] = W.to(dtype).contiguous()
    return _W_RAD_H64_CACHE[key]


def fwht_rad(x: torch.Tensor, fast_fp16: bool = False) -> torch.Tensor:
    """Isometric block-H_64 transform x @ Q (uses cuBLAS Tensor-Core GEMM on CUDA)."""
    D = x.shape[-1]
    if fast_fp16 and x.is_cuda:
        return torch.matmul(x.to(torch.float16), get_w_rad(D, x.device, torch.float16))
    return torch.matmul(x.float(), get_w_rad(D, x.device, torch.float32))


def inv_fwht_rad(x: torch.Tensor) -> torch.Tensor:
    """Inverse isometric block-H_64 transform x @ Q.T."""
    D = x.shape[-1]
    return torch.matmul(x.float(), get_w_rad(D, x.device, torch.float32).transpose(0, 1))


def get_bisect_axis(d: int, device: torch.device) -> torch.Tensor:
    key = (d, device)
    if key not in _BISECT_AXIS_CACHE:
        gen = torch.Generator(device="cpu").manual_seed(11)
        ax = F.normalize(torch.randn(d, 1, generator=gen, dtype=torch.float32), dim=-2).to(device)
        _BISECT_AXIS_CACHE[key] = ax
    return _BISECT_AXIS_CACHE[key]


# ============================================================================
# 3. Unified Progressive Bit-Packers & Unpackers (PyTorch Reference)
# ============================================================================

def pack_tree_k(k_delta: torch.Tensor, use_fp8_codebooks: bool = False):
    """
    Packs k_delta (..., D) into nested 2+2-bit tree Lloyd-Max K sharing ONE FP16 scale:
      - use_fp8_codebooks=False (v2): c0=(sgn<<1)|outer, s_K=k_rms.
      - use_fp8_codebooks=True  (v3): monotone c0 in {00:-2.5, 01:-0.75, 10:+0.75, 11:+2.5}
        (matching prmt.b32 LUT 0x4234B4C2), s_K=k_rms/ALPHA_2 (ALPHA_2=1.6553 absorbed at encode time).
    Returns:
      k_msb_p: (..., D//16) int32   [16 coords/int32]
      k_lsb_p: (..., D//16) int32   [c1 in 0..3 within coarse interval, 16 coords/int32]
      k_rms:   (..., 1)     fp16    [shared per-token scale s_K]
      k_err:   (...)        fp16    [||k_delta - k_hat^(1)||_2 / sqrt(D)]
    """
    D = k_delta.shape[-1]
    cb = _get_codebooks(k_delta.device, use_fp8_codebooks=use_fp8_codebooks)
    rms_true = k_delta.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-7)
    if use_fp8_codebooks:
        s_k_f16 = (rms_true / ALPHA_2).to(torch.float16)
        s_k = s_k_f16.float()
        rms_eff = (s_k * ALPHA_2).clamp(min=1e-7)
        u = k_delta / rms_eff
        abs_u = u.abs()
        sgn = (u >= 0.0).to(torch.int32)
        outer = (abs_u >= C2_THR_OUTER).to(torch.int32)
        c0 = (sgn << 1) | (outer ^ (1 - sgn))
        c1_in = torch.bucketize(abs_u, cb["tree_in_thr"]).to(torch.int32)
        c1_out = torch.bucketize(abs_u, cb["tree_out_thr"]).to(torch.int32)
        c1 = torch.where(outer != 0, c1_out, c1_in)
        k_hat1 = s_k * cb["c2_lut"][c0]
        k_err = (k_delta - k_hat1).pow(2).mean(dim=-1).sqrt().to(torch.float16)
    else:
        s_k_f16 = rms_true.to(torch.float16)
        s_k = s_k_f16.float()
        u = k_delta / s_k
        abs_u = u.abs()
        sgn = (u >= 0.0).to(torch.int32)
        outer = (abs_u >= C2_THR_OUTER).to(torch.int32)
        c0 = (sgn << 1) | outer
        c1_in = torch.bucketize(abs_u, cb["tree_in_thr"]).to(torch.int32)
        c1_out = torch.bucketize(abs_u, cb["tree_out_thr"]).to(torch.int32)
        c1 = torch.where(outer != 0, c1_out, c1_in)
        q_c2 = (sgn.float() * 2.0 - 1.0) * torch.where(outer != 0, C2_MAG_OUTER, C2_MAG_INNER)
        resid = k_delta - q_c2 * s_k
        k_err = (resid.norm(dim=-1) / math.sqrt(D)).to(torch.float16)

    shifts = (torch.arange(16, device=k_delta.device, dtype=torch.int32) * 2)
    k_msb_p = (c0.reshape(*k_delta.shape[:-1], D // 16, 16) << shifts).sum(dim=-1, dtype=torch.int32)
    k_lsb_p = (c1.reshape(*k_delta.shape[:-1], D // 16, 16) << shifts).sum(dim=-1, dtype=torch.int32)
    return k_msb_p, k_lsb_p, s_k_f16, k_err


def unpack_2bit_k(k_msb_p: torch.Tensor, k_rms: torch.Tensor, use_fp8_codebooks: bool = False) -> torch.Tensor:
    """Coarse 2-bit MSB K reconstruction (k_rms stores s_K = k_rms_true / ALPHA_2 when use_fp8_codebooks=True)."""
    orig = k_msb_p.shape
    shifts = (torch.arange(16, device=k_msb_p.device, dtype=torch.int32) * 2)
    c0 = (k_msb_p.unsqueeze(-1) >> shifts) & 3
    if use_fp8_codebooks:
        cb = _get_codebooks(k_msb_p.device, use_fp8_codebooks=True)
        vals = cb["c2_lut"][c0].reshape(*orig[:-1], orig[-1] * 16)
        return vals * k_rms.float()
    sgn = ((c0 >> 1) & 1).float() * 2.0 - 1.0
    mag = torch.where((c0 & 1) != 0, C2_MAG_OUTER, C2_MAG_INNER)
    vals = (sgn * mag).reshape(*orig[:-1], orig[-1] * 16)
    return vals * k_rms.float()


def unpack_4bit_tree_k(
    k_msb_p: torch.Tensor, k_lsb_p: torch.Tensor, k_rms: torch.Tensor, use_fp8_codebooks: bool = False
) -> torch.Tensor:
    """Fine 4-bit nested tree K reconstruction (combines MSB + LSB using shared stored s_K)."""
    orig = k_msb_p.shape
    cb = _get_codebooks(k_msb_p.device, use_fp8_codebooks=use_fp8_codebooks)
    shifts = (torch.arange(16, device=k_msb_p.device, dtype=torch.int32) * 2)
    c0 = (k_msb_p.unsqueeze(-1) >> shifts) & 3
    c1 = (k_lsb_p.unsqueeze(-1) >> shifts) & 3
    sgn_bit = (c0 >> 1) & 1
    sgn = sgn_bit.float() * 2.0 - 1.0
    if use_fp8_codebooks:
        # Monotone c0: 00 (-2.5, outer), 01 (-0.75, inner), 10 (+0.75, inner), 11 (+2.5, outer)
        outer = 1 ^ (sgn_bit ^ (c0 & 1))
        mag_idx = (outer << 2) | c1
        vals = (sgn * cb["tree_mags"][mag_idx]).reshape(*orig[:-1], orig[-1] * 16)
        return vals * (k_rms.float() * ALPHA_2)
    mag_idx = ((c0 & 1) << 2) | c1
    vals = (sgn * cb["tree_mags"][mag_idx]).reshape(*orig[:-1], orig[-1] * 16)
    return vals * k_rms.float()


def pack_lm4_v(v_delta: torch.Tensor, use_fp8_codebooks: bool = False):
    """
    Packs v_delta (..., D) into 4-bit symmetric Gaussian Lloyd-Max V:
      v_q4_p:  (..., D//8) int32  [code4 = (sgn << 3) | mag_idx, 8 coords/int32]
      v_scale: (..., 1)    fp16   [MSE-optimal least-squares per-token projection gain]
    """
    D = v_delta.shape[-1]
    cb = _get_codebooks(v_delta.device, use_fp8_codebooks=use_fp8_codebooks)
    rms = v_delta.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-7)
    u = v_delta / rms
    sgn = (u >= 0.0).to(torch.int32)
    mag_idx = torch.bucketize(u.abs(), cb["c4_thr"]).to(torch.int32)
    code4 = (sgn << 3) | mag_idx

    q_unit = (sgn.float() * 2.0 - 1.0) * cb["c4_mags"][mag_idx]
    gamma = (v_delta * q_unit).sum(dim=-1, keepdim=True) / q_unit.pow(2).sum(dim=-1, keepdim=True).clamp(min=1e-7)
    v_scale = gamma.clamp(min=0.0 if use_fp8_codebooks else 1e-7).to(torch.float16)

    shifts = (torch.arange(8, device=v_delta.device, dtype=torch.int32) * 4)
    v_q4_p = (code4.reshape(*v_delta.shape[:-1], D // 8, 8) << shifts).sum(dim=-1, dtype=torch.int32)
    return v_q4_p, v_scale


def unpack_lm4_v(v_q4_p: torch.Tensor, v_scale: torch.Tensor, use_fp8_codebooks: bool = False) -> torch.Tensor:
    """4-bit Gaussian Lloyd-Max V reconstruction."""
    orig = v_q4_p.shape
    cb = _get_codebooks(v_q4_p.device, use_fp8_codebooks=use_fp8_codebooks)
    shifts = (torch.arange(8, device=v_q4_p.device, dtype=torch.int32) * 4)
    c4 = (v_q4_p.unsqueeze(-1) >> shifts) & 15
    sgn = ((c4 >> 3) & 1).float() * 2.0 - 1.0
    mag_idx = c4 & 7
    vals = (sgn * cb["c4_mags"][mag_idx]).reshape(*orig[:-1], orig[-1] * 8)
    return vals * v_scale.float()


# ============================================================================
# 4. Unified Configuration, Zero-Copy HF Cache & Joint (K, V) Cell Builder
# ============================================================================

@dataclass
class CascadeConfig:
    # Unified IsoCast single knob
    eps: float = 0.10                 # Global relative L2 error tolerance
    use_mono: bool = True             # Enable Level-1 Monopole (True for all 3 presets under gamma_B!)
    eps_prune_mult: float = 0.25      # 2-condition prune bound: (p_cell*nu_max <= m*eps/C) & (p_upper*nu_max <= m*eps)

    # Core isometric & clustering upgrades (all toggleable for component ablations; default ON)
    use_act_cs: bool = True           # Strictly causal SB0 Cauchy-Schwarz RoPE/NoPE dual gauge
    use_live_q_sb0: bool = True       # Live causal post-RoPE/post-QK-norm sb0 query RMS (0 weight inspection)
    use_stride_interleave: bool = True  # Fixed stride-M interleave across H_64 blocks when D_rot < D or D > 128
    phase_cluster: bool = True        # Rotary phase-weighted joint (K,V) bisection
    use_gamma_mono: bool = True       # Centered Monopole dispersion bound gamma_c
    use_gqa_l2: bool = True           # Exact RMS post-W_O GQA residual-stream routing

    # v3 Martingale Posterior Attention upgrades (all toggleable; default ON; KERNEL_ABI.md)
    use_hybrid_mono: bool = True      # Zero-C_act hybrid convex-uniform Monopole bound
    mono_alpha: float = 0.50          # Convex weight alpha on p_tilde_GQA (with mono_eps_mult=2 -> eps*(p_tilde + 1/C))
    mono_eps_mult: float = 2.0        # eps_mo = mono_eps_mult * eps (total Monopole error bounded <= 2*eps)
    use_v3_tier2: bool = True         # Self-normalized p_tight + inter-cell centroid shift 2*(1-p_hat)*nu_max
    kappa_t2: float = 2.0 * math.sqrt(2.0 * math.log(32.0))  # 2*sqrt(2*ln(N)) ~= 5.2655
    use_ptight_prune: bool = True     # Use self-normalized p_tight in 3.5-sigma pruning needle guard
    use_gauss_phase: bool = True      # Physical Gaussian phase coherence w_j = max(exp(-0.5*(theta_j*sigma_t)^2), w_min)
    gauss_sigma_t: float = 512.0 / math.sqrt(12.0)           # S / sqrt(12) ~= 147.80 (uniform std over super-block S=512)
    gauss_w_min: float = 0.25         # Floor on high-frequency rotary clustering weight
    use_fp8_codebooks: bool = True    # Exact IEEE FP8 E4M3-snapped codebooks (LUT 0x4234B4C2, s_K=k_rms/1.6553)

    # Cell & block geometry
    cell_size: int = 32
    super_block: int = 512
    local_exact_tokens: int = 128
    sink_tokens: int = 4
    ev_z: float = 3.5
    joint_kv_bisect_lam: float = 0.75
    q_tile_size: int = 128

    # Execution flags
    use_triton_decode: bool = False   # Enabled automatically when triton_cascade_kernels is imported (v2 ABI)
    use_cuda_v3: bool = False         # Enabled automatically when isocast_cutedsl is imported (v3 SM120 ABI)
    fast_prefill: bool = True         # Exact Flash/SDPA prefill + pack when use_cache=True
    use_async_prefill_pack: bool = False # Optional secondary CUDA stream overlap (default False: avoids L2 contention at 32K-96K)
    verify_cache_fp: bool = False     # True adds torch.equal GPU sync on DynamicCache decode

    # Telemetry
    total_pairs: int = 0
    pruned: int = 0
    mono_tail: int = 0
    tier1_tail: int = 0
    tier2_active: int = 0
    hbm_bytes_read: float = 0.0
    hbm_bytes_exact: float = 0.0

    def v3_kernel_abi_active(self) -> bool:
        """True if any v3 bit-level codebook or decode-routing upgrade beyond the legacy v2 Triton ABI is enabled."""
        return bool(self.use_hybrid_mono or self.use_v3_tier2 or self.use_ptight_prune or self.use_fp8_codebooks)

    def v3_cuda_abi_exact(self) -> bool:
        """True iff all routing, codebook, and geometry parameters match the frozen SM120 KERNEL_ABI.md v3 spec."""
        return bool(
            self.use_hybrid_mono
            and self.use_v3_tier2
            and self.use_ptight_prune
            and self.use_fp8_codebooks
            and self.use_gamma_mono
            and self.use_gqa_l2
            and (self.use_mono or self.eps == 0.0)
            and self.cell_size == 32
            and self.ev_z == 3.5
            and self.eps_prune_mult == 0.25
        )

    def set_math_version(self, version: str):
        """Switch between 'v3' (Martingale Posterior Attention, default) and legacy 'v2' (Triton kernel ABI)."""
        if version == "v3":
            self.use_hybrid_mono = True
            self.mono_alpha = 0.50
            self.mono_eps_mult = 2.0
            self.use_v3_tier2 = True
            self.kappa_t2 = 2.0 * math.sqrt(2.0 * math.log(32.0))
            self.use_ptight_prune = True
            self.use_gauss_phase = True
            self.gauss_sigma_t = 512.0 / math.sqrt(12.0)
            self.gauss_w_min = 0.25
            self.use_fp8_codebooks = True
        elif version == "v2":
            self.use_hybrid_mono = False
            self.use_v3_tier2 = False
            self.use_ptight_prune = False
            self.use_gauss_phase = False
            self.use_fp8_codebooks = False
        else:
            raise ValueError(f"Unknown math version: {version!r} (expected 'v2' or 'v3')")

    def prune_cell_thr(self, C: int) -> float:
        return (self.eps_prune_mult * self.eps) / max(1, C)

    def prune_upper_thr(self) -> float:
        return self.eps_prune_mult * self.eps

    def set_preset(self, name: str):
        if name == "ceiling":
            self.eps = 0.0
            self.use_mono = False
        elif name in ("accurate", "ultra"):
            self.eps = 0.03
            self.use_mono = True
        elif name in ("balanced", "mid"):
            self.eps = 0.10
            self.use_mono = True
        elif name == "fast":
            self.eps = 0.20
            self.use_mono = True
        else:
            raise ValueError(f"Unknown preset: {name}")

    def reset(self):
        self.total_pairs = 0
        self.pruned = 0
        self.mono_tail = 0
        self.tier1_tail = 0
        self.tier2_active = 0
        self.hbm_bytes_read = 0.0
        self.hbm_bytes_exact = 0.0

    def sig(self):
        return (
            self.cell_size, self.super_block, self.local_exact_tokens,
            self.sink_tokens, self.joint_kv_bisect_lam,
            self.use_act_cs, self.use_live_q_sb0, self.use_stride_interleave, self.phase_cluster,
            self.use_gauss_phase, self.gauss_sigma_t, self.gauss_w_min, self.use_fp8_codebooks,
            bool(self.use_cuda_v3 and self.v3_cuda_abi_exact() and _CUDA_V3_PACK_FN is not None),
        )

    def summary(self) -> str:
        t = max(1, self.total_pairs)
        hbm_pct = 100.0 * self.hbm_bytes_read / max(1.0, self.hbm_bytes_exact)
        return (
            f"Prn={100*self.pruned/t:4.1f}% | Mono={100*self.mono_tail/t:4.1f}% | "
            f"T1={100*self.tier1_tail/t:4.1f}% | T2={100*self.tier2_active/t:4.1f}% | HBM={hbm_pct:4.1f}%"
        )


CFG = CascadeConfig()


_PACK_STREAMS = {}


def _get_pack_stream(device: torch.device) -> torch.cuda.Stream:
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    s = _PACK_STREAMS.get(dev_idx)
    if s is None:
        s = torch.cuda.Stream(device=device)
        _PACK_STREAMS[dev_idx] = s
    return s


def _adopt_async_cache(cache: Optional[dict]) -> None:
    """Wait on any in-flight secondary-stream prefill pack and transfer allocator ownership to current stream."""
    if cache is None:
        return
    ev = cache.pop("pack_done_event", None)
    if ev is None:
        return
    cur_s = torch.cuda.current_stream(cache["device"])
    cur_s.wait_event(ev)
    for t in (cache.get("k_ex_buf"), cache.get("v_ex_buf")):
        if torch.is_tensor(t):
            t.record_stream(cur_s)
    cells = cache.get("cells")
    if isinstance(cells, dict):
        pool = cells.get("pool")
        if pool is not None:
            for attr in ("plane_p1", "cell_stats", "plane_mo", "plane_v", "s_V", "plane_k_lsb"):
                t = getattr(pool, attr, None)
                if torch.is_tensor(t):
                    t.record_stream(cur_s)
        for v in cells.values():
            if torch.is_tensor(v):
                v.record_stream(cur_s)
            elif isinstance(v, tuple):
                for x in v:
                    if torch.is_tensor(x):
                        x.record_stream(cur_s)


def sync_cascade_cache(model: torch.nn.Module) -> None:
    """Ensure all asynchronous prefill packing streams have completed and been adopted by the current stream."""
    for mod in model.modules():
        cc = getattr(mod, "_ic_cell_cache", None)
        if cc is not None:
            _adopt_async_cache(cc)


def clear_cascade_cache(model: torch.nn.Module) -> None:
    for mod in model.modules():
        if hasattr(mod, "_ic_cell_cache"):
            _adopt_async_cache(getattr(mod, "_ic_cell_cache", None))
            delattr(mod, "_ic_cell_cache")


@torch.no_grad()
def prepare_isocast_model(model: torch.nn.Module) -> None:
    """
    Precomputes frozen-weight statistics per attention layer (0 calibration data, 0 weight mutation):
      - _ic_sig_q_p:   (H_kv, D//2) fp32 RoPE-plane query weight norms ||W_Q^{(p)} diag(gamma)||_F
      - _ic_omega_rms: (H_kv, G)    fp32 RMS-normalized output-projection head norms
    Optional: if omitted, isometric_cascade_forward falls back to q_proj/o_proj weights or uniform 1.0.
    """
    layers = getattr(getattr(model, "model", model), "layers", None)
    if layers is None:
        lm = getattr(getattr(model, "model", model), "language_model", None)
        layers = getattr(lm, "layers", None) if lm is not None else None
    layer_list = list(layers) if layers is not None else []
    seen_attn = set()

    def _prep_attn(attn, ln=None):
        if id(attn) in seen_attn or not hasattr(attn, "o_proj") or not hasattr(attn.o_proj, "weight"):
            return
        cfg = getattr(attn, "config", None)
        if cfg is None or not hasattr(cfg, "num_attention_heads"):
            return
        seen_attn.add(id(attn))
        H_q = cfg.num_attention_heads
        H_kv = getattr(cfg, "num_key_value_heads", None) or H_q
        if H_kv <= 0 or H_q % H_kv != 0:
            return
        D = getattr(attn, "head_dim", None) or getattr(cfg, "head_dim", None) or (cfg.hidden_size // H_q)
        G = H_q // H_kv
        if attn.o_proj.weight.ndim != 2 or attn.o_proj.weight.shape[1] != H_q * D:
            return
        dev = attn.o_proj.weight.device
        Wo = attn.o_proj.weight.detach().float().view(-1, H_q, D)
        wo_norms = Wo.pow(2).sum(dim=(0, 2)).sqrt().view(H_kv, G)
        omega_rms = wo_norms / wo_norms.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-8)
        attn._ic_omega_rms = omega_rms.to(device=dev, dtype=torch.float32).contiguous()
        q_proj = getattr(attn, "q_proj", None)
        if q_proj is not None and hasattr(q_proj, "weight") and q_proj.weight.ndim == 2 and q_proj.weight.shape[0] == H_q * D:
            half = D // 2
            gamma = ln.weight.detach().to(device=dev, dtype=torch.float32) if (ln is not None and hasattr(ln, "weight")) else None
            Wq = q_proj.weight.detach().float().view(H_q, D, -1)
            if gamma is not None and gamma.numel() == Wq.shape[-1]:
                Wq = Wq * gamma[None, None, :]
            Wq_g = Wq.view(H_kv, G, D, -1)
            sig_q_p = (0.5 * (Wq_g[:, :, :half, :].pow(2).sum(-1) + Wq_g[:, :, half:, :].pow(2).sum(-1)).mean(dim=1)).sqrt()
            attn._ic_sig_q_p = sig_q_p.to(device=dev, dtype=torch.float32).contiguous()

    for layer in layer_list:
        attn = getattr(layer, "self_attn", None)
        if attn is not None:
            _prep_attn(attn, getattr(layer, "input_layernorm", None))
    for mod in model.modules():
        if hasattr(mod, "o_proj") and hasattr(mod, "q_proj"):
            _prep_attn(mod, None)

    # Attach per-layer-type rotary inverse frequencies for physical Gaussian phase coherence (0 calibration, 0 mutation)
    root = getattr(model, "model", model)
    rot_emb = getattr(root, "rotary_emb", None)
    if rot_emb is None:
        lm = getattr(root, "language_model", None)
        rot_emb = getattr(lm, "rotary_emb", None) if lm is not None else None
    global_inv_freq = getattr(rot_emb, "inv_freq", None) if rot_emb is not None else None
    for mod in model.modules():
        if hasattr(mod, "o_proj") and hasattr(mod, "q_proj"):
            mod_rot = getattr(mod, "rotary_emb", None)
            inv_f = getattr(mod_rot, "inv_freq", None) if mod_rot is not None else None
            if inv_f is None and rot_emb is not None:
                lt = getattr(mod, "layer_type", None)
                if lt is not None:
                    inv_f = getattr(rot_emb, f"{lt}_inv_freq", None)
                if inv_f is None:
                    inv_f = global_inv_freq
            if inv_f is not None:
                mod._ic_inv_freq = inv_f.detach().float().contiguous()


def get_module_inv_freq(module: torch.nn.Module, D: int, d_rot: int, device: torch.device) -> Optional[torch.Tensor]:
    """Retrieve exact rotary frequencies theta_j (length d_rot//2) from module, HF config, or RoPE init."""
    if d_rot <= 0:
        return None
    inv_f = getattr(module, "_ic_inv_freq", None)
    if inv_f is not None and inv_f.numel() == d_rot // 2:
        if inv_f.device != device:
            inv_f = inv_f.to(device=device, dtype=torch.float32).contiguous()
            module._ic_inv_freq = inv_f
        return inv_f
    cfg = getattr(module, "config", None)
    if cfg is not None:
        lt = getattr(module, "layer_type", None)
        rp = getattr(cfg, "rope_parameters", None)
        if not isinstance(rp, dict):
            rp = getattr(cfg, "rope_scaling", None)
        if isinstance(rp, dict):
            sub = rp.get(lt) if lt is not None else None
            rp_eff = sub if isinstance(sub, dict) else rp
            rtype = rp_eff.get("rope_type") or rp_eff.get("type") or "default"
            if rtype in ROPE_INIT_FUNCTIONS:
                fn = ROPE_INIT_FUNCTIONS[rtype]
                inv_init = None
                try:
                    if lt is not None:
                        inv_init, _ = fn(cfg, device=device, layer_type=lt)
                    else:
                        inv_init, _ = fn(cfg, device=device)
                except TypeError:
                    try:
                        inv_init, _ = fn(cfg, device=device)
                    except Exception:
                        inv_init = None
                except Exception:
                    inv_init = None
                if inv_init is not None and inv_init.numel() == d_rot // 2:
                    module._ic_inv_freq = inv_init.detach().float().contiguous()
                    return module._ic_inv_freq
            base = float(rp_eff.get("rope_theta", rp.get("rope_theta", getattr(cfg, "rope_theta", None) or 10000.0)))
            factor = float(rp_eff.get("factor", 1.0)) if rtype == "linear" else 1.0
            return (1.0 / (base ** (torch.arange(0, d_rot, 2, device=device, dtype=torch.float32) / d_rot))) / factor
        base = float(getattr(cfg, "rope_theta", None) or 10000.0)
        return 1.0 / (base ** (torch.arange(0, d_rot, 2, device=device, dtype=torch.float32) / d_rot))
    return 1.0 / (500000.0 ** (torch.arange(0, d_rot, 2, device=device, dtype=torch.float32) / d_rot))


def compute_phase_weights(
    module: torch.nn.Module, D: int, d_rot: int, cfg: CascadeConfig, device: torch.device
) -> torch.Tensor:
    """
    Per-channel clustering weights w_j in R^D:
      - use_gauss_phase=True  (v3): physical Gaussian phase coherence
            w_j = max(exp(-0.5 * (theta_j * sigma_t)^2), w_min)  (theta_j=0 => w_j=1.0 automatically for NoPE)
      - use_gauss_phase=False (v2): legacy linear ramp [0.25, 1.75] on rotary dims, 1.75 on NoPE dims.
    """
    if cfg.use_gauss_phase:
        if d_rot > 0:
            inv_f = get_module_inv_freq(module, D, d_rot, device)
            w_rot = torch.exp(-0.5 * (inv_f * cfg.gauss_sigma_t).pow(2)).clamp(min=cfg.gauss_w_min)
            if d_rot < D:
                w_nope = torch.ones((D - d_rot,), device=device, dtype=torch.float32)
                return torch.cat([w_rot, w_rot, w_nope], dim=0)
            return torch.cat([w_rot, w_rot], dim=0)
        return torch.ones((D,), device=device, dtype=torch.float32)
    if d_rot > 0:
        hr = d_rot // 2
        p_idx = torch.arange(hr, device=device, dtype=torch.float32)
        w_rot = 0.25 + 1.5 * (p_idx / max(1, hr - 1))
        if d_rot < D:
            w_nope = torch.full((D - d_rot,), 1.75, device=device, dtype=torch.float32)
            return torch.cat([w_rot, w_rot, w_nope], dim=0)
        return torch.cat([w_rot, w_rot], dim=0)
    return torch.ones((D,), device=device, dtype=torch.float32)


def _get_module_sig_q_p(module: torch.nn.Module, H_kv: int, G: int, D: int, device: torch.device) -> Optional[torch.Tensor]:
    sig = getattr(module, "_ic_sig_q_p", None)
    if sig is not None and sig.shape == (H_kv, D // 2):
        if sig.device != device:
            sig = sig.to(device=device, dtype=torch.float32).contiguous()
            module._ic_sig_q_p = sig
        return sig
    q_proj = getattr(module, "q_proj", None)
    if q_proj is not None and hasattr(q_proj, "weight") and q_proj.weight.ndim == 2 and q_proj.weight.shape[0] == H_kv * G * D:
        half = D // 2
        Wq_g = q_proj.weight.detach().float().view(H_kv, G, D, -1)
        sig = (0.5 * (Wq_g[:, :, :half, :].pow(2).sum(-1) + Wq_g[:, :, half:, :].pow(2).sum(-1)).mean(dim=1)).sqrt()
        sig = sig.to(device=device, dtype=torch.float32).contiguous()
        module._ic_sig_q_p = sig
        return sig
    return None


def _get_module_omega_rms(module: torch.nn.Module, H_kv: int, G: int, D: int, device: torch.device) -> torch.Tensor:
    om = getattr(module, "_ic_omega_rms", None)
    if om is not None and om.shape == (H_kv, G):
        if om.device != device:
            om = om.to(device=device, dtype=torch.float32).contiguous()
            module._ic_omega_rms = om
        return om
    o_proj = getattr(module, "o_proj", None)
    if o_proj is not None and hasattr(o_proj, "weight") and o_proj.weight.ndim == 2 and o_proj.weight.shape[1] == H_kv * G * D:
        Wo = o_proj.weight.detach().float().view(-1, H_kv * G, D)
        wo_norms = Wo.pow(2).sum(dim=(0, 2)).sqrt().view(H_kv, G)
        om = (wo_norms / wo_norms.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-8)).to(device=device, dtype=torch.float32).contiguous()
        module._ic_omega_rms = om
        return om
    om = torch.ones((H_kv, G), device=device, dtype=torch.float32)
    return om


def get_module_d_rot(module: torch.nn.Module, D: int) -> int:
    """Detect rotary dimension D_rot from HF model config (defaults to full D)."""
    cfg = getattr(module, "config", None)
    if cfg is not None:
        rp = getattr(cfg, "rope_parameters", None)
        if isinstance(rp, dict):
            prf_rp = rp.get("partial_rotary_factor")
            if prf_rp is None:
                sub = rp.get(getattr(module, "layer_type", None))
                if isinstance(sub, dict):
                    prf_rp = sub.get("partial_rotary_factor")
            if prf_rp is not None:
                d_rot = int(round(D * float(prf_rp)))
                return max(0, min(D, (d_rot // 2) * 2))
        prf = getattr(cfg, "partial_rotary_factor", None)
        if prf is not None:
            d_rot = int(round(D * float(prf)))
            return max(0, min(D, (d_rot // 2) * 2))
    rot_nd = getattr(module, "rotary_ndims", None)
    if rot_nd is not None:
        return max(0, min(D, (int(rot_nd) // 2) * 2))
    return D


def should_use_stride(D: int, d_rot: int, cfg: CascadeConfig) -> bool:
    """Enable fixed stride-M interleave across H_64 blocks only when D_rot < D or D > 128."""
    return bool(cfg.use_stride_interleave and D > 64 and (d_rot < D or D > 128))


def stride_interleave(x: torch.Tensor) -> torch.Tensor:
    """Fixed orthogonal stride-M permutation (M = D/64): index j -> (j % M)*64 + (j // M)."""
    D = x.shape[-1]
    M = D // 64
    if M <= 1:
        return x
    return x.reshape(*x.shape[:-1], 64, M).transpose(-1, -2).reshape(x.shape)


def inv_stride_interleave(x: torch.Tensor) -> torch.Tensor:
    """Exact inverse of stride_interleave."""
    D = x.shape[-1]
    M = D // 64
    if M <= 1:
        return x
    return x.reshape(*x.shape[:-1], M, 64).transpose(-1, -2).reshape(x.shape)


def _rot_fwd(x: torch.Tensor, use_stride: bool) -> torch.Tensor:
    return fwht_rad(stride_interleave(x) if use_stride else x)


def _rot_inv(x: torch.Tensor, use_stride: bool) -> torch.Tensor:
    y = inv_fwht_rad(x)
    return inv_stride_interleave(y) if use_stride else y


def compute_act_sb0_gauge(
    k_sb0: torch.Tensor,
    sig_q_p: Optional[torch.Tensor] = None,
    D: Optional[int] = None,
    q_sb0: Optional[torch.Tensor] = None,
    q_sq_mean: Optional[torch.Tensor] = None,
    d_rot: Optional[int] = None,
) -> torch.Tensor:
    """
    Strictly causal B-batched scale-neutral SB0 Cauchy-Schwarz RoPE/NoPE dual gauge.
      - k_sb0: (B, H_kv, SB, D) raw keys over tokens 4..515
      - q_sb0: optional (B, H_q, SB, D) live post-RoPE/post-QK-norm queries over tokens 4..515
      - q_sq_mean: optional (B, H_kv, D) pre-averaged E[q^2] over tokens 4..515 (for streaming decode)
      - sig_q_p: optional (H_kv, D//2) frozen-weight fallback when live q_sb0/q_sq_mean is unavailable
      - d_rot: rotary dimension (pairs (r, r + d_rot//2) for r < d_rot//2; leaves j >= d_rot unpaired)
    Returns lam_d: (B, H_kv, D) fp32 with det(diag(lam_d)) == 1 prior to [0.25, 4.0] clipping.
    """
    B, H_kv, SB, D_in = k_sb0.shape
    D_val = D_in if D is None else D
    dr = D_val if d_rot is None else d_rot
    kc = k_sb0.float() - k_sb0.float().mean(dim=2, keepdim=True)
    sig_k2 = kc.pow(2).mean(dim=2)  # (B, H_kv, D): centered key variance

    if q_sb0 is not None:
        G = q_sb0.shape[1] // H_kv
        sig_q2 = q_sb0.float().reshape(B, H_kv, G, -1, D_val).pow(2).mean(dim=(2, 3))
    elif q_sq_mean is not None:
        sig_q2 = q_sq_mean.float()
    elif sig_q_p is not None and dr == D_val:
        sq2_half = sig_q_p.unsqueeze(0).expand(B, -1, -1).pow(2)
        sig_q2 = torch.cat([sq2_half, sq2_half], dim=-1)
    else:
        sig_q2 = torch.ones_like(sig_k2)

    if dr > 0:
        hr = dr // 2
        sk_rot = 0.5 * (sig_k2[..., :hr] + sig_k2[..., hr:dr])
        sq_rot = 0.5 * (sig_q2[..., :hr] + sig_q2[..., hr:dr])
        if dr < D_val:
            sig_k2 = torch.cat([sk_rot, sk_rot, sig_k2[..., dr:]], dim=-1)
            sig_q2 = torch.cat([sq_rot, sq_rot, sig_q2[..., dr:]], dim=-1)
        else:
            sig_k2 = torch.cat([sk_rot, sk_rot], dim=-1)
            sig_q2 = torch.cat([sq_rot, sq_rot], dim=-1)

    raw_lam = (sig_k2.clamp(min=1e-12).sqrt() / sig_q2.clamp(min=1e-12).sqrt()).sqrt()
    gm = raw_lam.clamp(min=1e-6).log().mean(dim=-1, keepdim=True).exp()
    return (raw_lam / gm).clamp(0.25, 4.0).contiguous()


def packed_cells_nbytes(cells: Optional[dict]) -> int:
    if cells is None:
        return 0
    if cells.get("is_v3_paged") and cells.get("pool") is not None:
        return int(cells["pool"].active_nbytes(cells.get("used_pages", 0)))
    seen = set()
    total = 0
    for v in cells.values():
        if torch.is_tensor(v):
            ptr = v.data_ptr()
            if ptr not in seen:
                seen.add(ptr)
                total += v.numel() * v.element_size()
    return total


def packed_cells_allocated_nbytes(cells: Optional[dict]) -> int:
    if cells is None:
        return 0
    if cells.get("is_v3_paged") and cells.get("pool") is not None:
        return int(cells["pool"].nbytes())
    return packed_cells_nbytes(cells)


def cascade_cache_nbytes(model: torch.nn.Module) -> int:
    total = 0
    for mod in model.modules():
        cache = getattr(mod, "_ic_cell_cache", None)
        if cache is None:
            continue
        total += packed_cells_nbytes(cache.get("cells"))
        for buf_name in ("k_ex_buf", "v_ex_buf"):
            t = cache.get(buf_name)
            if torch.is_tensor(t):
                total += t.numel() * t.element_size()
    return total


def cascade_cache_allocated_nbytes(model: torch.nn.Module) -> int:
    total = 0
    for mod in model.modules():
        cache = getattr(mod, "_ic_cell_cache", None)
        if cache is None:
            continue
        total += packed_cells_allocated_nbytes(cache.get("cells"))
        for buf_name in ("k_ex_buf", "v_ex_buf"):
            t = cache.get(buf_name)
            if torch.is_tensor(t):
                total += t.numel() * t.element_size()
    return total


if HAS_HF_CACHE:
    class CascadeCacheLayer(CacheLayerMixin):
        is_sliding = False

        def __init__(self):
            super().__init__()
            self._seq_len = 0
            self._cudagraph_mode = False

        def lazy_initialization(self, key_states: torch.Tensor, value_states: Optional[torch.Tensor] = None):
            self.dtype = key_states.dtype
            self.device = key_states.device
            self.is_initialized = True

        def update(self, key_states: torch.Tensor, value_states: torch.Tensor, cache_kwargs=None, **kwargs):
            if not self.is_initialized:
                self.lazy_initialization(key_states)
            D_k, D_v = key_states.shape[-1], value_states.shape[-1]
            v2_ok = bool(CFG.use_triton_decode and not CFG.v3_kernel_abi_active() and _TRITON_DECODE_FN is not None)
            v3_ok = bool(CFG.use_cuda_v3 and CFG.v3_cuda_abi_exact() and _CUDA_V3_DECODE_FN is not None)
            if not (
                (v2_ok or v3_ok)
                and CFG.fast_prefill
                and key_states.is_cuda
                and CFG.cell_size == 32
                and D_k in (64, 128, 256)
                and D_k == D_v
            ):
                raise RuntimeError(
                    "CascadeCache requires either the SM120 CuTeDSL v3 backend (import isocast_cutedsl, "
                    "CFG.use_cuda_v3=True, CFG.v3_cuda_abi_exact()) or the legacy v2 Triton decode ABI "
                    "(CFG.set_math_version('v2'), CFG.use_triton_decode=True), plus CFG.fast_prefill=True, "
                    "CUDA, cell_size=32, D in {64,128,256}. Otherwise use DynamicCache."
                )
            if self._seq_len > 0 and key_states.shape[-2] > 1:
                raise RuntimeError(
                    "CascadeCache supports single-prefill + 1-token streaming decode only "
                    "(multi-turn / chunked prefill requires DynamicCache)."
                )
            if self._cudagraph_mode:
                k_out = key_states.view_as(key_states)
                k_out._ic_from_cascade_cache = True
                k_out._ic_cascade_seq_len = self._seq_len + 1
                k_out._ic_cudagraph_mode = True
                return k_out, value_states
            self._seq_len += key_states.shape[-2]
            k_out = key_states.view_as(key_states)
            k_out._ic_from_cascade_cache = True
            k_out._ic_cascade_seq_len = self._seq_len
            return k_out, value_states

        def get_seq_length(self) -> int:
            return self._seq_len

        def get_max_length(self):
            return None

        def get_max_cache_shape(self) -> int:
            return -1

        def get_mask_sizes(self, query_length: int) -> Tuple[int, int]:
            return self._seq_len + query_length, 0

        def reset(self):
            self._seq_len = 0
            self._cudagraph_mode = False

    class CascadeCache(Cache):
        """Drop-in Hugging Face Cache for IsoCast (zero BF16 KV duplication, 100% CUDAGraph capturable)."""
        def __init__(self):
            super().__init__(layer_class_to_replicate=CascadeCacheLayer)
            self._t_ex_dev_list = []
            self._cg_max_steps = 0
            self._cg_steps_taken = 0

        def set_cudagraph_mode(self, enabled: bool):
            for layer in self.layers:
                layer._cudagraph_mode = bool(enabled)

        def prepare_cudagraph(self, model: torch.nn.Module, t_ex_delta: int = 1, max_steps: int = 1):
            """
            Configure all IsoCast attention layers for zero-sync torch.cuda.CUDAGraph capture & replay.
            - t_ex_delta: must be 1 (next token appends into slot t_ex; total exact len = t_ex + 1).
            - max_steps: max consecutive GPU-side steps (>= 1) before next super-block closure (sizes static K_loc).
            """
            if int(t_ex_delta) != 1:
                raise ValueError(f"prepare_cudagraph requires t_ex_delta == 1, got {t_ex_delta}")
            if int(max_steps) < 1:
                raise ValueError(f"prepare_cudagraph requires max_steps >= 1, got {max_steps}")
            self._t_ex_dev_list = []
            shared_by_key = {}
            steps_req = int(max_steps)
            found_any = False
            for mod in model.modules():
                cc = getattr(mod, "_ic_cell_cache", None)
                if cc is None or cc.get("k_ex_buf") is None:
                    continue
                _adopt_async_cache(cc)
                found_any = True
                if not (cc.get("has_sink") and cc.get("cells") is not None and cc["cells"].get("is_v3_cuda")):
                    raise RuntimeError(
                        "prepare_cudagraph requires steady-state SM120 CUDA v3 cache (C > 0, has_sink=True, is_v3_cuda=True)."
                    )
                end_T_k = cc["last_T_k"] + steps_req
                end_far_span = max(0, ((end_T_k - 1 - CFG.local_exact_tokens - CFG.sink_tokens) // CFG.super_block) * CFG.super_block)
                if end_far_span != cc["far_span"]:
                    raise RuntimeError(
                        f"CUDA graph max_steps={max_steps} crosses a super-block closure "
                        f"(far_span {cc['far_span']} -> {end_far_span}); commit and close super-block in eager mode first."
                    )
                t_ex_cur = CFG.sink_tokens + cc["tail_len"]
                t_ex_val = t_ex_cur + 1
                t_ex_req = t_ex_cur + steps_req
                if t_ex_req > cc["k_ex_buf"].shape[2]:
                    raise RuntimeError(
                        f"CUDA graph t_ex_req={t_ex_req} exceeds k_ex_buf capacity ({cc['k_ex_buf'].shape[2]})"
                    )
                k_dev = (cc["device"], cc["B"], t_ex_val)
                if k_dev not in shared_by_key:
                    t_dev = torch.full((cc["B"],), t_ex_val, device=cc["device"], dtype=torch.int32)
                    shared_by_key[k_dev] = t_dev
                    self._t_ex_dev_list.append(t_dev)
                cc["t_ex_dev"] = shared_by_key[k_dev]
                cc["t_ex_graph_cap"] = int(t_ex_req)
            if not found_any:
                raise RuntimeError("prepare_cudagraph found no initialized IsoCast attention caches on model.")
            self._cg_max_steps = steps_req
            self._cg_steps_taken = 0
            self.set_cudagraph_mode(True)

        def step_cudagraph_dev(self):
            """Advance GPU-resident t_ex_dev by +1 token across all layers (zero CPU-GPU sync)."""
            if self._cg_steps_taken + 1 >= self._cg_max_steps:
                raise RuntimeError(
                    f"step_cudagraph_dev() exceeded prepared max_steps={self._cg_max_steps}; "
                    f"call commit_cudagraph_steps() and re-prepare CUDAGraph first."
                )
            self._cg_steps_taken += 1
            for t_dev in self._t_ex_dev_list:
                t_dev.add_(1)

        def commit_cudagraph_steps(self, model: torch.nn.Module, steps_taken: int):
            """Synchronize Python cache counters after leaving CUDAGraph mode following steps_taken tokens."""
            steps_taken = int(steps_taken)
            if steps_taken < 0:
                raise ValueError(f"steps_taken must be >= 0, got {steps_taken}")
            for mod in model.modules():
                cc = getattr(mod, "_ic_cell_cache", None)
                if cc is None or cc.get("k_ex_buf") is None:
                    continue
                cap = cc.get("t_ex_graph_cap")
                t_ex_new = CFG.sink_tokens + cc["tail_len"] + steps_taken
                if cap is not None and t_ex_new > cap:
                    raise RuntimeError(
                        f"commit_cudagraph_steps(steps_taken={steps_taken}) exceeds prepared t_ex_graph_cap={cap}"
                    )
                cc["tail_len"] += steps_taken
                cc["last_T_k"] += steps_taken
                cc.pop("t_ex_dev", None)
                cc.pop("t_ex_graph_cap", None)
            self._t_ex_dev_list.clear()
            self._cg_max_steps = 0
            self._cg_steps_taken = 0
            for layer in self.layers:
                layer._seq_len += steps_taken
                layer._cudagraph_mode = False


def bisect_cells(
    k_h: torch.Tensor, v_h: torch.Tensor, cell_size: int, super_block: int,
    lam_v: float = 0.75, k_raw: Optional[torch.Tensor] = None, phase_cluster: bool = False,
    d_rot: Optional[int] = None, use_stride: bool = False, w_d: Optional[torch.Tensor] = None,
):
    B, H_kv, span, D = k_h.shape
    num_sb = span // super_block
    cells_per_sb = super_block // cell_size
    num_cells = num_sb * cells_per_sb

    if cells_per_sb == 1:
        return (
            k_h.reshape(B, H_kv, num_cells, cell_size, D),
            v_h.reshape(B, H_kv, num_cells, cell_size, D),
        )

    if phase_cluster:
        k_src = k_raw if k_raw is not None else _rot_inv(k_h, use_stride)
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

    if k_h.is_cuda:
        k_sb = k_h.reshape(B, H_kv, num_sb, super_block, D)
        v_sb = v_h.reshape(B, H_kv, num_sb, super_block, D)
        kf_sb = k_feat_src.reshape(B, H_kv, num_sb, super_block, D)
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

        perm = (
            torch.arange(super_block, device=k_h.device, dtype=torch.long)
            .view(1, 1, 1, super_block)
            .expand(B, H_kv, num_sb, super_block)
            .contiguous()
        )
        ax_base = get_bisect_axis(Df, k_h.device).to(torch.bfloat16)
        for _ in range(cells_per_sb.bit_length() - 1):
            cent = feat - feat.mean(dim=-2, keepdim=True)
            ax = ax_base.expand(*feat.shape[:-2], Df, 1)
            for _ in range(2):
                ax = torch.matmul(cent.transpose(-1, -2), torch.matmul(cent, ax))
                ax = F.normalize(ax.float(), dim=-2).to(torch.bfloat16)
            proj = torch.matmul(cent, ax).squeeze(-1)
            idx = proj.argsort(dim=-1)
            feat = torch.gather(feat, -2, idx.unsqueeze(-1).expand_as(feat))
            perm = torch.gather(perm, -1, idx)
            half_n = feat.shape[-2] // 2
            feat = torch.stack([feat[..., :half_n, :], feat[..., half_n:, :]], dim=-3).flatten(-4, -3)
            perm = torch.stack([perm[..., :half_n], perm[..., half_n:]], dim=-2).flatten(-3, -2)

        perm_flat = perm.reshape(B, H_kv, num_sb, super_block).unsqueeze(-1)
        return (
            torch.gather(k_sb, -2, perm_flat.expand_as(k_sb)).reshape(B, H_kv, num_cells, cell_size, D),
            torch.gather(v_sb, -2, perm_flat.expand_as(v_sb)).reshape(B, H_kv, num_cells, cell_size, D),
        )

    # CPU fallback (uses perm gather so phase_cluster works identically on CPU!)
    k_sb = k_h.reshape(B, H_kv, num_sb, super_block, D)
    v_sb = v_h.reshape(B, H_kv, num_sb, super_block, D)
    kf_sb = k_feat_src.reshape(B, H_kv, num_sb, super_block, D).float()
    if lam_v > 0.0:
        k_rms = kf_sb.pow(2).mean(dim=(-1, -2), keepdim=True).sqrt().clamp(min=1e-6)
        v_rms = v_sb.float().pow(2).mean(dim=(-1, -2), keepdim=True).sqrt().clamp(min=1e-6)
        feat = torch.cat([kf_sb / k_rms, (lam_v * v_sb.float()) / v_rms], dim=-1)
        Df = 2 * D
    else:
        feat = kf_sb
        Df = D
    perm = torch.arange(super_block, device=k_h.device, dtype=torch.long).view(1, 1, 1, super_block).expand(B, H_kv, num_sb, super_block).contiguous()
    ax_base = get_bisect_axis(Df, k_h.device)
    for _ in range(cells_per_sb.bit_length() - 1):
        cent = feat - feat.mean(dim=-2, keepdim=True)
        ax = ax_base.expand(*feat.shape[:-2], Df, 1)
        for _ in range(2):
            ax = F.normalize(torch.matmul(cent.transpose(-1, -2), torch.matmul(cent, ax)), dim=-2)
        idx = torch.matmul(cent, ax).squeeze(-1).argsort(dim=-1)
        feat = torch.gather(feat, -2, idx.unsqueeze(-1).expand_as(feat))
        perm = torch.gather(perm, -1, idx)
        half_n = feat.shape[-2] // 2
        feat = torch.stack([feat[..., :half_n, :], feat[..., half_n:, :]], dim=-3).flatten(-4, -3)
        perm = torch.stack([perm[..., :half_n], perm[..., half_n:]], dim=-2).flatten(-3, -2)
    perm_flat = perm.reshape(B, H_kv, num_sb, super_block).unsqueeze(-1)
    return (
        torch.gather(k_sb, -2, perm_flat.expand_as(k_sb)).reshape(B, H_kv, num_cells, cell_size, D),
        torch.gather(v_sb, -2, perm_flat.expand_as(v_sb)).reshape(B, H_kv, num_cells, cell_size, D),
    )


_TRITON_PACK_FN = None
_TRITON_DECODE_FN = None
_CUDA_V3_PACK_FN = None
_CUDA_V3_DECODE_FN = None
_CUDA_V3_PAGED_DECODE_FN = None
_CUDA_V3_CONCAT_FN = None
_CUDA_V3_BISECT_PACK_FN = None
_CUDA_V3_SB0_GAUGE_FN = None
_CUDA_V3_TRANSFORM_EX_FN = None
_CUDA_V3_INIT_PAGED_FN = None
_CUDA_V3_APPEND_PAGED_FN = None
_CUDA_V3_BISECT_PACK_PAGED_FN = None


def register_triton_pack_fn(fn):
    global _TRITON_PACK_FN
    _TRITON_PACK_FN = fn


def register_triton_decode_fn(fn):
    global _TRITON_DECODE_FN
    _TRITON_DECODE_FN = fn


def register_cuda_v3_fns(
    pack_fn, decode_fn, concat_fn, bisect_pack_fn=None,
    sb0_gauge_fn=None, transform_ex_fn=None,
    paged_decode_fn=None, init_paged_cells_fn=None, append_paged_cells_fn=None,
    bisect_pack_paged_fn=None,
):
    global _CUDA_V3_PACK_FN, _CUDA_V3_DECODE_FN, _CUDA_V3_CONCAT_FN, _CUDA_V3_BISECT_PACK_FN
    global _CUDA_V3_SB0_GAUGE_FN, _CUDA_V3_TRANSFORM_EX_FN
    global _CUDA_V3_PAGED_DECODE_FN, _CUDA_V3_INIT_PAGED_FN, _CUDA_V3_APPEND_PAGED_FN, _CUDA_V3_BISECT_PACK_PAGED_FN
    _CUDA_V3_PACK_FN = pack_fn
    _CUDA_V3_DECODE_FN = decode_fn
    _CUDA_V3_CONCAT_FN = concat_fn
    _CUDA_V3_BISECT_PACK_FN = bisect_pack_fn
    _CUDA_V3_SB0_GAUGE_FN = sb0_gauge_fn
    _CUDA_V3_TRANSFORM_EX_FN = transform_ex_fn
    _CUDA_V3_PAGED_DECODE_FN = paged_decode_fn
    _CUDA_V3_INIT_PAGED_FN = init_paged_cells_fn
    _CUDA_V3_APPEND_PAGED_FN = append_paged_cells_fn
    _CUDA_V3_BISECT_PACK_PAGED_FN = bisect_pack_paged_fn


def build_packed_cells(
    k_h: torch.Tensor, v_h: torch.Tensor, cfg: CascadeConfig,
    v_ref_state: Optional[Tuple[torch.Tensor, int]] = None,
    k_raw: Optional[torch.Tensor] = None,
    d_rot: Optional[int] = None,
    use_stride: bool = False,
    w_d: Optional[torch.Tensor] = None,
    prefer_cuda_v3: bool = False,
) -> dict:
    """Bisects finalized super-blocks and packs nested 2+2-bit K + 4-bit V + causal cell_stats."""
    k_cells, v_cells = bisect_cells(
        k_h, v_h, cfg.cell_size, cfg.super_block,
        lam_v=cfg.joint_kv_bisect_lam, k_raw=k_raw, phase_cluster=cfg.phase_cluster,
        d_rot=d_rot, use_stride=use_stride, w_d=w_d,
    )
    D = k_cells.shape[-1]
    cells_per_sb = cfg.super_block // cfg.cell_size
    if (
        prefer_cuda_v3
        and _CUDA_V3_PACK_FN is not None
        and cfg.use_cuda_v3
        and cfg.v3_cuda_abi_exact()
        and k_cells.is_cuda
        and D in (64, 128, 256)
        and cfg.cell_size == 32
    ):
        return _CUDA_V3_PACK_FN(k_cells, v_cells, cells_per_sb=cells_per_sb, v_ref_state=v_ref_state)
    if (
        _TRITON_PACK_FN is not None
        and cfg.use_triton_decode
        and not cfg.use_fp8_codebooks
        and k_cells.is_cuda
        and D in (64, 128, 256)
        and cfg.cell_size == 32
    ):
        return _TRITON_PACK_FN(k_cells, v_cells, cells_per_sb=cells_per_sb, v_ref_state=v_ref_state)

    B, H_kv, C, N, _ = k_cells.shape
    k_f = k_cells.float()
    v_f = v_cells.float()
    c_B = k_f.mean(dim=-2).to(torch.bfloat16)
    v_mean = v_f.mean(dim=-2).to(torch.bfloat16)
    k_delta = k_f - c_B.float().unsqueeze(-2)
    v_delta = v_f - v_mean.float().unsqueeze(-2)

    k_msb_p, k_lsb_p, k_rms, k_err = pack_tree_k(k_delta, use_fp8_codebooks=cfg.use_fp8_codebooks)
    v_q4_p, v_scale = pack_lm4_v(v_delta, use_fp8_codebooks=cfg.use_fp8_codebooks)

    # Strictly causal cumulative super-block RMS v_ref (identical for prefill & incremental decode!)
    num_sb = C // cells_per_sb
    v_tot2 = v_f.pow(2).sum(dim=-1).mean(dim=-1)  # (B, H_kv, C)
    sb_tot2 = v_tot2.reshape(B, H_kv, num_sb, cells_per_sb).mean(dim=-1)  # (B, H_kv, num_sb)
    prev_sum = v_ref_state[0] if v_ref_state is not None else torch.zeros((B, H_kv, 1), device=k_f.device, dtype=torch.float32)
    prev_cnt = v_ref_state[1] if v_ref_state is not None else 0
    cum_sum = prev_sum + sb_tot2.cumsum(dim=-1)
    sb_cnts = torch.arange(prev_cnt + 1, prev_cnt + num_sb + 1, device=k_f.device, dtype=torch.float32).view(1, 1, num_sb)
    v_ref_cell = (cum_sum / sb_cnts).sqrt().clamp(min=1e-6).repeat_interleave(cells_per_sb, dim=-1)  # (B, H_kv, C)
    new_v_ref_state = (cum_sum[:, :, -1:].contiguous(), prev_cnt + num_sb)

    # nu_max = max_{i in B} ||v_i||_2 / v_ref (safe against canceling-value cells!)
    nu_max = (v_f.norm(dim=-1).amax(dim=-1) / v_ref_cell).to(torch.float16)
    nu1 = (v_delta.norm(dim=-1).pow(2).mean(dim=-1).sqrt() / v_ref_cell).to(torch.float16)
    rho1 = k_err.float().pow(2).mean(dim=-1).sqrt().to(torch.float16)

    return {
        "c_B": c_B,
        "v_mean": v_mean,
        "nu_max": nu_max,
        "nu1": nu1,
        "rho1": rho1,
        "k_msb_p": k_msb_p,
        "k_lsb_p": k_lsb_p,
        "k_rms": k_rms,
        "k_rms_1d": k_rms.squeeze(-1),
        "k_err": k_err,
        "v_q4_p": v_q4_p,
        "v_scale": v_scale,
        "v_scale_1d": v_scale.squeeze(-1),
        "v_ref_state": new_v_ref_state,
    }


def _concat_cells(old_c: dict, new_c: dict) -> dict:
    if old_c.get("is_v3_paged"):
        return _CUDA_V3_APPEND_PAGED_FN(old_c, new_c)
    if old_c.get("is_v3_cuda"):
        return _CUDA_V3_CONCAT_FN(old_c, new_c)
    out = {}
    for k in old_c:
        if k == "v_ref_state":
            out[k] = new_c[k]
        elif k in ("k_rms_1d", "v_scale_1d"):
            continue
        else:
            out[k] = torch.cat([old_c[k], new_c[k]], dim=2)
    out["k_rms_1d"] = out["k_rms"].squeeze(-1)
    out["v_scale_1d"] = out["v_scale"].squeeze(-1)
    return out


# ============================================================================
# 5. Unified V8 Reference Active Evaluator & Drop-In Attention Forward
# ============================================================================

def _eval_sparse_active_ref(
    t1_mask, t2_mask, q_g, s_cent, s_t1, cells, C, m_run, l_run, acc_run,
    use_fp8_codebooks: bool = False,
    k4_all: Optional[torch.Tensor] = None,
    v_all: Optional[torch.Tensor] = None,
):
    if t1_mask.any():
        act = t1_mask.any(dim=(0, 1, 2)).nonzero(as_tuple=True)[0]
        v_src = v_all[:, :, :C] if v_all is not None else None
        for cs in range(0, act.numel(), 32):
            idx = act[cs : cs + 32]
            m_sl = t1_mask.index_select(-1, idx)
            s_sl = s_t1.index_select(-2, idx)
            if v_src is not None:
                v_sl = v_src.index_select(2, idx)
            else:
                vm_sl = cells["v_mean"][:, :, :C].index_select(2, idx).float()
                v_sl = vm_sl.unsqueeze(-2) + unpack_lm4_v(
                    cells["v_q4_p"][:, :, :C].index_select(2, idx),
                    cells["v_scale"][:, :, :C].index_select(2, idx),
                    use_fp8_codebooks=use_fp8_codebooks,
                )
            blk_m = s_sl.masked_fill(~m_sl.unsqueeze(-1), float("-inf")).amax(dim=(-1, -2)).unsqueeze(-1)
            m_new = torch.maximum(m_run, blk_m)
            fix = torch.exp(m_run - m_new)
            w = torch.where(m_sl.unsqueeze(-1), torch.exp((s_sl - m_new.unsqueeze(-1)).clamp(min=-80.0)), torch.zeros_like(s_sl))
            l_run = l_run * fix + w.sum(dim=(-1, -2)).unsqueeze(-1)
            acc_run = acc_run * fix + torch.einsum("bhmcn,bhcnv->bhmv", w, v_sl)
            m_run = m_new

    if t2_mask.any():
        act = t2_mask.any(dim=(0, 1, 2)).nonzero(as_tuple=True)[0]
        k4_src = k4_all[:, :, :C] if k4_all is not None else None
        v_src = v_all[:, :, :C] if v_all is not None else None
        for cs in range(0, act.numel(), 32):
            idx = act[cs : cs + 32]
            m_sl = t2_mask.index_select(-1, idx)
            sc_sl = s_cent.index_select(-1, idx)
            if k4_src is not None:
                k4_sl = k4_src.index_select(2, idx)
            else:
                k4_sl = unpack_4bit_tree_k(
                    cells["k_msb_p"][:, :, :C].index_select(2, idx),
                    cells["k_lsb_p"][:, :, :C].index_select(2, idx),
                    cells["k_rms"][:, :, :C].index_select(2, idx),
                    use_fp8_codebooks=use_fp8_codebooks,
                )
            if v_src is not None:
                v_sl = v_src.index_select(2, idx)
            else:
                vm_sl = cells["v_mean"][:, :, :C].index_select(2, idx).float()
                v_sl = vm_sl.unsqueeze(-2) + unpack_lm4_v(
                    cells["v_q4_p"][:, :, :C].index_select(2, idx),
                    cells["v_scale"][:, :, :C].index_select(2, idx),
                    use_fp8_codebooks=use_fp8_codebooks,
                )
            s_nf = sc_sl.unsqueeze(-1) + torch.einsum("bhmd,bhcnd->bhmcn", q_g, k4_sl)
            blk_m = s_nf.masked_fill(~m_sl.unsqueeze(-1), float("-inf")).amax(dim=(-1, -2)).unsqueeze(-1)
            m_new = torch.maximum(m_run, blk_m)
            fix = torch.exp(m_run - m_new)
            w = torch.where(m_sl.unsqueeze(-1), torch.exp((s_nf - m_new.unsqueeze(-1)).clamp(min=-80.0)), torch.zeros_like(s_nf))
            l_run = l_run * fix + w.sum(dim=(-1, -2)).unsqueeze(-1)
            acc_run = acc_run * fix + torch.einsum("bhmcn,bhcnv->bhmv", w, v_sl)
            m_run = m_new

    return m_run, l_run, acc_run


def isometric_cascade_forward(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    scaling: Optional[float] = None,
    dropout: float = 0.0,
    **kwargs,
) -> Tuple[torch.Tensor, None]:
    cfg = CFG
    orig_dtype = query.dtype
    B, H_q, T_q, D = query.shape
    _, H_kv, T_k, _ = key.shape
    D_v = value.shape[-1]
    scale = scaling if scaling is not None else (1.0 / math.sqrt(D))

    is_causal = getattr(module, "is_causal", True)
    unsupported = (
        attention_mask is not None
        or not is_causal
        or (module.training and dropout > 0.0)
        or D != D_v
        or D % 64 != 0
        or H_q % H_kv != 0
    )
    from_cascade_cache = bool(getattr(key, "_ic_from_cascade_cache", False))
    if unsupported:
        if from_cascade_cache:
            raise RuntimeError(
                "CascadeCache cannot be used with unsupported attention configuration "
                "(requires causal eval, dropout=0, attention_mask=None, D_k==D_v, H_q%H_kv==0); use DynamicCache."
            )
        out = F.scaled_dot_product_attention(
            query, key, value, attn_mask=attention_mask,
            dropout_p=dropout if module.training else 0.0,
            is_causal=(attention_mask is None and is_causal and T_q > 1),
            scale=scale, enable_gqa=(H_q != H_kv),
        )
        return out.transpose(1, 2).contiguous(), None

    groups = H_q // H_kv
    signs = get_rademacher(D, query.device)
    d_rot = get_module_d_rot(module, D)
    use_stride = should_use_stride(D, d_rot, cfg)
    stride_m = (D // 64) if use_stride else 1
    w_phase = compute_phase_weights(module, D, d_rot, cfg, query.device) if cfg.phase_cluster else None
    triton_ok = bool(
        cfg.use_triton_decode
        and not cfg.v3_kernel_abi_active()
        and _TRITON_DECODE_FN is not None
        and query.is_cuda
        and D in (64, 128, 256)
        and groups <= 8
        and cfg.cell_size == 32
    )
    cuda_v3_ok = bool(
        cfg.use_cuda_v3
        and cfg.v3_cuda_abi_exact()
        and _CUDA_V3_DECODE_FN is not None
        and query.is_cuda
        and D in (64, 128, 256)
        and groups <= 8
        and cfg.cell_size == 32
    )
    fast_decode_ok = triton_ok or cuda_v3_ok
    in_cudagraph = bool(getattr(key, "_ic_cudagraph_mode", False))
    if from_cascade_cache and not (fast_decode_ok and cfg.fast_prefill and kwargs.get("use_cache", True) is not False):
        raise RuntimeError(
            "CascadeCache requires fast_decode_ok (SM120 CUDA v3 or legacy v2 Triton: CUDA, D in {64,128,256}, "
            "G<=8, cell_size=32), fast_prefill=True, and use_cache!=False; use DynamicCache otherwise."
        )
    omega_rms = _get_module_omega_rms(module, H_kv, groups, D, query.device) if cfg.use_gqa_l2 else None
    cells_per_sb = cfg.super_block // cfg.cell_size
    use_cache = kwargs.get("use_cache", True)
    cfg_sig = cfg.sig()
    key_fp = key[:, :, :1, :min(8, D)].detach() if (cfg.verify_cache_fp or not query.is_cuda) else None

    cache = getattr(module, "_ic_cell_cache", None)
    if cache is not None and cache.get("pack_done_event") is not None:
        _adopt_async_cache(cache)
    cascade_seq_len = getattr(key, "_ic_cascade_seq_len", None) if from_cascade_cache else None
    is_zero_copy_step = (
        use_cache is not False
        and T_q == 1
        and T_k == 1
        and cache is not None
        and cache.get("k_ex_buf") is not None
        and cache["B"] == B
        and cache["H_kv"] == H_kv
        and cache["D"] == D
        and cache["device"] == query.device
        and cache["cfg_sig"] == cfg_sig
        and (not from_cascade_cache or (cascade_seq_len is not None and cascade_seq_len > T_k and cascade_seq_len == cache["last_T_k"] + 1))
    )
    if from_cascade_cache and cascade_seq_len is not None and cascade_seq_len > T_k and not is_zero_copy_step:
        raise RuntimeError(
            f"CascadeCache sequence length ({cascade_seq_len}) is desynchronized with module._ic_cell_cache "
            f"(last_T_k={cache['last_T_k'] if cache is not None else None}); do not mutate CFG/clear cache mid-generation."
        )
    if is_zero_copy_step:
        T_k = cache["last_T_k"] + 1

    max_far_span = max(0, ((T_k - 1 - cfg.local_exact_tokens - cfg.sink_tokens) // cfg.super_block) * cfg.super_block)

    can_reuse = is_zero_copy_step or (
        use_cache is not False
        and T_q == 1
        and cache is not None
        and cache["B"] == B
        and cache["H_kv"] == H_kv
        and cache["D"] == D
        and cache["device"] == query.device
        and cache["cfg_sig"] == cfg_sig
        and T_k == cache["last_T_k"] + 1
        and (key_fp is None or cache["key_fp"] is None or torch.equal(cache["key_fp"], key_fp))
    )

    lam_d = None
    s_q = None
    s_k = None
    k_ex_direct = None
    v_ex_direct = None

    if can_reuse:
        prev_span = cache["far_span"]
        lam_d = cache.get("lam_d")
        s_q = cache.get("s_q")
        s_k = cache.get("s_k")
        # Streaming short-prefill live sb0 query-energy accumulator (1 KB/KV-head; frozen at token 515!)
        if cfg.use_act_cs and cfg.use_live_q_sb0 and lam_d is None and cache.get("q_sq_sum") is not None:
            q_pos_cur = T_k - 1
            if cfg.sink_tokens <= q_pos_cur < (cfg.sink_tokens + cfg.super_block):
                cache["q_sq_sum"] = cache["q_sq_sum"] + query.float().reshape(B, H_kv, groups, D).pow(2).mean(dim=2)
                cache["q_sq_cnt"] = cache.get("q_sq_cnt", 0) + 1

        if cache.get("k_ex_buf") is not None:
            k_ex_buf = cache["k_ex_buf"]
            v_ex_buf = cache["v_ex_buf"]
            tail_len = cache["tail_len"]
            # Fast steady-state decode path (511/512 steps): fuse Q + K_new + V_new H_64 + gauge + stride + append!
            if (
                cache["has_sink"]
                and max_far_span == prev_span
                and max_far_span > 0
                and cache["cells"] is not None
                and fast_decode_ok
            ):
                C = (max_far_span // cfg.super_block) * cells_per_sb
                if cuda_v3_ok and cache["cells"].get("is_v3_cuda"):
                    q_in = query if query.dtype == torch.bfloat16 else query.to(torch.bfloat16)
                    kn_in = key[:, :, -1:, :]
                    vn_in = value[:, :, -1:, :]
                    if kn_in.dtype != torch.bfloat16:
                        kn_in = kn_in.to(torch.bfloat16)
                    if vn_in.dtype != torch.bfloat16:
                        vn_in = vn_in.to(torch.bfloat16)
                    if in_cudagraph:
                        if "t_ex_dev" not in cache or "t_ex_graph_cap" not in cache:
                            raise RuntimeError(
                                "CascadeCache CUDAGraph mode requires calling cache.prepare_cudagraph(model, ...) first."
                            )
                        if cache["cells"].get("is_v3_paged") and _CUDA_V3_PAGED_DECODE_FN is not None:
                            t_cap = int(cache["t_ex_graph_cap"])
                            out = _CUDA_V3_PAGED_DECODE_FN(
                                q_in, k_ex_buf[:, :, :t_cap, :], v_ex_buf[:, :, :t_cap, :],
                                cache["cells"]["pool"], cache["cells"]["page_table"],
                                cache["cells"]["num_cells_dev"], cache["t_ex_dev"], C,
                                signs, cfg, q_scale=scale, k_new_raw=kn_in, v_new_raw=vn_in,
                                signs_q=s_q, signs_k=s_k, omega_rms=omega_rms, stride_m=stride_m,
                            )
                        else:
                            out = _CUDA_V3_DECODE_FN(
                                q_in, k_ex_buf, v_ex_buf, cache["cells"], C, signs, cfg,
                                q_scale=scale, k_new_raw=kn_in, v_new_raw=vn_in,
                                signs_q=s_q, signs_k=s_k, omega_rms=omega_rms, stride_m=stride_m,
                                t_ex_dev=cache["t_ex_dev"], t_ex_override=cache["t_ex_graph_cap"],
                            )
                    else:
                        tail_len += 1
                        cache["tail_len"] = tail_len
                        cache["last_T_k"] = T_k
                        t_ex = cfg.sink_tokens + tail_len
                        if cache["cells"].get("is_v3_paged") and _CUDA_V3_PAGED_DECODE_FN is not None:
                            t_ex_e = cache.get("t_ex_eager_dev")
                            if t_ex_e is None:
                                t_ex_e = torch.full((B,), t_ex, device=query.device, dtype=torch.int32)
                                cache["t_ex_eager_dev"] = t_ex_e
                            else:
                                t_ex_e.fill_(t_ex)
                            out = _CUDA_V3_PAGED_DECODE_FN(
                                q_in, k_ex_buf[:, :, :t_ex, :], v_ex_buf[:, :, :t_ex, :],
                                cache["cells"]["pool"], cache["cells"]["page_table"],
                                cache["cells"]["num_cells_dev"], t_ex_e, C,
                                signs, cfg, q_scale=scale, k_new_raw=kn_in, v_new_raw=vn_in,
                                signs_q=s_q, signs_k=s_k, omega_rms=omega_rms, stride_m=stride_m,
                            )
                        else:
                            out = _CUDA_V3_DECODE_FN(
                                q_in, k_ex_buf[:, :, :t_ex, :], v_ex_buf[:, :, :t_ex, :], cache["cells"], C, signs, cfg,
                                q_scale=scale, k_new_raw=kn_in, v_new_raw=vn_in,
                                signs_q=s_q, signs_k=s_k, omega_rms=omega_rms, stride_m=stride_m,
                            )
                    return out if out.dtype == orig_dtype else out.to(orig_dtype), None
                tail_len += 1
                cache["tail_len"] = tail_len
                cache["last_T_k"] = T_k
                t_ex = cfg.sink_tokens + tail_len
                out = _TRITON_DECODE_FN(
                    query, k_ex_buf[:, :, :t_ex, :], v_ex_buf[:, :, :t_ex, :], cache["cells"], C, signs, cfg,
                    q_is_raw=True, q_scale=scale, k_new_raw=key[:, :, -1:, :], v_new_raw=value[:, :, -1:, :],
                    signs_q=s_q, signs_k=s_k, omega_rms=omega_rms, stride_m=stride_m,
                )
                return out if out.dtype == orig_dtype else out.to(orig_dtype), None

            ex_is_raw = bool(cache.get("ex_is_raw", False))
            if ex_is_raw:
                k_new = key[:, :, -1:, :].to(k_ex_buf.dtype)
                v_new = value[:, :, -1:, :].to(v_ex_buf.dtype)
            else:
                k_new_in = key[:, :, -1:, :].float()
                if lam_d is not None:
                    k_new_in = k_new_in / lam_d.unsqueeze(2)
                k_new = _rot_fwd(k_new_in, use_stride).to(k_ex_buf.dtype)
                v_new = _rot_fwd(value[:, :, -1:, :], use_stride).to(v_ex_buf.dtype)
            if not cache["has_sink"] and tail_len < cfg.sink_tokens:
                k_ex_buf[:, :, tail_len : tail_len + 1, :] = k_new
                v_ex_buf[:, :, tail_len : tail_len + 1, :] = v_new
                tail_len += 1
                if tail_len == cfg.sink_tokens:
                    cache["has_sink"] = True
                    tail_len = 0
            else:
                pos = cfg.sink_tokens + tail_len
                k_ex_buf[:, :, pos : pos + 1, :] = k_new
                v_ex_buf[:, :, pos : pos + 1, :] = v_new
                tail_len += 1
            if max_far_span > prev_span:
                delta_span = max_far_span - prev_span
                k_raw_sb = None
                # First super-block closure after a short prefill (<645): finalize strictly causal SB0 gauge once!
                if cfg.use_act_cs and prev_span == 0 and lam_d is None:
                    q_sq_cnt = cache.get("q_sq_cnt", 0)
                    q_sq_mean = (cache["q_sq_sum"] / q_sq_cnt) if (cfg.use_live_q_sb0 and q_sq_cnt > 0) else None
                    sig_q_p = _get_module_sig_q_p(module, H_kv, groups, D, query.device) if (q_sq_mean is None and d_rot == D) else None
                    if ex_is_raw:
                        k_sb0_raw = k_ex_buf[:, :, cfg.sink_tokens : cfg.sink_tokens + cfg.super_block, :]
                    else:
                        t_buf_tot = cfg.sink_tokens + tail_len
                        k_buf_raw = _rot_inv(k_ex_buf[:, :, :t_buf_tot, :], use_stride)
                        k_sb0_raw = k_buf_raw[:, :, cfg.sink_tokens : cfg.sink_tokens + cfg.super_block, :]
                    lam_d = compute_act_sb0_gauge(
                        k_sb0_raw, sig_q_p=sig_q_p, D=D, q_sq_mean=q_sq_mean, d_rot=d_rot
                    )
                    lam_perm = stride_interleave(lam_d) if use_stride else lam_d
                    s_q = (signs.view(1, 1, D) * lam_perm).contiguous()
                    s_k = (signs.view(1, 1, D) / lam_perm).contiguous()
                    cache["lam_d"], cache["s_q"], cache["s_k"] = lam_d, s_q, s_k
                    cache["q_sq_sum"] = None
                    if not ex_is_raw:
                        # Re-gauge buffered sinks + tail tokens once in-place so all tokens share lam_d
                        k_buf_g = k_buf_raw / lam_d.unsqueeze(2)
                        k_ex_buf[:, :, :t_buf_tot, :] = _rot_fwd(k_buf_g, use_stride).to(k_ex_buf.dtype)
                        k_raw_sb = k_buf_g[:, :, cfg.sink_tokens : cfg.sink_tokens + delta_span, :]

                v_ref_prev = cache["cells"]["v_ref_state"] if cache["cells"] is not None else None
                if ex_is_raw:
                    vec_align = 2 * (D // 32)
                    can_fused_sb0 = (
                        cuda_v3_ok
                        and _CUDA_V3_BISECT_PACK_FN is not None
                        and cfg.super_block == 512
                        and cfg.cell_size == 32
                        and k_ex_buf.dtype == torch.bfloat16
                        and v_ex_buf.dtype == torch.bfloat16
                        and k_ex_buf.data_ptr() % vec_align == 0
                        and v_ex_buf.data_ptr() % vec_align == 0
                    )
                    k_sb_sl = k_ex_buf[:, :, cfg.sink_tokens : cfg.sink_tokens + delta_span, :]
                    v_sb_sl = v_ex_buf[:, :, cfg.sink_tokens : cfg.sink_tokens + delta_span, :]
                    if can_fused_sb0:
                        new_c = _CUDA_V3_BISECT_PACK_FN(
                            k_sb_sl, v_sb_sl, signs, lam_d=lam_d, signs_k=s_k, w_d=w_phase,
                            lam_v=cfg.joint_kv_bisect_lam, phase_cluster=cfg.phase_cluster,
                            stride_m=stride_m, v_ref_state=v_ref_prev,
                        )
                    else:
                        k_sb_f = k_sb_sl.float()
                        if lam_d is not None:
                            k_sb_f = k_sb_f / lam_d.unsqueeze(2)
                        new_c = build_packed_cells(
                            _rot_fwd(k_sb_f, use_stride), _rot_fwd(v_sb_sl, use_stride),
                            cfg, v_ref_state=v_ref_prev, k_raw=k_sb_f, d_rot=d_rot, use_stride=use_stride, w_d=w_phase,
                            prefer_cuda_v3=cuda_v3_ok,
                        )
                else:
                    new_c = build_packed_cells(
                        k_ex_buf[:, :, cfg.sink_tokens : cfg.sink_tokens + delta_span, :],
                        v_ex_buf[:, :, cfg.sink_tokens : cfg.sink_tokens + delta_span, :],
                        cfg, v_ref_state=v_ref_prev, k_raw=k_raw_sb, d_rot=d_rot, use_stride=use_stride, w_d=w_phase,
                        prefer_cuda_v3=cuda_v3_ok,
                    )
                if cache["cells"] is None:
                    if (
                        cuda_v3_ok
                        and cfg.super_block == 512
                        and new_c.get("is_v3_cuda")
                        and _CUDA_V3_INIT_PAGED_FN is not None
                        and _CUDA_V3_APPEND_PAGED_FN is not None
                        and _CUDA_V3_PAGED_DECODE_FN is not None
                    ):
                        cache["cells"] = _CUDA_V3_INIT_PAGED_FN(new_c, extra_pages_per_req=4)
                    else:
                        cache["cells"] = new_c
                else:
                    cache["cells"] = _concat_cells(cache["cells"], new_c)
                rem = tail_len - delta_span
                if ex_is_raw:
                    # Transform sinks [0..sink) and surviving tail [sink+delta..sink+tail) into rotated exact buffer
                    k_s_raw = k_ex_buf[:, :, : cfg.sink_tokens, :].clone()
                    v_s_raw = v_ex_buf[:, :, : cfg.sink_tokens, :].clone()
                    k_t_raw = (
                        k_ex_buf[:, :, cfg.sink_tokens + delta_span : cfg.sink_tokens + tail_len, :].clone()
                        if rem > 0
                        else None
                    )
                    v_t_raw = (
                        v_ex_buf[:, :, cfg.sink_tokens + delta_span : cfg.sink_tokens + tail_len, :].clone()
                        if rem > 0
                        else None
                    )
                    if (
                        cuda_v3_ok
                        and _CUDA_V3_TRANSFORM_EX_FN is not None
                        and k_ex_buf.dtype == torch.bfloat16
                        and v_ex_buf.dtype == torch.bfloat16
                    ):
                        _CUDA_V3_TRANSFORM_EX_FN(
                            k_s_raw, v_s_raw, signs, s_k, k_ex_buf, v_ex_buf, out_tok_off=0, stride_m=stride_m
                        )
                        if rem > 0:
                            _CUDA_V3_TRANSFORM_EX_FN(
                                k_t_raw, v_t_raw, signs, s_k, k_ex_buf, v_ex_buf,
                                out_tok_off=cfg.sink_tokens, stride_m=stride_m,
                            )
                    else:
                        k_s_f = k_s_raw.float()
                        if lam_d is not None:
                            k_s_f = k_s_f / lam_d.unsqueeze(2)
                        k_ex_buf[:, :, : cfg.sink_tokens, :] = _rot_fwd(k_s_f, use_stride).to(k_ex_buf.dtype)
                        v_ex_buf[:, :, : cfg.sink_tokens, :] = _rot_fwd(v_s_raw, use_stride).to(v_ex_buf.dtype)
                        if rem > 0:
                            k_t_f = k_t_raw.float()
                            if lam_d is not None:
                                k_t_f = k_t_f / lam_d.unsqueeze(2)
                            k_ex_buf[:, :, cfg.sink_tokens : cfg.sink_tokens + rem, :] = _rot_fwd(k_t_f, use_stride).to(k_ex_buf.dtype)
                            v_ex_buf[:, :, cfg.sink_tokens : cfg.sink_tokens + rem, :] = _rot_fwd(v_t_raw, use_stride).to(v_ex_buf.dtype)
                    cache["ex_is_raw"] = False
                    ex_is_raw = False
                elif rem > 0:
                    k_ex_buf[:, :, cfg.sink_tokens : cfg.sink_tokens + rem, :] = (
                        k_ex_buf[:, :, cfg.sink_tokens + delta_span : cfg.sink_tokens + tail_len, :].clone()
                    )
                    v_ex_buf[:, :, cfg.sink_tokens : cfg.sink_tokens + rem, :] = (
                        v_ex_buf[:, :, cfg.sink_tokens + delta_span : cfg.sink_tokens + tail_len, :].clone()
                    )
                tail_len = rem
                cache["far_span"] = max_far_span
            cache["tail_len"] = tail_len
            cache["last_T_k"] = T_k
            cells = cache["cells"]
            usable_sb = max_far_span // cfg.super_block
            C = usable_sb * cells_per_sb
            t_ex = (cfg.sink_tokens + tail_len) if cache["has_sink"] else tail_len
            if fast_decode_ok and C > 0 and cells is not None:
                if cuda_v3_ok and cells.get("is_v3_cuda"):
                    q_in = query if query.dtype == torch.bfloat16 else query.to(torch.bfloat16)
                    if cells.get("is_v3_paged") and _CUDA_V3_PAGED_DECODE_FN is not None:
                        t_ex_e = cache.get("t_ex_eager_dev")
                        if t_ex_e is None:
                            t_ex_e = torch.full((B,), t_ex, device=query.device, dtype=torch.int32)
                            cache["t_ex_eager_dev"] = t_ex_e
                        else:
                            t_ex_e.fill_(t_ex)
                        out = _CUDA_V3_PAGED_DECODE_FN(
                            q_in, k_ex_buf[:, :, :t_ex, :], v_ex_buf[:, :, :t_ex, :],
                            cells["pool"], cells["page_table"], cells["num_cells_dev"], t_ex_e, C,
                            signs, cfg, q_scale=scale, signs_q=s_q, signs_k=s_k, omega_rms=omega_rms, stride_m=stride_m,
                        )
                    else:
                        out = _CUDA_V3_DECODE_FN(
                            q_in, k_ex_buf[:, :, :t_ex, :], v_ex_buf[:, :, :t_ex, :], cells, C, signs, cfg,
                            q_scale=scale, signs_q=s_q, signs_k=s_k, omega_rms=omega_rms, stride_m=stride_m,
                        )
                else:
                    out = _TRITON_DECODE_FN(
                        query, k_ex_buf[:, :, :t_ex, :], v_ex_buf[:, :, :t_ex, :], cells, C, signs, cfg,
                        q_is_raw=True, q_scale=scale, signs_q=s_q, signs_k=s_k, omega_rms=omega_rms, stride_m=stride_m,
                    )
                return out if out.dtype == orig_dtype else out.to(orig_dtype), None
            if C == 0 and ex_is_raw:
                q_sdpa = query if query.dtype == k_ex_buf.dtype else query.to(k_ex_buf.dtype)
                out_raw = F.scaled_dot_product_attention(
                    q_sdpa, k_ex_buf[:, :, :t_ex, :], v_ex_buf[:, :, :t_ex, :],
                    is_causal=False, scale=scale, enable_gqa=(H_q != H_kv),
                )
                return out_raw.transpose(1, 2).contiguous().to(orig_dtype), None
            if C == 0 and query.is_cuda:
                q_in_f = query.float()
                if lam_d is not None:
                    q_in_f = q_in_f * lam_d.repeat_interleave(groups, dim=1).unsqueeze(2)
                q_h = (_rot_fwd(q_in_f, use_stride) * scale).to(k_ex_buf.dtype)
                out_h = F.scaled_dot_product_attention(
                    q_h, k_ex_buf[:, :, :t_ex, :], v_ex_buf[:, :, :t_ex, :],
                    is_causal=False, scale=1.0, enable_gqa=(H_q != H_kv),
                )
                return _rot_inv(out_h, use_stride).transpose(1, 2).contiguous().to(orig_dtype), None
            k_ex_direct = k_ex_buf[:, :, :t_ex, :].float()
            v_ex_direct = v_ex_buf[:, :, :t_ex, :].float()
        else:
            if max_far_span > prev_span:
                if cfg.use_act_cs and prev_span == 0 and lam_d is None:
                    q_sq_cnt = cache.get("q_sq_cnt", 0)
                    q_sq_mean = (cache["q_sq_sum"] / q_sq_cnt) if (cfg.use_live_q_sb0 and q_sq_cnt > 0) else None
                    sig_q_p = _get_module_sig_q_p(module, H_kv, groups, D, query.device) if (q_sq_mean is None and d_rot == D) else None
                    lam_d = compute_act_sb0_gauge(
                        key[:, :, cfg.sink_tokens : cfg.sink_tokens + cfg.super_block, :],
                        sig_q_p=sig_q_p, D=D, q_sq_mean=q_sq_mean, d_rot=d_rot,
                    )
                    lam_perm = stride_interleave(lam_d) if use_stride else lam_d
                    s_q = (signs.view(1, 1, D) * lam_perm).contiguous()
                    s_k = (signs.view(1, 1, D) / lam_perm).contiguous()
                    cache["lam_d"], cache["s_q"], cache["s_k"] = lam_d, s_q, s_k
                    cache["q_sq_sum"] = None

                s_idx = cfg.sink_tokens + prev_span
                e_idx = cfg.sink_tokens + max_far_span
                v_ref_prev = cache["cells"]["v_ref_state"] if cache["cells"] is not None else None
                k_sl_raw = key[:, :, s_idx:e_idx, :].float()
                if lam_d is not None:
                    k_sl_raw = k_sl_raw / lam_d.unsqueeze(2)
                new_c = build_packed_cells(
                    _rot_fwd(k_sl_raw, use_stride),
                    _rot_fwd(value[:, :, s_idx:e_idx, :], use_stride),
                    cfg, v_ref_state=v_ref_prev, k_raw=k_sl_raw, d_rot=d_rot, use_stride=use_stride, w_d=w_phase,
                    prefer_cuda_v3=(cuda_v3_ok and (cache["cells"] is None or bool(cache["cells"].get("is_v3_cuda")))),
                )
                cache["cells"] = new_c if cache["cells"] is None else _concat_cells(cache["cells"], new_c)
                cache["far_span"] = max_far_span
            cache["last_T_k"] = T_k
            cells = cache["cells"]
            usable_sb = max_far_span // cfg.super_block
            C = usable_sb * cells_per_sb
            far_end = cfg.sink_tokens + max_far_span
            if C > 0 and cells is not None:
                k_ex_raw = torch.cat([key[:, :, : cfg.sink_tokens, :], key[:, :, far_end:T_k, :]], dim=2).float()
                if lam_d is not None:
                    k_ex_raw = k_ex_raw / lam_d.unsqueeze(2)
                k_ex_h = _rot_fwd(k_ex_raw, use_stride)
                v_ex_h = _rot_fwd(torch.cat([value[:, :, : cfg.sink_tokens, :], value[:, :, far_end:T_k, :]], dim=2), use_stride)
                if cuda_v3_ok and cells.get("is_v3_cuda"):
                    q_in = query if query.dtype == torch.bfloat16 else query.to(torch.bfloat16)
                    out = _CUDA_V3_DECODE_FN(
                        q_in, k_ex_h.to(torch.bfloat16), v_ex_h.to(torch.bfloat16), cells, C, signs, cfg,
                        q_scale=scale, signs_q=s_q, signs_k=s_k, omega_rms=omega_rms, stride_m=stride_m,
                    )
                    return out.to(orig_dtype), None
                if triton_ok:
                    out = _TRITON_DECODE_FN(
                        query, k_ex_h, v_ex_h, cells, C, signs, cfg,
                        q_is_raw=True, q_scale=scale, signs_q=s_q, signs_k=s_k, omega_rms=omega_rms, stride_m=stride_m,
                    )
                    return out.to(orig_dtype), None
                k_ex_direct = k_ex_h
                v_ex_direct = v_ex_h
        if max_far_span > 0 or k_ex_direct is not None:
            q_in_f = query.float()
            if lam_d is not None:
                q_in_f = q_in_f * lam_d.repeat_interleave(groups, dim=1).unsqueeze(2)
            q_h = _rot_fwd(q_in_f, use_stride) * scale
            if k_ex_direct is None:
                k_in_f = key.float()
                if lam_d is not None:
                    k_in_f = k_in_f / lam_d.unsqueeze(2)
                k_h = _rot_fwd(k_in_f, use_stride)
                v_h = _rot_fwd(value, use_stride)
            else:
                k_h = None
                v_h = None
        else:
            q_h = k_h = v_h = None
    else:
        q_sq_sum = None
        q_sq_cnt = 0
        is_cont_chunk = (
            cache is not None
            and cache["B"] == B
            and cache["H_kv"] == H_kv
            and cache["D"] == D
            and cache["device"] == query.device
            and cache["cfg_sig"] == cfg_sig
            and T_k == cache["last_T_k"] + T_q
            and (key_fp is None or cache["key_fp"] is None or torch.equal(cache["key_fp"], key_fp))
        )
        if cfg.use_act_cs:
            if max_far_span > 0:
                if is_cont_chunk and cache.get("lam_d") is not None:
                    lam_d, s_q, s_k = cache["lam_d"], cache["s_q"], cache["s_k"]
                else:
                    q_sb0 = (
                        query[:, :, cfg.sink_tokens : cfg.sink_tokens + cfg.super_block, :]
                        if (cfg.use_live_q_sb0 and T_q == T_k)
                        else None
                    )
                    q_sq_mean = None
                    if q_sb0 is None and cfg.use_live_q_sb0 and is_cont_chunk and cache.get("q_sq_sum") is not None:
                        qs_acc = cache["q_sq_sum"]
                        qc_acc = cache.get("q_sq_cnt", 0)
                        q_off = T_k - T_q
                        ov_s = max(q_off, cfg.sink_tokens)
                        ov_e = min(T_k, cfg.sink_tokens + cfg.super_block)
                        if ov_e > ov_s:
                            q_sl = query[:, :, ov_s - q_off : ov_e - q_off, :].float()
                            qs_acc = qs_acc + q_sl.reshape(B, H_kv, groups, ov_e - ov_s, D).pow(2).mean(dim=2).sum(dim=2)
                            qc_acc += ov_e - ov_s
                        if qc_acc > 0:
                            q_sq_mean = qs_acc / qc_acc
                    sig_q_p = (
                        _get_module_sig_q_p(module, H_kv, groups, D, query.device)
                        if (q_sb0 is None and q_sq_mean is None and d_rot == D)
                        else None
                    )
                    k_sb0_sl = key[:, :, cfg.sink_tokens : cfg.sink_tokens + cfg.super_block, :]
                    vec_align = 2 * (D // 32)
                    use_cuda_gauge = (
                        cuda_v3_ok
                        and _CUDA_V3_SB0_GAUGE_FN is not None
                        and q_sq_mean is None
                        and sig_q_p is None
                        and (d_rot % 2 == 0)
                        and k_sb0_sl.dtype == torch.bfloat16
                        and k_sb0_sl.data_ptr() % vec_align == 0
                        and k_sb0_sl.stride(3) == 1
                        and k_sb0_sl.stride(2) % D == 0
                        and k_sb0_sl.stride(1) % D == 0
                        and (B == 1 or k_sb0_sl.stride(0) % D == 0)
                        and (
                            q_sb0 is None
                            or (
                                q_sb0.dtype == torch.bfloat16
                                and q_sb0.data_ptr() % vec_align == 0
                                and q_sb0.stride(3) == 1
                                and q_sb0.stride(2) % D == 0
                                and q_sb0.stride(1) % D == 0
                                and (B == 1 or q_sb0.stride(0) % D == 0)
                            )
                        )
                    )
                    if use_cuda_gauge:
                        lam_d, s_q, s_k = _CUDA_V3_SB0_GAUGE_FN(
                            k_sb0_sl, signs, q_sb0=q_sb0, d_rot=d_rot, stride_m=stride_m
                        )
                    else:
                        lam_d = compute_act_sb0_gauge(
                            k_sb0_sl,
                            sig_q_p=sig_q_p, D=D, q_sb0=q_sb0, q_sq_mean=q_sq_mean, d_rot=d_rot,
                        )
                        lam_perm = stride_interleave(lam_d) if use_stride else lam_d
                        s_q = (signs.view(1, 1, D) * lam_perm).contiguous()
                        s_k = (signs.view(1, 1, D) / lam_perm).contiguous()
            elif cfg.use_live_q_sb0 and use_cache is not False:
                # Preserve prior q_sq_sum across chunked prefill / multi-turn appends while T_k < 645
                if is_cont_chunk and cache.get("q_sq_sum") is not None:
                    q_sq_sum = cache["q_sq_sum"]
                    q_sq_cnt = cache.get("q_sq_cnt", 0)
                else:
                    q_sq_sum = torch.zeros((B, H_kv, D), device=query.device, dtype=torch.float32)
                    q_sq_cnt = 0
                q_off = T_k - T_q
                ov_s = max(q_off, cfg.sink_tokens)
                ov_e = min(T_k, cfg.sink_tokens + cfg.super_block)
                if ov_e > ov_s:
                    q_sl = query[:, :, ov_s - q_off : ov_e - q_off, :].float()
                    q_sq_sum = q_sq_sum + q_sl.reshape(B, H_kv, groups, ov_e - ov_s, D).pow(2).mean(dim=2).sum(dim=2)
                    q_sq_cnt += ov_e - ov_s

        if (
            cfg.fast_prefill
            and use_cache is not False
            and T_q >= 1
            and T_q == T_k
        ):
            vec_align = 2 * (D // 32)
            use_fused_pack = (
                cuda_v3_ok
                and _CUDA_V3_BISECT_PACK_FN is not None
                and cfg.super_block == 512
                and cfg.cell_size == 32
                and key.dtype == torch.bfloat16
                and value.dtype == torch.bfloat16
                and key.data_ptr() % vec_align == 0
                and value.data_ptr() % vec_align == 0
                and key.stride(3) == 1 and value.stride(3) == 1
                and key.stride(1) % D == 0 and key.stride(2) % D == 0
                and value.stride(1) % D == 0 and value.stride(2) % D == 0
                and (B == 1 or (key.stride(0) % D == 0 and value.stride(0) % D == 0))
            )
            do_async = (
                use_fused_pack
                and max_far_span > 0
                and cfg.use_async_prefill_pack
                and not torch.cuda.is_current_stream_capturing()
            )
            ev_in = None
            if do_async:
                # Pre-warm global cached tensors on cur_s BEFORE ev_in so pack_s never races on cold caches
                get_w_rad(D, query.device, torch.float32)
                if hasattr(_CUDA_V3_BISECT_PACK_FN, "_prewarm"):
                    _CUDA_V3_BISECT_PACK_FN._prewarm(D, cfg.joint_kv_bisect_lam, cfg.phase_cluster, use_stride, query.device)
                cur_s = torch.cuda.current_stream(query.device)
                ev_in = torch.cuda.Event()
                ev_in.record(cur_s)

            out = F.scaled_dot_product_attention(
                query, key, value, is_causal=(T_q > 1), scale=scale, enable_gqa=(H_q != H_kv)
            )

            def _do_pack_and_ex():
                _cells = None
                if max_far_span > 0:
                    if use_fused_pack:
                        if (
                            _CUDA_V3_BISECT_PACK_PAGED_FN is not None
                            and _CUDA_V3_APPEND_PAGED_FN is not None
                            and _CUDA_V3_PAGED_DECODE_FN is not None
                        ):
                            _cells = _CUDA_V3_BISECT_PACK_PAGED_FN(
                                key[:, :, cfg.sink_tokens : cfg.sink_tokens + max_far_span, :],
                                value[:, :, cfg.sink_tokens : cfg.sink_tokens + max_far_span, :],
                                signs, lam_d=lam_d, signs_k=s_k, w_d=w_phase,
                                lam_v=cfg.joint_kv_bisect_lam, phase_cluster=cfg.phase_cluster,
                                stride_m=stride_m, extra_pages_per_req=4,
                            )
                        else:
                            _cells = _CUDA_V3_BISECT_PACK_FN(
                                key[:, :, cfg.sink_tokens : cfg.sink_tokens + max_far_span, :],
                                value[:, :, cfg.sink_tokens : cfg.sink_tokens + max_far_span, :],
                                signs, lam_d=lam_d, signs_k=s_k, w_d=w_phase,
                                lam_v=cfg.joint_kv_bisect_lam, phase_cluster=cfg.phase_cluster,
                                stride_m=stride_m,
                            )
                    else:
                        k_far_raw = key[:, :, cfg.sink_tokens : cfg.sink_tokens + max_far_span, :].float()
                        if lam_d is not None:
                            k_far_raw = k_far_raw / lam_d.unsqueeze(2)
                        _cells = build_packed_cells(
                            _rot_fwd(k_far_raw, use_stride),
                            _rot_fwd(value[:, :, cfg.sink_tokens : cfg.sink_tokens + max_far_span, :], use_stride),
                            cfg, k_raw=k_far_raw, d_rot=d_rot, use_stride=use_stride, w_d=w_phase,
                            prefer_cuda_v3=cuda_v3_ok,
                        )
                    if (
                        cuda_v3_ok
                        and cfg.super_block == 512
                        and _cells.get("is_v3_cuda")
                        and not _cells.get("is_v3_paged")
                        and _CUDA_V3_INIT_PAGED_FN is not None
                        and _CUDA_V3_APPEND_PAGED_FN is not None
                        and _CUDA_V3_PAGED_DECODE_FN is not None
                    ):
                        _cells = _CUDA_V3_INIT_PAGED_FN(_cells, extra_pages_per_req=4)
                if fast_decode_ok:
                    far_end = cfg.sink_tokens + max_far_span
                    buf_cap = cfg.sink_tokens + cfg.local_exact_tokens + cfg.super_block + 64
                    _k_ex_buf = torch.empty((B, H_kv, buf_cap, D), device=query.device, dtype=torch.bfloat16)
                    _v_ex_buf = torch.empty((B, H_kv, buf_cap, D), device=query.device, dtype=torch.bfloat16)
                    if max_far_span == 0:
                        # Defer H_64 rotation while C == 0: avoids 4 FP32 GEMMs/layer during short decode
                        # and avoids _rot_inv round-trip when SB0 closes at T_k = 645!
                        _k_ex_buf[:, :, :T_k, :].copy_(key)
                        _v_ex_buf[:, :, :T_k, :].copy_(value)
                        if T_k >= cfg.sink_tokens:
                            _tail_len = T_k - cfg.sink_tokens
                            _has_sink = True
                        else:
                            _tail_len = T_k
                            _has_sink = False
                        return _cells, _k_ex_buf, _v_ex_buf, _tail_len, _has_sink, True
                    _tail_len = T_k - far_end
                    if use_fused_pack and _CUDA_V3_TRANSFORM_EX_FN is not None:
                        _CUDA_V3_TRANSFORM_EX_FN(
                            key[:, :, : cfg.sink_tokens, :], value[:, :, : cfg.sink_tokens, :],
                            signs, s_k, _k_ex_buf, _v_ex_buf, out_tok_off=0, stride_m=stride_m,
                        )
                        if _tail_len > 0:
                            _CUDA_V3_TRANSFORM_EX_FN(
                                key[:, :, far_end:T_k, :], value[:, :, far_end:T_k, :],
                                signs, s_k, _k_ex_buf, _v_ex_buf, out_tok_off=cfg.sink_tokens, stride_m=stride_m,
                            )
                    else:
                        k_s_in = key[:, :, : cfg.sink_tokens, :].float()
                        if lam_d is not None:
                            k_s_in = k_s_in / lam_d.unsqueeze(2)
                        _k_ex_buf[:, :, : cfg.sink_tokens, :] = _rot_fwd(k_s_in, use_stride).to(torch.bfloat16)
                        _v_ex_buf[:, :, : cfg.sink_tokens, :] = _rot_fwd(value[:, :, : cfg.sink_tokens, :], use_stride).to(torch.bfloat16)
                        if _tail_len > 0:
                            k_t_in = key[:, :, far_end:T_k, :].float()
                            if lam_d is not None:
                                k_t_in = k_t_in / lam_d.unsqueeze(2)
                            _k_ex_buf[:, :, cfg.sink_tokens : cfg.sink_tokens + _tail_len, :] = _rot_fwd(k_t_in, use_stride).to(torch.bfloat16)
                            _v_ex_buf[:, :, cfg.sink_tokens : cfg.sink_tokens + _tail_len, :] = _rot_fwd(
                                value[:, :, far_end:T_k, :], use_stride
                            ).to(torch.bfloat16)
                    return _cells, _k_ex_buf, _v_ex_buf, _tail_len, True, False
                return _cells, None, None, 0, False, False

            pack_done_event = None
            if do_async:
                pack_s = _get_pack_stream(query.device)
                pack_s.wait_event(ev_in)
                key.record_stream(pack_s)
                value.record_stream(pack_s)
                signs.record_stream(pack_s)
                if lam_d is not None:
                    lam_d.record_stream(pack_s)
                if s_k is not None:
                    s_k.record_stream(pack_s)
                if w_phase is not None:
                    w_phase.record_stream(pack_s)
                with torch.cuda.stream(pack_s):
                    cells, k_ex_buf, v_ex_buf, tail_len, has_sink, ex_is_raw = _do_pack_and_ex()
                    pack_done_event = torch.cuda.Event()
                    pack_done_event.record(pack_s)
            else:
                cells, k_ex_buf, v_ex_buf, tail_len, has_sink, ex_is_raw = _do_pack_and_ex()

            if fast_decode_ok:
                module._ic_cell_cache = {
                    "B": B, "H_kv": H_kv, "D": D, "device": query.device,
                    "cfg_sig": cfg_sig, "key_fp": key_fp,
                    "last_T_k": T_k, "far_span": max_far_span, "cells": cells,
                    "k_ex_buf": k_ex_buf, "v_ex_buf": v_ex_buf,
                    "tail_len": tail_len, "has_sink": has_sink, "ex_is_raw": ex_is_raw,
                    "lam_d": lam_d, "s_q": s_q, "s_k": s_k,
                    "q_sq_sum": q_sq_sum, "q_sq_cnt": q_sq_cnt,
                    "pack_done_event": pack_done_event,
                }
            else:
                module._ic_cell_cache = {
                    "B": B, "H_kv": H_kv, "D": D, "device": query.device,
                    "cfg_sig": cfg_sig, "key_fp": key_fp,
                    "last_T_k": T_k, "far_span": max_far_span, "cells": cells,
                    "lam_d": lam_d, "s_q": s_q, "s_k": s_k,
                    "q_sq_sum": q_sq_sum, "q_sq_cnt": q_sq_cnt,
                    "pack_done_event": pack_done_event,
                }
            return out.transpose(1, 2).contiguous().to(orig_dtype), None

        if max_far_span > 0:
            q_in_f = query.float()
            k_in_f = key.float()
            if lam_d is not None:
                q_in_f = q_in_f * lam_d.repeat_interleave(groups, dim=1).unsqueeze(2)
                k_in_f = k_in_f / lam_d.unsqueeze(2)
            q_h = _rot_fwd(q_in_f, use_stride) * scale
            k_h = _rot_fwd(k_in_f, use_stride)
            v_h = _rot_fwd(value, use_stride)
            cells = build_packed_cells(
                k_h[:, :, cfg.sink_tokens : cfg.sink_tokens + max_far_span, :],
                v_h[:, :, cfg.sink_tokens : cfg.sink_tokens + max_far_span, :],
                cfg, k_raw=k_in_f[:, :, cfg.sink_tokens : cfg.sink_tokens + max_far_span, :],
                d_rot=d_rot, use_stride=use_stride, w_d=w_phase,
            )
        else:
            q_h = k_h = v_h = None
            cells = None
        if use_cache is not False:
            module._ic_cell_cache = {
                "B": B, "H_kv": H_kv, "D": D, "device": query.device,
                "cfg_sig": cfg_sig, "key_fp": key_fp,
                "last_T_k": T_k, "far_span": max_far_span, "cells": cells,
                "lam_d": lam_d, "s_q": s_q, "s_k": s_k,
                "q_sq_sum": q_sq_sum, "q_sq_cnt": q_sq_cnt,
            }

    # PyTorch reference path (prefill when use_cache=False, v3 FP32 reference, or CPU evaluation)
    N = cfg.cell_size
    exact_bytes_cell = 4 * D * N
    screen_bytes_cell = 2 * D + (D // 4 + 4) * N + 6
    mono_extra_bytes = 2 * D
    v4_bytes_cell = (D // 2 + 2) * N
    t1_extra_bytes = 2 * D + v4_bytes_cell
    t2_extra_bytes = 2 * D + (D // 4) * N + v4_bytes_cell

    # For multi-tile full-sequence reference evaluation (T_q > q_tile_size), pre-unpack bit-exact
    # tensors locally (NEVER stored in cells dict -> packed_cells_nbytes stays exact 150.19 B/tok).
    k_q2_cache = k_q4_cache = v_full_cache = None
    if cells is not None and T_q > cfg.q_tile_size:
        k_q2_cache = unpack_2bit_k(cells["k_msb_p"], cells["k_rms"], use_fp8_codebooks=cfg.use_fp8_codebooks)
        k_q4_cache = unpack_4bit_tree_k(
            cells["k_msb_p"], cells["k_lsb_p"], cells["k_rms"], use_fp8_codebooks=cfg.use_fp8_codebooks
        )
        v_full_cache = cells["v_mean"].float().unsqueeze(-2) + unpack_lm4_v(
            cells["v_q4_p"], cells["v_scale"], use_fp8_codebooks=cfg.use_fp8_codebooks
        )

    out_chunks = []
    global_q_offset = T_k - T_q

    for q_start in range(0, T_q, cfg.q_tile_size):
        q_end = min(T_q, q_start + cfg.q_tile_size)
        Tq_c = q_end - q_start
        cur_first_q = global_q_offset + q_start
        cur_last_q = global_q_offset + q_end - 1

        usable_sb = max(0, (cur_first_q - cfg.local_exact_tokens - cfg.sink_tokens) // cfg.super_block)
        C = usable_sb * cells_per_sb
        far_end = cfg.sink_tokens + usable_sb * cfg.super_block

        q_pos = torch.arange(cur_first_q, cur_last_q + 1, device=query.device)

        if C == 0 or cells is None:
            if k_ex_direct is not None:
                k_ex, v_ex = k_ex_direct, v_ex_direct
                ex_pos = torch.arange(0, cur_last_q + 1, device=query.device)
            else:
                # Bitwise-causal ungauged exact attention on C==0 tiles (0.0 dependence on sb0 tokens 4..515)
                q_raw_g = (query[:, :, q_start:q_end, :].float() * scale).reshape(B, H_kv, groups * Tq_c, D)
                k_raw_ex = key[:, :, : cur_last_q + 1, :].float()
                v_raw_ex = value[:, :, : cur_last_q + 1, :].float()
                ex_pos = torch.arange(0, cur_last_q + 1, device=query.device)
                causal_ex = (ex_pos[None, :] <= q_pos[:, None]).repeat(groups, 1)
                s_ex = torch.matmul(q_raw_g, k_raw_ex.transpose(-1, -2)).masked_fill(~causal_ex[None, None], float("-inf"))
                m_run = s_ex.amax(dim=-1, keepdim=True)
                w_ex = torch.exp(s_ex - m_run)
                out_raw = (torch.matmul(w_ex, v_raw_ex) / (w_ex.sum(dim=-1, keepdim=True) + 1e-12)).reshape(
                    B, H_kv, groups, Tq_c, D_v
                ).reshape(B, H_q, Tq_c, D_v)
                out_chunks.append(out_raw)
                continue
        else:
            if k_ex_direct is not None:
                k_ex, v_ex = k_ex_direct, v_ex_direct
            else:
                k_ex = torch.cat([k_h[:, :, : cfg.sink_tokens, :], k_h[:, :, far_end : cur_last_q + 1, :]], dim=2)
                v_ex = torch.cat([v_h[:, :, : cfg.sink_tokens, :], v_h[:, :, far_end : cur_last_q + 1, :]], dim=2)
            ex_pos = torch.cat([
                torch.arange(0, cfg.sink_tokens, device=query.device),
                torch.arange(far_end, cur_last_q + 1, device=query.device),
            ])

        q_g = q_h[:, :, q_start:q_end, :].reshape(B, H_kv, groups * Tq_c, D)

        causal_ex = (ex_pos[None, :] <= q_pos[:, None]).repeat(groups, 1)
        s_ex = torch.matmul(q_g, k_ex.transpose(-1, -2)).masked_fill(~causal_ex[None, None], float("-inf"))
        m_run = s_ex.amax(dim=-1, keepdim=True)
        w_ex = torch.exp(s_ex - m_run)
        l_run = w_ex.sum(dim=-1, keepdim=True)
        acc_run = torch.matmul(w_ex, v_ex)

        if C > 0 and cells is not None:
            c_B = cells["c_B"][:, :, :C].float()
            v_mean = cells["v_mean"][:, :, :C].float()
            k_q2 = (
                k_q2_cache[:, :, :C]
                if k_q2_cache is not None
                else unpack_2bit_k(
                    cells["k_msb_p"][:, :, :C], cells["k_rms"][:, :, :C], use_fp8_codebooks=cfg.use_fp8_codebooks
                )
            )
            k_err = cells["k_err"][:, :, :C].float()

            s_cent = torch.matmul(q_g, c_B.transpose(-1, -2))
            q_norm = q_g.norm(dim=-1, keepdim=True)

            s_t1 = torch.empty((B, H_kv, groups * Tq_c, C, N), device=query.device, dtype=torch.float32)
            U_q2 = torch.empty((B, H_kv, groups * Tq_c, C), device=query.device, dtype=torch.float32)
            cell_lse = torch.empty((B, H_kv, groups * Tq_c, C), device=query.device, dtype=torch.float32)
            disp2 = torch.empty((B, H_kv, groups * Tq_c, C), device=query.device, dtype=torch.float32)
            for cs in range(0, C, 64):
                ce = min(C, cs + 64)
                s_q2_c = s_cent[..., cs:ce].unsqueeze(-1) + torch.einsum("bhmd,bhcnd->bhmcn", q_g, k_q2[:, :, cs:ce])
                sig_c = q_norm.unsqueeze(-1) * k_err[:, :, cs:ce].unsqueeze(2)
                s_t1_c = s_q2_c + (0.5 * sig_c.pow(2)).clamp(max=1.0)
                s_t1[..., cs:ce, :] = s_t1_c
                U_q2[..., cs:ce] = (s_q2_c + cfg.ev_z * sig_c).amax(dim=-1)
                lse_c = torch.logsumexp(s_t1_c, dim=-1)
                cell_lse[..., cs:ce] = lse_c
                if cfg.use_gamma_mono:
                    p_in_c = torch.exp((s_t1_c - lse_c.unsqueeze(-1)).clamp(min=-80.0))
                    disp2[..., cs:ce] = (N * (p_in_c - (1.0 / N)).pow(2).sum(dim=-1)).clamp(min=0.0).to(torch.float16).float()

            m_est = torch.maximum(m_run, cell_lse.amax(dim=-1, keepdim=True))
            l_est = l_run * torch.exp(m_run - m_est) + torch.exp((cell_lse - m_est).clamp(min=-80.0)).sum(dim=-1, keepdim=True)
            p_cell = torch.exp((cell_lse - m_est).clamp(min=-80.0)) / (l_est + 1e-12)

            # Overflow-safe self-normalized single-needle posterior mass bound p_tight in (0, 1]
            a_l = cell_lse - m_est
            b_u = U_q2 - m_est
            m_loc = torch.clamp(b_u, min=0.0)
            p_tight = (torch.exp((a_l - m_loc).clamp(min=-80.0)) + torch.exp((b_u - m_loc).clamp(min=-80.0))) / (
                l_est * torch.exp((-m_loc).clamp(min=-80.0)) + torch.exp((b_u - m_loc).clamp(min=-80.0)) + 1e-12
            )
            p_upper_legacy = N * torch.exp((U_q2 - m_est).clamp(max=35.0, min=-80.0)) / (l_est + 1e-12)

            nu_max = cells["nu_max"][:, :, :C].float().unsqueeze(2)
            nu1 = cells["nu1"][:, :, :C].float().unsqueeze(2)
            sig1 = q_norm * cells["rho1"][:, :, :C].float().unsqueeze(2)
            gamma_b = (disp2 + sig1.pow(2)).sqrt().clamp(max=1.0) if cfg.use_gamma_mono else torch.ones_like(p_cell)

            prn_cell_thr = cfg.prune_cell_thr(C)
            prn_up_thr = cfg.prune_upper_thr()

            if cfg.use_gqa_l2 and omega_rms is not None:
                pc5 = p_cell.view(B, H_kv, groups, Tq_c, C)
                pt5 = p_tight.view(B, H_kv, groups, Tq_c, C)
                pu5 = p_upper_legacy.view(B, H_kv, groups, Tq_c, C)
                s15 = sig1.view(B, H_kv, groups, Tq_c, C)
                g5 = gamma_b.view(B, H_kv, groups, Tq_c, C)
                nm5 = cells["nu_max"][:, :, :C].float().view(B, H_kv, 1, 1, C)
                n15 = cells["nu1"][:, :, :C].float().view(B, H_kv, 1, 1, C)
                om5 = omega_rms.view(1, H_kv, groups, 1, 1)

                wp = om5 * pc5
                wpg = wp * g5
                pc_gqa = wp.pow(2).mean(dim=2, keepdim=True).sqrt()
                pcg_gqa = wpg.pow(2).mean(dim=2, keepdim=True).sqrt()
                pu_max_prn = (om5 * (pt5 if cfg.use_ptight_prune else pu5)).amax(dim=2, keepdim=True)

                if cfg.eps == 0.0:
                    prn5 = torch.zeros_like(pc_gqa, dtype=torch.bool)
                    rem5 = ~prn5
                    t25 = rem5
                    mo5 = torch.zeros_like(prn5)
                else:
                    prn5 = ((pc_gqa * nm5) <= prn_cell_thr) & ((pu_max_prn * nm5) <= prn_up_thr)
                    rem5 = ~prn5
                    if cfg.use_v3_tier2:
                        t2_score = (om5 * pt5 * s15 * (n15 + 2.0 * (1.0 - pc5) * nm5)).amax(dim=2, keepdim=True) * cfg.kappa_t2
                        t25 = rem5 & (t2_score > cfg.eps)
                    else:
                        su_max = (om5 * pu5 * s15).amax(dim=2, keepdim=True)
                        t25 = rem5 & ((su_max * n15) > cfg.eps)
                    if cfg.use_mono:
                        if cfg.use_hybrid_mono:
                            p_tilde_gqa = wp.mean(dim=2, keepdim=True)
                            eps_mo = cfg.eps * cfg.mono_eps_mult
                            mono_rhs = eps_mo * (cfg.mono_alpha * p_tilde_gqa + (1.0 - cfg.mono_alpha) / max(1, C))
                            mo5 = rem5 & (~t25) & ((pcg_gqa * n15) <= mono_rhs)
                        else:
                            ca5 = rem5.float().sum(dim=-1, keepdim=True).clamp(min=1.0)
                            mo5 = rem5 & (~t25) & ((pcg_gqa * n15) <= (cfg.eps / ca5))
                    else:
                        mo5 = torch.zeros_like(prn5)
                t15 = rem5 & (~mo5) & (~t25)

                prune_mask = prn5.expand(B, H_kv, groups, Tq_c, C).reshape(B, H_kv, groups * Tq_c, C)
                mono_mask = mo5.expand(B, H_kv, groups, Tq_c, C).reshape(B, H_kv, groups * Tq_c, C)
                t1_mask = t15.expand(B, H_kv, groups, Tq_c, C).reshape(B, H_kv, groups * Tq_c, C)
                t2_mask = t25.expand(B, H_kv, groups, Tq_c, C).reshape(B, H_kv, groups * Tq_c, C)
                rem_mask = ~prune_mask
            else:
                p_prn_u = p_tight if cfg.use_ptight_prune else p_upper_legacy
                if cfg.eps == 0.0:
                    prune_mask = torch.zeros_like(p_cell, dtype=torch.bool)
                    rem_mask = ~prune_mask
                    t2_mask = rem_mask
                    mono_mask = torch.zeros_like(prune_mask)
                else:
                    prune_mask = ((p_cell * nu_max) <= prn_cell_thr) & ((p_prn_u * nu_max) <= prn_up_thr)
                    rem_mask = ~prune_mask
                    if cfg.use_v3_tier2:
                        need_t2 = rem_mask & ((p_tight * sig1 * (nu1 + 2.0 * (1.0 - p_cell) * nu_max) * cfg.kappa_t2) > cfg.eps)
                    else:
                        need_t2 = rem_mask & ((p_upper_legacy * sig1 * nu1) > cfg.eps)
                    if cfg.use_mono:
                        if cfg.use_hybrid_mono:
                            eps_mo = cfg.eps * cfg.mono_eps_mult
                            mono_rhs = eps_mo * (cfg.mono_alpha * p_cell + (1.0 - cfg.mono_alpha) / max(1, C))
                            mono_mask = rem_mask & (~need_t2) & ((p_cell * gamma_b * nu1) <= mono_rhs)
                        else:
                            c_act = rem_mask.float().sum(dim=-1, keepdim=True).clamp(min=1.0)
                            mono_mask = rem_mask & (~need_t2) & ((p_cell * gamma_b * nu1) <= (cfg.eps / c_act))
                    else:
                        mono_mask = torch.zeros_like(prune_mask)
                    t2_mask = need_t2
                t1_mask = rem_mask & (~mono_mask) & (~t2_mask)

            n_tot = rem_mask.numel()
            n_prn = prune_mask.sum().item()
            n_mono = mono_mask.sum().item()
            n_t1 = t1_mask.sum().item()
            n_t2 = t2_mask.sum().item()
            cfg.total_pairs += n_tot
            cfg.pruned += n_prn
            cfg.mono_tail += n_mono
            cfg.tier1_tail += n_t1
            cfg.tier2_active += n_t2
            cfg.hbm_bytes_exact += n_tot * exact_bytes_cell
            cfg.hbm_bytes_read += (
                n_tot * screen_bytes_cell
                + n_mono * mono_extra_bytes
                + n_t1 * t1_extra_bytes
                + n_t2 * t2_extra_bytes
            )

            prn_or_mono = prune_mask | mono_mask
            if prn_or_mono.any():
                pm_max = torch.where(prn_or_mono, cell_lse, m_run).amax(dim=-1, keepdim=True)
                m_new = torch.maximum(m_run, pm_max)
                fix = torch.exp(m_run - m_new)
                l_run = l_run * fix
                acc_run = acc_run * fix
                m_run = m_new
                w_pm = torch.where(prn_or_mono, torch.exp((cell_lse - m_run).clamp(min=-80.0)), torch.zeros_like(cell_lse))
                l_run = l_run + w_pm.sum(dim=-1, keepdim=True)
                if mono_mask.any():
                    w_mono = torch.where(mono_mask, w_pm, torch.zeros_like(w_pm))
                    acc_run = acc_run + torch.matmul(w_mono, v_mean)

            m_run, l_run, acc_run = _eval_sparse_active_ref(
                t1_mask, t2_mask, q_g, s_cent, s_t1, cells, C, m_run, l_run, acc_run,
                use_fp8_codebooks=cfg.use_fp8_codebooks, k4_all=k_q4_cache, v_all=v_full_cache,
            )

        out_h = (acc_run / (l_run + 1e-12)).reshape(B, H_kv, groups, Tq_c, D_v).reshape(B, H_q, Tq_c, D_v)
        out_chunks.append(_rot_inv(out_h, use_stride))

    return torch.cat(out_chunks, dim=2).transpose(1, 2).contiguous().to(orig_dtype), None


ALL_ATTENTION_FUNCTIONS.register("isometric_cascade", isometric_cascade_forward)
if HAS_MASK_REGISTRY and _SDPA_MASK_FN is not None:
    ALL_MASK_ATTENTION_FUNCTIONS.register("isometric_cascade", _SDPA_MASK_FN)
