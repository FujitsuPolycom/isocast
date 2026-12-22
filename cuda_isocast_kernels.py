"""
Native SM120 CUDA C++ / PTX Engine for IsoCast v3 (Martingale Posterior Attention).
Compiles csrc/isocast_v3_sm120.cu via NVRTC 13.2 + ptxas-blackwell (sm_120, -O3 -v)
and dispatches through csrc/isocast_launcher.cpp (CUDA Driver API cuLaunchKernel,
100% torch.cuda.CUDAGraph capturable, zero host/device syncs).
"""

import ctypes
import glob
import hashlib
import os
import shutil
import subprocess
import tempfile
from typing import Optional, Tuple

import torch
import torch.utils.cpp_extension as cpp_ext

_REPO_DIR = os.path.dirname(os.path.abspath(__file__))
_CU_PATH = os.path.join(_REPO_DIR, "csrc", "isocast_v3_sm120.cu")
_CPP_PATH = os.path.join(_REPO_DIR, "csrc", "isocast_launcher.cpp")
_CACHE_DIR = os.environ.get("ISOCAST_CUDA_CACHE_DIR", os.path.join(tempfile.gettempdir(), "isocast_sm120_cache"))


def _discover_toolchain():
    nvrtc = os.environ.get("ISOCAST_NVRTC_PATH", "")
    cuda_inc = os.environ.get("ISOCAST_CUDA_INCLUDE", "")
    ptxas = os.environ.get("ISOCAST_PTXAS_PATH", "")

    # 1. Discover NVRTC & CUDA headers from installed Python CUDA wheel packages
    for mod_name in ("nvidia.cu13", "nvidia.cuda_nvrtc", "nvidia.cuda_runtime"):
        try:
            mod = __import__(mod_name, fromlist=["__path__"])
            roots = []
            if getattr(mod, "__file__", None):
                roots.append(os.path.dirname(mod.__file__))
            if getattr(mod, "__path__", None):
                roots.extend(list(mod.__path__))
            for root in roots:
                if not nvrtc:
                    for pat in ("lib/libnvrtc.so.13", "lib/libnvrtc.so.12", "lib/libnvrtc.so"):
                        cand = os.path.join(root, pat)
                        if os.path.exists(cand):
                            nvrtc = cand
                            break
                if not cuda_inc:
                    cand_inc = os.path.join(root, "include")
                    if os.path.isdir(cand_inc) and os.path.exists(os.path.join(cand_inc, "cuda_fp16.h")):
                        cuda_inc = cand_inc
        except Exception:
            pass

    # 2. Discover ptxas-blackwell from Triton (preferred for SM120)
    if not ptxas:
        try:
            import triton as _triton

            bin_dir = os.path.join(os.path.dirname(_triton.__file__), "backends", "nvidia", "bin")
            for name in ("ptxas-blackwell", "ptxas"):
                cand_ptxas = os.path.join(bin_dir, name)
                if os.path.exists(cand_ptxas):
                    ptxas = cand_ptxas
                    break
        except Exception:
            pass

    # 3. Fall back to system CUDA_HOME / CUDA_PATH / /usr/local/cuda and PATH
    cuda_roots = [p for p in (os.environ.get("CUDA_HOME"), os.environ.get("CUDA_PATH"), "/usr/local/cuda") if p]
    for root in cuda_roots:
        if not nvrtc:
            for cand in sorted(glob.glob(os.path.join(root, "lib64", "libnvrtc.so*")), reverse=True):
                if os.path.exists(cand):
                    nvrtc = cand
                    break
        if not cuda_inc and os.path.isdir(os.path.join(root, "include")):
            cuda_inc = os.path.join(root, "include")
        if not ptxas:
            for name in ("ptxas-blackwell", "ptxas"):
                cand = os.path.join(root, "bin", name)
                if os.path.exists(cand):
                    ptxas = cand
                    break

    if not ptxas:
        ptxas = shutil.which("ptxas-blackwell") or shutil.which("ptxas") or "ptxas"

    return nvrtc, cuda_inc, ptxas


_NVRTC_LIB, _CUDA_INC, _PTXAS_BIN = _discover_toolchain()

_LAUNCHER_MOD = None
_LOADED_DEVS = set()
_LAST_PTXAS_LOG = ""
_WORKSPACES = {}
_LAST_TIER_TENSOR = None
_LAST_TOTAL_CELLS = 0
_LAST_TOTAL_CELLS_TENSOR = None


def _compile_cubin(force: bool = False) -> Tuple[bytes, str]:
    global _LAST_PTXAS_LOG
    os.makedirs(_CACHE_DIR, exist_ok=True)
    with open(_CU_PATH, "rb") as f:
        src_bytes = f.read()
    h = hashlib.sha256(src_bytes).hexdigest()[:16]
    cubin_path = os.path.join(_CACHE_DIR, f"isocast_v3_sm120_{h}.cubin")
    log_path = os.path.join(_CACHE_DIR, f"isocast_v3_sm120_{h}.ptxas.log")
    if not force and os.path.exists(cubin_path) and os.path.exists(log_path):
        with open(cubin_path, "rb") as f:
            cubin = f.read()
        with open(log_path, "r") as f:
            _LAST_PTXAS_LOG = f.read()
        return cubin, _LAST_PTXAS_LOG

    nvrtc = ctypes.CDLL(_NVRTC_LIB)
    prog = ctypes.c_void_p()
    err = nvrtc.nvrtcCreateProgram(
        ctypes.byref(prog), src_bytes, b"isocast_v3_sm120.cu", 0, None, None
    )
    if err != 0:
        raise RuntimeError(f"nvrtcCreateProgram failed: {err}")

    opts = [
        b"--gpu-architecture=compute_120",
        b"--std=c++17",
        f"-I{_CUDA_INC}".encode(),
        b"-default-device",
    ]
    c_opts = (ctypes.c_char_p * len(opts))(*opts)
    err = nvrtc.nvrtcCompileProgram(prog, len(opts), c_opts)
    log_sz = ctypes.c_size_t()
    nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_sz))
    log_buf = ctypes.create_string_buffer(log_sz.value)
    if log_sz.value > 1:
        nvrtc.nvrtcGetProgramLog(prog, log_buf)
    if err != 0:
        nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
        raise RuntimeError(f"NVRTC compile failed ({err}):\n{log_buf.value.decode('utf-8', errors='replace')}")

    ptx_sz = ctypes.c_size_t()
    nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(ptx_sz))
    ptx_buf = ctypes.create_string_buffer(ptx_sz.value)
    nvrtc.nvrtcGetPTX(prog, ptx_buf)
    nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))

    ptx_path = os.path.join(_CACHE_DIR, f"isocast_v3_sm120_{h}.ptx")
    with open(ptx_path, "wb") as f:
        f.write(ptx_buf.raw[: ptx_sz.value - 1])

    res = subprocess.run(
        [_PTXAS_BIN, "-arch=sm_120", "-O3", "-v", ptx_path, "-o", cubin_path],
        capture_output=True, text=True, check=True,
    )
    ptxas_log = (res.stdout + "\n" + res.stderr).strip()
    _LAST_PTXAS_LOG = ptxas_log
    with open(log_path, "w") as f:
        f.write(ptxas_log)
    with open(cubin_path, "rb") as f:
        cubin = f.read()
    return cubin, ptxas_log


def get_ptxas_log() -> str:
    return _LAST_PTXAS_LOG


def _ensure_loaded(device: torch.device):
    global _LAUNCHER_MOD
    if _LAUNCHER_MOD is None:
        os.makedirs(_CACHE_DIR, exist_ok=True)
        os.environ["CCACHE_DISABLE"] = "1"
        _LAUNCHER_MOD = cpp_ext.load(
            name="isocast_v3_launcher_ext",
            sources=[_CPP_PATH],
            extra_cflags=["-O3"],
            extra_ldflags=["-ldl"],
            build_directory=_CACHE_DIR,
            verbose=False,
        )
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    if dev_idx not in _LOADED_DEVS:
        with torch.cuda.device(dev_idx):
            torch.cuda.init()
            _ = torch.empty((1,), device=device)
            cubin, _ = _compile_cubin()
            _LAUNCHER_MOD.load_cubin(cubin, dev_idx)
        _LOADED_DEVS.add(dev_idx)
    return _LAUNCHER_MOD


_DEV_NUM_SMS = {}
_PACK_WORKSPACES = {}


def _get_pack_workspace(device: torch.device, B: int, H_kv: int, num_sb: int) -> dict:
    """High-water-mark per-(device, stream) scratchpads for bisect_and_pack_v3_cuda.
    Never caches allocations created during CUDA graph capture to prevent UAF on graph destroy."""
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    stream_ptr = int(torch.cuda.current_stream(device).cuda_stream)
    need_sb = int(B) * int(H_kv) * int(num_sb)
    need_c = need_sb * 16
    need_bh = int(B) * int(H_kv)
    key = (dev_idx, stream_ptr)
    ws = _PACK_WORKSPACES.get(key)
    if ws is None or ws["cap_sb"] < need_sb or ws["cap_bh"] < need_bh:
        cap_sb = max(need_sb, ws["cap_sb"] if ws is not None else 0)
        cap_c = cap_sb * 16
        cap_bh = max(need_bh, ws["cap_bh"] if ws is not None else 0)
        fresh = {
            "cap_sb": cap_sb,
            "cap_bh": cap_bh,
            "perm_raw": torch.empty((cap_sb * 512,), device=device, dtype=torch.uint16),
            "stats_raw": torch.empty((cap_c * 3,), device=device, dtype=torch.float32),
            "vtot_raw": torch.empty((cap_c,), device=device, dtype=torch.float32),
            "zero_bh": torch.zeros((cap_bh,), device=device, dtype=torch.float32),
        }
        if not torch.cuda.is_current_stream_capturing():
            _PACK_WORKSPACES[key] = fresh
        ws = fresh
    return {
        "perm_buf": ws["perm_raw"][: need_sb * 512].view(B, H_kv, num_sb, 512),
        "raw_stats": ws["stats_raw"][: need_c * 3].view(B, H_kv, num_sb * 16, 3),
        "v_tot2": ws["vtot_raw"][:need_c].view(B, H_kv, num_sb * 16),
        "zero_bh": ws["zero_bh"][:need_bh],
    }


def _get_num_sms(device: torch.device) -> int:
    """Cached multi_processor_count for GPU-agnostic SM wave sizing."""
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    n = _DEV_NUM_SMS.get(dev_idx)
    if n is None:
        n = int(torch.cuda.get_device_properties(dev_idx).multi_processor_count)
        _DEV_NUM_SMS[dev_idx] = n
    return n


def _select_splits(BH: int, C: int, T_ex: int, D: int = 128, num_sms: int = 188) -> Tuple[int, int, int, int]:
    """
    Returns (M1, M_far, ex_start_split, K_loc):
      - When BH * (M_far + K_loc_dec) fits inside 1 SM wave, decouples exact-local onto
        dedicated splits [M_far .. M_far + K_loc - 1] with 8 tokens/CTA (2 tok/warp) so
        exact-local overlaps 100% with far Pass-1 (zero straggler at 8K-32K B=1).
      - Otherwise overlaps exact-local onto tail splits [M_far - K_loc .. M_far - 1].
    """
    ctas_per_sm = 4 if D == 256 else 5
    wave_ctas = num_sms * ctas_per_sm
    max_far = max(1, (C + 3) // 4)
    min_far = 1 if BH >= num_sms else (4 if BH >= (num_sms * 2) // 3 else 8)
    m_far = min(max_far, max(min_far, wave_ctas // max(1, BH)))
    m_far = min(m_far, num_sms)

    if T_ex > 0:
        k_loc_want = min(64, max(1, (T_ex + 7) // 8))
        budget_k = min(384 - m_far, (wave_ctas // max(1, BH)) - m_far)
        if budget_k >= 1:
            k_loc_dec = min(k_loc_want, budget_k)
            return m_far + k_loc_dec, m_far, m_far, k_loc_dec
        k_loc_fb = max(1, (T_ex + 7) // 8) if BH <= 16 else max(1, (T_ex + 15) // 16)
        k_loc = min(max(m_far, min(64, wave_ctas // max(1, BH))), k_loc_fb)
        m1 = max(m_far, k_loc)
        return m1, m_far, m1 - k_loc, k_loc
    return m_far, m_far, m_far, 0


def _get_workspace(device: torch.device, BH: int, G: int, D: int, C: int, M_splits: int, K_loc: int) -> dict:
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    # Power-of-2 BH bucketing: bounds workspace count on arbitrary chunked-prefill tail tiles.
    # For CUDAGraph capture, pre-warm the target bucket with the maximum (C, M_splits, K_loc)
    # beforehand and avoid concurrent streams sharing the same (dev_idx, BH_cap, G, D) bucket.
    BH_cap = 1 << (max(1, int(BH)) - 1).bit_length()
    key = (dev_idx, BH_cap, G, D)
    ws = _WORKSPACES.get(key)
    need_alloc = (
        ws is None
        or ws["C_cap"] < C
        or ws["M_cap"] < M_splits
        or ws["K_cap"] < K_loc
    )
    if need_alloc:
        C_cap = max(C, (ws["C_cap"] if ws else 0), 512)
        M_cap = max(M_splits, (ws["M_cap"] if ws else 0), 256)
        K_cap = max(K_loc, (ws["K_cap"] if ws else 0), 64)
        ws = {
            "BH_cap": BH_cap,
            "C_cap": C_cap,
            "M_cap": M_cap,
            "K_cap": K_cap,
            "q_g": torch.empty((BH_cap, 8, D), device=device, dtype=torch.float16),
            "q_norm": torch.empty((BH_cap, 8), device=device, dtype=torch.float32),
            "m_chunk": torch.empty((BH_cap, G, M_cap), device=device, dtype=torch.float32),
            "l_chunk": torch.empty((BH_cap, G, M_cap), device=device, dtype=torch.float32),
            "u_chunk": torch.empty((BH_cap, G, M_cap), device=device, dtype=torch.float32),
            "m_ex": torch.empty((BH_cap, K_cap, G), device=device, dtype=torch.float32),
            "l_ex": torch.empty((BH_cap, K_cap, G), device=device, dtype=torch.float32),
            "o_ex": torch.empty((BH_cap, K_cap, G, D), device=device, dtype=torch.float32),
            "meta": torch.empty((BH_cap, C_cap, G, 4), device=device, dtype=torch.float32),
            "q_u8": torch.empty((BH_cap, C_cap, G, 32), device=device, dtype=torch.uint8),
            "head_stats": torch.empty((BH_cap, 8, 4), device=device, dtype=torch.float32),
            "head_om": torch.empty((BH_cap, 8), device=device, dtype=torch.float32),
            "l_acc": torch.empty((BH_cap, 16, G), device=device, dtype=torch.float32),
            "o_acc": torch.empty((BH_cap, 16, G, D), device=device, dtype=torch.float32),
            "tier_cnt": torch.zeros((4,), device=device, dtype=torch.int64),
        }
        _WORKSPACES[key] = ws
    return ws


@torch.no_grad()
def compute_sb0_gauge_v3_cuda(
    k_sb0: torch.Tensor,
    signs: torch.Tensor,
    q_sb0: Optional[torch.Tensor] = None,
    d_rot: Optional[int] = None,
    stride_m: int = 1,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused 1-kernel SM120 SB0 dual gauge: returns (lam_d, s_q, s_k) all [B, H_kv, D] fp32."""
    B, H_kv, SB, D = k_sb0.shape
    vec_align = 2 * (D // 32)
    assert D in (64, 128, 256) and SB > 0 and H_kv > 0 and B > 0
    assert k_sb0.dtype == torch.bfloat16 and k_sb0.is_cuda and k_sb0.data_ptr() % vec_align == 0
    assert k_sb0.stride(3) == 1 and k_sb0.stride(2) % D == 0 and k_sb0.stride(1) % D == 0 and (B == 1 or k_sb0.stride(0) % D == 0)
    assert stride_m in (1, D // 64), f"stride_m must be 1 or D//64 ({D // 64}), got {stride_m}"
    dr = D if d_rot is None else int(d_rot)
    assert 0 <= dr <= D and dr % 2 == 0, f"Invalid d_rot={dr} for D={D}"
    device = k_sb0.device
    assert signs.device == device and signs.dtype == torch.float32 and signs.is_contiguous() and signs.shape == (D,) and signs.data_ptr() % 8 == 0
    mod = _ensure_loaded(device)
    G = 1
    q_b_str = q_h_str = q_t_str = 0
    if q_sb0 is not None:
        assert q_sb0.ndim == 4 and q_sb0.dtype == torch.bfloat16 and q_sb0.device == device and q_sb0.data_ptr() % vec_align == 0
        assert q_sb0.shape[0] == B and q_sb0.shape[2] == SB and q_sb0.shape[3] == D
        assert q_sb0.shape[1] >= H_kv and q_sb0.shape[1] % H_kv == 0
        assert q_sb0.stride(3) == 1 and q_sb0.stride(2) % D == 0 and q_sb0.stride(1) % D == 0 and (B == 1 or q_sb0.stride(0) % D == 0)
        G = int(q_sb0.shape[1] // H_kv)
        q_b_str = int(q_sb0.stride(0) // D) if B > 1 else 0
        q_h_str = int(q_sb0.stride(1) // D)
        q_t_str = int(q_sb0.stride(2) // D)
    k_b_str = int(k_sb0.stride(0) // D) if B > 1 else 0
    k_h_str = int(k_sb0.stride(1) // D)
    k_t_str = int(k_sb0.stride(2) // D)
    lam_out = torch.empty((B, H_kv, D), device=device, dtype=torch.float32)
    sq_out = torch.empty((B, H_kv, D), device=device, dtype=torch.float32)
    sk_out = torch.empty((B, H_kv, D), device=device, dtype=torch.float32)
    with torch.cuda.device(device):
        mod.launch_compute_sb0_gauge_v3(
            k_sb0, q_sb0, signs, lam_out, sq_out, sk_out,
            B, H_kv, G, SB, D, dr, int(stride_m),
            k_b_str, k_h_str, k_t_str, q_b_str, q_h_str, q_t_str,
            int(torch.cuda.current_stream(device).cuda_stream),
        )
    return lam_out, sq_out, sk_out


def _tensor_byte_span(t: torch.Tensor, B: int, H_kv: int, T_ex: int, D: int, tok_off: int = 0) -> Tuple[int, int]:
    """Conservative [lo, hi) byte span touched across (b, h, tok_off .. tok_off+T_ex-1, 0..D-1)."""
    esz = t.element_size()
    base = t.data_ptr() + tok_off * t.stride(2) * esz
    max_off = (
        (B - 1) * t.stride(0)
        + (H_kv - 1) * t.stride(1)
        + (T_ex - 1) * t.stride(2)
        + (D - 1) * t.stride(3)
    ) * esz
    return (base, base + max_off + esz)


def _assert_disjoint_slices(
    a: torch.Tensor, a_off: int, b: torch.Tensor, b_off: int,
    B: int, H_kv: int, T_ex: int, D: int, label: str,
) -> None:
    """Verify no byte overlap (exact per-(b, h) token range check when sharing storage)."""
    if a.untyped_storage().data_ptr() != b.untyped_storage().data_ptr():
        return
    a_lo, a_hi = _tensor_byte_span(a, B, H_kv, T_ex, D, a_off)
    b_lo, b_hi = _tensor_byte_span(b, B, H_kv, T_ex, D, b_off)
    if a_hi <= b_lo or b_hi <= a_lo:
        return
    # Narrow per-(b, h) check (allows disjoint in-place token shifts across B > 1!)
    esz = a.element_size()
    for bi in range(B):
        for hi in range(H_kv):
            p_a = a.data_ptr() + (bi * a.stride(0) + hi * a.stride(1) + a_off * a.stride(2)) * esz
            e_a = p_a + ((T_ex - 1) * a.stride(2) + D) * esz
            p_b = b.data_ptr() + (bi * b.stride(0) + hi * b.stride(1) + b_off * b.stride(2)) * esz
            e_b = p_b + ((T_ex - 1) * b.stride(2) + D) * esz
            if not (e_a <= p_b or e_b <= p_a):
                raise AssertionError(
                    f"transform_exact_v3_cuda: overlapping memory between {label} at (b={bi}, h={hi}): "
                    f"[{p_a:#x}, {e_a:#x}) vs [{p_b:#x}, {e_b:#x})"
                )


@torch.no_grad()
def transform_exact_v3_cuda(
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    signs: torch.Tensor,
    signs_k: Optional[torch.Tensor],
    k_out: torch.Tensor,
    v_out: torch.Tensor,
    out_tok_off: int = 0,
    stride_m: int = 1,
    k_raw_out: Optional[torch.Tensor] = None,
    v_raw_out: Optional[torch.Tensor] = None,
    raw_tok_off: int = 0,
) -> None:
    """Fused 1-kernel SM120 exact sink/tail FWHT transform directly into k_out/v_out[..., out_tok_off:out_tok_off+T_ex, :],
    optionally also copying raw k_in/v_in into k_raw_out/v_raw_out[..., raw_tok_off:raw_tok_off+T_ex, :] in the same kernel."""
    B, H_kv, T_ex, D = k_in.shape
    if T_ex <= 0:
        return
    device = k_in.device
    assert B > 0 and H_kv > 0 and k_in.ndim == 4 and k_out.ndim == 4
    assert k_in.is_cuda and v_in.device == device and k_out.device == device and v_out.device == device
    assert D in (64, 128, 256) and stride_m in (1, D // 64)
    assert v_in.shape == k_in.shape and k_out.shape[:2] == (B, H_kv) and k_out.shape[3] == D and v_out.shape == k_out.shape
    assert k_in.dtype == torch.bfloat16 and v_in.dtype == torch.bfloat16
    assert k_out.dtype == torch.bfloat16 and v_out.dtype == torch.bfloat16
    assert k_in.data_ptr() % 4 == 0 and v_in.data_ptr() % 4 == 0 and k_out.data_ptr() % 4 == 0 and v_out.data_ptr() % 4 == 0
    assert signs.device == device and signs.dtype == torch.float32 and signs.is_contiguous() and signs.shape == (D,) and signs.data_ptr() % 8 == 0
    if signs_k is not None:
        assert signs_k.device == device and signs_k.dtype == torch.float32 and signs_k.is_contiguous() and signs_k.shape == (B, H_kv, D) and signs_k.data_ptr() % 8 == 0
    assert k_in.stride(3) == 1 and v_in.stride(3) == 1 and k_out.stride(3) == 1 and v_out.stride(3) == 1
    assert k_in.stride(2) % D == 0 and k_in.stride(1) % D == 0 and (B == 1 or k_in.stride(0) % D == 0)
    assert v_in.stride(2) % D == 0 and v_in.stride(1) % D == 0 and (B == 1 or v_in.stride(0) % D == 0)
    assert k_out.stride(2) == D and v_out.stride(2) == D and k_out.stride(1) == v_out.stride(1) and k_out.stride(1) % D == 0
    if B > 1:
        assert k_out.stride(0) == H_kv * k_out.stride(1) and v_out.stride(0) == H_kv * v_out.stride(1)
    out_tok_stride = int(k_out.stride(1) // D)
    assert k_out.shape[2] <= out_tok_stride and out_tok_off >= 0 and out_tok_off + T_ex <= k_out.shape[2]

    assert (k_raw_out is None) == (v_raw_out is None), "k_raw_out and v_raw_out must be both provided or both None"
    raw_tok_stride = 0
    if k_raw_out is not None:
        assert k_raw_out.device == device and v_raw_out.device == device
        assert k_raw_out.ndim == 4 and v_raw_out.shape == k_raw_out.shape
        assert k_raw_out.shape[:2] == (B, H_kv) and k_raw_out.shape[3] == D
        assert k_raw_out.dtype == torch.bfloat16 and v_raw_out.dtype == torch.bfloat16
        assert k_raw_out.data_ptr() % 4 == 0 and v_raw_out.data_ptr() % 4 == 0
        assert k_raw_out.stride(3) == 1 and v_raw_out.stride(3) == 1
        assert k_raw_out.stride(2) == D and v_raw_out.stride(2) == D and k_raw_out.stride(1) == v_raw_out.stride(1) and k_raw_out.stride(1) % D == 0
        if B > 1:
            assert k_raw_out.stride(0) == H_kv * k_raw_out.stride(1) and v_raw_out.stride(0) == H_kv * v_raw_out.stride(1)
        raw_tok_stride = int(k_raw_out.stride(1) // D)
        assert k_raw_out.shape[2] <= raw_tok_stride and raw_tok_off >= 0 and raw_tok_off + T_ex <= k_raw_out.shape[2]
        _assert_disjoint_slices(k_in, 0, k_raw_out, raw_tok_off, B, H_kv, T_ex, D, "k_in/k_raw_out")
        _assert_disjoint_slices(v_in, 0, v_raw_out, raw_tok_off, B, H_kv, T_ex, D, "v_in/v_raw_out")
        _assert_disjoint_slices(k_out, out_tok_off, k_raw_out, raw_tok_off, B, H_kv, T_ex, D, "k_out/k_raw_out")
        _assert_disjoint_slices(v_out, out_tok_off, v_raw_out, raw_tok_off, B, H_kv, T_ex, D, "v_out/v_raw_out")
    _assert_disjoint_slices(k_in, 0, k_out, out_tok_off, B, H_kv, T_ex, D, "k_in/k_out")
    _assert_disjoint_slices(v_in, 0, v_out, out_tok_off, B, H_kv, T_ex, D, "v_in/v_out")

    mod = _ensure_loaded(device)
    with torch.cuda.device(device):
        mod.launch_transform_exact_v3(
            k_in, v_in, signs, signs_k, k_out, v_out, k_raw_out, v_raw_out,
            B, H_kv, T_ex, D, int(stride_m),
            int(k_in.stride(0) // D) if B > 1 else 0, int(k_in.stride(1) // D), int(k_in.stride(2) // D),
            int(v_in.stride(0) // D) if B > 1 else 0, int(v_in.stride(1) // D), int(v_in.stride(2) // D),
            out_tok_stride, int(out_tok_off), raw_tok_stride, int(raw_tok_off),
            int(torch.cuda.current_stream(device).cuda_stream),
        )


@torch.no_grad()
def pack_cells_v3_cuda(
    k_cells: torch.Tensor,
    v_cells: torch.Tensor,
    cells_per_sb: int = 16,
    v_ref_state: Optional[Tuple[torch.Tensor, int]] = None,
) -> dict:
    """
    Pack bisected [B, H_kv, C, 32, D] cells directly into 128 B-aligned plane-major
    SM120 tensors (exact KERNEL_ABI.md Section 3 layout: 150.25 B/tok at D=128).
    """
    B, H_kv, C, N, D = k_cells.shape
    assert N == 32 and D in (64, 128, 256), f"Unsupported shape {(B, H_kv, C, N, D)}"
    assert cells_per_sb > 0 and C > 0 and (C % cells_per_sb == 0), (
        f"Expected C > 0 divisible by cells_per_sb={cells_per_sb}, got C={C}"
    )
    device = k_cells.device
    mod = _ensure_loaded(device)

    kc = k_cells.contiguous()
    vc = v_cells.contiguous()
    if kc.dtype != vc.dtype or kc.dtype not in (torch.float32, torch.bfloat16):
        kc = kc.float().contiguous()
        vc = vc.float().contiguous()

    p1_stride = 2 * D + 8 * D + 64 + 64
    plane_p1 = torch.empty((B, H_kv, C, p1_stride), device=device, dtype=torch.uint8)
    plane_mo = torch.empty((B, H_kv, C, D), device=device, dtype=torch.bfloat16)
    plane_v = torch.empty((B, H_kv, C, D // 16, 2, 32), device=device, dtype=torch.int32)
    s_V = torch.empty((B, H_kv, C, 32), device=device, dtype=torch.float16)
    plane_k_lsb = torch.empty((B, H_kv, C, 2, D // 32, 32), device=device, dtype=torch.int32)
    cell_stats = torch.empty((B, H_kv, C, 4), device=device, dtype=torch.float16)

    raw_stats = torch.empty((B, H_kv, C, 3), device=device, dtype=torch.float32)
    v_tot2 = torch.empty((B, H_kv, C), device=device, dtype=torch.float32)

    if v_ref_state is not None:
        prev_sum = v_ref_state[0].to(device=device, dtype=torch.float32).reshape(B * H_kv).contiguous()
        prev_cnt = int(v_ref_state[1])
    else:
        prev_sum = torch.zeros((B * H_kv,), device=device, dtype=torch.float32)
        prev_cnt = 0
    out_sum = torch.empty((B * H_kv,), device=device, dtype=torch.float32)

    with torch.cuda.device(device):
        mod.launch_pack_v3(
            kc, vc, plane_p1, plane_mo, plane_v, s_V, plane_k_lsb,
            raw_stats, v_tot2, cell_stats, prev_sum, out_sum,
            prev_cnt, cells_per_sb, D, int(torch.cuda.current_stream(device).cuda_stream),
        )
    num_sb = C // cells_per_sb
    return {
        "is_v3_cuda": True,
        "plane_p1": plane_p1,
        "cell_stats": cell_stats,
        "plane_mo": plane_mo,
        "plane_v": plane_v,
        "s_V": s_V,
        "plane_k_lsb": plane_k_lsb,
        "v_ref_state": (out_sum.view(B, H_kv, 1).contiguous(), prev_cnt + num_sb),
    }


_BISECT_AX_RAW_CACHE = {}


def _get_bisect_ax_raw(D: int, lam_v: float, phase_cluster: bool, use_stride: bool, device: torch.device) -> torch.Tensor:
    key = (D, lam_v > 0.0, bool(phase_cluster), bool(use_stride), device)
    ax = _BISECT_AX_RAW_CACHE.get(key)
    if ax is None:
        import isometric_cascade_attn as _ica
        Df = (2 * D) if lam_v > 0.0 else D
        base = _ica.get_bisect_axis(Df, device).squeeze(-1).float().contiguous()
        ax_k = base[:D] if phase_cluster else _ica._rot_inv(base[:D].view(1, 1, 1, D), use_stride).reshape(D)
        if lam_v > 0.0:
            ax_v = _ica._rot_inv(base[D:].view(1, 1, 1, D), use_stride).reshape(D)
            ax = torch.cat([ax_k, ax_v], dim=0).float().contiguous()
        else:
            ax = ax_k.float().contiguous()
        _BISECT_AX_RAW_CACHE[key] = ax
    return ax


@torch.no_grad()
def bisect_and_pack_v3_cuda(
    k_far_raw: torch.Tensor,
    v_far_raw: torch.Tensor,
    signs: torch.Tensor,
    lam_d: Optional[torch.Tensor] = None,
    signs_k: Optional[torch.Tensor] = None,
    w_d: Optional[torch.Tensor] = None,
    lam_v: float = 0.75,
    phase_cluster: bool = True,
    stride_m: int = 1,
    v_ref_state: Optional[Tuple[torch.Tensor, int]] = None,
    pool: Optional["PagedIsoCastPool"] = None,
    page_table: Optional[torch.Tensor] = None,
    page_off: int = 0,
    out_sum_buf: Optional[torch.Tensor] = None,
) -> dict:
    """
    Fused SM120 prefill super-block PCA bisection + 4-warp gauge/stride/H_64/quantize packer.
    Operates directly on raw BF16 KV slices (zero intermediate k_h/v_h/k_cells/v_cells allocations).
    When `pool` and `page_table` are supplied, writes directly into `PagedIsoCastPool` physical pages
    (zero double allocation, zero 6x transpose-copy!).
    Requires super_block=512, cell_size=32, D in {64, 128, 256}.
    """
    B, H_kv, far_span, D = k_far_raw.shape
    assert B > 0 and H_kv > 0 and D in (64, 128, 256) and far_span > 0 and far_span % 512 == 0
    vec_align = 2 * (D // 32)
    assert k_far_raw.is_cuda and v_far_raw.device == k_far_raw.device
    assert k_far_raw.data_ptr() % vec_align == 0 and v_far_raw.data_ptr() % vec_align == 0
    assert k_far_raw.dtype == torch.bfloat16 and v_far_raw.dtype == torch.bfloat16
    assert k_far_raw.shape == v_far_raw.shape
    assert k_far_raw.stride(3) == 1 and v_far_raw.stride(3) == 1
    assert k_far_raw.stride(2) % D == 0 and k_far_raw.stride(1) % D == 0 and (B == 1 or k_far_raw.stride(0) % D == 0)
    assert v_far_raw.stride(2) % D == 0 and v_far_raw.stride(1) % D == 0 and (B == 1 or v_far_raw.stride(0) % D == 0)

    num_sb = far_span // 512
    C = num_sb * 16
    k_b_str = int(k_far_raw.stride(0) // D) if B > 1 else 0
    k_h_str = int(k_far_raw.stride(1) // D)
    k_t_str = int(k_far_raw.stride(2) // D)
    v_b_str = int(v_far_raw.stride(0) // D) if B > 1 else 0
    v_h_str = int(v_far_raw.stride(1) // D)
    v_t_str = int(v_far_raw.stride(2) // D)
    device = k_far_raw.device
    mod = _ensure_loaded(device)

    assert signs.device == device and signs.dtype == torch.float32 and signs.is_contiguous() and signs.shape == (D,) and signs.data_ptr() % 8 == 0, (
        f"signs must be 8B-aligned contiguous fp32 ({D},) on {device}, got {tuple(signs.shape)} {signs.dtype} {signs.device}"
    )
    assert stride_m in (1, D // 64), f"stride_m must be 1 or D//64 ({D // 64}), got {stride_m}"
    use_stride = (stride_m > 1)
    if phase_cluster and w_d is None:
        raise ValueError("bisect_and_pack_v3_cuda requires explicit w_d when phase_cluster=True")
    assert (lam_d is None) == (signs_k is None), "lam_d and signs_k must be both provided or both None"
    if lam_d is not None:
        assert lam_d.shape == (B, H_kv, D), f"lam_d must have shape {(B, H_kv, D)}, got {tuple(lam_d.shape)}"
    if signs_k is not None:
        assert signs_k.shape == (B, H_kv, D), f"signs_k must have shape {(B, H_kv, D)}, got {tuple(signs_k.shape)}"
    if w_d is not None:
        assert w_d.shape == (D,), f"w_d must have shape ({D},), got {tuple(w_d.shape)}"
    ax_base = _get_bisect_ax_raw(D, lam_v, phase_cluster, use_stride, device)
    wd_in = w_d.to(device=device, dtype=torch.float32).contiguous() if (phase_cluster and w_d is not None) else None
    lm_in = lam_d.to(device=device, dtype=torch.float32).contiguous() if lam_d is not None else None
    sk_in = signs_k.to(device=device, dtype=torch.float32).contiguous() if signs_k is not None else None
    if sk_in is not None and sk_in.data_ptr() % 8 != 0:
        sk_in = sk_in.clone()

    # Reuse per-device pack scratchpads to avoid per-closure torch.empty allocations (CUDAGraph-safe!)
    pws = _get_pack_workspace(device, B, H_kv, num_sb)
    perm_buf = pws["perm_buf"]
    raw_stats = pws["raw_stats"]
    v_tot2 = pws["v_tot2"]

    assert (pool is None) == (page_table is None), "pool and page_table must be both provided or both None"
    if pool is not None:
        assert pool.device == device and pool.H_kv == H_kv and pool.D == D
        assert page_table.device == device and page_table.dtype == torch.int32 and page_table.is_contiguous()
        assert page_table.ndim == 2 and page_table.shape[0] == B
        max_pages = int(page_table.shape[1])
        page_off_i = int(page_off)
        assert page_off_i >= 0 and page_off_i + num_sb <= max_pages
        plane_p1 = pool.plane_p1
        cell_stats = pool.cell_stats
        plane_mo = pool.plane_mo
        plane_v = pool.plane_v
        s_V = pool.s_V
        plane_k_lsb = pool.plane_k_lsb
    else:
        p1_stride = 2 * D + 8 * D + 64 + 64
        plane_p1 = torch.empty((B, H_kv, C, p1_stride), device=device, dtype=torch.uint8)
        plane_mo = torch.empty((B, H_kv, C, D), device=device, dtype=torch.bfloat16)
        plane_v = torch.empty((B, H_kv, C, D // 16, 2, 32), device=device, dtype=torch.int32)
        s_V = torch.empty((B, H_kv, C, 32), device=device, dtype=torch.float16)
        plane_k_lsb = torch.empty((B, H_kv, C, 2, D // 32, 32), device=device, dtype=torch.int32)
        cell_stats = torch.empty((B, H_kv, C, 4), device=device, dtype=torch.float16)
        max_pages = 0
        page_off_i = 0

    if v_ref_state is not None:
        prev_sum = v_ref_state[0].to(device=device, dtype=torch.float32).reshape(B * H_kv).contiguous()
        prev_cnt = int(v_ref_state[1])
    else:
        prev_sum = pws["zero_bh"]
        prev_cnt = 0
    if out_sum_buf is not None:
        assert out_sum_buf.device == device and out_sum_buf.dtype == torch.float32 and out_sum_buf.is_contiguous() and out_sum_buf.numel() == B * H_kv
        out_sum = out_sum_buf.view(B * H_kv)
    else:
        out_sum = torch.empty((B * H_kv,), device=device, dtype=torch.float32)

    with torch.cuda.device(device):
        mod.launch_bisect_and_pack_v3(
            k_far_raw, v_far_raw, lm_in, wd_in, ax_base, signs, sk_in,
            perm_buf, plane_p1, plane_mo, plane_v, s_V, plane_k_lsb,
            raw_stats, v_tot2, cell_stats, prev_sum, out_sum, page_table,
            B, H_kv, num_sb,
            k_b_str, k_h_str, k_t_str,
            v_b_str, v_h_str, v_t_str,
            prev_cnt, D, int(stride_m), float(lam_v),
            max_pages, page_off_i,
            int(torch.cuda.current_stream(device).cuda_stream),
        )
    vref_out = (out_sum.view(B, H_kv, 1).contiguous(), prev_cnt + num_sb)
    if pool is not None:
        return {
            "is_v3_cuda": True,
            "is_v3_paged": True,
            "pool": pool,
            "page_table": page_table,
            "v_ref_state": vref_out,
        }
    return {
        "is_v3_cuda": True,
        "plane_p1": plane_p1,
        "cell_stats": cell_stats,
        "plane_mo": plane_mo,
        "plane_v": plane_v,
        "s_V": s_V,
        "plane_k_lsb": plane_k_lsb,
        "v_ref_state": vref_out,
    }


def concat_cells_v3_cuda(old_c: dict, new_c: dict) -> dict:
    return {
        "is_v3_cuda": True,
        "plane_p1": torch.cat([old_c["plane_p1"], new_c["plane_p1"]], dim=2),
        "cell_stats": torch.cat([old_c["cell_stats"], new_c["cell_stats"]], dim=2),
        "plane_mo": torch.cat([old_c["plane_mo"], new_c["plane_mo"]], dim=2),
        "plane_v": torch.cat([old_c["plane_v"], new_c["plane_v"]], dim=2),
        "s_V": torch.cat([old_c["s_V"], new_c["s_V"]], dim=2),
        "plane_k_lsb": torch.cat([old_c["plane_k_lsb"], new_c["plane_k_lsb"]], dim=2),
        "v_ref_state": new_c["v_ref_state"],
    }


@torch.no_grad()
def cuda_v3_decode(
    q_raw: torch.Tensor,
    k_ex: torch.Tensor,
    v_ex: torch.Tensor,
    cells: dict,
    C: int,
    signs: torch.Tensor,
    cfg,
    q_scale: Optional[float] = None,
    k_new_raw: Optional[torch.Tensor] = None,
    v_new_raw: Optional[torch.Tensor] = None,
    signs_q: Optional[torch.Tensor] = None,
    signs_k: Optional[torch.Tensor] = None,
    omega_rms: Optional[torch.Tensor] = None,
    stride_m: int = 1,
    t_ex_dev: Optional[torch.Tensor] = None,
    t_ex_override: Optional[int] = None,
    m_splits_override: Optional[int] = None,
    k_loc_override: Optional[int] = None,
    record_tiers: bool = False,
    out_buf: Optional[torch.Tensor] = None,
    return_lse: bool = False,
):
    """
    Worklist-free 4-kernel (pass1, reduce_p1, pass2, merge) SM120 CUDA v3 decode
    (100% torch.cuda.CUDAGraph capturable, zero host/device syncs).
    Inputs:
      q_raw: [B, H_q, 1, D] BF16 (raw pre-transform query)
      k_ex, v_ex: [B, H_kv, T_ex, D] BF16 (may be a slice of a larger exact buffer)
      cells: dict from pack_cells_v3_cuda
      return_lse: if True, returns (out, out_lse) where out_lse is [B, H_q] FP32 log-sum-exp
    Returns:
      out: [B, 1, H_q, D] BF16 (or (out, out_lse) when return_lse=True)
    """
    global _LAST_TIER_TENSOR, _LAST_TOTAL_CELLS, _LAST_TOTAL_CELLS_TENSOR
    B, H_q, T_q, D = q_raw.shape
    device = q_raw.device
    assert q_raw.is_cuda and T_q == 1 and D in (64, 128, 256)
    assert stride_m in (1, D // 64), f"stride_m must be 1 or D//64 ({D // 64}), got {stride_m}"
    assert k_ex.device == device and v_ex.device == device and k_ex.ndim == 4 and v_ex.shape == k_ex.shape
    assert k_ex.shape[0] == B and k_ex.shape[3] == D
    assert q_raw.dtype == torch.bfloat16 and k_ex.dtype == torch.bfloat16 and v_ex.dtype == torch.bfloat16, (
        f"Expected bfloat16 q_raw/k_ex/v_ex, got {q_raw.dtype}/{k_ex.dtype}/{v_ex.dtype}"
    )
    H_kv = k_ex.shape[1]
    assert C > 0 and cells["plane_p1"].shape[:3] == (B, H_kv, C) and cells["plane_p1"].device == device, (
        f"Expected C > 0 matching packed cells ({tuple(cells['plane_p1'].shape[:3])} on {cells['plane_p1'].device}), got {(B, H_kv, C)}"
    )
    assert cells["plane_p1"].is_contiguous() and cells["plane_mo"].is_contiguous() and cells["plane_v"].is_contiguous()
    assert cells["cell_stats"].is_contiguous() and cells["s_V"].is_contiguous() and cells["plane_k_lsb"].is_contiguous()
    assert H_kv > 0 and H_q % H_kv == 0, f"H_q={H_q} must be divisible by H_kv={H_kv}"
    G = H_q // H_kv
    assert 1 <= G <= 8, f"Expected 1 <= G <= 8, got G={G}"
    T_ex = int(t_ex_override) if t_ex_override is not None else int(k_ex.shape[2])
    assert k_ex.stride(1) % D == 0, f"k_ex head stride {k_ex.stride(1)} must be a multiple of D={D}"
    k_ex_tok_stride = int(k_ex.stride(1) // D)
    assert 0 <= T_ex <= k_ex_tok_stride, f"T_ex={T_ex} out of bounds for k_ex_tok_stride={k_ex_tok_stride}"
    assert k_ex.stride(2) == D and k_ex.stride(3) == 1, "k_ex must be contiguous in (tok, D)"
    assert v_ex.stride(1) == k_ex.stride(1) and v_ex.stride(2) == D and v_ex.stride(3) == 1, "v_ex stride mismatch"
    if B > 1:
        assert k_ex.stride(0) == H_kv * k_ex.stride(1) and v_ex.stride(0) == H_kv * v_ex.stride(1), (
            "For B > 1, k_ex/v_ex batch stride must equal H_kv * head stride"
        )
    assert signs.dtype == torch.float32 and signs.is_contiguous() and signs.device == q_raw.device and signs.shape == (D,) and signs.data_ptr() % 8 == 0
    if signs_q is not None:
        assert signs_q.dtype == torch.float32 and signs_q.is_contiguous() and signs_q.device == q_raw.device and signs_q.shape == (B, H_kv, D) and signs_q.data_ptr() % 8 == 0
    if signs_k is not None:
        assert signs_k.dtype == torch.float32 and signs_k.is_contiguous() and signs_k.device == q_raw.device and signs_k.shape == (B, H_kv, D) and signs_k.data_ptr() % 8 == 0
    kex_align = 8 if D == 128 else 4
    assert k_ex.data_ptr() % kex_align == 0 and v_ex.data_ptr() % kex_align == 0
    if omega_rms is not None:
        assert omega_rms.dtype == torch.float32 and omega_rms.is_contiguous() and omega_rms.device == q_raw.device and omega_rms.shape == (H_kv, G)
    assert (k_new_raw is None) == (v_new_raw is None), "k_new_raw and v_new_raw must be both provided or both None"
    if k_new_raw is not None:
        assert k_new_raw.dtype == torch.bfloat16 and v_new_raw.dtype == torch.bfloat16
        assert k_new_raw.device == q_raw.device and v_new_raw.device == q_raw.device
        assert k_new_raw.shape == (B, H_kv, 1, D) and v_new_raw.shape == (B, H_kv, 1, D)
    if t_ex_dev is not None:
        assert t_ex_dev.dtype == torch.int32 and t_ex_dev.device == q_raw.device

    BH = B * H_kv
    mod = _ensure_loaded(device)
    num_sms = _get_num_sms(device)

    M_splits, M_far, ex_start_split, K_loc = _select_splits(BH, C, T_ex, D, num_sms=num_sms)
    decoupled = (ex_start_split >= M_far) and (K_loc > 0)
    if m_splits_override is not None:
        M_splits = int(m_splits_override)
        assert M_splits >= 1, f"m_splits_override must be >= 1, got {M_splits}"
        M_far = M_splits
        K_loc = min(M_splits, max(1, K_loc)) if T_ex > 0 else 0
        ex_start_split = M_splits - K_loc
        decoupled = False
    if k_loc_override is not None:
        if decoupled:
            K_loc = max(1, int(k_loc_override))
            M_splits = M_far + K_loc
            ex_start_split = M_far
        else:
            K_loc = max(1, min(int(k_loc_override), M_splits))
            ex_start_split = M_splits - K_loc

    ws = _get_workspace(device, BH, G, D, C, M_splits, K_loc)
    if record_tiers:
        ws["tier_cnt"].zero_()
        _LAST_TIER_TENSOR = ws["tier_cnt"]
        _LAST_TOTAL_CELLS = BH * C
        _LAST_TOTAL_CELLS_TENSOR = None

    if out_buf is not None:
        assert out_buf.device == device and out_buf.shape == (B, 1, H_q, D) and out_buf.dtype == torch.bfloat16 and out_buf.is_contiguous() and out_buf.data_ptr() % 4 == 0, (
            f"out_buf must be 4B-aligned contiguous BF16 {(B, 1, H_q, D)} on {device}, got {tuple(out_buf.shape)} {out_buf.dtype} {out_buf.device}"
        )
        out = out_buf
    else:
        out = torch.empty((B, 1, H_q, D), device=device, dtype=torch.bfloat16)
    q_sc = float(q_scale) if q_scale is not None else (D ** -0.5)
    q_in = q_raw.contiguous() if (not q_raw.is_contiguous() or q_raw.data_ptr() % 4 != 0) else q_raw
    if q_in.data_ptr() % 4 != 0:
        q_in = q_in.clone()
    kn_in = k_new_raw.contiguous() if (k_new_raw is not None and (not k_new_raw.is_contiguous() or k_new_raw.data_ptr() % 4 != 0)) else k_new_raw
    if kn_in is not None and kn_in.data_ptr() % 4 != 0:
        kn_in = kn_in.clone()
    vn_in = v_new_raw.contiguous() if (v_new_raw is not None and (not v_new_raw.is_contiguous() or v_new_raw.data_ptr() % 4 != 0)) else v_new_raw
    if vn_in is not None and vn_in.data_ptr() % 4 != 0:
        vn_in = vn_in.clone()

    out_lse = torch.empty((B, H_q), device=device, dtype=torch.float32) if return_lse else None
    with torch.cuda.device(device):
        mod.launch_decode_v3(
            q_in, k_ex, v_ex,
            cells["plane_p1"], cells["cell_stats"], cells["plane_mo"],
            cells["plane_v"], cells["s_V"], cells["plane_k_lsb"],
            signs, signs_q, signs_k, omega_rms, kn_in, vn_in, t_ex_dev,
            ws["q_g"], ws["q_norm"], ws["m_chunk"], ws["l_chunk"], ws["u_chunk"],
            ws["m_ex"], ws["l_ex"], ws["o_ex"],
            ws["meta"], ws["q_u8"], ws["head_stats"], ws["head_om"],
            ws["l_acc"], ws["o_acc"], ws["tier_cnt"],
            out, out_lse,
            B, H_kv, G, D, C, T_ex, k_ex_tok_stride,
            M_splits, M_far, ex_start_split, K_loc, num_sms, int(stride_m),
            q_sc, float(cfg.eps), float(cfg.kappa_t2), float(cfg.mono_alpha), float(cfg.mono_eps_mult),
            1 if record_tiers else 0,
            int(torch.cuda.current_stream(device).cuda_stream),
        )
    return (out, out_lse) if return_lse else out


class PagedIsoCastPool:
    """
    128 B-aligned plane-major physical KV page pool for IsoCast v3 multi-request serving.
    Page granularity = 1 super-block = 16 cells = 512 tokens (exact causal packing unit;
    100% prefix-cache shareable across requests sharing a common prefix).
    """
    PAGE_CELLS = 16
    PAGE_TOKENS = 512

    def __init__(self, num_pages: int, H_kv: int, D: int, device: torch.device, allow_grow: bool = True):
        assert D in (64, 128, 256) and num_pages > 0 and H_kv > 0
        self.num_pages = int(num_pages)
        self.H_kv = int(H_kv)
        self.D = int(D)
        self.device = device
        self.allow_grow = bool(allow_grow)
        p1_stride = 2 * D + 8 * D + 64 + 64
        self.plane_p1 = torch.empty((num_pages, H_kv, 16, p1_stride), device=device, dtype=torch.uint8)
        self.cell_stats = torch.empty((num_pages, H_kv, 16, 4), device=device, dtype=torch.float16)
        self.plane_mo = torch.empty((num_pages, H_kv, 16, D), device=device, dtype=torch.bfloat16)
        self.plane_v = torch.empty((num_pages, H_kv, 16, D // 16, 2, 32), device=device, dtype=torch.int32)
        self.s_V = torch.empty((num_pages, H_kv, 16, 32), device=device, dtype=torch.float16)
        self.plane_k_lsb = torch.empty((num_pages, H_kv, 16, 2, D // 32, 32), device=device, dtype=torch.int32)
        self._free = list(range(num_pages - 1, -1, -1))
        self._free_set = set(self._free)
        self._generation = 0

    @classmethod
    def from_views(
        cls,
        plane_p1: torch.Tensor,
        cell_stats: torch.Tensor,
        plane_mo: torch.Tensor,
        plane_v: torch.Tensor,
        s_V: torch.Tensor,
        plane_k_lsb: torch.Tensor,
    ) -> "PagedIsoCastPool":
        """Zero-copy static PagedIsoCastPool backed by contiguous slice views of a unified multi-layer pool."""
        num_pages = int(plane_p1.shape[0])
        H_kv = int(plane_p1.shape[1])
        D = int(plane_mo.shape[3])
        dev = plane_p1.device
        p1_stride = 2 * D + 8 * D + 64 + 64
        assert num_pages > 0 and H_kv > 0 and D in (64, 128, 256), f"Invalid view dims {(num_pages, H_kv, D)}"
        expected = [
            (plane_p1, (num_pages, H_kv, 16, p1_stride), torch.uint8),
            (cell_stats, (num_pages, H_kv, 16, 4), torch.float16),
            (plane_mo, (num_pages, H_kv, 16, D), torch.bfloat16),
            (plane_v, (num_pages, H_kv, 16, D // 16, 2, 32), torch.int32),
            (s_V, (num_pages, H_kv, 16, 32), torch.float16),
            (plane_k_lsb, (num_pages, H_kv, 16, 2, D // 32, 32), torch.int32),
        ]
        for t, shp, dt in expected:
            assert t.device == dev and t.dtype == dt and tuple(t.shape) == shp and t.is_contiguous(), (
                f"from_views plane mismatch: got {tuple(t.shape)} {t.dtype} {t.device} contig={t.is_contiguous()}, "
                f"expected {shp} {dt} {dev}"
            )
        obj = cls.__new__(cls)
        obj.num_pages = num_pages
        obj.H_kv = H_kv
        obj.D = D
        obj.device = dev
        obj.allow_grow = False
        obj.plane_p1 = plane_p1
        obj.cell_stats = cell_stats
        obj.plane_mo = plane_mo
        obj.plane_v = plane_v
        obj.s_V = s_V
        obj.plane_k_lsb = plane_k_lsb
        obj._free = list(range(obj.num_pages - 1, -1, -1))
        obj._free_set = set(obj._free)
        obj._generation = 0
        return obj

    def slice_view(self, start_page: int, num_pages: int) -> "PagedIsoCastPool":
        start_page = int(start_page)
        num_pages = int(num_pages)
        end_page = start_page + num_pages
        assert num_pages > 0 and 0 <= start_page and end_page <= self.num_pages, (
            f"Invalid slice_view({start_page}, {num_pages}) for pool with {self.num_pages} pages"
        )
        return PagedIsoCastPool.from_views(
            self.plane_p1[start_page:end_page],
            self.cell_stats[start_page:end_page],
            self.plane_mo[start_page:end_page],
            self.plane_v[start_page:end_page],
            self.s_V[start_page:end_page],
            self.plane_k_lsb[start_page:end_page],
        )

    def nbytes(self) -> int:
        return sum(
            t.numel() * t.element_size()
            for t in (self.plane_p1, self.cell_stats, self.plane_mo, self.plane_v, self.s_V, self.plane_k_lsb)
        )

    def bytes_per_page(self) -> int:
        return self.nbytes() // self.num_pages

    def active_nbytes(self, num_used_pages: int) -> int:
        return int(num_used_pages) * self.bytes_per_page()

    @torch.no_grad()
    def grow(self, new_num_pages: int) -> None:
        """Geometrically grow pool capacity in-place (amortized O(1)), preserving physical page indices."""
        if not self.allow_grow:
            raise RuntimeError(
                f"Static PagedIsoCastPool (allow_grow=False, num_pages={self.num_pages}) cannot grow to {new_num_pages}"
            )
        new_num_pages = int(new_num_pages)
        assert new_num_pages > self.num_pages, f"grow requires new_num_pages > {self.num_pages}, got {new_num_pages}"
        old_n = self.num_pages
        attrs = ("plane_p1", "cell_stats", "plane_mo", "plane_v", "s_V", "plane_k_lsb")
        # Allocate all new buffers first so a mid-loop OOM never leaves planes with mismatched shapes
        new_tensors = {}
        for attr in attrs:
            old_t = getattr(self, attr)
            new_t = torch.empty((new_num_pages, *old_t.shape[1:]), device=self.device, dtype=old_t.dtype)
            new_t[:old_n].copy_(old_t)
            new_tensors[attr] = new_t
        for attr, new_t in new_tensors.items():
            setattr(self, attr, new_t)
        added = list(range(new_num_pages - 1, old_n - 1, -1))
        self._free.extend(added)
        self._free_set.update(added)
        self.num_pages = new_num_pages
        self._generation += 1

    def alloc_pages(self, n: int) -> list:
        n = int(n)
        assert n >= 0, f"alloc_pages requires n >= 0, got {n}"
        if n > len(self._free):
            raise RuntimeError(f"PagedIsoCastPool OOM: requested {n} pages, only {len(self._free)} free")
        out = [self._free.pop() for _ in range(n)]
        self._free_set.difference_update(out)
        return out

    def free_pages(self, page_ids) -> None:
        """Return physical page IDs to the free list atomically (caller/BlockManager manages prefix refcounts)."""
        to_free = []
        seen = set()
        for pid in page_ids:
            p = int(pid)
            assert 0 <= p < self.num_pages, f"Invalid page_id {p} (num_pages={self.num_pages})"
            assert p not in self._free_set and p not in seen, f"Double-free of physical page_id {p}"
            seen.add(p)
            to_free.append(p)
        self._free.extend(to_free)
        self._free_set.update(to_free)

    @torch.no_grad()
    def write_packed_cells(self, cells: dict, page_ids, batch_idx: int = 0) -> None:
        """Scatter contiguous [B, H_kv, num_sb*16, ...] packed cells for one request into physical pages."""
        assert cells.get("is_v3_cuda") and not cells.get("is_v3_paged"), (
            "write_packed_cells requires contiguous SM120 CUDA v3 packed cells"
        )
        assert cells["plane_p1"].device == self.device
        assert cells["plane_p1"].shape[1] == self.H_kv and cells["plane_mo"].shape[3] == self.D
        C = int(cells["plane_p1"].shape[2])
        assert C % 16 == 0
        num_sb = C // 16
        assert len(page_ids) == num_sb, f"Expected {num_sb} page_ids, got {len(page_ids)}"
        if num_sb == 0:
            return
        seen = set()
        pids_int = []
        for pid in page_ids:
            p = int(pid)
            assert 0 <= p < self.num_pages, f"Invalid page_id {p} (num_pages={self.num_pages})"
            assert p not in seen, f"Duplicate target page_id {p} in write_packed_cells"
            seen.add(p)
            pids_int.append(p)
        H, D = self.H_kv, self.D
        # Fast contiguous slice path (zero H2D transfer, async-stream safe, zero scatter overhead!)
        p0 = pids_int[0]
        is_contig = all(pids_int[i] == p0 + i for i in range(num_sb))
        if is_contig:
            sl = slice(p0, p0 + num_sb)
            self.plane_p1[sl].copy_(cells["plane_p1"][batch_idx].view(H, num_sb, 16, -1).transpose(0, 1))
            self.cell_stats[sl].copy_(cells["cell_stats"][batch_idx].view(H, num_sb, 16, 4).transpose(0, 1))
            self.plane_mo[sl].copy_(cells["plane_mo"][batch_idx].view(H, num_sb, 16, D).transpose(0, 1))
            self.plane_v[sl].copy_(cells["plane_v"][batch_idx].view(H, num_sb, 16, D // 16, 2, 32).transpose(0, 1))
            self.s_V[sl].copy_(cells["s_V"][batch_idx].view(H, num_sb, 16, 32).transpose(0, 1))
            self.plane_k_lsb[sl].copy_(cells["plane_k_lsb"][batch_idx].view(H, num_sb, 16, 2, D // 32, 32).transpose(0, 1))
            return
        idx = torch.tensor(pids_int, device=self.device, dtype=torch.long)
        self.plane_p1[idx] = cells["plane_p1"][batch_idx].view(H, num_sb, 16, -1).transpose(0, 1)
        self.cell_stats[idx] = cells["cell_stats"][batch_idx].view(H, num_sb, 16, 4).transpose(0, 1)
        self.plane_mo[idx] = cells["plane_mo"][batch_idx].view(H, num_sb, 16, D).transpose(0, 1)
        self.plane_v[idx] = cells["plane_v"][batch_idx].view(H, num_sb, 16, D // 16, 2, 32).transpose(0, 1)
        self.s_V[idx] = cells["s_V"][batch_idx].view(H, num_sb, 16, 32).transpose(0, 1)
        self.plane_k_lsb[idx] = cells["plane_k_lsb"][batch_idx].view(H, num_sb, 16, 2, D // 32, 32).transpose(0, 1)

    @torch.no_grad()
    def pack_into_pages(
        self,
        k_far_raw: torch.Tensor,
        v_far_raw: torch.Tensor,
        signs: torch.Tensor,
        page_ids,
        lam_d: Optional[torch.Tensor] = None,
        signs_k: Optional[torch.Tensor] = None,
        w_d: Optional[torch.Tensor] = None,
        lam_v: float = 0.75,
        phase_cluster: bool = True,
        stride_m: int = 1,
        v_ref_state: Optional[Tuple[torch.Tensor, int]] = None,
    ) -> Tuple[torch.Tensor, int]:
        """Fused bisect+pack raw BF16 [1, H_kv, far_span, D] directly into allocated physical pages (zero-copy!)."""
        assert k_far_raw.ndim == 4 and k_far_raw.shape[0] == 1 and k_far_raw.shape[1] == self.H_kv and k_far_raw.shape[3] == self.D
        far_span = int(k_far_raw.shape[2])
        assert far_span > 0 and far_span % 512 == 0, f"Expected far_span > 0 divisible by 512, got {far_span}"
        num_sb = far_span // 512
        assert len(page_ids) == num_sb, f"Expected {num_sb} page_ids, got {len(page_ids)}"
        seen = set()
        pids_int = []
        for pid in page_ids:
            p = int(pid)
            assert 0 <= p < self.num_pages, f"Invalid page_id {p} (num_pages={self.num_pages})"
            assert p not in seen, f"Duplicate target page_id {p} in pack_into_pages"
            seen.add(p)
            pids_int.append(p)
        p0 = pids_int[0]
        if all(pids_int[i] == p0 + i for i in range(num_sb)):
            pt = torch.arange(p0, p0 + num_sb, device=self.device, dtype=torch.int32).view(1, num_sb)
        else:
            pt = torch.tensor(pids_int, device=self.device, dtype=torch.int32).view(1, num_sb)
        res = bisect_and_pack_v3_cuda(
            k_far_raw, v_far_raw, signs,
            lam_d=lam_d, signs_k=signs_k, w_d=w_d,
            lam_v=lam_v, phase_cluster=phase_cluster, stride_m=stride_m,
            v_ref_state=v_ref_state,
            pool=self, page_table=pt, page_off=0,
        )
        return res["v_ref_state"]


@torch.no_grad()
def cuda_v3_paged_decode(
    q_raw: torch.Tensor,
    k_ex: torch.Tensor,
    v_ex: torch.Tensor,
    pool: PagedIsoCastPool,
    page_table: torch.Tensor,
    num_cells_per_req: torch.Tensor,
    t_ex_per_req: torch.Tensor,
    max_C: int,
    signs: torch.Tensor,
    cfg,
    q_scale: Optional[float] = None,
    k_new_raw: Optional[torch.Tensor] = None,
    v_new_raw: Optional[torch.Tensor] = None,
    signs_q: Optional[torch.Tensor] = None,
    signs_k: Optional[torch.Tensor] = None,
    omega_rms: Optional[torch.Tensor] = None,
    stride_m: int = 1,
    m_splits_override: Optional[int] = None,
    k_loc_override: Optional[int] = None,
    record_tiers: bool = False,
    out_buf: Optional[torch.Tensor] = None,
    k_ex_slot_ids: Optional[torch.Tensor] = None,
    return_lse: bool = False,
):
    """
    Paged ragged multi-request SM120 CUDA v3 decode (B >= 1, variable per-request C_b and T_ex_b,
    100% prefix-cache shareable, 100% torch.cuda.CUDAGraph capturable, zero host/device syncs).
    Inputs:
      q_raw:             [B, H_q, 1, D] BF16
      k_ex, v_ex:        [num_slots, H_kv, max_t_ex, D] BF16 (num_slots == B if k_ex_slot_ids is None)
      pool:              PagedIsoCastPool ([num_pages, H_kv, 16, ...])
      page_table:        [B, max_pages] int32 (GPU-resident physical page indices)
      num_cells_per_req: [B] int32 (GPU-resident C_b = num_sb_b * 16 <= max_C; C_b == 0 allowed)
      t_ex_per_req:      [B] int32 (GPU-resident T_ex_b <= max_t_ex)
      k_ex_slot_ids:     optional [B] int32 mapping batch row b -> slot index in [0, num_slots)
                         for k_ex, v_ex, signs_q, and signs_k (device-checked via __trap() on OOB;
                         MUST be unique across B when k_new_raw/v_new_raw is provided to avoid
                         concurrent slot write races; duplicates are safe when k_new_raw=None).
      return_lse:        if True, returns (out, out_lse) where out_lse is [B, H_q] FP32 log-sum-exp
    Returns:
      out:               [B, 1, H_q, D] BF16 (or (out, out_lse) when return_lse=True)
    """
    global _LAST_TIER_TENSOR, _LAST_TOTAL_CELLS, _LAST_TOTAL_CELLS_TENSOR
    B, H_q, T_q, D = q_raw.shape
    device = pool.device
    assert T_q == 1 and D == pool.D and D in (64, 128, 256)
    assert stride_m in (1, D // 64), f"stride_m must be 1 or D//64 ({D // 64}), got {stride_m}"
    H_kv = pool.H_kv
    assert q_raw.device == device and k_ex.device == device and v_ex.device == device
    if k_ex_slot_ids is not None:
        assert k_ex_slot_ids.device == device and k_ex_slot_ids.dtype == torch.int32 and k_ex_slot_ids.is_contiguous() and k_ex_slot_ids.shape == (B,)
        assert k_ex.shape[0] > 0 and k_ex.shape[1] == H_kv and k_ex.shape[3] == D
    else:
        assert k_ex.shape[0] == B and k_ex.shape[1] == H_kv and k_ex.shape[3] == D
    assert v_ex.shape == k_ex.shape
    assert q_raw.dtype == torch.bfloat16 and k_ex.dtype == torch.bfloat16 and v_ex.dtype == torch.bfloat16
    assert H_q % H_kv == 0
    G = H_q // H_kv
    assert 1 <= G <= 8
    assert page_table.device == device and page_table.dtype == torch.int32 and page_table.is_contiguous() and page_table.ndim == 2 and page_table.shape[0] == B
    max_pages = int(page_table.shape[1])
    assert max_C >= 0 and max_C <= max_pages * 16
    assert num_cells_per_req.device == device and num_cells_per_req.dtype == torch.int32 and num_cells_per_req.is_contiguous() and num_cells_per_req.shape == (B,)
    assert t_ex_per_req.device == device and t_ex_per_req.dtype == torch.int32 and t_ex_per_req.is_contiguous() and t_ex_per_req.shape == (B,)
    assert signs.device == device and signs.dtype == torch.float32 and signs.is_contiguous() and signs.shape == (D,) and signs.data_ptr() % 8 == 0
    n_slots_expected = int(k_ex.shape[0]) if (k_ex_slot_ids is not None) else B
    if signs_q is not None:
        assert signs_q.device == device and signs_q.dtype == torch.float32 and signs_q.is_contiguous() and signs_q.shape == (n_slots_expected, H_kv, D) and signs_q.data_ptr() % 8 == 0
    if signs_k is not None:
        assert signs_k.device == device and signs_k.dtype == torch.float32 and signs_k.is_contiguous() and signs_k.shape == (n_slots_expected, H_kv, D) and signs_k.data_ptr() % 8 == 0
    kex_align = 8 if D == 128 else 4
    assert k_ex.data_ptr() % kex_align == 0 and v_ex.data_ptr() % kex_align == 0
    if omega_rms is not None:
        assert omega_rms.device == device and omega_rms.dtype == torch.float32 and omega_rms.is_contiguous() and omega_rms.shape == (H_kv, G)
    assert (k_new_raw is None) == (v_new_raw is None), "k_new_raw and v_new_raw must be both provided or both None"
    if k_new_raw is not None:
        assert k_new_raw.device == device and v_new_raw.device == device
        assert k_new_raw.dtype == torch.bfloat16 and v_new_raw.dtype == torch.bfloat16
        assert k_new_raw.shape == (B, H_kv, 1, D) and v_new_raw.shape == (B, H_kv, 1, D)
    assert k_ex.stride(2) == D and k_ex.stride(3) == 1 and k_ex.stride(1) % D == 0
    assert v_ex.stride(1) == k_ex.stride(1) and v_ex.stride(2) == D and v_ex.stride(3) == 1
    if k_ex.shape[0] > 1:
        assert k_ex.stride(0) == H_kv * k_ex.stride(1) and v_ex.stride(0) == H_kv * v_ex.stride(1)
    k_ex_tok_stride = int(k_ex.stride(1) // D)
    T_ex_cap = int(k_ex.shape[2])

    BH = B * H_kv
    mod = _ensure_loaded(device)
    num_sms = _get_num_sms(device)
    C_ws = max(1, int(max_C))
    M_splits, M_far, ex_start_split, K_loc = _select_splits(BH, C_ws, T_ex_cap, D, num_sms=num_sms)
    decoupled = (ex_start_split >= M_far) and (K_loc > 0)
    if m_splits_override is not None:
        M_splits = int(m_splits_override)
        assert M_splits >= 1, f"m_splits_override must be >= 1, got {M_splits}"
        M_far = M_splits
        K_loc = min(M_splits, max(1, K_loc)) if T_ex_cap > 0 else 0
        ex_start_split = M_splits - K_loc
        decoupled = False
    if k_loc_override is not None:
        if decoupled:
            K_loc = max(1, int(k_loc_override))
            M_splits = M_far + K_loc
            ex_start_split = M_far
        else:
            K_loc = max(1, min(int(k_loc_override), M_splits))
            ex_start_split = M_splits - K_loc

    ws = _get_workspace(device, BH, G, D, C_ws, M_splits, K_loc)
    if record_tiers:
        ws["tier_cnt"].zero_()
        _LAST_TIER_TENSOR = ws["tier_cnt"]
        _LAST_TOTAL_CELLS = 0
        _LAST_TOTAL_CELLS_TENSOR = num_cells_per_req.sum(dtype=torch.int64) * H_kv

    if out_buf is not None:
        assert out_buf.device == device and out_buf.shape == (B, 1, H_q, D) and out_buf.dtype == torch.bfloat16 and out_buf.is_contiguous() and out_buf.data_ptr() % 4 == 0
        out = out_buf
    else:
        out = torch.empty((B, 1, H_q, D), device=device, dtype=torch.bfloat16)

    q_sc = float(q_scale) if q_scale is not None else (D ** -0.5)
    q_in = q_raw.contiguous() if (not q_raw.is_contiguous() or q_raw.data_ptr() % 4 != 0) else q_raw
    if q_in.data_ptr() % 4 != 0:
        q_in = q_in.clone()
    kn_in = k_new_raw.contiguous() if (k_new_raw is not None and (not k_new_raw.is_contiguous() or k_new_raw.data_ptr() % 4 != 0)) else k_new_raw
    if kn_in is not None and kn_in.data_ptr() % 4 != 0:
        kn_in = kn_in.clone()
    vn_in = v_new_raw.contiguous() if (v_new_raw is not None and (not v_new_raw.is_contiguous() or v_new_raw.data_ptr() % 4 != 0)) else v_new_raw
    if vn_in is not None and vn_in.data_ptr() % 4 != 0:
        vn_in = vn_in.clone()

    out_lse = torch.empty((B, H_q), device=device, dtype=torch.float32) if return_lse else None
    with torch.cuda.device(device):
        mod.launch_decode_paged_v3(
            q_in, k_ex, v_ex,
            pool.plane_p1, pool.cell_stats, pool.plane_mo,
            pool.plane_v, pool.s_V, pool.plane_k_lsb,
            page_table, num_cells_per_req, t_ex_per_req, k_ex_slot_ids,
            signs, signs_q, signs_k, omega_rms, kn_in, vn_in,
            ws["q_g"], ws["q_norm"], ws["m_chunk"], ws["l_chunk"], ws["u_chunk"],
            ws["m_ex"], ws["l_ex"], ws["o_ex"],
            ws["meta"], ws["q_u8"], ws["head_stats"], ws["head_om"],
            ws["l_acc"], ws["o_acc"], ws["tier_cnt"],
            out, out_lse,
            B, H_kv, G, D, int(max_C), max_pages, T_ex_cap, k_ex_tok_stride,
            M_splits, M_far, ex_start_split, K_loc, num_sms, int(stride_m),
            q_sc, float(cfg.eps), float(cfg.kappa_t2), float(cfg.mono_alpha), float(cfg.mono_eps_mult),
            1 if record_tiers else 0,
            int(torch.cuda.current_stream(device).cuda_stream),
        )
    return (out, out_lse) if return_lse else out


def get_last_tier_fractions() -> Tuple[float, float, float, float]:
    if _LAST_TIER_TENSOR is None:
        return (0.0, 0.0, 0.0, 0.0)
    tot_cells = int(_LAST_TOTAL_CELLS_TENSOR.item()) if _LAST_TOTAL_CELLS_TENSOR is not None else int(_LAST_TOTAL_CELLS)
    if tot_cells == 0:
        return (0.0, 0.0, 0.0, 0.0)
    c = _LAST_TIER_TENSOR.cpu().tolist()
    tot = float(max(1, tot_cells))
    return (100.0 * c[0] / tot, 100.0 * c[1] / tot, 100.0 * c[2] / tot, 100.0 * c[3] / tot)


def _prewarm_bisect_pack(D: int, lam_v: float, phase_cluster: bool, use_stride: bool, device: torch.device) -> None:
    _ensure_loaded(device)
    _get_bisect_ax_raw(D, lam_v, phase_cluster, use_stride, device)


bisect_and_pack_v3_cuda._prewarm = _prewarm_bisect_pack


@torch.no_grad()
def bisect_and_pack_paged_v3_cuda(
    k_far_raw: torch.Tensor,
    v_far_raw: torch.Tensor,
    signs: torch.Tensor,
    lam_d: Optional[torch.Tensor] = None,
    signs_k: Optional[torch.Tensor] = None,
    w_d: Optional[torch.Tensor] = None,
    lam_v: float = 0.75,
    phase_cluster: bool = True,
    stride_m: int = 1,
    v_ref_state: Optional[Tuple[torch.Tensor, int]] = None,
    extra_pages_per_req: int = 4,
    pool: Optional[PagedIsoCastPool] = None,
) -> dict:
    """
    Zero-copy fused bisect + direct-to-PagedIsoCastPool pack (eliminates temporary contiguous planes
    and all 6x transpose-copy kernels of init_paged_cells_v3_cuda!).
    """
    B, H_kv, far_span, D = k_far_raw.shape
    assert far_span > 0 and far_span % 512 == 0
    num_sb = far_span // 512
    C = num_sb * 16
    extra = max(1, int(extra_pages_per_req))
    cap_per_req = num_sb + extra
    device = k_far_raw.device
    caller_pool = pool is not None
    if pool is None:
        pool = PagedIsoCastPool(num_pages=B * cap_per_req, H_kv=H_kv, D=D, device=device)
    else:
        assert pool.device == device and pool.H_kv == H_kv and pool.D == D
    all_pids = pool.alloc_pages(B * num_sb)
    try:
        page_table = torch.zeros((B, cap_per_req), device=device, dtype=torch.int32)
        for b in range(B):
            pids = all_pids[b * num_sb : (b + 1) * num_sb]
            p0 = pids[0]
            if all(pids[i] == p0 + i for i in range(num_sb)):
                page_table[b, :num_sb] = torch.arange(p0, p0 + num_sb, device=device, dtype=torch.int32)
            else:
                page_table[b, :num_sb] = torch.tensor(pids, device=device, dtype=torch.int32)
        res = bisect_and_pack_v3_cuda(
            k_far_raw, v_far_raw, signs,
            lam_d=lam_d, signs_k=signs_k, w_d=w_d,
            lam_v=lam_v, phase_cluster=phase_cluster, stride_m=stride_m,
            v_ref_state=v_ref_state, pool=pool, page_table=page_table, page_off=0,
        )
    except Exception:
        if caller_pool:
            pool.free_pages(all_pids)
        raise
    return {
        "is_v3_cuda": True,
        "is_v3_paged": True,
        "pool": pool,
        "page_table": page_table,
        "num_cells_dev": torch.full((B,), C, device=device, dtype=torch.int32),
        "B": B,
        "num_sb": num_sb,
        "used_pages": B * num_sb,
        "v_ref_state": res["v_ref_state"],
    }


@torch.no_grad()
def init_paged_cells_v3_cuda(initial_cells: dict, extra_pages_per_req: int = 4) -> dict:
    """Wrap packed SM120 v3 cells into a PagedIsoCastPool for amortized O(1) super-block closure."""
    assert initial_cells.get("is_v3_cuda") and not initial_cells.get("is_v3_paged"), (
        "init_paged_cells_v3_cuda requires contiguous SM120 CUDA v3 cells"
    )
    p1 = initial_cells["plane_p1"]
    B, H_kv, C = int(p1.shape[0]), int(p1.shape[1]), int(p1.shape[2])
    D = int(initial_cells["plane_mo"].shape[3])
    assert C % 16 == 0
    num_sb = C // 16
    extra = max(1, int(extra_pages_per_req))
    cap_per_req = num_sb + extra
    device = p1.device

    pool = PagedIsoCastPool(num_pages=B * cap_per_req, H_kv=H_kv, D=D, device=device)
    page_table = torch.zeros((B, cap_per_req), device=device, dtype=torch.int32)
    for b in range(B):
        if num_sb > 0:
            pids = pool.alloc_pages(num_sb)
            pool.write_packed_cells(initial_cells, pids, batch_idx=b)
            # Zero H2D transfer when contiguous (standard fresh pool alloc_pages returns [p0..p0+num_sb-1])
            p0 = pids[0]
            if all(pids[i] == p0 + i for i in range(num_sb)):
                page_table[b, :num_sb] = torch.arange(p0, p0 + num_sb, device=device, dtype=torch.int32)
            else:
                page_table[b, :num_sb] = torch.tensor(pids, device=device, dtype=torch.int32)
    return {
        "is_v3_cuda": True,
        "is_v3_paged": True,
        "pool": pool,
        "page_table": page_table,
        "num_cells_dev": torch.full((B,), C, device=device, dtype=torch.int32),
        "B": B,
        "num_sb": num_sb,
        "used_pages": B * num_sb,
        "v_ref_state": initial_cells["v_ref_state"],
    }


@torch.no_grad()
def append_paged_cells_v3_cuda(store: dict, new_cells: dict) -> dict:
    """Append newly closed super-block(s) into PagedIsoCastPool in amortized O(1) via geometric doubling."""
    assert store.get("is_v3_paged") and new_cells.get("is_v3_cuda") and not new_cells.get("is_v3_paged")
    p1 = new_cells["plane_p1"]
    B, _, C_new = int(p1.shape[0]), int(p1.shape[1]), int(p1.shape[2])
    assert B == store["B"] and C_new % 16 == 0
    add_sb = C_new // 16
    if add_sb == 0:
        return store
    pool: PagedIsoCastPool = store["pool"]
    old_sb = int(store["num_sb"])
    new_sb = old_sb + add_sb
    need_pages = int(store["used_pages"]) + B * add_sb
    if B * add_sb > len(pool._free):
        pool.grow(max(pool.num_pages * 2, pool.num_pages + B * add_sb))
    pt = store["page_table"]
    if new_sb > pt.shape[1]:
        new_cap = max(pt.shape[1] * 2, new_sb)
        new_pt = torch.zeros((B, new_cap), device=pool.device, dtype=torch.int32)
        new_pt[:, :old_sb].copy_(pt[:, :old_sb])
        pt = new_pt
        store["page_table"] = pt
    for b in range(B):
        pids = pool.alloc_pages(add_sb)
        pool.write_packed_cells(new_cells, pids, batch_idx=b)
        p0 = pids[0]
        if add_sb == 1:
            pt[b, old_sb : old_sb + 1].fill_(p0)
        elif all(pids[i] == p0 + i for i in range(add_sb)):
            pt[b, old_sb:new_sb] = torch.arange(p0, p0 + add_sb, device=pool.device, dtype=torch.int32)
        else:
            pt[b, old_sb:new_sb] = torch.tensor(pids, device=pool.device, dtype=torch.int32)
    store["num_sb"] = new_sb
    store["used_pages"] = need_pages
    store["num_cells_dev"].fill_(new_sb * 16)
    store["v_ref_state"] = new_cells["v_ref_state"]
    return store


try:
    import isometric_cascade_attn as _ica
    _ica.register_cuda_v3_fns(
        pack_cells_v3_cuda, cuda_v3_decode, concat_cells_v3_cuda, bisect_and_pack_v3_cuda,
        compute_sb0_gauge_v3_cuda, transform_exact_v3_cuda,
        paged_decode_fn=cuda_v3_paged_decode,
        init_paged_cells_fn=init_paged_cells_v3_cuda,
        append_paged_cells_fn=append_paged_cells_v3_cuda,
        bisect_pack_paged_fn=bisect_and_pack_paged_v3_cuda,
    )
    _ica.CFG.use_cuda_v3 = True
except Exception:
    pass
