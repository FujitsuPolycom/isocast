typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;
typedef long long int64_t;
typedef unsigned long size_t;

#include <cuda_fp16.h>
#include <cuda_bf16.h>

// ============================================================================
// IsoCast v3 SM120 (RTX PRO 6000 Blackwell) Native CUDA / PTX Kernels — v3.1
//   - Zero-fence hardware-synchronized 4-kernel decode (pass1 -> reduce_p1 -> pass2 -> merge)
//   - Decoupled exact-local splits when fitting 1 SM wave (eliminates short-ctx straggler)
//   - Pass-2 L1-hot ws_meta.w <q_g, k_bar_c> reuse (0 k_bar_c reload in Tier-2),
//     2-tile-ahead k_msb/k_lsb SW-pipelining, and early plane_v prefetch
//   - Fast vectorized/fused/warp-parallel prefill: SB0 dual gauge + PCA bisect + 4-warp packer
// ============================================================================

#define S_ACC 16
#define ALPHA_2 1.6553f
#define INV_ALPHA_2 (1.0f / 1.6553f)
#define K_MSB_FP8_LUT 0x4234B4C2u
#define K4_LUT_LO     0x36312B1Fu
#define K4_LUT_HI     0x43403C39u
#define V4_LUT_LO     0x37322C20u
#define V4_LUT_HI     0x43403D3Au

__device__ __forceinline__ uint32_t cvt_e4m3x2_to_f16x2(uint16_t x) {
    uint32_t out;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"(x));
    return out;
}

__device__ __forceinline__ void red_add_f32(float* addr, float val) {
    asm volatile("red.global.add.f32 [%0], %1;" :: "l"(addr), "f"(val));
}

__device__ __forceinline__ uint32_t ld_cs_u32(const uint32_t* ptr) {
    uint32_t v;
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint16_t ld_cs_u16(const uint16_t* ptr) {
    uint16_t v;
    asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint2 ld_cs_u32x2(const uint2* ptr) {
    uint2 v;
    asm volatile("ld.global.cs.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(ptr));
    return v;
}

__device__ __forceinline__ void mma_m16n8k16_f16(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t pack_half2_u32(float a, float b) {
    __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<uint32_t*>(&h);
}

__device__ __forceinline__ void bf16x2_to_f32x2(uint32_t u, float &f0, float &f1) {
    __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&u);
    float2 f2 = __bfloat1622float2(b2);
    f0 = f2.x;
    f1 = f2.y;
}

__device__ __forceinline__ void warp_fwht_h64(float &v0, float &v1) {
    float a = v0 + v1;
    float b = v0 - v1;
    v0 = a;
    v1 = b;
    int lane = threadIdx.x & 31;
    #pragma unroll
    for (int mask = 1; mask < 32; mask <<= 1) {
        float o0 = __shfl_xor_sync(0xffffffffu, v0, mask);
        float o1 = __shfl_xor_sync(0xffffffffu, v1, mask);
        bool hi = (lane & mask) != 0;
        v0 = hi ? (o0 - v0) : (v0 + o0);
        v1 = hi ? (o1 - v1) : (v1 + o1);
    }
    v0 *= 0.125f;
    v1 *= 0.125f;
}

template <int D>
__device__ __forceinline__ void warp_transform_fwd(
    const __nv_bfloat16* __restrict__ x_raw,
    const float* __restrict__ signs,
    const float* __restrict__ s_mult,
    int stride_m,
    float scale_out,
    float* __restrict__ out_f32,
    float &out_norm2) {
    int lane = threadIdx.x & 31;
    constexpr int M_BLKS = D / 64;
    const float* sm = (s_mult != nullptr) ? s_mult : signs;
    float n2 = 0.0f;
    if (M_BLKS == 1 || stride_m <= 1) {
        const uint32_t* x32 = reinterpret_cast<const uint32_t*>(x_raw);
        const float2* sm2 = reinterpret_cast<const float2*>(sm);
        float2* out2 = reinterpret_cast<float2*>(out_f32);
        #pragma unroll
        for (int b = 0; b < M_BLKS; ++b) {
            int idx = b * 32 + lane;
            float v0, v1;
            bf16x2_to_f32x2(x32[idx], v0, v1);
            float2 s2 = sm2[idx];
            v0 *= s2.x;
            v1 *= s2.y;
            warp_fwht_h64(v0, v1);
            v0 *= scale_out;
            v1 *= scale_out;
            out2[idx] = make_float2(v0, v1);
            n2 += v0 * v0 + v1 * v1;
        }
    } else {
        #pragma unroll
        for (int b = 0; b < M_BLKS; ++b) {
            int k0 = 2 * lane;
            int k1 = k0 + 1;
            int j_out0 = b * 64 + k0;
            int j_out1 = b * 64 + k1;
            int j_in0 = k0 * stride_m + b;
            int j_in1 = k1 * stride_m + b;
            float v0 = __bfloat162float(x_raw[j_in0]) * sm[j_out0];
            float v1 = __bfloat162float(x_raw[j_in1]) * sm[j_out1];
            warp_fwht_h64(v0, v1);
            v0 *= scale_out;
            v1 *= scale_out;
            out_f32[j_out0] = v0;
            out_f32[j_out1] = v1;
            n2 += v0 * v0 + v1 * v1;
        }
    }
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) n2 += __shfl_xor_sync(0xffffffffu, n2, mask);
    out_norm2 = n2;
}

template <int D>
__device__ __forceinline__ void warp_transform_fwd_to_bf16(
    const __nv_bfloat16* __restrict__ x_raw,
    const float* __restrict__ signs,
    const float* __restrict__ s_mult,
    int stride_m,
    __nv_bfloat16* __restrict__ out_bf16) {
    int lane = threadIdx.x & 31;
    constexpr int M_BLKS = D / 64;
    const float* sm = (s_mult != nullptr) ? s_mult : signs;
    if (M_BLKS == 1 || stride_m <= 1) {
        const uint32_t* x32 = reinterpret_cast<const uint32_t*>(x_raw);
        const float2* sm2 = reinterpret_cast<const float2*>(sm);
        __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(out_bf16);
        #pragma unroll
        for (int b = 0; b < M_BLKS; ++b) {
            int idx = b * 32 + lane;
            float v0, v1;
            bf16x2_to_f32x2(x32[idx], v0, v1);
            float2 s2 = sm2[idx];
            v0 *= s2.x;
            v1 *= s2.y;
            warp_fwht_h64(v0, v1);
            o2[idx] = __floats2bfloat162_rn(v0, v1);
        }
    } else {
        #pragma unroll
        for (int b = 0; b < M_BLKS; ++b) {
            int k0 = 2 * lane;
            int k1 = k0 + 1;
            int j_out0 = b * 64 + k0;
            int j_out1 = b * 64 + k1;
            int j_in0 = k0 * stride_m + b;
            int j_in1 = k1 * stride_m + b;
            float v0 = __bfloat162float(x_raw[j_in0]) * sm[j_out0];
            float v1 = __bfloat162float(x_raw[j_in1]) * sm[j_out1];
            warp_fwht_h64(v0, v1);
            out_bf16[j_out0] = __float2bfloat16(v0);
            out_bf16[j_out1] = __float2bfloat16(v1);
        }
    }
}

template <int D>
__device__ __forceinline__ void warp_transform_inv_to_bf16(
    const float* __restrict__ x_h,
    const float* __restrict__ signs,
    int stride_m,
    __nv_bfloat16* __restrict__ out_bf16) {
    int lane = threadIdx.x & 31;
    constexpr int M_BLKS = D / 64;
    if (M_BLKS == 1 || stride_m <= 1) {
        const float2* x2 = reinterpret_cast<const float2*>(x_h);
        const float2* s2 = reinterpret_cast<const float2*>(signs);
        __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(out_bf16);
        #pragma unroll
        for (int b = 0; b < M_BLKS; ++b) {
            int idx = b * 32 + lane;
            float2 xv = x2[idx];
            float v0 = xv.x, v1 = xv.y;
            warp_fwht_h64(v0, v1);
            float2 sv = s2[idx];
            o2[idx] = __floats2bfloat162_rn(v0 * sv.x, v1 * sv.y);
        }
    } else {
        #pragma unroll
        for (int b = 0; b < M_BLKS; ++b) {
            int k0 = 2 * lane;
            int k1 = k0 + 1;
            int j0 = b * 64 + k0;
            int j1 = b * 64 + k1;
            float v0 = x_h[j0];
            float v1 = x_h[j1];
            warp_fwht_h64(v0, v1);
            v0 *= signs[j0];
            v1 *= signs[j1];
            int o0 = k0 * stride_m + b;
            int o1 = k1 * stride_m + b;
            out_bf16[o0] = __float2bfloat16(v0);
            out_bf16[o1] = __float2bfloat16(v1);
        }
    }
}

// ============================================================================
// KERNEL 0: Pack Bisected Cells into 128 B-Aligned Plane-Major SoA Layout
// ============================================================================
template <int D>
__device__ void pack_cells_v3_impl(
    const void* __restrict__ k_cells_ptr,
    const void* __restrict__ v_cells_ptr,
    uint8_t* __restrict__ plane_p1,
    __nv_bfloat16* __restrict__ plane_mo,
    uint32_t* __restrict__ plane_v,
    __half* __restrict__ s_V_out,
    uint32_t* __restrict__ plane_k_lsb,
    float* __restrict__ raw_stats,
    float* __restrict__ v_tot2_out,
    int C,
    int in_is_fp32) {
    extern __shared__ uint8_t smem_raw[];
    float* s_buf = reinterpret_cast<float*>(smem_raw);
    uint8_t* s_c0 = reinterpret_cast<uint8_t*>(s_buf + 32 * D);
    uint8_t* s_c1 = s_c0 + 32 * D;

    const int cell_flat = blockIdx.x;
    const int tid = threadIdx.x;
    const int gid = tid >> 2;
    const int tg = tid & 3;

    constexpr int P1_STRIDE = 2 * D + 8 * D + 64 + 64;
    uint8_t* p1_base = plane_p1 + (size_t)cell_flat * P1_STRIDE;
    __nv_bfloat16* k_bar_out = reinterpret_cast<__nv_bfloat16*>(p1_base);
    uint32_t* k_msb_out = reinterpret_cast<uint32_t*>(p1_base + 2 * D);
    __half* s_K_out = reinterpret_cast<__half*>(p1_base + 10 * D);
    __half* k_err_out = reinterpret_cast<__half*>(p1_base + 10 * D + 64);

    const size_t base_tok = (size_t)cell_flat * 32 * D;
    if (in_is_fp32) {
        const float* kf = reinterpret_cast<const float*>(k_cells_ptr) + base_tok;
        for (int idx = tid; idx < 32 * D; idx += 32) s_buf[idx] = kf[idx];
    } else {
        const __nv_bfloat16* kb = reinterpret_cast<const __nv_bfloat16*>(k_cells_ptr) + base_tok;
        for (int idx = tid; idx < 32 * D; idx += 32) s_buf[idx] = __bfloat162float(kb[idx]);
    }
    __syncwarp();

    for (int d = tid; d < D; d += 32) {
        float sum = 0.0f;
        #pragma unroll 8
        for (int i = 0; i < 32; ++i) sum += s_buf[i * D + d];
        __nv_bfloat16 cb = __float2bfloat16(sum * (1.0f / 32.0f));
        k_bar_out[d] = cb;
        float cbf = __bfloat162float(cb);
        #pragma unroll 8
        for (int i = 0; i < 32; ++i) s_buf[i * D + d] -= cbf;
    }
    __syncwarp();

    float sq_sum = 0.0f;
    for (int d = 0; d < D; ++d) {
        float v = s_buf[tid * D + d];
        sq_sum += v * v;
    }
    float r_i = fmaxf(sqrtf(sq_sum * (1.0f / (float)D)), 1e-7f);
    __half sk_h = __float2half(r_i * INV_ALPHA_2);
    s_K_out[tid] = sk_h;
    float sk_f = __half2float(sk_h);
    float inv_reff = 1.0f / fmaxf(sk_f * ALPHA_2, 1e-7f);

    float err_sq = 0.0f;
    for (int d = 0; d < D; ++d) {
        float dv = s_buf[tid * D + d];
        float u = dv * inv_reff;
        int sgn = (u >= 0.0f) ? 1 : 0;
        float au = fabsf(u);
        int outer = (au >= 0.981599f) ? 1 : 0;
        int c0 = sgn ? (outer ? 3 : 2) : (outer ? 0 : 1);
        int c1 = !outer
            ? ((au >= 0.23046875f) + (au >= 0.453125f) + (au >= 0.71875f))
            : ((au >= 1.3125f) + (au >= 1.75f) + (au >= 2.375f));
        s_c0[tid * D + d] = (uint8_t)c0;
        s_c1[tid * D + d] = (uint8_t)c1;
        float k2v = outer ? (sgn ? 2.5f : -2.5f) : (sgn ? 0.75f : -0.75f);
        float diff = dv - sk_f * k2v;
        err_sq += diff * diff;
    }
    __half kerr_h = __float2half(sqrtf(err_sq * (1.0f / (float)D)));
    k_err_out[tid] = kerr_h;
    float ke_f = __half2float(kerr_h);
    float ke2_sum = ke_f * ke_f;
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) ke2_sum += __shfl_xor_sync(0xffffffffu, ke2_sum, mask);
    float rho1 = sqrtf(ke2_sum * (1.0f / 32.0f));
    __syncwarp();

    constexpr int K_TILES = D / 32;
    uint32_t* k_lsb_base = plane_k_lsb + (size_t)cell_flat * (2 * K_TILES * 32);
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        int r0 = mt * 16 + gid;
        int r1 = r0 + 8;
        #pragma unroll
        for (int kt = 0; kt < K_TILES; ++kt) {
            int k0 = kt * 32 + 4 * tg;
            int k1 = k0 + 16;
            uint32_t wm = 0u, wl = 0u;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                wm |= ((uint32_t)s_c0[r0 * D + k0 + j]) << (4 * j);
                wm |= ((uint32_t)s_c0[r1 * D + k0 + j]) << (4 * j + 2);
                wm |= ((uint32_t)s_c0[r0 * D + k1 + j]) << (16 + 4 * j);
                wm |= ((uint32_t)s_c0[r1 * D + k1 + j]) << (16 + 4 * j + 2);
                wl |= ((uint32_t)s_c1[r0 * D + k0 + j]) << (4 * j);
                wl |= ((uint32_t)s_c1[r1 * D + k0 + j]) << (4 * j + 2);
                wl |= ((uint32_t)s_c1[r0 * D + k1 + j]) << (16 + 4 * j);
                wl |= ((uint32_t)s_c1[r1 * D + k1 + j]) << (16 + 4 * j + 2);
            }
            int tile_off = (mt * K_TILES + kt) * 32 + tid;
            k_msb_out[tile_off] = wm;
            k_lsb_base[tile_off] = wl;
        }
    }
    __syncwarp();

    if (in_is_fp32) {
        const float* vf = reinterpret_cast<const float*>(v_cells_ptr) + base_tok;
        for (int idx = tid; idx < 32 * D; idx += 32) s_buf[idx] = vf[idx];
    } else {
        const __nv_bfloat16* vb = reinterpret_cast<const __nv_bfloat16*>(v_cells_ptr) + base_tok;
        for (int idx = tid; idx < 32 * D; idx += 32) s_buf[idx] = __bfloat162float(vb[idx]);
    }
    __syncwarp();

    float v_n2 = 0.0f;
    for (int d = 0; d < D; ++d) {
        float val = s_buf[tid * D + d];
        v_n2 += val * val;
    }
    float v_max_norm = sqrtf(v_n2);
    float v_n2_sum = v_n2;
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        v_max_norm = fmaxf(v_max_norm, __shfl_xor_sync(0xffffffffu, v_max_norm, mask));
        v_n2_sum += __shfl_xor_sync(0xffffffffu, v_n2_sum, mask);
    }

    __nv_bfloat16* v_bar_out = plane_mo + (size_t)cell_flat * D;
    for (int d = tid; d < D; d += 32) {
        float sum = 0.0f;
        #pragma unroll 8
        for (int i = 0; i < 32; ++i) sum += s_buf[i * D + d];
        __nv_bfloat16 vb = __float2bfloat16(sum * (1.0f / 32.0f));
        v_bar_out[d] = vb;
        float vbf = __bfloat162float(vb);
        #pragma unroll 8
        for (int i = 0; i < 32; ++i) s_buf[i * D + d] -= vbf;
    }
    __syncwarp();

    float dv_n2 = 0.0f;
    for (int d = 0; d < D; ++d) {
        float dv = s_buf[tid * D + d];
        dv_n2 += dv * dv;
    }
    float inv_rv = 1.0f / fmaxf(sqrtf(dv_n2 * (1.0f / (float)D)), 1e-7f);
    float dot_dv_mu = 0.0f, mu2 = 0.0f;
    const float v4_pos[8] = {0.125f, 0.375f, 0.625f, 0.9375f, 1.25f, 1.625f, 2.0f, 2.75f};
    for (int d = 0; d < D; ++d) {
        float dv = s_buf[tid * D + d];
        float u = dv * inv_rv;
        int sgn = (u >= 0.0f) ? 1 : 0;
        float au = fabsf(u);
        int mag = (au >= 0.25f) + (au >= 0.50f) + (au >= 0.78125f)
                + (au >= 1.09375f) + (au >= 1.4375f) + (au >= 1.8125f) + (au >= 2.375f);
        s_c0[tid * D + d] = (uint8_t)((sgn << 3) | mag);
        float mu = sgn ? v4_pos[mag] : -v4_pos[mag];
        dot_dv_mu += dv * mu;
        mu2 += mu * mu;
    }
    s_V_out[(size_t)cell_flat * 32 + tid] = __float2half(fmaxf(0.0f, dot_dv_mu / fmaxf(mu2, 1e-7f)));

    float dv_n2_sum = dv_n2;
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) dv_n2_sum += __shfl_xor_sync(0xffffffffu, dv_n2_sum, mask);
    if (tid == 0) {
        raw_stats[(size_t)cell_flat * 3 + 0] = v_max_norm;
        raw_stats[(size_t)cell_flat * 3 + 1] = sqrtf(dv_n2_sum * (1.0f / 32.0f));
        raw_stats[(size_t)cell_flat * 3 + 2] = rho1;
        v_tot2_out[(size_t)cell_flat] = v_n2_sum * (1.0f / 32.0f);
    }
    __syncwarp();

    constexpr int D_TILES = D / 16;
    uint32_t* pv_base = plane_v + (size_t)cell_flat * (D_TILES * 2 * 32);
    #pragma unroll
    for (int dt = 0; dt < D_TILES; ++dt) {
        int d0 = dt * 16 + gid;
        int d1 = d0 + 8;
        #pragma unroll
        for (int tt = 0; tt < 2; ++tt) {
            int i0 = tt * 16 + 4 * tg;
            uint32_t lo16 = ((uint32_t)s_c0[(i0 + 0) * D + d0])
                          | (((uint32_t)s_c0[(i0 + 1) * D + d0]) << 4)
                          | (((uint32_t)s_c0[(i0 + 2) * D + d0]) << 8)
                          | (((uint32_t)s_c0[(i0 + 3) * D + d0]) << 12);
            uint32_t hi16 = ((uint32_t)s_c0[(i0 + 0) * D + d1])
                          | (((uint32_t)s_c0[(i0 + 1) * D + d1]) << 4)
                          | (((uint32_t)s_c0[(i0 + 2) * D + d1]) << 8)
                          | (((uint32_t)s_c0[(i0 + 3) * D + d1]) << 12);
            pv_base[(dt * 2 + tt) * 32 + tid] = lo16 | (hi16 << 16);
        }
    }
}

extern "C" __global__ void pack_cells_v3_d64(
    const void* kc, const void* vc, uint8_t* p1, __nv_bfloat16* mo, uint32_t* pv,
    __half* sv, uint32_t* kl, float* rs, float* vt, int C, int fp32) {
    pack_cells_v3_impl<64>(kc, vc, p1, mo, pv, sv, kl, rs, vt, C, fp32);
}
extern "C" __global__ void pack_cells_v3_d128(
    const void* kc, const void* vc, uint8_t* p1, __nv_bfloat16* mo, uint32_t* pv,
    __half* sv, uint32_t* kl, float* rs, float* vt, int C, int fp32) {
    pack_cells_v3_impl<128>(kc, vc, p1, mo, pv, sv, kl, rs, vt, C, fp32);
}
extern "C" __global__ void pack_cells_v3_d256(
    const void* kc, const void* vc, uint8_t* p1, __nv_bfloat16* mo, uint32_t* pv,
    __half* sv, uint32_t* kl, float* rs, float* vt, int C, int fp32) {
    pack_cells_v3_impl<256>(kc, vc, p1, mo, pv, sv, kl, rs, vt, C, fp32);
}

extern "C" __global__ void finalize_vref_v3(
    const float* __restrict__ raw_stats,
    const float* __restrict__ v_tot2,
    __half* __restrict__ cell_stats,
    const float* __restrict__ prev_vref_sum,
    float* __restrict__ out_vref_sum,
    const int* __restrict__ page_table,
    int H_kv, int C, int cells_per_sb, int prev_sb_cnt, int max_pages, int page_off) {
    __shared__ float sm_sb[8];
    const int bh = blockIdx.x;
    const int b = bh / H_kv;
    const int h = bh % H_kv;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int num_sb = C / cells_per_sb;
    float cum = prev_vref_sum[bh];

    for (int sb0 = 0; sb0 < num_sb; sb0 += 8) {
        const int sb = sb0 + warp_id;
        float sb_mean = 0.0f;
        if (sb < num_sb) {
            int c0 = sb * cells_per_sb;
            float val = 0.0f;
            for (int i = lane; i < cells_per_sb; i += 32) {
                val += v_tot2[(size_t)bh * C + c0 + i];
            }
            #pragma unroll
            for (int mask = 16; mask >= 1; mask >>= 1) val += __shfl_xor_sync(0xffffffffu, val, mask);
            sb_mean = val / (float)cells_per_sb;
        }
        if (lane == 0) sm_sb[warp_id] = sb_mean;
        __syncthreads();

        float cum_w = cum;
        float cum_next = cum;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float v = sm_sb[k];
            if (k <= warp_id) cum_w += v;
            cum_next += v;
        }

        if (sb < num_sb) {
            float inv_vr = 1.0f / fmaxf(sqrtf(cum_w / (float)(prev_sb_cnt + sb + 1)), 1e-6f);
            int c0 = sb * cells_per_sb;
            size_t out_base = (page_table != nullptr)
                ? (((size_t)page_table[(size_t)b * max_pages + page_off + sb] * H_kv + h) * cells_per_sb)
                : ((size_t)bh * C + c0);
            for (int i = lane; i < cells_per_sb; i += 32) {
                size_t cf = (size_t)bh * C + c0 + i;
                __half2 h01 = __halves2half2(
                    __float2half(raw_stats[cf * 3 + 0] * inv_vr),
                    __float2half(raw_stats[cf * 3 + 1] * inv_vr));
                __half2 h23 = __halves2half2(
                    __float2half(raw_stats[cf * 3 + 2]),
                    __float2half(0.0f));
                uint2 packed;
                packed.x = *reinterpret_cast<const uint32_t*>(&h01);
                packed.y = *reinterpret_cast<const uint32_t*>(&h23);
                reinterpret_cast<uint2*>(cell_stats)[out_base + i] = packed;
            }
        }
        cum = cum_next;
        __syncthreads();
    }
    if (tid == 0) out_vref_sum[bh] = cum;
}

// ============================================================================
// KERNEL 1: Fused Q/K/V Transform + Decoupled/Overlapped Exact Local + SW-Pipelined Pass-1
//   Grid: (B * H_kv, M_splits), Block: 128 (4 warps)
// ============================================================================
template <int D, bool PAGED = false>
__device__ void pass1_v3_impl(
    const __nv_bfloat16* __restrict__ q_raw,
    __nv_bfloat16* __restrict__ k_ex,
    __nv_bfloat16* __restrict__ v_ex,
    const uint8_t* __restrict__ plane_p1,
    const float* __restrict__ signs,
    const float* __restrict__ signs_q,
    const float* __restrict__ signs_k,
    const __nv_bfloat16* __restrict__ k_new_raw,
    const __nv_bfloat16* __restrict__ v_new_raw,
    const int* __restrict__ t_ex_dev,
    const int* __restrict__ page_table,
    const int* __restrict__ num_cells_per_req,
    const int* __restrict__ k_ex_slot_ids,
    __half* __restrict__ ws_q_g,
    float* __restrict__ ws_q_norm,
    float* __restrict__ ws_m_chunk,
    float* __restrict__ ws_l_chunk,
    float* __restrict__ ws_u_chunk,
    float* __restrict__ ws_m_ex,
    float* __restrict__ ws_l_ex,
    float* __restrict__ ws_o_ex,
    float4* __restrict__ ws_meta,
    uint8_t* __restrict__ ws_q_u8,
    float* __restrict__ ws_l_acc,
    float* __restrict__ ws_o_acc,
    int H_kv, int G, int C, int max_pages, int T_ex_host, int k_ex_tok_stride, int num_ex_slots,
    int M_splits, int M_far, int ex_start_split, int K_loc, int stride_m, float q_scale) {
    extern __shared__ uint8_t smem_raw[];
    constexpr int MERGE_HEADS = (D == 256) ? 2 : 4;
    float* sm_q = reinterpret_cast<float*>(smem_raw);       // [8, D] (4 KB @ D=128, 8 KB @ D=256)
    float* sm_merge = sm_q + 8 * D;                         // [MERGE_HEADS, 4, D]
    float* sm_qn = sm_merge + (MERGE_HEADS * 4) * D;        // [8]
    float* sm_ex_m = sm_qn + 8;                             // [8]
    float* sm_ex_l = sm_ex_m + 8;                           // [8]
    float* sm_wm = sm_ex_l + 8;                             // [4, 8]
    float* sm_wl = sm_wm + 32;                              // [4, 8]
    float* sm_wu = sm_wl + 32;                              // [4, 8]
    uint8_t* sm_qu8 = reinterpret_cast<uint8_t*>(sm_wu + 32); // [4, 8, 32] = 1024 B

    const int bh = blockIdx.x;
    const int b_req = bh / H_kv;
    const int h_kv = bh % H_kv;
    const int split_id = blockIdx.y;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;
    const int tg = lane & 3;
    const int T_ex = (t_ex_dev != nullptr) ? (PAGED ? t_ex_dev[b_req] : (*t_ex_dev)) : T_ex_host;
    const int C_b = PAGED ? num_cells_per_req[b_req] : C;
    const int ex_b = (PAGED && k_ex_slot_ids != nullptr) ? k_ex_slot_ids[b_req] : b_req;
    if constexpr (PAGED) {
        if (k_ex_slot_ids != nullptr && (ex_b < 0 || ex_b >= num_ex_slots)) {
            __trap();
        }
    }
    const size_t ex_bh = (size_t)ex_b * H_kv + h_kv;

    const float* sq_ptr = (signs_q != nullptr) ? (signs_q + ex_bh * D) : nullptr;
    const float* sk_ptr = (signs_k != nullptr) ? (signs_k + ex_bh * D) : nullptr;

    // Distribute striped L2 accumulator zeroing across splits 0..S_ACC-1 (16x less work per CTA vs
    // split_id==0 alone, eliminating tail straggler while STILL warming ws_o_acc into L2 right before pass2!)
    if (split_id < S_ACC) {
        const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const int o_stripe4 = (G * D) >> 2;
        for (int s = split_id; s < S_ACC; s += M_splits) {
            size_t lbase = ((size_t)bh * S_ACC + s) * G;
            if (threadIdx.x < G) ws_l_acc[lbase + threadIdx.x] = 0.0f;
            float4* o_acc4 = reinterpret_cast<float4*>(ws_o_acc + lbase * D);
            for (int idx = threadIdx.x; idx < o_stripe4; idx += 128) {
                o_acc4[idx] = z4;
            }
        }
    }

    // 1. Prologue: Fused Q transform + race-free KV append on tail exact split
    for (int g = warp_id; g < 8; g += 4) {
        if (g < G) {
            float n2 = 0.0f;
            warp_transform_fwd<D>(
                q_raw + ((size_t)bh * G + g) * D, signs, sq_ptr, stride_m, q_scale,
                sm_q + g * D, n2);
            if (lane == 0) sm_qn[g] = sqrtf(n2);
        } else {
            for (int d = lane; d < D; d += 32) sm_q[g * D + d] = 0.0f;
            if (lane == 0) sm_qn[g] = 0.0f;
        }
    }
    if (threadIdx.x < 8) {
        sm_ex_m[threadIdx.x] = -1e30f;
        sm_ex_l[threadIdx.x] = 0.0f;
    }
    const int ex_id = split_id - ex_start_split;
    if (k_new_raw != nullptr && ex_id == (K_loc - 1) && T_ex > 0) {
        if (warp_id == 0) {
            warp_transform_fwd_to_bf16<D>(
                k_new_raw + (size_t)bh * D, signs, sk_ptr, stride_m,
                k_ex + (ex_bh * k_ex_tok_stride + (T_ex - 1)) * D);
        } else if (warp_id == 1) {
            warp_transform_fwd_to_bf16<D>(
                v_new_raw + (size_t)bh * D, signs, nullptr, stride_m,
                v_ex + (ex_bh * k_ex_tok_stride + (T_ex - 1)) * D);
        }
    }
    __syncthreads();

    if (split_id == 0) {
        for (int idx = threadIdx.x; idx < 8 * D; idx += 128) {
            ws_q_g[(size_t)bh * 8 * D + idx] = __float2half(sm_q[idx]);
        }
        if (threadIdx.x < 8) ws_q_norm[(size_t)bh * 8 + threadIdx.x] = sm_qn[threadIdx.x];
    }

    // 2. All-Register Split-K Exact Sink+Local (decoupled onto dedicated splits when fitting 1 wave!)
    if (ex_id >= 0 && ex_id < K_loc && T_ex > 0) {
        int ex_s = (T_ex * ex_id) / K_loc;
        int ex_e = (T_ex * (ex_id + 1)) / K_loc;
        const __nv_bfloat16* k_bh = k_ex + ex_bh * k_ex_tok_stride * D;
        const __nv_bfloat16* v_bh = v_ex + ex_bh * k_ex_tok_stride * D;
        constexpr int PAIRS = D / 64;

        if constexpr (D == 128) {
            if (G > 4) {
                // Single-pass G=5..8 exact-local: loads k_ex/v_ex ONCE (halves exact-local DRAM/L2 traffic!)
                // Strictly statically indexed so ptxas keeps all 32 accumulators in registers (0 B stack!).
                float m0 = -1e30f, m1 = -1e30f, m2 = -1e30f, m3 = -1e30f;
                float m4 = -1e30f, m5 = -1e30f, m6 = -1e30f, m7 = -1e30f;
                float l0 = 0.f, l1 = 0.f, l2 = 0.f, l3 = 0.f;
                float l4 = 0.f, l5 = 0.f, l6 = 0.f, l7 = 0.f;
                float4 o0 = make_float4(0.f, 0.f, 0.f, 0.f), o1 = make_float4(0.f, 0.f, 0.f, 0.f);
                float4 o2 = make_float4(0.f, 0.f, 0.f, 0.f), o3 = make_float4(0.f, 0.f, 0.f, 0.f);
                float4 o4 = make_float4(0.f, 0.f, 0.f, 0.f), o5 = make_float4(0.f, 0.f, 0.f, 0.f);
                float4 o6 = make_float4(0.f, 0.f, 0.f, 0.f), o7 = make_float4(0.f, 0.f, 0.f, 0.f);
                const int d4 = 4 * lane;
                for (int t = ex_s + warp_id; t < ex_e; t += 4) {
                    uint2 ku = reinterpret_cast<const uint2*>(k_bh + (size_t)t * 128)[lane];
                    uint2 vu = reinterpret_cast<const uint2*>(v_bh + (size_t)t * 128)[lane];
                    float k0, k1, k2, k3, v0, v1, v2, v3;
                    bf16x2_to_f32x2(ku.x, k0, k1);
                    bf16x2_to_f32x2(ku.y, k2, k3);
                    bf16x2_to_f32x2(vu.x, v0, v1);
                    bf16x2_to_f32x2(vu.y, v2, v3);
                    auto upd = [&](int g_idx, float &mg, float &lg, float4 &og) {
                        float4 qv = *reinterpret_cast<const float4*>(sm_q + g_idx * 128 + d4);
                        float dot = k0 * qv.x + k1 * qv.y + k2 * qv.z + k3 * qv.w;
                        #pragma unroll
                        for (int mask = 16; mask >= 1; mask >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, mask);
                        float mn = fmaxf(mg, dot), fc = __expf(mg - mn), ww = __expf(dot - mn);
                        lg = lg * fc + ww;
                        mg = mn;
                        og.x = og.x * fc + ww * v0;
                        og.y = og.y * fc + ww * v1;
                        og.z = og.z * fc + ww * v2;
                        og.w = og.w * fc + ww * v3;
                    };
                    upd(0, m0, l0, o0); upd(1, m1, l1, o1); upd(2, m2, l2, o2); upd(3, m3, l3, o3);
                    upd(4, m4, l4, o4);
                    if (G > 5) upd(5, m5, l5, o5);
                    if (G > 6) upd(6, m6, l6, o6);
                    if (G > 7) upd(7, m7, l7, o7);
                }
                if (lane == 0) {
                    sm_wm[warp_id * 8 + 0] = m0; sm_wl[warp_id * 8 + 0] = l0;
                    sm_wm[warp_id * 8 + 1] = m1; sm_wl[warp_id * 8 + 1] = l1;
                    sm_wm[warp_id * 8 + 2] = m2; sm_wl[warp_id * 8 + 2] = l2;
                    sm_wm[warp_id * 8 + 3] = m3; sm_wl[warp_id * 8 + 3] = l3;
                    sm_wm[warp_id * 8 + 4] = m4; sm_wl[warp_id * 8 + 4] = l4;
                    if (G > 5) { sm_wm[warp_id * 8 + 5] = m5; sm_wl[warp_id * 8 + 5] = l5; }
                    if (G > 6) { sm_wm[warp_id * 8 + 6] = m6; sm_wl[warp_id * 8 + 6] = l6; }
                    if (G > 7) { sm_wm[warp_id * 8 + 7] = m7; sm_wl[warp_id * 8 + 7] = l7; }
                }
                // Merge heads 0..3
                *reinterpret_cast<float4*>(sm_merge + (0 * 4 + warp_id) * 128 + d4) = o0;
                *reinterpret_cast<float4*>(sm_merge + (1 * 4 + warp_id) * 128 + d4) = o1;
                *reinterpret_cast<float4*>(sm_merge + (2 * 4 + warp_id) * 128 + d4) = o2;
                *reinterpret_cast<float4*>(sm_merge + (3 * 4 + warp_id) * 128 + d4) = o3;
                __syncthreads();
                {
                    int g = warp_id;
                    float mw0 = sm_wm[0 * 8 + g], mw1 = sm_wm[1 * 8 + g];
                    float mw2 = sm_wm[2 * 8 + g], mw3 = sm_wm[3 * 8 + g];
                    float mg = fmaxf(fmaxf(mw0, mw1), fmaxf(mw2, mw3));
                    float fx0 = (sm_wl[0 * 8 + g] > 0.0f) ? __expf(mw0 - mg) : 0.0f;
                    float fx1 = (sm_wl[1 * 8 + g] > 0.0f) ? __expf(mw1 - mg) : 0.0f;
                    float fx2 = (sm_wl[2 * 8 + g] > 0.0f) ? __expf(mw2 - mg) : 0.0f;
                    float fx3 = (sm_wl[3 * 8 + g] > 0.0f) ? __expf(mw3 - mg) : 0.0f;
                    float lg = sm_wl[0 * 8 + g] * fx0 + sm_wl[1 * 8 + g] * fx1
                             + sm_wl[2 * 8 + g] * fx2 + sm_wl[3 * 8 + g] * fx3;
                    size_t ex_off = ((size_t)bh * K_loc + ex_id) * G + g;
                    if (lane == 0) {
                        sm_ex_m[g] = mg; sm_ex_l[g] = lg;
                        ws_m_ex[ex_off] = mg; ws_l_ex[ex_off] = lg;
                    }
                    float4* o_dst4 = reinterpret_cast<float4*>(ws_o_ex + ex_off * 128);
                    float4 a0 = *reinterpret_cast<const float4*>(sm_merge + (g * 4 + 0) * 128 + d4);
                    float4 a1 = *reinterpret_cast<const float4*>(sm_merge + (g * 4 + 1) * 128 + d4);
                    float4 a2 = *reinterpret_cast<const float4*>(sm_merge + (g * 4 + 2) * 128 + d4);
                    float4 a3 = *reinterpret_cast<const float4*>(sm_merge + (g * 4 + 3) * 128 + d4);
                    o_dst4[lane] = make_float4(
                        a0.x * fx0 + a1.x * fx1 + a2.x * fx2 + a3.x * fx3,
                        a0.y * fx0 + a1.y * fx1 + a2.y * fx2 + a3.y * fx3,
                        a0.z * fx0 + a1.z * fx1 + a2.z * fx2 + a3.z * fx3,
                        a0.w * fx0 + a1.w * fx1 + a2.w * fx2 + a3.w * fx3);
                }
                __syncthreads();
                // Merge heads 4..G-1
                *reinterpret_cast<float4*>(sm_merge + (0 * 4 + warp_id) * 128 + d4) = o4;
                if (G > 5) *reinterpret_cast<float4*>(sm_merge + (1 * 4 + warp_id) * 128 + d4) = o5;
                if (G > 6) *reinterpret_cast<float4*>(sm_merge + (2 * 4 + warp_id) * 128 + d4) = o6;
                if (G > 7) *reinterpret_cast<float4*>(sm_merge + (3 * 4 + warp_id) * 128 + d4) = o7;
                __syncthreads();
                if (warp_id < (G - 4)) {
                    int k = warp_id;
                    int g = 4 + k;
                    float mw0 = sm_wm[0 * 8 + g], mw1 = sm_wm[1 * 8 + g];
                    float mw2 = sm_wm[2 * 8 + g], mw3 = sm_wm[3 * 8 + g];
                    float mg = fmaxf(fmaxf(mw0, mw1), fmaxf(mw2, mw3));
                    float fx0 = (sm_wl[0 * 8 + g] > 0.0f) ? __expf(mw0 - mg) : 0.0f;
                    float fx1 = (sm_wl[1 * 8 + g] > 0.0f) ? __expf(mw1 - mg) : 0.0f;
                    float fx2 = (sm_wl[2 * 8 + g] > 0.0f) ? __expf(mw2 - mg) : 0.0f;
                    float fx3 = (sm_wl[3 * 8 + g] > 0.0f) ? __expf(mw3 - mg) : 0.0f;
                    float lg = sm_wl[0 * 8 + g] * fx0 + sm_wl[1 * 8 + g] * fx1
                             + sm_wl[2 * 8 + g] * fx2 + sm_wl[3 * 8 + g] * fx3;
                    size_t ex_off = ((size_t)bh * K_loc + ex_id) * G + g;
                    if (lane == 0) {
                        sm_ex_m[g] = mg; sm_ex_l[g] = lg;
                        ws_m_ex[ex_off] = mg; ws_l_ex[ex_off] = lg;
                    }
                    float4* o_dst4 = reinterpret_cast<float4*>(ws_o_ex + ex_off * 128);
                    float4 a0 = *reinterpret_cast<const float4*>(sm_merge + (k * 4 + 0) * 128 + d4);
                    float4 a1 = *reinterpret_cast<const float4*>(sm_merge + (k * 4 + 1) * 128 + d4);
                    float4 a2 = *reinterpret_cast<const float4*>(sm_merge + (k * 4 + 2) * 128 + d4);
                    float4 a3 = *reinterpret_cast<const float4*>(sm_merge + (k * 4 + 3) * 128 + d4);
                    o_dst4[lane] = make_float4(
                        a0.x * fx0 + a1.x * fx1 + a2.x * fx2 + a3.x * fx3,
                        a0.y * fx0 + a1.y * fx1 + a2.y * fx2 + a3.y * fx3,
                        a0.z * fx0 + a1.z * fx1 + a2.z * fx2 + a3.z * fx3,
                        a0.w * fx0 + a1.w * fx1 + a2.w * fx2 + a3.w * fx3);
                }
                __syncthreads();
            } else {
                // Single-pass G<=4 exact-local with 64-bit uint2 loads & 128-bit float4 o_dst stores!
                float m0 = -1e30f, m1 = -1e30f, m2 = -1e30f, m3 = -1e30f;
                float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;
                float o0[4] = {0.f, 0.f, 0.f, 0.f}, o1[4] = {0.f, 0.f, 0.f, 0.f};
                float o2[4] = {0.f, 0.f, 0.f, 0.f}, o3[4] = {0.f, 0.f, 0.f, 0.f};
                const int d4 = 4 * lane;
                float4 q0 = *reinterpret_cast<const float4*>(sm_q + 0 * 128 + d4);
                float4 q1 = (G > 1) ? *reinterpret_cast<const float4*>(sm_q + 1 * 128 + d4) : make_float4(0.f, 0.f, 0.f, 0.f);
                float4 q2 = (G > 2) ? *reinterpret_cast<const float4*>(sm_q + 2 * 128 + d4) : make_float4(0.f, 0.f, 0.f, 0.f);
                float4 q3 = (G > 3) ? *reinterpret_cast<const float4*>(sm_q + 3 * 128 + d4) : make_float4(0.f, 0.f, 0.f, 0.f);

                for (int t = ex_s + warp_id; t < ex_e; t += 4) {
                    uint2 ku = reinterpret_cast<const uint2*>(k_bh + (size_t)t * 128)[lane];
                    uint2 vu = reinterpret_cast<const uint2*>(v_bh + (size_t)t * 128)[lane];
                    float k0, k1, k2, k3, v0, v1, v2, v3;
                    bf16x2_to_f32x2(ku.x, k0, k1);
                    bf16x2_to_f32x2(ku.y, k2, k3);
                    bf16x2_to_f32x2(vu.x, v0, v1);
                    bf16x2_to_f32x2(vu.y, v2, v3);
                    float d0 = k0 * q0.x + k1 * q0.y + k2 * q0.z + k3 * q0.w;
                    float d1 = k0 * q1.x + k1 * q1.y + k2 * q1.z + k3 * q1.w;
                    float d2 = k0 * q2.x + k1 * q2.y + k2 * q2.z + k3 * q2.w;
                    float d3 = k0 * q3.x + k1 * q3.y + k2 * q3.z + k3 * q3.w;
                    #pragma unroll
                    for (int mask = 16; mask >= 1; mask >>= 1) {
                        d0 += __shfl_xor_sync(0xffffffffu, d0, mask);
                        d1 += __shfl_xor_sync(0xffffffffu, d1, mask);
                        d2 += __shfl_xor_sync(0xffffffffu, d2, mask);
                        d3 += __shfl_xor_sync(0xffffffffu, d3, mask);
                    }
                    float mn0 = fmaxf(m0, d0), f0 = __expf(m0 - mn0), w0 = __expf(d0 - mn0);
                    l0 = l0 * f0 + w0; m0 = mn0;
                    float mn1 = fmaxf(m1, d1), f1 = __expf(m1 - mn1), w1 = __expf(d1 - mn1);
                    l1 = l1 * f1 + w1; m1 = mn1;
                    float mn2 = fmaxf(m2, d2), f2 = __expf(m2 - mn2), w2 = __expf(d2 - mn2);
                    l2 = l2 * f2 + w2; m2 = mn2;
                    float mn3 = fmaxf(m3, d3), f3 = __expf(m3 - mn3), w3 = __expf(d3 - mn3);
                    l3 = l3 * f3 + w3; m3 = mn3;
                    o0[0] = o0[0] * f0 + w0 * v0; o0[1] = o0[1] * f0 + w0 * v1; o0[2] = o0[2] * f0 + w0 * v2; o0[3] = o0[3] * f0 + w0 * v3;
                    o1[0] = o1[0] * f1 + w1 * v0; o1[1] = o1[1] * f1 + w1 * v1; o1[2] = o1[2] * f1 + w1 * v2; o1[3] = o1[3] * f1 + w1 * v3;
                    o2[0] = o2[0] * f2 + w2 * v0; o2[1] = o2[1] * f2 + w2 * v1; o2[2] = o2[2] * f2 + w2 * v2; o2[3] = o2[3] * f2 + w2 * v3;
                    o3[0] = o3[0] * f3 + w3 * v0; o3[1] = o3[1] * f3 + w3 * v1; o3[2] = o3[2] * f3 + w3 * v2; o3[3] = o3[3] * f3 + w3 * v3;
                }
                if (lane == 0) {
                    sm_wm[warp_id * 8 + 0] = m0; sm_wl[warp_id * 8 + 0] = l0;
                    if (G > 1) { sm_wm[warp_id * 8 + 1] = m1; sm_wl[warp_id * 8 + 1] = l1; }
                    if (G > 2) { sm_wm[warp_id * 8 + 2] = m2; sm_wl[warp_id * 8 + 2] = l2; }
                    if (G > 3) { sm_wm[warp_id * 8 + 3] = m3; sm_wl[warp_id * 8 + 3] = l3; }
                }
                *reinterpret_cast<float4*>(sm_merge + (0 * 4 + warp_id) * 128 + d4) = make_float4(o0[0], o0[1], o0[2], o0[3]);
                *reinterpret_cast<float4*>(sm_merge + (1 * 4 + warp_id) * 128 + d4) = make_float4(o1[0], o1[1], o1[2], o1[3]);
                *reinterpret_cast<float4*>(sm_merge + (2 * 4 + warp_id) * 128 + d4) = make_float4(o2[0], o2[1], o2[2], o2[3]);
                *reinterpret_cast<float4*>(sm_merge + (3 * 4 + warp_id) * 128 + d4) = make_float4(o3[0], o3[1], o3[2], o3[3]);
                __syncthreads();
                if (warp_id < G) {
                    int g = warp_id;
                    float mw0 = sm_wm[0 * 8 + g], mw1 = sm_wm[1 * 8 + g];
                    float mw2 = sm_wm[2 * 8 + g], mw3 = sm_wm[3 * 8 + g];
                    float mg = fmaxf(fmaxf(mw0, mw1), fmaxf(mw2, mw3));
                    float fx0 = (sm_wl[0 * 8 + g] > 0.0f) ? __expf(mw0 - mg) : 0.0f;
                    float fx1 = (sm_wl[1 * 8 + g] > 0.0f) ? __expf(mw1 - mg) : 0.0f;
                    float fx2 = (sm_wl[2 * 8 + g] > 0.0f) ? __expf(mw2 - mg) : 0.0f;
                    float fx3 = (sm_wl[3 * 8 + g] > 0.0f) ? __expf(mw3 - mg) : 0.0f;
                    float lg = sm_wl[0 * 8 + g] * fx0 + sm_wl[1 * 8 + g] * fx1
                             + sm_wl[2 * 8 + g] * fx2 + sm_wl[3 * 8 + g] * fx3;
                    size_t ex_off = ((size_t)bh * K_loc + ex_id) * G + g;
                    if (lane == 0) {
                        sm_ex_m[g] = mg; sm_ex_l[g] = lg;
                        ws_m_ex[ex_off] = mg; ws_l_ex[ex_off] = lg;
                    }
                    float4* o_dst4 = reinterpret_cast<float4*>(ws_o_ex + ex_off * 128);
                    float4 a0 = *reinterpret_cast<const float4*>(sm_merge + (g * 4 + 0) * 128 + d4);
                    float4 a1 = *reinterpret_cast<const float4*>(sm_merge + (g * 4 + 1) * 128 + d4);
                    float4 a2 = *reinterpret_cast<const float4*>(sm_merge + (g * 4 + 2) * 128 + d4);
                    float4 a3 = *reinterpret_cast<const float4*>(sm_merge + (g * 4 + 3) * 128 + d4);
                    o_dst4[lane] = make_float4(
                        a0.x * fx0 + a1.x * fx1 + a2.x * fx2 + a3.x * fx3,
                        a0.y * fx0 + a1.y * fx1 + a2.y * fx2 + a3.y * fx3,
                        a0.z * fx0 + a1.z * fx1 + a2.z * fx2 + a3.z * fx3,
                        a0.w * fx0 + a1.w * fx1 + a2.w * fx2 + a3.w * fx3);
                }
                __syncthreads();
            }
        } else {
        for (int g_base = 0; g_base < G; g_base += 4) {
            float m0 = -1e30f, m1 = -1e30f, m2 = -1e30f, m3 = -1e30f;
            float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;
            float o0[2 * PAIRS], o1[2 * PAIRS], o2[2 * PAIRS], o3[2 * PAIRS];
            float q0[2 * PAIRS], q1[2 * PAIRS], q2[2 * PAIRS], q3[2 * PAIRS];
            int n_g = min(4, G - g_base);
            #pragma unroll
            for (int p = 0; p < PAIRS; ++p) {
                int d = p * 64 + 2 * lane;
                o0[2 * p] = o0[2 * p + 1] = 0.0f;
                o1[2 * p] = o1[2 * p + 1] = 0.0f;
                o2[2 * p] = o2[2 * p + 1] = 0.0f;
                o3[2 * p] = o3[2 * p + 1] = 0.0f;
                q0[2 * p] = sm_q[(g_base + 0) * D + d]; q0[2 * p + 1] = sm_q[(g_base + 0) * D + d + 1];
                q1[2 * p] = (n_g > 1) ? sm_q[(g_base + 1) * D + d] : 0.0f;
                q1[2 * p + 1] = (n_g > 1) ? sm_q[(g_base + 1) * D + d + 1] : 0.0f;
                q2[2 * p] = (n_g > 2) ? sm_q[(g_base + 2) * D + d] : 0.0f;
                q2[2 * p + 1] = (n_g > 2) ? sm_q[(g_base + 2) * D + d + 1] : 0.0f;
                q3[2 * p] = (n_g > 3) ? sm_q[(g_base + 3) * D + d] : 0.0f;
                q3[2 * p + 1] = (n_g > 3) ? sm_q[(g_base + 3) * D + d + 1] : 0.0f;
            }

            for (int t = ex_s + warp_id; t < ex_e; t += 4) {
                const uint32_t* kt32 = reinterpret_cast<const uint32_t*>(k_bh + (size_t)t * D);
                const uint32_t* vt32 = reinterpret_cast<const uint32_t*>(v_bh + (size_t)t * D);
                float kv[2 * PAIRS], vv[2 * PAIRS];
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                #pragma unroll
                for (int p = 0; p < PAIRS; ++p) {
                    bf16x2_to_f32x2(kt32[p * 32 + lane], kv[2 * p], kv[2 * p + 1]);
                    bf16x2_to_f32x2(vt32[p * 32 + lane], vv[2 * p], vv[2 * p + 1]);
                    d0 += kv[2 * p] * q0[2 * p] + kv[2 * p + 1] * q0[2 * p + 1];
                    d1 += kv[2 * p] * q1[2 * p] + kv[2 * p + 1] * q1[2 * p + 1];
                    d2 += kv[2 * p] * q2[2 * p] + kv[2 * p + 1] * q2[2 * p + 1];
                    d3 += kv[2 * p] * q3[2 * p] + kv[2 * p + 1] * q3[2 * p + 1];
                }
                #pragma unroll
                for (int mask = 16; mask >= 1; mask >>= 1) {
                    d0 += __shfl_xor_sync(0xffffffffu, d0, mask);
                    d1 += __shfl_xor_sync(0xffffffffu, d1, mask);
                    d2 += __shfl_xor_sync(0xffffffffu, d2, mask);
                    d3 += __shfl_xor_sync(0xffffffffu, d3, mask);
                }
                float mn0 = fmaxf(m0, d0), f0 = __expf(m0 - mn0), w0 = __expf(d0 - mn0);
                l0 = l0 * f0 + w0; m0 = mn0;
                float mn1 = fmaxf(m1, d1), f1 = __expf(m1 - mn1), w1 = __expf(d1 - mn1);
                l1 = l1 * f1 + w1; m1 = mn1;
                float mn2 = fmaxf(m2, d2), f2 = __expf(m2 - mn2), w2 = __expf(d2 - mn2);
                l2 = l2 * f2 + w2; m2 = mn2;
                float mn3 = fmaxf(m3, d3), f3 = __expf(m3 - mn3), w3 = __expf(d3 - mn3);
                l3 = l3 * f3 + w3; m3 = mn3;
                #pragma unroll
                for (int e = 0; e < 2 * PAIRS; ++e) {
                    o0[e] = o0[e] * f0 + w0 * vv[e];
                    o1[e] = o1[e] * f1 + w1 * vv[e];
                    o2[e] = o2[e] * f2 + w2 * vv[e];
                    o3[e] = o3[e] * f3 + w3 * vv[e];
                }
            }
            if (lane == 0) {
                sm_wm[warp_id * 8 + g_base + 0] = m0; sm_wl[warp_id * 8 + g_base + 0] = l0;
                if (n_g > 1) { sm_wm[warp_id * 8 + g_base + 1] = m1; sm_wl[warp_id * 8 + g_base + 1] = l1; }
                if (n_g > 2) { sm_wm[warp_id * 8 + g_base + 2] = m2; sm_wl[warp_id * 8 + g_base + 2] = l2; }
                if (n_g > 3) { sm_wm[warp_id * 8 + g_base + 3] = m3; sm_wl[warp_id * 8 + g_base + 3] = l3; }
            }
            if constexpr (MERGE_HEADS == 4) {
                #pragma unroll
                for (int p = 0; p < PAIRS; ++p) {
                    int d = p * 64 + 2 * lane;
                    sm_merge[(0 * 4 + warp_id) * D + d] = o0[2 * p]; sm_merge[(0 * 4 + warp_id) * D + d + 1] = o0[2 * p + 1];
                    sm_merge[(1 * 4 + warp_id) * D + d] = o1[2 * p]; sm_merge[(1 * 4 + warp_id) * D + d + 1] = o1[2 * p + 1];
                    sm_merge[(2 * 4 + warp_id) * D + d] = o2[2 * p]; sm_merge[(2 * 4 + warp_id) * D + d + 1] = o2[2 * p + 1];
                    sm_merge[(3 * 4 + warp_id) * D + d] = o3[2 * p]; sm_merge[(3 * 4 + warp_id) * D + d + 1] = o3[2 * p + 1];
                }
                __syncthreads();

                if (warp_id < n_g) {
                    int k = warp_id;
                    int g = g_base + k;
                    float mw0 = sm_wm[0 * 8 + g], mw1 = sm_wm[1 * 8 + g];
                    float mw2 = sm_wm[2 * 8 + g], mw3 = sm_wm[3 * 8 + g];
                    float mg = fmaxf(fmaxf(mw0, mw1), fmaxf(mw2, mw3));
                    float fx0 = (sm_wl[0 * 8 + g] > 0.0f) ? __expf(mw0 - mg) : 0.0f;
                    float fx1 = (sm_wl[1 * 8 + g] > 0.0f) ? __expf(mw1 - mg) : 0.0f;
                    float fx2 = (sm_wl[2 * 8 + g] > 0.0f) ? __expf(mw2 - mg) : 0.0f;
                    float fx3 = (sm_wl[3 * 8 + g] > 0.0f) ? __expf(mw3 - mg) : 0.0f;
                    float lg = sm_wl[0 * 8 + g] * fx0 + sm_wl[1 * 8 + g] * fx1
                             + sm_wl[2 * 8 + g] * fx2 + sm_wl[3 * 8 + g] * fx3;
                    size_t ex_off = ((size_t)bh * K_loc + ex_id) * G + g;
                    if (lane == 0) {
                        sm_ex_m[g] = mg; sm_ex_l[g] = lg;
                        ws_m_ex[ex_off] = mg; ws_l_ex[ex_off] = lg;
                    }
                    float* o_dst = ws_o_ex + ex_off * D;
                    for (int d = lane; d < D; d += 32) {
                        o_dst[d] = sm_merge[(k * 4 + 0) * D + d] * fx0
                                 + sm_merge[(k * 4 + 1) * D + d] * fx1
                                 + sm_merge[(k * 4 + 2) * D + d] * fx2
                                 + sm_merge[(k * 4 + 3) * D + d] * fx3;
                    }
                }
                __syncthreads();
            } else {
                for (int sub = 0; sub < 4; sub += 2) {
                    if (sub >= n_g) break;
                    #pragma unroll
                    for (int p = 0; p < PAIRS; ++p) {
                        int d = p * 64 + 2 * lane;
                        sm_merge[(0 * 4 + warp_id) * D + d] = (sub == 0) ? o0[2 * p] : o2[2 * p];
                        sm_merge[(0 * 4 + warp_id) * D + d + 1] = (sub == 0) ? o0[2 * p + 1] : o2[2 * p + 1];
                        sm_merge[(1 * 4 + warp_id) * D + d] = (sub == 0) ? o1[2 * p] : o3[2 * p];
                        sm_merge[(1 * 4 + warp_id) * D + d + 1] = (sub == 0) ? o1[2 * p + 1] : o3[2 * p + 1];
                    }
                    __syncthreads();
                    int n_sub = min(2, n_g - sub);
                    if (warp_id < n_sub) {
                        int k = warp_id;
                        int g = g_base + sub + k;
                        float mw0 = sm_wm[0 * 8 + g], mw1 = sm_wm[1 * 8 + g];
                        float mw2 = sm_wm[2 * 8 + g], mw3 = sm_wm[3 * 8 + g];
                        float mg = fmaxf(fmaxf(mw0, mw1), fmaxf(mw2, mw3));
                        float fx0 = (sm_wl[0 * 8 + g] > 0.0f) ? __expf(mw0 - mg) : 0.0f;
                        float fx1 = (sm_wl[1 * 8 + g] > 0.0f) ? __expf(mw1 - mg) : 0.0f;
                        float fx2 = (sm_wl[2 * 8 + g] > 0.0f) ? __expf(mw2 - mg) : 0.0f;
                        float fx3 = (sm_wl[3 * 8 + g] > 0.0f) ? __expf(mw3 - mg) : 0.0f;
                        float lg = sm_wl[0 * 8 + g] * fx0 + sm_wl[1 * 8 + g] * fx1
                                 + sm_wl[2 * 8 + g] * fx2 + sm_wl[3 * 8 + g] * fx3;
                        size_t ex_off = ((size_t)bh * K_loc + ex_id) * G + g;
                        if (lane == 0) {
                            sm_ex_m[g] = mg; sm_ex_l[g] = lg;
                            ws_m_ex[ex_off] = mg; ws_l_ex[ex_off] = lg;
                        }
                        float* o_dst = ws_o_ex + ex_off * D;
                        for (int d = lane; d < D; d += 32) {
                            o_dst[d] = sm_merge[(k * 4 + 0) * D + d] * fx0
                                     + sm_merge[(k * 4 + 1) * D + d] * fx1
                                     + sm_merge[(k * 4 + 2) * D + d] * fx2
                                     + sm_merge[(k * 4 + 3) * D + d] * fx3;
                        }
                    }
                    __syncthreads();
                }
            }
        }
        }
    } else if (ex_id >= 0 && ex_id < K_loc && threadIdx.x < G) {
        size_t ex_off = ((size_t)bh * K_loc + ex_id) * G + threadIdx.x;
        ws_m_ex[ex_off] = -1e30f;
        ws_l_ex[ex_off] = 0.0f;
    }

    const int g0 = 2 * tg;
    const int g1 = g0 + 1;
    const float qn0 = sm_qn[g0];
    const float qn1 = sm_qn[g1];
    float m_far0 = -1e30f, l_far0 = 0.0f, u_far0 = -1e30f;
    float m_far1 = -1e30f, l_far1 = 0.0f, u_far1 = -1e30f;

    // 3. Strided 4-Cell Round-Robin Far Pass-1 Loop (ONLY on splits 0 .. M_far-1!)
    if (split_id < M_far && split_id * 4 < C_b) {
        constexpr int K_TILES = D / 32;
        uint32_t B_q[K_TILES][2][2];
        const float* q_gid = sm_q + gid * D;
        #pragma unroll
        for (int kt = 0; kt < K_TILES; ++kt) {
            int kb0 = kt * 32 + 4 * tg;
            int kb1 = kb0 + 16;
            B_q[kt][0][0] = pack_half2_u32(q_gid[kb0 + 0], q_gid[kb0 + 1]);
            B_q[kt][0][1] = pack_half2_u32(q_gid[kb0 + 2], q_gid[kb0 + 3]);
            B_q[kt][1][0] = pack_half2_u32(q_gid[kb1 + 0], q_gid[kb1 + 1]);
            B_q[kt][1][1] = pack_half2_u32(q_gid[kb1 + 2], q_gid[kb1 + 3]);
        }

        constexpr int P1_STRIDE = 2 * D + 8 * D + 64 + 64;
        constexpr int PAIRS = D / 64;
        uint8_t* my_qu8_sm = sm_qu8 + warp_id * 256;
        // Retain k_msb in L2 for Pass-2 Tier-2 reuse ONLY when total k_msb footprint fits comfortably
        // inside L2 (<= 72 MiB), preventing L2 workspace eviction at huge batch / >= 64K B=16.
        const bool cache_kmsb = ((size_t)gridDim.x * (size_t)C * (size_t)(8 * D)) <= (72ULL << 20);

        for (int base = split_id * 4; base < C_b; base += M_far * 4) {
            int c = base + warp_id;
            if (c >= C_b) break;

            const size_t cf = (size_t)bh * C + c;
            size_t phys_cf = cf;
            if constexpr (PAGED) {
                int pp = page_table[(size_t)b_req * max_pages + (c >> 4)];
                phys_cf = ((size_t)pp * H_kv + h_kv) * 16 + (c & 15);
            }
            const uint8_t* p1 = plane_p1 + phys_cf * P1_STRIDE;
            const uint32_t* k_bar32 = reinterpret_cast<const uint32_t*>(p1);
            const uint32_t* k_msb = reinterpret_cast<const uint32_t*>(p1 + 2 * D);
            const __half* s_K = reinterpret_cast<const __half*>(p1 + 10 * D);
            const __half* k_err = reinterpret_cast<const __half*>(p1 + 10 * D + 64);

            uint32_t w_pref0 = cache_kmsb ? k_msb[lane] : ld_cs_u32(k_msb + lane);
            uint32_t w_pref1 = cache_kmsb ? k_msb[32 + lane] : ld_cs_u32(k_msb + 32 + lane);

            float kb_v[2 * PAIRS];
            if constexpr (D == 128) {
                uint2 u2 = ld_cs_u32x2(reinterpret_cast<const uint2*>(k_bar32) + lane);
                bf16x2_to_f32x2(u2.x, kb_v[0], kb_v[1]);
                bf16x2_to_f32x2(u2.y, kb_v[2], kb_v[3]);
            } else {
                #pragma unroll
                for (int p = 0; p < PAIRS; ++p) {
                    bf16x2_to_f32x2(ld_cs_u32(k_bar32 + p * 32 + lane), kb_v[2 * p], kb_v[2 * p + 1]);
                }
            }
            float sc_g0 = 0.0f, sc_g1 = 0.0f;
            if constexpr (D == 128) {
                int d4 = 4 * lane;
                for (int g = 0; g < G; ++g) {
                    const float* qg = sm_q + g * 128 + d4;
                    float dot = kb_v[0] * qg[0] + kb_v[1] * qg[1] + kb_v[2] * qg[2] + kb_v[3] * qg[3];
                    #pragma unroll
                    for (int mask = 16; mask >= 1; mask >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, mask);
                    if (g == g0) sc_g0 = dot;
                    if (g == g1) sc_g1 = dot;
                }
            } else {
                for (int g = 0; g < G; ++g) {
                    float dot = 0.0f;
                    #pragma unroll
                    for (int p = 0; p < PAIRS; ++p) {
                        int d = p * 64 + 2 * lane;
                        dot += kb_v[2 * p] * sm_q[g * D + d] + kb_v[2 * p + 1] * sm_q[g * D + d + 1];
                    }
                    #pragma unroll
                    for (int mask = 16; mask >= 1; mask >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, mask);
                    if (g == g0) sc_g0 = dot;
                    if (g == g1) sc_g1 = dot;
                }
            }

            float st00, st01, st02, st03;
            float st10, st11, st12, st13;
            float u_g0 = -1e30f, u_g1 = -1e30f;

            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                #pragma unroll
                for (int kt = 0; kt < K_TILES; ++kt) {
                    uint32_t w = w_pref0;
                    w_pref0 = w_pref1;
                    int next2 = mt * K_TILES + kt + 2;
                    if (next2 < 2 * K_TILES) {
                        w_pref1 = cache_kmsb ? k_msb[next2 * 32 + lane] : ld_cs_u32(k_msb + next2 * 32 + lane);
                    }
                    uint32_t a0 = __byte_perm(K_MSB_FP8_LUT, 0u,  w        & 0x3333u);
                    uint32_t a1 = __byte_perm(K_MSB_FP8_LUT, 0u, (w >>  2) & 0x3333u);
                    uint32_t a2 = __byte_perm(K_MSB_FP8_LUT, 0u, (w >> 16) & 0x3333u);
                    uint32_t a3 = __byte_perm(K_MSB_FP8_LUT, 0u, (w >> 18) & 0x3333u);
                    mma_m16n8k16_f16(
                        d0, d1, d2, d3,
                        cvt_e4m3x2_to_f16x2((uint16_t)(a0 & 0xFFFFu)),
                        cvt_e4m3x2_to_f16x2((uint16_t)(a1 & 0xFFFFu)),
                        cvt_e4m3x2_to_f16x2((uint16_t)(a0 >> 16)),
                        cvt_e4m3x2_to_f16x2((uint16_t)(a1 >> 16)),
                        B_q[kt][0][0], B_q[kt][0][1]);
                    mma_m16n8k16_f16(
                        d0, d1, d2, d3,
                        cvt_e4m3x2_to_f16x2((uint16_t)(a2 & 0xFFFFu)),
                        cvt_e4m3x2_to_f16x2((uint16_t)(a3 & 0xFFFFu)),
                        cvt_e4m3x2_to_f16x2((uint16_t)(a2 >> 16)),
                        cvt_e4m3x2_to_f16x2((uint16_t)(a3 >> 16)),
                        B_q[kt][1][0], B_q[kt][1][1]);
                }
                int tok0 = mt * 16 + gid;
                int tok1 = tok0 + 8;
                float sk0 = __half2float(s_K[tok0]);
                float sk1 = __half2float(s_K[tok1]);
                float ke0 = __half2float(k_err[tok0]);
                float ke1 = __half2float(k_err[tok1]);

                float s00 = sc_g0 + d0 * sk0;
                float s01 = sc_g1 + d1 * sk0;
                float s10 = sc_g0 + d2 * sk1;
                float s11 = sc_g1 + d3 * sk1;
                float sig00 = qn0 * ke0, sig01 = qn1 * ke0;
                float sig10 = qn0 * ke1, sig11 = qn1 * ke1;

                float t0 = s00 + fminf(0.5f * sig00 * sig00, 1.0f);
                float t1 = s10 + fminf(0.5f * sig10 * sig10, 1.0f);
                float t2 = s01 + fminf(0.5f * sig01 * sig01, 1.0f);
                float t3 = s11 + fminf(0.5f * sig11 * sig11, 1.0f);
                if (mt == 0) { st00 = t0; st01 = t1; st10 = t2; st11 = t3; }
                else         { st02 = t0; st03 = t1; st12 = t2; st13 = t3; }

                u_g0 = fmaxf(u_g0, fmaxf(s00 + 3.5f * sig00, s10 + 3.5f * sig10));
                u_g1 = fmaxf(u_g1, fmaxf(s01 + 3.5f * sig01, s11 + 3.5f * sig11));
            }

            float mc0 = fmaxf(fmaxf(st00, st01), fmaxf(st02, st03));
            float mc1 = fmaxf(fmaxf(st10, st11), fmaxf(st12, st13));
            #pragma unroll
            for (int mask = 4; mask <= 16; mask <<= 1) {
                mc0 = fmaxf(mc0, __shfl_xor_sync(0xffffffffu, mc0, mask));
                mc1 = fmaxf(mc1, __shfl_xor_sync(0xffffffffu, mc1, mask));
                u_g0 = fmaxf(u_g0, __shfl_xor_sync(0xffffffffu, u_g0, mask));
                u_g1 = fmaxf(u_g1, __shfl_xor_sync(0xffffffffu, u_g1, mask));
            }
            float e00 = __expf(st00 - mc0), e01 = __expf(st01 - mc0);
            float e02 = __expf(st02 - mc0), e03 = __expf(st03 - mc0);
            float e10 = __expf(st10 - mc1), e11 = __expf(st11 - mc1);
            float e12 = __expf(st12 - mc1), e13 = __expf(st13 - mc1);

            float sum0 = e00 + e01 + e02 + e03;
            float sum1 = e10 + e11 + e12 + e13;
            float sq0 = e00 * e00 + e01 * e01 + e02 * e02 + e03 * e03;
            float sq1 = e10 * e10 + e11 * e11 + e12 * e12 + e13 * e13;
            #pragma unroll
            for (int mask = 4; mask <= 16; mask <<= 1) {
                sum0 += __shfl_xor_sync(0xffffffffu, sum0, mask);
                sum1 += __shfl_xor_sync(0xffffffffu, sum1, mask);
                sq0  += __shfl_xor_sync(0xffffffffu, sq0, mask);
                sq1  += __shfl_xor_sync(0xffffffffu, sq1, mask);
            }
            float inv_s0 = 1.0f / fmaxf(sum0, 1e-30f);
            float inv_s1 = 1.0f / fmaxf(sum1, 1e-30f);
            float ell0 = mc0 + __logf(fmaxf(sum0, 1e-30f));
            float ell1 = mc1 + __logf(fmaxf(sum1, 1e-30f));
            float d2_0 = fmaxf(32.0f * sq0 * (inv_s0 * inv_s0) - 1.0f, 0.0f);
            float d2_1 = fmaxf(32.0f * sq1 * (inv_s1 * inv_s1) - 1.0f, 0.0f);

            if (g0 < G) {
                my_qu8_sm[g0 * 32 + gid +  0] = (uint8_t)__float2uint_rn(255.0f * e00);
                my_qu8_sm[g0 * 32 + gid +  8] = (uint8_t)__float2uint_rn(255.0f * e01);
                my_qu8_sm[g0 * 32 + gid + 16] = (uint8_t)__float2uint_rn(255.0f * e02);
                my_qu8_sm[g0 * 32 + gid + 24] = (uint8_t)__float2uint_rn(255.0f * e03);
            }
            if (g1 < G) {
                my_qu8_sm[g1 * 32 + gid +  0] = (uint8_t)__float2uint_rn(255.0f * e10);
                my_qu8_sm[g1 * 32 + gid +  8] = (uint8_t)__float2uint_rn(255.0f * e11);
                my_qu8_sm[g1 * 32 + gid + 16] = (uint8_t)__float2uint_rn(255.0f * e12);
                my_qu8_sm[g1 * 32 + gid + 24] = (uint8_t)__float2uint_rn(255.0f * e13);
            }
            __syncwarp();

            uint32_t* qu8_dst32 = reinterpret_cast<uint32_t*>(ws_q_u8 + cf * (size_t)G * 32);
            const uint32_t* qu8_src32 = reinterpret_cast<const uint32_t*>(my_qu8_sm);
            if (lane < G * 8) qu8_dst32[lane] = qu8_src32[lane];
            if (G > 4 && (32 + lane) < G * 8) qu8_dst32[32 + lane] = qu8_src32[32 + lane];

            if (gid == 0) {
                if (g0 < G) {
                    // Store exact <q_g, k_bar_c> in .w (zero extra bytes -> eliminates Tier-2 k_bar_c reload!)
                    ws_meta[cf * G + g0] = make_float4(ell0, u_g0, __half2float(__float2half(d2_0)), sc_g0);
                    float mn0 = fmaxf(m_far0, ell0);
                    l_far0 = l_far0 * __expf(m_far0 - mn0) + __expf(ell0 - mn0);
                    m_far0 = mn0;
                    u_far0 = fmaxf(u_far0, u_g0);
                }
                if (g1 < G) {
                    ws_meta[cf * G + g1] = make_float4(ell1, u_g1, __half2float(__float2half(d2_1)), sc_g1);
                    float mn1 = fmaxf(m_far1, ell1);
                    l_far1 = l_far1 * __expf(m_far1 - mn1) + __expf(ell1 - mn1);
                    m_far1 = mn1;
                    u_far1 = fmaxf(u_far1, u_g1);
                }
            }
        }
    }

    if (gid == 0) {
        sm_wm[warp_id * 8 + g0] = m_far0; sm_wl[warp_id * 8 + g0] = l_far0; sm_wu[warp_id * 8 + g0] = u_far0;
        sm_wm[warp_id * 8 + g1] = m_far1; sm_wl[warp_id * 8 + g1] = l_far1; sm_wu[warp_id * 8 + g1] = u_far1;
    }
    __syncthreads();

    if (threadIdx.x < G) {
        int g = threadIdx.x;
        float mg = sm_ex_m[g];
        float lg = sm_ex_l[g];
        float ug = mg;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            float mw = sm_wm[w * 8 + g];
            float lw = sm_wl[w * 8 + g];
            ug = fmaxf(ug, sm_wu[w * 8 + g]);
            if (lw > 0.0f) {
                float mn = fmaxf(mg, mw);
                lg = lg * __expf(mg - mn) + lw * __expf(mw - mn);
                mg = mn;
            }
        }
        size_t ch_off = ((size_t)bh * G + g) * M_splits + split_id;
        ws_m_chunk[ch_off] = mg;
        ws_l_chunk[ch_off] = lg;
        ws_u_chunk[ch_off] = ug;
    }
}

extern "C" __global__ __launch_bounds__(128, 5) void pass1_v3_d64(
    const __nv_bfloat16* q, __nv_bfloat16* kex, __nv_bfloat16* vex, const uint8_t* p1,
    const float* sg, const float* sq, const float* sk, const __nv_bfloat16* kn, const __nv_bfloat16* vn, const int* td,
    __half* qg, float* qn, float* mc, float* lc, float* uc, float* mex, float* lex, float* oex,
    float4* meta, uint8_t* qu8, float* lacc, float* oacc,
    int H_kv, int G, int C, int T_ex, int ks, int Ms, int Mf, int exs, int Kl, int sm, float qsc) {
    pass1_v3_impl<64, false>(q, kex, vex, p1, sg, sq, sk, kn, vn, td, nullptr, nullptr, nullptr, qg, qn, mc, lc, uc, mex, lex, oex, meta, qu8, lacc, oacc, H_kv, G, C, 0, T_ex, ks, 0, Ms, Mf, exs, Kl, sm, qsc);
}
extern "C" __global__ __launch_bounds__(128, 5) void pass1_v3_d128(
    const __nv_bfloat16* q, __nv_bfloat16* kex, __nv_bfloat16* vex, const uint8_t* p1,
    const float* sg, const float* sq, const float* sk, const __nv_bfloat16* kn, const __nv_bfloat16* vn, const int* td,
    __half* qg, float* qn, float* mc, float* lc, float* uc, float* mex, float* lex, float* oex,
    float4* meta, uint8_t* qu8, float* lacc, float* oacc,
    int H_kv, int G, int C, int T_ex, int ks, int Ms, int Mf, int exs, int Kl, int sm, float qsc) {
    pass1_v3_impl<128, false>(q, kex, vex, p1, sg, sq, sk, kn, vn, td, nullptr, nullptr, nullptr, qg, qn, mc, lc, uc, mex, lex, oex, meta, qu8, lacc, oacc, H_kv, G, C, 0, T_ex, ks, 0, Ms, Mf, exs, Kl, sm, qsc);
}
extern "C" __global__ __launch_bounds__(128, 4) void pass1_v3_d256(
    const __nv_bfloat16* q, __nv_bfloat16* kex, __nv_bfloat16* vex, const uint8_t* p1,
    const float* sg, const float* sq, const float* sk, const __nv_bfloat16* kn, const __nv_bfloat16* vn, const int* td,
    __half* qg, float* qn, float* mc, float* lc, float* uc, float* mex, float* lex, float* oex,
    float4* meta, uint8_t* qu8, float* lacc, float* oacc,
    int H_kv, int G, int C, int T_ex, int ks, int Ms, int Mf, int exs, int Kl, int sm, float qsc) {
    pass1_v3_impl<256, false>(q, kex, vex, p1, sg, sq, sk, kn, vn, td, nullptr, nullptr, nullptr, qg, qn, mc, lc, uc, mex, lex, oex, meta, qu8, lacc, oacc, H_kv, G, C, 0, T_ex, ks, 0, Ms, Mf, exs, Kl, sm, qsc);
}

extern "C" __global__ __launch_bounds__(128, 5) void pass1_paged_v3_d64(
    const __nv_bfloat16* q, __nv_bfloat16* kex, __nv_bfloat16* vex, const uint8_t* p1,
    const float* sg, const float* sq, const float* sk, const __nv_bfloat16* kn, const __nv_bfloat16* vn,
    const int* td, const int* pt, const int* nc, const int* exsl,
    __half* qg, float* qn, float* mc, float* lc, float* uc, float* mex, float* lex, float* oex,
    float4* meta, uint8_t* qu8, float* lacc, float* oacc,
    int H_kv, int G, int C, int mp, int T_ex, int ks, int nes, int Ms, int Mf, int exs, int Kl, int sm, float qsc) {
    pass1_v3_impl<64, true>(q, kex, vex, p1, sg, sq, sk, kn, vn, td, pt, nc, exsl, qg, qn, mc, lc, uc, mex, lex, oex, meta, qu8, lacc, oacc, H_kv, G, C, mp, T_ex, ks, nes, Ms, Mf, exs, Kl, sm, qsc);
}
extern "C" __global__ __launch_bounds__(128, 5) void pass1_paged_v3_d128(
    const __nv_bfloat16* q, __nv_bfloat16* kex, __nv_bfloat16* vex, const uint8_t* p1,
    const float* sg, const float* sq, const float* sk, const __nv_bfloat16* kn, const __nv_bfloat16* vn,
    const int* td, const int* pt, const int* nc, const int* exsl,
    __half* qg, float* qn, float* mc, float* lc, float* uc, float* mex, float* lex, float* oex,
    float4* meta, uint8_t* qu8, float* lacc, float* oacc,
    int H_kv, int G, int C, int mp, int T_ex, int ks, int nes, int Ms, int Mf, int exs, int Kl, int sm, float qsc) {
    pass1_v3_impl<128, true>(q, kex, vex, p1, sg, sq, sk, kn, vn, td, pt, nc, exsl, qg, qn, mc, lc, uc, mex, lex, oex, meta, qu8, lacc, oacc, H_kv, G, C, mp, T_ex, ks, nes, Ms, Mf, exs, Kl, sm, qsc);
}
extern "C" __global__ __launch_bounds__(128, 4) void pass1_paged_v3_d256(
    const __nv_bfloat16* q, __nv_bfloat16* kex, __nv_bfloat16* vex, const uint8_t* p1,
    const float* sg, const float* sq, const float* sk, const __nv_bfloat16* kn, const __nv_bfloat16* vn,
    const int* td, const int* pt, const int* nc, const int* exsl,
    __half* qg, float* qn, float* mc, float* lc, float* uc, float* mex, float* lex, float* oex,
    float4* meta, uint8_t* qu8, float* lacc, float* oacc,
    int H_kv, int G, int C, int mp, int T_ex, int ks, int nes, int Ms, int Mf, int exs, int Kl, int sm, float qsc) {
    pass1_v3_impl<256, true>(q, kex, vex, p1, sg, sq, sk, kn, vn, td, pt, nc, exsl, qg, qn, mc, lc, uc, mex, lex, oex, meta, qu8, lacc, oacc, H_kv, G, C, mp, T_ex, ks, nes, Ms, Mf, exs, Kl, sm, qsc);
}

// ============================================================================
// KERNEL 1.5: Adaptive 32/256-Thread Coalesced Online-Softmax Head Stats Reducer
//   Grid: (BH, G), Block: 32 (M1 <= 32) or 256 (M1 > 32)
// ============================================================================
extern "C" __global__ void reduce_p1_v3(
    const float* __restrict__ ws_m_chunk,
    const float* __restrict__ ws_l_chunk,
    const float* __restrict__ ws_u_chunk,
    const float* __restrict__ ws_q_norm,
    const float* __restrict__ omega_rms,
    float4* __restrict__ ws_head_stats,
    float* __restrict__ ws_head_om,
    int H_kv, int G, int M1) {
    __shared__ float sm_m[8];
    __shared__ float sm_l[8];
    __shared__ float sm_u[8];

    const int bh = blockIdx.x;
    const int g = blockIdx.y;
    const int h_kv = bh % H_kv;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const size_t base = ((size_t)bh * G + g) * M1;

    float mg = -1e30f;
    float lg = 0.0f;
    float ug = -1e30f;
    for (int s = tid; s < M1; s += blockDim.x) {
        float ls = ws_l_chunk[base + s];
        if (ls != 0.0f) {
            float ms = ws_m_chunk[base + s];
            float us = ws_u_chunk[base + s];
            if (lg != 0.0f) {
                float mn = fmaxf(mg, ms);
                lg = lg * __expf(mg - mn) + ls * __expf(ms - mn);
                mg = mn;
                ug = fmaxf(ug, us);
            } else {
                mg = ms;
                lg = ls;
                ug = us;
            }
        }
    }
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        float mo = __shfl_xor_sync(0xffffffffu, mg, mask);
        float lo = __shfl_xor_sync(0xffffffffu, lg, mask);
        float uo = __shfl_xor_sync(0xffffffffu, ug, mask);
        if (lo != 0.0f) {
            if (lg != 0.0f) {
                float mn = fmaxf(mg, mo);
                lg = lg * __expf(mg - mn) + lo * __expf(mo - mn);
                mg = mn;
                ug = fmaxf(ug, uo);
            } else {
                mg = mo;
                lg = lo;
                ug = uo;
            }
        }
    }
    if (blockDim.x == 32) {
        if (lane == 0) {
            float m_ref = (lg != 0.0f) ? (mg + fminf(fmaxf(ug - mg, 0.0f), 60.0f)) : 0.0f;
            ws_head_stats[(size_t)bh * 8 + g] = make_float4(mg, lg, m_ref, ws_q_norm[(size_t)bh * 8 + g]);
            ws_head_om[(size_t)bh * 8 + g] = (omega_rms != nullptr) ? omega_rms[h_kv * G + g] : 1.0f;
        }
        return;
    }
    if (lane == 0) {
        sm_m[warp_id] = mg;
        sm_l[warp_id] = lg;
        sm_u[warp_id] = ug;
    }
    __syncthreads();
    if (warp_id == 0) {
        const int n_warps = blockDim.x >> 5;
        mg = (lane < n_warps) ? sm_m[lane] : -1e30f;
        lg = (lane < n_warps) ? sm_l[lane] : 0.0f;
        ug = (lane < n_warps) ? sm_u[lane] : -1e30f;
        #pragma unroll
        for (int mask = 4; mask >= 1; mask >>= 1) {
            float mo = __shfl_xor_sync(0xffffffffu, mg, mask);
            float lo = __shfl_xor_sync(0xffffffffu, lg, mask);
            float uo = __shfl_xor_sync(0xffffffffu, ug, mask);
            if (lo != 0.0f) {
                if (lg != 0.0f) {
                    float mn = fmaxf(mg, mo);
                    lg = lg * __expf(mg - mn) + lo * __expf(mo - mn);
                    mg = mn;
                    ug = fmaxf(ug, uo);
                } else {
                    mg = mo;
                    lg = lo;
                    ug = uo;
                }
            }
        }
        if (lane == 0) {
            float m_ref = (lg != 0.0f) ? (mg + fminf(fmaxf(ug - mg, 0.0f), 60.0f)) : 0.0f;
            ws_head_stats[(size_t)bh * 8 + g] = make_float4(mg, lg, m_ref, ws_q_norm[(size_t)bh * 8 + g]);
            ws_head_om[(size_t)bh * 8 + g] = (omega_rms != nullptr) ? omega_rms[h_kv * G + g] : 1.0f;
        }
    }
}

// ============================================================================
// KERNEL 2: Zero-o_acc Multi-Wave Fixed-Exponent Striped-Atomic Pass-2 (1 cell/warp!)
//   Grid: (B * H_kv, M2), Block: 128 (4 warps)
// ============================================================================
__device__ __forceinline__ uint32_t unpack_v4_fp8x4(uint32_t c4) {
    uint32_t mag = __byte_perm(V4_LUT_LO, V4_LUT_HI, c4 & 0x7777u);
    uint32_t sgn = __byte_perm(0x00000080u, 0u, (c4 >> 3) & 0x1111u);
    return mag | sgn;
}

__device__ __forceinline__ uint32_t unpack_k4_fp8x4(uint32_t c0_nib, uint32_t c1_nib) {
    uint32_t outer_b0 = (~(c0_nib ^ (c0_nib >> 1))) & 0x1111u;
    uint32_t sel = (outer_b0 << 2) | c1_nib;
    uint32_t mag = __byte_perm(K4_LUT_LO, K4_LUT_HI, sel);
    uint32_t sgn = __byte_perm(0x00000080u, 0u, (c0_nib >> 1) & 0x1111u);
    return mag | sgn;
}

template <int D, bool PAGED = false>
__device__ void pass2_v3_impl(
    const uint8_t* __restrict__ plane_p1,
    const __half* __restrict__ cell_stats,
    const __nv_bfloat16* __restrict__ plane_mo,
    const uint32_t* __restrict__ plane_v,
    const __half* __restrict__ s_V,
    const uint32_t* __restrict__ plane_k_lsb,
    const int* __restrict__ page_table,
    const int* __restrict__ num_cells_per_req,
    const __half* __restrict__ ws_q_g,
    const float4* __restrict__ ws_head_stats,
    const float* __restrict__ ws_head_om,
    const float* __restrict__ ws_m_ex,
    const float* __restrict__ ws_l_ex,
    const float* __restrict__ ws_o_ex,
    const float4* __restrict__ ws_meta,
    const uint8_t* __restrict__ ws_q_u8,
    float* __restrict__ ws_l_acc,
    float* __restrict__ ws_o_acc,
    unsigned long long* __restrict__ ws_tier_cnt,
    int H_kv, int G, int C, int max_pages, int M2_far, int ex_start_p2, int K_loc,
    float eps, float kappa_t2, float alpha_mo, float eps_mo_mult, int record_tiers) {
    extern __shared__ uint8_t smem_raw[];
    float* sm_vb = reinterpret_cast<float*>(smem_raw);             // [4, D] (2 KB @ D=128)
    __half* sm_p2 = reinterpret_cast<__half*>(sm_vb + 4 * D);      // [4, 256] (2 KB)

    const int bh = blockIdx.x;
    const int b_req = bh / H_kv;
    const int h_kv = bh % H_kv;
    const int split_id = blockIdx.y;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;
    const int tg = lane & 3;
    const int g0 = 2 * tg;
    const int g1 = g0 + 1;

    // 1. Exact-local accumulation (decoupled onto dedicated splits when fitting 1 wave!)
    const int ex_id = split_id - ex_start_p2;
    if (ex_id >= 0 && ex_id < K_loc) {
        int ex_stripe = ex_id & (S_ACC - 1);
        for (int g = warp_id; g < G; g += 4) {
            size_t ex_off = ((size_t)bh * K_loc + ex_id) * G + g;
            float lex = ws_l_ex[ex_off];
            if (lex > 0.0f) {
                float m_ref_g = ws_head_stats[(size_t)bh * 8 + g].z;
                float fac = __expf(fminf(ws_m_ex[ex_off] - m_ref_g, 75.0f));
                if (lane == 0) {
                    red_add_f32(&ws_l_acc[((size_t)bh * S_ACC + ex_stripe) * G + g], lex * fac);
                }
                const float* oex = ws_o_ex + ex_off * D;
                float* odst = ws_o_acc + (((size_t)bh * S_ACC + ex_stripe) * G + g) * D;
                for (int d = lane; d < D; d += 32) {
                    red_add_f32(&odst[d], oex[d] * fac);
                }
            }
        }
    }

    // 2. ONE cell per warp (early return on out-of-bounds / Pruned / Monopole warps!)
    const int C_b = PAGED ? num_cells_per_req[b_req] : C;
    const int c = split_id * 4 + warp_id;
    if (split_id >= M2_far || c >= C_b) return;
    {
        constexpr int D_TILES = D / 16;
        constexpr int K_TILES = D / 32;
        constexpr int PAIRS = D / 64;
        constexpr int P1_STRIDE = 2 * D + 8 * D + 64 + 64;
        const size_t cf = (size_t)bh * C + c;
        size_t phys_cf = cf;
        if constexpr (PAGED) {
            int pp = page_table[(size_t)b_req * max_pages + (c >> 4)];
            phys_cf = ((size_t)pp * H_kv + h_kv) * 16 + (c & 15);
        }
        const int stripe = c & (S_ACC - 1);

        const float inv_C = 1.0f / (float)C_b;
        const float inv_G = 1.0f / (float)G;
        const float eps_prn = 0.25f * eps;
        const float eps_prn_C = eps_prn * inv_C;
        const float eps_mo = eps_mo_mult * eps;

        float4 hs = (lane < G) ? ws_head_stats[(size_t)bh * 8 + lane] : make_float4(0.0f, 1.0f, 0.0f, 0.0f);
        float m_ref_lane = hs.z;

        float ell_lane = 0.0f;
        float ell_g0 = 0.0f, ell_g1 = 0.0f;
        int tier;

        if (eps <= 0.0f) {
            tier = 3;
        } else {
            uint2 cs2 = make_uint2(0u, 0u);
            if (lane == 0) cs2 = *reinterpret_cast<const uint2*>(cell_stats + phys_cf * 4);
            cs2.x = __shfl_sync(0xffffffffu, cs2.x, 0);
            cs2.y = __shfl_sync(0xffffffffu, cs2.y, 0);
            float2 f_nu = __half22float2(*reinterpret_cast<const __half2*>(&cs2.x));
            float2 f_rh = __half22float2(*reinterpret_cast<const __half2*>(&cs2.y));
            float nu_max = f_nu.x;
            float nu1    = f_nu.y;
            float rho1   = f_rh.x;

            float om_p2 = 0.0f, om_p = 0.0f, om_m2 = 0.0f, om_pt = 0.0f, t2_g = 0.0f;
            if (lane < G) {
                float4 m4 = __ldg(&ws_meta[cf * G + lane]);
                ell_lane = m4.x;
                float ug = m4.y;
                float d2 = m4.z;
                float me = hs.x;
                float le = hs.y;
                float qn = hs.w;
                float om = ws_head_om[(size_t)bh * 8 + lane];

                float a = ell_lane - me;
                float b = ug - me;
                float p_hat = __expf(fmaxf(a, -80.0f)) / (le + 1e-12f);

                float m_loc = fmaxf(b, 0.0f);
                float ea = __expf(fmaxf(a - m_loc, -80.0f));
                float eb = __expf(fmaxf(b - m_loc, -80.0f));
                float el_s = le * __expf(fmaxf(-m_loc, -80.0f));
                float p_tight = (ea + eb) / (el_s + eb + 1e-12f);

                float sig1 = qn * rho1;
                float gamma = fminf(sqrtf(fmaxf(d2 + sig1 * sig1, 0.0f)), 1.0f);
                om_p = om * p_hat;
                om_p2 = om_p * om_p;
                float om_m = om_p * gamma;
                om_m2 = om_m * om_m;
                om_pt = om * p_tight;
                t2_g = om_pt * sig1 * (nu1 + 2.0f * (1.0f - p_hat) * nu_max);
            }
            ell_g0 = __shfl_sync(0xffffffffu, ell_lane, g0);
            ell_g1 = __shfl_sync(0xffffffffu, ell_lane, g1);

            float p2_sum = om_p2, pt_sum = om_p, m2_sum = om_m2;
            float max_om_pt = om_pt, t2_max = t2_g;
            #pragma unroll
            for (int mask = 1; mask <= 4; mask <<= 1) {
                p2_sum    += __shfl_xor_sync(0xffffffffu, p2_sum, mask);
                pt_sum    += __shfl_xor_sync(0xffffffffu, pt_sum, mask);
                m2_sum    += __shfl_xor_sync(0xffffffffu, m2_sum, mask);
                max_om_pt  = fmaxf(max_om_pt, __shfl_xor_sync(0xffffffffu, max_om_pt, mask));
                t2_max     = fmaxf(t2_max,    __shfl_xor_sync(0xffffffffu, t2_max, mask));
            }
            int tier0 = 2;
            if (lane == 0) {
                float p_gqa = sqrtf(p2_sum * inv_G);
                float p_tilde = pt_sum * inv_G;
                float m_gqa = sqrtf(m2_sum * inv_G);
                if ((p_gqa * nu_max <= eps_prn_C) && (max_om_pt * nu_max <= eps_prn)) {
                    tier0 = 0;
                } else if ((kappa_t2 * t2_max) > eps) {
                    tier0 = 3;
                } else if ((m_gqa * nu1) <= (eps_mo * (alpha_mo * p_tilde + (1.0f - alpha_mo) * inv_C))) {
                    tier0 = 1;
                } else {
                    tier0 = 2;
                }
            }
            tier = __shfl_sync(0xffffffffu, tier0, 0);
        }

        if (record_tiers && lane == 0) {
            atomicAdd(&ws_tier_cnt[tier], 1ULL);
        }
        if (tier == 0) return;

        if (tier == 1) {
            // ---- TIER 1: Monopole -> 100% unit-stride coalesced REDG v_bar reduction ----
            float w_lane = (lane < G) ? __expf(fminf(ell_lane - m_ref_lane, 75.0f)) : 0.0f;
            if (lane < G) {
                red_add_f32(&ws_l_acc[((size_t)bh * S_ACC + stripe) * G + lane], w_lane);
            }
            const uint16_t* vb16 = reinterpret_cast<const uint16_t*>(plane_mo + phys_cf * D);
            constexpr int CH = D / 32;
            float vb_u[CH];
            #pragma unroll
            for (int k = 0; k < CH; ++k) {
                uint16_t h16 = ld_cs_u16(vb16 + k * 32 + lane);
                vb_u[k] = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&h16));
            }
            for (int g = 0; g < G; ++g) {
                float wg = __shfl_sync(0xffffffffu, w_lane, g);
                float* odst = ws_o_acc + (((size_t)bh * S_ACC + stripe) * G + g) * D;
                #pragma unroll
                for (int k = 0; k < CH; ++k) {
                    red_add_f32(&odst[k * 32 + lane], wg * vb_u[k]);
                }
            }
            return;
        }
        {
            // ---- UNIFIED TIER-1 (tier==2) & TIER-2 (tier==3) -> Exact FP16 K-Permuted V^T @ P^T ----
            const uint32_t* vb32 = reinterpret_cast<const uint32_t*>(plane_mo + phys_cf * D);
            float* my_vb_sm = sm_vb + warp_id * D;
            const uint32_t* pv = plane_v + phys_cf * (D_TILES * 2 * 32);
            uint32_t wv0_a, wv1_a, wv0_b = 0u, wv1_b = 0u;
            uint32_t B_p00 = 0u, B_p01 = 0u, B_p10 = 0u, B_p11 = 0u;

            if (tier == 2) {
                wv0_a = ld_cs_u32(pv + lane);
                wv1_a = ld_cs_u32(pv + 32 + lane);
                if constexpr (D_TILES > 1) {
                    wv0_b = ld_cs_u32(pv + 64 + lane);
                    wv1_b = ld_cs_u32(pv + 96 + lane);
                }
                if constexpr (D == 128) {
                    uint2 u2 = ld_cs_u32x2(reinterpret_cast<const uint2*>(vb32) + lane);
                    float f0, f1, f2, f3;
                    bf16x2_to_f32x2(u2.x, f0, f1);
                    bf16x2_to_f32x2(u2.y, f2, f3);
                    my_vb_sm[4 * lane + 0] = f0; my_vb_sm[4 * lane + 1] = f1;
                    my_vb_sm[4 * lane + 2] = f2; my_vb_sm[4 * lane + 3] = f3;
                } else {
                    #pragma unroll
                    for (int p = 0; p < PAIRS; ++p) {
                        float fa, fb;
                        bf16x2_to_f32x2(ld_cs_u32(vb32 + p * 32 + lane), fa, fb);
                        my_vb_sm[p * 64 + 2 * lane + 0] = fa;
                        my_vb_sm[p * 64 + 2 * lane + 1] = fb;
                    }
                }

                float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
                float q4 = 0.0f, q5 = 0.0f, q6 = 0.0f, q7 = 0.0f;
                if (gid < G) {
                    const uint32_t* qu32 = reinterpret_cast<const uint32_t*>(ws_q_u8 + (cf * (size_t)G + gid) * 32);
                    uint32_t qa = qu32[tg];
                    uint32_t qb = qu32[4 + tg];
                    q0 = (float)( qa        & 0xFFu); q1 = (float)((qa >>  8) & 0xFFu);
                    q2 = (float)((qa >> 16) & 0xFFu); q3 = (float)((qa >> 24) & 0xFFu);
                    q4 = (float)( qb        & 0xFFu); q5 = (float)((qb >>  8) & 0xFFu);
                    q6 = (float)((qb >> 16) & 0xFFu); q7 = (float)((qb >> 24) & 0xFFu);
                }
                float qs = q0 + q1 + q2 + q3 + q4 + q5 + q6 + q7;
                qs += __shfl_xor_sync(0xffffffffu, qs, 1);
                qs += __shfl_xor_sync(0xffffffffu, qs, 2);
                if (gid < G) {
                    float inv_qs = 1.0f / fmaxf(qs, 1.0f);
                    const uint2* sv64 = reinterpret_cast<const uint2*>(s_V + phys_cf * 32);
                    uint2 sva = sv64[tg];
                    uint2 svb = sv64[4 + tg];
                    float2 s01 = __half22float2(*reinterpret_cast<const __half2*>(&sva.x));
                    float2 s23 = __half22float2(*reinterpret_cast<const __half2*>(&sva.y));
                    float2 s45 = __half22float2(*reinterpret_cast<const __half2*>(&svb.x));
                    float2 s67 = __half22float2(*reinterpret_cast<const __half2*>(&svb.y));
                    B_p00 = pack_half2_u32(q0 * inv_qs * s01.x, q1 * inv_qs * s01.y);
                    B_p01 = pack_half2_u32(q2 * inv_qs * s23.x, q3 * inv_qs * s23.y);
                    B_p10 = pack_half2_u32(q4 * inv_qs * s45.x, q5 * inv_qs * s45.y);
                    B_p11 = pack_half2_u32(q6 * inv_qs * s67.x, q7 * inv_qs * s67.y);
                }
                __syncwarp();
            } else {
                // Tier-2: Reuse L1-hot exact <q_g, k_bar_c> from ws_meta.w (0 k_bar_c reload, 0 dot loop!)
                // + 2-tile-ahead SW-pipelined k_msb/k_lsb + early plane_v prefetch!
                float sc_lane = (lane < G) ? __ldg(&ws_meta[cf * G + lane].w) : 0.0f;
                float sc_g0 = __shfl_sync(0xffffffffu, sc_lane, g0);
                float sc_g1 = __shfl_sync(0xffffffffu, sc_lane, g1);

                __half* my_p2_sm = sm_p2 + warp_id * 256;
                const uint8_t* p1_ptr = plane_p1 + phys_cf * P1_STRIDE;
                const uint32_t* k_msb = reinterpret_cast<const uint32_t*>(p1_ptr + 2 * D);
                const __half* s_K = reinterpret_cast<const __half*>(p1_ptr + 10 * D);
                const uint32_t* k_lsb = plane_k_lsb + phys_cf * (2 * K_TILES * 32);
                const __half* q_bh = ws_q_g + (size_t)bh * 8 * D;

                uint32_t wm_p0 = ld_cs_u32(k_msb + lane);
                uint32_t wl_p0 = ld_cs_u32(k_lsb + lane);
                uint32_t wm_p1 = ld_cs_u32(k_msb + 32 + lane);
                uint32_t wl_p1 = ld_cs_u32(k_lsb + 32 + lane);

                // Stage v_bar_c concurrently while first 2 k_msb/k_lsb tiles are in flight!
                if constexpr (D == 128) {
                    uint2 u2 = ld_cs_u32x2(reinterpret_cast<const uint2*>(vb32) + lane);
                    float f0, f1, f2, f3;
                    bf16x2_to_f32x2(u2.x, f0, f1);
                    bf16x2_to_f32x2(u2.y, f2, f3);
                    my_vb_sm[4 * lane + 0] = f0; my_vb_sm[4 * lane + 1] = f1;
                    my_vb_sm[4 * lane + 2] = f2; my_vb_sm[4 * lane + 3] = f3;
                } else {
                    #pragma unroll
                    for (int p = 0; p < PAIRS; ++p) {
                        float fa, fb;
                        bf16x2_to_f32x2(ld_cs_u32(vb32 + p * 32 + lane), fa, fb);
                        my_vb_sm[p * 64 + 2 * lane + 0] = fa;
                        my_vb_sm[p * 64 + 2 * lane + 1] = fb;
                    }
                }

                float s2_00, s2_01, s2_02, s2_03;
                float s2_10, s2_11, s2_12, s2_13;
                const uint32_t* q_gid32 = reinterpret_cast<const uint32_t*>(q_bh + gid * D);
                #pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                    #pragma unroll
                    for (int kt = 0; kt < K_TILES; ++kt) {
                        uint32_t wm = wm_p0;
                        uint32_t wl = wl_p0;
                        wm_p0 = wm_p1;
                        wl_p0 = wl_p1;
                        int next2 = mt * K_TILES + kt + 2;
                        if (next2 < 2 * K_TILES) {
                            wm_p1 = ld_cs_u32(k_msb + next2 * 32 + lane);
                            wl_p1 = ld_cs_u32(k_lsb + next2 * 32 + lane);
                        }
                        uint32_t a0 = unpack_k4_fp8x4( wm        & 0x3333u,  wl        & 0x3333u);
                        uint32_t a1 = unpack_k4_fp8x4((wm >>  2) & 0x3333u, (wl >>  2) & 0x3333u);
                        uint32_t a2 = unpack_k4_fp8x4((wm >> 16) & 0x3333u, (wl >> 16) & 0x3333u);
                        uint32_t a3 = unpack_k4_fp8x4((wm >> 18) & 0x3333u, (wl >> 18) & 0x3333u);
                        int kb0 = kt * 16 + 2 * tg;
                        int kb1 = kb0 + 8;
                        uint32_t b00 = q_gid32[kb0 + 0];
                        uint32_t b01 = q_gid32[kb0 + 1];
                        uint32_t b10 = q_gid32[kb1 + 0];
                        uint32_t b11 = q_gid32[kb1 + 1];
                        mma_m16n8k16_f16(
                            d0, d1, d2, d3,
                            cvt_e4m3x2_to_f16x2((uint16_t)(a0 & 0xFFFFu)),
                            cvt_e4m3x2_to_f16x2((uint16_t)(a1 & 0xFFFFu)),
                            cvt_e4m3x2_to_f16x2((uint16_t)(a0 >> 16)),
                            cvt_e4m3x2_to_f16x2((uint16_t)(a1 >> 16)),
                            b00, b01);
                        mma_m16n8k16_f16(
                            d0, d1, d2, d3,
                            cvt_e4m3x2_to_f16x2((uint16_t)(a2 & 0xFFFFu)),
                            cvt_e4m3x2_to_f16x2((uint16_t)(a3 & 0xFFFFu)),
                            cvt_e4m3x2_to_f16x2((uint16_t)(a2 >> 16)),
                            cvt_e4m3x2_to_f16x2((uint16_t)(a3 >> 16)),
                            b10, b11);
                    }
                    int tok0 = mt * 16 + gid;
                    int tok1 = tok0 + 8;
                    float sck0 = __half2float(s_K[tok0]) * ALPHA_2;
                    float sck1 = __half2float(s_K[tok1]) * ALPHA_2;
                    if (mt == 0) {
                        s2_00 = sc_g0 + d0 * sck0; s2_01 = sc_g0 + d2 * sck1;
                        s2_10 = sc_g1 + d1 * sck0; s2_11 = sc_g1 + d3 * sck1;
                    } else {
                        s2_02 = sc_g0 + d0 * sck0; s2_03 = sc_g0 + d2 * sck1;
                        s2_12 = sc_g1 + d1 * sck0; s2_13 = sc_g1 + d3 * sck1;
                    }
                }

                // Prefetch plane_v tiles BEFORE s2 softmax so GDDR7 fetch overlaps with expf/logf/SMEM!
                wv0_a = ld_cs_u32(pv + lane);
                wv1_a = ld_cs_u32(pv + 32 + lane);
                if constexpr (D_TILES > 1) {
                    wv0_b = ld_cs_u32(pv + 64 + lane);
                    wv1_b = ld_cs_u32(pv + 96 + lane);
                }

                float mc0 = fmaxf(fmaxf(s2_00, s2_01), fmaxf(s2_02, s2_03));
                float mc1 = fmaxf(fmaxf(s2_10, s2_11), fmaxf(s2_12, s2_13));
                #pragma unroll
                for (int mask = 4; mask <= 16; mask <<= 1) {
                    mc0 = fmaxf(mc0, __shfl_xor_sync(0xffffffffu, mc0, mask));
                    mc1 = fmaxf(mc1, __shfl_xor_sync(0xffffffffu, mc1, mask));
                }
                float e00 = __expf(s2_00 - mc0), e01 = __expf(s2_01 - mc0);
                float e02 = __expf(s2_02 - mc0), e03 = __expf(s2_03 - mc0);
                float e10 = __expf(s2_10 - mc1), e11 = __expf(s2_11 - mc1);
                float e12 = __expf(s2_12 - mc1), e13 = __expf(s2_13 - mc1);
                float sum0 = e00 + e01 + e02 + e03;
                float sum1 = e10 + e11 + e12 + e13;
                #pragma unroll
                for (int mask = 4; mask <= 16; mask <<= 1) {
                    sum0 += __shfl_xor_sync(0xffffffffu, sum0, mask);
                    sum1 += __shfl_xor_sync(0xffffffffu, sum1, mask);
                }
                ell_g0 = mc0 + __logf(fmaxf(sum0, 1e-30f));
                ell_g1 = mc1 + __logf(fmaxf(sum1, 1e-30f));
                float inv_s0 = 1.0f / fmaxf(sum0, 1e-30f);
                float inv_s1 = 1.0f / fmaxf(sum1, 1e-30f);

                const __half* sv = s_V + phys_cf * 32;
                float sv0 = __half2float(sv[gid +  0]), sv1 = __half2float(sv[gid +  8]);
                float sv2 = __half2float(sv[gid + 16]), sv3 = __half2float(sv[gid + 24]);

                if (g0 < G) {
                    my_p2_sm[g0 * 32 + gid +  0] = __float2half(e00 * inv_s0 * sv0);
                    my_p2_sm[g0 * 32 + gid +  8] = __float2half(e01 * inv_s0 * sv1);
                    my_p2_sm[g0 * 32 + gid + 16] = __float2half(e02 * inv_s0 * sv2);
                    my_p2_sm[g0 * 32 + gid + 24] = __float2half(e03 * inv_s0 * sv3);
                }
                if (g1 < G) {
                    my_p2_sm[g1 * 32 + gid +  0] = __float2half(e10 * inv_s1 * sv0);
                    my_p2_sm[g1 * 32 + gid +  8] = __float2half(e11 * inv_s1 * sv1);
                    my_p2_sm[g1 * 32 + gid + 16] = __float2half(e12 * inv_s1 * sv2);
                    my_p2_sm[g1 * 32 + gid + 24] = __float2half(e13 * inv_s1 * sv3);
                }
                __syncwarp();

                if (gid < G) {
                    const uint2* p2_64 = reinterpret_cast<const uint2*>(my_p2_sm + gid * 32);
                    uint2 pa = p2_64[tg];
                    uint2 pb = p2_64[4 + tg];
                    B_p00 = pa.x; B_p01 = pa.y; B_p10 = pb.x; B_p11 = pb.y;
                }
            }

            float mref0 = __shfl_sync(0xffffffffu, m_ref_lane, g0);
            float mref1 = __shfl_sync(0xffffffffu, m_ref_lane, g1);
            float w0 = (g0 < G) ? __expf(fminf(ell_g0 - mref0, 75.0f)) : 0.0f;
            float w1 = (g1 < G) ? __expf(fminf(ell_g1 - mref1, 75.0f)) : 0.0f;
            if (gid == 0) {
                if (g0 < G) red_add_f32(&ws_l_acc[((size_t)bh * S_ACC + stripe) * G + g0], w0);
                if (g1 < G) red_add_f32(&ws_l_acc[((size_t)bh * S_ACC + stripe) * G + g1], w1);
            }
            float* o_g0 = ws_o_acc + (((size_t)bh * S_ACC + stripe) * G + min(g0, G - 1)) * D;
            float* o_g1 = ws_o_acc + (((size_t)bh * S_ACC + stripe) * G + min(g1, G - 1)) * D;

            #pragma unroll
            for (int dt = 0; dt < D_TILES; ++dt) {
                uint32_t wv0 = wv0_a;
                uint32_t wv1 = wv1_a;
                wv0_a = wv0_b;
                wv1_a = wv1_b;
                if (dt + 2 < D_TILES) {
                    wv0_b = ld_cs_u32(pv + ((dt + 2) * 2 + 0) * 32 + lane);
                    wv1_b = ld_cs_u32(pv + ((dt + 2) * 2 + 1) * 32 + lane);
                }
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                uint32_t a0 = unpack_v4_fp8x4(wv0 & 0xFFFFu);
                uint32_t a1 = unpack_v4_fp8x4(wv0 >> 16);
                mma_m16n8k16_f16(
                    d0, d1, d2, d3,
                    cvt_e4m3x2_to_f16x2((uint16_t)(a0 & 0xFFFFu)),
                    cvt_e4m3x2_to_f16x2((uint16_t)(a1 & 0xFFFFu)),
                    cvt_e4m3x2_to_f16x2((uint16_t)(a0 >> 16)),
                    cvt_e4m3x2_to_f16x2((uint16_t)(a1 >> 16)),
                    B_p00, B_p01);
                uint32_t a2 = unpack_v4_fp8x4(wv1 & 0xFFFFu);
                uint32_t a3 = unpack_v4_fp8x4(wv1 >> 16);
                mma_m16n8k16_f16(
                    d0, d1, d2, d3,
                    cvt_e4m3x2_to_f16x2((uint16_t)(a2 & 0xFFFFu)),
                    cvt_e4m3x2_to_f16x2((uint16_t)(a3 & 0xFFFFu)),
                    cvt_e4m3x2_to_f16x2((uint16_t)(a2 >> 16)),
                    cvt_e4m3x2_to_f16x2((uint16_t)(a3 >> 16)),
                    B_p10, B_p11);

                float vb0 = my_vb_sm[dt * 16 + gid];
                float vb1 = my_vb_sm[dt * 16 + gid + 8];
                if (g0 < G) {
                    red_add_f32(&o_g0[dt * 16 + gid    ], w0 * (vb0 + d0));
                    red_add_f32(&o_g0[dt * 16 + gid + 8], w0 * (vb1 + d2));
                }
                if (g1 < G) {
                    red_add_f32(&o_g1[dt * 16 + gid    ], w1 * (vb0 + d1));
                    red_add_f32(&o_g1[dt * 16 + gid + 8], w1 * (vb1 + d3));
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 8) void pass2_v3_d64(
    const uint8_t* p1, const __half* cs, const __nv_bfloat16* mo, const uint32_t* pv, const __half* sv, const uint32_t* kl,
    const __half* qg, const float4* hs, const float* hom,
    const float* mex, const float* lex, const float* oex, const float4* meta, const uint8_t* qu8,
    float* lacc, float* oacc, unsigned long long* tcnt,
    int H_kv, int G, int C, int M2f, int exs2, int Kl,
    float eps, float kt2, float amo, float emo, int rt) {
    pass2_v3_impl<64, false>(p1, cs, mo, pv, sv, kl, nullptr, nullptr, qg, hs, hom, mex, lex, oex, meta, qu8, lacc, oacc, tcnt, H_kv, G, C, 0, M2f, exs2, Kl, eps, kt2, amo, emo, rt);
}
extern "C" __global__ __launch_bounds__(128, 8) void pass2_v3_d128(
    const uint8_t* p1, const __half* cs, const __nv_bfloat16* mo, const uint32_t* pv, const __half* sv, const uint32_t* kl,
    const __half* qg, const float4* hs, const float* hom,
    const float* mex, const float* lex, const float* oex, const float4* meta, const uint8_t* qu8,
    float* lacc, float* oacc, unsigned long long* tcnt,
    int H_kv, int G, int C, int M2f, int exs2, int Kl,
    float eps, float kt2, float amo, float emo, int rt) {
    pass2_v3_impl<128, false>(p1, cs, mo, pv, sv, kl, nullptr, nullptr, qg, hs, hom, mex, lex, oex, meta, qu8, lacc, oacc, tcnt, H_kv, G, C, 0, M2f, exs2, Kl, eps, kt2, amo, emo, rt);
}
extern "C" __global__ __launch_bounds__(128, 6) void pass2_v3_d256(
    const uint8_t* p1, const __half* cs, const __nv_bfloat16* mo, const uint32_t* pv, const __half* sv, const uint32_t* kl,
    const __half* qg, const float4* hs, const float* hom,
    const float* mex, const float* lex, const float* oex, const float4* meta, const uint8_t* qu8,
    float* lacc, float* oacc, unsigned long long* tcnt,
    int H_kv, int G, int C, int M2f, int exs2, int Kl,
    float eps, float kt2, float amo, float emo, int rt) {
    pass2_v3_impl<256, false>(p1, cs, mo, pv, sv, kl, nullptr, nullptr, qg, hs, hom, mex, lex, oex, meta, qu8, lacc, oacc, tcnt, H_kv, G, C, 0, M2f, exs2, Kl, eps, kt2, amo, emo, rt);
}

extern "C" __global__ __launch_bounds__(128, 8) void pass2_paged_v3_d64(
    const uint8_t* p1, const __half* cs, const __nv_bfloat16* mo, const uint32_t* pv, const __half* sv, const uint32_t* kl,
    const int* pt, const int* nc,
    const __half* qg, const float4* hs, const float* hom,
    const float* mex, const float* lex, const float* oex, const float4* meta, const uint8_t* qu8,
    float* lacc, float* oacc, unsigned long long* tcnt,
    int H_kv, int G, int C, int mp, int M2f, int exs2, int Kl,
    float eps, float kt2, float amo, float emo, int rt) {
    pass2_v3_impl<64, true>(p1, cs, mo, pv, sv, kl, pt, nc, qg, hs, hom, mex, lex, oex, meta, qu8, lacc, oacc, tcnt, H_kv, G, C, mp, M2f, exs2, Kl, eps, kt2, amo, emo, rt);
}
extern "C" __global__ __launch_bounds__(128, 8) void pass2_paged_v3_d128(
    const uint8_t* p1, const __half* cs, const __nv_bfloat16* mo, const uint32_t* pv, const __half* sv, const uint32_t* kl,
    const int* pt, const int* nc,
    const __half* qg, const float4* hs, const float* hom,
    const float* mex, const float* lex, const float* oex, const float4* meta, const uint8_t* qu8,
    float* lacc, float* oacc, unsigned long long* tcnt,
    int H_kv, int G, int C, int mp, int M2f, int exs2, int Kl,
    float eps, float kt2, float amo, float emo, int rt) {
    pass2_v3_impl<128, true>(p1, cs, mo, pv, sv, kl, pt, nc, qg, hs, hom, mex, lex, oex, meta, qu8, lacc, oacc, tcnt, H_kv, G, C, mp, M2f, exs2, Kl, eps, kt2, amo, emo, rt);
}
extern "C" __global__ __launch_bounds__(128, 6) void pass2_paged_v3_d256(
    const uint8_t* p1, const __half* cs, const __nv_bfloat16* mo, const uint32_t* pv, const __half* sv, const uint32_t* kl,
    const int* pt, const int* nc,
    const __half* qg, const float4* hs, const float* hom,
    const float* mex, const float* lex, const float* oex, const float4* meta, const uint8_t* qu8,
    float* lacc, float* oacc, unsigned long long* tcnt,
    int H_kv, int G, int C, int mp, int M2f, int exs2, int Kl,
    float eps, float kt2, float amo, float emo, int rt) {
    pass2_v3_impl<256, true>(p1, cs, mo, pv, sv, kl, pt, nc, qg, hs, hom, mex, lex, oex, meta, qu8, lacc, oacc, tcnt, H_kv, G, C, mp, M2f, exs2, Kl, eps, kt2, amo, emo, rt);
}

// ============================================================================
// KERNEL 3: Ultra-Fast Striped Finalize (~1.5-2 us! Reduces S_ACC=16 L2-hot stripes!)
//   Grid: (B * H_kv, G), Block: 128 (4 warps per query head)
// ============================================================================
template <int D>
__device__ void merge_v3_impl(
    const float* __restrict__ ws_l_acc,
    const float* __restrict__ ws_o_acc,
    const float4* __restrict__ ws_head_stats,
    const float* __restrict__ signs,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ out_lse,
    int G, int stride_m) {
    extern __shared__ float smem_f[];
    float* sm_o = smem_f;           // [4, D]
    float* sm_l = sm_o + 4 * D;     // [4]

    const int bh = blockIdx.x;
    const int g = blockIdx.y;
    const int warp_id = threadIdx.x >> 5;  // 0..3
    const int lane = threadIdx.x & 31;

    float l_w = 0.0f;
    if (lane == 0) {
        #pragma unroll
        for (int s = warp_id; s < S_ACC; s += 4) {
            l_w += ws_l_acc[((size_t)bh * S_ACC + s) * G + g];
        }
        sm_l[warp_id] = l_w;
    }

    if constexpr (D >= 128) {
        constexpr int V4 = D / 128;
        float4 o_w[V4];
        #pragma unroll
        for (int v = 0; v < V4; ++v) o_w[v] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (int s = warp_id; s < S_ACC; s += 4) {
            const float4* op4 = reinterpret_cast<const float4*>(ws_o_acc + (((size_t)bh * S_ACC + s) * G + g) * D);
            #pragma unroll
            for (int v = 0; v < V4; ++v) {
                float4 fv = op4[v * 32 + lane];
                o_w[v].x += fv.x; o_w[v].y += fv.y; o_w[v].z += fv.z; o_w[v].w += fv.w;
            }
        }
        float4* sm_o4 = reinterpret_cast<float4*>(sm_o + warp_id * D);
        #pragma unroll
        for (int v = 0; v < V4; ++v) sm_o4[v * 32 + lane] = o_w[v];
    } else {
        float o0 = 0.0f, o1 = 0.0f;
        #pragma unroll
        for (int s = warp_id; s < S_ACC; s += 4) {
            const float* op = ws_o_acc + (((size_t)bh * S_ACC + s) * G + g) * D;
            o0 += op[lane];
            o1 += op[lane + 32];
        }
        sm_o[warp_id * D + lane] = o0;
        sm_o[warp_id * D + lane + 32] = o1;
    }
    __syncthreads();

    if (warp_id == 0) {
        float lg = sm_l[0] + sm_l[1] + sm_l[2] + sm_l[3];
        if (out_lse != nullptr && lane == 0) {
            float m_ref_g = ws_head_stats[(size_t)bh * 8 + g].z;
            float lse_val = (lg > 0.0f && isfinite(lg) && isfinite(m_ref_g))
                            ? (m_ref_g + logf(lg))
                            : ((lg > 0.0f && !isfinite(lg)) ? 1e30f : -1e30f);
            out_lse[(size_t)bh * G + g] = lse_val;
        }
        float inv_lg = 1.0f / fmaxf(lg, 1e-37f);
        for (int d = lane; d < D; d += 32) {
            sm_o[d] = (sm_o[0 * D + d] + sm_o[1 * D + d] + sm_o[2 * D + d] + sm_o[3 * D + d]) * inv_lg;
        }
        __syncwarp();
        warp_transform_inv_to_bf16<D>(sm_o, signs, stride_m, out + ((size_t)bh * G + g) * D);
    }
}

extern "C" __global__ void merge_v3_d64(
    const float* la, const float* oa, const float4* hs, const float* sg, __nv_bfloat16* out, float* lse, int G, int sm) {
    merge_v3_impl<64>(la, oa, hs, sg, out, lse, G, sm);
}
extern "C" __global__ void merge_v3_d128(
    const float* la, const float* oa, const float4* hs, const float* sg, __nv_bfloat16* out, float* lse, int G, int sm) {
    merge_v3_impl<128>(la, oa, hs, sg, out, lse, G, sm);
}
extern "C" __global__ void merge_v3_d256(
    const float* la, const float* oa, const float4* hs, const float* sg, __nv_bfloat16* out, float* lse, int G, int sm) {
    merge_v3_impl<256>(la, oa, hs, sg, out, lse, G, sm);
}

// ============================================================================
// KERNEL 4: Fast Vectorized + Fused + 16-Warp SM120 Super-Block PCA Bisection
//   Grid: (B * H_kv, num_sb), Block: 512 (16 warps, D<=128) / 256 (8 warps, D=256)
//   - Coalesced 64/128-bit BF16 token loads with 2x software-pipelined prefetch
//   - Register-lean SMEM mu/sk/ax0 (0 B spills at 64 regs -> 2 CTAs/SM for <=32K)
//   - Hybrid warp-local + block bitonic sort (cuts 109 CTA barriers -> 20!)
// ============================================================================
template <int E>
__device__ __forceinline__ void load_vec_bf16(const __nv_bfloat16* __restrict__ row, int lane, float out[E]) {
    if constexpr (E == 2) {
        uint32_t u = reinterpret_cast<const uint32_t*>(row)[lane];
        bf16x2_to_f32x2(u, out[0], out[1]);
    } else if constexpr (E == 4) {
        uint2 u = reinterpret_cast<const uint2*>(row)[lane];
        bf16x2_to_f32x2(u.x, out[0], out[1]);
        bf16x2_to_f32x2(u.y, out[2], out[3]);
    } else {
        uint4 u = reinterpret_cast<const uint4*>(row)[lane];
        bf16x2_to_f32x2(u.x, out[0], out[1]);
        bf16x2_to_f32x2(u.y, out[2], out[3]);
        bf16x2_to_f32x2(u.z, out[4], out[5]);
        bf16x2_to_f32x2(u.w, out[6], out[7]);
    }
}

__device__ __forceinline__ float warp_sum_f32(float v) {
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) v += __shfl_xor_sync(0xffffffffu, v, mask);
    return v;
}

template <int D, int NW>
__device__ void bisect_superblock_v3_impl(
    const __nv_bfloat16* __restrict__ k_far,
    const __nv_bfloat16* __restrict__ v_far,
    const float* __restrict__ lam_d,
    const float* __restrict__ w_d,
    const float* __restrict__ ax_base,
    uint16_t* __restrict__ perm_out,
    int H_kv, int num_sb,
    int k_b_str, int k_h_str, int k_t_str,
    int v_b_str, int v_h_str, int v_t_str,
    float lam_v) {
    constexpr int E = D / 32;
    constexpr int NTHREADS = NW * 32;
    extern __shared__ uint8_t smem_raw[];
    float* sm_vec = reinterpret_cast<float*>(smem_raw);             // [NW, 2*D]
    float* sm_mu  = sm_vec + (NW * 2) * D;                          // [8, 2*D] (zero-spill mu_k/mu_v!)
    float* sm_sk  = sm_mu + 16 * D;                                 // [D]
    float* sm_ax0 = sm_sk + D;                                      // [2*D]
    float* sm_proj = sm_ax0 + 2 * D;                                // [512]
    float* sm_red = sm_proj + 512;                                  // [2 * NW]
    uint16_t* sm_perm = reinterpret_cast<uint16_t*>(sm_red + 2 * NW); // [512]

    const int bh = blockIdx.x;
    const int b = bh / H_kv;
    const int h = bh % H_kv;
    const int sb = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int d_base = lane * E;
    const bool use_v = (lam_v > 0.0f);

    const size_t k_t_el = (size_t)k_t_str * D;
    const size_t v_t_el = (size_t)v_t_str * D;
    const __nv_bfloat16* k_sb = k_far + ((size_t)b * k_b_str + (size_t)h * k_h_str + (size_t)sb * 512 * k_t_str) * D;
    const __nv_bfloat16* v_sb = v_far + ((size_t)b * v_b_str + (size_t)h * v_h_str + (size_t)sb * 512 * v_t_str) * D;

    for (int i = tid; i < 512; i += NTHREADS) sm_perm[i] = (uint16_t)i;
    for (int d = tid; d < D; d += NTHREADS) {
        float w = (w_d != nullptr) ? w_d[d] : 1.0f;
        float lm = (lam_d != nullptr) ? lam_d[(size_t)bh * D + d] : 1.0f;
        sm_sk[d] = w / lm;
        sm_ax0[d] = ax_base[d];
        sm_ax0[D + d] = use_v ? ax_base[D + d] : 0.0f;
    }
    __syncthreads();

    // 0. Vectorized 2x-prefetched super-block k_rms & v_rms (1 coalesced pass)
    float k_sq = 0.0f, v_sq = 0.0f;
    for (int i = warp_id; i < 512; i += 2 * NW) {
        float xk0[E], xk1[E], xv0[E], xv1[E];
        load_vec_bf16<E>(k_sb + (size_t)i * k_t_el, lane, xk0);
        load_vec_bf16<E>(k_sb + (size_t)(i + NW) * k_t_el, lane, xk1);
        if (use_v) {
            load_vec_bf16<E>(v_sb + (size_t)i * v_t_el, lane, xv0);
            load_vec_bf16<E>(v_sb + (size_t)(i + NW) * v_t_el, lane, xv1);
        }
        #pragma unroll
        for (int e = 0; e < E; ++e) {
            float ske = sm_sk[d_base + e];
            float kv0 = xk0[e] * ske, kv1 = xk1[e] * ske;
            k_sq += kv0 * kv0 + kv1 * kv1;
            if (use_v) v_sq += xv0[e] * xv0[e] + xv1[e] * xv1[e];
        }
    }
    k_sq = warp_sum_f32(k_sq);
    v_sq = warp_sum_f32(v_sq);
    if (lane == 0) {
        sm_red[warp_id] = k_sq;
        sm_red[NW + warp_id] = v_sq;
    }
    __syncthreads();
    float k_tot = sm_red[lane & (NW - 1)];
    float v_tot = sm_red[NW + (lane & (NW - 1))];
    #pragma unroll
    for (int mask = (NW >> 1); mask >= 1; mask >>= 1) {
        k_tot += __shfl_xor_sync(0xffffffffu, k_tot, mask);
        v_tot += __shfl_xor_sync(0xffffffffu, v_tot, mask);
    }
    const float inv_k_rms = 1.0f / fmaxf(sqrtf(k_tot / (512.0f * (float)D)), 1e-6f);
    const float sv = use_v ? (lam_v / fmaxf(sqrtf(v_tot / (512.0f * (float)D)), 1e-6f)) : 0.0f;
    for (int d = tid; d < D; d += NTHREADS) sm_sk[d] *= inv_k_rms;
    __syncthreads();

    // 1. Four-level parallel recursive PCA bisection (512 -> 256 -> 128 -> 64 -> 32)
    for (int lvl = 0; lvl < 4; ++lvl) {
        const int seg_len = 512 >> lvl;
        const int w_per_seg = NW >> lvl;
        const int seg = warp_id / w_per_seg;
        const int local_w = warp_id % w_per_seg;
        const int off = seg * seg_len;
        const float inv_seg = 1.0f / (float)seg_len;

        float sum_k[E], sum_v[E], sxxa_k[E], sxxa_v[E];
        #pragma unroll
        for (int e = 0; e < E; ++e) {
            sum_k[e] = 0.0f; sum_v[e] = 0.0f;
            sxxa_k[e] = 0.0f; sxxa_v[e] = 0.0f;
        }

        // Pass 1: 2x-prefetched fused mean + algebraic power iter 0 (in-place scaling -> half temp regs!)
        for (int i = local_w; i < seg_len; i += 2 * w_per_seg) {
            int tok0 = (int)sm_perm[off + i];
            int tok1 = (int)sm_perm[off + i + w_per_seg];
            float xk0[E], xk1[E], xv0[E], xv1[E];
            load_vec_bf16<E>(k_sb + (size_t)tok0 * k_t_el, lane, xk0);
            load_vec_bf16<E>(k_sb + (size_t)tok1 * k_t_el, lane, xk1);
            if (use_v) {
                load_vec_bf16<E>(v_sb + (size_t)tok0 * v_t_el, lane, xv0);
                load_vec_bf16<E>(v_sb + (size_t)tok1 * v_t_el, lane, xv1);
            }
            float ya0 = 0.0f, ya1 = 0.0f;
            #pragma unroll
            for (int e = 0; e < E; ++e) {
                float ske = sm_sk[d_base + e];
                float ak = sm_ax0[d_base + e];
                xk0[e] *= ske; xk1[e] *= ske;
                ya0 += xk0[e] * ak; ya1 += xk1[e] * ak;
                if (use_v) {
                    float av = sm_ax0[D + d_base + e];
                    xv0[e] *= sv; xv1[e] *= sv;
                    ya0 += xv0[e] * av; ya1 += xv1[e] * av;
                }
            }
            ya0 = warp_sum_f32(ya0);
            ya1 = warp_sum_f32(ya1);
            #pragma unroll
            for (int e = 0; e < E; ++e) {
                sum_k[e] += xk0[e] + xk1[e];
                sxxa_k[e] += xk0[e] * ya0 + xk1[e] * ya1;
                if (use_v) {
                    sum_v[e] += xv0[e] + xv1[e];
                    sxxa_v[e] += xv0[e] * ya0 + xv1[e] * ya1;
                }
            }
        }
        if (w_per_seg > 1) {
            float* w_dst = sm_vec + warp_id * 2 * D + d_base;
            #pragma unroll
            for (int e = 0; e < E; ++e) {
                w_dst[e] = sum_k[e];
                if (use_v) w_dst[D + e] = sum_v[e];
            }
            __syncthreads();
            #pragma unroll
            for (int e = 0; e < E; ++e) {
                float tk = 0.0f, tv = 0.0f;
                for (int w = 0; w < w_per_seg; ++w) {
                    const float* w_src = sm_vec + (seg * w_per_seg + w) * 2 * D + d_base;
                    tk += w_src[e];
                    if (use_v) tv += w_src[D + e];
                }
                sum_k[e] = tk;
                sum_v[e] = tv;
            }
            __syncthreads();
            #pragma unroll
            for (int e = 0; e < E; ++e) {
                w_dst[e] = sxxa_k[e];
                if (use_v) w_dst[D + e] = sxxa_v[e];
            }
            __syncthreads();
            #pragma unroll
            for (int e = 0; e < E; ++e) {
                float tk = 0.0f, tv = 0.0f;
                for (int w = 0; w < w_per_seg; ++w) {
                    const float* w_src = sm_vec + (seg * w_per_seg + w) * 2 * D + d_base;
                    tk += w_src[e];
                    if (use_v) tv += w_src[D + e];
                }
                sxxa_k[e] = tk;
                sxxa_v[e] = tv;
            }
            __syncthreads();
        }

        float* seg_mu_k = sm_mu + seg * 2 * D + d_base;
        float* seg_mu_v = seg_mu_k + D;
        float ax_k[E], ax_v[E];
        float s_xa = 0.0f;
        #pragma unroll
        for (int e = 0; e < E; ++e) {
            float mk = sum_k[e] * inv_seg;
            float mv = sum_v[e] * inv_seg;
            if (local_w == 0) {
                seg_mu_k[e] = mk;
                if (use_v) seg_mu_v[e] = mv;
            }
            s_xa += sum_k[e] * sm_ax0[d_base + e] + (use_v ? sum_v[e] * sm_ax0[D + d_base + e] : 0.0f);
        }
        s_xa = warp_sum_f32(s_xa);
        float n2 = 0.0f;
        #pragma unroll
        for (int e = 0; e < E; ++e) {
            ax_k[e] = sxxa_k[e] - (sum_k[e] * inv_seg) * s_xa;
            n2 += ax_k[e] * ax_k[e];
            if (use_v) {
                ax_v[e] = sxxa_v[e] - (sum_v[e] * inv_seg) * s_xa;
                n2 += ax_v[e] * ax_v[e];
            } else {
                ax_v[e] = 0.0f;
            }
        }
        float inv_n = 1.0f / fmaxf(sqrtf(warp_sum_f32(n2)), 1e-12f);
        #pragma unroll
        for (int e = 0; e < E; ++e) {
            ax_k[e] *= inv_n;
            if (use_v) ax_v[e] *= inv_n;
        }
        if (w_per_seg > 1) __syncthreads();

        // Pass 2: 2x-prefetched register-fused power iter 1 (reuse sum_k/sum_v as acc, mu from SMEM!)
        #pragma unroll
        for (int e = 0; e < E; ++e) { sum_k[e] = 0.0f; sum_v[e] = 0.0f; }
        for (int i = local_w; i < seg_len; i += 2 * w_per_seg) {
            int tok0 = (int)sm_perm[off + i];
            int tok1 = (int)sm_perm[off + i + w_per_seg];
            float xk0[E], xk1[E], xv0[E], xv1[E];
            load_vec_bf16<E>(k_sb + (size_t)tok0 * k_t_el, lane, xk0);
            load_vec_bf16<E>(k_sb + (size_t)tok1 * k_t_el, lane, xk1);
            if (use_v) {
                load_vec_bf16<E>(v_sb + (size_t)tok0 * v_t_el, lane, xv0);
                load_vec_bf16<E>(v_sb + (size_t)tok1 * v_t_el, lane, xv1);
            }
            float dot0 = 0.0f, dot1 = 0.0f;
            #pragma unroll
            for (int e = 0; e < E; ++e) {
                float ske = sm_sk[d_base + e];
                float mk = seg_mu_k[e];
                xk0[e] = xk0[e] * ske - mk; xk1[e] = xk1[e] * ske - mk;
                dot0 += xk0[e] * ax_k[e]; dot1 += xk1[e] * ax_k[e];
                if (use_v) {
                    float mv = seg_mu_v[e];
                    xv0[e] = xv0[e] * sv - mv; xv1[e] = xv1[e] * sv - mv;
                    dot0 += xv0[e] * ax_v[e]; dot1 += xv1[e] * ax_v[e];
                }
            }
            dot0 = warp_sum_f32(dot0);
            dot1 = warp_sum_f32(dot1);
            #pragma unroll
            for (int e = 0; e < E; ++e) {
                sum_k[e] += xk0[e] * dot0 + xk1[e] * dot1;
                if (use_v) sum_v[e] += xv0[e] * dot0 + xv1[e] * dot1;
            }
        }
        if (w_per_seg > 1) {
            float* w_dst = sm_vec + warp_id * 2 * D + d_base;
            #pragma unroll
            for (int e = 0; e < E; ++e) {
                w_dst[e] = sum_k[e];
                if (use_v) w_dst[D + e] = sum_v[e];
            }
            __syncthreads();
            #pragma unroll
            for (int e = 0; e < E; ++e) {
                float tk = 0.0f, tv = 0.0f;
                for (int w = 0; w < w_per_seg; ++w) {
                    const float* w_src = sm_vec + (seg * w_per_seg + w) * 2 * D + d_base;
                    tk += w_src[e];
                    if (use_v) tv += w_src[D + e];
                }
                sum_k[e] = tk;
                sum_v[e] = tv;
            }
            __syncthreads();
        }
        n2 = 0.0f;
        #pragma unroll
        for (int e = 0; e < E; ++e) {
            n2 += sum_k[e] * sum_k[e];
            if (use_v) n2 += sum_v[e] * sum_v[e];
        }
        inv_n = 1.0f / fmaxf(sqrtf(warp_sum_f32(n2)), 1e-12f);
        #pragma unroll
        for (int e = 0; e < E; ++e) {
            ax_k[e] = sum_k[e] * inv_n;
            if (use_v) ax_v[e] = sum_v[e] * inv_n;
        }

        // Pass 3: 2x-prefetched final projection proj = cent @ ax
        for (int i = local_w; i < seg_len; i += 2 * w_per_seg) {
            int tok0 = (int)sm_perm[off + i];
            int tok1 = (int)sm_perm[off + i + w_per_seg];
            float xk0[E], xk1[E], xv0[E], xv1[E];
            load_vec_bf16<E>(k_sb + (size_t)tok0 * k_t_el, lane, xk0);
            load_vec_bf16<E>(k_sb + (size_t)tok1 * k_t_el, lane, xk1);
            if (use_v) {
                load_vec_bf16<E>(v_sb + (size_t)tok0 * v_t_el, lane, xv0);
                load_vec_bf16<E>(v_sb + (size_t)tok1 * v_t_el, lane, xv1);
            }
            float dot0 = 0.0f, dot1 = 0.0f;
            #pragma unroll
            for (int e = 0; e < E; ++e) {
                float ske = sm_sk[d_base + e];
                float mk = seg_mu_k[e];
                dot0 += (xk0[e] * ske - mk) * ax_k[e];
                dot1 += (xk1[e] * ske - mk) * ax_k[e];
                if (use_v) {
                    float mv = seg_mu_v[e];
                    dot0 += (xv0[e] * sv - mv) * ax_v[e];
                    dot1 += (xv1[e] * sv - mv) * ax_v[e];
                }
            }
            dot0 = warp_sum_f32(dot0);
            dot1 = warp_sum_f32(dot1);
            if (lane == 0) {
                sm_proj[off + i] = dot0;
                sm_proj[off + i + w_per_seg] = dot1;
            }
        }

        // Hybrid warp-local + block bitonic sort (cuts 109 CTA sort barriers -> 20, 100% bit-identical!)
        __syncthreads();
        // Stage 1: k = 2..64 strictly inside 8 independent 64-element blocks (warps 0..7, 0 CTA barriers!)
        if (warp_id < 8) {
            const int blk_off = warp_id * 64;
            const int blk_in_seg = (blk_off % seg_len) >> 6;
            const bool asc64 = ((blk_in_seg & 1) == 0);
            for (int k = 2; k <= 64; k <<= 1) {
                for (int j = k >> 1; j > 0; j >>= 1) {
                    #pragma unroll
                    for (int idx = lane; idx < 64; idx += 32) {
                        int ixj = idx ^ j;
                        if (ixj > idx) {
                            bool asc = (k == 64) ? asc64 : ((idx & k) == 0);
                            float pa = sm_proj[blk_off + idx];
                            float pb = sm_proj[blk_off + ixj];
                            uint16_t ia = sm_perm[blk_off + idx];
                            uint16_t ib = sm_perm[blk_off + ixj];
                            bool do_swap = asc ? (pa > pb || (pa == pb && ia > ib))
                                               : (pa < pb || (pa == pb && ia < ib));
                            if (do_swap) {
                                sm_proj[blk_off + idx] = pb; sm_proj[blk_off + ixj] = pa;
                                sm_perm[blk_off + idx] = ib; sm_perm[blk_off + ixj] = ia;
                            }
                        }
                    }
                    __syncwarp();
                }
            }
        }
        // Stage 2: k = 128..seg_len (only j >= 64 needs __syncthreads(); j = 32..1 stays warp-local!)
        if (seg_len > 64) {
            __syncthreads();
            const int t_per_seg = NTHREADS >> lvl;
            const int s_seg = tid / t_per_seg;
            const int ltid = tid % t_per_seg;
            const int s_off = s_seg * seg_len;
            for (int k = 128; k <= seg_len; k <<= 1) {
                for (int j = k >> 1; j >= 64; j >>= 1) {
                    for (int idx = ltid; idx < seg_len; idx += t_per_seg) {
                        int ixj = idx ^ j;
                        if (ixj > idx) {
                            bool asc = ((idx & k) == 0);
                            float pa = sm_proj[s_off + idx];
                            float pb = sm_proj[s_off + ixj];
                            uint16_t ia = sm_perm[s_off + idx];
                            uint16_t ib = sm_perm[s_off + ixj];
                            bool do_swap = asc ? (pa > pb || (pa == pb && ia > ib))
                                               : (pa < pb || (pa == pb && ia < ib));
                            if (do_swap) {
                                sm_proj[s_off + idx] = pb; sm_proj[s_off + ixj] = pa;
                                sm_perm[s_off + idx] = ib; sm_perm[s_off + ixj] = ia;
                            }
                        }
                    }
                    __syncthreads();
                }
                if (warp_id < 8) {
                    const int blk_off = warp_id * 64;
                    const int seg_local_blk = blk_off % seg_len;
                    const bool asc = ((seg_local_blk & k) == 0);
                    for (int j = 32; j > 0; j >>= 1) {
                        #pragma unroll
                        for (int idx = lane; idx < 64; idx += 32) {
                            int ixj = idx ^ j;
                            if (ixj > idx) {
                                float pa = sm_proj[blk_off + idx];
                                float pb = sm_proj[blk_off + ixj];
                                uint16_t ia = sm_perm[blk_off + idx];
                                uint16_t ib = sm_perm[blk_off + ixj];
                                bool do_swap = asc ? (pa > pb || (pa == pb && ia > ib))
                                                   : (pa < pb || (pa == pb && ia < ib));
                                if (do_swap) {
                                    sm_proj[blk_off + idx] = pb; sm_proj[blk_off + ixj] = pa;
                                    sm_perm[blk_off + idx] = ib; sm_perm[blk_off + ixj] = ia;
                                }
                            }
                        }
                        __syncwarp();
                    }
                }
                __syncthreads();
            }
        } else {
            __syncthreads();
        }
    }

    uint16_t* dst = perm_out + ((size_t)bh * num_sb + sb) * 512;
    for (int i = tid; i < 512; i += NTHREADS) dst[i] = sm_perm[i];
}

extern "C" __global__ __launch_bounds__(512, 2) void bisect_superblock_v3_d64(
    const __nv_bfloat16* kf, const __nv_bfloat16* vf, const float* lm, const float* wd, const float* ax,
    uint16_t* po, int H_kv, int nsb, int kb, int kh, int kt, int vb, int vh, int vt, float lv) {
    bisect_superblock_v3_impl<64, 16>(kf, vf, lm, wd, ax, po, H_kv, nsb, kb, kh, kt, vb, vh, vt, lv);
}
extern "C" __global__ __launch_bounds__(512, 2) void bisect_superblock_v3_d128(
    const __nv_bfloat16* kf, const __nv_bfloat16* vf, const float* lm, const float* wd, const float* ax,
    uint16_t* po, int H_kv, int nsb, int kb, int kh, int kt, int vb, int vh, int vt, float lv) {
    bisect_superblock_v3_impl<128, 16>(kf, vf, lm, wd, ax, po, H_kv, nsb, kb, kh, kt, vb, vh, vt, lv);
}
extern "C" __global__ void bisect_superblock_v3_d256(
    const __nv_bfloat16* kf, const __nv_bfloat16* vf, const float* lm, const float* wd, const float* ax,
    uint16_t* po, int H_kv, int nsb, int kb, int kh, int kt, int vb, int vh, int vt, float lv) {
    bisect_superblock_v3_impl<256, 8>(kf, vf, lm, wd, ax, po, H_kv, nsb, kb, kh, kt, vb, vh, vt, lv);
}

// ============================================================================
// KERNEL 5: 4-Warp/Cell Fused Perm-Gather + Gauge/Stride/H_64 + Plane-Major Packer
//   Grid: (B * H_kv * C), Block: 128 (4 warps)
//   Eliminates all intermediate k_h, v_h, k_cells, v_cells allocations & copies!
// ============================================================================
template <int D>
__device__ void pack_cells_v3_fused_impl(
    const __nv_bfloat16* __restrict__ k_far,
    const __nv_bfloat16* __restrict__ v_far,
    const uint16_t* __restrict__ perm,
    const float* __restrict__ signs,
    const float* __restrict__ signs_k,
    const int* __restrict__ page_table,
    uint8_t* __restrict__ plane_p1,
    __nv_bfloat16* __restrict__ plane_mo,
    uint32_t* __restrict__ plane_v,
    __half* __restrict__ s_V_out,
    uint32_t* __restrict__ plane_k_lsb,
    float* __restrict__ raw_stats,
    float* __restrict__ v_tot2_out,
    int H_kv, int C,
    int k_b_str, int k_h_str, int k_t_str,
    int v_b_str, int v_h_str, int v_t_str,
    int stride_m, int max_pages, int page_off) {
    extern __shared__ uint8_t smem_raw[];
    float* s_buf = reinterpret_cast<float*>(smem_raw);             // [32, D]
    uint8_t* s_c01 = reinterpret_cast<uint8_t*>(s_buf + 32 * D);   // [32, D] (packed (c0<<2)|c1 in Pass A, v4 in Pass B)
    float* s_kerr2 = reinterpret_cast<float*>(s_c01 + 32 * D);     // [32]
    float* s_vn2 = s_kerr2 + 32;                                   // [32]
    float* s_dvn2 = s_vn2 + 32;                                    // [32]

    const int cell_flat = blockIdx.x;
    const int bh = cell_flat / C;
    const int b = bh / H_kv;
    const int h = bh % H_kv;
    const int c = cell_flat % C;
    const int sb = c >> 4;
    const int c_in_sb = c & 15;
    const int num_sb = C >> 4;
    const size_t out_cf = (page_table != nullptr)
        ? (((size_t)page_table[(size_t)b * max_pages + page_off + sb] * H_kv + h) * 16 + c_in_sb)
        : (size_t)cell_flat;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tg = lane & 3;

    const uint16_t* perm_cell = perm + ((size_t)bh * num_sb + sb) * 512 + c_in_sb * 32;
    const size_t k_t_el = (size_t)k_t_str * D;
    const size_t v_t_el = (size_t)v_t_str * D;
    const __nv_bfloat16* k_sb = k_far + ((size_t)b * k_b_str + (size_t)h * k_h_str + (size_t)sb * 512 * k_t_str) * D;
    const __nv_bfloat16* v_sb = v_far + ((size_t)b * v_b_str + (size_t)h * v_h_str + (size_t)sb * 512 * v_t_str) * D;
    const float* sk_ptr = (signs_k != nullptr) ? (signs_k + (size_t)bh * D) : nullptr;

    constexpr int P1_STRIDE = 2 * D + 8 * D + 64 + 64;
    uint8_t* p1_base = plane_p1 + out_cf * P1_STRIDE;
    __nv_bfloat16* k_bar_out = reinterpret_cast<__nv_bfloat16*>(p1_base);
    uint32_t* k_msb_out = reinterpret_cast<uint32_t*>(p1_base + 2 * D);
    __half* s_K_out = reinterpret_cast<__half*>(p1_base + 10 * D);
    __half* k_err_out = reinterpret_cast<__half*>(p1_base + 10 * D + 64);

    // ---- PASS A: Fused K perm-gather + gauge/stride/H_64 + 2+2-bit quantize ----
    for (int i = warp_id; i < 32; i += 4) {
        int tok = (int)perm_cell[i];
        float dummy_n2 = 0.0f;
        warp_transform_fwd<D>(k_sb + (size_t)tok * k_t_el, signs, sk_ptr, stride_m, 1.0f, s_buf + i * D, dummy_n2);
    }
    __syncthreads();

    for (int d = tid; d < D; d += 128) {
        float sum = 0.0f;
        #pragma unroll 8
        for (int i = 0; i < 32; ++i) sum += s_buf[i * D + d];
        __nv_bfloat16 cb = __float2bfloat16(sum * (1.0f / 32.0f));
        k_bar_out[d] = cb;
        float cbf = __bfloat162float(cb);
        #pragma unroll 8
        for (int i = 0; i < 32; ++i) s_buf[i * D + d] -= cbf;
    }
    __syncthreads();

    for (int i = warp_id; i < 32; i += 4) {
        float sq_sum = 0.0f;
        for (int d = lane; d < D; d += 32) {
            float v = s_buf[i * D + d];
            sq_sum += v * v;
        }
        #pragma unroll
        for (int mask = 16; mask >= 1; mask >>= 1) sq_sum += __shfl_xor_sync(0xffffffffu, sq_sum, mask);
        float r_i = fmaxf(sqrtf(sq_sum * (1.0f / (float)D)), 1e-7f);
        __half sk_h = __float2half(r_i * INV_ALPHA_2);
        if (lane == 0) s_K_out[i] = sk_h;
        float sk_f = __half2float(sk_h);
        float inv_reff = 1.0f / fmaxf(sk_f * ALPHA_2, 1e-7f);

        float err_sq = 0.0f;
        for (int d = lane; d < D; d += 32) {
            float dv = s_buf[i * D + d];
            float u = dv * inv_reff;
            int sgn = (u >= 0.0f) ? 1 : 0;
            float au = fabsf(u);
            int outer = (au >= 0.981599f) ? 1 : 0;
            int c0 = sgn ? (outer ? 3 : 2) : (outer ? 0 : 1);
            int c1 = !outer
                ? ((au >= 0.23046875f) + (au >= 0.453125f) + (au >= 0.71875f))
                : ((au >= 1.3125f) + (au >= 1.75f) + (au >= 2.375f));
            s_c01[i * D + d] = (uint8_t)((c0 << 2) | c1);
            float k2v = outer ? (sgn ? 2.5f : -2.5f) : (sgn ? 0.75f : -0.75f);
            float diff = dv - sk_f * k2v;
            err_sq += diff * diff;
        }
        #pragma unroll
        for (int mask = 16; mask >= 1; mask >>= 1) err_sq += __shfl_xor_sync(0xffffffffu, err_sq, mask);
        if (lane == 0) {
            __half kerr_h = __float2half(sqrtf(err_sq * (1.0f / (float)D)));
            k_err_out[i] = kerr_h;
            float ke_f = __half2float(kerr_h);
            s_kerr2[i] = ke_f * ke_f;
        }
    }
    __syncthreads();

    // 4-warp parallel K bit-packing (single s_c01 byte read -> 2x fewer SMEM loads & +33-100% occupancy!)
    {
        constexpr int K_TILES = D / 32;
        uint32_t* k_lsb_base = plane_k_lsb + out_cf * (2 * K_TILES * 32);
        for (int t = warp_id; t < 2 * K_TILES; t += 4) {
            int mt = t / K_TILES;
            int kt = t % K_TILES;
            int r0 = mt * 16 + gid;
            int r1 = r0 + 8;
            int k0 = kt * 32 + 4 * tg;
            int k1 = k0 + 16;
            uint32_t wm = 0u, wl = 0u;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t p00 = s_c01[r0 * D + k0 + j];
                uint32_t p10 = s_c01[r1 * D + k0 + j];
                uint32_t p01 = s_c01[r0 * D + k1 + j];
                uint32_t p11 = s_c01[r1 * D + k1 + j];
                wm |= (p00 >> 2) << (4 * j);
                wm |= (p10 >> 2) << (4 * j + 2);
                wm |= (p01 >> 2) << (16 + 4 * j);
                wm |= (p11 >> 2) << (16 + 4 * j + 2);
                wl |= (p00 & 3u) << (4 * j);
                wl |= (p10 & 3u) << (4 * j + 2);
                wl |= (p01 & 3u) << (16 + 4 * j);
                wl |= (p11 & 3u) << (16 + 4 * j + 2);
            }
            int tile_off = t * 32 + lane;
            k_msb_out[tile_off] = wm;
            k_lsb_base[tile_off] = wl;
        }
    }
    __syncthreads();

    // ---- PASS B: Fused V perm-gather + stride/H_64 + 4-bit quantize ----
    for (int i = warp_id; i < 32; i += 4) {
        int tok = (int)perm_cell[i];
        float vn2 = 0.0f;
        warp_transform_fwd<D>(v_sb + (size_t)tok * v_t_el, signs, nullptr, stride_m, 1.0f, s_buf + i * D, vn2);
        if (lane == 0) s_vn2[i] = vn2;
    }
    __syncthreads();

    __nv_bfloat16* v_bar_out = plane_mo + out_cf * D;
    for (int d = tid; d < D; d += 128) {
        float sum = 0.0f;
        #pragma unroll 8
        for (int i = 0; i < 32; ++i) sum += s_buf[i * D + d];
        __nv_bfloat16 vb = __float2bfloat16(sum * (1.0f / 32.0f));
        v_bar_out[d] = vb;
        float vbf = __bfloat162float(vb);
        #pragma unroll 8
        for (int i = 0; i < 32; ++i) s_buf[i * D + d] -= vbf;
    }
    __syncthreads();

    const float v4_pos[8] = {0.125f, 0.375f, 0.625f, 0.9375f, 1.25f, 1.625f, 2.0f, 2.75f};
    for (int i = warp_id; i < 32; i += 4) {
        float dv_n2 = 0.0f;
        for (int d = lane; d < D; d += 32) {
            float dv = s_buf[i * D + d];
            dv_n2 += dv * dv;
        }
        #pragma unroll
        for (int mask = 16; mask >= 1; mask >>= 1) dv_n2 += __shfl_xor_sync(0xffffffffu, dv_n2, mask);
        float inv_rv = 1.0f / fmaxf(sqrtf(dv_n2 * (1.0f / (float)D)), 1e-7f);

        float dot_dv_mu = 0.0f, mu2 = 0.0f;
        for (int d = lane; d < D; d += 32) {
            float dv = s_buf[i * D + d];
            float u = dv * inv_rv;
            int sgn = (u >= 0.0f) ? 1 : 0;
            float au = fabsf(u);
            int mag = (au >= 0.25f) + (au >= 0.50f) + (au >= 0.78125f)
                    + (au >= 1.09375f) + (au >= 1.4375f) + (au >= 1.8125f) + (au >= 2.375f);
            s_c01[i * D + d] = (uint8_t)((sgn << 3) | mag);
            float mu = sgn ? v4_pos[mag] : -v4_pos[mag];
            dot_dv_mu += dv * mu;
            mu2 += mu * mu;
        }
        #pragma unroll
        for (int mask = 16; mask >= 1; mask >>= 1) {
            dot_dv_mu += __shfl_xor_sync(0xffffffffu, dot_dv_mu, mask);
            mu2 += __shfl_xor_sync(0xffffffffu, mu2, mask);
        }
        if (lane == 0) {
            s_V_out[out_cf * 32 + i] = __float2half(fmaxf(0.0f, dot_dv_mu / fmaxf(mu2, 1e-7f)));
            s_dvn2[i] = dv_n2;
        }
    }
    __syncthreads();

    if (warp_id == 0) {
        float vn2_i = s_vn2[lane];
        float v_max_norm = sqrtf(vn2_i);
        float v_n2_sum = vn2_i;
        float dv_n2_sum = s_dvn2[lane];
        float ke2_sum = s_kerr2[lane];
        #pragma unroll
        for (int mask = 16; mask >= 1; mask >>= 1) {
            v_max_norm = fmaxf(v_max_norm, __shfl_xor_sync(0xffffffffu, v_max_norm, mask));
            v_n2_sum  += __shfl_xor_sync(0xffffffffu, v_n2_sum, mask);
            dv_n2_sum += __shfl_xor_sync(0xffffffffu, dv_n2_sum, mask);
            ke2_sum   += __shfl_xor_sync(0xffffffffu, ke2_sum, mask);
        }
        if (lane == 0) {
            raw_stats[(size_t)cell_flat * 3 + 0] = v_max_norm;
            raw_stats[(size_t)cell_flat * 3 + 1] = sqrtf(dv_n2_sum * (1.0f / 32.0f));
            raw_stats[(size_t)cell_flat * 3 + 2] = sqrtf(ke2_sum * (1.0f / 32.0f));
            v_tot2_out[(size_t)cell_flat] = v_n2_sum * (1.0f / 32.0f);
        }
    }
    // 4-warp parallel V bit-packing!
    {
        constexpr int D_TILES = D / 16;
        uint32_t* pv_base = plane_v + out_cf * (D_TILES * 2 * 32);
        for (int t = warp_id; t < D_TILES * 2; t += 4) {
            int dt = t >> 1;
            int tt = t & 1;
            int d0 = dt * 16 + gid;
            int d1 = d0 + 8;
            int i0 = tt * 16 + 4 * tg;
            uint32_t lo16 = ((uint32_t)s_c01[(i0 + 0) * D + d0])
                          | (((uint32_t)s_c01[(i0 + 1) * D + d0]) << 4)
                          | (((uint32_t)s_c01[(i0 + 2) * D + d0]) << 8)
                          | (((uint32_t)s_c01[(i0 + 3) * D + d0]) << 12);
            uint32_t hi16 = ((uint32_t)s_c01[(i0 + 0) * D + d1])
                          | (((uint32_t)s_c01[(i0 + 1) * D + d1]) << 4)
                          | (((uint32_t)s_c01[(i0 + 2) * D + d1]) << 8)
                          | (((uint32_t)s_c01[(i0 + 3) * D + d1]) << 12);
            pv_base[t * 32 + lane] = lo16 | (hi16 << 16);
        }
    }
}

extern "C" __global__ void pack_cells_v3_fused_d64(
    const __nv_bfloat16* kf, const __nv_bfloat16* vf, const uint16_t* pm,
    const float* sg, const float* sk, const int* pt, uint8_t* p1, __nv_bfloat16* mo, uint32_t* pv,
    __half* sv, uint32_t* kl, float* rs, float* vt,
    int H_kv, int C, int kb, int kh, int kt, int vb, int vh, int vt_s, int sm, int mp, int po) {
    pack_cells_v3_fused_impl<64>(kf, vf, pm, sg, sk, pt, p1, mo, pv, sv, kl, rs, vt, H_kv, C, kb, kh, kt, vb, vh, vt_s, sm, mp, po);
}
extern "C" __global__ void pack_cells_v3_fused_d128(
    const __nv_bfloat16* kf, const __nv_bfloat16* vf, const uint16_t* pm,
    const float* sg, const float* sk, const int* pt, uint8_t* p1, __nv_bfloat16* mo, uint32_t* pv,
    __half* sv, uint32_t* kl, float* rs, float* vt,
    int H_kv, int C, int kb, int kh, int kt, int vb, int vh, int vt_s, int sm, int mp, int po) {
    pack_cells_v3_fused_impl<128>(kf, vf, pm, sg, sk, pt, p1, mo, pv, sv, kl, rs, vt, H_kv, C, kb, kh, kt, vb, vh, vt_s, sm, mp, po);
}
extern "C" __global__ void pack_cells_v3_fused_d256(
    const __nv_bfloat16* kf, const __nv_bfloat16* vf, const uint16_t* pm,
    const float* sg, const float* sk, const int* pt, uint8_t* p1, __nv_bfloat16* mo, uint32_t* pv,
    __half* sv, uint32_t* kl, float* rs, float* vt,
    int H_kv, int C, int kb, int kh, int kt, int vb, int vh, int vt_s, int sm, int mp, int po) {
    pack_cells_v3_fused_impl<256>(kf, vf, pm, sg, sk, pt, p1, mo, pv, sv, kl, rs, vt, H_kv, C, kb, kh, kt, vb, vh, vt_s, sm, mp, po);
}

// ============================================================================
// KERNEL 6 (P2): Fused SB0 Cauchy-Schwarz Dual Gauge (512T = 16 warps for 2x MLP!)
//   Grid: (B * H_kv,), Block: 512 (16 warps)
// ============================================================================
template <int D>
__device__ void compute_sb0_gauge_v3_impl(
    const __nv_bfloat16* __restrict__ k_sb0,
    const __nv_bfloat16* __restrict__ q_sb0,
    const float* __restrict__ signs,
    float* __restrict__ lam_out,
    float* __restrict__ sq_out,
    float* __restrict__ sk_out,
    int H_kv, int G, int SB, int d_rot, int stride_m,
    int k_b_str, int k_h_str, int k_t_str,
    int q_b_str, int q_h_str, int q_t_str) {
    constexpr int E = D / 32;
    extern __shared__ uint8_t smem_raw[];
    float* sm_vec = reinterpret_cast<float*>(smem_raw);  // [16, D]
    float* sm_sk2 = sm_vec + 16 * D;                     // [D]
    float* sm_sq2 = sm_sk2 + D;                          // [D]
    float* sm_raw = sm_sq2 + D;                          // [D]

    const int bh = blockIdx.x;
    const int b = bh / H_kv;
    const int h = bh % H_kv;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int d_base = lane * E;
    const float inv_sb = 1.0f / (float)SB;

    const size_t k_t_el = (size_t)k_t_str * D;
    const __nv_bfloat16* k_ptr = k_sb0 + ((size_t)b * k_b_str + (size_t)h * k_h_str) * D;

    // Pass 1: mean(k_sb0)
    float ks[E];
    #pragma unroll
    for (int e = 0; e < E; ++e) ks[e] = 0.0f;
    for (int t = warp_id; t < SB; t += 16) {
        float xk[E];
        load_vec_bf16<E>(k_ptr + (size_t)t * k_t_el, lane, xk);
        #pragma unroll
        for (int e = 0; e < E; ++e) ks[e] += xk[e];
    }
    #pragma unroll
    for (int e = 0; e < E; ++e) sm_vec[warp_id * D + d_base + e] = ks[e];
    __syncthreads();
    float mu_k[E];
    #pragma unroll
    for (int e = 0; e < E; ++e) {
        float s = 0.0f;
        #pragma unroll
        for (int w = 0; w < 16; ++w) s += sm_vec[w * D + d_base + e];
        mu_k[e] = s * inv_sb;
    }
    __syncthreads();

    // Pass 2: centered variance E[(k - mu_k)^2]
    float kv2[E];
    #pragma unroll
    for (int e = 0; e < E; ++e) kv2[e] = 0.0f;
    for (int t = warp_id; t < SB; t += 16) {
        float xk[E];
        load_vec_bf16<E>(k_ptr + (size_t)t * k_t_el, lane, xk);
        #pragma unroll
        for (int e = 0; e < E; ++e) {
            float d = xk[e] - mu_k[e];
            kv2[e] += d * d;
        }
    }
    #pragma unroll
    for (int e = 0; e < E; ++e) sm_vec[warp_id * D + d_base + e] = kv2[e];
    __syncthreads();
    for (int d = tid; d < D; d += 512) {
        float s = 0.0f;
        #pragma unroll
        for (int w = 0; w < 16; ++w) s += sm_vec[w * D + d];
        sm_sk2[d] = s * inv_sb;
    }
    __syncthreads();

    // Pass 3: E[q^2] across G heads x SB tokens (or 1.0 if q_sb0 == nullptr)
    if (q_sb0 != nullptr) {
        const size_t q_t_el = (size_t)q_t_str * D;
        const size_t q_h_el = (size_t)q_h_str * D;
        const __nv_bfloat16* q_base = q_sb0 + ((size_t)b * q_b_str + (size_t)(h * G) * q_h_str) * D;
        float qv2[E];
        #pragma unroll
        for (int e = 0; e < E; ++e) qv2[e] = 0.0f;
        const int tot_q = G * SB;
        for (int idx = warp_id; idx < tot_q; idx += 16) {
            int g = idx / SB;
            int t = idx % SB;
            float xq[E];
            load_vec_bf16<E>(q_base + (size_t)g * q_h_el + (size_t)t * q_t_el, lane, xq);
            #pragma unroll
            for (int e = 0; e < E; ++e) qv2[e] += xq[e] * xq[e];
        }
        #pragma unroll
        for (int e = 0; e < E; ++e) sm_vec[warp_id * D + d_base + e] = qv2[e];
        __syncthreads();
        const float inv_q = 1.0f / (float)tot_q;
        for (int d = tid; d < D; d += 512) {
            float s = 0.0f;
            #pragma unroll
            for (int w = 0; w < 16; ++w) s += sm_vec[w * D + d];
            sm_sq2[d] = s * inv_q;
        }
    } else {
        for (int d = tid; d < D; d += 512) sm_sq2[d] = 1.0f;
    }
    __syncthreads();

    // Tie NeoX rotary pairs (r, r + d_rot/2) and compute log(raw_lam)
    const int hr = d_rot >> 1;
    float log_sum = 0.0f;
    for (int d = tid; d < D; d += 512) {
        float sk2_d, sq2_d;
        if (d < d_rot) {
            int r = (d < hr) ? d : (d - hr);
            sk2_d = 0.5f * (sm_sk2[r] + sm_sk2[r + hr]);
            sq2_d = 0.5f * (sm_sq2[r] + sm_sq2[r + hr]);
        } else {
            sk2_d = sm_sk2[d];
            sq2_d = sm_sq2[d];
        }
        float rl = sqrtf(sqrtf(fmaxf(sk2_d, 1e-12f)) / sqrtf(fmaxf(sq2_d, 1e-12f)));
        sm_raw[d] = rl;
        log_sum += logf(fmaxf(rl, 1e-6f));
    }
    log_sum = warp_sum_f32(log_sum);
    if (lane == 0) sm_vec[warp_id] = log_sum;
    __syncthreads();
    float tot_log = sm_vec[lane & 15];
    #pragma unroll
    for (int mask = 8; mask >= 1; mask >>= 1) tot_log += __shfl_xor_sync(0xffffffffu, tot_log, mask);
    const float inv_gm = expf(-tot_log / (float)D);

    for (int d = tid; d < D; d += 512) {
        float lam = fminf(fmaxf(sm_raw[d] * inv_gm, 0.25f), 4.0f);
        lam_out[(size_t)bh * D + d] = lam;
        int j_out = (stride_m > 1) ? ((d % stride_m) * 64 + (d / stride_m)) : d;
        float sg = signs[j_out];
        sq_out[(size_t)bh * D + j_out] = sg * lam;
        sk_out[(size_t)bh * D + j_out] = sg / lam;
    }
}

extern "C" __global__ void compute_sb0_gauge_v3_d64(
    const __nv_bfloat16* ks, const __nv_bfloat16* qs, const float* sg,
    float* lo, float* sqo, float* sko,
    int H_kv, int G, int SB, int dr, int sm, int kb, int kh, int kt, int qb, int qh, int qt) {
    compute_sb0_gauge_v3_impl<64>(ks, qs, sg, lo, sqo, sko, H_kv, G, SB, dr, sm, kb, kh, kt, qb, qh, qt);
}
extern "C" __global__ void compute_sb0_gauge_v3_d128(
    const __nv_bfloat16* ks, const __nv_bfloat16* qs, const float* sg,
    float* lo, float* sqo, float* sko,
    int H_kv, int G, int SB, int dr, int sm, int kb, int kh, int kt, int qb, int qh, int qt) {
    compute_sb0_gauge_v3_impl<128>(ks, qs, sg, lo, sqo, sko, H_kv, G, SB, dr, sm, kb, kh, kt, qb, qh, qt);
}
extern "C" __global__ void compute_sb0_gauge_v3_d256(
    const __nv_bfloat16* ks, const __nv_bfloat16* qs, const float* sg,
    float* lo, float* sqo, float* sko,
    int H_kv, int G, int SB, int dr, int sm, int kb, int kh, int kt, int qb, int qh, int qt) {
    compute_sb0_gauge_v3_impl<256>(ks, qs, sg, lo, sqo, sko, H_kv, G, SB, dr, sm, kb, kh, kt, qb, qh, qt);
}

// ============================================================================
// KERNEL 7 (P3): Fused Exact Sink+Tail FWHT Transform (14 PyTorch ops -> 1 launch!)
//   Grid: (B * H_kv, (T_ex + 3) / 4), Block: 128 (4 warps = 4 tokens/CTA)
// ============================================================================
template <int D>
__device__ void transform_exact_v3_impl(
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const float* __restrict__ signs,
    const float* __restrict__ signs_k,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    __nv_bfloat16* __restrict__ k_raw_out,
    __nv_bfloat16* __restrict__ v_raw_out,
    int H_kv, int T_ex, int stride_m,
    int k_b_str, int k_h_str, int k_t_str,
    int v_b_str, int v_h_str, int v_t_str,
    int out_tok_stride, int out_tok_off,
    int raw_tok_stride, int raw_tok_off) {
    const int bh = blockIdx.x;
    const int b = bh / H_kv;
    const int h = bh % H_kv;
    const int warp_id = threadIdx.x >> 5;
    const int t = blockIdx.y * 4 + warp_id;
    if (t >= T_ex) return;

    const float* sk_ptr = (signs_k != nullptr) ? (signs_k + (size_t)bh * D) : nullptr;
    const __nv_bfloat16* ki = k_in + ((size_t)b * k_b_str + (size_t)h * k_h_str + (size_t)t * k_t_str) * D;
    const __nv_bfloat16* vi = v_in + ((size_t)b * v_b_str + (size_t)h * v_h_str + (size_t)t * v_t_str) * D;
    __nv_bfloat16* ko = k_out + ((size_t)bh * out_tok_stride + (size_t)(out_tok_off + t)) * D;
    __nv_bfloat16* vo = v_out + ((size_t)bh * out_tok_stride + (size_t)(out_tok_off + t)) * D;

    if (k_raw_out != nullptr && v_raw_out != nullptr) {
        const int lane = threadIdx.x & 31;
        constexpr int VEC2 = D / 64;
        const uint32_t* ki32 = reinterpret_cast<const uint32_t*>(ki);
        const uint32_t* vi32 = reinterpret_cast<const uint32_t*>(vi);
        uint32_t* kr32 = reinterpret_cast<uint32_t*>(
            k_raw_out + ((size_t)bh * raw_tok_stride + (size_t)(raw_tok_off + t)) * D);
        uint32_t* vr32 = reinterpret_cast<uint32_t*>(
            v_raw_out + ((size_t)bh * raw_tok_stride + (size_t)(raw_tok_off + t)) * D);
        #pragma unroll
        for (int i = 0; i < VEC2; ++i) {
            int j = lane + i * 32;
            kr32[j] = ki32[j];
            vr32[j] = vi32[j];
        }
    }

    warp_transform_fwd_to_bf16<D>(ki, signs, sk_ptr, stride_m, ko);
    warp_transform_fwd_to_bf16<D>(vi, signs, nullptr, stride_m, vo);
}

extern "C" __global__ void transform_exact_v3_d64(
    const __nv_bfloat16* ki, const __nv_bfloat16* vi, const float* sg, const float* sk,
    __nv_bfloat16* ko, __nv_bfloat16* vo, __nv_bfloat16* kro, __nv_bfloat16* vro,
    int H_kv, int T_ex, int sm, int kb, int kh, int kt, int vb, int vh, int vt, int ots, int oto, int rts, int rto) {
    transform_exact_v3_impl<64>(ki, vi, sg, sk, ko, vo, kro, vro, H_kv, T_ex, sm, kb, kh, kt, vb, vh, vt, ots, oto, rts, rto);
}
extern "C" __global__ void transform_exact_v3_d128(
    const __nv_bfloat16* ki, const __nv_bfloat16* vi, const float* sg, const float* sk,
    __nv_bfloat16* ko, __nv_bfloat16* vo, __nv_bfloat16* kro, __nv_bfloat16* vro,
    int H_kv, int T_ex, int sm, int kb, int kh, int kt, int vb, int vh, int vt, int ots, int oto, int rts, int rto) {
    transform_exact_v3_impl<128>(ki, vi, sg, sk, ko, vo, kro, vro, H_kv, T_ex, sm, kb, kh, kt, vb, vh, vt, ots, oto, rts, rto);
}
extern "C" __global__ void transform_exact_v3_d256(
    const __nv_bfloat16* ki, const __nv_bfloat16* vi, const float* sg, const float* sk,
    __nv_bfloat16* ko, __nv_bfloat16* vo, __nv_bfloat16* kro, __nv_bfloat16* vro,
    int H_kv, int T_ex, int sm, int kb, int kh, int kt, int vb, int vh, int vt, int ots, int oto, int rts, int rto) {
    transform_exact_v3_impl<256>(ki, vi, sg, sk, ko, vo, kro, vro, H_kv, T_ex, sm, kb, kh, kt, vb, vh, vt, ots, oto, rts, rto);
}
