# IsoCast v3 Kernel ABI Specification (`Martingale Posterior Attention`)

This document freezes the exact mathematical equations, IEEE FP8 E4M3 codebook hex constants, warp-MMA-native bit-packing layouts, 128 B-aligned plane-major (SoA) KV memory layout, strictly local (worklist-free, zero-$C_{\text{act}}$) routing predicates, and numerical parity gates for the pure-CuTeDSL SM120 decode engine ([`isocast_cutedsl.py`](isocast_cutedsl.py)) targeting **NVIDIA RTX PRO 6000 Blackwell Workstation Edition (`sm_120` / GB202)**.

Reference implementation: [`isometric_cascade_attn.py`](isometric_cascade_attn.py) (`CFG.set_math_version("v3")`, default).
Verification suites: [`test_isocast_reference.py`](test_isocast_reference.py), [`test_isocast_cutedsl.py`](test_isocast_cutedsl.py), [`test_paged_production.py`](test_paged_production.py).

---

## 1. Target Hardware & Tensor Core ISA Contract (`sm_120`)

- **Target GPU:** NVIDIA RTX PRO 6000 Blackwell Workstation (`sm_120` / GB202): 188 SMs, 128 MiB L2 cache, 1,792 GB/s GDDR7.
- **Critical `sm_120` vs. `sm_100` ISA Constraint:** `sm_120` does **not** expose datacenter `sm_100` `tcgen05.mma` or Tensor Memory (TMEM). Tensor Core MMA is emitted via **inline PTX SM89-compat atoms** (`mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` inside CuTeDSL `@dsl_user_op` wrappers in [`isocast_cutedsl.py`](isocast_cutedsl.py)):
  - **Pass-1 `K @ Q` (2-bit MSB keys, swapped operands `A = K_tile` of $M \in \{32, 64\}$ tokens, `B = Q_group` of $N = 8$; pad $G = 4 \to 8$, no padding needed for $G = 8$, shared-prefix $B = 2 / G = 4$, or 2-token speculative/chunked decode $T_q = 2 / G = 4$):**
    First form scaled transformed query $q_g = \tilde{q}_g / \sqrt{D}$ (folding `q_scale = 1/sqrt(D)` before quantization!). Two valid `sm_120` MMA options exist:
    - **Option B (Recommended for exact FP32-`Q` parity — `maxRL2 <= 0.0005`):** Unpack 4 `k_msb` FP8 E4M3 bytes via `__byte_perm`, widen via `cvt.rn.f16x2.e4m3x2` (exact, zero error because `{-2.5, -0.75, +0.75, +2.5}` are exact in FP16), and execute FP16 `mma.sync.aligned.m16n8k16` with FP16 $q_g$. **CRITICAL K-permutation & A-register order:** Because Section 2.2's pre-swizzled `k_msb` puts `k = k_tile*32 + 4*t_grp + (0..3)` in `{a0, a1}` (`+16` in `{a2, a3}`), pass row-interleaved widened A-registers **`{A0, A1, A2, A3} = {widen_lo(a0), widen_lo(a1), widen_hi(a0), widen_hi(a1)}`** (NOT `{lo(a0), hi(a0), ...}`) and load operand `B` (`q_g` for head `g = gid = tid >> 2`) into `{B0, B1}` with the **identical K-permutation** (`B0 = q_g[k_tile*32 + 4*t_grp + {0,1}]`, `B1 = q_g[k_tile*32 + 4*t_grp + {2,3}]` for `{a0, a1}`, and `+16` for `{a2, a3}`)—zero extra instructions since `q_g` is loaded once per CTA, and exact dot product by K-permutation invariance. Pass-1 arithmetic intensity is `46.3 FLOPs/Byte` (`65,536 FLOPs / 1,416 B` per cell), requiring only `83 TFLOPS` to saturate 100% of `1,792 GB/s` GDDR7 — well within `sm_120` FP16 Tensor Core peak. Multiply epilogue by `s_{K,i}` ONLY.
    - **Option A (Native FP8 `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32`):** Quantize scaled $q_g = \tilde{q}_g / \sqrt{D}$ once per CTA in registers to FP8 E4M3 with per-head scale $s_{Q,g} = \max(\max_j |q_{g,j}| / 448.0,\, 10^{-12})$ (`q_fp8 = float8_e4m3fn(q_g / s_{Q,g})`), unpack `k_msb` directly into `{a0, a1, a2, a3}` via `__byte_perm`, and multiply epilogue by **`s_{Q,g} * s_{K,i}` ONLY**. *Parity note:* Quantizing $q_g$ to 3-bit-mantissa FP8 adds negligible error vs. exact continuous keys (`+0.02%` logit RMSE) but introduces `~0.02–0.07` `rel_L2` drift relative to an FP32-$q_g$ reference; if Option A is chosen, Gate 1 must compare against the FP8-$q_g$-matched Pass-1 reference and verify zero held-out `KL_far` regression.
  - **Pass-2 `P @ V` (Tier-1 & Tier-2 values — swapped operands `V^T @ P^T` cut MMAs by `2x`):** Execute `mma.sync.aligned.m16n8k16` in **FP16 or BF16** (do **not** quantize softmax weights $w_{i,g} s_{V,i}$ to FP8 E4M3, as needle dynamic range degrades under 4-bit exponent) using **swapped operands `A = V_centered^T` (`[D, 32]`, `M = 16` along `D`, `K = 16` along the 32 cell tokens — 100% utilized) and `B = P_scaled^T` (`[32, 8]`, `N = 8` along padded `G`)**. This halves Pass-2 Tensor Core work from `32` to **`16` `m16n8k16` MMAs per cell** at $D = 128$ and allows `v_4b` to be pre-swizzled into warp-MMA `A`-fragment order identically to `k_msb`. Unpack 4-bit `v_4b` to FP8 E4M3 via 2-register `__byte_perm` LUT (**must mask `c4 & 0x7777u`**, see Section 2.4) + inverted sign bit and widen via `cvt.rn.f16x2.e4m3x2` (or direct `half2` LUT).
- **CUDA-Graph Capture Requirement:** Zero host/device synchronization and fixed grid dimensions per sequence-length bucket (`H_kv * M_splits`, e.g., $M_{\text{splits}} \in \{16 \dots 24\}$) so full 32-layer E2E decode captures cleanly in `torch.cuda.CUDAGraph`.

---

## 2. Exact IEEE FP8 E4M3-Snapped Codebooks & Warp-MMA Bit Packing

Every codebook entry below is an **exact** IEEE FP8 E4M3 (`torch.float8_e4m3fn`) representable value (zero runtime rounding drift vs. the FP32 reference).

### 2.1 Coarse 2-Bit MSB Key Codebook (`k_msb`) & Single-$\alpha_2$ Scale Contract

- **Encode-time scale absorption ($\alpha_2 = 1.6553$):**
  Given centered key residual $\delta_i = \tilde{k}_i - \bar{k}_c \in \mathbb{R}^D$ and true RMS $r_i = \max\!\left(\sqrt{\frac{1}{D}\|\delta_i\|_2^2},\, 10^{-7}\right)$, store **one** FP16 scale per token:
  $$s_{K,i} = \mathrm{fp16}\!\left(\frac{r_i}{\alpha_2}\right), \qquad \alpha_2 = 1.6553.$$
  Define effective RMS $r_{i,\text{eff}} = \max(\mathrm{fp32}(s_{K,i}) \cdot \alpha_2,\, 10^{-7})$ and normalized residual $u_i = \delta_i / r_{i,\text{eff}}$.
- **Monotone 2-bit code assignment** (outer threshold $\tau_{\text{out}} = 0.981599$, `outer = (|u| >= 0.981599)`):

| 2-bit Code `c0` | Condition on $u_{i,j}$ | Exact Value | IEEE FP8 E4M3 Hex | `sgn` (`c0 >> 1`) | `outer` (`1 ^ (sgn ^ (c0 & 1))`) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `00` (`0`) | $u_{i,j} \le -0.981599$ | `-2.50` | `0xC2` | `0` (`-`) | `1` (outer) |
| `01` (`1`) | $-0.981599 < u_{i,j} < 0$ | `-0.75` | `0xB4` | `0` (`-`) | `0` (inner) |
| `10` (`2`) | $0 \le u_{i,j} < +0.981599$ | `+0.75` | `0x34` | `1` (`+`) | `0` (inner) |
| `11` (`3`) | $u_{i,j} \ge +0.981599$ | `+2.50` | `0x42` | `1` (`+`) | `1` (outer) |

- **Little-endian `prmt.b32` LUT constant:** **`0x4234B4C2u`** (byte 0 = `0xC2`, byte 1 = `0xB4`, byte 2 = `0x34`, byte 3 = `0x42`).
- **Coarse key reconstruction & stored RMSE:**
  $$\hat{\delta}_i^{(1)} = s_{K,i} \cdot \mathrm{LUT}_{2\text{b}}(c_{0,i}), \qquad e_i = \mathrm{fp16}\!\left(\sqrt{\frac{1}{D}\|\delta_i - \hat{\delta}_i^{(1)}\|_2^2}\right).$$
- **CRITICAL — Avoid Double-$\alpha_2$ Division & Fold $1/\sqrt{D}$ Into $q_g$:**
  - **Pass-1 epilogue:** Because $\alpha_2$ is already absorbed into stored $s_{K,i}$ and $1/\sqrt{D}$ is folded into $q_g = \tilde{q}_g / \sqrt{D}$ (and hence into $s_{Q,g} = \max(\max_j |q_{g,j}| / 448.0,\, 10^{-12})$ under Option A), multiply the Pass-1 MMA dot product by **`s_{K,i}`** (Option B) or **`s_{Q,g} * s_{K,i}`** (Option A) **ONLY** — do **not** divide by `1.6553` or $\sqrt{D}$ a second time!
  - **Pass-2 Tier-2 fine key:** Multiply the 4-bit nested codebook value by **`s_{K,i} * 1.6553`** (keeping the 4-bit table in unit-$\mathcal{N}(0,1)$ scale with zero extra scale bytes).

### 2.2 Warp-MMA-Native Pre-Swizzled Nibble-Interleaved 2-Bit Packing (`k_msb` and `k_lsb`)

To feed `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32` with **zero shared memory and zero warp shuffles**, pre-swizzle each cell's $N \times D$ two-bit codes at pack time into `[N/16, D/32, 32]` `uint32_t` words (`8` MMA tiles $\times$ `128 B/tile` = `1,024 B/cell` at $D = 128$, zero extra bytes).

For MMA tile `(m_tile in 0..1, k_tile in 0..D/32-1)` and warp lane `tid in 0..31` (`gid = tid >> 2` $\in 0\dots 7$, `t_grp = tid & 3` $\in 0\dots 3$), pack the **exact 16 two-bit codes owned by lane `tid`'s four A-operand registers `{a0, a1, a2, a3}`** into `uint32_t w = plane[c, m_tile, k_tile, tid]` in nibble-interleaved order:
- `a0` (`row = m_tile*16 + gid`, `k = k_tile*32 + 4*t_grp + (0..3)`) at bit offsets `0, 4, 8, 12`
- `a1` (`row = m_tile*16 + gid + 8`, `k = k_tile*32 + 4*t_grp + (0..3)`) at bit offsets `2, 6, 10, 14`
- `a2` (`row = m_tile*16 + gid`, `k = k_tile*32 + 16 + 4*t_grp + (0..3)`) at bit offsets `16, 20, 24, 28`
- `a3` (`row = m_tile*16 + gid + 8`, `k = k_tile*32 + 16 + 4*t_grp + (0..3)`) at bit offsets `18, 22, 26, 30`

All 32 warp lanes issue **one coalesced 128 B sector load** and unpack directly into `{a0, a1, a2, a3}` in 4 masks + 4 `prmt.b32`:

```cpp
constexpr uint32_t K_MSB_FP8_LUT = 0x4234B4C2u; // {-2.5, -0.75, +0.75, +2.5}
uint32_t w    = plane_k_msb[cell, m_tile, k_tile, tid];
uint32_t a0   = __byte_perm(K_MSB_FP8_LUT, 0u,  w        & 0x3333u);
uint32_t a1   = __byte_perm(K_MSB_FP8_LUT, 0u, (w >>  2) & 0x3333u);
uint32_t a2   = __byte_perm(K_MSB_FP8_LUT, 0u, (w >> 16) & 0x3333u);
uint32_t a3   = __byte_perm(K_MSB_FP8_LUT, 0u, (w >> 18) & 0x3333u);
// Option A: feed {a0, a1, a2, a3} directly to mma.sync.m16n8k32.e4m3.
// Option B: widen via cvt.rn.f16x2.e4m3x2 into row-interleaved FP16 m16n8k16 A-regs:
//   Call 0 (k_base = k_tile*32):      A = {lo16(a0), lo16(a1), hi16(a0), hi16(a1)}
//   Call 1 (k_base = k_tile*32 + 16): A = {lo16(a2), lo16(a3), hi16(a2), hi16(a3)}
//   with matching K-permuted B-regs for head g = gid:
//   B0 = q_g[k_base + 4*t_grp + {0,1}], B1 = q_g[k_base + 4*t_grp + {2,3}].
```

*(Note: The Python reference [`pack_tree_k`](isometric_cascade_attn.py) uses sequential row-major 2-bit shifts with identical monotone codes `c0`; the CUDA cell packer writes the `[N/16, D/32, 32]` warp-MMA-swizzled layout above. The same bijection holds for `k_lsb` so Tier-2 loads matching lane words with zero shuffles.)*

### 2.3 Fine 4-Bit Nested Tree Key Codebook (`k_lsb` + `k_msb`)

Each coarse interval is subdivided into 4 conditional sub-intervals ($c_1 \in \{0, 1, 2, 3\}$) using exact midpoint thresholds:
- **Inner sub-thresholds** (`outer == 0`, $|u| < 0.981599$): `{0.23046875, 0.453125, 0.71875}`
- **Outer sub-thresholds** (`outer == 1`, $|u| \ge 0.981599$): `{1.3125, 1.75, 2.375}`

Combining `mag_idx = (outer << 2) | c1` $\in \{0 \dots 7\}$ with `sgn_bit = (c0 >> 1) & 1`:

| `mag_idx` | `0` | `1` | `2` | `3` | `4` | `5` | `6` | `7` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Positive Value** | `0.1171875` | `0.34375` | `0.5625` | `0.875` | `1.125` | `1.50` | `2.00` | `2.75` |
| **FP8 E4M3 Hex (`+`)** | `0x1F` | `0x2B` | `0x31` | `0x36` | `0x39` | `0x3C` | `0x40` | `0x43` |
| **FP8 E4M3 Hex (`-`)** | `0x9F` | `0xAB` | `0xB1` | `0xB6` | `0xB9` | `0xBC` | `0xC0` | `0xC3` |

- **2-register 8-byte `prmt.b32(lo, hi, sel)` magnitude LUT & vectorized 4-lane Tier-2 unpack:** `K4_LUT_LO = 0x36312B1Fu`, `K4_LUT_HI = 0x43403C39u`. Because `k_msb` (`c0_nib`) and `k_lsb` (`c1_nib`) are already aligned per lane in `0x3333u` nibble layout, combine 4 codes into 4 signed FP8 E4M3 bytes in 6 ALU ops (selector bit 3 is guaranteed `0`, preventing PTX `prmt.b32` bit-3 sign-fill):
  ```cpp
  // c0_nib, c1_nib each hold 4 two-bit codes in bits [1:0, 5:4, 9:8, 13:12]
  uint32_t outer_b0  = (~(c0_nib ^ (c0_nib >> 1))) & 0x1111u;
  uint32_t sel       = (outer_b0 << 2) | c1_nib;              // bit 3 guaranteed 0
  uint32_t mag_fp8x4 = __byte_perm(K4_LUT_LO, K4_LUT_HI, sel);
  uint32_t neg_b1    = (~c0_nib) & 0x2222u;                   // sgn_bit == 0 -> negative
  uint32_t sign_mask = ((neg_b1 & 0x0002u) << 6)  | ((neg_b1 & 0x0020u) << 10)
                     | ((neg_b1 & 0x0200u) << 14) | ((neg_b1 & 0x2000u) << 18);
  uint32_t k4_fp8x4  = mag_fp8x4 | sign_mask;
  ```
- **Reconstruction:** $\hat{\delta}_i^{(2)} = (s_{K,i} \cdot \alpha_2) \cdot (2\,\text{sgn\_bit} - 1) \cdot \mathrm{LUT}_{K4}(\text{mag\_idx})$.

### 2.4 Centered 4-Bit Value Codebook (`v_4b`)

Given centered value residual $\Delta v_i = \tilde{v}_i - \bar{v}_c \in \mathbb{R}^D$, normalize by $r_{V,i} = \max(\mathrm{RMS}(\Delta v_i), 10^{-7})$ and bucketize $|u_{V,i}|$ with midpoint thresholds `{0.25, 0.50, 0.78125, 1.09375, 1.4375, 1.8125, 2.375}` to get `mag_idx` $\in \{0 \dots 7\}$ and `code4 = (sgn_bit << 3) | mag_idx`:

| `mag_idx` | `0` | `1` | `2` | `3` | `4` | `5` | `6` | `7` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Positive Value** | `0.125` | `0.375` | `0.625` | `0.9375` | `1.25` | `1.625` | `2.00` | `2.75` |
| **FP8 E4M3 Hex (`+`)** | `0x20` | `0x2C` | `0x32` | `0x37` | `0x3A` | `0x3D` | `0x40` | `0x43` |
| **FP8 E4M3 Hex (`-`)** | `0xA0` | `0xAC` | `0xB2` | `0xB7` | `0xBA` | `0xBD` | `0xC0` | `0xC3` |

- **2-register 8-byte `prmt.b32(lo, hi, sel)` magnitude LUT & safe unpack (avoiding PTX bit-3 sign-fill):** `V4_LUT_LO = 0x37322C20u`, `V4_LUT_HI = 0x43403D3Au`. Because PTX `prmt.b32` default mode interprets bit 3 (`0x8`) of each 4-bit selector nibble as MSB sign-fill (which outputs `0x00` for positive LUT bytes when `sgn_bit == 1`), **always mask `c4 & 0x7777u`** before `__byte_perm`, then scatter the inverted sign bit into IEEE FP8 bit 7 (`0x80`):
  ```cpp
  // c4 holds 4 four-bit codes in nibbles [3:0, 7:4, 11:8, 15:12], bit 3 = sgn_bit (1=+, 0=-)
  uint32_t mag_fp8x4 = __byte_perm(V4_LUT_LO, V4_LUT_HI, c4 & 0x7777u);
  uint32_t s4        = (~c4) & 0x8888u;
  uint32_t sign_mask = ((s4 & 0x0008u) << 4) | ((s4 & 0x0080u) << 8)
                     | ((s4 & 0x0800u) << 12) | ((s4 & 0x8000u) << 16);
  uint32_t v_fp8x4   = mag_fp8x4 | sign_mask; // -> cvt.rn.f16x2.e4m3x2 -> FP16 m16n8k16
  ```
- **Warp-MMA-native K-permuted `[D/16, 2, 32]` `v_4b` swizzle for Pass-2 `V_centered^T @ P_scaled^T` (`m16n8k16`):** Pre-swizzle each cell's $N \times D$ four-bit codes into `[D/16, 2, 32]` `uint32_t` words (`128 B` per `16x16` MMA tile = `2,048 B` at $D=128$, zero extra bytes). For tile `(d_tile in 0..D/16-1, tok_tile in 0..1)` and lane `tid` (`gid = tid >> 2`, `t_grp = tid & 3`, `d0 = d_tile*16 + gid`, `d1 = d0 + 8`, `i0 = tok_tile*16 + 4*t_grp`), pack 8 four-bit codes into one `uint32_t w`:
  - `lo16 = w & 0xFFFFu`: `{V^T[d0, i0], V^T[d0, i0+1], V^T[d0, i0+2], V^T[d0, i0+3]}` $\to$ unpack + `cvt.rn.f16x2.e4m3x2` directly into `{A0, A2}`;
  - `hi16 = w >> 16`: `{V^T[d1, i0], V^T[d1, i0+1], V^T[d1, i0+2], V^T[d1, i0+3]}` $\to$ unpack + `cvt.rn.f16x2.e4m3x2` directly into `{A1, A3}`.
  Matching K-permutation on `B = P_scaled^T` reads `qu32[t_grp]` (4 consecutive `uint8` weights) and `sv64[t_grp]` (4 consecutive FP16 scales) in single vectorized loads with zero warp shuffles and zero shared memory for Tier-1.
- **Least-squares projection scale (FP16) & reconstruction:**
  $$s_{V,i} = \mathrm{fp16}\!\left(\max\!\left(0,\; \frac{\langle \Delta v_i, \mu_{V,i}\rangle}{\max(\|\mu_{V,i}\|_2^2,\, 10^{-7})}\right)\right), \qquad \hat{v}_i = \bar{v}_c + s_{V,i} \mu_{V,i}.$$

---

## 3. 128 B-Aligned Plane-Major (SoA) KV Storage Layout ($N = 32$)

Exact logical far-cell footprint per KV head is **$1.125\,D + 6.1875$ B/tok** (`78.19 B/tok` at $D=64$, **`150.19 B/tok`** at $D=128$, **`294.19 B/tok`** at $D=256$). To guarantee 100% 128 B GDDR7 sector coalescing with zero wasted cross-plane fetches, separate far-cell KV storage into four independent cell-major tensors:

| Plane | Contents (per cell of $N = 32$ tokens) | $D = 64$ (Bytes / Sectors) | $D = 128$ (Bytes / Sectors) | $D = 256$ (Bytes / Sectors) | Accessed In |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`plane_p1`** | `k_bar_c` (BF16 $[D]$) + `k_msb` (warp-MMA `uint32` $[2, D/32, 32]$) + `s_K` (FP16 $[32]$) + `k_err` (FP16 $[32]$) + `cell_stats` (4×FP16: `nu_max, nu1, rho1, pad`) | `768 B` payload (`6` sectors + `8 B` stats*) | `1,408 B` payload (`11` sectors + `8 B` stats*) | `2,688 B` payload (`21` sectors + `8 B` stats*) | Kernel 1 (Pass 1) |
| **`plane_mo`** | `v_bar_c` (BF16 $[D]$) | `128 B` (`1` sector) | `256 B` (`2` sectors) | `512 B` (`4` sectors) | Kernel 2 (Mono / T1 / T2) |
| **`plane_v`** | `v_4b` (warp-MMA `uint32` `[D/16, 2, 32]`) + `s_V` (FP16 $[32]$ = `64 B`)* | `1,024 B + 64 B` (`8 + 0.5` sectors) | `2,048 B + 64 B` (`16 + 0.5` sectors) | `4,096 B + 64 B` (`32 + 0.5` sectors) | Kernel 2 (T1 / T2) |
| **`plane_k_lsb`** | `k_lsb` (warp-MMA `uint32` $[2, D/32, 32]$) | `512 B` (`4` sectors) | `1,024 B` (`8` sectors) | `2,048 B` (`16` sectors) | Kernel 2 (T2 only) |

*\*Alignment note:* Storing `cell_stats` (`[B, H_kv, C, 4]` FP16 = `8 B/cell`) and `s_V` (`[B, H_kv, C, 32]` FP16 = `64 B/cell`) as compact separate sub-arrays keeps every `k_bar_c`, `k_msb`, `v_bar_c`, `v_4b`, and `k_lsb` cell aligned to an **exact 128 B sector boundary** while adding only `0.0625 B/tok` (2 B/cell padding in `cell_stats`, total `150.25 B/tok` at $D=128$).

---

## 4. Frozen Preconditioning, Clustering, & Strictly Local Routing Equations

### 4.1 Causal Dual-Gauge & Conditional Stride-$M$ Block-$H_{64}$ Isometry

- **Live-$\text{sb}_0$ `(Q, K)` dual gauge** (tokens $4 \dots 515$; frozen at $t = 515$; 1 KB/KV-head running `q_sq_sum` for streaming short-prefill parity):
  - Centered key variance $\sigma_{K,j}^2 = \mathrm{Var}_{t \in [4, 515]}(k_{t,j})$; mean query energy $\sigma_{Q,j}^2 = \frac{1}{G}\sum_g \mathbb{E}_{t \in [4, 515]}[q_{t,g,j}^2]$.
  - Tie NeoX rotary pairs $(r, r + D_{\text{rot}}/2)$ for $r < D_{\text{rot}}/2$ via arithmetic average; leave non-rotary $j \ge D_{\text{rot}}$ per-channel.
  - $\lambda_j^{\text{raw}} = (\bar{\sigma}_{K,j} / \bar{\sigma}_{Q,j})^{1/2}$; geometric-mean normalize and clip to $[0.25, 4.0]$.
- **Conditional stride-$M$ interleave $\Pi$:** Active **iff** $D > 64$ and ($D_{\text{rot}} < D$ or $D > 128$), mapping channel $j \mapsto (j \bmod M)\cdot 64 + \lfloor j / M \rfloor$ with $M = D/64$ (identity when $D = D_{\text{rot}} \in \{64, 128\}$).
- **Forward / inverse transforms** (fused into Kernel 1 Q/K/V entry and Kernel 2 epilogue):
  $$\tilde{q} = ((q \odot \lambda)\,\Pi)\,W, \qquad \tilde{k} = ((k \oslash \lambda)\,\Pi)\,W, \qquad \tilde{v} = (v\,\Pi)\,W, \qquad o = (\tilde{o}\,W^\top)\,\Pi^{-1},$$
  where $W = \mathrm{diag}(D_1 H_{64}, \dots, D_{D/64} H_{64})$ with deterministic Rademacher seed `1337`.

### 4.2 Physical Gaussian Phase-Coherence Joint $(K, V)$ Bisection ($S = 512 \to N = 32$)

- Using each model's actual per-layer-type rotary frequencies $\theta_j$ (`self_attn.rotary_emb.inv_freq` / `rotary_emb.{layer_type}_inv_freq` / `rotary_emb.inv_freq`), compute per-channel phase coherence weights:
  $$w_j = \max\!\left(\exp\!\left(-\tfrac{1}{2}\theta_j^2 \sigma_t^2\right),\, w_{\min}\right), \qquad \sigma_t = \frac{S}{\sqrt{12}} \approx 147.80, \qquad w_{\min} = 0.25,$$
  which yields $w_j = 1.0$ automatically on non-rotary dimensions ($\theta_j = 0$).
- Recursive 4-level bisection over $2D$-dim normalized $[w \odot k^{\text{gauged}} / \mathrm{RMS},\; 0.75\,\tilde{v} / \mathrm{RMS}]$ (2 power iterations from seed `11`).
- Strictly causal cumulative super-block RMS $v_{\text{ref}}(\text{sb})$ normalizes cell stats:
  $$\nu_{\max,c} = \frac{\max_{i \in \mathcal{I}_c}\|\tilde{v}_i\|_2}{v_{\text{ref}}(\text{sb})}, \qquad \nu_{1,c} = \frac{\sqrt{\frac{1}{N}\sum_{i \in \mathcal{I}_c}\|\Delta v_i\|_2^2}}{v_{\text{ref}}(\text{sb})}, \qquad \bar{\rho}_{1,c} = \sqrt{\frac{1}{N}\sum_{i \in \mathcal{I}_c} e_i^2}.$$

### 4.3 Kernel 1 (Pass-1 Screening + Split-K Exact Local)

For scaled query $q_g = \tilde{q}_g / \sqrt{D}$ ($g \in \{0 \dots G-1\}$), exact window $\mathcal{E}$ (4 sinks + trailing recent tokens, distributed across the tail $K_{\text{loc}} = \min(M_{\text{splits}}, \max(1, \lceil T_{\text{ex}}/16 \rceil))$ splits `M_splits - K_loc .. M_splits - 1` to avoid a Split-0 straggler and remainder quartet collisions), and strided 4-cell (128-token) round-robin far cells:

1. **Coarse Esscher logits & upper bound** ($z = 3.5$):
   $$s_{i,g}^{(1)} = \langle q_g, \bar{k}_c\rangle + \langle q_g, \hat{\delta}_i^{(1)}\rangle, \qquad \sigma_{i,g}^{(1)} = \|q_g\|_2\, e_i,$$
   $$\tilde{s}_{i,g}^{(1)} = s_{i,g}^{(1)} + \min\!\left(\tfrac{1}{2}(\sigma_{i,g}^{(1)})^2,\; 1.0\right), \qquad U_{c,g} = \max_{i \in \mathcal{I}_c}\!\left(s_{i,g}^{(1)} + 3.5\,\sigma_{i,g}^{(1)}\right).$$
2. **Cell max, log-sum-exp, intra-cell weights, & centered dispersion:**
   $$m_{c,g} = \max_{i \in \mathcal{I}_c} \tilde{s}_{i,g}^{(1)}, \qquad \ell_{c,g} = m_{c,g} + \log\sum_{i \in \mathcal{I}_c} \exp(\tilde{s}_{i,g}^{(1)} - m_{c,g}), \qquad p_{c,g,i} = \exp(\tilde{s}_{i,g}^{(1)} - \ell_{c,g}),$$
   $$\mathrm{disp2}_{c,g} = \mathrm{fp16}\!\left(N \sum_{i \in \mathcal{I}_c}\!\left(p_{c,g,i} - \frac{1}{N}\right)^2\right).$$
3. **L2-resident scratch outputs:**
   - Per-split `(m_chunk[h, s, g], l_chunk[h, s, g])` (FP32) from exact slice + assigned far cells' $\ell_{c,g}$.
   - **Exact sink+local value partial handoff (`M_splits - K_loc .. M_splits - 1` only):** Tail splits write their **unnormalized** FlashAttention-2-style exact-local online-softmax accumulator `(m_ex[h, ex_id, g], l_ex[h, ex_id, g], o_ex[h, ex_id, g, D])` with $o_{\text{ex}} = \sum_{i \in \mathcal{E}_{ex\_id}} \exp(s_{i,g} - m_{\text{ex}})\tilde{v}_i$ (`~32–64 KiB` in L2) once at the end of Kernel 1 so Kernel 2 never re-streams exact BF16 `K, V`.
   - Per-cell `(ell[h, c, g], U[h, c, g])` (FP32) and `disp2[h, c, g]` (FP16).
   - **Peak-normalized `uint8` cached intra-cell weights (written unconditionally to L2-persisting scratchpad):**
     $$q_{c,g,i}^{\text{u8}} = \mathrm{uint8}\!\left(\mathrm{round}\!\left(255 \cdot \exp(\tilde{s}_{i,g}^{(1)} - m_{c,g})\right)\right).$$
     Because the peak token always maps to `255`, full 8-bit dynamic range is preserved on both diffuse and sharp cells (`max_relL2 <= 0.0035` on diffuse cells vs. `0.0529` for raw `255 * p_{c,g,i}`). At 96K (`98,304` tokens, `H_q = 32`), `q_u8` occupies only `3.0 MiB` inside GB202's `128 MiB` L2 (`< 0.25 us` unconditional L2 write), completely eliminating stale-scratchpad risk on low-mass Tier-1 cells.

### 4.4 Shipped 4-Kernel Worklist-Free SM120 Decode (`pass1`, `reduce_p1`, `pass2`, `merge`)

To maximize SM120 multi-wave occupancy (`8 CTAs/SM` at $D=128$, `6 CTAs/SM` at $D=256$, 0 spills) and avoid CTA straggling across heterogeneous tiers, the shipped SM120 pure-CuTeDSL v3 engine ([`isocast_cutedsl.py`](isocast_cutedsl.py)) executes four 100% CUDA-Graph-capturable kernels with zero host/device syncs:

1. **`reduce_p1_v3` (`Grid=(BH, 1), Block=128`):** Reduces the $M_1$ L2-resident `(m_chunk, l_chunk, u_chunk)` splits into per-head `(m_est, l_est, m_ref, q_norm)` and `omega_rms`, where the overflow/underflow-safe FP32 exponent anchor $m_{\text{ref},g} = m_{\text{est},g} + \mathrm{clamp}(U_{\max,g} - m_{\text{est},g},\, 0,\, 60)$ spans a 160-nat exact IEEE FP32 dynamic range $[m_{\text{est},g} - 25,\, m_{\text{est},g} + 135]$ (clamped above at `+75.0f` before `__expf` for `~100,000x` headroom to `FLT_MAX`, with IEEE underflow flushing naturally to `0.0f` and `merge_v3` clamping `l_g` at `1e-37f = exp(-85.2)`).
2. **`pass2_v3` (`Grid=(BH, max(ceil(C/4), K_loc)), Block=128`, 1 cell/warp, 0 barriers, 0 blocking atomics):** Each warp evaluates one cell's strictly local predicates below and reduces active exact-local, Monopole (unit-stride coalesced), Tier-1, and Tier-2 outputs into `S_ACC = 16` L2-hot striped accumulators via fire-and-forget PTX `red.global.add.f32`.
3. **Local cell probabilities & dispersion** (zero global $C_{\text{act}}$ dependency!):
   $$\hat{p}_{c,g} = \frac{\exp(\mathrm{clamp}(\ell_{c,g} - m_{\text{est},g},\, -80))}{l_{\text{est},g} + 10^{-12}}, \qquad \bar{\sigma}_{1,c,g} = \|q_g\|_2\,\bar{\rho}_{1,c}, \qquad \gamma_{c,g} = \min\!\left(\sqrt{\mathrm{disp2}_{c,g} + \bar{\sigma}_{1,c,g}^2},\; 1\right).$$
   Overflow-safe self-normalized single-needle bound $\bar{p}_{c,g}^{\text{tight}} \in (0, 1]$:
   $$a = \ell_{c,g} - m_{\text{est},g}, \quad b = U_{c,g} - m_{\text{est},g}, \quad m_{\text{loc}} = \max(b, 0),$$
   $$\bar{p}_{c,g}^{\text{tight}} = \frac{\exp(a - m_{\text{loc}}) + \exp(b - m_{\text{loc}})}{l_{\text{est},g}\exp(-m_{\text{loc}}) + \exp(b - m_{\text{loc}}) + 10^{-12}}.$$
4. **Frozen GQA head weights:** $\omega_g = \|W_O^{(g)}\|_F / \sqrt{\frac{1}{G}\sum_{g'}\|W_O^{(g')}\|_F^2}$ (precomputed once at load time). Define:
   $$\hat{p}_c^{\text{GQA}} = \sqrt{\frac{1}{G}\sum_{g=1}^G (\omega_g \hat{p}_{c,g})^2}, \qquad \tilde{p}_c^{\text{GQA}} = \frac{1}{G}\sum_{g=1}^G \omega_g \hat{p}_{c,g}, \qquad \hat{m}_c^{\text{GQA}} = \sqrt{\frac{1}{G}\sum_{g=1}^G (\omega_g \hat{p}_{c,g}\gamma_{c,g})^2}.$$
5. **Mutually exclusive 4-tier local predicates** (evaluated strictly in order **Prune $\to$ Tier-2 $\to$ Monopole $\to$ Tier-1**; presets: `accurate` $\varepsilon=0.03$, `balanced` $\varepsilon=0.10$, `fast` $\varepsilon=0.20$, `ceiling` $\varepsilon=0$ forces 100% Tier-2):
   - **Constants:** $\kappa_{\text{T2}} = 2\sqrt{2\ln 32} \approx 5.2655$, $\alpha = 0.50$, $\varepsilon_{\text{mo}} = 2.0\,\varepsilon$ (so $\varepsilon_{\text{mo}}(\alpha\,\tilde{p}_c^{\text{GQA}} + \frac{1-\alpha}{C}) = \varepsilon(\tilde{p}_c^{\text{GQA}} + \frac{1}{C})$).
   - **Level 0 — Prune (`0` HBM reads):**
     $$\big(\hat{p}_c^{\text{GQA}}\,\nu_{\max,c} \le \tfrac{0.25\,\varepsilon}{C}\big) \;\wedge\; \big(\max_g(\omega_g\,\bar{p}_{c,g}^{\text{tight}})\,\nu_{\max,c} \le 0.25\,\varepsilon\big).$$
   - **Level 3 — Tier-2 (`plane_mo` + `plane_v` + `plane_k_lsb` + `k_bar_c`/`k_msb`/`s_K`):** Among non-pruned cells,
     $$\kappa_{\text{T2}} \cdot \max_g\!\left(\omega_g\,\bar{p}_{c,g}^{\text{tight}}\,\bar{\sigma}_{1,c,g}\,\big(\nu_{1,c} + 2(1 - \hat{p}_{c,g})\nu_{\max,c}\big)\right) > \varepsilon.$$
     Evaluate exact 4-bit logits $s_{i,g}^{(2)} = \langle q_g, \bar{k}_c + \hat{\delta}_i^{(2)}\rangle$ (Esscher correction $= 0$) and accumulate online softmax with $\hat{v}_i = \bar{v}_c + s_{V,i}\mu_{V,i}$ (optionally factoring $\bar{v}_c$ out of the 32-token `P @ V` loop identically to Tier-1).
   - **Level 1 — Monopole (`plane_mo` only):** Among non-pruned, non-Tier-2 cells,
     $$\hat{m}_c^{\text{GQA}}\,\nu_{1,c} \;\le\; \varepsilon\!\left(\tilde{p}_c^{\text{GQA}} + \frac{1}{C}\right).$$
     Accumulate cell weight $\exp(\ell_{c,g} - m_s)$ times $\bar{v}_c$ (zero per-token `V` reads).
   - **Level 2 — Tier-1 (`plane_mo` + `plane_v`, centered accumulation reusing peak-normalized `q_u8`/`ell`):** All remaining cells. Factor $\bar{v}_c$ out of the 32-token `P @ V` MMA loop and normalize `q_u8` in registers so centroid weight is exact (`1.0`):
     $$o_s \mathrel{+}= \exp(\ell_{c,g} - m_s)\!\left(\bar{v}_c + \sum_{i \in \mathcal{I}_c} \frac{q_{c,g,i}^{\text{u8}}}{\sum_{j=0}^{31} q_{c,g,j}^{\text{u8}}}\,(s_{V,i}\mu_{V,i})\right), \qquad l_s \mathrel{+}= \exp(\ell_{c,g} - m_s).$$
6. **`merge_v3` Finalize (`Grid=(BH, G), Block=128`):** Reduces the `S_ACC = 16` L2-hot stripes `(ws_l_acc, ws_o_acc)` with vectorized `float4` loads, divides by $\max(l_g, 10^{-37})$, applies $(\tilde{o}\,W^\top)\,\Pi^{-1}$, and writes BF16 output `o`.

---

## 5. Mandatory Numerical Parity & Acceptance Gates

Before claiming any latency speedup, the CUDA implementation must pass every gate against the FP32 reference [`isometric_cascade_attn.py`](isometric_cascade_attn.py):

1. **Per-head numerical parity:** Worst-head cosine **`>= 0.9995`** and worst-head relative $L_2$ **`<= 0.01`** (with `<= 0.03` tolerance allowed on `balanced`/`fast` if FP16 rounding flips a single borderline cell across a Monopole/Tier-1 threshold while maintaining `minH_cos >= 0.9995`) across $B \in \{1, 2\}$, $D \in \{64, 128, 256\}$, $D_{\text{rot}} \in \{64, D\}$, $G \in \{4, 8\}$, all four presets (`ceiling`, `accurate`, `balanced`, `fast`), all four tiers simultaneously active, incremental 1-token append, live $\text{sb}_0$ closure ($T = 400 \to 650$), and super-block closure ($T = 1665 \to 1675$). *(Under Section 1 Option B, compare directly against the FP32-$q_g$ reference; under Option A, compare against the FP8-$q_g$-matched Pass-1 reference and additionally verify zero held-out `KL_far` regression on `Llama-3.1-8B`.)*
2. **All 4 adversarial stress tests:** Low-$\nu_{1,c}$ multi-needle cluster (`minCos > 0.99`, `maxRL2 < 0.10`), canceling-value needle (`||v_mean|| == 0`, `minCos > 0.99`), 64K uniform diffuse (`minCos > 0.999`, `Mo = 100%`), and 64K semi-diffuse (`minCos > 0.99`, `T1 > 90%`).
3. **Apples-to-apples CUDA-graph benchmarking:** Flush $2\times$ L2 (`256 MiB`) before every timed isolated decode iteration, time raw-query transform inside the kernel, benchmark full 32-layer E2E with `torch.cuda.CUDAGraph` enabled for **both** IsoCast and autotuned FlashInfer BF16/FP8, and report per-head `mnRL2` / `mxRL2` alongside wall-clock latency.
