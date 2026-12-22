# IsoCast v3 vs. FlashInfer (BF16 / FP8-TH / SM120 b12x NVFP4) — Fair v4 Evaluation on Qwen3-30B-A3B

**Model:** `Qwen/Qwen3-30B-A3B-Instruct-2507` (48 layers, `H_q=32`, `H_kv=4`, `G=8`, `D=128`)  
**Hardware:** 2× NVIDIA RTX PRO 6000 Blackwell Workstation Edition (SM120 / GB202, 188 SMs, 96 GiB GDDR7, 600 W limit)  
**Raw Data:** [stage1_ttft.json](qwen3_30b_a3b_instruct_2507_stage1_ttft.json), [stage2_accuracy.json](qwen3_30b_a3b_instruct_2507_stage2_accuracy.json), [stage3_showdown.json](qwen3_30b_a3b_instruct_2507_stage3_showdown.json)  
**Harness & Controls:**
- **Pre-soak & Clocks:** 30 s BF16 GEMM thermal pre-soak before Stage 1 (external `2800 MHz` lock on both GPUs; post-soak snapshot `2250 / 2392 MHz`, `62.71 / 66.96 °C`, `575.41 / 579.25 W`; end-of-run snapshot `2797 / 2797 MHz`, `59.51 / 58.67 °C`, `156.58 / 277.16 W`) and Stage 3 (external `2800 MHz` lock on GPU 0; post-soak snapshot `2235 MHz`, `68.78 °C`, `539.58 W`; end-of-run snapshot `2790 MHz`, `51.02 °C`, `261.67 W`).
- **Strict Disjointness & Stratification:** Stage 0 captures independent unseen documents (`[0, 2,490,368)` tokens) with low-discrepancy mod-512 offsets `[128, 384, 256, 0, 192, 448, 320, 64]` and `spacing=2112` (`B=1` sits at near-midpoint `tail=380`, `t_ex=384` vs steady-state tail `384.5`; `B=8` covers all 8 residues once; `B=16` twice; `Ragged B=8` uses 8 distinct documents covering all 8 residues). Stage 2 evaluates 21 strictly disjoint unseen spans starting at token offset `2,500,000` (1,323 scored transitions) with `STRATIFIED_OFFSETS = [294, 351, 174, 54, 446]`, triggering a live 512-token super-block closure at **every** context length `8K..256K`.
- **Bidirectional Tuning & Matched-Window Controls:** Table 2 times pure read-only paged decode interleaved in the same process with 256 MiB (2× L2) flush and layer-0 static config locking across all 6 sampled layers (`FI-BF16` includes tuned `b12x_bf16`, which won 17/19 configs; `FI-FP8-TH` sweeps `HND`/`NHD` × `ps∈{16,64,128}`; `b12x NVFP4` locks one shared config across `4o6k`/`4o6kv` over `ps∈{64,128}`, `split_kv` [testing `False` for `B>=8`], batch/ragged-aware `max_splits`, `head_splits∈{1,2,4}` for `B<=8`, 2-CTA/SM `(stage_rows, num_stages)` over top-2 Pass-A candidates, and short-ctx `min_tiles`; `IsoCast` gets a matching layer-0 `m_splits_override` lock). Matched-Window controls (`MW-FP8-TH*`, `MW-NVFP4-4k*`, `MW-NVFP4-4kv*`, `MW-NVFP4-s6*`) keep the exact same 4 BF16 sinks and live SB-aligned local window as IsoCast, isolating codec/cascade accuracy from window protection.

---

## Executive Takeaways

1. **Live 48-Layer Accuracy (Table 1):** Across `8K..256K` on unseen text with live super-block closures, **IsoCast `balanced`** achieves **`6.73×–15.05×` lower KL divergence** than native `b12x NVFP4-4k` (`6.85×–17.48×` vs `4kv`), **`1.47×–4.25×` lower KL** than Matched-Window `MW-NVFP4-4k*` (`1.38×–4.44×` vs `MW-NVFP4-4kv*`), and beats all-token `FI-FP8-TH` on KL divergence from `16K` onward (**`3.49×` lower KL at `256K`**; at `256K` `N=2`, `IsoCast bal` also numerically edges Matched-Window `MW-FP8-TH*` at `2.35e-03` vs `2.74e-03` KL and `99.21%` vs `97.62%` Top-1, within `~1.1×` combined SE on KL and `~1.4×` on Top-1, while `MW-FP8-TH*` leads on KL across `8K..128K`). At `8K`, `FI-FP8-TH` (`2.01e-03`) slightly edges `IsoCast bal` (`2.18e-03`) on KL, while `IsoCast acc` (`1.89e-03`) beats `FI-FP8-TH` on KL divergence at every length `8K..256K`.
2. **Decode Latency & Head Rel-$L_2$ (Table 2):** Against fully tuned SM120 `b12x NVFP4` (`stage_rows=32, num_stages=8` on 12/19 configs; `stage_rows=16` on `8K B=1/8/16`, `16K/32K/128K/256K B=1`), **IsoCast `balanced`** is **`1.02×–1.52×` faster** across 12/19 configs (`16K B=16`, `32K B=8/16`, `64K B=8/16`, `128K..256K B=1/8/16`, plus **`1.36×` faster on `Ragged B=8`** at `233.3` vs `316.5 µs/layer`; `fast` reaches `1.45×` on `Ragged B=8` and `1.62×` at `256K B=16`), ties at `64K B=1` (`38.83` vs `38.74 µs/layer`, `1.00×` rounded / `0.998×` exact; `fast` `1.07×`), and achieves **`9.7×–21.7×` lower mean head Rel-$L_2$** vs `b12x NVFP4-4k` (`0.017–0.023` vs `0.211–0.360`; `9.7×–21.8×` vs `4kv` `0.211–0.361`) and **`1.7×–4.9×` lower Rel-$L_2$** than Matched-Window `MW-NVFP4-4kv*`. At short/small-batch contexts (`8K B=1..16`, `16K B=1/8`, `32K B=1`), single-kernel `b12x NVFP4` remains faster (`0.59×–0.92×` ratio for `IsoCast bal`).
3. **Append / Closure Overhead (Table 3):** Under CUDAGraph GPU timing at `2800 MHz`, `b12x write_kv` takes `4.90–5.02 µs/L` (L2-warm) / `3.84–4.10 µs/L` (L2-cold). IsoCast unfused steady append + amortized `SB/512` takes `6.96–7.05 µs/L` (L2-warm) / `10.62–10.70 µs/L` (L2-cold), with a synchronous 48-layer SB closure spike every 512 tokens of `9.34 ms` (staggered `B=1`, L2-cold; `8.99 ms` L2-warm) to `11.21 ms` (worst-case simultaneous `B=16`, L2-cold; `10.35 ms` L2-warm).
4. **Prefill TTFT & Full VRAM (Table 4):** IsoCast DirectPool adds `13.0–79.2 ms` wall-clock packing, with total end-to-end TTFT `1.042×` at `8K` down to `1.003×` at `256K` vs BF16. Peak GiB stays within `0.12–0.16 GiB` of `b12x NVFP4` on single-pass `8K–32K` (and within `0.19–0.20 GiB` vs `4o6k` on chunked `64K–256K`, where all 5 methods share the 48L BF16 prefill shadow), while full `B=1` 256K KV+WS VRAM drops by **`3.38×` vs BF16** (`7.185` vs `24.250 GiB`) and **`1.76×` vs `FI-FP8-TH`** (`12.625 GiB`), at `+6.4%` vs `b12x NVFP4` (`6.753 GiB`).

---

## Table 1 — Live 48-Layer Decode Accuracy (21 Disjoint Unseen Spans, Stratified Mod-512 Offsets)

*`*` = Matched-Window diagnostic control (exact BF16 4 sinks + live IsoCast local window, repacked on the exact SB-closure step). At `128K` and `256K` (`N=2`), offsets `[294, 351]` yield a conservatively harder mean local window (~296 tok across the 63 scored transitions vs steady-state 384.5) and 50% closure rate (vs 12.3%–12.5%).*

| Context | N (SBx) | BF16 PPL | Method | ΔPPL (mean ± SE) | KL vs BF16 (mean ± SE) | Top-1 (mean ± SE) |
|---:|---:|---:|---|---:|---:|---:|
| **8K** | 5 (1) | 6.6860 | BF16 Exact | 0.0000 | 0.00e+00 | 100.00% |
| | | | FI-FP8-TH | +0.0071 ± 0.0104 | 2.01e-03 ± 6.13e-05 | 98.41% ± 0.71% |
| | | | MW-FP8-TH* | -0.0431 ± 0.0151 | 1.20e-03 ± 5.39e-05 | 99.68% ± 0.32% |
| | | | b12x NVFP4-4k | +0.1269 ± 0.0612 | 1.47e-02 ± 1.20e-03 | 94.60% ± 1.19% |
| | | | b12x NVFP4-4kv | +0.0025 ± 0.0481 | 1.49e-02 ± 7.63e-04 | 93.65% ± 0.71% |
| | | | MW-NVFP4-4k* | +0.0201 ± 0.0331 | 3.73e-03 ± 3.39e-04 | 97.46% ± 0.95% |
| | | | MW-NVFP4-4kv* | +0.0405 ± 0.0399 | 3.76e-03 ± 2.25e-04 | 98.10% ± 0.32% |
| | | | MW-NVFP4-s6* | +0.0146 ± 0.0196 | 4.13e-03 ± 3.48e-04 | 97.46% ± 0.81% |
| | | | IsoCast eps=0 | -0.0126 ± 0.0125 | 1.87e-03 ± 1.03e-04 | 97.46% ± 1.19% |
| | | | **IsoCast acc** | -0.0331 ± 0.0216 | 1.89e-03 ± 8.57e-05 | 98.10% ± 0.78% |
| | | | **IsoCast bal** | +0.0003 ± 0.0316 | 2.18e-03 ± 3.48e-04 | 97.46% ± 1.19% |
| | | | **IsoCast fast** | +0.0272 ± 0.0343 | 2.73e-03 ± 4.65e-04 | 97.78% ± 0.81% |
| **16K** | 5 (1) | 8.1959 | BF16 Exact | 0.0000 | 0.00e+00 | 100.00% |
| | | | FI-FP8-TH | -0.0002 ± 0.0353 | 2.60e-03 ± 4.05e-04 | 97.78% ± 0.81% |
| | | | MW-FP8-TH* | +0.0134 ± 0.0202 | 1.48e-03 ± 2.21e-04 | 98.10% ± 0.93% |
| | | | b12x NVFP4-4k | +0.0433 ± 0.0518 | 1.66e-02 ± 3.13e-03 | 93.65% ± 1.51% |
| | | | b12x NVFP4-4kv | +0.0084 ± 0.0756 | 1.60e-02 ± 2.18e-03 | 95.24% ± 0.71% |
| | | | MW-NVFP4-4k* | -0.0549 ± 0.0432 | 3.03e-03 ± 6.65e-04 | 95.87% ± 1.29% |
| | | | MW-NVFP4-4kv* | -0.0240 ± 0.0323 | 2.83e-03 ± 6.04e-04 | 95.87% ± 1.47% |
| | | | MW-NVFP4-s6* | +0.0167 ± 0.0493 | 3.33e-03 ± 6.70e-04 | 96.19% ± 1.08% |
| | | | IsoCast eps=0 | -0.0014 ± 0.0180 | 2.06e-03 ± 5.42e-04 | 97.46% ± 0.39% |
| | | | **IsoCast acc** | -0.0214 ± 0.0318 | 1.67e-03 ± 2.45e-04 | 96.51% ± 0.78% |
| | | | **IsoCast bal** | +0.0516 ± 0.0255 | 2.05e-03 ± 3.96e-04 | 97.14% ± 1.69% |
| | | | **IsoCast fast** | +0.0350 ± 0.0286 | 2.23e-03 ± 3.46e-04 | 97.14% ± 1.37% |
| **32K** | 4 (1) | 5.9677 | BF16 Exact | 0.0000 | 0.00e+00 | 100.00% |
| | | | FI-FP8-TH | +0.0030 ± 0.0099 | 2.21e-03 ± 4.90e-04 | 97.22% ± 1.19% |
| | | | MW-FP8-TH* | +0.0141 ± 0.0186 | 1.39e-03 ± 2.01e-04 | 98.41% ± 0.65% |
| | | | b12x NVFP4-4k | +0.0871 ± 0.0699 | 1.41e-02 ± 2.14e-03 | 94.05% ± 1.19% |
| | | | b12x NVFP4-4kv | +0.0845 ± 0.0916 | 1.51e-02 ± 2.98e-03 | 92.06% ± 1.30% |
| | | | MW-NVFP4-4k* | +0.0029 ± 0.0230 | 3.75e-03 ± 2.65e-04 | 96.03% ± 1.37% |
| | | | MW-NVFP4-4kv* | +0.0198 ± 0.0387 | 3.37e-03 ± 3.25e-04 | 95.63% ± 0.76% |
| | | | MW-NVFP4-s6* | -0.0337 ± 0.0320 | 3.78e-03 ± 2.06e-04 | 96.43% ± 1.64% |
| | | | IsoCast eps=0 | +0.0245 ± 0.0352 | 1.74e-03 ± 3.03e-04 | 97.22% ± 1.19% |
| | | | **IsoCast acc** | +0.0214 ± 0.0192 | 1.66e-03 ± 2.52e-04 | 96.83% ± 1.30% |
| | | | **IsoCast bal** | +0.0379 ± 0.0200 | 2.01e-03 ± 1.43e-04 | 97.22% ± 1.36% |
| | | | **IsoCast fast** | +0.0267 ± 0.0286 | 2.36e-03 ± 1.72e-04 | 97.22% ± 1.00% |
| **64K** | 3 (1) | 4.7325 | BF16 Exact | 0.0000 | 0.00e+00 | 100.00% |
| | | | FI-FP8-TH | -0.0263 ± 0.0194 | 2.25e-03 ± 1.16e-03 | 100.00% ± 0.00% |
| | | | MW-FP8-TH* | -0.0158 ± 0.0273 | 1.16e-03 ± 4.69e-04 | 98.94% ± 0.53% |
| | | | b12x NVFP4-4k | +0.1156 ± 0.0472 | 1.88e-02 ± 1.16e-02 | 96.83% ± 2.42% |
| | | | b12x NVFP4-4kv | +0.0862 ± 0.0362 | 1.45e-02 ± 7.66e-03 | 96.30% ± 1.91% |
| | | | MW-NVFP4-4k* | -0.0126 ± 0.0145 | 3.26e-03 ± 1.41e-03 | 96.83% ± 0.92% |
| | | | MW-NVFP4-4kv* | -0.0672 ± 0.0491 | 3.32e-03 ± 1.56e-03 | 96.83% ± 1.83% |
| | | | MW-NVFP4-s6* | +0.0051 ± 0.0116 | 5.32e-03 ± 1.78e-03 | 98.94% ± 0.53% |
| | | | IsoCast eps=0 | -0.0635 ± 0.0691 | 1.37e-03 ± 5.24e-04 | 98.94% ± 0.53% |
| | | | **IsoCast acc** | -0.0249 ± 0.0427 | 1.25e-03 ± 4.89e-04 | 99.47% ± 0.53% |
| | | | **IsoCast bal** | -0.0593 ± 0.0585 | 1.59e-03 ± 8.59e-04 | 98.41% ± 0.92% |
| | | | **IsoCast fast** | -0.0310 ± 0.0442 | 1.82e-03 ± 1.07e-03 | 97.88% ± 1.06% |
| **128K** | 2 (1) | 9.5764 | BF16 Exact | 0.0000 | 0.00e+00 | 100.00% |
| | | | FI-FP8-TH | -0.1278 ± 0.0828 | 5.53e-03 ± 3.27e-04 | 93.65% ± 1.59% |
| | | | MW-FP8-TH* | -0.0040 ± 0.0011 | 1.72e-03 ± 4.12e-05 | 97.62% ± 0.79% |
| | | | b12x NVFP4-4k | +0.1601 ± 0.1035 | 2.91e-02 ± 1.33e-04 | 91.27% ± 2.38% |
| | | | b12x NVFP4-4kv | +0.2645 ± 0.3087 | 3.46e-02 ± 8.42e-03 | 95.24% ± 3.17% |
| | | | MW-NVFP4-4k* | -0.1867 ± 0.0049 | 7.35e-03 ± 1.86e-03 | 95.24% ± 1.59% |
| | | | MW-NVFP4-4kv* | -0.2211 ± 0.0172 | 7.58e-03 ± 2.00e-03 | 96.83% ± 1.59% |
| | | | MW-NVFP4-s6* | -0.2430 ± 0.0782 | 9.70e-03 ± 2.81e-03 | 95.24% ± 1.59% |
| | | | IsoCast eps=0 | +0.0523 ± 0.1116 | 2.12e-03 ± 2.44e-04 | 96.83% ± 0.00% |
| | | | **IsoCast acc** | +0.0573 ± 0.0182 | 1.94e-03 ± 3.49e-04 | 98.41% ± 1.59% |
| | | | **IsoCast bal** | +0.0721 ± 0.0281 | 1.98e-03 ± 4.37e-04 | 99.21% ± 0.79% |
| | | | **IsoCast fast** | +0.0575 ± 0.0876 | 2.38e-03 ± 5.96e-04 | 96.83% ± 3.17% |
| **256K** | 2 (1) | 6.5493 | BF16 Exact | 0.0000 | 0.00e+00 | 100.00% |
| | | | FI-FP8-TH | +0.0658 ± 0.0205 | 8.22e-03 ± 2.27e-04 | 96.03% ± 0.79% |
| | | | MW-FP8-TH* | +0.1161 ± 0.0563 | 2.74e-03 ± 3.46e-04 | 97.62% ± 0.79% |
| | | | b12x NVFP4-4k | +0.3070 ± 0.2936 | 3.54e-02 ± 8.61e-03 | 86.51% ± 0.79% |
| | | | b12x NVFP4-4kv | +0.2124 ± 0.0862 | 3.85e-02 ± 1.08e-02 | 88.89% ± 0.00% |
| | | | MW-NVFP4-4k* | +0.0830 ± 0.1449 | 1.00e-02 ± 1.28e-03 | 93.65% ± 3.17% |
| | | | MW-NVFP4-4kv* | +0.0862 ± 0.1580 | 1.04e-02 ± 1.40e-03 | 92.86% ± 2.38% |
| | | | MW-NVFP4-s6* | +0.1058 ± 0.1581 | 1.27e-02 ± 5.33e-04 | 92.06% ± 3.17% |
| | | | IsoCast eps=0 | +0.0382 ± 0.0958 | 2.35e-03 ± 2.13e-04 | 100.00% ± 0.00% |
| | | | **IsoCast acc** | +0.0864 ± 0.0978 | 2.77e-03 ± 1.48e-04 | 99.21% ± 0.79% |
| | | | **IsoCast bal** | +0.0043 ± 0.0924 | 2.35e-03 ± 2.29e-05 | 99.21% ± 0.79% |
| | | | **IsoCast fast** | +0.0940 ± 0.0652 | 3.00e-03 ± 1.85e-04 | 97.62% ± 0.79% |

---

## Table 2 — Interleaved Pure Read-Only Decode Latency (µs/layer), Full 48L VRAM & Mean Head Rel-$L_2$

*All 4 families timed interleaved on GPU 0 (locked `2800 MHz`, 30 s pre-soak, 256 MiB L2 flush, layer-0 static-locked serving configs across 6 layers `[0, 9, 19, 28, 38, 47]`). `Bal / FP4` uses `fp4_mean = 0.5 * (4o6k + 4o6kv)` under the shared locked `b12x` kernel config (zero best-of-2 jitter bias). `FullVRAM` is a 48-layer projection (`48 × 1L_KV + WS`, including IsoCast `ExactTailPool` + `raw_tail` + decode workspace `WS`, so `256K B=16`'s `104.9 / 111.5G` projects beyond single-GPU 96 GiB capacity).*

| Config | Docs | FI-BF16 | FI-FP8-TH | b12x 4k / 4kv | b12x cfg (`ps/ms/h/r`) | IC `ε=0` | IC `acc` | IC `bal` | IC `fast` | Bal / FP4 | FullVRAM FP4 / IC (WS) | Mean RL2 (`FP8T / 4k / MW4k* / MW4kv* / IC-bal`) |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---|
| `L=  8K B= 1` | 1 | 19.9 | 18.4 | 12.2 / 12.9 | `128/32/1/16` | 22.5 | 22.4 | **21.1** | 20.8 | 0.59× | 0.2 / 0.3G (2M) | 0.038 / 0.222 / 0.035 / 0.035 / **0.017** |
| `L=  8K B= 8` | 8 | 92.0 | 55.6 | 36.8 / 36.8 | `64/def/1/16` | 65.4 | 55.5 | **50.4** | 47.7 | 0.73× | 1.6 / 2.7G (17M) | 0.038 / 0.214 / 0.036 / 0.036 / **0.019** |
| `L=  8K B=16` | 16 | 176.0 | 100.0 | 67.1 / 67.4 | `128/def/1/16` | 96.1 | 83.4 | **75.0** | 70.5 | 0.90× | 3.3 / 5.4G (34M) | 0.037 / 0.211 / 0.032 / 0.032 / **0.018** |
| `L= 16K B= 1` | 1 | 30.7 | 23.1 | 16.3 / 16.4 | `64/32/1/16` | 25.7 | 24.4 | **24.3** | 23.0 | 0.67× | 0.4 / 0.6G (2M) | 0.040 / 0.227 / 0.040 / 0.040 / **0.023** |
| `L= 16K B= 8` | 8 | 177.8 | 100.3 | 63.1 / 63.4 | `128/def/1/32` | 92.2 | 76.7 | **68.9** | 64.4 | 0.92× | 3.3 / 4.4G (17M) | 0.040 / 0.219 / 0.034 / 0.033 / **0.019** |
| `L= 16K B=16` | 16 | 343.9 | 187.0 | 120.4 / 119.0 | `128/8/1/32` | 154.9 | 128.6 | **114.9** | 106.1 | **1.04×** | 6.7 / 8.9G (34M) | 0.040 / 0.219 / 0.033 / 0.032 / **0.019** |
| `L= 32K B= 1` | 1 | 53.2 | 35.3 | 25.1 / 24.5 | `64/32/1/16` | 38.9 | 31.9 | **29.7** | 28.5 | 0.84× | 0.8 / 1.0G (3M) | 0.042 / 0.237 / 0.051 / 0.050 / **0.022** |
| `L= 32K B= 8` | 8 | 346.0 | 187.3 | 114.7 / 116.5 | `64/def/1/32` | 152.8 | 124.9 | **112.9** | 104.3 | **1.02×** | 6.7 / 8.0G (23M) | 0.043 / 0.235 / 0.039 / 0.039 / **0.020** |
| `L= 32K B=16` | 16 | 680.5 | 363.0 | 223.2 / 223.1 | `128/8/1/32` | 279.4 | 221.9 | **196.1** | 179.5 | **1.14×** | 13.4 / 15.9G (46M) | 0.043 / 0.232 / 0.037 / 0.037 / **0.019** |
| `L= 64K B= 1` | 1 | 95.2 | 58.5 | 38.7 / 38.8 | `128/32/1/32` | 57.1 | 43.5 | **38.8** | 36.3 | 1.00× | 1.7 / 1.9G (4M) | 0.067 / 0.265 / 0.053 / 0.052 / **0.019** |
| `L= 64K B= 8` | 8 | 681.3 | 361.7 | 216.0 / 215.0 | `128/def/1/32` | 275.8 | 206.4 | **183.6** | 168.5 | **1.17×** | 13.5 / 15.0G (35M) | 0.062 / 0.275 / 0.048 / 0.047 / **0.019** |
| `L= 64K B=16` | 8 | 1313.1 | 699.6 | 429.2 / 423.5 | `128/8/1/32` | 555.3 | 382.6 | **335.8** | 307.4 | **1.27×** | 26.5 / 29.6G (70M) | 0.060 / 0.283 / 0.048 / 0.047 / **0.019** |
| `L=128K B= 1` | 1 | 181.8 | 102.2 | 67.0 / 66.2 | `128/def/1/16` | 88.1 | 63.7 | **57.0** | 53.5 | **1.17×** | 3.4 / 3.6G (7M) | 0.076 / 0.321 / 0.072 / 0.071 / **0.018** |
| `L=128K B= 8` | 4 | 1328.3 | 705.1 | 407.8 / 407.9 | `128/def/1/32` | 554.9 | 352.5 | **316.7** | 295.9 | **1.29×** | 26.8 / 28.9G (59M) | 0.075 / 0.317 / 0.097 / 0.096 / **0.020** |
| `L=128K B=16` | 4 | 2572.9 | 1385.1 | 831.4 / 830.3 | `128/8/1/32` | 1073.7 | 671.6 | **599.9** | 556.6 | **1.38×** | 52.6 / 56.9G (118M) | 0.086 / 0.308 / 0.094 / 0.093 / **0.020** |
| `L=256K B= 1` | 1 | 349.9 | 189.7 | 114.6 / 116.4 | `128/def/1/16` | 157.4 | 102.1 | **93.3** | 87.3 | **1.24×** | 6.7 / 7.2G (13M) | 0.167 / 0.360 / 0.074 / 0.074 / **0.017** |
| `L=256K B= 8` | 2 | 2605.5 | 1396.7 | 803.1 / 804.4 | `128/def/1/32` | 1077.1 | 619.4 | **564.9** | 531.0 | **1.42×** | 53.3 / 56.7G (107M) | 0.122 / 0.337 / 0.091 / 0.090 / **0.020** |
| `L=256K B=16` | 2 | 5087.9 | 2720.5 | 1644.6 / 1644.2 | `128/8/1/32` | 2126.0 | 1190.4 | **1083.4** | 1016.1 | **1.52×** | 104.9 / 111.5G (214M) | 0.119 / 0.317 / 0.089 / 0.088 / **0.020** |
| `Ragged B=8` | 8 | 881.0 | 466.7 | 317.3 / 315.7 | `128/96/1/32` | 383.3 | 258.6 | **233.3** | 218.3 | **1.36×** | 17.5 / 19.3G (107M) | 0.068 / 0.267 / 0.055 / 0.055 / **0.019** |

---

## Table 3 — Symmetric CUDAGraph GPU Append & 512-Token Super-Block Closure Overhead (48L)

*Both `b12x write_kv` (`4o6k` and `4o6kv`) and IsoCast append/closure are timed inside CUDAGraphs under identical L2-warm and L2-cold (256 MiB flush) regimes at `2800 MHz` locked. (`b12x write_kv` measuring ~`1 µs` faster in L2-cold than L2-warm is a tiny-kernel pipelining artifact behind the preceding L2 flush.) Staggered-serving ITL spike = single-request (`B=1`) 48L closure; simultaneous-batch spike = worst-case all-`B` requests closing on the same decode step.*

| Batch | b12x `write_kv` 4k (1L µs, warm / cold) | b12x `write_kv` 4kv (1L µs, warm / cold) | IC `raw_copy` (1L µs, warm / cold) | IC unfused append (1L µs, warm / cold) | IC 512-tok SB close (1L µs, warm / cold) | IC unfused + SB/512 (1L µs, warm / cold) | IC 48L SB Spike: Staggered / Simul (cold ms) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **B1** | 4.99 / 3.84 | 4.93 / 3.84 | 5.02 / 5.89 | 6.59 / 10.24 | 187.3 / 194.6 | 6.96 / 10.62 | 9.34 / 9.34 ms |
| **B8** | 4.90 / 3.84 | 5.02 / 4.10 | 5.12 / 8.19 | 6.59 / 10.24 | 193.0 / 206.8 | 6.97 / 10.64 | 9.34 / 9.93 ms |
| **B16** | 4.96 / 3.84 | 4.90 / 3.84 | 5.06 / 8.16 | 6.62 / 10.24 | 215.6 / 233.5 | 7.05 / 10.70 | 9.34 / 11.21 ms |

---

## Table 4 — End-to-End 48-Layer Prefill TTFT, Pack/Write Time & Full VRAM (`B=1`, 8K..256K)

*At `L <= 32K` (single-pass prefill), all 4 compressed methods drop BF16 KV per layer symmetrically. At `L >= 64K` (8K chunked prefill), all 5 methods share an identical BF16 shadow prefill cache (rather than `b12x.attention.paged_nvfp4` or streaming IsoCast pack), and all 4 compressed methods run the identical post-prefill per-layer pack-and-drop-BF16 loop. `Pack/Wr wall` reports wall-clock GPU pack time (sum across GPUs on sequential single-pass; max across GPUs on concurrent post-prefill). `Full KV+WS GiB` bills `num_gpus * workspace` (`2 × 128 MiB` standard FlashInfer buffer for BF16/FP8-TH, exact scratch/workspace for `b12x` and IsoCast).*

| Context | Method | TTFT (ms) | Pack/Wr wall (ms) | Pack GPU sum (ms) | vs BF16 | Peak GiB | Full KV+WS GiB |
|---:|---|---:|---:|---:|---:|---:|---:|
| **8K** | FI-BF16 | 343.2 | 0.0 | 0.0 | 1.000× | 59.47 | 1.000 |
|  | FI-FP8-TH | 344.0 | 1.0 | 1.0 | 1.002× | 59.11 | 0.637 |
|  | b12x NVFP4-4o6k | 343.7 | 0.6 | 0.6 | 1.001× | 58.95 | 0.214 |
|  | b12x NVFP4-4o6kv | 343.8 | 0.7 | 0.7 | 1.002× | 58.95 | 0.214 |
|  | **IsoCast DirectPool** | 357.5 | 13.0 | 13.0 | 1.042× | 59.07 | 0.340 |
| **16K** | FI-BF16 | 775.0 | 0.0 | 0.0 | 1.000× | 62.01 | 1.750 |
|  | FI-FP8-TH | 776.1 | 1.8 | 1.8 | 1.001× | 61.29 | 1.023 |
|  | b12x NVFP4-4o6k | 776.7 | 1.1 | 1.1 | 1.002× | 60.94 | 0.425 |
|  | b12x NVFP4-4o6kv | 776.5 | 1.1 | 1.1 | 1.002× | 60.94 | 0.425 |
|  | **IsoCast DirectPool** | 792.3 | 14.9 | 14.9 | 1.022× | 61.08 | 0.560 |
| **32K** | FI-BF16 | 2102.4 | 0.0 | 0.0 | 1.000× | 67.11 | 3.250 |
|  | FI-FP8-TH | 2109.7 | 3.3 | 3.3 | 1.003× | 65.66 | 1.797 |
|  | b12x NVFP4-4o6k | 2110.6 | 2.0 | 2.0 | 1.004× | 64.95 | 0.847 |
|  | b12x NVFP4-4o6kv | 2111.7 | 2.0 | 2.0 | 1.004× | 64.95 | 0.847 |
|  | **IsoCast DirectPool** | 2133.3 | 22.3 | 22.3 | 1.015× | 65.11 | 1.002 |
| **64K** | FI-BF16 | 6758.2 | 0.0 | 0.0 | 1.000× | 64.72 | 6.250 |
|  | FI-FP8-TH | 6780.3 | 3.5 | 6.9 | 1.003× | 64.72 | 3.344 |
|  | b12x NVFP4-4o6k | 6795.1 | 2.7 | 5.3 | 1.005× | 64.72 | 1.690 |
|  | b12x NVFP4-4o6kv | 6803.0 | 2.7 | 5.3 | 1.007× | 64.72 | 1.690 |
|  | **IsoCast DirectPool** | 6831.4 | 21.8 | 43.3 | 1.011× | 64.91 | 1.885 |
| **128K** | FI-BF16 | 23042.5 | 0.0 | 0.0 | 1.000× | 70.72 | 12.250 |
|  | FI-FP8-TH | 23080.6 | 7.0 | 13.7 | 1.002× | 70.72 | 6.438 |
|  | b12x NVFP4-4o6k | 23088.7 | 5.3 | 10.5 | 1.002× | 70.72 | 3.378 |
|  | b12x NVFP4-4o6kv | 23108.7 | 5.3 | 10.5 | 1.003× | 70.72 | 3.378 |
|  | **IsoCast DirectPool** | 23175.3 | 42.4 | 84.4 | 1.006× | 70.91 | 3.652 |
| **256K** | FI-BF16 | 84462.5 | 0.0 | 0.0 | 1.000× | 82.73 | 24.250 |
|  | FI-FP8-TH | 84538.8 | 13.8 | 27.1 | 1.001× | 82.73 | 12.625 |
|  | b12x NVFP4-4o6k | 84601.1 | 10.6 | 21.2 | 1.002× | 82.73 | 6.753 |
|  | b12x NVFP4-4o6kv | 84621.9 | 10.6 | 21.2 | 1.002× | 82.73 | 6.753 |
|  | **IsoCast DirectPool** | 84699.2 | 79.2 | 157.7 | 1.003× | 82.92 | 7.185 |

---

## Methodological Disclosures & Scope Notes

1. **Clock Lock & Telemetry Scope:** Stage 1 ran on both GPUs under an external `2800 MHz` lock (`gpu_telemetry_start` immediately after the 30 s BF16 GEMM pre-soak: `2250 / 2392 MHz`, `62.71 / 66.96 °C`, `575.41 / 579.25 W`; `gpu_telemetry_end`: `2797 / 2797 MHz`, `59.51 / 58.67 °C`, `156.58 / 277.16 W`). Stage 3 ran on GPU 0 under the same external `2800 MHz` lock (`gpu_telemetry_start` post-pre-soak: `2235 MHz`, `68.78 °C`, `539.58 W`; `gpu_telemetry_end`: `2790 MHz`, `51.02 °C`, `261.67 W`). Both telemetry records are start/end snapshots rather than continuous mid-run traces.
2. **Stage 1 Chunked Prefill (`L >= 64K`):** All 5 methods share an identical 48-layer BF16 shadow prefill cache; a production `b12x` stack using `b12x.attention.paged_nvfp4` (or a streaming-pack IsoCast prefill engine) would avoid the BF16 shadow peak.
3. **Stage 2 Tail Hardness at `128K`/`256K` (`N=2`):** Evaluating only offsets `[294, 351]` at `128K`/`256K` gives IsoCast a conservatively smaller mean exact local window (`~296` tokens across the 63 scored transitions, `294.0` across all 64 steps, vs steady-state `384.5`) and higher closure frequency (`50%` vs `12.3%–12.5%`).
4. **Stage 0 Sample Diversity at `64K–256K`:** Document reuse shifted by `spacing=2112` occurs at `64K B=16` (8 docs), `128K B=8/16` (4 docs), and `256K B=8/16` (2 docs) — giving exact uniform mod-512 coverage with correlated document content across reused slots.
5. **Layer-0 Selection Noise:** In Stage 3, `FI-BF16`, `FI-FP8-TH`, and `b12x NVFP4-4o6k` retain their layer-0 tuning-sweep `best_t` on layer 0, whereas `b12x NVFP4-4o6kv` and `IsoCast` are re-timed fresh on layer 0. Across all 19 configs, `4o6k` vs `4o6kv` differs by `-0.18%` mean signed (`0.95%` mean absolute; max `-5.9%` at `8K B=1` and `+2.4%` at `32K B=1`).
6. **Weight-Coupled Routing:** IsoCast uses `o_proj.weight` (`omega_rms`, zero calibration data) for GQA routing, whereas FlashInfer NVFP4 is weight-agnostic.
