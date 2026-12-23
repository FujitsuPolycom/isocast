# IsoCast: Isometric Cascade Attention

Training-free martingale posterior KV-cache compression and adaptive four-tier paged CUDA decode for long-context LLMs.

- **Paper (PDF, Latest Release):** [Latest Release](../../releases/download/v1.0.0/isocast-v1.0.0.pdf)
- **Paper (LaTeX):** [paper/main.tex](paper/main.tex)
- **Kernel ABI & Bit-Packing Spec:** [KERNEL_ABI.md](KERNEL_ABI.md)

## Repository Layout

| Path | Description |
| :--- | :--- |
| [isometric_cascade_attn.py](isometric_cascade_attn.py) | FP32 reference implementation (causal dual-gauge, phase-coherent clustering, FP8-snapped nested 2+2-bit K / 4-bit V codec, local single-$\varepsilon$ stopping rule) |
| [csrc/isocast_v3_sm120.cu](csrc/isocast_v3_sm120.cu), [csrc/isocast_launcher.cpp](csrc/isocast_launcher.cpp) | Native SM120 CUDA C++ / PTX kernels (`prmt.b32` register LUT unpack, FP8/FP16 Tensor Core MMA, CUDA-graph-capturable paged decode) |
| [cuda_isocast_kernels.py](cuda_isocast_kernels.py) | NVRTC + `ptxas` JIT loader and Python bindings |
| [isocast_cutedsl.py](isocast_cutedsl.py) | Standalone pure-CuTeDSL SM120 port of all 10 IsoCast v3 kernels (zero C++/.cu or NVRTC subprocesses; drop-in backend via `use_cutedsl_backend()`) |
| [paged_isocast_engine.py](paged_isocast_engine.py) | Production paged KV pool, prefix page sharing, chunked prefill, and incremental decode engine |
| [test_isocast_reference.py](test_isocast_reference.py) | FP8 codebook, byte-accounting, streaming closure, and adversarial stress tests |
| [test_paged_production.py](test_paged_production.py) | Paged CUDA engine parity, multi-turn chunked prefill, prefix sharing, and CUDA-graph tests |
| [test_isocast_cutedsl.py](test_isocast_cutedsl.py) | Pure-CuTeDSL bit-exactness, paged engine parity, and CUDA-graph verification suite |
| [benchmarks/eval/](benchmarks/eval/) | End-to-end 8-stage evaluation suite (prefill TTFT, multi-layer live accuracy, interleaved paged decode, ablations/occupancy/baselines, free-running NIAH, full-model E2E serving throughput, and extended RULER tasks) |
| [results/](results/) | Committed raw JSON benchmark outputs (`2200 MHz` primary + `2800 MHz` sensitivity) |
| [scripts/populate_paper_metrics.py](scripts/populate_paper_metrics.py), [scripts/plot_latest_results.py](scripts/plot_latest_results.py) | Deterministic LaTeX table and figure generators reading directly from `results/*.json` |
| [paper/](paper/) | LaTeX manuscript (`main.tex`), `references.bib`, `Makefile`, generated `tables/*.tex` and `figures/*.png` |

## Installation

Install in any Python >= 3.10 virtual environment (CUDA 12/13 + Blackwell SM120 GPU for the native CUDA kernels; CPU/any CUDA GPU for the FP32 reference and table/chart scripts):

```bash
uv venv --python 3.12 --seed .venv
source .venv/bin/activate
uv pip install -e ".[all]"
```

For the core library only (no evaluation/plotting dependencies):

```bash
uv pip install -e .
```

## Quick Verification

```bash
# Reference math, FP8 codebooks, streaming closure, and adversarial stress tests (fast, no LLM download)
python test_isocast_reference.py --skip-8needle

# Native CUDA paged engine tests (requires SM120 GPU)
python test_paged_production.py

# Pure-CuTeDSL kernel parity, paged engine, and CUDA-graph tests (requires SM120 GPU + `isocast[cutedsl]`)
python test_isocast_cutedsl.py
```

## Reproducing Paper Tables, Figures, and PDF (No GPU Required)

All 29 data tables under `paper/tables/` and all 18 figures under `paper/figures/` (spanning Qwen3-30B-A3B, Llama-3.1-8B-Instruct, and Mistral-7B-Instruct-v0.3, including single-GPU full-model E2E serving throughput and extended RULER tasks) regenerate deterministically from the committed raw JSON files in [results/](results/):

```bash
python scripts/populate_paper_metrics.py --primary-clock 2200 --out-tex-dir paper/tables
python scripts/plot_latest_results.py --primary-clock 2200 --out-dir paper/figures
make -C paper pdf
```

To build a deterministic release PDF and `SHA256SUMS.txt` under `release/`:

```bash
make -C paper release-assets VERSION=v0.1.0-preprint
```

## Reproducing the Full Qwen3-30B-A3B Benchmark Suite

Datasets (`yixuantt/MultiHopRAG` and `ccdv/govreport-summarization`) and model weights (`Qwen/Qwen3-30B-A3B-Instruct-2507`) resolve automatically via `huggingface_hub` (honoring `HF_HOME` / `HF_HUB_CACHE`).

```bash
# Run all stages (Stage 0 capture -> Stages 1..5 -> LaTeX tables & figures)
bash benchmarks/eval/run_all.sh

# Optional: lock GPU clocks at 2200 MHz (requires passwordless sudo nvidia-smi)
LOCK_CLOCK_MHZ=2200 bash benchmarks/eval/run_all.sh
```

### Optional Environment Variables

| Variable | Purpose |
| :--- | :--- |
| `FLASHINFER_PATH` | Path to a local FlashInfer checkout if testing an unreleased `b12x` NVFP4 backend |
| `ISOCAST_KV_DIR` | Directory for Stage 0 KV snapshots (default: `${TMPDIR:-/tmp}/isocast_eval_kv`) |
| `ISOCAST_CUDA_CACHE_DIR` | Directory for compiled NVRTC/cubin cache (default: `${TMPDIR:-/tmp}/isocast_sm120_cache`) |
| `ISOCAST_MULTIHOP_PATH`, `ISOCAST_GOVREPORT_TEST_PATH`, `ISOCAST_GOVREPORT_VAL_PATH` | Local dataset overrides for fully offline environments |
| `ISOCAST_NVRTC_PATH`, `ISOCAST_CUDA_INCLUDE`, `ISOCAST_PTXAS_PATH` | Explicit CUDA toolchain overrides if not using pip CUDA wheels or `CUDA_HOME` |
| `LOCK_CLOCK_MHZ`, `SKIP_CAPTURE`, `PRESOAK_SEC` | Controls for [benchmarks/eval/run_all.sh](benchmarks/eval/run_all.sh) |

## Citation and License

```bibtex
@misc{fiumano2026isocast,
  title        = {IsoCast: Isometric Cascade Attention},
  author       = {Fiumano, Antonio},
  year         = {2026},
  howpublished = {Preprint}
}
```

Released under the [Apache License 2.0](LICENSE).
