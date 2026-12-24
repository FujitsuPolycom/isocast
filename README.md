# IsoCast: Isometric Cascade Attention

Training-free coarse-to-fine KV-cache compression (online $Q/K$ scaling, block-64 Hadamard rotation, balanced 32-token clustering, nested 2+2-bit keys, and centered 4-bit values) with adaptive four-tier paged SM120 CuTeDSL decode for long-context LLMs.

- **Paper (PDF, Latest Release):** [Latest Release](../../releases/download/v1.1.1/isocast-v1.1.1.pdf)
- **Paper (LaTeX):** [paper/main.tex](paper/main.tex)
- **Kernel ABI & Bit-Packing Spec:** [KERNEL_ABI.md](KERNEL_ABI.md)

## Repository Layout

| Path | Description |
| :--- | :--- |
| [isometric_cascade_attn.py](isometric_cascade_attn.py) | FP32 reference implementation (online $Q/K$ channel scaling + block-$H_{64}$ rotation, balanced 32-token clustering, FP8-snapped nested 2+2-bit $K$ / 4-bit $V$ codec, local single-$\varepsilon$ routing) |
| [isocast_cutedsl.py](isocast_cutedsl.py) | Standalone pure-CuTeDSL SM120 backend (`prmt.b32` register LUT unpack, FP16 Tensor Core MMA, adaptive page-tiled CUDA-graph-capturable paged decode; zero C++/.cu or NVRTC subprocesses) |
| [paged_isocast_engine.py](paged_isocast_engine.py) | Production paged KV pool, prefix page sharing, chunked prefill, and incremental decode engine |
| [test_isocast_reference.py](test_isocast_reference.py) | FP8 codebook, byte-accounting, streaming closure, and adversarial stress tests |
| [test_isocast_cutedsl.py](test_isocast_cutedsl.py) | Pure-CuTeDSL SM120 kernel parity, streaming closure, paged engine, and CUDA-graph verification suite |
| [test_paged_production.py](test_paged_production.py) | Paged CuTeDSL engine parity, multi-turn chunked prefill, prefix sharing, and CUDA-graph tests |
| [benchmarks/eval/](benchmarks/eval/) | End-to-end 8-stage evaluation suite (prefill TTFT, multi-layer live accuracy, interleaved paged decode, ablations/occupancy/baselines, free-running NIAH, full-model E2E serving throughput, and extended RULER tasks) |
| [benchmarks/lost_token/](benchmarks/lost_token/) | 5-suite adversarial lost-token & exact FP64 per-layer softmax mass audit (dataset builder, tiled FP64 metrics, 17-method IsoCast runner, shard merger, report/plot scripts) |
| [tests/test_lost_mass_metrics.py](tests/test_lost_mass_metrics.py) | Gate A CPU unit tests for FP64 streaming LSE parity, tail precision, self-comparison invariants, and S5 diff scorer |
| [results/](results/) | Committed raw JSON benchmark outputs (`2200 MHz` primary + unlocked-boost `*_2800mhz.json` sensitivity) and completed 5-suite Parquet/JSON results under [results/lost_token_study/isocast/](results/lost_token_study/isocast/) |
| [scripts/populate_paper_metrics.py](scripts/populate_paper_metrics.py), [scripts/plot_latest_results.py](scripts/plot_latest_results.py) | Deterministic LaTeX table and figure generators reading directly from `results/*.json` and `results/lost_token_study/isocast/*/*.parquet` |
| [paper/](paper/) | LaTeX manuscript (`main.tex`), `references.bib`, `Makefile`, generated `tables/*.tex` and `figures/*.png` |

## Installation

Install in any Python >= 3.10 virtual environment (CUDA 12/13 + Blackwell SM120 GPU for the pure-CuTeDSL kernels; CPU/any CUDA GPU for the FP32 reference and table/chart scripts):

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

# Pure-CuTeDSL SM120 kernel parity, streaming closure, paged engine, and CUDA-graph tests (requires SM120 GPU)
python test_isocast_cutedsl.py

# Production paged CuTeDSL engine tests (requires SM120 GPU)
python test_paged_production.py
```

## Reproducing Paper Tables, Figures, and PDF (No GPU Required)

All 32 data tables under `paper/tables/` and all 20 figures under `paper/figures/` (spanning Qwen3-30B-A3B, Llama-3.1-8B-Instruct, and Mistral-7B-Instruct-v0.3, including single-GPU full-model E2E serving throughput, extended RULER tasks, and the 5-suite adversarial lost-token & per-layer softmax mass audit) regenerate deterministically from the committed raw JSON/Parquet files in [results/](results/):

```bash
python scripts/populate_paper_metrics.py --primary-clock 2200 --out-tex-dir paper/tables
python scripts/plot_latest_results.py --primary-clock 2200 --out-dir paper/figures
make -C paper pdf
```

To reproduce the 5-suite adversarial lost-token study from scratch (dataset build is CPU-only; runners require an SM120 GPU):

```bash
python benchmarks/lost_token/build_lost_token_suite.py
python benchmarks/lost_token/run_lost_token_isocast.py --model mistral_7b --trials 12 --resume
python benchmarks/lost_token/run_lost_token_isocast.py --model llama31_8b --trials 12 --resume
python benchmarks/lost_token/run_lost_token_isocast.py --model qwen3_30b_a3b --trials 12 --resume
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
| `ISOCAST_MULTIHOP_PATH`, `ISOCAST_GOVREPORT_TEST_PATH`, `ISOCAST_GOVREPORT_VAL_PATH` | Local dataset overrides for fully offline environments |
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
