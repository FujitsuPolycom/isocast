#!/usr/bin/env bash
# Portable end-to-end reproduction script for the IsoCast Qwen3-30B-A3B benchmark suite.
#
# Environment variables (all optional):
#   PYTHON            Python interpreter (defaults to $REPO_ROOT/.venv/bin/python if present, else python3)
#   MODEL             HuggingFace model ID (default: Qwen/Qwen3-30B-A3B-Instruct-2507)
#   ISOCAST_KV_DIR    Directory for Stage 0 KV snapshots (default: ${TMPDIR:-/tmp}/isocast_eval_kv)
#   FLASHINFER_PATH   Optional path to a local FlashInfer checkout providing b12x NVFP4
#   LOCK_CLOCK_MHZ    Optional GPU graphics clock to lock via `sudo -n nvidia-smi` (e.g. 2200)
#   CLOCK_TAG         Filename suffix for timed Stage 1 / Stage 3 JSONs (default: _2200mhz when LOCK_CLOCK_MHZ=2200)
#   SKIP_CAPTURE      Set to 1 to reuse existing Stage 0 KV snapshots in ISOCAST_KV_DIR
#   PRESOAK_SEC       Thermal warmup duration in seconds for timed stages (default: 30)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DIR="$REPO_ROOT/benchmarks/eval"
RES="$REPO_ROOT/results"

if [[ -n "${PYTHON:-}" ]]; then
    PY="$PYTHON"
elif [[ -x "$REPO_ROOT/.venv/bin/python" ]]; then
    PY="$REPO_ROOT/.venv/bin/python"
else
    PY="$(command -v python3 || command -v python)"
fi

MODEL="${MODEL:-Qwen/Qwen3-30B-A3B-Instruct-2507}"
SLUG="$(echo "${MODEL##*/}" | tr '[:upper:].-' '[:lower:]__')"
KV_DIR="${ISOCAST_KV_DIR:-${TMPDIR:-/tmp}/isocast_eval_kv}"
PRESOAK_SEC="${PRESOAK_SEC:-30}"
LOCK_CLOCK_MHZ="${LOCK_CLOCK_MHZ:-}"
if [[ -n "${CLOCK_TAG:-}" ]]; then
    TAG="$CLOCK_TAG"
elif [[ -n "$LOCK_CLOCK_MHZ" ]]; then
    TAG="_${LOCK_CLOCK_MHZ}mhz"
else
    TAG=""
fi

LOCKED_GPUS=()
cleanup() {
    if [[ ${#LOCKED_GPUS[@]} -gt 0 ]]; then
        echo "Resetting GPU graphics clocks..."
        for gid in "${LOCKED_GPUS[@]}"; do
            sudo -n /usr/bin/nvidia-smi --id "$gid" --reset-gpu-clocks || true
        done
    fi
}
trap cleanup EXIT INT TERM

if [[ -n "$LOCK_CLOCK_MHZ" ]]; then
    echo "Locking GPUs to ${LOCK_CLOCK_MHZ} MHz..."
    mapfile -t GPU_UUIDS < <(nvidia-smi --query-gpu=uuid --format=csv,noheader)
    for gid in "${GPU_UUIDS[@]}"; do
        gid="${gid//[[:space:]]/}"
        [[ -z "$gid" ]] && continue
        sudo -n /usr/bin/nvidia-smi --id "$gid" --lock-gpu-clocks="${LOCK_CLOCK_MHZ},${LOCK_CLOCK_MHZ}"
        LOCKED_GPUS+=("$gid")
    done
    nvidia-smi --query-gpu=index,clocks.gr,clocks.max.gr,power.draw,temperature.gpu --format=csv
fi

if [[ "${SKIP_CAPTURE:-0}" != "1" ]]; then
    echo "=== [Stage 0] Capturing independent-stream KV snapshots -> $KV_DIR ==="
    "$PY" "$DIR/stage0_capture_indep_streams.py" --model "$MODEL" --out-dir "$KV_DIR"
fi

echo "=== [Stage 1] Prefill TTFT & Memory ==="
"$PY" "$DIR/stage1_ttft_all_methods.py" \
    --model "$MODEL" \
    --presoak-sec "$PRESOAK_SEC" \
    --json-out "$RES/${SLUG}_stage1_ttft${TAG}.json"

echo "=== [Stage 2a] Live 48-Layer Accuracy (8K..64K) ==="
"$PY" "$DIR/stage2_live_accuracy.py" \
    --model "$MODEL" \
    --lengths 8192,16384,32768,65536 \
    --n-docs 5,5,4,3 \
    --json-out "$RES/${SLUG}_stage2_accuracy.json"

echo "=== [Stage 2b] Live 48-Layer Accuracy (128K & 256K, n=6 disjoint spans) ==="
"$PY" "$DIR/stage2_live_accuracy.py" \
    --model "$MODEL" \
    --lengths 131072,262144 \
    --n-docs 6,6 \
    --start-offset 2950560 \
    --json-out "$RES/${SLUG}_stage2_accuracy_128k256k_n6.json"

echo "=== [Stage 3] Interleaved Paged Decode Latency, VRAM & Append/Closure ==="
"$PY" "$DIR/stage3_interleaved_showdown.py" \
    --kv-dir "$KV_DIR" \
    --presoak-sec "$PRESOAK_SEC" \
    --json-out "$RES/${SLUG}_stage3_showdown${TAG}.json"

echo "=== [Stage 4] Tier Occupancy, Component Ablation & Rotated/Sparse Baselines ==="
"$PY" "$DIR/stage4_ablations_and_occupancy.py" \
    --kv-dir "$KV_DIR" \
    --batch-size 8 \
    --json-out "$RES/${SLUG}_stage4_ablations_occupancy.json"

echo "=== [Stage 5] Free-Running Multi-Needle Retrieval (NIAH-S & NIAH-MV) ==="
"$PY" "$DIR/stage5_niah_needle.py" \
    --model "$MODEL" \
    --lengths 32768,65536,131072 \
    --trials-per-task 5,5,4 \
    --json-out "$RES/${SLUG}_stage5_niah.json"

echo "=== Regenerating paper LaTeX tables & figures ==="
"$PY" "$REPO_ROOT/scripts/populate_paper_metrics.py" --out-tex-dir "$REPO_ROOT/paper/tables"
"$PY" "$REPO_ROOT/scripts/plot_latest_results.py" --out-dir "$REPO_ROOT/paper/figures"

echo "All stages complete!"
