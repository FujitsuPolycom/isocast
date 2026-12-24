"""
Merge per-length sharded outputs from parallel multi-GPU lost-token runs into unified
tidy Parquet + CSV + JSON directories (`isoindex/` or `isocast/<model_slug>/`).
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq


def _write_tidy(rows: list[dict[str, Any]], base: Path):
    if not rows:
        return
    base.parent.mkdir(parents=True, exist_ok=True)
    cols = list(dict.fromkeys(k for r in rows for k in r.keys()))
    pq.write_table(pa.Table.from_pylist(rows), base.with_suffix(".parquet"), compression="zstd")
    with open(base.with_suffix(".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def merge_track(prefix: str, part_dirs: list[Path], out_dir: Path) -> dict[str, Any]:
    layer_map: dict[tuple, dict[str, Any]] = {}
    trial_map: dict[tuple, dict[str, Any]] = {}
    traces: list[dict[str, Any]] = []
    seen_trace_keys: set[tuple] = set()
    wall_sum = 0.0
    summaries = []

    for pdir in part_dirs:
        lp = pdir / f"{prefix}_per_layer.parquet"
        tp = pdir / f"{prefix}_trials.parquet"
        trp = pdir / f"{prefix}_traces.json"
        sp = pdir / f"{prefix}_summary.json"
        if lp.exists():
            for r in pq.read_table(lp).to_pylist():
                key = (r["example_id"], int(r["turn"]), int(r["layer"]), r["method"])
                layer_map[key] = r
        if tp.exists():
            for r in pq.read_table(tp).to_pylist():
                key = (r["example_id"], r["method"])
                trial_map[key] = r
        if trp.exists():
            for t in json.loads(trp.read_text()):
                tk = (t.get("example_id"), t.get("layer"), t.get("method"), t.get("model_slug"))
                if tk not in seen_trace_keys:
                    seen_trace_keys.add(tk)
                    traces.append(t)
        if sp.exists():
            s = json.loads(sp.read_text())
            summaries.append(s)
            wall_sum += float(s.get("wall_seconds", 0.0))

    layer_rows = [layer_map[k] for k in sorted(layer_map.keys())]
    trial_rows = [trial_map[k] for k in sorted(trial_map.keys())]

    out_dir.mkdir(parents=True, exist_ok=True)
    _write_tidy(layer_rows, out_dir / f"{prefix}_per_layer")
    _write_tidy(trial_rows, out_dir / f"{prefix}_trials")
    (out_dir / f"{prefix}_traces.json").write_text(json.dumps(traces, indent=2))

    lengths = sorted({int(r["L"]) for r in (trial_rows or layer_rows)})
    slices = sorted({r["slice_name"] for r in (trial_rows or layer_rows)})
    methods = sorted({r["method"] for r in (trial_rows or layer_rows)})
    merged_summary = {
        "track": prefix,
        "merged_from": [str(p) for p in part_dirs],
        "lengths": lengths,
        "slices": slices,
        "methods": methods,
        "n_layer_rows": len(layer_rows),
        "n_trial_rows": len(trial_rows),
        "n_traces": len(traces),
        "total_gpu_wall_seconds": round(wall_sum, 2),
        "part_summaries": summaries,
    }
    (out_dir / f"{prefix}_summary.json").write_text(json.dumps(merged_summary, indent=2))
    print(
        f"Merged {len(part_dirs)} parts -> {out_dir} | lengths={lengths} | "
        f"layers={len(layer_rows)} | trials={len(trial_rows)} | traces={len(traces)}",
        flush=True,
    )
    return merged_summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", choices=["isoindex", "isocast"], required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--parts", type=Path, nargs="+", required=True)
    args = ap.parse_args()
    merge_track(args.prefix, args.parts, args.out_dir)


if __name__ == "__main__":
    main()
