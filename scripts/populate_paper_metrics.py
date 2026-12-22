#!/usr/bin/env python3
"""
Deterministic paper table & metric generator directly from raw JSON results.

Supports:
  - Auto-merging Stage 2 128K/256K n=6 expanded spans when present
  - Primary 2200 MHz Stage 1 / Stage 3 results + 2800 MHz clock-sensitivity comparison
  - Stage 4 tier occupancy, component ablations, and rotated/sparse baselines
  - Stage 5 free-running multi-needle retrieval (NIAH-S & NIAH-MV)
  - Direct deterministic injection into Markdown via `<!-- BEGIN_AUTO_TABLE:<id> -->` markers
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RESULTS_DIR = REPO_ROOT / "results"
DEFAULT_SLUG = "qwen3_30b_a3b_instruct_2507"

EXPECTED_LENGTHS = [8192, 16384, 32768, 65536, 131072, 262144]
LENGTH_LABELS = {
    8192: "8K",
    16384: "16K",
    32768: "32K",
    65536: "64K",
    131072: "128K",
    262144: "256K",
}

STAGE2_PRIMARY = [
    ("fp8_th", "FP8-TH", False),
    ("nvfp4_4o6k", "NVFP4 (4o6k)", False),
    ("nvfp4_4o6kv", "NVFP4 (4o6kv)", False),
    ("ic_acc", "IsoCast accurate", True),
    ("ic_bal", "IsoCast balanced", True),
    ("ic_fast", "IsoCast fast", True),
]

STAGE2_DIAGNOSTICS = [
    ("mw_fp8_th", "MW-FP8-TH*", False),
    ("mw_nvfp4_4o6k", "MW-NVFP4-4o6k*", False),
    ("mw_nvfp4_4o6kv", "MW-NVFP4-4o6kv*", False),
    ("mw_nvfp4_s6", "MW-NVFP4-s6*", False),
    ("ic_ceil", r"IsoCast $\varepsilon=0$ (dense)", False),
]

STAGE1_METHODS = [
    ("bf16", "BF16", False),
    ("fp8_th", "FP8-TH", False),
    ("nvfp4_4o6k", "NVFP4 (4o6k)", False),
    ("nvfp4_4o6kv", "NVFP4 (4o6kv)", False),
    ("isocast", "IsoCast", True),
]


def _check_finite(val: float, name: str) -> float:
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"Non-finite metric {name}: {val!r}")
    return f


def load_all_jsons(
    results_dir: Path,
    slug: str,
    primary_clock: str = "2200",
    allow_clock_fallback: bool = False,
) -> dict[str, Any]:
    p1_22 = results_dir / f"{slug}_stage1_ttft_2200mhz.json"
    p1_28 = results_dir / f"{slug}_stage1_ttft.json"
    p2_base = results_dir / f"{slug}_stage2_accuracy.json"
    p2_n6 = results_dir / f"{slug}_stage2_accuracy_128k256k_n6.json"
    p3_22 = results_dir / f"{slug}_stage3_showdown_2200mhz.json"
    p3_28 = results_dir / f"{slug}_stage3_showdown.json"
    p4 = results_dir / f"{slug}_stage4_ablations_occupancy.json"
    p5 = results_dir / f"{slug}_stage5_niah.json"

    if primary_clock == "2200":
        if p1_22.exists():
            s1, s1_clk = json.loads(p1_22.read_text()), "2200 MHz"
        elif allow_clock_fallback:
            s1, s1_clk = json.loads(p1_28.read_text()), "2800 MHz (fallback)"
        else:
            raise FileNotFoundError(
                f"Missing {p1_22} for --primary-clock 2200 (pass --allow-clock-fallback to fall back to 2800 MHz)."
            )
    else:
        s1, s1_clk = json.loads(p1_28.read_text()), "2800 MHz"

    s2 = json.loads(p2_base.read_text())
    if p2_n6.exists():
        ov = json.loads(p2_n6.read_text())
        by_l = {int(r["L"]): r for r in s2["results"]}
        for r in ov["results"]:
            by_l[int(r["L"])] = r
        s2["results"] = [by_l[L] for L in EXPECTED_LENGTHS]

    s3_28 = json.loads(p3_28.read_text())
    s3_22 = json.loads(p3_22.read_text()) if p3_22.exists() else None
    if primary_clock == "2200":
        if s3_22 is not None:
            s3, s3_clk = s3_22, "2200 MHz"
        elif allow_clock_fallback:
            s3, s3_clk = s3_28, "2800 MHz (fallback)"
        else:
            raise FileNotFoundError(
                f"Missing {p3_22} for --primary-clock 2200 (pass --allow-clock-fallback to fall back to 2800 MHz)."
            )
    else:
        s3, s3_clk = s3_28, "2800 MHz"

    s4 = json.loads(p4.read_text()) if p4.exists() else None
    s5 = json.loads(p5.read_text()) if p5.exists() else None
    return {
        "s1": s1, "s1_clk": s1_clk,
        "s2": s2,
        "s3": s3, "s3_clk": s3_clk, "s3_2200": s3_22, "s3_2800": s3_28,
        "s4": s4, "s5": s5,
    }


def _parse_stage3_cfg(cfg: str) -> str:
    if cfg.strip().startswith("Ragged"):
        return "Ragged $B=8$"
    parts = cfg.replace("L=", "").replace("B=", "").split()
    return f"{parts[0]}, $B={parts[1]}$" if len(parts) == 2 else cfg


# ============================================================================
# Deterministic Markdown Table Builders
# ============================================================================

def md_table_tier_occupancy(s4: dict) -> str:
    occ = {(int(r["L"]), r["preset"]): r for r in s4["part_a_occupancy"]}
    lines = [
        "| Context | Preset ($\\varepsilon$) | Prune (%) | Monopole (%) | Tier-1 (%) | Tier-2 (%) | Far Read (B/tok) | Total Read (B/tok) | Mean RL2 | Max RL2 |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    p_meta = [("ic_acc", "accurate (0.03)", False), ("ic_bal", "balanced (0.10)", True), ("ic_fast", "fast (0.20)", False)]
    for L in EXPECTED_LENGTHS:
        for i, (pk, plbl, bold) in enumerate(p_meta):
            r = occ[(L, pk)]
            ctx = f"**{LENGTH_LABELS[L]}**" if i == 0 else ""
            pl = f"**{plbl}**" if bold else plbl
            bf = f"**{r['b_far_krn']:.1f}**" if bold else f"{r['b_far_krn']:.1f}"
            bt = f"**{r['b_tot_krn']:.1f}**" if bold else f"{r['b_tot_krn']:.1f}"
            lines.append(
                f"| {ctx} | {pl} | {r['p_prn']:.1f} | {r['p_mo']:.1f} | {r['p_t1']:.1f} | {r['p_t2']:.1f} | "
                f"{bf} | {bt} | {r['mean_rl2']:.4f} | {r['max_rl2']:.4f} |"
            )
    return "\n".join(lines)


def md_table_per_layer_256k(s4: dict) -> str:
    lines = [
        "| Layer | Prune (%) | Monopole (%) | Tier-1 (%) | Tier-2 (%) | Far Read (B/tok) | Mean RL2 | Max RL2 |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in s4["part_a_per_layer_256k_bal"]:
        lines.append(
            f"| L{int(r['layer']):02d} | {r['p_prn']:.1f} | {r['p_mo']:.1f} | {r['p_t1']:.1f} | {r['p_t2']:.1f} | "
            f"{r['b_far_krn']:.1f} | {r['mean_rl2']:.4f} | {r['max_rl2']:.4f} |"
        )
    return "\n".join(lines)


def md_table_component_ablation(s4: dict) -> str:
    lines = [
        "| Variant ($\\varepsilon = 0.10$, balanced) | 64K Far B/tok | 64K Mean RL2 | 64K Max RL2 | 256K Far B/tok | 256K Mean RL2 | 256K Max RL2 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    r64 = {r["name"]: r for r in s4["part_b_ablations"]["64K"]}
    r256 = {r["name"]: r for r in s4["part_b_ablations"]["256K"]}
    pretty = {
        "Full IsoCast (bal)": "**Full IsoCast (balanced)**",
        "w/o Dual-Gauge (lam=1)": "w/o Dual-Gauge ($\\lambda = \\mathbf{1}$)",
        "w/o Clustering (contig 32)": "w/o Clustering (contiguous 32-tok)",
        "w/o Joint V (K-only lam_v=0)": "w/o Joint $V$ Clustering ($\\lambda_v = 0$)",
        "w/o Phase Weights (w_d=1)": "w/o Phase Weights ($w_j = 1$)",
        "w/o Esscher (0.5*sig^2=0)": "w/o Esscher Debiasing ($\\tfrac{1}{2}\\sigma^2 = 0$)",
        "w/o W_O GQA Weights (om=1)": "w/o $W_O$ GQA Weights ($\\omega_g = 1$)",
        "w/o Monopole (3-tier)": "w/o Monopole Tier (3-tier: Prn/T1/T2)",
        "w/o Prune (Mo/T1/T2)": "w/o Prune Tier (Mo/T1/T2)",
    }
    for r in s4["part_b_ablations"]["64K"]:
        k = r["name"]
        a, b = r64[k], r256[k]
        lbl = pretty.get(k, k)
        if k == "Full IsoCast (bal)":
            lines.append(
                f"| {lbl} | **{a['b_far_krn']:.1f}** | **{a['mean_rl2']:.4f}** | **{a['max_rl2']:.4f}** | "
                f"**{b['b_far_krn']:.1f}** | **{b['mean_rl2']:.4f}** | **{b['max_rl2']:.4f}** |"
            )
        else:
            lines.append(
                f"| {lbl} | {a['b_far_krn']:.1f} | {a['mean_rl2']:.4f} | {a['max_rl2']:.4f} | "
                f"{b['b_far_krn']:.1f} | {b['mean_rl2']:.4f} | {b['max_rl2']:.4f} |"
            )
    return "\n".join(lines)


def md_table_live_accuracy(s2: dict) -> str:
    by_l = {int(r["L"]): r for r in s2["results"]}
    hdr_cols = [f"{LENGTH_LABELS[L]} ($n={int(by_l[L]['n_docs'])}$)" for L in EXPECTED_LENGTHS]
    lines = [
        "| Method | " + " | ".join(hdr_cols) + " |",
        "| :--- | " + " | ".join([":---:"] * len(EXPECTED_LENGTHS)) + " |",
    ]
    blocks = [
        ("**KL Divergence ($\\times 10^{-3}$ nats/tok, $\\downarrow$)**", "kl", lambda m, s: f"{m*1e3:.2f}±{s*1e3:.2f}"),
        ("**Top-1 Token Agreement (%, $\\uparrow$)**", "top1", lambda m, s: f"{m:.1f}±{s:.1f}"),
        ("**Perplexity Shift ($\\Delta$PPL, closer to 0)**", "dppl", lambda m, s: f"0.00±{s:.2f}" if abs(round(m, 2)) == 0.0 else f"{m:+.2f}±{s:.2f}"),
    ]
    for hdr, key, fmt in blocks:
        lines.append(f"| {hdr} | " + " | ".join([""] * len(EXPECTED_LENGTHS)) + " |")
        for g_idx, grp in enumerate((STAGE2_PRIMARY, STAGE2_DIAGNOSTICS)):
            if g_idx == 1:
                lines.append("| *Diagnostic controls* | " + " | ".join([""] * len(EXPECTED_LENGTHS)) + " |")
            for mk, mlbl, bold in grp:
                le = mlbl.replace("*", r"\*")
                lbl = f"**{le}**" if bold else le
                vals = [fmt(by_l[L]["methods"][mk][f"{key}_mean"], by_l[L]["methods"][mk][f"{key}_se"]) for L in EXPECTED_LENGTHS]
                lines.append(f"| {lbl} | " + " | ".join(vals) + " |")
    return "\n".join(lines)


def md_table_niah(s5: dict) -> str:
    lines = [
        "| Context | Task | Needles | BF16 Exact | FP8-TH | NVFP4 (4o6k) | MW-NVFP4 (4o6k)\\* | **IsoCast bal** | **IsoCast fast** |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    task_lbl = {"niah_s": "NIAH-Single (1 needle)", "niah_mv": "NIAH-MultiValue (4 needles)"}
    tot_h = {m: 0 for m in ("bf16", "fp8_th", "nvfp4_4o6k", "mw_nvfp4_4o6k", "ic_bal", "ic_fast")}
    tot_n = 0
    tot_trials = 0
    for r in s5["summary"]:
        ms = r["methods"]
        tot_n += int(r["n_needles"])
        tot_trials += int(r["n_trials"])
        for m in tot_h:
            tot_h[m] += int(ms[m]["hits"])
        def _c(m, bold=False):
            s = f"{ms[m]['recall_pct']:.1f}% ({ms[m]['hits']}/{ms[m]['total']})"
            return f"**{s}**" if bold else s
        lines.append(
            f"| {int(r['L'])//1024}K | {task_lbl.get(r['task'], r['task'])} | {r['n_needles']} | "
            f"{_c('bf16')} | {_c('fp8_th')} | {_c('nvfp4_4o6k')} | {_c('mw_nvfp4_4o6k')} | "
            f"{_c('ic_bal', True)} | {_c('ic_fast', True)} |"
        )
    def _ct(m, bold=False):
        s = f"{100.0 * tot_h[m] / max(1, tot_n):.1f}% ({tot_h[m]}/{tot_n})"
        return f"**{s}**" if bold else s
    lines.append(
        f"| **Total** | **All {tot_trials} Free-Running Trials** | **{tot_n}** | "
        f"{_ct('bf16')} | {_ct('fp8_th')} | {_ct('nvfp4_4o6k')} | {_ct('mw_nvfp4_4o6k')} | "
        f"{_ct('ic_bal', True)} | {_ct('ic_fast', True)} |"
    )
    return "\n".join(lines)


def md_table_paged_decode(s3: dict) -> str:
    lines = [
        "| Config | Docs | BF16 | FP8-TH | NVFP4 | IC $\\varepsilon=0$ | IC acc | IC bal | IC fast | Speedup vs. NVFP4 | NVFP4 (GiB) | IC (GiB) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in s3["rows"]:
        cfg_md = _parse_stage3_cfg(r["config"])
        u, v = r["us"], r["vram_gib"]
        sp = u["fp4_mean"] / u["ic_bal"]
        sp_s = f"**{sp:.2f}×**" if round(sp, 2) > 1.0 else f"{sp:.2f}×"
        lines.append(
            f"| {cfg_md} | {r['n_indep_docs']} | {u['bf16']:,.1f} | {u['fp8_th']:,.1f} | {u['fp4_mean']:,.1f} | "
            f"{u['ic_ceil']:,.1f} | {u['ic_acc']:,.1f} | **{u['ic_bal']:,.1f}** | {u['ic_fast']:,.1f} | "
            f"{sp_s} | {v['fp4_full']:.1f} | {v['ic_full']:.1f} |"
        )
    return "\n".join(lines)


def md_table_clock_sensitivity(s3_22: dict, s3_28: dict) -> str:
    r22 = {r["config"].strip(): r for r in s3_22["rows"]}
    r28 = {r["config"].strip(): r for r in s3_28["rows"]}
    lines = [
        "| Config | BF16 (2200 / 2800 µs) | NVFP4 (2200 / 2800 µs) | IC bal (2200 / 2800 µs) | Speedup (2200 MHz) | Speedup (2800 MHz) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for row in s3_22["rows"]:
        k = row["config"].strip()
        a, b = r22[k]["us"], r28[k]["us"]
        sp22 = _check_finite(a["fp4_mean"] / a["ic_bal"], f"sp22:{k}")
        sp28 = _check_finite(b["fp4_mean"] / b["ic_bal"], f"sp28:{k}")
        sp22_s = f"**{sp22:.2f}×**" if round(sp22, 2) > 1.0 else f"{sp22:.2f}×"
        sp28_s = f"**{sp28:.2f}×**" if round(sp28, 2) > 1.0 else f"{sp28:.2f}×"
        lines.append(
            f"| {_parse_stage3_cfg(k)} | {a['bf16']:,.1f} / {b['bf16']:,.1f} | "
            f"{a['fp4_mean']:,.1f} / {b['fp4_mean']:,.1f} | "
            f"{a['ic_bal']:,.1f} / {b['ic_bal']:,.1f} | {sp22_s} | {sp28_s} |"
        )
    return "\n".join(lines)


def md_table_single_layer_rl2(s3: dict) -> str:
    lines = [
        "| Context | FP8-TH | NVFP4 (4o6k) | MW-NVFP4 (4o6k)\\* | IC $\\varepsilon=0$ | IC acc | IC bal | IC fast |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in s3["rows"]:
        cfg = r["config"].strip()
        if "B= 8" not in cfg and not cfg.startswith("Ragged"):
            continue
        lbl = "Ragged $B=8$" if cfg.startswith("Ragged") else cfg.replace("L=", "").replace("B= 8", "").strip()
        rl = r["rl2_mean_max"]
        lines.append(
            f"| {lbl} | {rl['fp8_th'][0]:.3f} | {rl['fp4_4o6k'][0]:.3f} | {rl['mw_4o6k'][0]:.3f} | "
            f"{rl['ic_ceil'][0]:.3f} | {rl['ic_acc'][0]:.3f} | **{rl['ic_bal'][0]:.3f}** | {rl['ic_fast'][0]:.3f} |"
        )
    return "\n".join(lines)


def md_table_rotated_sparse_baselines(s4: dict) -> str:
    occ = {(int(r["L"]), r["preset"]): r for r in s4["part_a_occupancy"]}
    b64 = {r["name"]: r for r in s4["part_c_baselines"]["64K"]}
    b256 = {r["name"]: r for r in s4["part_c_baselines"]["256K"]}

    lines = [
        "| Method | Storage (B/tok) | 64K Far Read (B/tok) | 64K Mean / Max RL2 | 256K Far Read (B/tok) | 256K Mean / Max RL2 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for pk, plbl, bold in [
        ("ic_acc", r"IsoCast accurate ($\varepsilon=0.03$)", False),
        ("ic_bal", r"**IsoCast balanced ($\varepsilon=0.10$)**", True),
        ("ic_fast", r"IsoCast fast ($\varepsilon=0.20$)", False),
    ]:
        a, b = occ[(65536, pk)], occ[(262144, pk)]
        if bold:
            lines.append(
                f"| {plbl} | **150.3** | **{a['b_far_krn']:.1f}** | **{a['mean_rl2']:.4f} / {a['max_rl2']:.4f}** | "
                f"**{b['b_far_krn']:.1f}** | **{b['mean_rl2']:.4f} / {b['max_rl2']:.4f}** |"
            )
        else:
            lines.append(
                f"| {plbl} | 150.3 | {a['b_far_krn']:.1f} | {a['mean_rl2']:.4f} / {a['max_rl2']:.4f} | "
                f"{b['b_far_krn']:.1f} | {b['mean_rl2']:.4f} / {b['max_rl2']:.4f} |"
            )
    order = [
        ("MW-NVFP4 (4o6k, unrot)", "MW-NVFP4 (4o6k)\\* unrotated"),
        ("MW-NVFP4 (4o6k) + H64",  "MW-NVFP4 (4o6k)\\* + $H_{64}$"),
        ("MW-NVFP4 (s6, unrot)",   "MW-NVFP4 (s6)\\* unrotated"),
        ("MW-NVFP4 (s6) + H64",    "MW-NVFP4 (s6)\\* + $H_{64}$"),
        ("Quest-GQA top12%",       "Quest-GQA (top 12% pages)"),
        ("Quest-PerHead top12%",   "Quest-PerHead (top 12%, GQA union)"),
        ("Quest-GQA top25%",       "Quest-GQA (top 25% pages)"),
        ("Quest-PerHead top25%",   "Quest-PerHead (top 25%, GQA union)"),
        ("Multipole-GQA top10%",   "Multipole-GQA (top 10% + centroids)"),
        ("Multipole-PH  top10%",   "Multipole-PerHead (top 10%, GQA union)"),
        ("Multipole-GQA top25%",   "Multipole-GQA (top 25% + centroids)"),
        ("Multipole-PH  top25%",   "Multipole-PerHead (top 25%, GQA union)"),
    ]
    for k, lbl in order:
        a, b = b64[k], b256[k]
        lines.append(
            f"| {lbl} | {a['stor_b']:.1f} | {a['b_far_krn']:.1f} | {a['mean_rl2']:.4f} / {a['max_rl2']:.4f} | "
            f"{b['b_far_krn']:.1f} | {b['mean_rl2']:.4f} / {b['max_rl2']:.4f} |"
        )
    return "\n".join(lines)


def md_table_append_closure(s3: dict) -> str:
    ac = s3["append_closure"]
    lines = [
        "| Batch | NVFP4 Write 4o6k (warm / cold µs) | NVFP4 Write 4o6kv (warm / cold µs) | IsoCast Tail Append (warm / cold µs) | IsoCast Amortized (warm / cold µs) | 48-Layer Closure Spike: Staggered / Simultaneous (ms) |",
        "| :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for b_int, bk in ((1, "B1"), (8, "B8"), (16, "B16")):
        e = ac[bk]
        w_4k, c_4k = e["b12x_4o6k_warm_cold_us_1l"]
        w_4kv, c_4kv = e["b12x_4o6kv_warm_cold_us_1l"]
        w_ap, c_ap = e["ic_unfused_append_warm_cold_us_1l"]
        w_am, c_am = e["ic_total_amort_unfused_warm_cold_us_1l"]
        sp_st = e["ic_sb_staggered_spike_warm_cold_ms"][1]
        sp_si = e["ic_sb_simultaneous_spike_warm_cold_ms"][1]
        spike_str = f"{sp_st:.2f}" if b_int == 1 else f"{sp_st:.2f} / {sp_si:.2f}"
        lines.append(f"| $B={b_int}$ | {w_4k:.2f} / {c_4k:.2f} | {w_4kv:.2f} / {c_4kv:.2f} | {w_ap:.2f} / {c_ap:.2f} | {w_am:.2f} / {c_am:.2f} | {spike_str} |")
    return "\n".join(lines)


def md_table_prefill_ttft(s1: dict) -> str:
    by_lm = {(int(r["L"]), r["method"]): r for r in s1["rows"]}
    lines = [
        "| Context | Method | TTFT (ms) | KV Pack Overhead (ms) | TTFT vs. BF16 | Peak (GiB) | Steady KV + Workspace (GiB) |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for L in EXPECTED_LENGTHS:
        for m_idx, (m_key, m_lbl, bold) in enumerate(STAGE1_METHODS):
            r = by_lm[(L, m_key)]
            ctx = f"**{LENGTH_LABELS[L]}**" if m_idx == 0 else ""
            lbl = f"**{m_lbl}**" if bold else m_lbl
            lines.append(
                f"| {ctx} | {lbl} | {r['ttft_ms']:,.1f} | {r['pack_write_wall_ms']:.1f} | "
                f"{r['vs_bf16']:.3f}× | {r['peak_gib']:.2f} | {r['full_kv_ws_gib']:.3f} |"
            )
    return "\n".join(lines)


def build_all_md_tables(data: dict[str, Any]) -> dict[str, str]:
    tabs = {
        "live_accuracy": md_table_live_accuracy(data["s2"]),
        "paged_decode": md_table_paged_decode(data["s3"]),
        "single_layer_rl2": md_table_single_layer_rl2(data["s3"]),
        "append_closure": md_table_append_closure(data["s3"]),
        "prefill_ttft": md_table_prefill_ttft(data["s1"]),
    }
    if data["s4"] is not None:
        tabs["tier_occupancy"] = md_table_tier_occupancy(data["s4"])
        tabs["per_layer_256k"] = md_table_per_layer_256k(data["s4"])
        tabs["component_ablation"] = md_table_component_ablation(data["s4"])
        tabs["rotated_sparse_baselines"] = md_table_rotated_sparse_baselines(data["s4"])
    if data["s5"] is not None:
        tabs["niah_retrieval"] = md_table_niah(data["s5"])
    if data["s3_2200"] is not None and data["s3_2800"] is not None:
        tabs["clock_sensitivity"] = md_table_clock_sensitivity(data["s3_2200"], data["s3_2800"])
    return tabs


# ============================================================================
# Deterministic LaTeX Table Builders (exact data parity with Markdown tables)
# ============================================================================

def _tex_wrap(colspec: str, header: str, body_lines: list[str], fontsize: str = r"\footnotesize", tabcolsep: str = "3.5pt") -> str:
    lines = [
        "% Auto-generated by scripts/populate_paper_metrics.py -- do not edit by hand.",
        "{%",
        r"\sffamily",
        fontsize,
        rf"\setlength{{\tabcolsep}}{{{tabcolsep}}}",
        r"\setlength{\aboverulesep}{0pt}",
        r"\setlength{\belowrulesep}{0pt}",
        r"\setlength{\extrarowheight}{2pt}",
        r"\renewcommand{\arraystretch}{1.16}",
        rf"\begin{{tabularx}}{{\textwidth}}{{{colspec}}}",
        r"\arrayrulecolor{ink}\toprule[0.9pt]",
        r"\rowcolor{cardbg}",
        header + r" \\[2pt]",
        r"\arrayrulecolor{rulelight}\midrule[0.5pt]",
        *body_lines,
        r"\arrayrulecolor{ink}\bottomrule[0.9pt]",
        r"\arrayrulecolor{black}",
        r"\end{tabularx}%",
        "}",
    ]
    return "\n".join(lines) + "\n"


def _tex_num_pm(mean: float, se: float, fmt: str = ".2f", scale: float = 1.0, signed: bool = False) -> str:
    m = mean * scale
    s = se * scale
    if signed:
        if abs(round(m, 2)) == 0.0:
            m_str = f"{0.0:{fmt}}"
        else:
            m_str = f"{m:+{fmt}}"
    else:
        m_str = f"{m:{fmt}}"
    return f"${m_str} \\pm {s:{fmt}}$"


def _tex_stage3_cfg(cfg: str) -> str:
    if cfg.strip().startswith("Ragged"):
        return r"Ragged $B{=}8$"
    parts = cfg.replace("L=", "").replace("B=", "").split()
    return rf"{parts[0]}, $B{{=}}{parts[1]}$" if len(parts) == 2 else cfg


def tex_table_tier_occupancy(s4: dict) -> str:
    occ = {(int(r["L"]), r["preset"]): r for r in s4["part_a_occupancy"]}
    header = (
        r"\textbf{Context} & \textbf{Preset ($\varepsilon$)} & \textbf{\shortstack{Prune\\(\%)}} & \textbf{\shortstack{Monopole\\(\%)}} & "
        r"\textbf{\shortstack{Tier-1\\(\%)}} & \textbf{\shortstack{Tier-2\\(\%)}} & \textbf{\shortstack{Far Read\\(B/tok)}} & "
        r"\textbf{\shortstack{Total Read\\(B/tok)}} & \textbf{\shortstack{Mean\\RL2}} & \textbf{\shortstack{Max\\RL2}}"
    )
    p_meta = [("ic_acc", "accurate (0.03)", False), ("ic_bal", "balanced (0.10)", True), ("ic_fast", "fast (0.20)", False)]
    rows = []
    for li, L in enumerate(EXPECTED_LENGTHS):
        if li > 0:
            rows.append(r"\arrayrulecolor{rulefaint}\midrule[0.35pt]")
        for i, (pk, plbl, bold) in enumerate(p_meta):
            r = occ[(L, pk)]
            ctx = rf"\textbf{{{LENGTH_LABELS[L]}}}" if i == 0 else ""
            pl = rf"\textbf{{{plbl}}}" if bold else plbl
            bf = rf"\textbf{{{r['b_far_krn']:.1f}}}" if bold else f"{r['b_far_krn']:.1f}"
            bt = rf"\textbf{{{r['b_tot_krn']:.1f}}}" if bold else f"{r['b_tot_krn']:.1f}"
            prefix = r"\rowcolor{rowwash}" if bold else ""
            rows.append(
                f"{prefix}{ctx} & {pl} & {r['p_prn']:.1f} & {r['p_mo']:.1f} & {r['p_t1']:.1f} & {r['p_t2']:.1f} & "
                f"{bf} & {bt} & {r['mean_rl2']:.4f} & {r['max_rl2']:.4f} \\\\"
            )
    return _tex_wrap("llYYYYYYYY", header, rows, fontsize=r"\footnotesize", tabcolsep="2.5pt")


def tex_table_per_layer_256k(s4: dict) -> str:
    header = (
        r"\textbf{Layer} & \textbf{Prune (\%)} & \textbf{Monopole (\%)} & \textbf{Tier-1 (\%)} & \textbf{Tier-2 (\%)} & "
        r"\textbf{Far Read (B/tok)} & \textbf{Mean RL2} & \textbf{Max RL2}"
    )
    rows = []
    for r in s4["part_a_per_layer_256k_bal"]:
        rows.append(
            f"L{int(r['layer']):02d} & {r['p_prn']:.1f} & {r['p_mo']:.1f} & {r['p_t1']:.1f} & {r['p_t2']:.1f} & "
            f"{r['b_far_krn']:.1f} & {r['mean_rl2']:.4f} & {r['max_rl2']:.4f} \\\\"
        )
    return _tex_wrap("YYYYYYYY", header, rows, fontsize=r"\footnotesize", tabcolsep="3.0pt")


def tex_table_component_ablation(s4: dict) -> str:
    header = (
        r"\textbf{Variant ($\varepsilon = 0.10$, balanced)} & \textbf{\shortstack{64K Far\\B/tok}} & \textbf{\shortstack{64K Mean\\RL2}} & "
        r"\textbf{\shortstack{64K Max\\RL2}} & \textbf{\shortstack{256K Far\\B/tok}} & \textbf{\shortstack{256K Mean\\RL2}} & \textbf{\shortstack{256K Max\\RL2}}"
    )
    r64 = {r["name"]: r for r in s4["part_b_ablations"]["64K"]}
    r256 = {r["name"]: r for r in s4["part_b_ablations"]["256K"]}
    pretty = {
        "Full IsoCast (bal)": r"\textbf{Full IsoCast (balanced)}",
        "w/o Dual-Gauge (lam=1)": r"w/o Dual-Gauge ($\lambda = \mathbf{1}$)",
        "w/o Clustering (contig 32)": r"w/o Clustering (contiguous 32-tok)",
        "w/o Joint V (K-only lam_v=0)": r"w/o Joint $V$ Clustering ($\lambda_v = 0$)",
        "w/o Phase Weights (w_d=1)": r"w/o Phase Weights ($w_j = 1$)",
        "w/o Esscher (0.5*sig^2=0)": r"w/o Esscher Debiasing ($\tfrac{1}{2}\sigma^2 = 0$)",
        "w/o W_O GQA Weights (om=1)": r"w/o $W_O$ GQA Weights ($\omega_g = 1$)",
        "w/o Monopole (3-tier)": r"w/o Monopole Tier (3-tier: Prn/T1/T2)",
        "w/o Prune (Mo/T1/T2)": r"w/o Prune Tier (Mo/T1/T2)",
    }
    rows = []
    for r in s4["part_b_ablations"]["64K"]:
        k = r["name"]
        a, b = r64[k], r256[k]
        lbl = pretty.get(k, k)
        if k == "Full IsoCast (bal)":
            rows.append(
                f"\\rowcolor{{rowwash}}{lbl} & \\textbf{{{a['b_far_krn']:.1f}}} & \\textbf{{{a['mean_rl2']:.4f}}} & \\textbf{{{a['max_rl2']:.4f}}} & "
                f"\\textbf{{{b['b_far_krn']:.1f}}} & \\textbf{{{b['mean_rl2']:.4f}}} & \\textbf{{{b['max_rl2']:.4f}}} \\\\"
            )
            rows.append(r"\arrayrulecolor{rulefaint}\midrule[0.35pt]")
        else:
            rows.append(
                f"{lbl} & {a['b_far_krn']:.1f} & {a['mean_rl2']:.4f} & {a['max_rl2']:.4f} & "
                f"{b['b_far_krn']:.1f} & {b['mean_rl2']:.4f} & {b['max_rl2']:.4f} \\\\"
            )
    return _tex_wrap("LYYYYYY", header, rows, fontsize=r"\footnotesize", tabcolsep="3.0pt")


def tex_table_live_accuracy(s2: dict) -> str:
    by_l = {int(r["L"]): r for r in s2["results"]}
    hdr_cols = [rf"\textbf{{{LENGTH_LABELS[L]} ($n{{=}}{int(by_l[L]['n_docs'])}$)}}" for L in EXPECTED_LENGTHS]
    header = r"\textbf{Method} & " + " & ".join(hdr_cols)
    blocks = [
        (r"\textbf{\textcolor{ink}{KL Divergence ($\times 10^{-3}$ nats/tok, $\downarrow$)}}", "kl", lambda m, s: _tex_num_pm(m, s, ".2f", 1e3, False)),
        (r"\textbf{\textcolor{ink}{Top-1 Token Agreement (\%, $\uparrow$)}}", "top1", lambda m, s: _tex_num_pm(m, s, ".1f", 1.0, False)),
        (r"\textbf{\textcolor{ink}{Perplexity Shift ($\Delta$PPL, closer to 0)}}", "dppl", lambda m, s: _tex_num_pm(m, s, ".2f", 1.0, True)),
    ]
    rows = []
    for b_idx, (hdr, key, fmt) in enumerate(blocks):
        if b_idx > 0:
            rows.append(r"\arrayrulecolor{rulelight}\midrule[0.5pt]")
        rows.append(rf"\rowcolor{{cardbg}}\multicolumn{{7}}{{l}}{{{hdr}}} \\")
        for g_idx, grp in enumerate((STAGE2_PRIMARY, STAGE2_DIAGNOSTICS)):
            if g_idx == 1:
                rows.append(r"\arrayrulecolor{rulefaint}\midrule[0.3pt]")
                rows.append(r"\multicolumn{7}{l}{\textit{\textcolor{muted}{Diagnostic controls}}} \\")
            for mk, mlbl, bold in grp:
                le = mlbl.replace("*", "$^*$")
                lbl = rf"\textbf{{{le}}}" if bold else le
                vals = [fmt(by_l[L]["methods"][mk][f"{key}_mean"], by_l[L]["methods"][mk][f"{key}_se"]) for L in EXPECTED_LENGTHS]
                prefix = r"\rowcolor{rowwash}" if mk == "ic_bal" else ""
                rows.append(prefix + lbl + " & " + " & ".join(vals) + r" \\")
    return _tex_wrap("lYYYYYY", header, rows, fontsize=r"\scriptsize", tabcolsep="2.5pt")


def tex_table_niah(s5: dict) -> str:
    header = (
        r"\textbf{Context} & \textbf{Task} & \textbf{Needles} & \textbf{\shortstack{BF16\\Exact}} & \textbf{FP8-TH} & "
        r"\textbf{\shortstack{NVFP4\\(4o6k)}} & \textbf{\shortstack{MW-NVFP4\\(4o6k)$^*$}} & "
        r"\textbf{\shortstack{IsoCast\\bal}} & \textbf{\shortstack{IsoCast\\fast}}"
    )
    task_lbl = {"niah_s": "NIAH-Single (1 needle)", "niah_mv": "NIAH-MultiValue (4 needles)"}
    tot_h = {m: 0 for m in ("bf16", "fp8_th", "nvfp4_4o6k", "mw_nvfp4_4o6k", "ic_bal", "ic_fast")}
    tot_n = 0
    tot_trials = 0
    rows = []
    for r in s5["summary"]:
        ms = r["methods"]
        tot_n += int(r["n_needles"])
        tot_trials += int(r["n_trials"])
        for m in tot_h:
            tot_h[m] += int(ms[m]["hits"])
        def _c(m, bold=False):
            s = f"{ms[m]['recall_pct']:.1f}\\% ({ms[m]['hits']}/{ms[m]['total']})"
            return rf"\textbf{{{s}}}" if bold else s
        rows.append(
            f"{int(r['L'])//1024}K & {task_lbl.get(r['task'], r['task'])} & {r['n_needles']} & "
            f"{_c('bf16')} & {_c('fp8_th')} & {_c('nvfp4_4o6k')} & {_c('mw_nvfp4_4o6k')} & "
            f"{_c('ic_bal', True)} & {_c('ic_fast', True)} \\\\"
        )
    def _ct(m, bold=False):
        s = f"{100.0 * tot_h[m] / max(1, tot_n):.1f}\\% ({tot_h[m]}/{tot_n})"
        return rf"\textbf{{{s}}}" if bold else s
    rows.append(r"\arrayrulecolor{rulelight}\midrule[0.5pt]")
    rows.append(
        f"\\rowcolor{{rowwash}}\\textbf{{Total}} & \\textbf{{All {tot_trials} Free-Running Trials}} & \\textbf{{{tot_n}}} & "
        f"{_ct('bf16')} & {_ct('fp8_th')} & {_ct('nvfp4_4o6k')} & {_ct('mw_nvfp4_4o6k')} & "
        f"{_ct('ic_bal', True)} & {_ct('ic_fast', True)} \\\\"
    )
    return _tex_wrap("cLcYYYYYY", header, rows, fontsize=r"\scriptsize", tabcolsep="2.0pt")


def tex_table_paged_decode(s3: dict) -> str:
    header = (
        r"\textbf{Config} & \textbf{Docs} & \textbf{BF16} & \textbf{FP8-TH} & \textbf{NVFP4} & \textbf{\shortstack{IC\\$\varepsilon{=}0$}} & "
        r"\textbf{\shortstack{IC\\acc}} & \textbf{\shortstack{IC\\bal}} & \textbf{\shortstack{IC\\fast}} & "
        r"\textbf{\shortstack{Speedup\\vs.\ NVFP4}} & \textbf{\shortstack{NVFP4\\(GiB)}} & \textbf{\shortstack{IC\\(GiB)}}"
    )
    rows = []
    for idx, r in enumerate(s3["rows"]):
        cfg_tex = _tex_stage3_cfg(r["config"])
        is_ragged = r["config"].strip().startswith("Ragged")
        if is_ragged:
            rows.append(r"\arrayrulecolor{rulelight}\midrule[0.5pt]")
        elif idx > 0 and idx % 3 == 0:
            rows.append(r"\arrayrulecolor{rulefaint}\midrule[0.35pt]")
        u, v = r["us"], r["vram_gib"]
        sp = u["fp4_mean"] / u["ic_bal"]
        sp_s = rf"\textbf{{\textcolor{{accentwarmdark}}{{{sp:.2f}$\times$}}}}" if round(sp, 2) > 1.0 else rf"{sp:.2f}$\times$"
        prefix = r"\rowcolor{rowwash}" if is_ragged else ""
        rows.append(
            f"{prefix}{cfg_tex} & {r['n_indep_docs']} & {u['bf16']:,.1f} & {u['fp8_th']:,.1f} & {u['fp4_mean']:,.1f} & "
            f"{u['ic_ceil']:,.1f} & {u['ic_acc']:,.1f} & \\textbf{{{u['ic_bal']:,.1f}}} & {u['ic_fast']:,.1f} & "
            f"{sp_s} & {v['fp4_full']:.1f} & {v['ic_full']:.1f} \\\\"
        )
    return _tex_wrap("lYYYYYYYYYYY", header, rows, fontsize=r"\scriptsize", tabcolsep="1.8pt")


def tex_table_clock_sensitivity(s3_22: dict, s3_28: dict) -> str:
    r22 = {r["config"].strip(): r for r in s3_22["rows"]}
    r28 = {r["config"].strip(): r for r in s3_28["rows"]}
    header = (
        r"\textbf{Config} & \textbf{\shortstack{BF16\\(2200 / 2800 $\mu$s)}} & \textbf{\shortstack{NVFP4\\(2200 / 2800 $\mu$s)}} & "
        r"\textbf{\shortstack{IC bal\\(2200 / 2800 $\mu$s)}} & \textbf{\shortstack{Speedup\\(2200 MHz)}} & \textbf{\shortstack{Speedup\\(2800 MHz)}}"
    )
    rows = []
    for idx, row in enumerate(s3_22["rows"]):
        k = row["config"].strip()
        is_ragged = k.startswith("Ragged")
        if is_ragged:
            rows.append(r"\arrayrulecolor{rulelight}\midrule[0.5pt]")
        elif idx > 0 and idx % 3 == 0:
            rows.append(r"\arrayrulecolor{rulefaint}\midrule[0.35pt]")
        a, b = r22[k]["us"], r28[k]["us"]
        sp22 = _check_finite(a["fp4_mean"] / a["ic_bal"], f"sp22:{k}")
        sp28 = _check_finite(b["fp4_mean"] / b["ic_bal"], f"sp28:{k}")
        sp22_s = rf"\textbf{{\textcolor{{accentwarmdark}}{{{sp22:.2f}$\times$}}}}" if round(sp22, 2) > 1.0 else rf"{sp22:.2f}$\times$"
        sp28_s = rf"\textbf{{{sp28:.2f}$\times$}}" if round(sp28, 2) > 1.0 else rf"{sp28:.2f}$\times$"
        prefix = r"\rowcolor{rowwash}" if is_ragged else ""
        rows.append(
            f"{prefix}{_tex_stage3_cfg(k)} & {a['bf16']:,.1f} / {b['bf16']:,.1f} & "
            f"{a['fp4_mean']:,.1f} / {b['fp4_mean']:,.1f} & "
            f"{a['ic_bal']:,.1f} / {b['ic_bal']:,.1f} & {sp22_s} & {sp28_s} \\\\"
        )
    return _tex_wrap("lYYYYY", header, rows, fontsize=r"\footnotesize", tabcolsep="3.0pt")


def tex_table_single_layer_rl2(s3: dict) -> str:
    header = (
        r"\textbf{Context} & \textbf{FP8-TH} & \textbf{\shortstack{NVFP4\\(4o6k)}} & \textbf{\shortstack{MW-NVFP4\\(4o6k)$^*$}} & \textbf{\shortstack{IC\\$\varepsilon{=}0$}} & "
        r"\textbf{\shortstack{IC\\acc}} & \textbf{\shortstack{IC\\bal}} & \textbf{\shortstack{IC\\fast}}"
    )
    rows = []
    for r in s3["rows"]:
        cfg = r["config"].strip()
        if "B= 8" not in cfg and not cfg.startswith("Ragged"):
            continue
        is_ragged = cfg.startswith("Ragged")
        if is_ragged:
            rows.append(r"\arrayrulecolor{rulelight}\midrule[0.5pt]")
        lbl = r"Ragged $B{=}8$" if is_ragged else cfg.replace("L=", "").replace("B= 8", "").strip()
        rl = r["rl2_mean_max"]
        prefix = r"\rowcolor{rowwash}" if is_ragged else ""
        rows.append(
            f"{prefix}{lbl} & {rl['fp8_th'][0]:.3f} & {rl['fp4_4o6k'][0]:.3f} & {rl['mw_4o6k'][0]:.3f} & "
            f"{rl['ic_ceil'][0]:.3f} & {rl['ic_acc'][0]:.3f} & \\textbf{{{rl['ic_bal'][0]:.3f}}} & {rl['ic_fast'][0]:.3f} \\\\"
        )
    return _tex_wrap("lYYYYYYY", header, rows, fontsize=r"\footnotesize", tabcolsep="3.0pt")


def tex_table_rotated_sparse_baselines(s4: dict) -> str:
    occ = {(int(r["L"]), r["preset"]): r for r in s4["part_a_occupancy"]}
    b64 = {r["name"]: r for r in s4["part_c_baselines"]["64K"]}
    b256 = {r["name"]: r for r in s4["part_c_baselines"]["256K"]}

    header = (
        r"\textbf{Method} & \textbf{\shortstack{Storage\\(B/tok)}} & \textbf{\shortstack{64K Far Read\\(B/tok)}} & "
        r"\textbf{\shortstack{64K Mean /\\Max RL2}} & \textbf{\shortstack{256K Far Read\\(B/tok)}} & \textbf{\shortstack{256K Mean /\\Max RL2}}"
    )
    rows = []
    for pk, plbl, bold in [
        ("ic_acc", r"IsoCast accurate ($\varepsilon{=}0.03$)", False),
        ("ic_bal", r"\textbf{IsoCast balanced ($\varepsilon{=}0.10$)}", True),
        ("ic_fast", r"IsoCast fast ($\varepsilon{=}0.20$)", False),
    ]:
        a, b = occ[(65536, pk)], occ[(262144, pk)]
        if bold:
            rows.append(
                f"\\rowcolor{{rowwash}}{plbl} & \\textbf{{150.3}} & \\textbf{{{a['b_far_krn']:.1f}}} & "
                f"\\textbf{{{a['mean_rl2']:.4f} / {a['max_rl2']:.4f}}} & "
                f"\\textbf{{{b['b_far_krn']:.1f}}} & \\textbf{{{b['mean_rl2']:.4f} / {b['max_rl2']:.4f}}} \\\\"
            )
        else:
            rows.append(
                f"{plbl} & 150.3 & {a['b_far_krn']:.1f} & {a['mean_rl2']:.4f} / {a['max_rl2']:.4f} & "
                f"{b['b_far_krn']:.1f} & {b['mean_rl2']:.4f} / {b['max_rl2']:.4f} \\\\"
            )
    rows.append(r"\arrayrulecolor{rulelight}\midrule[0.5pt]")
    order = [
        ("MW-NVFP4 (4o6k, unrot)", r"MW-NVFP4 (4o6k)$^*$ unrotated"),
        ("MW-NVFP4 (4o6k) + H64",  r"MW-NVFP4 (4o6k)$^*$ + $H_{64}$"),
        ("MW-NVFP4 (s6, unrot)",   r"MW-NVFP4 (s6)$^*$ unrotated"),
        ("MW-NVFP4 (s6) + H64",    r"MW-NVFP4 (s6)$^*$ + $H_{64}$"),
        ("Quest-GQA top12%",       r"Quest-GQA (top 12\% pages)"),
        ("Quest-PerHead top12%",   r"Quest-PerHead (top 12\%, GQA union)"),
        ("Quest-GQA top25%",       r"Quest-GQA (top 25\% pages)"),
        ("Quest-PerHead top25%",   r"Quest-PerHead (top 25\%, GQA union)"),
        ("Multipole-GQA top10%",   r"Multipole-GQA (top 10\% + centroids)"),
        ("Multipole-PH  top10%",   r"Multipole-PerHead (top 10\%, GQA union)"),
        ("Multipole-GQA top25%",   r"Multipole-GQA (top 25\% + centroids)"),
        ("Multipole-PH  top25%",   r"Multipole-PerHead (top 25\%, GQA union)"),
    ]
    for idx, (k, lbl) in enumerate(order):
        if idx == 4:
            rows.append(r"\arrayrulecolor{rulefaint}\midrule[0.35pt]")
        a, b = b64[k], b256[k]
        rows.append(
            f"{lbl} & {a['stor_b']:.1f} & {a['b_far_krn']:.1f} & {a['mean_rl2']:.4f} / {a['max_rl2']:.4f} & "
            f"{b['b_far_krn']:.1f} & {b['mean_rl2']:.4f} / {b['max_rl2']:.4f} \\\\"
        )
    return _tex_wrap("lYYYYY", header, rows, fontsize=r"\footnotesize", tabcolsep="2.8pt")


def tex_table_append_closure(s3: dict) -> str:
    ac = s3["append_closure"]
    header = (
        r"\textbf{Batch} & \textbf{\shortstack{NVFP4 Write 4o6k\\(warm / cold $\mu$s)}} & "
        r"\textbf{\shortstack{NVFP4 Write 4o6kv\\(warm / cold $\mu$s)}} & "
        r"\textbf{\shortstack{IsoCast Tail Append\\(warm / cold $\mu$s)}} & "
        r"\textbf{\shortstack{IsoCast Amortized\\(warm / cold $\mu$s)}} & "
        r"\textbf{\shortstack{48-Layer Closure Spike:\\Staggered / Simultaneous (ms)}}"
    )
    rows = []
    for b_int, bk in ((1, "B1"), (8, "B8"), (16, "B16")):
        e = ac[bk]
        w_4k, c_4k = e["b12x_4o6k_warm_cold_us_1l"]
        w_4kv, c_4kv = e["b12x_4o6kv_warm_cold_us_1l"]
        w_ap, c_ap = e["ic_unfused_append_warm_cold_us_1l"]
        w_am, c_am = e["ic_total_amort_unfused_warm_cold_us_1l"]
        sp_st = e["ic_sb_staggered_spike_warm_cold_ms"][1]
        sp_si = e["ic_sb_simultaneous_spike_warm_cold_ms"][1]
        spike_str = f"{sp_st:.2f}" if b_int == 1 else f"{sp_st:.2f} / {sp_si:.2f}"
        rows.append(
            f"$B{{=}}{b_int}$ & {w_4k:.2f} / {c_4k:.2f} & {w_4kv:.2f} / {c_4kv:.2f} & "
            f"{w_ap:.2f} / {c_ap:.2f} & {w_am:.2f} / {c_am:.2f} & {spike_str} \\\\"
        )
    return _tex_wrap("cYYYYY", header, rows, fontsize=r"\scriptsize", tabcolsep="2.4pt")


def tex_table_prefill_ttft(s1: dict) -> str:
    by_lm = {(int(r["L"]), r["method"]): r for r in s1["rows"]}
    header = (
        r"\textbf{Context} & \textbf{Method} & \textbf{\shortstack{TTFT\\(ms)}} & \textbf{\shortstack{KV Pack\\Overhead (ms)}} & "
        r"\textbf{\shortstack{TTFT vs.\\BF16}} & \textbf{\shortstack{Peak\\(GiB)}} & \textbf{\shortstack{Steady KV +\\Workspace (GiB)}}"
    )
    rows = []
    for li, L in enumerate(EXPECTED_LENGTHS):
        if li > 0:
            rows.append(r"\arrayrulecolor{rulefaint}\midrule[0.35pt]")
        for m_idx, (m_key, m_lbl, bold) in enumerate(STAGE1_METHODS):
            r = by_lm[(L, m_key)]
            ctx = rf"\textbf{{{LENGTH_LABELS[L]}}}" if m_idx == 0 else ""
            lbl = rf"\textbf{{{m_lbl}}}" if bold else m_lbl
            prefix = r"\rowcolor{rowwash}" if bold else ""
            rows.append(
                f"{prefix}{ctx} & {lbl} & {r['ttft_ms']:,.1f} & {r['pack_write_wall_ms']:.1f} & "
                f"{r['vs_bf16']:.3f}$\\times$ & {r['peak_gib']:.2f} & {r['full_kv_ws_gib']:.3f} \\\\"
            )
    return _tex_wrap("clYYYYY", header, rows, fontsize=r"\footnotesize", tabcolsep="3.0pt")


def build_all_tex_tables(data: dict[str, Any]) -> dict[str, str]:
    tabs = {
        "live_accuracy": tex_table_live_accuracy(data["s2"]),
        "paged_decode": tex_table_paged_decode(data["s3"]),
        "single_layer_rl2": tex_table_single_layer_rl2(data["s3"]),
        "append_closure": tex_table_append_closure(data["s3"]),
        "prefill_ttft": tex_table_prefill_ttft(data["s1"]),
    }
    if data["s4"] is not None:
        tabs["tier_occupancy"] = tex_table_tier_occupancy(data["s4"])
        tabs["per_layer_256k"] = tex_table_per_layer_256k(data["s4"])
        tabs["component_ablation"] = tex_table_component_ablation(data["s4"])
        tabs["rotated_sparse_baselines"] = tex_table_rotated_sparse_baselines(data["s4"])
    if data["s5"] is not None:
        tabs["niah_retrieval"] = tex_table_niah(data["s5"])
    if data["s3_2200"] is not None and data["s3_2800"] is not None:
        tabs["clock_sensitivity"] = tex_table_clock_sensitivity(data["s3_2200"], data["s3_2800"])
    return tabs


def write_tex_tables(tex_dir: Path, tex_tables: dict[str, str]) -> list[Path]:
    tex_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for tid, content in tex_tables.items():
        out_path = tex_dir / f"table_{tid}.tex"
        out_path.write_text(content, encoding="utf-8")
        written.append(out_path)
    return written


def inject_tables_into_markdown(md_path: Path, tables: dict[str, str]) -> list[str]:
    orig_text = md_path.read_text(encoding="utf-8")
    begin_ids = re.findall(r"<!-- BEGIN_AUTO_TABLE:([A-Za-z0-9_]+) -->", orig_text)
    end_ids = re.findall(r"<!-- END_AUTO_TABLE:([A-Za-z0-9_]+) -->", orig_text)
    if begin_ids != end_ids:
        raise ValueError(f"Mismatched AUTO_TABLE begin/end markers in {md_path}: begin={begin_ids}, end={end_ids}")
    if len(begin_ids) != len(set(begin_ids)):
        raise ValueError(f"Duplicate AUTO_TABLE markers in {md_path}: {begin_ids}")
    missing = [tid for tid in begin_ids if tid not in tables]
    if missing:
        raise KeyError(f"Markdown {md_path} references AUTO_TABLE ids not built from available JSONs: {missing}")

    text = orig_text
    replaced = []
    for tid in begin_ids:
        content = tables[tid]
        pat = re.compile(
            rf"(<!-- BEGIN_AUTO_TABLE:{re.escape(tid)} -->)[ \t]*\r?\n(?:.*?\r?\n)?[ \t]*(<!-- END_AUTO_TABLE:{re.escape(tid)} -->)",
            re.DOTALL,
        )
        matches = list(pat.finditer(text))
        if len(matches) != 1:
            raise ValueError(f"Expected exactly 1 AUTO_TABLE block for '{tid}' in {md_path}, found {len(matches)}")
        text = pat.sub(lambda m, c=content: f"{m.group(1)}\n{c}\n{m.group(2)}", text, count=1)
        replaced.append(tid)
    if text != orig_text:
        md_path.write_text(text, encoding="utf-8")
    return replaced


def main() -> None:
    ap = argparse.ArgumentParser(description="Deterministically build/inject paper tables from raw JSONs.")
    ap.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    ap.add_argument("--model-slug", default=DEFAULT_SLUG)
    ap.add_argument("--primary-clock", choices=("2200", "2800"), default="2200")
    ap.add_argument("--allow-clock-fallback", action="store_true", help="Permit falling back to 2800 MHz if 2200 MHz Stage 1/3 JSON is absent.")
    ap.add_argument("--out-tex-dir", type=Path, default=None, help="Write standalone LaTeX table files (table_<id>.tex) into this directory.")
    ap.add_argument("--inject-md", type=Path, default=None, help="Inject auto-generated tables into a Markdown file in place.")
    ap.add_argument("--out-md", type=Path, default=None, help="Optional standalone Markdown preview of all generated tables.")
    args = ap.parse_args()

    data = load_all_jsons(
        args.results_dir,
        args.model_slug,
        primary_clock=args.primary_clock,
        allow_clock_fallback=args.allow_clock_fallback,
    )
    tables = build_all_md_tables(data)
    print(f"Loaded raw JSONs (Stage 1={data['s1_clk']}, Stage 3={data['s3_clk']}); built {len(tables)} deterministic tables: {list(tables.keys())}")

    out_tex_dir = args.out_tex_dir
    if out_tex_dir is None and args.inject_md is None and args.out_md is None:
        out_tex_dir = REPO_ROOT / "paper" / "tables"

    if out_tex_dir is not None:
        tex_tables = build_all_tex_tables(data)
        written = write_tex_tables(out_tex_dir, tex_tables)
        print(f"Wrote {len(written)} LaTeX tables to {out_tex_dir}")

    if args.inject_md is not None:
        replaced = inject_tables_into_markdown(args.inject_md, tables)
        print(f"Injected {len(replaced)} tables into {args.inject_md}: {replaced}")

    if args.out_md is not None:
        parts = [f"# Auto-Generated Tables (Stage 1: {data['s1_clk']}, Stage 3: {data['s3_clk']})\n"]
        for k, v in tables.items():
            parts.append(f"## {k}\n\n{v}\n")
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text("\n".join(parts), encoding="utf-8")
        print(f"Wrote preview to {args.out_md}")


if __name__ == "__main__":
    main()
