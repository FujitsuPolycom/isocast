#!/usr/bin/env python3
"""
Deterministic paper table & metric generator directly from raw JSON results.

Supports:
  - Auto-merging Qwen3 Stage 2 128K/256K n=6 expanded spans when present
  - Primary 2200 MHz Stage 1 / Stage 3 results + unlocked-boost (*_2800mhz.json) clock-sensitivity comparison
  - Stage 4 tier occupancy, component ablations, and rotated/sparse baselines
  - Stage 5 free-running multi-needle retrieval (NIAH-S & NIAH-MV)
  - Multi-architecture tables for Llama-3.1-8B-Instruct (8K-128K) and Mistral-7B-Instruct-v0.3 (8K-32K)
  - Standalone editorial LaTeX table generation (`--out-tex-dir`) and Markdown injection (`--inject-md`)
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
LLAMA_SLUG = "llama_3_1_8b_instruct"
MISTRAL_SLUG = "mistral_7b_instruct_v0_3"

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


def _len_lbl(L: int) -> str:
    return LENGTH_LABELS.get(int(L), f"{int(L) // 1024}K")


def load_model_jsons(
    results_dir: Path,
    slug: str,
    primary_clock: str = "2200",
    allow_clock_fallback: bool = False,
) -> dict[str, Any]:
    p1_22 = results_dir / f"{slug}_stage1_ttft_2200mhz.json"
    p1_28 = results_dir / f"{slug}_stage1_ttft_2800mhz.json"
    p2_base = results_dir / f"{slug}_stage2_accuracy.json"
    p2_n6 = results_dir / f"{slug}_stage2_accuracy_128k256k_n6.json"
    p3_22 = results_dir / f"{slug}_stage3_showdown_2200mhz.json"
    p3_28 = results_dir / f"{slug}_stage3_showdown_2800mhz.json"
    p4 = results_dir / f"{slug}_stage4_ablations_occupancy.json"
    p5 = results_dir / f"{slug}_stage5_niah.json"

    if primary_clock == "2200":
        if p1_22.exists():
            s1, s1_clk = json.loads(p1_22.read_text()), "2200 MHz"
        elif allow_clock_fallback and p1_28.exists():
            s1, s1_clk = json.loads(p1_28.read_text()), "unlocked boost (fallback)"
        else:
            raise FileNotFoundError(f"Missing {p1_22} for --primary-clock 2200.")
    else:
        s1, s1_clk = json.loads(p1_28.read_text()), "unlocked boost"

    s2 = json.loads(p2_base.read_text())
    if p2_n6.exists():
        ov = json.loads(p2_n6.read_text())
        by_l = {int(r["L"]): r for r in s2["results"]}
        for r in ov["results"]:
            by_l[int(r["L"])] = r
        s2["results"] = [by_l[L] for L in sorted(by_l)]

    s3_28 = json.loads(p3_28.read_text()) if p3_28.exists() else None
    s3_22 = json.loads(p3_22.read_text()) if p3_22.exists() else None
    if primary_clock == "2200":
        if s3_22 is not None:
            s3, s3_clk = s3_22, "2200 MHz"
        elif allow_clock_fallback and s3_28 is not None:
            s3, s3_clk = s3_28, "unlocked boost (fallback)"
        else:
            raise FileNotFoundError(f"Missing {p3_22} for --primary-clock 2200.")
    else:
        if s3_28 is None:
            raise FileNotFoundError(f"Missing {p3_28} for --primary-clock 2800.")
        s3, s3_clk = s3_28, "unlocked boost"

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
    lengths = sorted({int(r["L"]) for r in s4["part_a_occupancy"]})
    lines = [
        "| Context | Preset ($\\varepsilon$) | Prune (%) | Centroid (%) | Tier-1 (%) | Tier-2 (%) | Far Read (B/tok) | Total Read (B/tok) | Mean RL2 | Max RL2 |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    p_meta = [("ic_acc", "accurate (0.03)", False), ("ic_bal", "balanced (0.10)", True), ("ic_fast", "fast (0.20)", False)]
    for L in lengths:
        for i, (pk, plbl, bold) in enumerate(p_meta):
            r = occ[(L, pk)]
            ctx = f"**{_len_lbl(L)}**" if i == 0 else ""
            pl = f"**{plbl}**" if bold else plbl
            bf = f"**{r['b_far_krn']:.1f}**" if bold else f"{r['b_far_krn']:.1f}"
            bt = f"**{r['b_tot_krn']:.1f}**" if bold else f"{r['b_tot_krn']:.1f}"
            lines.append(
                f"| {ctx} | {pl} | {r['p_prn']:.1f} | {r['p_mo']:.1f} | {r['p_t1']:.1f} | {r['p_t2']:.1f} | "
                f"{bf} | {bt} | {r['mean_rl2']:.4f} | {r['max_rl2']:.4f} |"
            )
    return "\n".join(lines)


def md_table_per_layer(s4: dict, key: str = "part_a_per_layer_256k_bal") -> str:
    lines = [
        "| Layer | Prune (%) | Centroid (%) | Tier-1 (%) | Tier-2 (%) | Far Read (B/tok) | Mean RL2 | Max RL2 |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in s4[key]:
        lines.append(
            f"| L{int(r['layer']):02d} | {r['p_prn']:.1f} | {r['p_mo']:.1f} | {r['p_t1']:.1f} | {r['p_t2']:.1f} | "
            f"{r['b_far_krn']:.1f} | {r['mean_rl2']:.4f} | {r['max_rl2']:.4f} |"
        )
    return "\n".join(lines)


def md_table_component_ablation(s4: dict) -> str:
    lkeys = list(s4["part_b_ablations"].keys())
    pretty = {
        "Full IsoCast (bal)": "**Full IsoCast (balanced)**",
        "w/o Dual-Gauge (lam=1)": "w/o Online $Q/K$ Scaling ($\\lambda = \\mathbf{1}$)",
        "w/o Clustering (contig 32)": "w/o Clustering (contiguous 32-tok)",
        "w/o Joint V (K-only lam_v=0)": "w/o Joint $V$ Clustering ($\\lambda_v = 0$)",
        "w/o Phase Weights (w_d=1)": "w/o RoPE Phase Weights ($w_j = 1$)",
        "w/o Esscher (0.5*sig^2=0)": "w/o Variance Correction ($\\tfrac{1}{2}\\sigma^2 = 0$)",
        "w/o W_O GQA Weights (om=1)": "w/o $W_O$ GQA Weights ($\\omega_g = 1$)",
        "w/o Monopole (3-tier)": "w/o Centroid-Only Tier (Prune/T1/T2)",
        "w/o Prune (Mo/T1/T2)": "w/o Prune Tier (Centroid/T1/T2)",
    }
    hdr = ["Variant ($\\varepsilon = 0.10$, balanced)"]
    for lk in lkeys:
        hdr.extend([f"{lk} Far B/tok", f"{lk} Mean RL2", f"{lk} Max RL2"])
    lines = [
        "| " + " | ".join(hdr) + " |",
        "| :--- | " + " | ".join([":---:"] * (3 * len(lkeys))) + " |",
    ]
    by_lk = {lk: {r["name"]: r for r in s4["part_b_ablations"][lk]} for lk in lkeys}
    for r0 in s4["part_b_ablations"][lkeys[0]]:
        k = r0["name"]
        lbl = pretty.get(k, k)
        cells = [lbl]
        for lk in lkeys:
            a = by_lk[lk][k]
            if k == "Full IsoCast (bal)":
                cells.extend([f"**{a['b_far_krn']:.1f}**", f"**{a['mean_rl2']:.4f}**", f"**{a['max_rl2']:.4f}**"])
            else:
                cells.extend([f"{a['b_far_krn']:.1f}", f"{a['mean_rl2']:.4f}", f"{a['max_rl2']:.4f}"])
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def md_table_live_accuracy(s2: dict) -> str:
    by_l = {int(r["L"]): r for r in s2["results"]}
    lengths = sorted(by_l)
    hdr_cols = [f"{_len_lbl(L)} ($n={int(by_l[L]['n_docs'])}$)" for L in lengths]
    lines = [
        "| Method | " + " | ".join(hdr_cols) + " |",
        "| :--- | " + " | ".join([":---:"] * len(lengths)) + " |",
    ]
    blocks = [
        ("**KL Divergence ($\\times 10^{-3}$ nats/tok, $\\downarrow$)**", "kl", lambda m, s: f"{m*1e3:.2f}±{s*1e3:.2f}"),
        ("**Top-1 Token Agreement (%, $\\uparrow$)**", "top1", lambda m, s: f"{m:.1f}±{s:.1f}"),
        ("**Perplexity Shift ($\\Delta$PPL, closer to 0)**", "dppl", lambda m, s: f"0.00±{s:.2f}" if abs(round(m, 2)) == 0.0 else f"{m:+.2f}±{s:.2f}"),
    ]
    for hdr, key, fmt in blocks:
        lines.append(f"| {hdr} | " + " | ".join([""] * len(lengths)) + " |")
        for g_idx, grp in enumerate((STAGE2_PRIMARY, STAGE2_DIAGNOSTICS)):
            if g_idx == 1:
                lines.append("| *Diagnostic controls* | " + " | ".join([""] * len(lengths)) + " |")
            for mk, mlbl, bold in grp:
                le = mlbl.replace("*", r"\*")
                lbl = f"**{le}**" if bold else le
                vals = [fmt(by_l[L]["methods"][mk][f"{key}_mean"], by_l[L]["methods"][mk][f"{key}_se"]) for L in lengths]
                lines.append(f"| {lbl} | " + " | ".join(vals) + " |")
    return "\n".join(lines)


def md_table_niah(s5: dict) -> str:
    lines = [
        "| Context | Task | Needles | BF16 Exact | FP8-TH | NVFP4 (4o6k) | MW-NVFP4 (4o6k)\\* | **IsoCast bal** | **IsoCast fast** |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    task_lbl = {"niah_s": "NIAH-S (1 needle)", "niah_mv": "NIAH-MV (4 needles)"}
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
        "| Config | BF16 (2200 / Boost µs) | NVFP4 (2200 / Boost µs) | IC bal (2200 / Boost µs) | Speedup (2200 MHz) | Speedup (Boost) |",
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
    lkeys = list(s4["part_c_baselines"].keys())
    lk_to_int = {lk: int(lk.replace("K", "")) * 1024 for lk in lkeys}
    by_lk = {lk: {r["name"]: r for r in s4["part_c_baselines"][lk]} for lk in lkeys}

    hdr = ["Method", "Storage (B/tok)"]
    for lk in lkeys:
        hdr.extend([f"{lk} Far Read (B/tok)", f"{lk} Mean / Max RL2"])
    lines = [
        "| " + " | ".join(hdr) + " |",
        "| :--- | :---: | " + " | ".join([":---:"] * (2 * len(lkeys))) + " |",
    ]
    for pk, plbl, bold in [
        ("ic_acc", r"IsoCast accurate ($\varepsilon=0.03$)", False),
        ("ic_bal", r"**IsoCast balanced ($\varepsilon=0.10$)**", True),
        ("ic_fast", r"IsoCast fast ($\varepsilon=0.20$)", False),
    ]:
        cells = [plbl, "**150.3**" if bold else "150.3"]
        for lk in lkeys:
            a = occ[(lk_to_int[lk], pk)]
            if bold:
                cells.extend([f"**{a['b_far_krn']:.1f}**", f"**{a['mean_rl2']:.4f} / {a['max_rl2']:.4f}**"])
            else:
                cells.extend([f"{a['b_far_krn']:.1f}", f"{a['mean_rl2']:.4f} / {a['max_rl2']:.4f}"])
        lines.append("| " + " | ".join(cells) + " |")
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
        a0 = by_lk[lkeys[0]][k]
        cells = [lbl, f"{a0['stor_b']:.1f}"]
        for lk in lkeys:
            a = by_lk[lk][k]
            cells.extend([f"{a['b_far_krn']:.1f}", f"{a['mean_rl2']:.4f} / {a['max_rl2']:.4f}"])
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def md_table_append_closure(s3: dict) -> str:
    ac = s3["append_closure"]
    n_layers = int(s3["num_model_layers"])
    lines = [
        f"| Batch | NVFP4 Write 4o6k (warm / cold µs) | NVFP4 Write 4o6kv (warm / cold µs) | IsoCast Fused Append (warm / cold µs) | IsoCast Amortized (warm / cold µs) | Layer-Stag. 1L Spike (ms) | {n_layers}L Batched Closure: 1-Req / All-$B$ (ms) |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for b_int, bk in ((1, "B1"), (8, "B8"), (16, "B16")):
        e = ac[bk]
        w_4k, c_4k = e["b12x_4o6k_warm_cold_us_1l"]
        w_4kv, c_4kv = e["b12x_4o6kv_warm_cold_us_1l"]
        w_ap, c_ap = e["ic_fused_append_warm_cold_us_1l"]
        w_am, c_am = e["ic_total_amort_fused_warm_cold_us_1l"]
        sp_1l = e["ic_sb_1layer_stagger_spike_warm_cold_ms"][1]
        sp_st = e["ic_sb_staggered_spike_warm_cold_ms"][1]
        sp_si = e["ic_sb_simultaneous_spike_warm_cold_ms"][1]
        batched_str = f"{sp_st:.2f} / {sp_si:.2f}"
        lines.append(
            f"| $B={b_int}$ | {w_4k:.2f} / {c_4k:.2f} | {w_4kv:.2f} / {c_4kv:.2f} | "
            f"{w_ap:.2f} / {c_ap:.2f} | {w_am:.2f} / {c_am:.2f} | {sp_1l:.2f} | {batched_str} |"
        )
    return "\n".join(lines)


def md_table_prefill_ttft(s1: dict) -> str:
    by_lm = {(int(r["L"]), r["method"]): r for r in s1["rows"]}
    lengths = sorted({int(r["L"]) for r in s1["rows"]})
    lines = [
        "| Context | Method | TTFT (ms) | KV Pack Overhead (ms) | TTFT vs. BF16 | Peak (GiB) | Steady KV + Workspace (GiB) |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for L in lengths:
        for m_idx, (m_key, m_lbl, bold) in enumerate(STAGE1_METHODS):
            r = by_lm[(L, m_key)]
            ctx = f"**{_len_lbl(L)}**" if m_idx == 0 else ""
            lbl = f"**{m_lbl}**" if bold else m_lbl
            lines.append(
                f"| {ctx} | {lbl} | {r['ttft_ms']:,.1f} | {r['pack_write_wall_ms']:.1f} | "
                f"{r['vs_bf16']:.3f}× | {r['peak_gib']:.2f} | {r['full_kv_ws_gib']:.3f} |"
            )
    return "\n".join(lines)


def md_table_multi_model_summary(models: list[tuple[str, int, dict[str, Any]]]) -> str:
    lines = [
        "| Model (Arch, $H_{kv}$, $G$, Max $L$) | Far Read (B/tok) | KL ($\\times 10^{-3}$): IC bal / FP8 / NVFP4 / MW-4k\\* | Top-1 (%) | NIAH Recall (IC / NVFP4) | Max Speedup vs. NVFP4 ($B=16$, bal / fast) | Ragged $B=8$ Speedup (bal / fast) | KV Comp. vs. BF16 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for label, max_L, d in models:
        occ = {(int(r["L"]), r["preset"]): r for r in d["s4"]["part_a_occupancy"]}
        b_far = occ[(max_L, "ic_bal")]["b_far_krn"]
        by_l2 = {int(r["L"]): r for r in d["s2"]["results"]}
        ms2 = by_l2[max_L]["methods"]
        kl_str = (
            f"**{ms2['ic_bal']['kl_mean']*1e3:.2f}** / {ms2['fp8_th']['kl_mean']*1e3:.2f} / "
            f"{ms2['nvfp4_4o6k']['kl_mean']*1e3:.2f} / {ms2['mw_nvfp4_4o6k']['kl_mean']*1e3:.2f}"
        )
        t1_str = f"{ms2['ic_bal']['top1_mean']:.1f}%"
        if d["s5"] is not None:
            ic_h = sum(int(r["methods"]["ic_bal"]["hits"]) for r in d["s5"]["summary"])
            nv_h = sum(int(r["methods"]["nvfp4_4o6k"]["hits"]) for r in d["s5"]["summary"])
            tot_n = sum(int(r["n_needles"]) for r in d["s5"]["summary"])
            niah_str = f"**{100.0*ic_h/tot_n:.1f}%** ({ic_h}/{tot_n}) / {100.0*nv_h/tot_n:.1f}% ({nv_h}/{tot_n})"
        else:
            niah_str = "—"

        r_b16 = next(
            r for r in d["s3"]["rows"]
            if r["config"].startswith("L=")
            and int(r["config"].split("K")[0].split("=")[1].strip()) * 1024 == max_L
            and int(r["config"].split("B=")[1].strip()) == 16
        )
        r_rag = next(r for r in d["s3"]["rows"] if r["config"].strip().startswith("Ragged"))
        sp16_b = r_b16["us"]["fp4_mean"] / r_b16["us"]["ic_bal"]
        sp16_f = r_b16["us"]["fp4_mean"] / r_b16["us"]["ic_fast"]
        spr_b = r_rag["us"]["fp4_mean"] / r_rag["us"]["ic_bal"]
        spr_f = r_rag["us"]["fp4_mean"] / r_rag["us"]["ic_fast"]

        by_lm = {(int(r["L"]), r["method"]): r for r in d["s1"]["rows"]}
        kv_comp = by_lm[(max_L, "bf16")]["full_kv_ws_gib"] / by_lm[(max_L, "isocast")]["full_kv_ws_gib"]

        lines.append(
            f"| {label} | **{b_far:.1f}** | {kl_str} | {t1_str} | {niah_str} | "
            f"**{sp16_b:.2f}×** / {sp16_f:.2f}× | **{spr_b:.2f}×** / {spr_f:.2f}× | **{kv_comp:.2f}×** |"
        )
    return "\n".join(lines)


def md_table_e2e_serving_tps(s6: dict) -> str:
    lines = [
        "| Config | BF16 (ms / tok/s) | FP8-TH (ms / tok/s) | NVFP4 (ms / tok/s) | IC acc (ms / tok/s) | **IC bal (ms / tok/s)** | IC fast (ms / tok/s) | Bal / NVFP4 | Bal / BF16 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    def _cell(d, bold=False):
        if d.get("oom"):
            return "OOM (1-GPU)"
        s = f"{d['ms_step']:.2f} / {d['tps']:,.1f}"
        return f"**{s}**" if bold else s
    for r in s6["rows"]:
        cfg_md = _parse_stage3_cfg(r["config"])
        sp4 = r.get("speedup_bal_vs_nvfp4")
        spb = r.get("speedup_bal_vs_bf16")
        sp4_s = "—" if sp4 is None else (f"**{sp4:.2f}×**" if round(sp4, 2) > 1.0 else f"{sp4:.2f}×")
        spb_s = "—" if spb is None else (f"**{spb:.2f}×**" if round(spb, 2) > 1.0 else f"{spb:.2f}×")
        lines.append(
            f"| {cfg_md} | {_cell(r['bf16'])} | {_cell(r['fp8_th'])} | {_cell(r['nvfp4_4o6k'])} | "
            f"{_cell(r['ic_acc'])} | {_cell(r['ic_bal'], True)} | {_cell(r['ic_fast'])} | {sp4_s} | {spb_s} |"
        )
    return "\n".join(lines)


def md_table_ruler_extended(s7: dict) -> str:
    lines = [
        "| Context | RULER Task | Items | BF16 Exact | FP8-TH | NVFP4 (4o6k) | MW-NVFP4 (4o6k)\\* | **IsoCast bal** | **IsoCast fast** |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    task_lbl = {
        "vt": "Var. Tracking (5-var, 4-hop)",
        "cwe": "Common Words (10 of 210)",
        "niah_mk": "Multi-Key NIAH (8 keys)",
    }
    tot_h = {m: 0 for m in ("bf16", "fp8_th", "nvfp4_4o6k", "mw_nvfp4_4o6k", "ic_bal", "ic_fast")}
    tot_n = 0
    tot_trials = 0
    for r in s7["summary"]:
        ms = r["methods"]
        tot_n += int(r["n_items"])
        tot_trials += int(r["n_trials"])
        for m in tot_h:
            tot_h[m] += int(ms[m]["hits"])
        def _c(m, bold=False):
            s = f"{ms[m]['recall_pct']:.1f}% ({ms[m]['hits']}/{ms[m]['total']})"
            return f"**{s}**" if bold else s
        lines.append(
            f"| {int(r['L'])//1024}K | {task_lbl.get(r['task'], r['task'])} | {r['n_items']} | "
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


def build_all_md_tables(
    primary: dict[str, Any],
    llama: dict[str, Any] | None = None,
    mistral: dict[str, Any] | None = None,
    llama_s6: dict[str, Any] | None = None,
    llama_s7: dict[str, Any] | None = None,
) -> dict[str, str]:
    tabs = {
        "live_accuracy": md_table_live_accuracy(primary["s2"]),
        "paged_decode": md_table_paged_decode(primary["s3"]),
        "single_layer_rl2": md_table_single_layer_rl2(primary["s3"]),
        "append_closure": md_table_append_closure(primary["s3"]),
        "prefill_ttft": md_table_prefill_ttft(primary["s1"]),
    }
    if primary["s4"] is not None:
        tabs["tier_occupancy"] = md_table_tier_occupancy(primary["s4"])
        tabs["per_layer_256k"] = md_table_per_layer(primary["s4"], "part_a_per_layer_256k_bal")
        tabs["component_ablation"] = md_table_component_ablation(primary["s4"])
        tabs["rotated_sparse_baselines"] = md_table_rotated_sparse_baselines(primary["s4"])
    if primary["s5"] is not None:
        tabs["niah_retrieval"] = md_table_niah(primary["s5"])
    if primary["s3_2200"] is not None and primary["s3_2800"] is not None:
        tabs["clock_sensitivity"] = md_table_clock_sensitivity(primary["s3_2200"], primary["s3_2800"])

    summary_models = [("Qwen3-30B-A3B (48L MoE, 4, 8, 256K)", 262144, primary)]
    if llama is not None:
        summary_models.append(("Llama-3.1-8B (32L Dense, 8, 4, 128K)", 131072, llama))
        tabs["llama_live_accuracy"] = md_table_live_accuracy(llama["s2"])
        tabs["llama_paged_decode"] = md_table_paged_decode(llama["s3"])
        tabs["llama_append_closure"] = md_table_append_closure(llama["s3"])
        tabs["llama_prefill_ttft"] = md_table_prefill_ttft(llama["s1"])
        if llama["s4"] is not None:
            tabs["llama_tier_occupancy"] = md_table_tier_occupancy(llama["s4"])
            tabs["llama_component_ablation"] = md_table_component_ablation(llama["s4"])
            tabs["llama_rotated_sparse_baselines"] = md_table_rotated_sparse_baselines(llama["s4"])
        if llama["s5"] is not None:
            tabs["llama_niah_retrieval"] = md_table_niah(llama["s5"])
    if mistral is not None:
        summary_models.append(("Mistral-7B-v0.3 (32L Dense, 8, 4, 32K)", 32768, mistral))
        tabs["mistral_live_accuracy"] = md_table_live_accuracy(mistral["s2"])
        tabs["mistral_paged_decode"] = md_table_paged_decode(mistral["s3"])
        tabs["mistral_append_closure"] = md_table_append_closure(mistral["s3"])
        tabs["mistral_prefill_ttft"] = md_table_prefill_ttft(mistral["s1"])
        if mistral["s4"] is not None:
            tabs["mistral_tier_occupancy"] = md_table_tier_occupancy(mistral["s4"])
            tabs["mistral_component_ablation"] = md_table_component_ablation(mistral["s4"])
            tabs["mistral_rotated_sparse_baselines"] = md_table_rotated_sparse_baselines(mistral["s4"])

    if llama_s6 is not None:
        tabs["llama_e2e_serving_tps"] = md_table_e2e_serving_tps(llama_s6)
    if llama_s7 is not None:
        tabs["llama_ruler_extended"] = md_table_ruler_extended(llama_s7)

    tabs["multi_model_summary"] = md_table_multi_model_summary(summary_models)
    return tabs


# ============================================================================
# Deterministic LaTeX Table Builders (exact data parity with Markdown tables)
# ============================================================================

def _tex_wrap(
    colspec: str,
    header: str,
    body_lines: list[str],
    fontsize: str = r"\footnotesize",
    tabcolsep: str = "3.5pt",
    super_header: str | None = None,
    super_cmidrule: str | None = None,
) -> str:
    hdr_block = []
    if super_header is not None:
        hdr_block.append(r"\rowcolor{cardbg}")
        hdr_block.append(super_header + r" \\")
        if super_cmidrule is not None:
            hdr_block.append(r"\arrayrulecolor{rulelight}" + super_cmidrule)
    hdr_block.append(r"\rowcolor{cardbg}")
    hdr_block.append(r"\rule{0pt}{10pt}" + header + r" \\[2pt]")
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
        *hdr_block,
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
    lengths = sorted({int(r["L"]) for r in s4["part_a_occupancy"]})
    header = (
        r"\textbf{Context} & \textbf{Preset ($\varepsilon$)} & \textbf{\isohead{Prune\\(\%)}} & \textbf{\isohead{Centroid\\(\%)}} & "
        r"\textbf{\isohead{Tier-1\\(\%)}} & \textbf{\isohead{Tier-2\\(\%)}} & \textbf{\isohead{Far Read\\(B/tok)}} & "
        r"\textbf{\isohead{Total Read\\(B/tok)}} & \textbf{\isohead{Mean\\RL2}} & \textbf{\isohead{Max\\RL2}}"
    )
    p_meta = [("ic_acc", "accurate (0.03)", False), ("ic_bal", "balanced (0.10)", True), ("ic_fast", "fast (0.20)", False)]
    rows = []
    for li, L in enumerate(lengths):
        if li > 0:
            rows.append(r"\arrayrulecolor{rulefaint}\midrule[0.35pt]")
        for i, (pk, plbl, bold) in enumerate(p_meta):
            r = occ[(L, pk)]
            ctx = rf"\textbf{{{_len_lbl(L)}}}" if i == 0 else ""
            pl = rf"\textbf{{{plbl}}}" if bold else plbl
            bf = rf"\textbf{{{r['b_far_krn']:.1f}}}" if bold else f"{r['b_far_krn']:.1f}"
            bt = rf"\textbf{{{r['b_tot_krn']:.1f}}}" if bold else f"{r['b_tot_krn']:.1f}"
            prefix = r"\rowcolor{rowwash}" if bold else ""
            rows.append(
                f"{prefix}{ctx} & {pl} & {r['p_prn']:.1f} & {r['p_mo']:.1f} & {r['p_t1']:.1f} & {r['p_t2']:.1f} & "
                f"{bf} & {bt} & {r['mean_rl2']:.4f} & {r['max_rl2']:.4f} \\\\"
            )
    return _tex_wrap("llYYYYYYYY", header, rows, fontsize=r"\footnotesize", tabcolsep="2.5pt")


def tex_table_per_layer(s4: dict, key: str = "part_a_per_layer_256k_bal") -> str:
    header = (
        r"\textbf{Layer} & \textbf{\isohead{Prune\\(\%)}} & \textbf{\isohead{Centroid\\(\%)}} & "
        r"\textbf{\isohead{Tier-1\\(\%)}} & \textbf{\isohead{Tier-2\\(\%)}} & "
        r"\textbf{\isohead{Far Read\\(B/tok)}} & \textbf{\isohead{Mean\\RL2}} & \textbf{\isohead{Max\\RL2}}"
    )
    rows = []
    for r in s4[key]:
        rows.append(
            f"L{int(r['layer']):02d} & {r['p_prn']:.1f} & {r['p_mo']:.1f} & {r['p_t1']:.1f} & {r['p_t2']:.1f} & "
            f"{r['b_far_krn']:.1f} & {r['mean_rl2']:.4f} & {r['max_rl2']:.4f} \\\\"
        )
    return _tex_wrap("YYYYYYYY", header, rows, fontsize=r"\footnotesize", tabcolsep="3.0pt")


def tex_table_component_ablation(s4: dict) -> str:
    lkeys = list(s4["part_b_ablations"].keys())
    hdr_parts = [r"\textbf{Variant ($\varepsilon = 0.10$, balanced)}"]
    for lk in lkeys:
        hdr_parts.extend([
            rf"\textbf{{\isohead{{{lk} Far\\B/tok}}}}",
            rf"\textbf{{\isohead{{{lk} Mean\\RL2}}}}",
            rf"\textbf{{\isohead{{{lk} Max\\RL2}}}}",
        ])
    header = " & ".join(hdr_parts)
    by_lk = {lk: {r["name"]: r for r in s4["part_b_ablations"][lk]} for lk in lkeys}
    pretty = {
        "Full IsoCast (bal)": r"\textbf{Full IsoCast (balanced)}",
        "w/o Dual-Gauge (lam=1)": r"w/o Online $Q/K$ Scaling ($\lambda = \mathbf{1}$)",
        "w/o Clustering (contig 32)": r"w/o Clustering (contiguous 32-tok)",
        "w/o Joint V (K-only lam_v=0)": r"w/o Joint $V$ Clustering ($\lambda_v = 0$)",
        "w/o Phase Weights (w_d=1)": r"w/o RoPE Phase Weights ($w_j = 1$)",
        "w/o Esscher (0.5*sig^2=0)": r"w/o Variance Correction ($\tfrac{1}{2}\sigma^2 = 0$)",
        "w/o W_O GQA Weights (om=1)": r"w/o $W_O$ GQA Weights ($\omega_g = 1$)",
        "w/o Monopole (3-tier)": r"w/o Centroid-Only Tier (Prune/T1/T2)",
        "w/o Prune (Mo/T1/T2)": r"w/o Prune Tier (Centroid/T1/T2)",
    }
    rows = []
    for r0 in s4["part_b_ablations"][lkeys[0]]:
        k = r0["name"]
        lbl = pretty.get(k, k)
        is_full = k == "Full IsoCast (bal)"
        cells = [lbl]
        for lk in lkeys:
            a = by_lk[lk][k]
            if is_full:
                cells.extend([
                    f"\\textbf{{{a['b_far_krn']:.1f}}}",
                    f"\\textbf{{{a['mean_rl2']:.4f}}}",
                    f"\\textbf{{{a['max_rl2']:.4f}}}",
                ])
            else:
                cells.extend([f"{a['b_far_krn']:.1f}", f"{a['mean_rl2']:.4f}", f"{a['max_rl2']:.4f}"])
        prefix = r"\rowcolor{rowwash}" if is_full else ""
        rows.append(prefix + " & ".join(cells) + r" \\")
        if is_full:
            rows.append(r"\arrayrulecolor{rulefaint}\midrule[0.35pt]")
    colspec = "l" + "Y" * (3 * len(lkeys))
    return _tex_wrap(colspec, header, rows, fontsize=r"\footnotesize", tabcolsep="3.0pt")


def tex_table_live_accuracy(s2: dict) -> str:
    by_l = {int(r["L"]): r for r in s2["results"]}
    lengths = sorted(by_l)
    ncols = 1 + len(lengths)
    hdr_cols = [rf"\textbf{{{_len_lbl(L)} ($n{{=}}{int(by_l[L]['n_docs'])}$)}}" for L in lengths]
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
        rows.append(rf"\rowcolor{{cardbg}}\multicolumn{{{ncols}}}{{l}}{{{hdr}}} \\")
        for g_idx, grp in enumerate((STAGE2_PRIMARY, STAGE2_DIAGNOSTICS)):
            if g_idx == 1:
                rows.append(r"\arrayrulecolor{rulefaint}\midrule[0.3pt]")
                rows.append(rf"\multicolumn{{{ncols}}}{{l}}{{\textit{{\textcolor{{muted}}{{Diagnostic controls}}}}}} \\")
            for mk, mlbl, bold in grp:
                le = mlbl.replace("*", "$^*$")
                lbl = rf"\textbf{{{le}}}" if bold else le
                vals = [fmt(by_l[L]["methods"][mk][f"{key}_mean"], by_l[L]["methods"][mk][f"{key}_se"]) for L in lengths]
                prefix = r"\rowcolor{rowwash}" if mk == "ic_bal" else ""
                rows.append(prefix + lbl + " & " + " & ".join(vals) + r" \\")
    colspec = "l" + "Y" * len(lengths)
    fsize = r"\scriptsize" if len(lengths) >= 5 else r"\footnotesize"
    return _tex_wrap(colspec, header, rows, fontsize=fsize, tabcolsep="2.5pt")


def tex_table_niah(s5: dict) -> str:
    header = (
        r"\textbf{Context} & \textbf{Task} & \textbf{Needles} & \textbf{\isohead{BF16\\Exact}} & \textbf{FP8-TH} & "
        r"\textbf{\isohead{NVFP4\\(4o6k)}} & \textbf{\isohead{MW-NVFP4\\(4o6k)$^*$}} & "
        r"\textbf{\isohead{IsoCast\\bal}} & \textbf{\isohead{IsoCast\\fast}}"
    )
    task_lbl = {"niah_s": "NIAH-S (1 needle)", "niah_mv": "NIAH-MV (4 needles)"}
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
    return _tex_wrap("clcYYYYYY", header, rows, fontsize=r"\scriptsize", tabcolsep="2.0pt")


def tex_table_paged_decode(s3: dict) -> str:
    n_layers = int(s3["num_model_layers"])
    super_header = (
        r"& & \multicolumn{7}{c}{\textbf{\rule{0pt}{9.5pt}Decode Latency ($\mu$s/layer)}} & & "
        rf"\multicolumn{{2}}{{c}}{{\textbf{{{n_layers}L Memory (GiB)}}}}"
    )
    super_cmidrule = r"\cmidrule(lr){3-9}\cmidrule(lr){11-12}"
    header = (
        r"\textbf{Config} & \textbf{Docs} & \textbf{BF16} & \textbf{FP8-TH} & \textbf{NVFP4} & \textbf{\isohead{IC\\$\varepsilon{=}0$}} & "
        r"\textbf{\isohead{IC\\acc}} & \textbf{\isohead{IC\\bal}} & \textbf{\isohead{IC\\fast}} & "
        r"\textbf{\isohead{Speedup\\vs.\ NVFP4}} & \textbf{NVFP4} & \textbf{IC}"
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
    return _tex_wrap(
        "lcYYYYYYYYcc",
        header,
        rows,
        fontsize=r"\scriptsize",
        tabcolsep="1.8pt",
        super_header=super_header,
        super_cmidrule=super_cmidrule,
    )


def tex_table_clock_sensitivity(s3_22: dict, s3_28: dict) -> str:
    r22 = {r["config"].strip(): r for r in s3_22["rows"]}
    r28 = {r["config"].strip(): r for r in s3_28["rows"]}
    header = (
        r"\textbf{Config} & \textbf{\isohead{BF16\\(2200 / Boost $\mu$s)}} & \textbf{\isohead{NVFP4\\(2200 / Boost $\mu$s)}} & "
        r"\textbf{\isohead{IC bal\\(2200 / Boost $\mu$s)}} & \textbf{\isohead{Speedup\\(2200 MHz)}} & \textbf{\isohead{Speedup\\(Boost)}}"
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
        r"\textbf{Context} & \textbf{FP8-TH} & \textbf{\isohead{NVFP4\\(4o6k)}} & \textbf{\isohead{MW-NVFP4\\(4o6k)$^*$}} & \textbf{\isohead{IC\\$\varepsilon{=}0$}} & "
        r"\textbf{\isohead{IC\\acc}} & \textbf{\isohead{IC\\bal}} & \textbf{\isohead{IC\\fast}}"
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
    lkeys = list(s4["part_c_baselines"].keys())
    lk_to_int = {lk: int(lk.replace("K", "")) * 1024 for lk in lkeys}
    by_lk = {lk: {r["name"]: r for r in s4["part_c_baselines"][lk]} for lk in lkeys}

    hdr_parts = [r"\textbf{Method}", r"\textbf{\isohead{Storage\\(B/tok)}}"]
    for lk in lkeys:
        hdr_parts.extend([
            rf"\textbf{{\isohead{{{lk} Far Read\\(B/tok)}}}}",
            rf"\textbf{{\isohead{{{lk} Mean /\\Max RL2}}}}",
        ])
    header = " & ".join(hdr_parts)
    rows = []
    for pk, plbl, bold in [
        ("ic_acc", r"IsoCast accurate ($\varepsilon{=}0.03$)", False),
        ("ic_bal", r"\textbf{IsoCast balanced ($\varepsilon{=}0.10$)}", True),
        ("ic_fast", r"IsoCast fast ($\varepsilon{=}0.20$)", False),
    ]:
        cells = [plbl, r"\textbf{150.3}" if bold else "150.3"]
        for lk in lkeys:
            a = occ[(lk_to_int[lk], pk)]
            if bold:
                cells.extend([
                    f"\\textbf{{{a['b_far_krn']:.1f}}}",
                    f"\\textbf{{{a['mean_rl2']:.4f} / {a['max_rl2']:.4f}}}",
                ])
            else:
                cells.extend([f"{a['b_far_krn']:.1f}", f"{a['mean_rl2']:.4f} / {a['max_rl2']:.4f}"])
        prefix = r"\rowcolor{rowwash}" if bold else ""
        rows.append(prefix + " & ".join(cells) + r" \\")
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
        a0 = by_lk[lkeys[0]][k]
        cells = [lbl, f"{a0['stor_b']:.1f}"]
        for lk in lkeys:
            a = by_lk[lk][k]
            cells.extend([f"{a['b_far_krn']:.1f}", f"{a['mean_rl2']:.4f} / {a['max_rl2']:.4f}"])
        rows.append(" & ".join(cells) + r" \\")
    colspec = "lY" + "YY" * len(lkeys)
    return _tex_wrap(colspec, header, rows, fontsize=r"\footnotesize", tabcolsep="2.8pt")


def tex_table_append_closure(s3: dict) -> str:
    ac = s3["append_closure"]
    n_layers = int(s3["num_model_layers"])
    header = (
        r"\textbf{Batch} & \textbf{\isohead{NVFP4 Write 4o6k\\(warm / cold $\mu$s)}} & "
        r"\textbf{\isohead{NVFP4 Write 4o6kv\\(warm / cold $\mu$s)}} & "
        r"\textbf{\isohead{IsoCast Fused\\Append (warm / cold $\mu$s)}} & "
        r"\textbf{\isohead{IsoCast Amortized\\(warm / cold $\mu$s)}} & "
        r"\textbf{\isohead{Layer-Staggered\\1L Spike (ms)}} & "
        rf"\textbf{{\isohead{{{n_layers}L Batched Closure:\\1-Req / All-$B$ (ms)}}}}"
    )
    rows = []
    for b_int, bk in ((1, "B1"), (8, "B8"), (16, "B16")):
        e = ac[bk]
        w_4k, c_4k = e["b12x_4o6k_warm_cold_us_1l"]
        w_4kv, c_4kv = e["b12x_4o6kv_warm_cold_us_1l"]
        w_ap, c_ap = e["ic_fused_append_warm_cold_us_1l"]
        w_am, c_am = e["ic_total_amort_fused_warm_cold_us_1l"]
        sp_1l = e["ic_sb_1layer_stagger_spike_warm_cold_ms"][1]
        sp_st = e["ic_sb_staggered_spike_warm_cold_ms"][1]
        sp_si = e["ic_sb_simultaneous_spike_warm_cold_ms"][1]
        batched_str = f"{sp_st:.2f} / {sp_si:.2f}"
        rows.append(
            f"$B{{=}}{b_int}$ & {w_4k:.2f} / {c_4k:.2f} & {w_4kv:.2f} / {c_4kv:.2f} & "
            f"{w_ap:.2f} / {c_ap:.2f} & {w_am:.2f} / {c_am:.2f} & {sp_1l:.2f} & {batched_str} \\\\"
        )
    return _tex_wrap("cYYYYYY", header, rows, fontsize=r"\scriptsize", tabcolsep="2.0pt")


def tex_table_prefill_ttft(s1: dict) -> str:
    by_lm = {(int(r["L"]), r["method"]): r for r in s1["rows"]}
    lengths = sorted({int(r["L"]) for r in s1["rows"]})
    header = (
        r"\textbf{Context} & \textbf{Method} & \textbf{\isohead{TTFT\\(ms)}} & \textbf{\isohead{KV Pack\\Overhead (ms)}} & "
        r"\textbf{\isohead{TTFT vs.\\BF16}} & \textbf{\isohead{Peak\\(GiB)}} & \textbf{\isohead{Steady KV +\\Workspace (GiB)}}"
    )
    rows = []
    for li, L in enumerate(lengths):
        if li > 0:
            rows.append(r"\arrayrulecolor{rulefaint}\midrule[0.35pt]")
        for m_idx, (m_key, m_lbl, bold) in enumerate(STAGE1_METHODS):
            r = by_lm[(L, m_key)]
            ctx = rf"\textbf{{{_len_lbl(L)}}}" if m_idx == 0 else ""
            lbl = rf"\textbf{{{m_lbl}}}" if bold else m_lbl
            prefix = r"\rowcolor{rowwash}" if bold else ""
            rows.append(
                f"{prefix}{ctx} & {lbl} & {r['ttft_ms']:,.1f} & {r['pack_write_wall_ms']:.1f} & "
                f"{r['vs_bf16']:.3f}$\\times$ & {r['peak_gib']:.2f} & {r['full_kv_ws_gib']:.3f} \\\\"
            )
    return _tex_wrap("clYYYYY", header, rows, fontsize=r"\footnotesize", tabcolsep="3.0pt")


def tex_table_multi_model_summary(models: list[tuple[str, int, dict[str, Any]]]) -> str:
    header = (
        r"\textbf{\isoheadl{Model\\(Arch, $H_{kv}$, $G$, Max $L$)}} & "
        r"\textbf{\isohead{Far Read\\(B/tok)}} & "
        r"\textbf{\isohead{KL ($\times 10^{-3}$):\\IC bal / FP8 /\\NVFP4 / MW-4k$^*$}} & "
        r"\textbf{\isohead{Top-1\\(\%)}} & "
        r"\textbf{\isohead{NIAH Recall\\(IC / NVFP4)}} & "
        r"\textbf{\isohead{Max-$L$ Speedup\\($B{=}16$, bal / fast)}} & "
        r"\textbf{\isohead{Ragged $B{=}8$\\(bal / fast)}} & "
        r"\textbf{\isohead{KV Comp.\\vs.\ BF16}}"
    )
    rows = []
    for idx, (label, max_L, d) in enumerate(models):
        occ = {(int(r["L"]), r["preset"]): r for r in d["s4"]["part_a_occupancy"]}
        b_far = occ[(max_L, "ic_bal")]["b_far_krn"]
        by_l2 = {int(r["L"]): r for r in d["s2"]["results"]}
        ms2 = by_l2[max_L]["methods"]
        kl_str = (
            f"\\textbf{{{ms2['ic_bal']['kl_mean']*1e3:.2f}}} / {ms2['fp8_th']['kl_mean']*1e3:.2f} / "
            f"{ms2['nvfp4_4o6k']['kl_mean']*1e3:.2f} / {ms2['mw_nvfp4_4o6k']['kl_mean']*1e3:.2f}"
        )
        t1_str = f"{ms2['ic_bal']['top1_mean']:.1f}\\%"
        if d["s5"] is not None:
            ic_h = sum(int(r["methods"]["ic_bal"]["hits"]) for r in d["s5"]["summary"])
            nv_h = sum(int(r["methods"]["nvfp4_4o6k"]["hits"]) for r in d["s5"]["summary"])
            tot_n = sum(int(r["n_needles"]) for r in d["s5"]["summary"])
            niah_str = f"\\textbf{{{100.0*ic_h/tot_n:.1f}\\%}} ({ic_h}/{tot_n}) /\\newline {100.0*nv_h/tot_n:.1f}\\% ({nv_h}/{tot_n})"
        else:
            niah_str = "---"

        r_b16 = next(
            r for r in d["s3"]["rows"]
            if r["config"].startswith("L=")
            and int(r["config"].split("K")[0].split("=")[1].strip()) * 1024 == max_L
            and int(r["config"].split("B=")[1].strip()) == 16
        )
        r_rag = next(r for r in d["s3"]["rows"] if r["config"].strip().startswith("Ragged"))
        sp16_b = r_b16["us"]["fp4_mean"] / r_b16["us"]["ic_bal"]
        sp16_f = r_b16["us"]["fp4_mean"] / r_b16["us"]["ic_fast"]
        spr_b = r_rag["us"]["fp4_mean"] / r_rag["us"]["ic_bal"]
        spr_f = r_rag["us"]["fp4_mean"] / r_rag["us"]["ic_fast"]

        by_lm = {(int(r["L"]), r["method"]): r for r in d["s1"]["rows"]}
        kv_comp = by_lm[(max_L, "bf16")]["full_kv_ws_gib"] / by_lm[(max_L, "isocast")]["full_kv_ws_gib"]

        model_name, model_meta = label.split(" (", 1)
        model_tex = rf"\textbf{{{model_name}}}\newline\textcolor{{muted}}{{({model_meta}}}"
        prefix = r"\rowcolor{rowwash}" if idx == 1 else ""
        rows.append(
            f"{prefix}{model_tex} & \\textbf{{{b_far:.1f}}} & {kl_str} & {t1_str} & {niah_str} & "
            f"\\textbf{{\\textcolor{{accentwarmdark}}{{{sp16_b:.2f}$\\times$}}}} / {sp16_f:.2f}$\\times$ & "
            f"\\textbf{{\\textcolor{{accentwarmdark}}{{{spr_b:.2f}$\\times$}}}} / {spr_f:.2f}$\\times$ & "
            f"\\textbf{{{kv_comp:.2f}$\\times$}} \\\\"
        )
    return _tex_wrap(r">{\hsize=0.86\hsize}Lc>{\hsize=1.34\hsize}Yc>{\hsize=0.80\hsize}Yccc", header, rows, fontsize=r"\scriptsize", tabcolsep="2.5pt")


def tex_table_e2e_serving_tps(s6: dict) -> str:
    super_header = (
        r"& \multicolumn{6}{c}{\textbf{\rule{0pt}{9.5pt}Full 32-Layer Step Latency / Throughput (ms / tok/s)}} & "
        r"\multicolumn{2}{c}{\textbf{E2E Speedup}}"
    )
    super_cmidrule = r"\cmidrule(lr){2-7}\cmidrule(lr){8-9}"
    header = (
        r"\textbf{Config} & \textbf{BF16} & \textbf{FP8-TH} & \textbf{NVFP4} & "
        r"\textbf{\isohead{IC\\acc}} & \textbf{\isohead{IC\\bal}} & \textbf{\isohead{IC\\fast}} & "
        r"\textbf{\isohead{Bal /\\NVFP4}} & \textbf{\isohead{Bal /\\BF16}}"
    )
    def _cell(d, bold=False):
        if d.get("oom"):
            return r"\textcolor{muted}{OOM}"
        s = f"{d['ms_step']:.2f} / {d['tps']:,.1f}"
        return rf"\textbf{{{s}}}" if bold else s
    rows = []
    for idx, r in enumerate(s6["rows"]):
        cfg_tex = _tex_stage3_cfg(r["config"])
        is_ragged = r["config"].strip().startswith("Ragged")
        if is_ragged:
            rows.append(r"\arrayrulecolor{rulelight}\midrule[0.5pt]")
        elif idx > 0 and idx % 3 == 0:
            rows.append(r"\arrayrulecolor{rulefaint}\midrule[0.35pt]")
        sp4 = r.get("speedup_bal_vs_nvfp4")
        spb = r.get("speedup_bal_vs_bf16")
        sp4_s = "---" if sp4 is None else (rf"\textbf{{\textcolor{{accentwarmdark}}{{{sp4:.2f}$\times$}}}}" if round(sp4, 2) > 1.0 else rf"{sp4:.2f}$\times$")
        spb_s = "---" if spb is None else (rf"\textbf{{{spb:.2f}$\times$}}" if round(spb, 2) > 1.0 else rf"{spb:.2f}$\times$")
        prefix = r"\rowcolor{rowwash}" if is_ragged else ""
        rows.append(
            f"{prefix}{cfg_tex} & {_cell(r['bf16'])} & {_cell(r['fp8_th'])} & {_cell(r['nvfp4_4o6k'])} & "
            f"{_cell(r['ic_acc'])} & {_cell(r['ic_bal'], True)} & {_cell(r['ic_fast'])} & {sp4_s} & {spb_s} \\\\"
        )
    return _tex_wrap(
        "lYYYYYYcc",
        header,
        rows,
        fontsize=r"\scriptsize",
        tabcolsep="1.6pt",
        super_header=super_header,
        super_cmidrule=super_cmidrule,
    )


def tex_table_ruler_extended(s7: dict) -> str:
    header = (
        r"\textbf{Context} & \textbf{RULER Task} & \textbf{Items} & \textbf{\isohead{BF16\\Exact}} & \textbf{FP8-TH} & "
        r"\textbf{\isohead{NVFP4\\(4o6k)}} & \textbf{\isohead{MW-NVFP4\\(4o6k)$^*$}} & "
        r"\textbf{\isohead{IsoCast\\bal}} & \textbf{\isohead{IsoCast\\fast}}"
    )
    task_lbl = {
        "vt": "Var. Tracking (5-var, 4-hop)",
        "cwe": "Common Words (10 of 210)",
        "niah_mk": "Multi-Key NIAH (8 keys)",
    }
    tot_h = {m: 0 for m in ("bf16", "fp8_th", "nvfp4_4o6k", "mw_nvfp4_4o6k", "ic_bal", "ic_fast")}
    tot_n = 0
    tot_trials = 0
    rows = []
    for idx, r in enumerate(s7["summary"]):
        if idx > 0 and int(r["L"]) != int(s7["summary"][idx - 1]["L"]):
            rows.append(r"\arrayrulecolor{rulefaint}\midrule[0.35pt]")
        ms = r["methods"]
        tot_n += int(r["n_items"])
        tot_trials += int(r["n_trials"])
        for m in tot_h:
            tot_h[m] += int(ms[m]["hits"])
        def _c(m, bold=False):
            s = f"{ms[m]['recall_pct']:.1f}\\% ({ms[m]['hits']}/{ms[m]['total']})"
            return rf"\textbf{{{s}}}" if bold else s
        rows.append(
            f"{int(r['L'])//1024}K & {task_lbl.get(r['task'], r['task'])} & {r['n_items']} & "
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
    return _tex_wrap("clcYYYYYY", header, rows, fontsize=r"\scriptsize", tabcolsep="1.8pt")


def build_all_tex_tables(
    primary: dict[str, Any],
    llama: dict[str, Any] | None = None,
    mistral: dict[str, Any] | None = None,
    llama_s6: dict[str, Any] | None = None,
    llama_s7: dict[str, Any] | None = None,
    results_dir: Path = DEFAULT_RESULTS_DIR,
) -> dict[str, str]:
    tabs = {
        "live_accuracy": tex_table_live_accuracy(primary["s2"]),
        "paged_decode": tex_table_paged_decode(primary["s3"]),
        "single_layer_rl2": tex_table_single_layer_rl2(primary["s3"]),
        "append_closure": tex_table_append_closure(primary["s3"]),
        "prefill_ttft": tex_table_prefill_ttft(primary["s1"]),
    }
    if primary["s4"] is not None:
        tabs["tier_occupancy"] = tex_table_tier_occupancy(primary["s4"])
        tabs["per_layer_256k"] = tex_table_per_layer(primary["s4"], "part_a_per_layer_256k_bal")
        tabs["component_ablation"] = tex_table_component_ablation(primary["s4"])
        tabs["rotated_sparse_baselines"] = tex_table_rotated_sparse_baselines(primary["s4"])
    if primary["s5"] is not None:
        tabs["niah_retrieval"] = tex_table_niah(primary["s5"])
    if primary["s3_2200"] is not None and primary["s3_2800"] is not None:
        tabs["clock_sensitivity"] = tex_table_clock_sensitivity(primary["s3_2200"], primary["s3_2800"])

    summary_models = [("Qwen3-30B-A3B (48L MoE, 4, 8, 256K)", 262144, primary)]
    if llama is not None:
        summary_models.append(("Llama-3.1-8B (32L Dense, 8, 4, 128K)", 131072, llama))
        tabs["llama_live_accuracy"] = tex_table_live_accuracy(llama["s2"])
        tabs["llama_paged_decode"] = tex_table_paged_decode(llama["s3"])
        tabs["llama_append_closure"] = tex_table_append_closure(llama["s3"])
        tabs["llama_prefill_ttft"] = tex_table_prefill_ttft(llama["s1"])
        if llama["s4"] is not None:
            tabs["llama_tier_occupancy"] = tex_table_tier_occupancy(llama["s4"])
            tabs["llama_component_ablation"] = tex_table_component_ablation(llama["s4"])
            tabs["llama_rotated_sparse_baselines"] = tex_table_rotated_sparse_baselines(llama["s4"])
        if llama["s5"] is not None:
            tabs["llama_niah_retrieval"] = tex_table_niah(llama["s5"])
    if mistral is not None:
        summary_models.append(("Mistral-7B-v0.3 (32L Dense, 8, 4, 32K)", 32768, mistral))
        tabs["mistral_live_accuracy"] = tex_table_live_accuracy(mistral["s2"])
        tabs["mistral_paged_decode"] = tex_table_paged_decode(mistral["s3"])
        tabs["mistral_append_closure"] = tex_table_append_closure(mistral["s3"])
        tabs["mistral_prefill_ttft"] = tex_table_prefill_ttft(mistral["s1"])
        if mistral["s4"] is not None:
            tabs["mistral_tier_occupancy"] = tex_table_tier_occupancy(mistral["s4"])
            tabs["mistral_component_ablation"] = tex_table_component_ablation(mistral["s4"])
            tabs["mistral_rotated_sparse_baselines"] = tex_table_rotated_sparse_baselines(mistral["s4"])

    if llama_s6 is not None:
        tabs["llama_e2e_serving_tps"] = tex_table_e2e_serving_tps(llama_s6)
    if llama_s7 is not None:
        tabs["llama_ruler_extended"] = tex_table_ruler_extended(llama_s7)

    lt_models = load_lost_token_isocast(results_dir)
    if lt_models:
        tabs["lost_mass_summary"] = tex_table_lost_mass_summary(lt_models)
        tabs["lost_mass_per_slice"] = tex_table_lost_mass_per_slice(lt_models)
        tabs["lost_mass_worst_layers"] = tex_table_lost_mass_worst_layers(lt_models)

    tabs["multi_model_summary"] = tex_table_multi_model_summary(summary_models)
    return tabs


def load_lost_token_isocast(results_dir: Path) -> list[dict]:
    """Load completed Track-2 IsoCast 5-suite lost-token Parquet datasets (auto-filtering any corrupted BF16 invariant rows)."""
    lt_root = results_dir / "lost_token_study" / "isocast"
    if not lt_root.exists():
        return []
    try:
        import pyarrow.parquet as pq
        import numpy as np
    except ImportError:
        return []

    model_specs = [
        ("qwen3_30b_a3b", "Qwen3-30B-A3B"),
        ("llama31_8b", "Llama-3.1-8B-Instruct"),
        ("mistral_7b", "Mistral-7B-Instruct-v0.3"),
    ]
    out = []
    for slug, display in model_specs:
        d = lt_root / slug
        sum_p = d / "isocast_summary.json"
        tr_p = d / "isocast_trials.parquet"
        pl_p = d / "isocast_per_layer.parquet"
        if not (sum_p.exists() and tr_p.exists() and pl_p.exists()):
            continue
        summary = json.loads(sum_p.read_text())
        if summary.get("smoke", False):
            continue
        tr = pq.read_table(tr_p).to_pylist()
        pl = pq.read_table(pl_p).to_pylist()
        bad_ex = {
            r["example_id"]
            for r in pl
            if r["method"] == "bf16"
            and ((r.get("pct_prn") or 0.0) > 0.0 or (r.get("mass_pruned_global_max_g") or 0.0) > 0.0)
        }
        tr_clean = [r for r in tr if r["example_id"] not in bad_ex]
        pl_clean = [r for r in pl if r["example_id"] not in bad_ex]
        n_trials = len({r["example_id"] for r in tr_clean})
        n_layers = len({r["layer"] for r in pl_clean})
        lens = sorted({int(r["L"]) for r in tr_clean})
        ctx_range = f"{lens[0]//1024}K--{lens[-1]//1024}K" if len(lens) > 1 else f"{lens[0]//1024}K"
        out.append({
            "slug": slug,
            "display": display,
            "ctx_range": ctx_range,
            "n_trials": n_trials,
            "n_excluded": len(bad_ex),
            "n_layers": n_layers,
            "trials": tr_clean,
            "per_layer": pl_clean,
        })
    return out


_LT_METHOD_ORDER = [
    ("bf16", "BF16 Exact"),
    ("fp8_th", "FP8-TH"),
    ("nvfp4_4o6k", "NVFP4 (4o6k)"),
    ("mw_nvfp4_4o6k", r"MW-NVFP4 (4o6k)$^*$"),
    ("mw_nvfp4_4o6k_h64", r"MW-NVFP4 (4o6k)$^*$ + $H_{64}$"),
    ("ic_dense", r"IsoCast ($\varepsilon{=}0$, dense)"),
    ("ic_acc", r"\textbf{IsoCast accurate (0.03)}"),
    ("ic_bal", r"\textbf{IsoCast balanced (0.10)}"),
    ("ic_fast", r"\textbf{IsoCast fast (0.20)}"),
    ("ic_maxe_bal", r"IsoCast-MaxE balanced (0.10)"),
    ("quest_gqa_12", r"Quest-GQA (top 12\%)"),
    ("quest_gqa_25", r"Quest-GQA (top 25\%)"),
    ("multipole_gqa_10", r"Multipole-GQA (top 10\%)"),
    ("multipole_gqa_25", r"Multipole-GQA (top 25\%)"),
    ("snapkv_30", r"SnapKV (30\% retain)"),
    ("h2o_30", r"H2O (30\% retain)"),
]


def tex_table_lost_mass_summary(lt_models: list[dict]) -> str:
    import numpy as np
    from collections import defaultdict

    header = (
        r"\textbf{Method} & \textbf{\isohead{Far Read\\(B/tok)}} & "
        r"\textbf{\isohead{Live KL\\($\times 10^{-3}$, $\downarrow$)}} & "
        r"\textbf{\isohead{Top-1\\(\%, $\uparrow$)}} & "
        r"\textbf{\isohead{Pruned Softmax Mass\\Mean / p95 / p99 (\%, $\downarrow$)}} & "
        r"\textbf{\isohead{HH@64\\Pruned}} & "
        r"\textbf{\isohead{Layer-Mean RL2\\Mean / p99}}"
    )
    rows: list[str] = []
    for mi, md in enumerate(lt_models):
        if mi > 0:
            rows.append(r"\arrayrulecolor{rulelight}\midrule[0.55pt]")
        tot_trials = md["n_trials"] + md["n_excluded"]
        excl_note = f"; {md['n_trials']}/{tot_trials} clean trials" if md["n_excluded"] > 0 else f"; {md['n_trials']} trials"
        rows.append(
            rf"\rowcolor{{cardbg}}\multicolumn{{7}}{{l}}{{\textbf{{\textcolor{{ink}}{{{md['display']} "
            rf"({md['ctx_range']}, 5 adversarial suites, all {md['n_layers']} layers{excl_note})}}}}}} \\"
        )
        tr_m = defaultdict(list)
        pl_m = defaultdict(list)
        for r in md["trials"]:
            tr_m[r["method"]].append(r)
        for r in md["per_layer"]:
            pl_m[r["method"]].append(r)

        for mk, lbl in _LT_METHOD_ORDER:
            if mk not in tr_m:
                continue
            if mk in ("ic_dense", "quest_gqa_12"):
                rows.append(r"\arrayrulecolor{rulefaint}\midrule[0.3pt]")
            trows = tr_m[mk]
            prows = pl_m[mk]
            btok = float(np.nanmean([r["effective_far_b_tok"] for r in prows]))
            kl = float(np.nanmean([r["kl_vs_bf16"] for r in trows])) * 1e3
            top1 = float(np.nanmean([r["top1_agree"] for r in trows])) * 100.0
            mp_mean = float(np.nanmean([r["mass_pruned_global_mean"] for r in prows])) * 100.0
            mp_maxg = np.array([r["mass_pruned_global_max_g"] for r in prows], dtype=float)
            mp_p95 = float(np.nanpercentile(mp_maxg, 95)) * 100.0
            mp_p99 = float(np.nanpercentile(mp_maxg, 99)) * 100.0
            hh = float(np.nanmean([r["heavy_hitter_pruned_at_64"] for r in prows]))
            rl2_arr = np.array([r["head_rl2_mean"] for r in prows], dtype=float)
            rl2_m = float(np.nanmean(rl2_arr))
            rl2_p99 = float(np.nanpercentile(rl2_arr, 99))

            is_no_prune = mk in ("bf16", "fp8_th", "nvfp4_4o6k", "mw_nvfp4_4o6k", "mw_nvfp4_4o6k_h64", "ic_dense", "multipole_gqa_10", "multipole_gqa_25")
            prn_s = "0.00 / 0.00 / 0.00" if is_no_prune else f"{mp_mean:.2f} / {mp_p95:.2f} / {mp_p99:.2f}"
            hh_s = "0.00" if is_no_prune else f"{hh:.2f}"
            kl_s = "0.00" if mk == "bf16" else (f"{kl:,.1f}" if kl >= 100.0 else f"{kl:.2f}")
            rl2_s = "0.000 / 0.000" if mk == "bf16" else f"{rl2_m:.3f} / {rl2_p99:.3f}"
            if mk == "ic_bal":
                rows.append(
                    rf"\rowcolor{{rowwash}}{lbl} & \textbf{{{btok:.1f}}} & \textbf{{{kl_s}}} & "
                    rf"\textbf{{{top1:.1f}}} & \textbf{{{prn_s}}} & \textbf{{{hh_s}}} & \textbf{{{rl2_s}}} \\"
                )
            else:
                rows.append(f"{lbl} & {btok:.1f} & {kl_s} & {top1:.1f} & {prn_s} & {hh_s} & {rl2_s} \\\\")
    fsize = r"\fontsize{6.4}{7.4}\selectfont" if len(lt_models) >= 3 else r"\scriptsize"
    tex = _tex_wrap("Lcccccc", header, rows, fontsize=fsize, tabcolsep="2.0pt")
    if len(lt_models) >= 3:
        tex = tex.replace(r"\setlength{\extrarowheight}{2pt}", r"\setlength{\extrarowheight}{0.6pt}").replace(
            r"\renewcommand{\arraystretch}{1.16}", r"\renewcommand{\arraystretch}{1.02}"
        )
    return tex


def tex_table_lost_mass_per_slice(lt_models: list[dict]) -> str:
    import numpy as np
    from collections import defaultdict

    slices = [
        ("S1_MRCR_Crowding", r"\isohead{S1: MRCR\\8-Needle}"),
        ("S2_UUID_Overflow", r"\isohead{S2: UUID\\Overflow}"),
        ("S3_GraphWalks_TwoTurn", r"\isohead{S3: Graph\\Two-Turn}"),
        ("S4_NoLiMa_KinkBand", r"\isohead{S4: NoLiMa\\Semantic}"),
        ("S5_Chimera_Shift", r"\isohead{S5: Chimera\\Domain Shift}"),
    ]
    header = r"\textbf{Method} & " + " & ".join(rf"\textbf{{{lbl}}}" for _, lbl in slices) + r" & \textbf{\isohead{5-Suite\\Mean KL}}"
    show_methods = [
        ("fp8_th", "FP8-TH"),
        ("nvfp4_4o6k", "NVFP4 (4o6k)"),
        ("mw_nvfp4_4o6k", r"MW-NVFP4 (4o6k)$^*$"),
        ("mw_nvfp4_4o6k_h64", r"MW-NVFP4$^*$ + $H_{64}$"),
        ("ic_acc", r"\textbf{IsoCast accurate}"),
        ("ic_bal", r"\textbf{IsoCast balanced}"),
        ("ic_fast", r"\textbf{IsoCast fast}"),
        ("ic_maxe_bal", r"IsoCast-MaxE balanced"),
        ("quest_gqa_12", r"Quest-GQA (12\%)"),
        ("multipole_gqa_10", r"Multipole-GQA (10\%)"),
        ("snapkv_30", r"SnapKV (30\% retain)"),
        ("h2o_30", r"H2O (30\% retain)"),
    ]
    rows: list[str] = []
    for mi, md in enumerate(lt_models):
        if mi > 0:
            rows.append(r"\arrayrulecolor{rulelight}\midrule[0.55pt]")
        rows.append(
            rf"\rowcolor{{cardbg}}\multicolumn{{7}}{{l}}{{\textbf{{\textcolor{{ink}}{{{md['display']} "
            rf"({md['ctx_range']}, Live Multi-Layer KL $\times 10^{{-3}}$ nats/tok, $\downarrow$)}}}}}} \\"
        )
        by_ms = defaultdict(list)
        by_m = defaultdict(list)
        for r in md["trials"]:
            by_ms[(r["method"], r["slice_name"])].append(r["kl_vs_bf16"])
            by_m[r["method"]].append(r["kl_vs_bf16"])
        for mk, lbl in show_methods:
            if mk not in by_m:
                continue
            if mk in ("ic_acc", "quest_gqa_12"):
                rows.append(r"\arrayrulecolor{rulefaint}\midrule[0.3pt]")
            vals = []
            for sk, _ in slices:
                v = float(np.nanmean(by_ms[(mk, sk)])) * 1e3
                vals.append(f"{v:,.1f}" if v >= 100.0 else f"{v:.2f}")
            mval = float(np.nanmean(by_m[mk])) * 1e3
            ms = f"{mval:,.1f}" if mval >= 100.0 else f"{mval:.2f}"
            if mk == "ic_bal":
                rows.append(rf"\rowcolor{{rowwash}}{lbl} & " + " & ".join(rf"\textbf{{{x}}}" for x in vals) + rf" & \textbf{{{ms}}} \\")
            else:
                rows.append(f"{lbl} & " + " & ".join(vals) + f" & {ms} \\\\")
    fsize = r"\fontsize{6.6}{7.6}\selectfont" if len(lt_models) >= 3 else r"\scriptsize"
    tex = _tex_wrap("Lcccccc", header, rows, fontsize=fsize, tabcolsep="2.0pt")
    if len(lt_models) >= 3:
        tex = tex.replace(r"\setlength{\extrarowheight}{2pt}", r"\setlength{\extrarowheight}{0.8pt}").replace(
            r"\renewcommand{\arraystretch}{1.16}", r"\renewcommand{\arraystretch}{1.05}"
        )
    return tex


def tex_table_lost_mass_worst_layers(lt_models: list[dict]) -> str:
    import numpy as np
    from collections import defaultdict

    header = (
        r"\textbf{Method} & \textbf{\isohead{Layer 0 (Diffuse)\\Mean / p99 (\%)}} & "
        r"\textbf{\isohead{Median Layer\\Mean / p99 (\%)}} & "
        r"\textbf{\isohead{Worst Layer\\(Idx): Mean / p95 / p99 / Max (\%)}} & "
        r"\textbf{\isohead{2nd Worst Layer\\(Idx): p99 (\%)}} & "
        r"\textbf{\isohead{Worst-Layer\\Mean-RL2 (p99)}}"
    )
    show_m = [
        ("ic_acc", r"\textbf{IsoCast accurate (0.03)}"),
        ("ic_bal", r"\textbf{IsoCast balanced (0.10)}"),
        ("ic_fast", r"\textbf{IsoCast fast (0.20)}"),
        ("ic_maxe_bal", r"IsoCast-MaxE balanced"),
        ("quest_gqa_12", r"Quest-GQA (top 12\%)"),
        ("quest_gqa_25", r"Quest-GQA (top 25\%)"),
        ("snapkv_30", r"SnapKV (30\% retain)"),
        ("h2o_30", r"H2O (30\% retain)"),
    ]
    rows: list[str] = []
    for mi, md in enumerate(lt_models):
        if mi > 0:
            rows.append(r"\arrayrulecolor{rulelight}\midrule[0.55pt]")
        rows.append(
            rf"\rowcolor{{cardbg}}\multicolumn{{6}}{{l}}{{\textbf{{\textcolor{{ink}}{{{md['display']} "
            rf"({md['ctx_range']}, Per-Layer Pruned Softmax Mass: All-Head Mean / Worst-Head p95, p99, Max; All {md['n_layers']} Layers)}}}}}} \\"
        )
        by_ml = defaultdict(list)
        for r in md["per_layer"]:
            by_ml[(r["method"], r["layer"])].append(r)
        for mk, lbl in show_m:
            l_stats = []
            for l in range(md["n_layers"]):
                lrows = by_ml[(mk, l)]
                if not lrows:
                    continue
                mpg = float(np.nanmean([r["mass_pruned_global_mean"] for r in lrows])) * 100.0
                mgx = np.array([r["mass_pruned_global_max_g"] for r in lrows], dtype=float)
                mp95 = float(np.nanpercentile(mgx, 95)) * 100.0
                mp99 = float(np.nanpercentile(mgx, 99)) * 100.0
                mpmx = float(np.nanmax(mgx)) * 100.0
                rl2_p99 = float(np.nanpercentile([r["head_rl2_mean"] for r in lrows], 99))
                l_stats.append((l, mpg, mp95, mp99, mpmx, rl2_p99))
            if not l_stats:
                continue
            if mk == "quest_gqa_12":
                rows.append(r"\arrayrulecolor{rulefaint}\midrule[0.3pt]")
            l0 = [x for x in l_stats if x[0] == 0][0]
            by_p99 = sorted(l_stats, key=lambda x: x[3])
            med = by_p99[len(by_p99) // 2]
            w1 = by_p99[-1]
            w2 = by_p99[-2]
            max_rl2_p99 = max(x[5] for x in l_stats)
            row_body = (
                f"{l0[1]:.2f} / {l0[3]:.2f} & {med[1]:.2f} / {med[3]:.2f} & "
                f"L{w1[0]:02d}: {w1[1]:.2f} / {w1[2]:.2f} / {w1[3]:.2f} / {w1[4]:.2f} & "
                f"L{w2[0]:02d}: {w2[3]:.2f} & {max_rl2_p99:.3f}"
            )
            if mk == "ic_bal":
                rows.append(rf"\rowcolor{{rowwash}}{lbl} & \textbf{{{l0[1]:.2f} / {l0[3]:.2f}}} & \textbf{{{med[1]:.2f} / {med[3]:.2f}}} & \textbf{{L{w1[0]:02d}: {w1[1]:.2f} / {w1[2]:.2f} / {w1[3]:.2f} / {w1[4]:.2f}}} & \textbf{{L{w2[0]:02d}: {w2[3]:.2f}}} & \textbf{{{max_rl2_p99:.3f}}} \\")
            else:
                rows.append(f"{lbl} & {row_body} \\\\")
    return _tex_wrap("Lccccc", header, rows, fontsize=r"\scriptsize", tabcolsep="1.8pt")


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
    ap.add_argument("--allow-clock-fallback", action="store_true", help="Permit falling back to unlocked-boost *_2800mhz.json if 2200 MHz Stage 1/3 JSON is absent.")
    ap.add_argument("--out-tex-dir", type=Path, default=None, help="Write standalone LaTeX table files (table_<id>.tex) into this directory.")
    ap.add_argument("--inject-md", type=Path, default=None, help="Inject auto-generated tables into a Markdown file in place.")
    ap.add_argument("--out-md", type=Path, default=None, help="Optional standalone Markdown preview of all generated tables.")
    args = ap.parse_args()

    primary = load_model_jsons(
        args.results_dir,
        args.model_slug,
        primary_clock=args.primary_clock,
        allow_clock_fallback=args.allow_clock_fallback,
    )
    llama = None
    if (args.results_dir / f"{LLAMA_SLUG}_stage3_showdown_2200mhz.json").exists():
        llama = load_model_jsons(args.results_dir, LLAMA_SLUG, primary_clock="2200")
    mistral = None
    if (args.results_dir / f"{MISTRAL_SLUG}_stage3_showdown_2200mhz.json").exists():
        mistral = load_model_jsons(args.results_dir, MISTRAL_SLUG, primary_clock="2200")
    p6_llama = args.results_dir / f"{LLAMA_SLUG}_stage6_e2e_tps_2200mhz.json"
    p7_llama = args.results_dir / f"{LLAMA_SLUG}_stage7_ruler.json"
    llama_s6 = json.loads(p6_llama.read_text()) if p6_llama.exists() else None
    llama_s7 = json.loads(p7_llama.read_text()) if p7_llama.exists() else None

    tables = build_all_md_tables(primary, llama=llama, mistral=mistral, llama_s6=llama_s6, llama_s7=llama_s7)
    print(
        f"Loaded raw JSONs (Primary Stage 1={primary['s1_clk']}, Stage 3={primary['s3_clk']}; "
        f"Llama={llama is not None}, Mistral={mistral is not None}, E2E={llama_s6 is not None}, RULER={llama_s7 is not None}); "
        f"built {len(tables)} deterministic tables: {list(tables.keys())}"
    )

    out_tex_dir = args.out_tex_dir
    if out_tex_dir is None and args.inject_md is None and args.out_md is None:
        out_tex_dir = REPO_ROOT / "paper" / "tables"

    if out_tex_dir is not None:
        tex_tables = build_all_tex_tables(
            primary,
            llama=llama,
            mistral=mistral,
            llama_s6=llama_s6,
            llama_s7=llama_s7,
            results_dir=args.results_dir,
        )
        written = write_tex_tables(out_tex_dir, tex_tables)
        print(f"Wrote {len(written)} LaTeX tables to {out_tex_dir}")

    if args.inject_md is not None:
        replaced = inject_tables_into_markdown(args.inject_md, tables)
        print(f"Injected {len(replaced)} tables into {args.inject_md}: {replaced}")

    if args.out_md is not None:
        parts = [f"# Auto-Generated Tables (Stage 1: {primary['s1_clk']}, Stage 3: {primary['s3_clk']})\n"]
        for k, v in tables.items():
            parts.append(f"## {k}\n\n{v}\n")
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text("\n".join(parts), encoding="utf-8")
        print(f"Wrote preview to {args.out_md}")


if __name__ == "__main__":
    main()
