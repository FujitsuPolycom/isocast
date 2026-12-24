"""
Phase 4: Publication-Quality Paper-Targeted Figures (PDF + PNG) & Executive Report Generator
(`results/lost_token_study/LOST_TOKEN_REPORT.md`).

Audit-Hardened Statistical Aggregation (Fixes 6 & 11):
  - ZERO pseudoreplicated CIs: every per-layer metric is first collapsed to ONE scalar per
    independent trial `(model_slug, slice_name, L, trial_idx, method, turn)` (mean across layers)
    before computing Student-t 95% confidence intervals across independent trials.
  - Emits BOTH overall slice summaries AND per-length stratified tables (`32K/64K/128K/256K` or
    `8K/16K/32K`) so context-length scaling is never obscured.
  - Matches Dense O(L) Oracle comparisons strictly on the length-stratified `(slice, L, trial)`
    subset where the dense oracle actually ran!

Generates 4 multi-panel figures matching the IsoIndex & IsoCast paper styles:
  1. fig1_per_layer_lost_mass_profiles.{pdf,png}
  2. fig2_relu_needle_cancellation_showdown.{pdf,png}
  3. fig3_zero_eviction_turn2_and_maxe_ablation.{pdf,png}
  4. fig4_rank_stratified_recall_and_chimera_trace.{pdf,png}
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_lost_token")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq

SCRIPT_DIR = Path(__file__).resolve().parent
WORKTREE_ROOT = SCRIPT_DIR.parent.parent
for p in (str(WORKTREE_ROOT), str(SCRIPT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from lost_token_common import SLICES, default_results_dir, default_suite_dir

# Exact two-sided Student-t 95% critical values t_{0.975, df} (zero scipy dependency)
_T_CRIT_95 = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306,
    9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131,
    16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086, 24: 2.064, 30: 2.042,
    40: 2.021, 60: 2.000, 120: 1.980,
}

SLICE_SHORT = {
    "S1_MRCR_Crowding": "S1: MRCR-8N",
    "S2_UUID_Overflow": "S2: UUID-Ovfl",
    "S3_GraphWalks_TwoTurn": "S3: Graph-2T",
    "S4_NoLiMa_KinkBand": "S4: NoLiMa",
    "S5_Chimera_Shift": "S5: Chimera",
}

SLICE_COLORS = {
    "S1_MRCR_Crowding": "#1f77b4",
    "S2_UUID_Overflow": "#d62728",
    "S3_GraphWalks_TwoTurn": "#2ca02c",
    "S4_NoLiMa_KinkBand": "#9467bd",
    "S5_Chimera_Shift": "#ff7f0e",
}

METHOD_LABELS = {
    "qsa_bf16": "QSA BF16",
    "qsa_nvfp4": "QSA NVFP4",
    "qsa_cufp8": "CuFP8 (33B)",
    "iso_fast_off": "IsoFast-Off (16.5B)",
    "iso_bal_off": "IsoBal-Off (24.5B)",
    "iso_acc_off": "IsoAcc-Off (24.5B)",
    "iso_fast_on": "IsoFast-Chunk0",
    "iso_bal_on": "IsoBal-Chunk0",
    "iso_acc_on": "IsoAcc-Chunk0",
    "rot_4b": "Rot-4b 1-Pass (16.5B)",
    "plain_h128_2p": "Plain-H128 2-Pass",
    "clusterpool_relu": "ClusterPool-ReLU (PCA)",
    "indexcache_skip": "IndexCache-Skip",
    "isobal_indexcache_skip": "IsoBal+IdxSkip",
    "bf16": "BF16 Exact",
    "fp8_th": "FP8-TH (264B)",
    "nvfp4_4o6k": "NVFP4-4o6k (144B)",
    "mw_nvfp4_4o6k": "MW-NVFP4*",
    "mw_nvfp4_4o6k_h64": "MW-NVFP4*+H64",
    "ic_dense": "IsoCast (eps=0)",
    "ic_acc": "IsoCast Acc (0.03)",
    "ic_bal": "IsoCast Bal (0.10)",
    "ic_fast": "IsoCast Fast (0.20)",
    "ic_maxe_bal": "IsoCast-MaxE (0.10)",
    "ic_maxe_fast": "IsoCast-MaxE (0.20)",
    "quest_gqa_12": "Quest-GQA 12%",
    "quest_gqa_25": "Quest-GQA 25%",
    "multipole_gqa_10": "Multipole-GQA 10%",
    "multipole_gqa_25": "Multipole-GQA 25%",
    "snapkv_30": "SnapKV (30% Evict)",
    "h2o_30": "H2O (30% Evict)",
}


def mean_ci95(vals: list[float]) -> tuple[float, float]:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    n = len(clean)
    if n == 0:
        return float("nan"), 0.0
    m = sum(clean) / n
    if n == 1:
        return m, 0.0
    sd = math.sqrt(sum((x - m) ** 2 for x in clean) / (n - 1))
    se = sd / math.sqrt(n)
    df = n - 1
    if df in _T_CRIT_95:
        t_crit = _T_CRIT_95[df]
    elif df > 120:
        t_crit = 1.960
    else:
        keys = sorted(_T_CRIT_95.keys())
        lo_k = max(k for k in keys if k <= df)
        hi_k = min(k for k in keys if k >= df)
        frac = (df - lo_k) / max(1, hi_k - lo_k)
        t_crit = _T_CRIT_95[lo_k] * (1.0 - frac) + _T_CRIT_95[hi_k] * frac
    return m, t_crit * se


def trial_level_values(
    layer_rows: list[dict[str, Any]],
    col: str,
    *,
    layer_agg: str = "mean",
) -> list[float]:
    """
    Collapse per-layer diagnostic rows to ONE scalar per independent trial
    `(model_slug, slice_name, L, trial_idx, method, turn)` before CI computation.
    Prevents pseudoreplication across correlated transformer layers!
    """
    by_trial: dict[tuple, list[float]] = defaultdict(list)
    for r in layer_rows:
        v = r.get(col)
        if v is None:
            continue
        fv = float(v)
        if not math.isfinite(fv):
            continue
        key = (
            r.get("model_slug", ""),
            r["slice_name"],
            int(r["L"]),
            int(r["trial_idx"]),
            r["method"],
            int(r.get("turn", 1)),
        )
        by_trial[key].append(fv)
    out: list[float] = []
    for vs in by_trial.values():
        if layer_agg == "max":
            out.append(max(vs))
        elif layer_agg == "sum":
            out.append(sum(vs))
        else:
            out.append(sum(vs) / len(vs))
    return out


def _fmt_ci(vals: list[float], fmt: str = ".4f", scale: float = 1.0) -> str:
    m, ci = mean_ci95(vals)
    if not math.isfinite(m):
        return "-"
    return f"{m * scale:{fmt}} ± {ci * scale:{fmt}}"


def _fmt_layer_ci(
    layer_rows: list[dict[str, Any]],
    col: str,
    fmt: str = ".4f",
    scale: float = 1.0,
    layer_agg: str = "mean",
) -> str:
    return _fmt_ci(trial_level_values(layer_rows, col, layer_agg=layer_agg), fmt=fmt, scale=scale)


def _setup_mpl_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
        "legend.fontsize": 8.0,
        "legend.framealpha": 0.92,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def _load_parquet_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return pq.read_table(path).to_pylist()


def _save_fig(fig: plt.Figure, out_base: Path):
    out_base.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_base.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out_base.with_suffix(".png"), bbox_inches="tight", dpi=300)
    plt.close(fig)


# =============================================================================
# Figure 1: Per-Layer Lost-Mass & Heavy-Hitter Profiles (IsoIndex & IsoCast)
# =============================================================================

def plot_fig1_per_layer_profiles(
    iso_layers: list[dict[str, Any]],
    ic_layers: list[dict[str, Any]],
    fig_dir: Path,
    ic_model_label: str = "Qwen3-30B-A3B",
):
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.2))

    # Panel A & B: IsoIndex (IsoBal-Off across all 10 QSA layers + matched Dense O(L) oracle)
    ax_a, ax_b = axes[0, 0], axes[0, 1]
    if iso_layers:
        qsa_layers = sorted({int(r["layer"]) for r in iso_layers})
        for s_name in SLICES:
            sub = [r for r in iso_layers if r["slice_name"] == s_name and r["method"] == "iso_bal_off" and r["turn"] == 1]
            if not sub:
                continue
            by_l = defaultdict(list)
            by_l_max = defaultdict(list)
            by_l_hh = defaultdict(list)
            for r in sub:
                by_l[int(r["layer"])].append(float(r["mass_lost_far_mean"]))
                by_l_max[int(r["layer"])].append(float(r["mass_lost_far_max_h"]))
                by_l_hh[int(r["layer"])].append(float(r["heavy_hitter_lost_at_64"]))
            xs = [l for l in qsa_layers if l in by_l]
            ys_mean = [mean_ci95(by_l[l])[0] for l in xs]
            ys_max = [mean_ci95(by_l_max[l])[0] for l in xs]
            ys_hh = [mean_ci95(by_l_hh[l])[0] for l in xs]
            c = SLICE_COLORS[s_name]
            ax_a.plot(xs, ys_max, "-o", color=c, lw=1.8, ms=4.5, label=f"{SLICE_SHORT[s_name]} (Max-H)")
            ax_a.plot(xs, ys_mean, "--", color=c, lw=1.1, alpha=0.65)
            ax_b.plot(xs, ys_hh, "-s", color=c, lw=1.8, ms=4.5, label=SLICE_SHORT[s_name])

        # Overlay Dense O(L) Oracle strictly on matched stratified oracle trials (with matching IsoBal curve)
        by_l_ora = defaultdict(list)
        by_l_iso_ora = defaultdict(list)
        ora_lengths = sorted({
            int(r["L"]) for r in iso_layers
            if r["method"] == "iso_bal_off" and r["turn"] == 1 and r.get("dense_oracle_qsa_omitted_far_max_h") is not None
        })
        for r in iso_layers:
            if r["method"] == "iso_bal_off" and r["turn"] == 1 and r.get("dense_oracle_qsa_omitted_far_max_h") is not None:
                by_l_ora[int(r["layer"])].append(float(r["dense_oracle_qsa_omitted_far_max_h"]))
                if r.get("dense_oracle_iso_incremental_far_max_h") is not None:
                    by_l_iso_ora[int(r["layer"])].append(float(r["dense_oracle_iso_incremental_far_max_h"]))
        if by_l_ora:
            xs_o = sorted(by_l_ora.keys())
            ys_o = [mean_ci95(by_l_ora[l])[0] for l in xs_o]
            len_tag = ",".join(f"{l // 1024}K" for l in ora_lengths)
            ax_a.plot(xs_o, ys_o, ":^", color="black", lw=1.9, ms=5, label=f"Native QSA vs Dense ({len_tag})")
            if by_l_iso_ora:
                ys_inc = [mean_ci95(by_l_iso_ora[l])[0] for l in xs_o]
                ax_a.plot(xs_o, ys_inc, "-.v", color="#444444", lw=1.5, ms=4.5, label=f"IsoBal Inc. vs Dense ({len_tag})")

        ax_a.set_yscale("symlog", linthresh=1e-5)
        ax_a.set_title("A. IsoIndex (IsoBal): Per-Layer Far Softmax Mass Lost")
        ax_a.set_xlabel("Qwen4-35B-A3B QSA Layer Index")
        ax_a.set_ylabel("Far-Only Mass Lost (Solid=Max-H, Dash=Mean)")
        ax_a.legend(ncol=2, loc="best", fontsize=7.4)

        ax_b.set_title("B. IsoIndex (IsoBal): Worst-Head Heavy-Hitter Lost@64")
        ax_b.set_xlabel("Qwen4-35B-A3B QSA Layer Index")
        ax_b.set_ylabel("Tokens Lost in Top-64(p*)")
        ax_b.legend(ncol=2, loc="best")

    # Panel C & D: IsoCast (ic_bal across all layers)
    ax_c, ax_d = axes[1, 0], axes[1, 1]
    if ic_layers:
        ic_ls = sorted({int(r["layer"]) for r in ic_layers})
        for s_name in SLICES:
            sub = [r for r in ic_layers if r["slice_name"] == s_name and r["method"] == "ic_bal" and r["turn"] == 1]
            if not sub:
                continue
            by_l = defaultdict(list)
            by_l_max = defaultdict(list)
            by_l_tilt = defaultdict(list)
            for r in sub:
                by_l[int(r["layer"])].append(float(r["mass_pruned_far_mean"]))
                by_l_max[int(r["layer"])].append(float(r["mass_pruned_far_max_g"]))
                by_l_tilt[int(r["layer"])].append(float(r["monopole_value_tilt_max_g"]))
            xs = [l for l in ic_ls if l in by_l]
            ys_mean = [mean_ci95(by_l[l])[0] for l in xs]
            ys_max = [mean_ci95(by_l_max[l])[0] for l in xs]
            ys_tilt = [mean_ci95(by_l_tilt[l])[0] for l in xs]
            c = SLICE_COLORS[s_name]
            ax_c.plot(xs, ys_max, "-", color=c, lw=1.7, label=f"{SLICE_SHORT[s_name]} (Max-H)")
            ax_c.plot(xs, ys_mean, "--", color=c, lw=1.0, alpha=0.6)
            ax_d.plot(xs, ys_tilt, "-", color=c, lw=1.7, label=SLICE_SHORT[s_name])

        ax_c.set_yscale("symlog", linthresh=1e-6)
        ax_c.set_title(f"C. IsoCast Balanced ({ic_model_label}): Per-Layer Pruned Far Mass")
        ax_c.set_xlabel("Transformer Layer Index")
        ax_c.set_ylabel("Pruned Far Mass (Solid=Max-H, Dash=Mean)")
        ax_c.legend(ncol=2, loc="best")

        ax_d.set_title(f"D. IsoCast Balanced ({ic_model_label}): Monopole Value-Tilt Error (Max-H)")
        ax_d.set_xlabel("Transformer Layer Index")
        ax_d.set_ylabel(r"Monopole Value-Tilt $E_{\mathrm{tilt}}^{\mathrm{mo}}$")
        ax_d.legend(ncol=2, loc="best")

    _save_fig(fig, fig_dir / "fig1_per_layer_lost_mass_profiles")


# =============================================================================
# Figure 2: ReLU Needle-Cancellation Showdown (IsoIndex vs ClusterPool & Rot-4b)
# =============================================================================

def plot_fig2_relu_showdown(
    iso_layers: list[dict[str, Any]],
    iso_trials: list[dict[str, Any]],
    fig_dir: Path,
):
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))
    cmp_methods = ["qsa_bf16", "qsa_cufp8", "iso_acc_off", "iso_bal_off", "iso_fast_off", "rot_4b", "plain_h128_2p", "clusterpool_relu"]
    present = [m for m in cmp_methods if any(r["method"] == m for r in iso_layers)]
    if not present:
        plt.close(fig)
        return

    target_slices = ["S2_UUID_Overflow", "S5_Chimera_Shift"]
    x = np.arange(len(present))
    w = 0.36

    for si, s_name in enumerate(target_slices):
        off = (si - 0.5) * w
        gt_means, gt_cis = [], []
        ms_means, ms_cis = [], []
        acc_means, acc_cis = [], []
        for m in present:
            lr = [r for r in iso_layers if r["slice_name"] == s_name and r["method"] == m and r["turn"] == 1]
            tr = [r for r in iso_trials if r["slice_name"] == s_name and r["method"] == m]
            # Trial-level CIs (collapse layers per independent trial before CI!)
            gm, gc = mean_ci95(trial_level_values(lr, "gt_target_tokens_lost"))
            mm, mc = mean_ci95(trial_level_values(lr, "mass_lost_far_max_h"))
            am, ac = mean_ci95([100.0 * float(r["turn1_primary_score"]) for r in tr])
            gt_means.append(gm); gt_cis.append(gc)
            ms_means.append(mm); ms_cis.append(mc)
            acc_means.append(am); acc_cis.append(ac)
        c = SLICE_COLORS[s_name]
        axes[0].bar(x + off, gt_means, w, yerr=gt_cis, capsize=3, color=c, alpha=0.88, label=SLICE_SHORT[s_name])
        axes[1].bar(x + off, ms_means, w, yerr=ms_cis, capsize=3, color=c, alpha=0.88, label=SLICE_SHORT[s_name])
        axes[2].bar(x + off, acc_means, w, yerr=acc_cis, capsize=3, color=c, alpha=0.88, label=SLICE_SHORT[s_name])

    labels = [METHOD_LABELS.get(m, m) for m in present]
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=8.0)
        ax.legend(loc="best")

    axes[0].set_title("A. Ground-Truth Target Tokens Lost")
    axes[0].set_ylabel("Mean GT Target Tokens Dropped / Layer")
    axes[1].set_title("B. Worst-Head Far Softmax Mass Lost")
    axes[1].set_ylabel(r"$\max_h M_{\mathrm{lost}}^{\mathrm{far}}$")
    axes[1].set_yscale("symlog", linthresh=1e-4)
    axes[2].set_title("C. Free-Running Downstream Accuracy (%)")
    axes[2].set_ylabel("Exact Match / Bug-Fix Accuracy (%)")
    axes[2].set_ylim(0, 108)

    _save_fig(fig, fig_dir / "fig2_relu_needle_cancellation_showdown")


# =============================================================================
# Figure 3: Zero-Eviction Turn-2 Recovery & IsoCast-MaxE Outlier Guard Ablation
# =============================================================================

def plot_fig3_turn2_and_maxe(
    ic_layers_by_model: dict[str, list[dict[str, Any]]],
    ic_trials_by_model: dict[str, list[dict[str, Any]]],
    fig_dir: Path,
):
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6))

    prim_m = "qwen3_30b_a3b" if "qwen3_30b_a3b" in ic_trials_by_model else next(iter(ic_trials_by_model), None)
    if prim_m:
        t_rows = [r for r in ic_trials_by_model[prim_m] if r["slice_name"] == "S3_GraphWalks_TwoTurn"]
        l_rows = [r for r in ic_layers_by_model[prim_m] if r["slice_name"] == "S3_GraphWalks_TwoTurn"]
        s3_methods = ["bf16", "ic_acc", "ic_bal", "ic_fast", "quest_gqa_12", "multipole_gqa_10", "snapkv_30", "h2o_30"]
        present = [m for m in s3_methods if any(r["method"] == m for r in t_rows)]
        if present:
            x = np.arange(len(present))
            w = 0.36
            t1_m, t1_c, t2_m, t2_c = [], [], [], []
            m1_m, m1_c, m2_m, m2_c = [], [], [], []
            for m in present:
                sub_t = [r for r in t_rows if r["method"] == m]
                a1, c1 = mean_ci95([100.0 * float(r["turn1_primary_score"]) for r in sub_t])
                a2, c2 = mean_ci95([100.0 * float(r["turn2_primary_score"]) for r in sub_t if r.get("turn2_primary_score") is not None])
                t1_m.append(a1); t1_c.append(c1); t2_m.append(a2); t2_c.append(c2)

                l1 = trial_level_values([r for r in l_rows if r["method"] == m and r["turn"] == 1], "mass_pruned_far_max_g")
                l2 = trial_level_values([r for r in l_rows if r["method"] == m and r["turn"] == 2], "mass_pruned_far_max_g")
                b1, bc1 = mean_ci95(l1)
                b2, bc2 = mean_ci95(l2)
                m1_m.append(b1); m1_c.append(bc1); m2_m.append(b2); m2_c.append(bc2)

            axes[0].bar(x - w / 2, t1_m, w, yerr=t1_c, capsize=3, color="#1f77b4", label="Turn 1 (Root A)")
            axes[0].bar(x + w / 2, t2_m, w, yerr=t2_c, capsize=3, color="#d62728", label="Turn 2 (Disjoint Root B)")
            axes[0].set_xticks(x)
            axes[0].set_xticklabels([METHOD_LABELS.get(m, m) for m in present], rotation=28, ha="right", fontsize=8.0)
            axes[0].set_ylabel("GraphWalks Frontier Set-F1 (%)")
            axes[0].set_title(f"A. S3 Turn-1 vs Turn-2 Recovery ({prim_m})")
            axes[0].set_ylim(0, 108)
            axes[0].legend()

            axes[1].bar(x - w / 2, m1_m, w, yerr=m1_c, capsize=3, color="#1f77b4", label="Turn 1")
            axes[1].bar(x + w / 2, m2_m, w, yerr=m2_c, capsize=3, color="#d62728", label="Turn 2")
            axes[1].set_xticks(x)
            axes[1].set_xticklabels([METHOD_LABELS.get(m, m) for m in present], rotation=28, ha="right", fontsize=8.0)
            axes[1].set_ylabel(r"Pruned Far Softmax Mass ($\max_g$)")
            axes[1].set_yscale("symlog", linthresh=1e-4)
            axes[1].set_title("B. Turn-2 Eviction Mass Collapse vs Zero-Eviction")
            axes[1].legend()

    # Panel C: IsoCast (rho1) vs IsoCast-MaxE (max e_i) on S5_Chimera_Shift & Mistral-7B Layer 25
    ax_c = axes[2]
    cats = []
    bal_vals, bal_cis, maxe_vals, maxe_cis = [], [], [], []
    for m_slug, l_rows in ic_layers_by_model.items():
        s5_bal = trial_level_values(
            [r for r in l_rows if r["slice_name"] == "S5_Chimera_Shift" and r["method"] == "ic_bal"], "wo_projected_rl2"
        )
        s5_me = trial_level_values(
            [r for r in l_rows if r["slice_name"] == "S5_Chimera_Shift" and r["method"] == "ic_maxe_bal"], "wo_projected_rl2"
        )
        if s5_bal and s5_me:
            cats.append(f"{m_slug}\nS5 All-L")
            m1, c1 = mean_ci95(s5_bal); m2, c2 = mean_ci95(s5_me)
            bal_vals.append(m1); bal_cis.append(c1); maxe_vals.append(m2); maxe_cis.append(c2)
        if m_slug == "mistral_7b":
            l25_bal = trial_level_values(
                [r for r in l_rows if int(r["layer"]) == 25 and r["method"] == "ic_bal"], "wo_projected_rl2"
            )
            l25_me = trial_level_values(
                [r for r in l_rows if int(r["layer"]) == 25 and r["method"] == "ic_maxe_bal"], "wo_projected_rl2"
            )
            if l25_bal and l25_me:
                cats.append("mistral_7b\nLayer 25")
                m1, c1 = mean_ci95(l25_bal); m2, c2 = mean_ci95(l25_me)
                bal_vals.append(m1); bal_cis.append(c1); maxe_vals.append(m2); maxe_cis.append(c2)
    if cats:
        xc = np.arange(len(cats))
        wc = 0.34
        ax_c.bar(xc - wc / 2, bal_vals, wc, yerr=bal_cis, capsize=3, color="#ff7f0e", label=r"IsoCast ($\bar{\rho}_{1,c}$)")
        ax_c.bar(xc + wc / 2, maxe_vals, wc, yerr=maxe_cis, capsize=3, color="#2ca02c", label=r"IsoCast-MaxE ($\max_i e_i$)")
        ax_c.set_xticks(xc)
        ax_c.set_xticklabels(cats, fontsize=8.5)
        ax_c.set_ylabel(r"$W_O$-Projected Residual-Stream RL2")
        ax_c.set_title("C. Zero-Byte Outlier Guard: IsoCast vs IsoCast-MaxE")
        ax_c.legend()

    _save_fig(fig, fig_dir / "fig3_zero_eviction_turn2_and_maxe_ablation")


# =============================================================================
# Figure 4: Rank-Stratified Recall & Chimera Domain-Shift Trace
# =============================================================================

def plot_fig4_rank_and_chimera_trace(
    iso_layers: list[dict[str, Any]],
    iso_traces: list[dict[str, Any]],
    ic_traces: list[dict[str, Any]],
    fig_dir: Path,
):
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.4))

    ax_a = axes[0]
    rank_methods = ["iso_acc_off", "iso_bal_off", "iso_fast_off", "rot_4b", "plain_h128_2p", "clusterpool_relu"]
    rank_xs = np.arange(16, 513, 32)
    mass_bins_all = []
    for m in rank_methods:
        sub = [r for r in iso_layers if r["method"] == m and r["turn"] == 1 and r.get("rank_bins_miss_rate_json")]
        if not sub:
            continue
        arr = np.array([json.loads(r["rank_bins_miss_rate_json"]) for r in sub], dtype=np.float64)
        ax_a.plot(rank_xs, 100.0 * np.nanmean(arr, axis=0), "-o", ms=3.5, lw=1.6, label=METHOD_LABELS.get(m, m))
        if m == "iso_bal_off":
            mass_bins_all = [json.loads(r["rank_bins_stage2_mass_json"]) for r in sub]

    ax_a.set_xlabel("Exact BF16 Stage-1 Score Rank (1..512)")
    ax_a.set_ylabel("Stage-1 Group Miss Rate (%)")
    ax_a.set_title("A. Rank-Stratified Miss Rate & Cumulative Mass")
    ax_a.legend(loc="upper left", fontsize=7.5)
    if mass_bins_all:
        ax_a2 = ax_a.twinx()
        cum_mass = np.cumsum(np.nanmean(np.array(mass_bins_all, dtype=np.float64), axis=0)) * 100.0
        ax_a2.plot(rank_xs, cum_mass, "--", color="black", lw=1.5, alpha=0.7, label="Cum. Stage-2 Mass")
        ax_a2.set_ylabel("Cumulative Stage-2 Softmax Mass (%)")
        ax_a2.set_ylim(0, 105)

    ax_b = axes[1]
    if iso_traces:
        for m, ls, col in [("iso_bal_off", "-", "#1f77b4"), ("iso_bal_on", "--", "#d62728")]:
            sub = [t for t in iso_traces if t["method"] == m]
            if not sub:
                continue
            e2_arr = np.array([t["pos_bins_e2_ratio"] for t in sub], dtype=np.float64)
            z_arr = np.array([t["pos_bins_z_std"] for t in sub], dtype=np.float64)
            pos_pct = np.linspace(3.125, 96.875, e2_arr.shape[1])
            ax_b.plot(pos_pct, np.nanmean(e2_arr, axis=0), ls, color=col, lw=1.8, label=f"{METHOD_LABELS.get(m, m)} e2_ratio")
            ax_b.plot(pos_pct, np.nanmean(z_arr, axis=0), ":", color=col, lw=1.5, label=f"{METHOD_LABELS.get(m, m)} z_std")
        ax_b.axhline(1.0, color="gray", lw=1.0, ls="-.")
        ax_b.set_xlabel("Relative Sequence Position on S5_Chimera_Shift (%)")
        ax_b.set_ylabel("Calibration Ratio (Ideal = 1.0)")
        ax_b.set_title("B. IsoIndex S5 Shift Trace (Offline vs Chunk-0)")
        ax_b.legend(fontsize=7.5)

    ax_c = axes[2]
    if ic_traces:
        by_m = defaultdict(list)
        for t in ic_traces:
            if t["slice_name"] == "S5_Chimera_Shift":
                by_m[t["model_slug"]].append(t["outlier_ratio_pos_bins"])
        for m_slug, bins_list in by_m.items():
            arr = np.array(bins_list, dtype=np.float64)
            pos_pct = np.linspace(3.125, 96.875, arr.shape[1])
            ax_c.plot(pos_pct, np.nanmean(arr, axis=0), "-o", ms=3.5, lw=1.7, label=f"{m_slug} (mean max ratio)")
        ax_c.set_xlabel("Relative Far-Block Position on S5_Chimera_Shift (%)")
        ax_c.set_ylabel(r"Intra-Cell Outlier Ratio $\max_{i \in I_c} e_i / \bar{\rho}_{1,c}$")
        ax_c.set_title("C. IsoCast Frozen sb0 Gauge Outlier Ratio on S5")
        ax_c.legend(fontsize=8.0)

    _save_fig(fig, fig_dir / "fig4_rank_stratified_recall_and_chimera_trace")


# =============================================================================
# Executive Markdown Report Generator (`LOST_TOKEN_REPORT.md`)
# =============================================================================

def generate_executive_report(
    results_dir: Path,
    suite_dir: Path,
    iso_layers: list[dict[str, Any]],
    iso_trials: list[dict[str, Any]],
    ic_layers_by_model: dict[str, list[dict[str, Any]]],
    ic_trials_by_model: dict[str, list[dict[str, Any]]],
    *,
    smoke: bool = False,
) -> Path:
    lines: list[str] = []
    lines.append("# Adversarial Lost-Token & Per-Layer Softmax Mass Benchmark Report\n")
    lines.append("## 1. Suite & Statistical Methodology\n")
    manifest_p = suite_dir / "manifest.json"
    if manifest_p.exists():
        mf = json.loads(manifest_p.read_text())
        lines.append(
            f"- **Deterministic Seed:** `{mf['seed']}` | **Total Examples:** `{mf['total_examples']}` "
            f"across `{mf['total_shards']}` SHA-256 verified Parquet shards (`{mf['trials_per_slice']}` trials per `(slice, length)`)."
        )
        lines.append("- **Strict Far-Context Target Placement:** Verified programmatically on 100% of ground-truth spans for both IsoCast (`[4, T_far)`) and IsoIndex (closed `r=4` groups and `i < T_k - 1024`).")
        lines.append("- **Non-Pseudoreplicated Trial-Level CIs:** All per-layer metrics are first averaged across layers within each independent trial `(model, slice, L, trial_idx)` before computing two-sided Student-$t$ 95% confidence intervals across independent trials. Per-length stratified tables accompany every pooled summary.\n")

    # ---- Track 1 (IsoIndex — Qwen4-35B-A3B) ----
    if iso_trials or iso_layers:
        lines.append("## 2. Track 1: IsoIndex (`Qwen/Qwen4-35B-A3B`, All 10 QSA Layers)\n")
        methods_seen = sorted({r["method"] for r in (iso_trials or iso_layers)})
        iso_lengths = sorted({int(r["L"]) for r in (iso_trials or iso_layers)})

        lines.append("### Table 1A: Overall Downstream Accuracy (Mean ± 95% Trial CI), Live KL, Far Traffic & Worst-Head Far Lost Mass\n")
        header = "| Method | Idx VRAM (B/tok) | Far Read (B/tok) | Live KL | S1 MRCR | S2 UUID | S3 Graph T1 | S3 Graph T2 | S4 NoLiMa | S5 Chimera | Max-H Far Mass Lost (Trial Layer-Mean) |"
        sep = "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
        lines.extend([header, sep])
        for m in methods_seen:
            tr_m = [r for r in iso_trials if r["method"] == m]
            lr_m = [r for r in iso_layers if r["method"] == m and r["turn"] == 1]
            vram_b = _fmt_layer_ci(lr_m, "idx_vram_b_tok", ".2f") if lr_m else "-"
            read_b = _fmt_layer_ci(lr_m, "eff_far_b_tok", ".2f") if lr_m else "-"
            kl_s = _fmt_ci([r["kl_vs_bf16"] for r in tr_m], ".4f")
            s1_s = _fmt_ci([r["turn1_primary_score"] for r in tr_m if r["slice_name"] == "S1_MRCR_Crowding"], ".1f", 100.0)
            s2_s = _fmt_ci([r["turn1_primary_score"] for r in tr_m if r["slice_name"] == "S2_UUID_Overflow"], ".1f", 100.0)
            s3_t1 = _fmt_ci([r["turn1_primary_score"] for r in tr_m if r["slice_name"] == "S3_GraphWalks_TwoTurn"], ".1f", 100.0)
            s3_t2 = _fmt_ci([r["turn2_primary_score"] for r in tr_m if r["slice_name"] == "S3_GraphWalks_TwoTurn" and r.get("turn2_primary_score") is not None], ".1f", 100.0)
            s4_s = _fmt_ci([r["turn1_primary_score"] for r in tr_m if r["slice_name"] == "S4_NoLiMa_KinkBand"], ".1f", 100.0)
            s5_s = _fmt_ci([r["turn1_primary_score"] for r in tr_m if r["slice_name"] == "S5_Chimera_Shift"], ".1f", 100.0)
            ml_s = _fmt_layer_ci(lr_m, "mass_lost_far_max_h", ".5f")
            lines.append(f"| {METHOD_LABELS.get(m, m)} | {vram_b} | {read_b} | {kl_s} | {s1_s} | {s2_s} | {s3_t1} | {s3_t2} | {s4_s} | {s5_s} | {ml_s} |")
        lines.append("")

        lines.append("### Table 1B: IsoIndex Stage-1 Lost-Token Breakdown, Rank-Stratified Recall & Matched Dense O(L) Oracle (Trial-Level CIs)\n")
        lines.append("| Method | Tok Lost (Tot) | Pass-1 Pruned | Pass-2 Boundary | HH Lost@64 | GT Target Lost | Rec [1..64] | Rec [65..256] | Rec [257..512] | Stage-2 RL2 (BF16) | Dense Oracle QSA Omitted | Dense Oracle Inc. Far Mass |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for m in methods_seen:
            lr_m = [r for r in iso_layers if r["method"] == m and r["turn"] == 1]
            if not lr_m:
                continue
            lr_ora = [r for r in lr_m if r.get("dense_oracle_qsa_omitted_far_max_h") is not None]
            lines.append(
                f"| {METHOD_LABELS.get(m, m)} "
                f"| {_fmt_layer_ci(lr_m, 'tokens_lost_total', '.1f')} "
                f"| {_fmt_layer_ci(lr_m, 'tokens_lost_pass1_pruned', '.1f')} "
                f"| {_fmt_layer_ci(lr_m, 'tokens_lost_pass2_boundary', '.1f')} "
                f"| {_fmt_layer_ci(lr_m, 'heavy_hitter_lost_at_64', '.2f')} "
                f"| {_fmt_layer_ci(lr_m, 'gt_target_tokens_lost', '.2f')} "
                f"| {_fmt_layer_ci(lr_m, 'recall_rank_1_64', '.2f', 100.0)}% "
                f"| {_fmt_layer_ci(lr_m, 'recall_rank_65_256', '.2f', 100.0)}% "
                f"| {_fmt_layer_ci(lr_m, 'recall_rank_257_512', '.2f', 100.0)}% "
                f"| {_fmt_layer_ci(lr_m, 'stage2_rl2_bf16_mean', '.4f')} "
                f"| {_fmt_layer_ci(lr_ora, 'dense_oracle_qsa_omitted_far_max_h', '.5f')} "
                f"| {_fmt_layer_ci(lr_ora, 'dense_oracle_iso_incremental_far_max_h', '.5f')} |"
            )
        lines.append("")

        # Per-length stratified table for IsoIndex
        if len(iso_lengths) >= 1:
            lines.append("### Table 1C: IsoIndex Per-Length Scaling (Mean ± 95% Trial CI Across 5 Slices at Each Length)\n")
            len_hdr = "| Method | " + " | ".join(f"{L // 1024}K Acc (%) / Far Mass Lost" for L in iso_lengths) + " |"
            len_sep = "|---|" + "|".join("---:" for _ in iso_lengths) + "|"
            lines.extend([len_hdr, len_sep])
            for m in methods_seen:
                cells = []
                for L in iso_lengths:
                    tr_l = [r for r in iso_trials if r["method"] == m and int(r["L"]) == L]
                    lr_l = [r for r in iso_layers if r["method"] == m and int(r["L"]) == L and r["turn"] == 1]
                    acc_s = _fmt_ci([r["turn1_primary_score"] for r in tr_l], ".1f", 100.0)
                    ml_s = _fmt_layer_ci(lr_l, "mass_lost_far_max_h", ".5f")
                    cells.append(f"{acc_s} / {ml_s}")
                lines.append(f"| {METHOD_LABELS.get(m, m)} | " + " | ".join(cells) + " |")
            lines.append("")

    # ---- Track 2 (IsoCast per model) ----
    if ic_trials_by_model or ic_layers_by_model:
        lines.append("## 3. Track 2: IsoCast Across Dense/GQA Models\n")
        for m_slug in sorted(set(ic_trials_by_model.keys()) | set(ic_layers_by_model.keys())):
            t_rows = ic_trials_by_model.get(m_slug, [])
            l_rows = ic_layers_by_model.get(m_slug, [])
            m_seen = sorted({r["method"] for r in (t_rows or l_rows)})
            m_lengths = sorted({int(r["L"]) for r in (t_rows or l_rows)})

            lines.append(f"### Model: `{m_slug}` (All Lengths Summary, Trial-Level 95% CIs)\n")
            lines.append("| Method | Far Read (B/tok) | Live KL | S1 MRCR | S2 UUID | S3 Graph T1 | S3 Graph T2 | S4 NoLiMa | S5 Chimera | Pruned Far Mass (Max-H) | Mono Tilt (Max-H) | $W_O$-Proj RL2 |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            for m in m_seen:
                tr_m = [r for r in t_rows if r["method"] == m]
                lr_m = [r for r in l_rows if r["method"] == m and r["turn"] == 1]
                read_b = _fmt_layer_ci(lr_m, "effective_far_b_tok", ".1f")
                kl_s = _fmt_ci([r["kl_vs_bf16"] for r in tr_m], ".4f")
                s1_s = _fmt_ci([r["turn1_primary_score"] for r in tr_m if r["slice_name"] == "S1_MRCR_Crowding"], ".1f", 100.0)
                s2_s = _fmt_ci([r["turn1_primary_score"] for r in tr_m if r["slice_name"] == "S2_UUID_Overflow"], ".1f", 100.0)
                s3_t1 = _fmt_ci([r["turn1_primary_score"] for r in tr_m if r["slice_name"] == "S3_GraphWalks_TwoTurn"], ".1f", 100.0)
                s3_t2 = _fmt_ci([r["turn2_primary_score"] for r in tr_m if r["slice_name"] == "S3_GraphWalks_TwoTurn" and r.get("turn2_primary_score") is not None], ".1f", 100.0)
                s4_s = _fmt_ci([r["turn1_primary_score"] for r in tr_m if r["slice_name"] == "S4_NoLiMa_KinkBand"], ".1f", 100.0)
                s5_s = _fmt_ci([r["turn1_primary_score"] for r in tr_m if r["slice_name"] == "S5_Chimera_Shift"], ".1f", 100.0)
                prn_s = _fmt_layer_ci(lr_m, "mass_pruned_far_max_g", ".5f")
                tilt_s = _fmt_layer_ci(lr_m, "monopole_value_tilt_max_g", ".5f")
                wo_s = _fmt_layer_ci(lr_m, "wo_projected_rl2", ".4f")
                lines.append(f"| {METHOD_LABELS.get(m, m)} | {read_b} | {kl_s} | {s1_s} | {s2_s} | {s3_t1} | {s3_t2} | {s4_s} | {s5_s} | {prn_s} | {tilt_s} | {wo_s} |")
            lines.append("")

            if len(m_lengths) >= 1:
                lines.append(f"#### `{m_slug}` Per-Length Scaling (Mean ± 95% Trial CI Across 5 Slices)\n")
                len_hdr = "| Method | " + " | ".join(f"{L // 1024}K Acc (%) / Pruned Far Mass" for L in m_lengths) + " |"
                len_sep = "|---|" + "|".join("---:" for _ in m_lengths) + "|"
                lines.extend([len_hdr, len_sep])
                for m in m_seen:
                    cells = []
                    for L in m_lengths:
                        tr_l = [r for r in t_rows if r["method"] == m and int(r["L"]) == L]
                        lr_l = [r for r in l_rows if r["method"] == m and int(r["L"]) == L and r["turn"] == 1]
                        acc_s = _fmt_ci([r["turn1_primary_score"] for r in tr_l], ".1f", 100.0)
                        prn_s = _fmt_layer_ci(lr_l, "mass_pruned_far_max_g", ".5f")
                        cells.append(f"{acc_s} / {prn_s}")
                    lines.append(f"| {METHOD_LABELS.get(m, m)} | " + " | ".join(cells) + " |")
                lines.append("")

    fig_sub = "figures_smoke" if smoke else "figures"
    lines.append("## 4. Figures\n")
    for fn in [
        "fig1_per_layer_lost_mass_profiles.png",
        "fig2_relu_needle_cancellation_showdown.png",
        "fig3_zero_eviction_turn2_and_maxe_ablation.png",
        "fig4_rank_stratified_recall_and_chimera_trace.png",
    ]:
        p = results_dir / fig_sub / fn
        if p.exists():
            lines.append(f"- `{fn}`: [view]({p.resolve().as_uri()})")

    rep_name = "LOST_TOKEN_SMOKE_REPORT.md" if smoke else "LOST_TOKEN_REPORT.md"
    rep_path = results_dir / rep_name
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    rep_path.write_text("\n".join(lines) + "\n")
    return rep_path


def main():
    ap = argparse.ArgumentParser(description="Generate Lost-Token Study Figures (PDF+PNG) & Executive Report")
    ap.add_argument("--results-dir", type=Path, default=default_results_dir())
    ap.add_argument("--suite-dir", type=Path, default=default_suite_dir())
    ap.add_argument("--smoke", action="store_true", help="Plot from smoke subdirectories")
    args = ap.parse_args()

    _setup_mpl_style()
    sub = "smoke" if args.smoke else ""
    fig_dir = args.results_dir / ("figures_smoke" if args.smoke else "figures")

    iso_dir = args.results_dir / "isoindex" / sub
    iso_layers = _load_parquet_rows(iso_dir / "isoindex_per_layer.parquet")
    iso_trials = _load_parquet_rows(iso_dir / "isoindex_trials.parquet")
    iso_traces = json.loads((iso_dir / "isoindex_traces.json").read_text()) if (iso_dir / "isoindex_traces.json").exists() else []

    ic_layers_by_model: dict[str, list[dict[str, Any]]] = {}
    ic_trials_by_model: dict[str, list[dict[str, Any]]] = {}
    ic_traces: list[dict[str, Any]] = []
    ic_root = args.results_dir / "isocast"
    if ic_root.exists():
        for m_dir in sorted(ic_root.iterdir()):
            if not m_dir.is_dir():
                continue
            d = m_dir / sub
            lr = _load_parquet_rows(d / "isocast_per_layer.parquet")
            tr = _load_parquet_rows(d / "isocast_trials.parquet")
            if lr or tr:
                ic_layers_by_model[m_dir.name] = lr
                ic_trials_by_model[m_dir.name] = tr
            if (d / "isocast_traces.json").exists():
                ic_traces.extend(json.loads((d / "isocast_traces.json").read_text()))

    prim_ic_model = "qwen3_30b_a3b" if "qwen3_30b_a3b" in ic_layers_by_model else next(iter(ic_layers_by_model), "")
    plot_fig1_per_layer_profiles(iso_layers, ic_layers_by_model.get(prim_ic_model, []), fig_dir, ic_model_label=prim_ic_model or "IsoCast")
    plot_fig2_relu_showdown(iso_layers, iso_trials, fig_dir)
    plot_fig3_turn2_and_maxe(ic_layers_by_model, ic_trials_by_model, fig_dir)
    plot_fig4_rank_and_chimera_trace(iso_layers, iso_traces, ic_traces, fig_dir)

    rep_path = generate_executive_report(
        args.results_dir, args.suite_dir, iso_layers, iso_trials, ic_layers_by_model, ic_trials_by_model, smoke=args.smoke
    )
    print(f"Generated figures in {fig_dir} and executive report -> {rep_path}", flush=True)


if __name__ == "__main__":
    main()
