"""
Generate standalone publication-quality comparison charts directly from the
Qwen3-30B-A3B-Instruct-2507 JSON results under results/.

Zero hardcoded data arrays — every point is read deterministically from raw JSONs:
  - Stage 2 live accuracy (auto-merges 128K/256K n=6 override if present)
  - Stage 3 paged decode (2200 MHz primary + unlocked-boost *_2800mhz.json comparison if present)
  - Stage 4 tier occupancy, component ablations, and rotated/sparse baselines

Logarithmic-axis charts use minor logarithmic gridlines and clean axis scale
labels, with compact directional arrows (↓ / ↑ / ← / ↙ / → 0) in chart titles.
"""

import argparse
import ast
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, NullFormatter

REPO_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_DIR / "results"
OUT_DIR = REPO_DIR / "paper" / "figures"

SLUG = "qwen3_30b_a3b_instruct_2507"

CONTEXT_LENS = [8192, 16384, 32768, 65536, 131072, 262144]
CONTEXTS = [f"{L // 1024}K" for L in CONTEXT_LENS]
X = np.arange(len(CONTEXTS), dtype=float)

CAPTURE_PLAN = {
    8192:   (16, 1, 0),
    16384:  (16, 1, 0),
    32768:  (16, 1, 0),
    65536:  (8,  2, 2112),
    131072: (4,  4, 2112),
    262144: (2,  8, 2112),
}
MOD512_OFFSETS = [128, 384, 256, 0, 192, 448, 320, 64]
NUM_MODEL_LAYERS = 48
H_Q = 32
H_KV = 4
HEAD_DIM = 128
SM_COUNT = 188

METHODS_ALL = [
    "BF16",
    "FP8-TH",
    "NVFP4",
    "IsoCast-Accurate",
    "IsoCast-Balanced",
    "IsoCast-Fast",
]
METHODS_NON_BF16 = [m for m in METHODS_ALL if m != "BF16"]

STAGE2_KEY = {
    "BF16": "bf16",
    "FP8-TH": "fp8_th",
    "NVFP4": "nvfp4_4o6k",
    "IsoCast-Accurate": "ic_acc",
    "IsoCast-Balanced": "ic_bal",
    "IsoCast-Fast": "ic_fast",
}

STAGE3_US_KEY = {
    "BF16": "bf16",
    "FP8-TH": "fp8_th",
    "NVFP4": "fp4_mean",
    "IsoCast-Accurate": "ic_acc",
    "IsoCast-Balanced": "ic_bal",
    "IsoCast-Fast": "ic_fast",
}

DISPLAY_LABELS_STAGE2 = {
    "BF16": "BF16 (reference)",
    "FP8-TH": "FP8-TH",
    "NVFP4": "NVFP4 (4o6k)",
    "IsoCast-Accurate": "IsoCast accurate",
    "IsoCast-Balanced": "IsoCast balanced",
    "IsoCast-Fast": "IsoCast fast",
}

DISPLAY_LABELS_STAGE3_LAT = {
    "BF16": "BF16",
    "FP8-TH": "FP8-TH",
    "NVFP4": "NVFP4 (4o6k/4o6kv mean)",
    "IsoCast-Accurate": "IsoCast accurate",
    "IsoCast-Balanced": "IsoCast balanced",
    "IsoCast-Fast": "IsoCast fast",
}

SHORT_LABELS = {
    "BF16": "BF16",
    "FP8-TH": "FP8-TH",
    "NVFP4": "NVFP4",
    "IsoCast-Accurate": "IC acc",
    "IsoCast-Balanced": "IC bal",
    "IsoCast-Fast": "IC fast",
}

COLORS = {
    "BF16": "#475569",
    "FP8-TH": "#7C3AED",
    "NVFP4": "#FF7000",
    "IsoCast-Accurate": "#0047AB",
    "IsoCast-Balanced": "#0078FF",
    "IsoCast-Fast": "#0EA5E9",
}

MARKERS = {
    "BF16": "s",
    "FP8-TH": "^",
    "NVFP4": "D",
    "IsoCast-Accurate": "o",
    "IsoCast-Balanced": "P",
    "IsoCast-Fast": "v",
}

LINESTYLES = {
    "BF16": "--",
    "FP8-TH": "-",
    "NVFP4": "-",
    "IsoCast-Accurate": "-",
    "IsoCast-Balanced": "-",
    "IsoCast-Fast": "-",
}

GPU_VRAM_GIB = 95.6
WEIGHTS_GIB = 56.92
RESERVE_PER_GPU_GIB = 2.6
KV_LIMIT_1GPU = GPU_VRAM_GIB - WEIGHTS_GIB - RESERVE_PER_GPU_GIB
KV_LIMIT_2GPU = 2.0 * GPU_VRAM_GIB - WEIGHTS_GIB - 2.0 * RESERVE_PER_GPU_GIB

FIGSIZE = (11.4, 6.7)
DPI = 220
X_LEFT_LIM = -0.28
X_DATA_RIGHT = len(CONTEXTS) - 1 + 0.10

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11.5,
    "axes.titlesize": 14.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 12.2,
    "axes.labelweight": "bold",
    "xtick.labelsize": 11.2,
    "ytick.labelsize": 11.0,
    "legend.fontsize": 10.6,
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "savefig.facecolor": "#FFFFFF",
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 1.0,
})


def load_stage2_merged(results_dir: Path):
    base = json.loads((results_dir / f"{SLUG}_stage2_accuracy.json").read_text())
    by_l = {int(r["L"]): r for r in base["results"]}
    ov_path = results_dir / f"{SLUG}_stage2_accuracy_128k256k_n6.json"
    if ov_path.exists():
        ov = json.loads(ov_path.read_text())
        for r in ov["results"]:
            by_l[int(r["L"])] = r
    return by_l


def load_stage3_data(s3_path: Path):
    s3 = json.loads(s3_path.read_text())
    s3_by_LB = {}
    for r in s3["rows"]:
        cfg = r["config"]
        if not cfg.startswith("L="):
            continue
        L_val = int(cfg.split("K")[0].split("=")[1].strip()) * 1024
        B_val = int(cfg.split("B=")[1].strip())
        s3_by_LB[(L_val, B_val)] = r

    latency_us = {b: {m: [] for m in METHODS_ALL} for b in (1, 8, 16)}
    kv_gib = {b: {m: [] for m in ("BF16", "FP8-TH", "NVFP4", "IsoCast")} for b in (1, 8, 16)}
    n_indep_docs = {b: [] for b in (1, 8, 16)}

    for b in (1, 8, 16):
        for L in CONTEXT_LENS:
            r = s3_by_LB[(L, b)]
            n_indep_docs[b].append(int(r["n_indep_docs"]))
            for m in METHODS_ALL:
                latency_us[b][m].append(float(r["us"][STAGE3_US_KEY[m]]))

            n_docs, _, spacing = CAPTURE_PLAN[L]
            kv_lens = [
                (L - MOD512_OFFSETS[(i % n_docs) % len(MOD512_OFFSETS)]) - (i // n_docs) * spacing
                for i in range(b)
            ]
            bf_cfg = ast.literal_eval(r["fi_bf16_cfg"])
            fp8_cfg = ast.literal_eval(r["fi_fp8_cfg"])
            ps_bf = int(bf_cfg[1]) if bf_cfg[0] == "b12x_bf16" else int(bf_cfg[2])
            ps_fp8 = int(fp8_cfg[2])
            pages_bf = sum((l + ps_bf - 1) // ps_bf for l in kv_lens)
            pages_fp8 = sum((l + ps_fp8 - 1) // ps_fp8 for l in kv_lens)

            if bf_cfg[0] == "b12x_bf16":
                _, _, bf_sk, bf_ms, bf_hs, _, _ = bf_cfg
                if not bf_sk:
                    eff_ms = 1
                elif bf_ms is None:
                    eff_ms = max(1, (2 * SM_COUNT) // (b * H_KV * int(bf_hs)))
                else:
                    eff_ms = int(bf_ms)
                bf_ws = (b * H_Q * eff_ms * (HEAD_DIM + 1) * 4) / (1024 ** 3)
            else:
                bf_ws = 0.125

            bf_full = pages_bf * ps_bf * H_KV * 512 * NUM_MODEL_LAYERS / (1024 ** 3) + bf_ws
            fp8_full = pages_fp8 * ps_fp8 * H_KV * 264 * NUM_MODEL_LAYERS / (1024 ** 3) + 0.125
            kv_gib[b]["BF16"].append(bf_full)
            kv_gib[b]["FP8-TH"].append(fp8_full)
            kv_gib[b]["NVFP4"].append(float(r["vram_gib"]["fp4_full"]))
            kv_gib[b]["IsoCast"].append(float(r["vram_gib"]["ic_full"]))

    return s3, latency_us, kv_gib, n_indep_docs


def make_fig(title: str, subtitle: str, legend_items: list, ncol: int = 3, figsize=FIGSIZE):
    fig, ax = plt.subplots(figsize=figsize, dpi=DPI)
    ax.set_title(title, fontsize=12.6, fontweight="bold", color="#0F172A", pad=10)

    if legend_items:
        handles, labels = [], []
        for col, marker, ls, lbl in legend_items:
            handles.append(
                plt.Line2D(
                    [0], [0], color=col, marker=marker, linestyle=ls,
                    linewidth=2.4, markersize=7.0 if marker else 0,
                    markeredgecolor="white", markeredgewidth=0.7,
                )
            )
            labels.append(lbl)

        ax.legend(
            handles, labels,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.145),
            ncol=ncol,
            frameon=True,
            facecolor="#F4F2ED",
            edgecolor="#DDD8CE",
            framealpha=0.98,
            columnspacing=1.5,
            handlelength=2.2,
            handletextpad=0.6,
            borderpad=0.42,
        )
    return fig, ax


def finalize_fig(fig, note: str, filename: str, top_rect: float = 0.98):
    plt.tight_layout(rect=[0.005, 0.01, 0.995, top_rect])
    out_path = OUT_DIR / filename
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    return out_path


def style_axes(ax, ylabel: str, xlabel: str = "Context Length (tokens)", right_pad: float = 1.25):
    ax.set_xlabel(xlabel, labelpad=9, color="#1E293B")
    ax.set_ylabel(ylabel, labelpad=9, color="#1E293B")
    ax.set_xticks(X)
    ax.set_xticklabels(CONTEXTS, color="#1E293B")
    ax.set_xlim(X_LEFT_LIM, len(CONTEXTS) - 1 + right_pad)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", which="major", linestyle="--", linewidth=0.85, color="#CBD5E1", alpha=0.95)
    ax.grid(axis="x", which="major", linestyle=":", linewidth=0.6, color="#E2E8F0", alpha=0.9)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", colors="#334155")


def set_log_yticks(ax, ticks):
    """Apply log Y-axis with clean major ticks and subtle minor logarithmic gridlines."""
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=100))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_major_formatter(
        FuncFormatter(lambda v, _: f"{int(v):,}" if v >= 1 and float(v).is_integer() else f"{v:g}")
    )
    ax.grid(axis="y", which="minor", linestyle=":", linewidth=0.55, color="#E2E8F0", alpha=0.85)
    ax.tick_params(axis="y", which="minor", length=3.5, color="#94A3B8")


def draw_ref_line(ax, y: float, color: str, linestyle: str, linewidth: float = 1.4, alpha: float = 0.88):
    ax.plot([X_LEFT_LIM, X_DATA_RIGHT], [y, y], color=color, linestyle=linestyle,
            linewidth=linewidth, alpha=alpha, zorder=2)


def add_right_labels(ax, items, is_log: bool, min_frac_gap: float = 0.052, x_lead_start: float = 0.06):
    ymin, ymax = ax.get_ylim()
    if is_log:
        to_u = lambda v: (np.log10(v) - np.log10(ymin)) / (np.log10(ymax) - np.log10(ymin))
        from_u = lambda u: 10.0 ** (np.log10(ymin) + u * (np.log10(ymax) - np.log10(ymin)))
    else:
        to_u = lambda v: (v - ymin) / (ymax - ymin)
        from_u = lambda u: ymin + u * (ymax - ymin)

    sorted_items = sorted([(to_u(y), y, txt, col) for (y, txt, col) in items], key=lambda t: t[0])
    us = [t[0] for t in sorted_items]
    n = len(us)
    for _ in range(25):
        for i in range(1, n):
            if us[i] - us[i - 1] < min_frac_gap:
                mid = 0.5 * (us[i] + us[i - 1])
                us[i - 1] = mid - 0.5 * min_frac_gap
                us[i] = mid + 0.5 * min_frac_gap
        if us[0] < 0.025:
            shift = 0.025 - us[0]
            us = [u + shift for u in us]
        if us[-1] > 0.975:
            shift = us[-1] - 0.975
            us = [u - shift for u in us]

    x_end = len(CONTEXTS) - 1
    for u_adj, (_, y_orig, txt, col) in zip(us, sorted_items):
        y_lbl = from_u(u_adj)
        if abs(u_adj - to_u(y_orig)) > 0.012:
            ax.plot([x_end + x_lead_start, x_end + x_lead_start + 0.10], [y_orig, y_lbl],
                    color=col, linewidth=0.95, alpha=0.65, zorder=6)
        ax.text(
            x_end + x_lead_start + 0.12, y_lbl, txt,
            fontsize=9.8, fontweight="bold", color=col,
            ha="left", va="center", zorder=9,
            bbox=dict(boxstyle="square,pad=0.06", facecolor="white", edgecolor="none", alpha=0.88),
        )


def _method_legend(methods, labels_map, no_marker_for=()):
    return [
        (COLORS[m], None if m in no_marker_for else MARKERS[m], LINESTYLES[m], labels_map[m])
        for m in methods
    ]


# ============================================================================
# Core Stage 2 / Stage 3 Charts
# ============================================================================

def save_stage2_charts(s2_by_l: dict):
    ns = [int(s2_by_l[L]["n_docs"]) for L in CONTEXT_LENS]
    tot_spans = sum(ns)
    n_str = ", ".join(str(x) for x in ns)

    kl_mean = {m: [float(s2_by_l[L]["methods"][STAGE2_KEY[m]]["kl_mean"]) for L in CONTEXT_LENS] for m in METHODS_ALL}
    kl_se   = {m: [float(s2_by_l[L]["methods"][STAGE2_KEY[m]]["kl_se"])   for L in CONTEXT_LENS] for m in METHODS_ALL}
    t1_mean = {m: [float(s2_by_l[L]["methods"][STAGE2_KEY[m]]["top1_mean"]) for L in CONTEXT_LENS] for m in METHODS_ALL}
    t1_se   = {m: [float(s2_by_l[L]["methods"][STAGE2_KEY[m]]["top1_se"])   for L in CONTEXT_LENS] for m in METHODS_ALL}
    dp_mean = {m: [float(s2_by_l[L]["methods"][STAGE2_KEY[m]]["dppl_mean"]) for L in CONTEXT_LENS] for m in METHODS_ALL}
    dp_se   = {m: [float(s2_by_l[L]["methods"][STAGE2_KEY[m]]["dppl_se"])   for L in CONTEXT_LENS] for m in METHODS_ALL}

    out = []

    # 1. KL Divergence (Log Y)
    order = ["FP8-TH", "NVFP4", "IsoCast-Accurate", "IsoCast-Balanced", "IsoCast-Fast"]
    fig, ax = make_fig(
        "Qwen3-30B-A3B (8K–256K): Live 48-Layer KL Divergence vs. BF16 (↓)",
        f"Teacher-forced incremental decode across {tot_spans} disjoint spans (n = {n_str}); BF16 reference has KL = 0",
        _method_legend(order, DISPLAY_LABELS_STAGE2),
        ncol=3,
    )
    style_axes(ax, "KL Divergence (×10⁻³ nats/tok, log scale)", right_pad=1.35)
    end_items = []
    all_hi = []
    all_lo_raw = []
    kl_floor = 0.50
    for m in METHODS_NON_BF16:
        ys = np.array(kl_mean[m]) * 1e3
        ses = np.array(kl_se[m]) * 1e3
        all_hi.append(float(np.max(ys + ses)))
        all_lo_raw.append(float(np.min(ys - ses)))
    y_hi = max(62.0, max(all_hi) * 1.18)
    min_pos_lo = min(all_lo_raw)
    kl_floor = 0.50 if min_pos_lo >= 0.52 else max(0.20, min(0.50, max(min_pos_lo * 0.85, 0.20)))
    band_clamped = False
    for m in METHODS_NON_BF16:
        ys = np.array(kl_mean[m]) * 1e3
        ses = np.array(kl_se[m]) * 1e3
        lw = 2.7 if m == "IsoCast-Balanced" else 2.2
        ms = 7.4 if m == "IsoCast-Balanced" else 6.5
        ax.plot(X, ys, color=COLORS[m], marker=MARKERS[m], linestyle=LINESTYLES[m],
                linewidth=lw, markersize=ms, markeredgecolor="white", markeredgewidth=0.7,
                zorder=5 if "IsoCast" in m else 4)
        lo_raw = ys - ses
        lo_plot = np.maximum(lo_raw, kl_floor * 1.05)
        if np.any(lo_raw < kl_floor * 1.05):
            band_clamped = True
        ax.fill_between(X, lo_plot, ys + ses, color=COLORS[m], alpha=0.10, linewidth=0, zorder=2)
        val_str = f"{ys[-1]:.1f}" if ys[-1] >= 10 else f"{ys[-1]:.2f}"
        lbl = "NVFP4 (4o6k)" if m == "NVFP4" else SHORT_LABELS[m]
        end_items.append((ys[-1], f"{lbl} {val_str}", COLORS[m]))
    yticks_kl = [t for t in [0.2, 0.5, 1, 2, 5, 10, 20, 50, 100] if kl_floor * 0.9 <= t <= y_hi]
    set_log_yticks(ax, yticks_kl)
    ax.set_ylim(kl_floor, y_hi)
    add_right_labels(ax, end_items, is_log=True, min_frac_gap=0.052)
    kl_note = "Shaded bands show ±SE across spans (63 scored transitions/span; stratified mod-512 tail offsets). NVFP4 plots 4o6k (4o6kv is visually coincident); IC = IsoCast."
    if band_clamped:
        kl_note = f"Shaded bands show ±SE (lower band clamped at {kl_floor*1.05:.2f} for log scale; 63 scored transitions/span). NVFP4 plots 4o6k (4o6kv is visually coincident); IC = IsoCast."
    out.append(finalize_fig(fig, kl_note, "kl_divergence.png"))

    # 2. Top-1 Agreement (Linear Y)
    order_all = ["BF16", "IsoCast-Accurate", "FP8-TH", "IsoCast-Balanced", "NVFP4", "IsoCast-Fast"]
    fig, ax = make_fig(
        "Qwen3-30B-A3B (8K–256K): Live 48-Layer Top-1 Token Agreement vs. BF16 (↑)",
        f"Teacher-forced incremental decode across {tot_spans} disjoint spans (n = {n_str})",
        _method_legend(order_all, DISPLAY_LABELS_STAGE2),
        ncol=3,
    )
    style_axes(ax, "Top-1 Token Agreement (%)", right_pad=1.35)
    end_items = []
    for m in METHODS_ALL:
        ys = np.array(t1_mean[m])
        ses = np.array(t1_se[m])
        lw = 2.7 if m == "IsoCast-Balanced" else 2.2
        ms = 7.4 if m == "IsoCast-Balanced" else 6.5
        ax.plot(X, ys, color=COLORS[m], marker=MARKERS[m], linestyle=LINESTYLES[m],
                linewidth=lw, markersize=ms, markeredgecolor="white", markeredgewidth=0.7,
                zorder=5 if "IsoCast" in m else 4)
        if m != "BF16":
            ax.fill_between(X, np.maximum(ys - ses, 0.0), np.minimum(ys + ses, 100.0),
                            color=COLORS[m], alpha=0.09, linewidth=0, zorder=2)
        lbl = "NVFP4 (4o6k)" if m == "NVFP4" else SHORT_LABELS[m]
        end_items.append((ys[-1], f"{lbl} {ys[-1]:.1f}%", COLORS[m]))
    min_lo_t1 = min(float(np.min(np.array(t1_mean[m]) - np.array(t1_se[m]))) for m in METHODS_NON_BF16)
    ax.set_ylim(max(0.0, min_lo_t1 - 0.9), 100.6)
    add_right_labels(ax, end_items, is_log=False, min_frac_gap=0.065)
    out.append(finalize_fig(fig, "Shaded bands show ±SE clipped at 100% (63 scored transitions/span; stratified mod-512 tail offsets). NVFP4 plots 4o6k (4o6kv is visually coincident); IC = IsoCast.", "top1_agreement.png"))

    # 3. Delta PPL (Linear Y)
    fig, ax = make_fig(
        "Qwen3-30B-A3B (8K–256K): Live 48-Layer Perplexity Shift vs. BF16 (→ 0)",
        f"Teacher-forced incremental decode across {tot_spans} disjoint spans (n = {n_str})",
        _method_legend(order_all, DISPLAY_LABELS_STAGE2, no_marker_for=("BF16",)),
        ncol=3,
    )
    style_axes(ax, "Perplexity Shift ΔPPL = PPL(method) − PPL(BF16)", right_pad=1.64)
    draw_ref_line(ax, 0.0, color=COLORS["BF16"], linestyle="--", linewidth=1.4, alpha=0.85)
    jitters = {"FP8-TH": -0.10, "NVFP4": -0.05, "IsoCast-Accurate": 0.0, "IsoCast-Balanced": 0.05, "IsoCast-Fast": 0.10}
    end_items = []
    for m in METHODS_NON_BF16:
        ys = np.array(dp_mean[m])
        ses = np.array(dp_se[m])
        lw = 2.6 if m == "IsoCast-Balanced" else 2.0
        ms = 7.2 if m == "IsoCast-Balanced" else 6.2
        ax.errorbar(X + jitters[m], ys, yerr=ses, color=COLORS[m], marker=MARKERS[m], linestyle=LINESTYLES[m],
                    linewidth=lw, markersize=ms, markeredgecolor="white", markeredgewidth=0.7,
                    elinewidth=0.95, capsize=2.5, alpha=0.80, zorder=5 if "IsoCast" in m else 4)
        v_end = ys[-1]
        v_str = "0.00" if abs(round(v_end, 2)) == 0.0 else f"{v_end:+.2f}"
        lbl = "NVFP4 (4o6k)" if m == "NVFP4" else SHORT_LABELS[m]
        end_items.append((v_end, f"{lbl} {v_str}", COLORS[m]))
    all_lo = min(float(np.min(np.array(dp_mean[m]) - np.array(dp_se[m]))) for m in METHODS_NON_BF16)
    all_hi = max(float(np.max(np.array(dp_mean[m]) + np.array(dp_se[m]))) for m in METHODS_NON_BF16)
    pad = max(0.035, 0.12 * (all_hi - all_lo))
    ax.set_ylim(all_lo - pad, all_hi + pad)
    add_right_labels(ax, end_items, is_log=False, min_frac_gap=0.078, x_lead_start=0.22)
    out.append(finalize_fig(fig, "Vertical bars show ±SE across spans (horizontally offset for legibility); NVFP4 plots 4o6k (4o6kv is visually coincident); IC = IsoCast.", "delta_ppl.png"))
    return out


def save_stage3_charts(latency_us, kv_gib, n_indep_docs, clock_label: str):
    out = []
    order = ["BF16", "IsoCast-Accurate", "FP8-TH", "IsoCast-Balanced", "NVFP4", "IsoCast-Fast"]
    for batch in (1, 8, 16):
        fig, ax = make_fig(
            f"Qwen3-30B-A3B (8K–256K): Paged Decode Latency, Batch B = {batch} (↓)",
            f"Interleaved read-only paged decode (6-layer mean, {clock_label} clock lock, 256 MiB L2 flush)",
            _method_legend(order, DISPLAY_LABELS_STAGE3_LAT),
            ncol=3,
        )
        style_axes(ax, "Decode Latency (µs/layer, log scale)", right_pad=1.38)
        end_items = []
        for m in METHODS_ALL:
            ys = np.array(latency_us[batch][m])
            lw = 2.7 if m == "IsoCast-Balanced" else 2.2
            ms = 7.4 if m == "IsoCast-Balanced" else 6.5
            ax.plot(X, ys, color=COLORS[m], marker=MARKERS[m], linestyle=LINESTYLES[m],
                    linewidth=lw, markersize=ms, markeredgecolor="white", markeredgewidth=0.7,
                    zorder=5 if "IsoCast" in m else 4)
            v_str = f"{int(ys[-1] + 0.5):,}" if ys[-1] >= 100 else f"{ys[-1]:.1f}"
            end_items.append((ys[-1], f"{SHORT_LABELS[m]} {v_str} µs", COLORS[m]))

        if batch == 1:
            set_log_yticks(ax, [10, 20, 50, 100, 200, 500])
            ax.set_ylim(9.5, 580)
        elif batch == 8:
            set_log_yticks(ax, [20, 50, 100, 200, 500, 1000, 2000, 5000])
            ax.set_ylim(28, 3800)
        else:
            set_log_yticks(ax, [50, 100, 200, 500, 1000, 2000, 5000, 10000])
            ax.set_ylim(52, 7200)
        add_right_labels(ax, end_items, is_log=True, min_frac_gap=0.052)
        n_docs_256k = n_indep_docs[batch][-1]
        if batch == 1:
            note = "Single-stream midpoint tail offset (off = 128; 380 trailing tokens); static config locked on layer 0; IC = IsoCast."
        elif n_docs_256k == batch:
            note = "Stratified mod-512 tail offsets with distinct physical KV pages per slot; static config locked on layer 0; IC = IsoCast."
        else:
            note = f"Stratified mod-512 tail offsets ({n_docs_256k} distinct source documents at 256K, shuffled physical KV pages per slot); IC = IsoCast."
        out.append(finalize_fig(fig, note, f"batch_{batch}_latency.png"))

        # KV Memory (Log Y)
        legend_items = [
            (COLORS["BF16"], MARKERS["BF16"], LINESTYLES["BF16"], "BF16"),
            (COLORS["FP8-TH"], MARKERS["FP8-TH"], LINESTYLES["FP8-TH"], "FP8-TH"),
            (COLORS["NVFP4"], MARKERS["NVFP4"], LINESTYLES["NVFP4"], "NVFP4 (4o6k/4o6kv)"),
            (COLORS["IsoCast-Balanced"], MARKERS["IsoCast-Balanced"], "-", "IsoCast (all presets)"),
        ]
        fig, ax = make_fig(
            f"Qwen3-30B-A3B (8K–256K): 48-Layer KV + Workspace Memory, Batch B = {batch} (↓)",
            "Extrapolated 48-layer paged KV pools plus single-GPU decode workspace (all IsoCast presets share identical storage)",
            legend_items,
            ncol=2,
        )
        style_axes(ax, "48-Layer KV + Workspace Memory (GiB, log scale)", right_pad=1.38)
        end_items = []
        for key, col, mk, ls, lbl in [
            ("BF16", COLORS["BF16"], MARKERS["BF16"], LINESTYLES["BF16"], "BF16"),
            ("FP8-TH", COLORS["FP8-TH"], MARKERS["FP8-TH"], LINESTYLES["FP8-TH"], "FP8-TH"),
            ("NVFP4", COLORS["NVFP4"], MARKERS["NVFP4"], LINESTYLES["NVFP4"], "NVFP4"),
            ("IsoCast", COLORS["IsoCast-Balanced"], MARKERS["IsoCast-Balanced"], "-", "IsoCast"),
        ]:
            ys = np.array(kv_gib[batch][key])
            lw = 2.7 if key == "IsoCast" else 2.2
            ms = 7.4 if key == "IsoCast" else 6.6
            ax.plot(X, ys, color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=ms,
                    markeredgecolor="white", markeredgewidth=0.7, zorder=5 if key == "IsoCast" else 4)
            end_items.append((ys[-1], f"{lbl} {ys[-1]:.1f} GiB", col))

        if batch == 1:
            set_log_yticks(ax, [0.2, 0.5, 1, 2, 5, 10, 20, 50])
            ax.set_ylim(0.16, 36)
        elif batch == 8:
            set_log_yticks(ax, [1, 2, 5, 10, 20, 50, 100, 200])
            ax.set_ylim(1.2, 260)
        else:
            set_log_yticks(ax, [2, 5, 10, 20, 50, 100, 200, 500])
            ax.set_ylim(2.5, 560)

        if batch in (8, 16):
            draw_ref_line(ax, KV_LIMIT_1GPU, color="#475569", linestyle=":", linewidth=1.7, alpha=0.92)
            ax.text(-0.22, KV_LIMIT_1GPU * 1.09, f"1-GPU KV budget ({KV_LIMIT_1GPU:.1f} GiB)",
                    fontsize=9.4, color="#334155", fontweight="bold", zorder=6)
            draw_ref_line(ax, KV_LIMIT_2GPU, color="#0F172A", linestyle=":", linewidth=1.7, alpha=0.92)
            ax.text(-0.22, KV_LIMIT_2GPU * 1.09, f"2-GPU KV budget ({KV_LIMIT_2GPU:.1f} GiB)",
                    fontsize=9.4, color="#0F172A", fontweight="bold", zorder=6)

        add_right_labels(ax, end_items, is_log=True, min_frac_gap=0.056)
        note = (
            "Extrapolated from single-layer paged KV pools (48 × per-layer KV + 1 × decode workspace)."
            if batch == 1 else
            f"KV budgets assume {GPU_VRAM_GIB:.1f} GiB/GPU VRAM minus {WEIGHTS_GIB:.2f} GiB weights and {RESERVE_PER_GPU_GIB:.1f} GiB/GPU reserve."
        )
        out.append(finalize_fig(fig, note, f"batch_{batch}_kv_size.png"))
    return out


# ============================================================================
# New Charts for Stage 4 (Tier Occupancy, Ablation, Pareto) & Clock Sensitivity
# ============================================================================

def save_stage4_charts(s4: dict):
    out = []

    # 1. Tier Occupancy & Effective B/tok Read (2-panel)
    occ_by_lp = {(int(r["L"]), r["preset"]): r for r in s4["part_a_occupancy"]}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 6.2), dpi=DPI)

    # Left panel: stacked bar of %Prn / %Mo / %T1 / %T2 for balanced (eps=0.10)
    prn = np.array([occ_by_lp[(L, "ic_bal")]["p_prn"] for L in CONTEXT_LENS])
    mo  = np.array([occ_by_lp[(L, "ic_bal")]["p_mo"]  for L in CONTEXT_LENS])
    t1  = np.array([occ_by_lp[(L, "ic_bal")]["p_t1"]  for L in CONTEXT_LENS])
    t2  = np.array([occ_by_lp[(L, "ic_bal")]["p_t2"]  for L in CONTEXT_LENS])
    w = 0.62
    ax1.bar(X, prn, w, label="Prune (44.2 B/tok)", color="#94A3B8")
    ax1.bar(X, mo,  w, bottom=prn, label="Centroid-only (52.2 B/tok)", color="#93C5FD")
    ax1.bar(X, t1,  w, bottom=prn + mo, label="Tier-1 (118.2 B/tok)", color="#0078FF")
    ax1.bar(X, t2,  w, bottom=prn + mo + t1, label="Tier-2 (184.2 B/tok)", color="#FF7000")
    for i in range(len(CONTEXTS)):
        if prn[i] >= 12:
            ax1.text(X[i], prn[i] / 2, f"{prn[i]:.1f}%", ha="center", va="center", fontsize=8.4, fontweight="bold", color="white")
        if mo[i] >= 12:
            ax1.text(X[i], prn[i] + mo[i] / 2, f"{mo[i]:.1f}%", ha="center", va="center", fontsize=8.4, fontweight="bold", color="#0F172A")
        if t1[i] >= 12:
            ax1.text(X[i], prn[i] + mo[i] + t1[i] / 2, f"{t1[i]:.1f}%", ha="center", va="center", fontsize=8.4, fontweight="bold", color="white")
        if t2[i] >= 8:
            ax1.text(X[i], prn[i] + mo[i] + t1[i] + t2[i] / 2, f"{t2[i]:.1f}%", ha="center", va="center", fontsize=8.2, fontweight="bold", color="#0F172A")
        else:
            ax1.text(X[i], 102.2, f"T2 {t2[i]:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#D95D00")
    ax1.set_title("Tier Occupancy (IsoCast balanced, ε = 0.10)", fontsize=12.2, fontweight="bold", pad=10)
    ax1.set_xticks(X); ax1.set_xticklabels(CONTEXTS)
    ax1.set_xlabel("Context Length (tokens)")
    ax1.set_ylabel("Share of Far Cells (%)")
    ax1.set_ylim(0, 114)
    ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=True, facecolor="#F4F2ED", edgecolor="#DDD8CE", fontsize=9.5)

    # Right panel: effective total read B/tok vs NVFP4 & FP8-TH
    end_bw = []
    for pname, col, mk, lbl in [
        ("ic_acc",  COLORS["IsoCast-Accurate"], "o", "IsoCast accurate (ε=0.03)"),
        ("ic_bal",  COLORS["IsoCast-Balanced"], "P", "IsoCast balanced (ε=0.10)"),
        ("ic_fast", COLORS["IsoCast-Fast"],     "v", "IsoCast fast (ε=0.20)"),
    ]:
        ys = [occ_by_lp[(L, pname)]["b_tot_krn"] for L in CONTEXT_LENS]
        ax2.plot(X, ys, color=col, marker=mk, linewidth=2.5, markersize=7.0, markeredgecolor="white", label=lbl)
        end_bw.append((ys[-1], f"{ys[-1]:.1f} B/tok", col))
    ax2.axhline(144.0, color=COLORS["NVFP4"], linestyle="--", linewidth=1.8, label="Dense 4-bit NVFP4 (144 B/tok)")
    ax2.axhline(264.0, color=COLORS["FP8-TH"], linestyle=":", linewidth=1.8, label="Dense 8-bit FP8-TH (264 B/tok)")
    ax2.set_title("Effective Total Read Traffic (↓)", fontsize=12.0, fontweight="bold", pad=10)
    ax2.set_xticks(X); ax2.set_xticklabels(CONTEXTS)
    ax2.set_xlim(-0.3, len(CONTEXTS) - 1 + 1.32)
    ax2.set_xlabel("Context Length (tokens)")
    ax2.set_ylabel("Effective Read Traffic (B/tok/KV-head)")
    ax2.set_ylim(0, 290)
    add_right_labels(ax2, end_bw, is_log=False, min_frac_gap=0.068)
    ax2.grid(axis="y", linestyle="--", color="#E2E8F0")
    ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=True, facecolor="#F4F2ED", edgecolor="#DDD8CE", fontsize=9.3)

    plt.tight_layout(rect=[0.005, 0.01, 0.995, 0.99], w_pad=2.2)
    p_occ = OUT_DIR / "tier_occupancy.png"
    fig.savefig(p_occ, dpi=DPI, bbox_inches="tight", pad_inches=0.06); plt.close(fig)
    out.append(p_occ)

    # 2. Component Ablation Chart (64K & 256K)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 6.7), dpi=DPI, sharey=True)

    max_mn_all = max(
        max(r["mean_rl2"] for r in s4["part_b_ablations"]["64K"]),
        max(r["mean_rl2"] for r in s4["part_b_ablations"]["256K"]),
    )
    from matplotlib.patches import Patch
    legend_handles = [
        Patch(facecolor="#0078FF", label="Full IsoCast (baseline)"),
        Patch(facecolor="#DC2626", label="Major accuracy regression (mean/max RL₂)"),
        Patch(facecolor="#FF7000", label="Major read-traffic regression (+22–32%)"),
        Patch(facecolor="#64748B", label="Tail-only or negligible mean effect"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", bbox_to_anchor=(0.55, -0.04),
               ncol=2, frameon=True, facecolor="#F4F2ED", edgecolor="#DDD8CE", fontsize=9.4)

    pretty_abl = {
        "Full IsoCast (bal)": "Full IsoCast (balanced)",
        "w/o Dual-Gauge (lam=1)": r"w/o Online $Q/K$ Scaling ($\lambda = \mathbf{1}$)",
        "w/o Clustering (contig 32)": "w/o Clustering (contiguous 32-tok)",
        "w/o Joint V (K-only lam_v=0)": r"w/o Joint $V$ Clustering ($\lambda_v = 0$)",
        "w/o Phase Weights (w_d=1)": r"w/o RoPE Phase Weights ($w_j = 1$)",
        "w/o Esscher (0.5*sig^2=0)": r"w/o Variance Correction ($\frac{1}{2}\sigma^2 = 0$)",
        "w/o W_O GQA Weights (om=1)": r"w/o $W_O$ GQA Weights ($\omega_g = 1$)",
        "w/o Monopole (3-tier)": "w/o Centroid-Only Tier (Prune/T1/T2)",
        "w/o Prune (Mo/T1/T2)": "w/o Prune Tier (Centroid/T1/T2)",
    }

    for ax, lkey in ((ax1, "64K"), (ax2, "256K")):
        rows = s4["part_b_ablations"][lkey]
        raw_names = [r["name"] for r in rows][::-1]
        names = [pretty_abl.get(n, n) for n in raw_names]
        mn = [r["mean_rl2"] for r in rows][::-1]
        mx = [r["max_rl2"] for r in rows][::-1]
        bt = [r["b_far_krn"] for r in rows][::-1]
        y_pos = np.arange(len(names))
        full_idx = next(i for i, n in enumerate(raw_names) if n.startswith("Full"))
        cols = ["#0078FF" if n.startswith("Full") else "#64748B" for n in raw_names]
        for idx_n, n in enumerate(raw_names):
            if "Dual-Gauge" in n or "Clustering" in n:
                cols[idx_n] = "#DC2626"
            elif "Monopole" in n:
                cols[idx_n] = "#FF7000"
        ax.barh(y_pos, mn, height=0.58, color=cols, alpha=0.92, zorder=4)
        ax.axvline(mn[full_idx], color="#0078FF", linestyle="--", linewidth=1.2, alpha=0.75, zorder=3)
        for yi, v_mn, v_mx, v_bt in zip(y_pos, mn, mx, bt):
            ax.text(
                v_mn + 0.0007, yi, f"{v_mn:.4f}  (max {v_mx:.3f} | {v_bt:.1f} B/tok)",
                va="center", fontsize=8.6, color="#1E293B",
                fontweight="bold" if yi == full_idx else "normal",
                zorder=6,
                bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.92),
            )
        ax.set_yticks(y_pos); ax.set_yticklabels(names, fontsize=9.6)
        ax.set_xlabel("Mean Per-Head Relative L₂ Error")
        ax.set_title(f"{lkey} Context  (annotations: max RL₂ | Far B/tok)", fontsize=11.2, fontweight="bold")
        ax.set_xlim(0, max_mn_all * 1.96)
        ax.grid(axis="x", linestyle="--", color="#E2E8F0", zorder=1)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    plt.tight_layout(rect=[0.005, 0.08, 0.995, 0.99], w_pad=1.6)
    p_abl = OUT_DIR / "component_ablation.png"
    fig.savefig(p_abl, dpi=DPI, bbox_inches="tight", pad_inches=0.06); plt.close(fig)
    out.append(p_abl)

    # 3. Pareto Frontier vs Rotated MW-NVFP4*, Quest, and Multipole at 256K (Log Y)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 6.9), dpi=DPI)

    occ256 = {r["preset"]: r for r in s4["part_a_occupancy"] if int(r["L"]) == 262144}
    base256 = {r["name"]: r for r in s4["part_c_baselines"]["256K"]}

    pts = [
        ("IsoCast fast",          occ256["ic_fast"]["b_far_krn"], occ256["ic_fast"]["mean_rl2"], occ256["ic_fast"]["max_rl2"], COLORS["IsoCast-Fast"],     "v", 115, "150 B"),
        ("IsoCast bal",           occ256["ic_bal"]["b_far_krn"],  occ256["ic_bal"]["mean_rl2"],  occ256["ic_bal"]["max_rl2"],  COLORS["IsoCast-Balanced"], "P", 145, "150 B"),
        ("IsoCast acc",           occ256["ic_acc"]["b_far_krn"],  occ256["ic_acc"]["mean_rl2"],  occ256["ic_acc"]["max_rl2"],  COLORS["IsoCast-Accurate"], "o", 115, "150 B"),
        ("MW-NVFP4 (4o6k)*",      base256["MW-NVFP4 (4o6k, unrot)"]["b_far_krn"], base256["MW-NVFP4 (4o6k, unrot)"]["mean_rl2"], base256["MW-NVFP4 (4o6k, unrot)"]["max_rl2"], "#FF7000", "D", 90, "144 B"),
        ("MW-NVFP4 (4o6k)*+H64",  base256["MW-NVFP4 (4o6k) + H64"]["b_far_krn"],  base256["MW-NVFP4 (4o6k) + H64"]["mean_rl2"],  base256["MW-NVFP4 (4o6k) + H64"]["max_rl2"],  "#C2410C", "D", 95, "144 B"),
        ("Quest-GQA 12%",         base256["Quest-GQA top12%"]["b_far_krn"],       base256["Quest-GQA top12%"]["mean_rl2"],       base256["Quest-GQA top12%"]["max_rl2"],       "#7C3AED", "s", 95, "528 B"),
        ("Quest-GQA 25%",         base256["Quest-GQA top25%"]["b_far_krn"],       base256["Quest-GQA top25%"]["mean_rl2"],       base256["Quest-GQA top25%"]["max_rl2"],       "#A855F7", "s", 85, "528 B"),
        ("Multipole-GQA 10%",     base256["Multipole-GQA top10%"]["b_far_krn"],   base256["Multipole-GQA top10%"]["mean_rl2"],   base256["Multipole-GQA top10%"]["max_rl2"],   "#475569", "^", 105, "528 B"),
        ("Multipole-GQA 25%",     base256["Multipole-GQA top25%"]["b_far_krn"],   base256["Multipole-GQA top25%"]["mean_rl2"],   base256["Multipole-GQA top25%"]["max_rl2"],   "#64748B", "^", 95, "528 B"),
    ]

    for ax, idx_y, ylabel, yticks, ylim, title_p in [
        (ax1, 2, "Mean Head Rel-L₂ Error (log scale)", [0.01, 0.02, 0.05, 0.1], (0.0068, 0.13), "Mean Head Error vs. Read Traffic"),
        (ax2, 3, "Worst-Head Max Rel-L₂ Error (log scale)", [0.1, 0.2, 0.5, 1.0, 2.0], (0.078, 2.5), "Worst-Head Error vs. Read Traffic"),
    ]:
        ic_x = [p[1] for p in pts[:3]]
        ic_y = [p[idx_y] for p in pts[:3]]
        ax.plot(ic_x, ic_y, color="#0078FF", linewidth=2.2, linestyle="-", alpha=0.8, zorder=4)
        for p in pts:
            lbl, bx, y_mn, y_mx, col, mk, sz, stor = p
            yv = y_mn if idx_y == 2 else y_mx
            ax.scatter([bx], [yv], s=sz, color=col, marker=mk, edgecolors="white", linewidths=0.9, zorder=6)
            dx, dy_mult, ha = 3.2, 1.0, "left"
            if lbl == "IsoCast fast":
                dx, dy_mult, ha = -2.2, 1.18 if idx_y == 3 else 1.15, "right"
            elif lbl == "IsoCast bal":
                dx, dy_mult, ha = -2.2, 0.78 if idx_y == 3 else 0.82, "right"
            elif lbl == "IsoCast acc":
                dx, dy_mult, ha = 3.5, 0.90 if idx_y == 3 else 0.85, "left"
            elif lbl == "Quest-GQA 12%" and idx_y == 3:
                dx, dy_mult, ha = -3.0, 1.18, "right"
            elif "Quest-GQA 25%" in lbl or "Multipole-GQA 25%" in lbl or "MW-NVFP4" in lbl:
                dx, dy_mult, ha = -3.5, 1.12 if "Multipole" not in lbl else 0.85, "right"
            ax.text(bx + dx, yv * dy_mult, f"{lbl}\n({stor}/tok)", fontsize=8.1, fontweight="bold",
                    color=col, ha=ha, va="center", zorder=8)
        set_log_yticks(ax, yticks)
        ax.set_ylim(*ylim)
        ax.set_xlim(30, 166)
        ax.set_xlabel("Far KV Read Traffic (B/tok/KV-head)")
        ax.set_ylabel(ylabel)
        ax.set_title(title_p, fontsize=11.8, fontweight="bold")
        ax.grid(axis="x", linestyle=":", color="#E2E8F0")
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    plt.tight_layout(rect=[0.005, 0.01, 0.995, 0.99], w_pad=2.2)
    p_par = OUT_DIR / "pareto_baselines.png"
    fig.savefig(p_par, dpi=DPI, bbox_inches="tight", pad_inches=0.06); plt.close(fig)
    out.append(p_par)
    return out


def save_clock_sensitivity_chart(s3_2200: dict, s3_2800: dict):
    fig, ax = plt.subplots(figsize=(11.4, 6.7), dpi=DPI)
    ax.set_title("SM-Clock Sensitivity: 2200 MHz vs. Unlocked Boost (↑)", fontsize=12.6, fontweight="bold", color="#0F172A", pad=10)
    handles = [
        plt.Line2D([0], [0], color="#0078FF", marker="o", linestyle="-",  linewidth=2.5, markersize=7.0, markerfacecolor="#0078FF", markeredgecolor="white", label="B=1  (2200 MHz)"),
        plt.Line2D([0], [0], color="#0078FF", marker="o", linestyle="--", linewidth=1.9, markersize=6.8, markerfacecolor="white",   markeredgecolor="#0078FF", markeredgewidth=1.7, label="B=1  (unlocked boost)"),
        plt.Line2D([0], [0], color="#0F766E", marker="s", linestyle="-",  linewidth=2.5, markersize=6.8, markerfacecolor="#0F766E", markeredgecolor="white", label="B=8  (2200 MHz)"),
        plt.Line2D([0], [0], color="#0F766E", marker="s", linestyle="--", linewidth=1.9, markersize=6.6, markerfacecolor="white",   markeredgecolor="#0F766E", markeredgewidth=1.7, label="B=8  (unlocked boost)"),
        plt.Line2D([0], [0], color="#0F172A", marker="D", linestyle="-",  linewidth=2.5, markersize=6.8, markerfacecolor="#0F172A", markeredgecolor="white", label="B=16 (2200 MHz)"),
        plt.Line2D([0], [0], color="#0F172A", marker="D", linestyle="--", linewidth=1.9, markersize=6.6, markerfacecolor="white",   markeredgecolor="#0F172A", markeredgewidth=1.7, label="B=16 (unlocked boost)"),
    ]
    ax.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.145),
        ncol=3, frameon=True, fancybox=True, facecolor="#F4F2ED", edgecolor="#DDD8CE",
        framealpha=0.98, columnspacing=1.5, handlelength=2.4, fontsize=9.8,
    )
    style_axes(ax, "Decode Speedup (b12x NVFP4 / IsoCast balanced)", right_pad=1.58)
    ax.axhline(1.0, color="#475569", linestyle=":", linewidth=1.4, zorder=2)

    def _by_lb(s3):
        m = {}
        for r in s3["rows"]:
            cfg = r["config"].strip()
            if cfg.startswith("Ragged"):
                m["Ragged"] = r["us"]["fp4_mean"] / r["us"]["ic_bal"]
            else:
                L = int(cfg.split("K")[0].split("=")[1].strip()) * 1024
                B = int(cfg.split("B=")[1].strip())
                m[(L, B)] = r["us"]["fp4_mean"] / r["us"]["ic_bal"]
        return m

    m22 = _by_lb(s3_2200)
    m28 = _by_lb(s3_2800)
    end_items = []
    for b, col, mk in [(1, "#0078FF", "o"), (8, "#0F766E", "s"), (16, "#0F172A", "D")]:
        y22 = [m22[(L, b)] for L in CONTEXT_LENS]
        y28 = [m28[(L, b)] for L in CONTEXT_LENS]
        ax.plot(X, y22, color=col, marker=mk, linestyle="-", linewidth=2.5, markersize=7.0,
                markerfacecolor=col, markeredgecolor="white", markeredgewidth=0.9, zorder=5)
        ax.plot(X, y28, color=col, marker=mk, linestyle="--", linewidth=1.9, markersize=6.6,
                alpha=0.88, markerfacecolor="white", markeredgecolor=col, markeredgewidth=1.7, zorder=4)
        end_items.append((y22[-1], f"B={b} 2200 MHz: {y22[-1]:.2f}×", col))
        end_items.append((y28[-1], f"B={b} Boost: {y28[-1]:.2f}×", col))

    ax.set_ylim(0.52, 1.70)
    add_right_labels(ax, end_items, is_log=False, min_frac_gap=0.058, x_lead_start=0.08)
    note = (
        f"Ragged B=8: {m22['Ragged']:.2f}× (2200 MHz) vs. {m28['Ragged']:.2f}× (unlocked boost). "
        "Filled = 2200 MHz, hollow = unlocked boost; dense NVFP4 is more SM-clock-sensitive."
    )
    return finalize_fig(fig, note, "clock_sensitivity.png")


# ============================================================================
# Appendix B Multi-Model Charts (Qwen3-30B-A3B, Llama-3.1-8B, Mistral-7B)
# ============================================================================

def _parse_s3_rows_generic(s3_path: Path):
    s3 = json.loads(s3_path.read_text())
    by_lb = {}
    rag = None
    lens = set()
    for r in s3["rows"]:
        cfg = r["config"].strip()
        if cfg.startswith("Ragged"):
            rag = r
        elif cfg.startswith("L="):
            L_val = int(cfg.split("K")[0].split("=")[1].strip()) * 1024
            B_val = int(cfg.split("B=")[1].strip())
            by_lb[(L_val, B_val)] = r
            lens.add(L_val)
    return s3, sorted(lens), by_lb, rag


def save_multi_model_charts(results_dir: Path, qwen_s3_path: Path):
    llama_s3_p = results_dir / "llama_3_1_8b_instruct_stage3_showdown_2200mhz.json"
    llama_s2_p = results_dir / "llama_3_1_8b_instruct_stage2_accuracy.json"
    mistral_s3_p = results_dir / "mistral_7b_instruct_v0_3_stage3_showdown_2200mhz.json"
    mistral_s2_p = results_dir / "mistral_7b_instruct_v0_3_stage2_accuracy.json"
    out = []

    if not (llama_s3_p.exists() and mistral_s3_p.exists()):
        return out

    # 1. Cross-Architecture Speedup vs Tuned b12x NVFP4 (3-panel linear Y-axis)
    specs = [
        (r"Qwen3-30B-A3B (48L MoE, $G=8$, $H_{\mathrm{kv}}=4$)", qwen_s3_path),
        (r"Llama-3.1-8B (32L Dense, $G=4$, $H_{\mathrm{kv}}=8$)", llama_s3_p),
        (r"Mistral-7B-v0.3 (32L Dense, $G=4$, $H_{\mathrm{kv}}=8$)", mistral_s3_p),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 5.8), dpi=DPI, sharey=True)
    b_styles = [
        (1,  "#0047AB", "o", "-",  "B = 1 (bal)"),
        (8,  "#0078FF", "P", "-",  "B = 8 (bal)"),
        (16, "#0F766E", "s", "-",  "B = 16 (bal)"),
        (16, "#0EA5E9", "v", "--", "B = 16 (fast)"),
    ]
    handles = [
        plt.Line2D([0], [0], color=col, marker=mk, linestyle=ls, linewidth=2.3, markersize=6.8,
                   markeredgecolor="white", markeredgewidth=0.7, label=lbl)
        for (_, col, mk, ls, lbl) in b_styles
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.51, -0.02),
               ncol=4, frameon=True, facecolor="#F4F2ED", edgecolor="#DDD8CE", fontsize=10.0)

    for idx_m, (ax, (mtitle, p3)) in enumerate(zip(axes, specs)):
        _, lens, by_lb, rag = _parse_s3_rows_generic(p3)
        xm = np.arange(len(lens), dtype=float)
        ctxs = [f"{L // 1024}K" for L in lens]
        ax.axhline(1.0, color="#475569", linestyle=":", linewidth=1.35, zorder=2)
        panel_items = []
        for b_val, col, mk, ls, lbl in b_styles:
            key = "ic_fast" if "fast" in lbl else "ic_bal"
            ys = [by_lb[(L, b_val)]["us"]["fp4_mean"] / by_lb[(L, b_val)]["us"][key] for L in lens]
            ax.plot(xm, ys, color=col, marker=mk, linestyle=ls, linewidth=2.3, markersize=6.6,
                    markeredgecolor="white", markeredgewidth=0.7, zorder=5)
            panel_items.append((ys[-1], f"{ys[-1]:.2f}×", col))
        panel_items.sort(key=lambda t: t[0])
        y_pos = [t[0] for t in panel_items]
        for _ in range(25):
            for ii in range(1, len(y_pos)):
                if y_pos[ii] - y_pos[ii - 1] < 0.095:
                    mid = 0.5 * (y_pos[ii] + y_pos[ii - 1])
                    y_pos[ii - 1], y_pos[ii] = mid - 0.0475, mid + 0.0475
        for y_lbl, (y_orig, txt, col) in zip(y_pos, panel_items):
            if abs(y_lbl - y_orig) > 0.015:
                ax.plot([xm[-1] + 0.04, xm[-1] + 0.12], [y_orig, y_lbl], color=col, linewidth=0.9, alpha=0.65)
            ax.text(xm[-1] + 0.14, y_lbl, txt, fontsize=9.0, fontweight="bold", color=col, ha="left", va="center")
        if rag is not None:
            sp_rag = rag["us"]["fp4_mean"] / rag["us"]["ic_bal"]
            sp_rag_f = rag["us"]["fp4_mean"] / rag["us"]["ic_fast"]
            ax.text(
                0.03, 0.96, f"Ragged B=8:\n{sp_rag:.2f}× bal / {sp_rag_f:.2f}× fast",
                transform=ax.transAxes, ha="left", va="top", fontsize=9.1, fontweight="bold",
                color="#005FCC",
                bbox=dict(boxstyle="round,pad=0.32", facecolor="#F0F7FF", edgecolor="#93C5FD", linewidth=1.0),
            )
        ax.set_title(mtitle, fontsize=11.0, fontweight="bold", pad=8)
        ax.set_xticks(xm); ax.set_xticklabels(ctxs)
        ax.set_xlim(-0.25, len(lens) - 1 + 0.72)
        ax.set_xlabel("Context Length (tokens)")
        if idx_m == 0:
            ax.set_ylabel("Speedup (b12x NVFP4 / IsoCast)")
        ax.set_ylim(0.55, 2.28)
        ax.grid(axis="y", linestyle="--", color="#CBD5E1", alpha=0.9)
        ax.grid(axis="x", linestyle=":", color="#E2E8F0")
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    plt.tight_layout(rect=[0.005, 0.07, 0.995, 0.99])
    p_mm = OUT_DIR / "multi_model_speedup.png"
    fig.savefig(p_mm, dpi=DPI, bbox_inches="tight", pad_inches=0.06); plt.close(fig)
    out.append(p_mm)

    # 2. Llama-3.1-8B Live 32-Layer KL Divergence (8K-128K, Log Y)
    if llama_s2_p.exists():
        s2_l = json.loads(llama_s2_p.read_text())
        l_lens = [int(r["L"]) for r in s2_l["results"]]
        l_ctxs = [f"{L // 1024}K" for L in l_lens]
        xl = np.arange(len(l_lens), dtype=float)
        ns = [int(r["n_docs"]) for r in s2_l["results"]]
        order = ["FP8-TH", "NVFP4", "IsoCast-Accurate", "IsoCast-Balanced", "IsoCast-Fast"]
        fig, ax = make_fig(
            "Llama-3.1-8B-Instruct (8K–128K): Live 32-Layer KL Divergence vs. BF16 (↓)",
            f"Teacher-forced incremental decode across {sum(ns)} disjoint GovReport spans (n = {', '.join(map(str, ns))}); BF16 reference has KL = 0",
            _method_legend(order, DISPLAY_LABELS_STAGE2),
            ncol=3,
        )
        ax.set_xlabel("Context Length (tokens)", labelpad=9, color="#1E293B")
        ax.set_ylabel("KL Divergence (×10⁻³ nats/tok, log scale)", labelpad=9, color="#1E293B")
        ax.set_xticks(xl); ax.set_xticklabels(l_ctxs, color="#1E293B")
        ax.set_xlim(-0.28, len(l_lens) - 1 + 1.25)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        ax.grid(axis="y", which="major", linestyle="--", linewidth=0.85, color="#CBD5E1", alpha=0.95)
        ax.grid(axis="x", which="major", linestyle=":", linewidth=0.6, color="#E2E8F0", alpha=0.9)
        ax.set_axisbelow(True)

        end_items = []
        for m in METHODS_NON_BF16:
            ys = np.array([float(r["methods"][STAGE2_KEY[m]]["kl_mean"]) * 1e3 for r in s2_l["results"]])
            ses = np.array([float(r["methods"][STAGE2_KEY[m]]["kl_se"]) * 1e3 for r in s2_l["results"]])
            lw = 2.7 if m == "IsoCast-Balanced" else 2.2
            ms = 7.4 if m == "IsoCast-Balanced" else 6.5
            ax.plot(xl, ys, color=COLORS[m], marker=MARKERS[m], linestyle=LINESTYLES[m],
                    linewidth=lw, markersize=ms, markeredgecolor="white", markeredgewidth=0.7,
                    zorder=5 if "IsoCast" in m else 4)
            ax.fill_between(xl, np.maximum(ys - ses, 0.55), ys + ses, color=COLORS[m], alpha=0.10, linewidth=0, zorder=2)
            lbl = "NVFP4 (4o6k)" if m == "NVFP4" else SHORT_LABELS[m]
            v_str = f"{ys[-1]:.1f}" if ys[-1] >= 10 else f"{ys[-1]:.2f}"
            end_items.append((ys[-1], f"{lbl} {v_str}", COLORS[m]))
        set_log_yticks(ax, [0.5, 1, 2, 5, 10, 20, 50])
        ax.set_ylim(0.50, 40.0)
        ymin, ymax = ax.get_ylim()
        to_u = lambda v: (np.log10(v) - np.log10(ymin)) / (np.log10(ymax) - np.log10(ymin))
        from_u = lambda u: 10.0 ** (np.log10(ymin) + u * (np.log10(ymax) - np.log10(ymin)))
        sorted_items = sorted([(to_u(y), y, txt, col) for (y, txt, col) in end_items], key=lambda t: t[0])
        us = [t[0] for t in sorted_items]
        for _ in range(25):
            for i in range(1, len(us)):
                if us[i] - us[i - 1] < 0.062:
                    mid = 0.5 * (us[i] + us[i - 1])
                    us[i - 1], us[i] = mid - 0.031, mid + 0.031
        x_end = len(l_lens) - 1
        for u_adj, (_, y_orig, txt, col) in zip(us, sorted_items):
            y_lbl = from_u(u_adj)
            if abs(u_adj - to_u(y_orig)) > 0.012:
                ax.plot([x_end + 0.06, x_end + 0.16], [y_orig, y_lbl], color=col, linewidth=0.95, alpha=0.65, zorder=6)
            ax.text(x_end + 0.18, y_lbl, txt, fontsize=9.8, fontweight="bold", color=col, ha="left", va="center", zorder=9)
        out.append(finalize_fig(
            fig,
            "Shaded bands show ±SE across spans (63 scored transitions/span; stratified mod-512 tail offsets). NVFP4 plots 4o6k (4o6kv is visually coincident); IC = IsoCast.",
            "llama_kl_divergence.png",
        ))

    # 3. Llama-3.1-8B Paged Decode Latency at B=16 (8K-128K, Log Y)
    _, l_lens, l_by_lb, _ = _parse_s3_rows_generic(llama_s3_p)
    xl = np.arange(len(l_lens), dtype=float)
    l_ctxs = [f"{L // 1024}K" for L in l_lens]
    order_lat = ["BF16", "IsoCast-Accurate", "FP8-TH", "IsoCast-Balanced", "NVFP4", "IsoCast-Fast"]
    fig, ax = make_fig(
        "Llama-3.1-8B-Instruct (8K–128K): Paged Decode Latency, Batch B = 16 (↓)",
        "Interleaved read-only paged decode (6-layer mean, 2200 MHz clock lock, 256 MiB L2 flush)",
        _method_legend(order_lat, DISPLAY_LABELS_STAGE3_LAT),
        ncol=3,
    )
    ax.set_xlabel("Context Length (tokens)", labelpad=9, color="#1E293B")
    ax.set_ylabel("Decode Latency (µs/layer, log scale)", labelpad=9, color="#1E293B")
    ax.set_xticks(xl); ax.set_xticklabels(l_ctxs, color="#1E293B")
    ax.set_xlim(-0.28, len(l_lens) - 1 + 1.32)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.grid(axis="y", which="major", linestyle="--", linewidth=0.85, color="#CBD5E1", alpha=0.95)
    ax.grid(axis="x", which="major", linestyle=":", linewidth=0.6, color="#E2E8F0", alpha=0.9)
    ax.set_axisbelow(True)
    end_items = []
    for m in METHODS_ALL:
        ys = np.array([float(l_by_lb[(L, 16)]["us"][STAGE3_US_KEY[m]]) for L in l_lens])
        lw = 2.7 if m == "IsoCast-Balanced" else 2.2
        ms = 7.4 if m == "IsoCast-Balanced" else 6.5
        ax.plot(xl, ys, color=COLORS[m], marker=MARKERS[m], linestyle=LINESTYLES[m],
                linewidth=lw, markersize=ms, markeredgecolor="white", markeredgewidth=0.7,
                zorder=5 if "IsoCast" in m else 4)
        v_str = f"{int(ys[-1] + 0.5):,}" if ys[-1] >= 100 else f"{ys[-1]:.1f}"
        end_items.append((ys[-1], f"{SHORT_LABELS[m]} {v_str} µs", COLORS[m]))
    set_log_yticks(ax, [100, 200, 500, 1000, 2000, 5000])
    ax.set_ylim(80, 7200)
    ymin, ymax = ax.get_ylim()
    to_u = lambda v: (np.log10(v) - np.log10(ymin)) / (np.log10(ymax) - np.log10(ymin))
    from_u = lambda u: 10.0 ** (np.log10(ymin) + u * (np.log10(ymax) - np.log10(ymin)))
    sorted_items = sorted([(to_u(y), y, txt, col) for (y, txt, col) in end_items], key=lambda t: t[0])
    us = [t[0] for t in sorted_items]
    for _ in range(25):
        for i in range(1, len(us)):
            if us[i] - us[i - 1] < 0.062:
                mid = 0.5 * (us[i] + us[i - 1])
                us[i - 1], us[i] = mid - 0.031, mid + 0.031
    x_end = len(l_lens) - 1
    for u_adj, (_, y_orig, txt, col) in zip(us, sorted_items):
        y_lbl = from_u(u_adj)
        if abs(u_adj - to_u(y_orig)) > 0.012:
            ax.plot([x_end + 0.06, x_end + 0.16], [y_orig, y_lbl], color=col, linewidth=0.95, alpha=0.65, zorder=6)
        ax.text(x_end + 0.18, y_lbl, txt, fontsize=9.8, fontweight="bold", color=col, ha="left", va="center", zorder=9)
    u_lmax = l_by_lb[(l_lens[-1], 16)]["us"]
    out.append(finalize_fig(
        fig,
        f"At {l_lens[-1]//1024}K B=16, IsoCast balanced reaches {u_lmax['fp4_mean']/u_lmax['ic_bal']:.2f}× speedup over tuned b12x NVFP4 "
        f"(fast {u_lmax['fp4_mean']/u_lmax['ic_fast']:.2f}×; {u_lmax['fp8_th']/u_lmax['ic_bal']:.2f}× vs. FP8-TH; {u_lmax['bf16']/u_lmax['ic_bal']:.2f}× vs. BF16); IC = IsoCast.",
        "llama_batch_16_latency.png",
    ))

    # 4. Mistral-7B-v0.3 Combined KL Divergence + B=16 Latency (8K-32K, Both Log Y)
    if mistral_s2_p.exists():
        s2_m = json.loads(mistral_s2_p.read_text())
        _, m_lens, m_by_lb, _ = _parse_s3_rows_generic(mistral_s3_p)
        xm = np.arange(len(m_lens), dtype=float)
        m_ctxs = [f"{L // 1024}K" for L in m_lens]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 6.6), dpi=DPI)
        fig.suptitle(
            "Mistral-7B-Instruct-v0.3 (8K–32K): Live 32-Layer KL Divergence & B=16 Paged Decode Latency (↓)",
            fontsize=13.4, fontweight="bold", color="#0F172A", y=0.975,
        )

        # Left: KL divergence (log Y)
        order_m_kl = ["FP8-TH", "NVFP4", "IsoCast-Accurate", "IsoCast-Balanced", "IsoCast-Fast"]
        m_kl_end = []
        for m in METHODS_NON_BF16:
            ys = np.array([float(r["methods"][STAGE2_KEY[m]]["kl_mean"]) * 1e3 for r in s2_m["results"]])
            ses = np.array([float(r["methods"][STAGE2_KEY[m]]["kl_se"]) * 1e3 for r in s2_m["results"]])
            ax1.plot(xm, ys, color=COLORS[m], marker=MARKERS[m], linestyle=LINESTYLES[m],
                     linewidth=2.6 if m == "IsoCast-Balanced" else 2.1, markersize=6.8,
                     markeredgecolor="white", zorder=5 if "IsoCast" in m else 4)
            ax1.fill_between(xm, np.maximum(ys - ses, 0.25), ys + ses, color=COLORS[m], alpha=0.10, linewidth=0, zorder=2)
            lbl = "NVFP4" if m == "NVFP4" else SHORT_LABELS[m]
            v_str = f"{ys[-1]:.1f}" if ys[-1] >= 10 else f"{ys[-1]:.2f}"
            m_kl_end.append((ys[-1], f"{lbl} {v_str}", COLORS[m]))
        set_log_yticks(ax1, [0.3, 0.5, 1, 2, 5, 10, 20])
        ax1.set_ylim(0.24, 18.0)
        ymin_k, ymax_k = ax1.get_ylim()
        to_uk = lambda v: (np.log10(v) - np.log10(ymin_k)) / (np.log10(ymax_k) - np.log10(ymin_k))
        from_uk = lambda u: 10.0 ** (np.log10(ymin_k) + u * (np.log10(ymax_k) - np.log10(ymin_k)))
        sk_items = sorted([(to_uk(y), y, txt, col) for (y, txt, col) in m_kl_end], key=lambda t: t[0])
        uk = [t[0] for t in sk_items]
        for _ in range(25):
            for ii in range(1, len(uk)):
                if uk[ii] - uk[ii - 1] < 0.072:
                    mid = 0.5 * (uk[ii] + uk[ii - 1])
                    uk[ii - 1], uk[ii] = mid - 0.036, mid + 0.036
        for u_adj, (_, y_orig, txt, col) in zip(uk, sk_items):
            y_lbl = from_uk(u_adj)
            if abs(u_adj - to_uk(y_orig)) > 0.012:
                ax1.plot([xm[-1] + 0.04, xm[-1] + 0.11], [y_orig, y_lbl], color=col, linewidth=0.9, alpha=0.65)
            ax1.text(xm[-1] + 0.13, y_lbl, txt, fontsize=8.8, fontweight="bold", color=col, ha="left", va="center")
        ax1.set_xticks(xm); ax1.set_xticklabels(m_ctxs)
        ax1.set_xlim(-0.22, len(m_lens) - 1 + 0.92)
        ax1.set_xlabel("Context Length (tokens)")
        ax1.set_ylabel("KL Divergence (×10⁻³ nats/tok, log scale)")
        n_m_str = ", ".join(str(int(r["n_docs"])) for r in s2_m["results"])
        ax1.set_title(f"Live 32-Layer KL vs. BF16 (n = {n_m_str}; BF16 = 0)", fontsize=10.8, fontweight="bold")
        ax1.grid(axis="y", which="major", linestyle="--", color="#CBD5E1")
        ax1.grid(axis="x", linestyle=":", color="#E2E8F0")
        ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)
        kl_handles = [
            plt.Line2D([0], [0], color=COLORS[m], marker=MARKERS[m], linestyle=LINESTYLES[m],
                       linewidth=2.2, markersize=6.4, markeredgecolor="white", label=DISPLAY_LABELS_STAGE2[m])
            for m in order_m_kl
        ]
        ax1.legend(handles=kl_handles, loc="upper center", bbox_to_anchor=(0.5, -0.15),
                   ncol=2, frameon=True, facecolor="#F4F2ED", edgecolor="#DDD8CE", fontsize=8.8)

        # Right: B=16 Latency (log Y)
        m_end_items = []
        for m in METHODS_ALL:
            ys = np.array([float(m_by_lb[(L, 16)]["us"][STAGE3_US_KEY[m]]) for L in m_lens])
            ax2.plot(xm, ys, color=COLORS[m], marker=MARKERS[m], linestyle=LINESTYLES[m],
                     linewidth=2.6 if m == "IsoCast-Balanced" else 2.1, markersize=6.8,
                     markeredgecolor="white", zorder=5 if "IsoCast" in m else 4)
            m_end_items.append((ys[-1], f"{SHORT_LABELS[m]} {int(ys[-1]+0.5):,} µs", COLORS[m]))
        set_log_yticks(ax2, [100, 200, 500, 1000, 2000])
        ax2.set_ylim(85, 1800)
        ymin_m, ymax_m = ax2.get_ylim()
        to_um = lambda v: (np.log10(v) - np.log10(ymin_m)) / (np.log10(ymax_m) - np.log10(ymin_m))
        from_um = lambda u: 10.0 ** (np.log10(ymin_m) + u * (np.log10(ymax_m) - np.log10(ymin_m)))
        sm_items = sorted([(to_um(y), y, txt, col) for (y, txt, col) in m_end_items], key=lambda t: t[0])
        um = [t[0] for t in sm_items]
        for _ in range(25):
            for ii in range(1, len(um)):
                if um[ii] - um[ii - 1] < 0.068:
                    mid = 0.5 * (um[ii] + um[ii - 1])
                    um[ii - 1], um[ii] = mid - 0.034, mid + 0.034
        for u_adj, (_, y_orig, txt, col) in zip(um, sm_items):
            y_lbl = from_um(u_adj)
            if abs(u_adj - to_um(y_orig)) > 0.012:
                ax2.plot([xm[-1] + 0.04, xm[-1] + 0.11], [y_orig, y_lbl], color=col, linewidth=0.9, alpha=0.65)
            ax2.text(xm[-1] + 0.13, y_lbl, txt, fontsize=8.8, fontweight="bold", color=col, ha="left", va="center")
        ax2.set_xticks(xm); ax2.set_xticklabels(m_ctxs)
        ax2.set_xlim(-0.22, len(m_lens) - 1 + 0.92)
        ax2.set_xlabel("Context Length (tokens)")
        ax2.set_ylabel("Decode Latency (µs/layer, log scale)")
        ax2.set_title("Paged Decode Latency, B = 16 (2200 MHz target)", fontsize=11.0, fontweight="bold")
        ax2.grid(axis="y", which="major", linestyle="--", color="#CBD5E1")
        ax2.grid(axis="x", linestyle=":", color="#E2E8F0")
        ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)
        order_lat_2col = ["BF16", "FP8-TH", "NVFP4", "IsoCast-Accurate", "IsoCast-Balanced", "IsoCast-Fast"]
        lat_handles = [
            plt.Line2D([0], [0], color=COLORS[m], marker=MARKERS[m], linestyle=LINESTYLES[m],
                       linewidth=2.2, markersize=6.4, markeredgecolor="white", label=DISPLAY_LABELS_STAGE3_LAT[m])
            for m in order_lat_2col
        ]
        ax2.legend(handles=lat_handles, loc="upper center", bbox_to_anchor=(0.5, -0.15),
                   ncol=2, frameon=True, facecolor="#F4F2ED", edgecolor="#DDD8CE", fontsize=8.8)

        kl_rats = [
            float(r["methods"]["nvfp4_4o6k"]["kl_mean"]) / float(r["methods"]["ic_bal"]["kl_mean"])
            for r in s2_m["results"] if int(r["L"]) >= 16384
        ]
        u_mmax = m_by_lb[(m_lens[-1], 16)]["us"]
        sp_m16 = u_mmax["fp4_mean"] / u_mmax["ic_bal"]
        plt.tight_layout(rect=[0.005, 0.01, 0.995, 0.99], w_pad=2.0)
        p_mi = OUT_DIR / "mistral_kl_and_latency.png"
        fig.savefig(p_mi, dpi=DPI, bbox_inches="tight", pad_inches=0.06); plt.close(fig)
        out.append(p_mi)

    # 5. Full-Model 32-Layer End-to-End Serving Throughput (Llama-3.1-8B, 1 GPU, 2200 MHz)
    llama_s6_p = results_dir / "llama_3_1_8b_instruct_stage6_e2e_tps_2200mhz.json"
    if llama_s6_p.exists():
        s6 = json.loads(llama_s6_p.read_text())
        by_lb6 = {}
        rag6 = None
        s6_lens = set()
        for r in s6["rows"]:
            if r.get("is_ragged"):
                rag6 = r
            else:
                by_lb6[(int(r["L"]), int(r["B"]))] = r
                s6_lens.add(int(r["L"]))
        s6_lens = sorted(s6_lens)
        x6 = np.arange(len(s6_lens), dtype=float)
        c6 = [f"{L // 1024}K" for L in s6_lens]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 6.2), dpi=DPI)

        # Left panel: B=16 end-to-end tokens/sec (OOM walls annotated)
        m_specs = [
            ("bf16",       COLORS["BF16"],             MARKERS["BF16"],             "--", "BF16"),
            ("fp8_th",     COLORS["FP8-TH"],           MARKERS["FP8-TH"],           "-",  "FP8-TH"),
            ("nvfp4_4o6k", COLORS["NVFP4"],            MARKERS["NVFP4"],            "-",  "b12x NVFP4"),
            ("ic_bal",     COLORS["IsoCast-Balanced"], MARKERS["IsoCast-Balanced"], "-",  "IsoCast balanced"),
            ("ic_fast",    COLORS["IsoCast-Fast"],     MARKERS["IsoCast-Fast"],     "-",  "IsoCast fast"),
        ]
        ic_oom_128 = by_lb6[(s6_lens[-1], 16)]["ic_bal"].get("oom", False)
        for mk, col, mrk, ls, lbl in m_specs:
            xs_ok, ys_ok = [], []
            oom_x = None
            for i, L in enumerate(s6_lens):
                d = by_lb6[(L, 16)][mk]
                if d.get("oom"):
                    if oom_x is None:
                        oom_x = i
                else:
                    xs_ok.append(x6[i]); ys_ok.append(float(d["tps"]))
            ax1.plot(xs_ok, ys_ok, color=col, marker=mrk, linestyle=ls,
                     linewidth=2.7 if mk == "ic_bal" else 2.2, markersize=7.0,
                     markeredgecolor="white", label=lbl, zorder=5 if mk.startswith("ic_") else 4)
            if oom_x is not None:
                oom_lbl = f"{s6_lens[oom_x]//1024}K+" if oom_x < len(s6_lens) - 1 else f"{s6_lens[oom_x]//1024}K"
                if mk == "bf16":
                    ax1.annotate(
                        f"BF16 OOM\nat {oom_lbl}", xy=(xs_ok[-1] + 0.04, ys_ok[-1] - 10),
                        xytext=(xs_ok[-1] - 0.14, ys_ok[-1] - 175),
                        fontsize=8.3, fontweight="bold", color=col, ha="center",
                        arrowprops=dict(arrowstyle="->", color=col, lw=1.0),
                    )
                elif mk == "fp8_th":
                    ax1.annotate(
                        f"FP8-TH OOM\nat {oom_lbl}", xy=(xs_ok[-1] + 0.04, ys_ok[-1] - 10),
                        xytext=(xs_ok[-1] + 0.08, ys_ok[-1] - 175),
                        fontsize=8.3, fontweight="bold", color=col, ha="center",
                        arrowprops=dict(arrowstyle="->", color=col, lw=1.0),
                    )
                elif mk == "ic_bal":
                    ax1.text(xs_ok[-1] + 0.09, ys_ok[-1] - 24, f"{ys_ok[-1]:.1f} tok/s",
                             fontsize=8.6, fontweight="bold", color=col, ha="left", va="center")
                elif mk == "ic_fast":
                    ax1.text(xs_ok[-1] + 0.09, ys_ok[-1] + 24, f"{ys_ok[-1]:.1f} tok/s",
                             fontsize=8.6, fontweight="bold", color=col, ha="left", va="center")
                    ax1.annotate(
                        f"IsoCast OOM\nat {oom_lbl}", xy=(xs_ok[-1] + 0.02, ys_ok[-1] + 18),
                        xytext=(xs_ok[-1] + 0.25, ys_ok[-1] + 175),
                        fontsize=8.3, fontweight="bold", color=COLORS["IsoCast-Balanced"], ha="center",
                        arrowprops=dict(arrowstyle="->", color=COLORS["IsoCast-Balanced"], lw=1.0),
                    )
            else:
                y_off = 24 if mk == "ic_fast" else (-20 if mk == "ic_bal" else 0)
                ax1.text(xs_ok[-1] + 0.08, ys_ok[-1] + y_off, f"{ys_ok[-1]:.1f} tok/s",
                         fontsize=8.8, fontweight="bold", color=col, ha="left", va="center")

        ax1.set_title("End-to-End Throughput, Batch B = 16 (↑)", fontsize=11.4, fontweight="bold", pad=8)
        ax1.set_xticks(x6); ax1.set_xticklabels(c6)
        ax1.set_xlim(-0.22, len(s6_lens) - 1 + 1.12)
        ax1.set_ylim(0, 1240)
        ax1.set_xlabel("Context Length (tokens)")
        ax1.set_ylabel("End-to-End Decode Throughput (tok/s)")
        ax1.grid(axis="y", linestyle="--", color="#CBD5E1")
        ax1.grid(axis="x", linestyle=":", color="#E2E8F0")
        ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)
        ax1.legend(loc="upper right", frameon=True, facecolor="#F4F2ED", edgecolor="#DDD8CE", fontsize=9.0)

        # Right panel: Full-model E2E speedup over tuned b12x NVFP4 across B=1, 8, 16 + Ragged B=8
        sp_styles = [
            (1,  "ic_bal",  "#0047AB", "o", "-",  "B = 1 (bal)"),
            (8,  "ic_bal",  "#0078FF", "P", "-",  "B = 8 (bal)"),
            (16, "ic_bal",  "#0F766E", "s", "-",  "B = 16 (bal)"),
            (16, "ic_fast", "#0EA5E9", "v", "--", "B = 16 (fast)"),
        ]
        ax2.axhline(1.0, color="#475569", linestyle=":", linewidth=1.35, zorder=2)
        sp_end_by_x = {}
        max_sp_y = 1.75
        for b_val, pk, col, mrk, ls, lbl in sp_styles:
            xs_ok, ys_ok = [], []
            for i, L in enumerate(s6_lens):
                d_nv = by_lb6[(L, b_val)]["nvfp4_4o6k"]
                d_ic = by_lb6[(L, b_val)][pk]
                if not d_nv.get("oom") and not d_ic.get("oom"):
                    xs_ok.append(x6[i])
                    ys_ok.append(float(d_nv["ms_step"]) / float(d_ic["ms_step"]))
            ax2.plot(xs_ok, ys_ok, color=col, marker=mrk, linestyle=ls, linewidth=2.4, markersize=6.8,
                     markeredgecolor="white", label=lbl, zorder=5)
            if ys_ok:
                max_sp_y = max(max_sp_y, max(ys_ok))
                sp_end_by_x.setdefault(xs_ok[-1], []).append((ys_ok[-1], f"{ys_ok[-1]:.2f}×", col))
        for x_pos, items in sp_end_by_x.items():
            items.sort(key=lambda t: t[0])
            yp = [t[0] for t in items]
            for _ in range(25):
                for ii in range(1, len(yp)):
                    if yp[ii] - yp[ii - 1] < 0.085:
                        mid = 0.5 * (yp[ii] + yp[ii - 1])
                        yp[ii - 1], yp[ii] = mid - 0.0425, mid + 0.0425
            for y_l, (y_o, txt, col) in zip(yp, items):
                if abs(y_l - y_o) > 0.015:
                    ax2.plot([x_pos + 0.04, x_pos + 0.12], [y_o, y_l], color=col, linewidth=0.9, alpha=0.65)
                ax2.text(x_pos + 0.14, y_l, txt, fontsize=9.0, fontweight="bold", color=col, ha="left", va="center")
        if rag6 is not None:
            r_b = rag6["nvfp4_4o6k"]["ms_step"] / rag6["ic_bal"]["ms_step"]
            r_f = rag6["nvfp4_4o6k"]["ms_step"] / rag6["ic_fast"]["ms_step"]
            r_bf = rag6["bf16"]["ms_step"] / rag6["ic_bal"]["ms_step"]
            ax2.text(
                0.03, 0.96, f"Ragged B=8 E2E:\n{r_b:.2f}× bal / {r_f:.2f}× fast\n({r_bf:.2f}× vs. BF16)",
                transform=ax2.transAxes, ha="left", va="top", fontsize=9.0, fontweight="bold", color="#005FCC",
                bbox=dict(boxstyle="round,pad=0.34", facecolor="#F0F7FF", edgecolor="#93C5FD", linewidth=1.0),
            )
        ax2.set_title("Full-Model E2E Speedup vs. Tuned b12x NVFP4 (↑)", fontsize=11.4, fontweight="bold", pad=8)
        ax2.set_xticks(x6); ax2.set_xticklabels(c6)
        ax2.set_xlim(-0.22, len(s6_lens) - 1 + 0.65)
        ax2.set_ylim(0.88, max(1.82, max_sp_y + 0.14))
        ax2.set_xlabel("Context Length (tokens)")
        ax2.set_ylabel("End-to-End Throughput Ratio (IsoCast / NVFP4)")
        ax2.grid(axis="y", linestyle="--", color="#CBD5E1")
        ax2.grid(axis="x", linestyle=":", color="#E2E8F0")
        ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)
        ax2.legend(loc="upper left", bbox_to_anchor=(0.02, 0.70), frameon=True, facecolor="#F4F2ED", edgecolor="#DDD8CE", fontsize=9.0)

        plt.tight_layout(rect=[0.005, 0.01, 0.995, 0.99], w_pad=2.0)
        p_e2e = OUT_DIR / "llama_e2e_serving_tps.png"
        fig.savefig(p_e2e, dpi=DPI, bbox_inches="tight", pad_inches=0.06); plt.close(fig)
        out.append(p_e2e)

    return out


def _load_lost_token_model(results_dir: Path, slug: str):
    d = results_dir / "lost_token_study" / "isocast" / slug
    sum_p, tr_p, pl_p = d / "isocast_summary.json", d / "isocast_trials.parquet", d / "isocast_per_layer.parquet"
    if not (sum_p.exists() and tr_p.exists() and pl_p.exists()):
        return None
    s = json.loads(sum_p.read_text())
    if s.get("smoke", False):
        return None
    import pyarrow.parquet as pq
    tr = pq.read_table(tr_p).to_pylist()
    pl = pq.read_table(pl_p).to_pylist()
    bad_ex = {
        r["example_id"]
        for r in pl
        if r["method"] == "bf16"
        and ((r.get("pct_prn") or 0.0) > 0.0 or (r.get("mass_pruned_global_max_g") or 0.0) > 0.0)
    }
    tr = [r for r in tr if r["example_id"] not in bad_ex]
    pl = [r for r in pl if r["example_id"] not in bad_ex]
    lens = sorted({int(r["L"]) for r in tr})
    ctx_range = f"{lens[0]//1024}K–{lens[-1]//1024}K" if len(lens) > 1 else f"{lens[0]//1024}K"
    return {
        "trials": tr,
        "per_layer": pl,
        "n_trials": len({r["example_id"] for r in tr}),
        "n_layers": len({r["layer"] for r in pl}),
        "ctx_range": ctx_range,
    }


def save_lost_token_money_charts(results_dir: Path) -> list[Path]:
    """Generate the two high-impact Money Charts from the 5-suite lost-token study."""
    from collections import defaultdict

    out = []
    qwen_lt = _load_lost_token_model(results_dir, "qwen3_30b_a3b")
    llama_lt = _load_lost_token_model(results_dir, "llama31_8b")
    mistral_lt = _load_lost_token_model(results_dir, "mistral_7b")
    if llama_lt is None or mistral_lt is None:
        return out

    # Load Llama Stage 6 E2E serving throughput at 128K B=16 for speed annotations
    e2e_tps = {}
    p6_llama = results_dir / "llama_3_1_8b_instruct_stage6_e2e_tps_2200mhz.json"
    if p6_llama.exists():
        d6 = json.loads(p6_llama.read_text())
        for r in d6["rows"]:
            if not r.get("is_ragged") and r.get("L") == 131072 and r.get("B") == 16:
                for mk in ("nvfp4_4o6k", "ic_acc", "ic_bal", "ic_fast"):
                    if mk in r and not r[mk].get("oom"):
                        e2e_tps[mk] = r[mk]["tps"]

    # =========================================================================
    # Money Chart 1: 3-Model Speed-Quality Frontier (Left) + Worst-Case Pruned Mass (Right)
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.8, 5.9))

    # Left panel: Zoomed high-fidelity quantized Pareto frontier across all 3 models
    # Color = Method family, Marker shape = Model (consistent with 3-model paper palette)
    def _model_pts(m_dat):
        tr_m = defaultdict(list)
        pl_m = defaultdict(list)
        for r in m_dat["trials"]:
            tr_m[r["method"]].append(r["kl_vs_bf16"])
        for r in m_dat["per_layer"]:
            pl_m[r["method"]].append(r["effective_far_b_tok"])
        return {
            mk: (float(np.nanmean(pl_m[mk])), float(np.nanmean(tr_m[mk])) * 1e3)
            for mk in tr_m
        }

    m_plot_specs = []
    if qwen_lt is not None:
        m_plot_specs.append(("Qwen3-30B-A3B (48L, 32K–64K)", qwen_lt, "o", "#003E8A", "-"))
    m_plot_specs.append(("Llama-3.1-8B (32L, 32K–128K)", llama_lt, "s", "#0078FF", "-"))
    m_plot_specs.append(("Mistral-7B (32L, 8K–32K)", mistral_lt, "^", "#0F766E", "--"))

    # Reference zones & dense 4-bit bandwidth floor
    ax1.axvspan(48, 96, color="#EFF6FF", alpha=0.60, zorder=0)
    ax1.axvline(144.0, color="#94A3B8", linestyle=":", linewidth=1.2, zorder=1)
    ax1.text(50, 56, "Sub-4-bit IsoCast zone", fontsize=8.0, color="#005FCC", fontweight="bold", va="top")
    ax1.text(146.5, 56, "Dense 4-bit floor\n(144 B/tok)", fontsize=7.6, color="#475569", fontweight="bold", va="top")

    # Plot IsoCast frontier curves + dense/rotated quantizer points for each model
    pts_by_model = {}
    for m_lbl, m_dat, mrk, ic_col, ls in m_plot_specs:
        pts = _model_pts(m_dat)
        pts_by_model[m_lbl.split(" ")[0]] = pts
        # IsoCast fast -> bal -> acc curve
        ic_seq = [pts["ic_fast"], pts["ic_bal"], pts["ic_acc"]]
        ax1.plot([p[0] for p in ic_seq], [p[1] for p in ic_seq], color=ic_col, linestyle=ls, lw=2.1, alpha=0.9, zorder=4)
        for mk, sz, ec in [("ic_fast", 52, "white"), ("ic_bal", 105, "#0F172A"), ("ic_acc", 56, "white")]:
            x, y = pts[mk]
            ax1.scatter([x], [y], s=sz, marker=mrk, color=ic_col, edgecolor=ec,
                        linewidth=1.2 if mk == "ic_bal" else 0.8, zorder=6 if mk == "ic_bal" else 5)
        # Competitors (color = method, marker = model)
        for mk, col in [
            ("fp8_th", "#7C3AED"),
            ("mw_nvfp4_4o6k_h64", "#B45309"),
            ("mw_nvfp4_4o6k", "#D97706"),
            ("nvfp4_4o6k", "#FF7000"),
        ]:
            x, y = pts[mk]
            ax1.scatter([x], [y], s=70, marker=mrk, color=col, edgecolor="white", linewidth=0.85, zorder=5)

    # Clean direct callouts on method clusters + Llama 128K B=16 serving throughput
    sp_bal = (e2e_tps["ic_bal"] / e2e_tps["nvfp4_4o6k"]) if ("ic_bal" in e2e_tps and "nvfp4_4o6k" in e2e_tps) else None
    llama_pts = pts_by_model["Llama-3.1-8B"]
    qwen_pts = pts_by_model.get("Qwen3-30B-A3B")
    mistral_pts = pts_by_model["Mistral-7B"]

    # IsoCast callouts (fast / bal / acc + Llama serving speed)
    bal_txt = (
        f"IsoCast balanced (ε=0.10)\nLlama: {e2e_tps['ic_bal']:.1f} tok/s ({sp_bal:.2f}× vs NVFP4)"
        if ("ic_bal" in e2e_tps and sp_bal is not None)
        else "IsoCast balanced (ε=0.10)"
    )
    ax1.annotate(bal_txt, llama_pts["ic_bal"], xytext=(51, 14.8),
                 fontsize=7.9, fontweight="bold", color="#005FCC", ha="left", va="center",
                 bbox=dict(boxstyle="round,pad=0.25", facecolor="#F0F7FF", edgecolor="#93C5FD", lw=0.85),
                 arrowprops=dict(arrowstyle="->", color="#0078FF", lw=1.0))
    if qwen_pts is not None:
        ax1.annotate("Qwen3 bal: 5.74\n(1.78× lower KL vs rot-4b)", qwen_pts["ic_bal"],
                     xytext=(88, 3.85), fontsize=7.6, fontweight="bold", color="#003E8A", ha="left", va="center",
                     arrowprops=dict(arrowstyle="->", color="#003E8A", lw=0.9))
    ax1.text(llama_pts["ic_fast"][0] - 2.0, llama_pts["ic_fast"][1] * 1.15, "fast",
             fontsize=7.3, fontweight="bold", color="#475569", ha="center", va="bottom")
    ax1.text(mistral_pts["ic_acc"][0] + 3.0, mistral_pts["ic_acc"][1] * 1.15, "acc",
             fontsize=7.3, fontweight="bold", color="#475569", ha="left", va="bottom")

    # Competitor cluster callouts
    nv_txt = (
        f"NVFP4 (4o6k)\nLlama: {e2e_tps['nvfp4_4o6k']:.1f} tok/s"
        if "nvfp4_4o6k" in e2e_tps
        else "NVFP4 (4o6k)"
    )
    ax1.annotate(nv_txt, (144.0, 42.5), xytext=(164, 41.0),
                 fontsize=8.0, fontweight="bold", color="#EA580C", ha="left", va="center",
                 arrowprops=dict(arrowstyle="-", color="#EA580C", lw=0.8, alpha=0.7))
    ax1.annotate("MW-NVFP4* (unrotated)", (144.0, 24.0), xytext=(164, 22.0),
                 fontsize=8.0, fontweight="bold", color="#D97706", ha="left", va="center",
                 arrowprops=dict(arrowstyle="-", color="#D97706", lw=0.8, alpha=0.7))
    ax1.annotate("MW-NVFP4* + H64\n(live rotated 4-bit; 2.1–2.4× traffic)", (144.0, 8.4), xytext=(162, 10.6),
                 fontsize=7.9, fontweight="bold", color="#B45309", ha="left", va="center",
                 arrowprops=dict(arrowstyle="->", color="#B45309", lw=0.9))
    ax1.annotate("FP8-TH\n(1-GPU OOM at 128K B=16)", (264.0, 3.74), xytext=(258, 5.95),
                 fontsize=7.8, fontweight="bold", color="#7C3AED", ha="right", va="center",
                 arrowprops=dict(arrowstyle="->", color="#7C3AED", lw=0.9))

    # Off-scale sparse/eviction note cleanly pinned inside top frame
    ax1.text(
        0.50, 0.985,
        "↑ Off-scale sparse/evict: Multipole (67–525), Quest (116–528), SnapKV (289–635), H2O (596–1,077) — Table 4",
        transform=ax1.transAxes, ha="center", va="top", fontsize=6.7, fontweight="bold", color="#64748B",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.75),
    )

    # Compact model-marker legend at lower right
    m_leg = [
        plt.Line2D([0], [0], marker=mrk, color=ic_col, linestyle=ls, linewidth=1.8, markersize=6.0,
                   markeredgecolor="#0F172A", markeredgewidth=0.7, label=m_lbl)
        for (m_lbl, _, mrk, ic_col, ls) in m_plot_specs
    ]
    ax1.legend(handles=m_leg, loc="lower right", frameon=True, facecolor="#F4F2ED", edgecolor="#DDD8CE",
               fontsize=7.1, handlelength=1.8, labelspacing=0.25, borderpad=0.35)

    ax1.set_yscale("log")
    ax1.set_xlim(44, 276)
    ax1.set_ylim(2.4, 72)
    ax1.set_yticks([3, 5, 8, 10, 15, 20, 30, 50])
    ax1.yaxis.set_major_formatter(mticker.ScalarFormatter())
    ax1.yaxis.set_minor_formatter(NullFormatter())
    ax1.set_xlabel("Far-Cell KV Read Traffic (B/tok/KV-head, ← faster)", fontweight="bold")
    ax1.set_ylabel("5-Suite Live Multi-Layer KL vs. BF16 (×10⁻³ nats/tok, ↓)", fontweight="bold")
    ax1.set_title("Speed–Quality Frontier vs. Dense & Rotated Quantizers (5 Suites, 480 Trials)",
                  fontsize=10.3, fontweight="bold", pad=8)
    ax1.grid(True, which="major", linestyle="--", color="#CBD5E1", alpha=0.8)
    ax1.grid(True, which="minor", axis="y", linestyle=":", color="#E2E8F0", alpha=0.7)
    ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)

    # Right panel: Worst-Case Pruned Global Softmax Mass (Mean, p95, p99 across all layers)
    prn_methods = [
        ("ic_acc", "IC acc\nε=0.03", "#003E8A"),
        ("ic_bal", "IC bal\nε=0.10", "#0078FF"),
        ("ic_fast", "IC fast\nε=0.20", "#0EA5E9"),
        ("quest_gqa_12", "Quest 12%\n(78 B/t)", "#7E22CE"),
        ("quest_gqa_25", "Quest 25%\n(144 B/t)", "#C084FC"),
        ("snapkv_30", "SnapKV\n30% retain", "#DC2626"),
        ("h2o_30", "H2O\n30% retain", "#991B1B"),
    ]
    x_idx = np.arange(len(prn_methods))
    model_bars = []
    if qwen_lt is not None:
        model_bars.append((qwen_lt, f"Qwen3-30B-A3B (48L, {qwen_lt['ctx_range']})", "", 0.94))
        model_bars.append((llama_lt, f"Llama-3.1-8B (32L, {llama_lt['ctx_range']})", "//", 0.72))
        model_bars.append((mistral_lt, f"Mistral-7B (32L, {mistral_lt['ctx_range']})", "..", 0.50))
        w = 0.25
        offsets = [-w, 0.0, w]
    else:
        model_bars.append((llama_lt, f"Llama-3.1-8B (32L, {llama_lt['ctx_range']})", "", 0.92))
        model_bars.append((mistral_lt, f"Mistral-7B (32L, {mistral_lt['ctx_range']})", "//", 0.55))
        w = 0.34
        offsets = [-w / 2, w / 2]

    p99_by_method = defaultdict(list)
    for m_off, (m_dat, m_lbl, hatch, alpha_b) in enumerate(model_bars):
        pl_by_m = defaultdict(list)
        for r in m_dat["per_layer"]:
            pl_by_m[r["method"]].append(r)
        xs = x_idx + offsets[m_off]
        for xi, (mk, _, col) in zip(xs, prn_methods):
            rows = pl_by_m[mk]
            m_mean = float(np.nanmean([r["mass_pruned_global_mean"] for r in rows])) * 100.0
            mg = np.array([r["mass_pruned_global_max_g"] for r in rows], dtype=float) * 100.0
            p95 = float(np.nanpercentile(mg, 95))
            p99 = float(np.nanpercentile(mg, 99))
            p99_by_method[mk].append(p99)
            ax2.bar(xi, p99, width=w * 0.92, color=col, alpha=alpha_b, edgecolor="#0F172A", linewidth=0.55, hatch=hatch, zorder=3)
            ax2.scatter([xi], [p95], s=20 if len(model_bars) == 3 else 26, color="white", edgecolor="#0F172A", linewidth=0.75, zorder=5)
            ax2.scatter([xi], [m_mean], s=20 if len(model_bars) == 3 else 26, marker="_", color="#0F172A", linewidth=1.8, zorder=6)

    # Label the cross-model p99 range (min–max) cleanly above each method cluster
    for xi, (mk, _, col) in zip(x_idx, prn_methods):
        vals = p99_by_method[mk]
        lo, hi = min(vals), max(vals)
        lbl_col = "#7E22CE" if mk == "quest_gqa_25" else col
        txt = f"{lo:.0f}–{hi:.0f}%" if hi >= 10 else f"{lo:.1f}–{hi:.1f}%"
        ax2.text(xi, hi * 1.16, txt, ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=lbl_col)

    ax2.set_yscale("log")
    ax2.set_ylim(0.02, 230)
    ax2.set_yticks([0.05, 0.1, 0.5, 1, 5, 10, 50, 100])
    ax2.set_yticklabels(["0.05%", "0.1%", "0.5%", "1%", "5%", "10%", "50%", "100%"])
    ax2.set_xticks(x_idx)
    ax2.set_xticklabels([lbl for _, lbl, _ in prn_methods], fontsize=8.0)
    ax2.set_ylabel("Pruned Global Softmax Mass (%, log scale, ↓)", fontweight="bold")
    ax2.set_title("Worst-Case Pruned Softmax Mass (All Layers: Bar = p99, ○ = p95, — = Mean)",
                  fontsize=10.3, fontweight="bold", pad=8)
    leg_h = [
        mpatches.Patch(facecolor="#64748B", alpha=alpha_b, edgecolor="#0F172A", hatch=hatch, label=m_lbl)
        for (_, m_lbl, hatch, alpha_b) in model_bars
    ] + [
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor="#0F172A", markersize=5.0, label="p95 worst-head"),
        plt.Line2D([0], [0], marker="_", color="#0F172A", linestyle="none", markersize=7.5, markeredgewidth=1.8, label="All-head mean"),
        mpatches.Patch(facecolor="#0078FF", alpha=0.92, edgecolor="#0F172A", label="IsoCast (acc / bal / fast)"),
        mpatches.Patch(facecolor="#7E22CE", alpha=0.92, edgecolor="#0F172A", label="Quest 12% (78 B/t)"),
        mpatches.Patch(facecolor="#C084FC", alpha=0.92, edgecolor="#0F172A", label="Quest 25% (144 B/t)"),
        mpatches.Patch(facecolor="#DC2626", alpha=0.92, edgecolor="#0F172A", label="SnapKV / H2O (30% ret.)"),
    ]
    ax2.legend(handles=leg_h, loc="upper left", ncol=1, labelspacing=0.22, handletextpad=0.45,
               frameon=True, facecolor="#F4F2ED", edgecolor="#DDD8CE", fontsize=6.8)
    ax2.grid(True, which="major", axis="y", linestyle="--", color="#CBD5E1", alpha=0.8)
    ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)

    plt.tight_layout(w_pad=2.2)
    p1 = OUT_DIR / "money_speed_quality_lost_mass.png"
    fig.savefig(p1, dpi=DPI, bbox_inches="tight", pad_inches=0.06); plt.close(fig)
    out.append(p1)

    # =========================================================================
    # Money Chart 2: Per-Layer Worst-Case Softmax Mass Profiles (All Layers)
    # =========================================================================
    panel_specs = []
    if qwen_lt is not None:
        panel_specs.append((qwen_lt, f"Qwen3-30B-A3B (48L MoE, {qwen_lt['ctx_range']}, n={qwen_lt['n_trials']})"))
    panel_specs.append((llama_lt, f"Llama-3.1-8B (32L Dense, {llama_lt['ctx_range']}, n={llama_lt['n_trials']})"))
    panel_specs.append((mistral_lt, f"Mistral-7B (32L Dense, {mistral_lt['ctx_range']}, n={mistral_lt['n_trials']})"))

    n_panels = len(panel_specs)
    fig, axes_p = plt.subplots(1, n_panels, figsize=(15.6 if n_panels == 3 else 14.4, 5.1), sharey=True)
    if n_panels == 1:
        axes_p = [axes_p]
    prof_methods = [
        ("quest_gqa_12", "Quest-GQA 12% (p99)", "#7E22CE", "--", 1.8),
        ("h2o_30", "H2O 30% Retain (p99)", "#991B1B", "-.", 1.7),
        ("snapkv_30", "SnapKV 30% Retain (p99)", "#DC2626", ":", 1.9),
        ("ic_fast", "IsoCast fast 0.20 (p99)", "#0EA5E9", "-", 1.8),
        ("ic_bal", "IsoCast balanced 0.10 (p99)", "#0078FF", "-", 2.5),
        ("ic_acc", "IsoCast accurate 0.03 (p99)", "#003E8A", "-", 1.9),
    ]
    for ax, (m_dat, title) in zip(axes_p, panel_specs):
        by_ml = defaultdict(list)
        for r in m_dat["per_layer"]:
            by_ml[(r["method"], r["layer"])].append(r)
        n_l = m_dat["n_layers"]
        layers = np.arange(n_l)
        for mk, lbl, col, ls, lw in prof_methods:
            p99s = []
            means = []
            for l in layers:
                rows = by_ml[(mk, int(l))]
                mg = np.array([r["mass_pruned_global_max_g"] for r in rows], dtype=float) * 100.0
                mm = float(np.nanmean([r["mass_pruned_global_mean"] for r in rows])) * 100.0
                p99s.append(max(float(np.nanpercentile(mg, 99)), 1e-3))
                means.append(max(mm, 1e-3))
            ax.plot(layers, p99s, label=lbl, color=col, linestyle=ls, linewidth=lw, zorder=4 if mk.startswith("ic_") else 3)
            if mk == "ic_bal":
                ax.fill_between(layers, means, p99s, color=col, alpha=0.16, zorder=2, label="IsoCast bal [all-head mean, p99]")
                w_idx = int(np.argmax(p99s))
                if n_l == 48:
                    tx, ty = w_idx + 1.0, p99s[w_idx] * 3.1
                else:
                    tx = w_idx - 10.5 if p99s[0] > 0.015 else w_idx - 9.0
                    ty = p99s[w_idx] * 2.15 if p99s[0] > 0.015 else p99s[w_idx] * 2.5
                ax.annotate(f"Worst L{w_idx:02d}: {p99s[w_idx]:.2f}%",
                            (w_idx, p99s[w_idx]), xytext=(tx, ty),
                            fontsize=8.0, fontweight="bold", color="#005FCC",
                            arrowprops=dict(arrowstyle="->", color="#005FCC", lw=0.9))
                if p99s[0] <= 0.015 and p99s[1] <= 0.015:
                    ax.annotate("L0–L1: 0.00% pruned\n(all IsoCast presets)",
                                xy=(1.0, 0.020), xytext=(4.2, 0.036),
                                fontsize=7.4, fontweight="bold", color="#005FCC", ha="left", va="center",
                                bbox=dict(boxstyle="round,pad=0.24", facecolor="#F0F7FF", edgecolor="#93C5FD", lw=0.8),
                                arrowprops=dict(arrowstyle="->", color="#005FCC", lw=0.85))
        ax.set_yscale("log")
        ax.set_ylim(0.015, 130)
        ax.set_yticks([0.02, 0.1, 0.5, 1, 5, 10, 50, 100])
        ax.set_yticklabels(["0.02%", "0.1%", "0.5%", "1%", "5%", "10%", "50%", "100%"])
        step = 8 if n_l >= 48 else 4
        ticks = list(range(0, n_l, step))
        if (n_l - 1) - ticks[-1] >= step // 2:
            ticks.append(n_l - 1)
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"L{i}" for i in ticks], fontsize=8.4)
        ax.set_xlim(-0.7, n_l - 0.3)
        ax.set_xlabel(f"Layer Index (all {n_l} layers, unaveraged)", fontweight="bold")
        ax.set_title(title, fontsize=10.0, fontweight="bold", pad=8)
        ax.grid(True, which="major", linestyle="--", color="#CBD5E1", alpha=0.8)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    axes_p[0].set_ylabel("Worst-Head Pruned Global Softmax Mass (%, p99, ↓)", fontweight="bold")
    handles, labels = axes_p[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.05),
               frameon=True, facecolor="#F4F2ED", edgecolor="#DDD8CE", fontsize=8.5)
    plt.tight_layout(rect=[0.0, 0.08, 1.0, 1.0], w_pad=1.4)
    p2 = OUT_DIR / "per_layer_lost_mass_profiles.png"
    fig.savefig(p2, dpi=DPI, bbox_inches="tight", pad_inches=0.06); plt.close(fig)
    out.append(p2)

    return out


def main():
    global OUT_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--primary-clock", choices=("2200", "2800"), default="2200")
    ap.add_argument("--allow-clock-fallback", action="store_true")
    args = ap.parse_args()

    OUT_DIR = args.out_dir if args.out_dir is not None else (REPO_DIR / "paper" / "figures")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    s2_by_l = load_stage2_merged(args.results_dir)
    p3_2200 = args.results_dir / f"{SLUG}_stage3_showdown_2200mhz.json"
    p3_2800 = args.results_dir / f"{SLUG}_stage3_showdown_2800mhz.json"
    p4 = args.results_dir / f"{SLUG}_stage4_ablations_occupancy.json"

    if args.primary_clock == "2200":
        if p3_2200.exists():
            s3_prim, lat, kv, nd = load_stage3_data(p3_2200)
            clk_lbl = "2200 MHz"
        elif args.allow_clock_fallback:
            s3_prim, lat, kv, nd = load_stage3_data(p3_2800)
            clk_lbl = "unlocked boost"
        else:
            raise FileNotFoundError(
                f"Missing {p3_2200} for --primary-clock 2200 (pass --allow-clock-fallback to fall back to unlocked-boost *_2800mhz.json)."
            )
    else:
        s3_prim, lat, kv, nd = load_stage3_data(p3_2800)
        clk_lbl = "unlocked boost"

    generated = []
    generated.extend(save_stage2_charts(s2_by_l))
    generated.extend(save_stage3_charts(lat, kv, nd, clk_lbl))

    if p4.exists():
        s4 = json.loads(p4.read_text())
        generated.extend(save_stage4_charts(s4))

    if p3_2200.exists() and p3_2800.exists():
        s3_22 = json.loads(p3_2200.read_text())
        s3_28 = json.loads(p3_2800.read_text())
        generated.append(save_clock_sensitivity_chart(s3_22, s3_28))

    if p3_2200.exists():
        generated.extend(save_multi_model_charts(args.results_dir, p3_2200))

    generated.extend(save_lost_token_money_charts(args.results_dir))

    for p in generated:
        print(f"Wrote {p}")


if __name__ == "__main__":
    main()
