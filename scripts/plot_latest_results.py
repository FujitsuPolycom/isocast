"""
Generate standalone publication-quality comparison charts directly from the
Qwen3-30B-A3B-Instruct-2507 JSON results under results/.

Zero hardcoded data arrays — every point is read deterministically from raw JSONs:
  - Stage 2 live accuracy (auto-merges 128K/256K n=6 override if present)
  - Stage 3 paged decode (2200 MHz primary + 2800 MHz comparison if present)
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
import matplotlib.pyplot as plt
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
    fig.suptitle(title, fontsize=13.6, fontweight="bold", color="#0F172A", y=0.968)
    fig.text(0.5, 0.920, subtitle, ha="center", va="center", fontsize=10.0, color="#475569")

    if legend_items:
        handles, labels = [], []
        for col, marker, ls, lbl in legend_items:
            handles.append(
                plt.Line2D(
                    [0], [0], color=col, marker=marker, linestyle=ls,
                    linewidth=2.4, markersize=7.2 if marker else 0,
                    markeredgecolor="white", markeredgewidth=0.7,
                )
            )
            labels.append(lbl)

        fig.legend(
            handles, labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.880),
            ncol=ncol,
            frameon=True,
            facecolor="#F4F2ED",
            edgecolor="#DDD8CE",
            framealpha=0.98,
            columnspacing=1.5,
            handlelength=2.2,
            handletextpad=0.6,
            borderpad=0.45,
        )
    return fig, ax


def finalize_fig(fig, note: str, filename: str, top_rect: float = 0.775):
    fig.text(0.5, 0.022, note, ha="center", va="center", fontsize=9.4, color="#475569")
    plt.tight_layout(rect=[0.012, 0.048, 0.988, top_rect])
    out_path = OUT_DIR / filename
    fig.savefig(out_path, dpi=DPI)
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
    kl_note = "Shaded bands show ±SE across spans (63 scored transitions/span; stratified mod-512 tail offsets). Lower is better."
    if band_clamped:
        kl_note = f"Shaded bands show ±SE (lower band clamped at {kl_floor*1.05:.2f} for log scale; 63 scored transitions/span). Lower is better."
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
    out.append(finalize_fig(fig, "Shaded bands show ±SE clipped at 100% (63 scored transitions/span; stratified mod-512 tail offsets). Higher is better.", "top1_agreement.png"))

    # 3. Delta PPL (Linear Y)
    fig, ax = make_fig(
        "Qwen3-30B-A3B (8K–256K): Live 48-Layer Perplexity Shift vs. BF16 (→ 0)",
        f"Teacher-forced incremental decode across {tot_spans} disjoint spans (n = {n_str})",
        _method_legend(order_all, DISPLAY_LABELS_STAGE2, no_marker_for=("BF16",)),
        ncol=3,
    )
    style_axes(ax, "Perplexity Shift ΔPPL = PPL(method) − PPL(BF16)", right_pad=1.35)
    draw_ref_line(ax, 0.0, color=COLORS["BF16"], linestyle="--", linewidth=1.4, alpha=0.85)
    jitters = {"FP8-TH": -0.072, "NVFP4": -0.036, "IsoCast-Accurate": 0.0, "IsoCast-Balanced": 0.036, "IsoCast-Fast": 0.072}
    end_items = []
    for m in METHODS_NON_BF16:
        ys = np.array(dp_mean[m])
        ses = np.array(dp_se[m])
        lw = 2.6 if m == "IsoCast-Balanced" else 2.0
        ms = 7.2 if m == "IsoCast-Balanced" else 6.2
        ax.errorbar(X + jitters[m], ys, yerr=ses, color=COLORS[m], marker=MARKERS[m], linestyle=LINESTYLES[m],
                    linewidth=lw, markersize=ms, markeredgecolor="white", markeredgewidth=0.7,
                    elinewidth=1.1, capsize=3.0, alpha=0.92, zorder=5 if "IsoCast" in m else 4)
        v_end = ys[-1]
        v_str = "0.00" if abs(round(v_end, 2)) == 0.0 else f"{v_end:+.2f}"
        lbl = "NVFP4 (4o6k)" if m == "NVFP4" else SHORT_LABELS[m]
        end_items.append((v_end, f"{lbl} {v_str}", COLORS[m]))
    all_lo = min(float(np.min(np.array(dp_mean[m]) - np.array(dp_se[m]))) for m in METHODS_NON_BF16)
    all_hi = max(float(np.max(np.array(dp_mean[m]) + np.array(dp_se[m]))) for m in METHODS_NON_BF16)
    pad = max(0.035, 0.12 * (all_hi - all_lo))
    ax.set_ylim(all_lo - pad, all_hi + pad)
    add_right_labels(ax, end_items, is_log=False, min_frac_gap=0.065, x_lead_start=0.13)
    out.append(finalize_fig(fig, "Vertical bars show ±SE across spans (slightly jittered horizontally); NVFP4 shows 4o6k scaling.", "delta_ppl.png"))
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
        note = (
            "Stratified mod-512 tail offsets with distinct physical KV pages per slot; static config locked on layer 0."
            if n_docs_256k == batch else
            f"Stratified mod-512 tail offsets ({n_docs_256k} distinct source documents at 256K, shuffled physical KV pages per slot)."
        )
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
            draw_ref_line(ax, KV_LIMIT_1GPU, color="#7C3AED", linestyle=":", linewidth=1.7, alpha=0.9)
            ax.text(-0.22, KV_LIMIT_1GPU * 1.09, f"1-GPU KV budget ({KV_LIMIT_1GPU:.1f} GiB)",
                    fontsize=9.4, color="#6D28D9", fontweight="bold", zorder=6)
            draw_ref_line(ax, KV_LIMIT_2GPU, color="#BE123C", linestyle=":", linewidth=1.7, alpha=0.9)
            ax.text(-0.22, KV_LIMIT_2GPU * 1.09, f"2-GPU KV budget ({KV_LIMIT_2GPU:.1f} GiB)",
                    fontsize=9.4, color="#9F1239", fontweight="bold", zorder=6)

        add_right_labels(ax, end_items, is_log=True, min_frac_gap=0.056)
        note = (
            "Extrapolated from single-layer paged KV pools (48 × per-layer KV + 1 × decode workspace). Lower is better."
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
    fig.suptitle("IsoCast Internal Diagnostics (Qwen3-30B-A3B, B=8): Tier Occupancy & HBM Read Traffic",
                 fontsize=14.5, fontweight="bold", color="#0F172A", y=0.975)

    # Left panel: stacked bar of %Prn / %Mo / %T1 / %T2 for balanced (eps=0.10)
    prn = np.array([occ_by_lp[(L, "ic_bal")]["p_prn"] for L in CONTEXT_LENS])
    mo  = np.array([occ_by_lp[(L, "ic_bal")]["p_mo"]  for L in CONTEXT_LENS])
    t1  = np.array([occ_by_lp[(L, "ic_bal")]["p_t1"]  for L in CONTEXT_LENS])
    t2  = np.array([occ_by_lp[(L, "ic_bal")]["p_t2"]  for L in CONTEXT_LENS])
    w = 0.62
    ax1.bar(X, prn, w, label="Prune (44.2 B/tok)", color="#94A3B8")
    ax1.bar(X, mo,  w, bottom=prn, label="Monopole (52.2 B/tok)", color="#93C5FD")
    ax1.bar(X, t1,  w, bottom=prn + mo, label="Tier-1 (118.2 B/tok)", color="#0078FF")
    ax1.bar(X, t2,  w, bottom=prn + mo + t1, label="Tier-2 (184.2 B/tok)", color="#FF7000")
    for i in range(len(CONTEXTS)):
        if prn[i] >= 12:
            ax1.text(X[i], prn[i] / 2, f"{prn[i]:.0f}%", ha="center", va="center", fontsize=9.2, fontweight="bold", color="white")
        if mo[i] >= 12:
            ax1.text(X[i], prn[i] + mo[i] / 2, f"{mo[i]:.0f}%", ha="center", va="center", fontsize=9.2, fontweight="bold", color="#0F172A")
        if t1[i] >= 12:
            ax1.text(X[i], prn[i] + mo[i] + t1[i] / 2, f"{t1[i]:.0f}%", ha="center", va="center", fontsize=9.2, fontweight="bold", color="white")
        if t2[i] >= 8:
            ax1.text(X[i], prn[i] + mo[i] + t1[i] + t2[i] / 2, f"{t2[i]:.0f}%", ha="center", va="center", fontsize=8.8, fontweight="bold", color="#0F172A")
    ax1.set_title("Tier Occupancy (IsoCast balanced, ε = 0.10)", fontsize=12.2, fontweight="bold", pad=10)
    ax1.set_xticks(X); ax1.set_xticklabels(CONTEXTS)
    ax1.set_xlabel("Context Length (tokens)")
    ax1.set_ylabel("Share of Far Cells (%)")
    ax1.set_ylim(0, 108)
    ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=True, facecolor="#F4F2ED", fontsize=9.6)

    # Right panel: effective total read B/tok vs NVFP4 & FP8-TH
    end_bw = []
    for pname, col, mk, lbl in [
        ("ic_acc",  COLORS["IsoCast-Accurate"], "o", "IsoCast accurate (ε=0.03)"),
        ("ic_bal",  COLORS["IsoCast-Balanced"], "P", "IsoCast balanced (ε=0.10)"),
        ("ic_fast", COLORS["IsoCast-Fast"],     "v", "IsoCast fast (ε=0.20)"),
    ]:
        ys = [occ_by_lp[(L, pname)]["b_tot_krn"] for L in CONTEXT_LENS]
        ax2.plot(X, ys, color=col, marker=mk, linewidth=2.5, markersize=7.0, markeredgecolor="white", label=lbl)
        end_bw.append((ys[-1], f"{ys[-1]:.1f} B/t", col))
    ax2.axhline(144.0, color=COLORS["NVFP4"], linestyle="--", linewidth=1.8, label="NVFP4 dense (144 B/tok)")
    ax2.axhline(264.0, color=COLORS["FP8-TH"], linestyle=":", linewidth=1.8, label="FP8-TH dense (264 B/tok)")
    ax2.set_title("Effective Total Read Traffic (↓)", fontsize=12.0, fontweight="bold", pad=10)
    ax2.set_xticks(X); ax2.set_xticklabels(CONTEXTS)
    ax2.set_xlim(-0.3, len(CONTEXTS) - 1 + 1.05)
    ax2.set_xlabel("Context Length (tokens)")
    ax2.set_ylabel("Effective Read Bandwidth (B/tok/KV-head)")
    ax2.set_ylim(0, 290)
    add_right_labels(ax2, end_bw, is_log=False, min_frac_gap=0.065)
    ax2.grid(axis="y", linestyle="--", color="#E2E8F0")
    ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=True, facecolor="#F4F2ED", fontsize=9.4)

    plt.tight_layout(rect=[0.01, 0.04, 0.99, 0.92], w_pad=2.2)
    p_occ = OUT_DIR / "tier_occupancy.png"
    fig.savefig(p_occ, dpi=DPI); plt.close(fig)
    out.append(p_occ)

    # 2. Component Ablation Chart (64K & 256K)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 6.7), dpi=DPI, sharey=True)
    fig.suptitle("IsoCast Component Ablation (Qwen3-30B-A3B, B=8, ε=0.10; ←)",
                 fontsize=13.8, fontweight="bold", color="#0F172A", y=0.975)

    max_mn_all = max(
        max(r["mean_rl2"] for r in s4["part_b_ablations"]["64K"]),
        max(r["mean_rl2"] for r in s4["part_b_ablations"]["256K"]),
    )
    from matplotlib.patches import Patch
    legend_handles = [
        Patch(facecolor="#0078FF", label="Full IsoCast (baseline)"),
        Patch(facecolor="#DC2626", label="Major accuracy regression (mean/max RL₂)"),
        Patch(facecolor="#FF7000", label="Major bandwidth regression (+22–32% B/tok)"),
        Patch(facecolor="#64748B", label="Targeted / secondary regression"),
    ]
    fig.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 0.935),
               ncol=2, frameon=True, facecolor="#F4F2ED", edgecolor="#DDD8CE", fontsize=9.4)

    for ax, lkey in ((ax1, "64K"), (ax2, "256K")):
        rows = s4["part_b_ablations"][lkey]
        names = [r["name"] for r in rows][::-1]
        mn = [r["mean_rl2"] for r in rows][::-1]
        mx = [r["max_rl2"] for r in rows][::-1]
        bt = [r["b_far_krn"] for r in rows][::-1]
        y_pos = np.arange(len(names))
        full_idx = next(i for i, n in enumerate(names) if n.startswith("Full"))
        cols = ["#0078FF" if n.startswith("Full") else "#64748B" for n in names]
        for idx_n, n in enumerate(names):
            if "Dual-Gauge" in n or "Clustering" in n:
                cols[idx_n] = "#DC2626"
            elif "Monopole" in n:
                cols[idx_n] = "#FF7000"
        ax.barh(y_pos, mn, height=0.58, color=cols, alpha=0.9)
        ax.axvline(mn[full_idx], color="#0078FF", linestyle="--", linewidth=1.2, alpha=0.8)
        for yi, v_mn, v_mx, v_bt in zip(y_pos, mn, mx, bt):
            ax.text(v_mn + 0.0006, yi, f"{v_mn:.4f}  (max {v_mx:.3f} | {v_bt:.1f} B/t)",
                    va="center", fontsize=8.8, color="#1E293B", fontweight="bold" if yi == full_idx else "normal")
        ax.set_yticks(y_pos); ax.set_yticklabels(names, fontsize=9.8)
        ax.set_xlabel("Mean Per-Head Relative L₂ Error")
        ax.set_title(f"{lkey} Context  (annotations: max RL₂ | Far B/tok)", fontsize=11.2, fontweight="bold")
        ax.set_xlim(0, max_mn_all * 2.05)
        ax.grid(axis="x", linestyle="--", color="#E2E8F0")
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    plt.tight_layout(rect=[0.01, 0.02, 0.99, 0.86], w_pad=1.6)
    p_abl = OUT_DIR / "component_ablation.png"
    fig.savefig(p_abl, dpi=DPI); plt.close(fig)
    out.append(p_abl)

    # 3. Pareto Frontier vs Rotated MW-NVFP4*, Quest, and Multipole at 256K (Log Y)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 6.9), dpi=DPI)
    fig.suptitle("Speed–Accuracy–Memory Pareto Frontier at 256K (B=8, Qwen3-30B-A3B; ↙)",
                 fontsize=13.6, fontweight="bold", color="#0F172A", y=0.975)

    occ256 = {r["preset"]: r for r in s4["part_a_occupancy"] if int(r["L"]) == 262144}
    base256 = {r["name"]: r for r in s4["part_c_baselines"]["256K"]}

    pts = [
        ("IsoCast fast",      occ256["ic_fast"]["b_far_krn"], occ256["ic_fast"]["mean_rl2"], occ256["ic_fast"]["max_rl2"], COLORS["IsoCast-Fast"],     "v", 115, "150 B"),
        ("IsoCast bal",       occ256["ic_bal"]["b_far_krn"],  occ256["ic_bal"]["mean_rl2"],  occ256["ic_bal"]["max_rl2"],  COLORS["IsoCast-Balanced"], "P", 145, "150 B"),
        ("IsoCast acc",       occ256["ic_acc"]["b_far_krn"],  occ256["ic_acc"]["mean_rl2"],  occ256["ic_acc"]["max_rl2"],  COLORS["IsoCast-Accurate"], "o", 115, "150 B"),
        ("MW-NVFP4* (4o6k)",  base256["MW-NVFP4 (4o6k, unrot)"]["b_far_krn"], base256["MW-NVFP4 (4o6k, unrot)"]["mean_rl2"], base256["MW-NVFP4 (4o6k, unrot)"]["max_rl2"], "#FF7000", "D", 90, "144 B"),
        ("MW-NVFP4*+H64",     base256["MW-NVFP4 (4o6k) + H64"]["b_far_krn"],  base256["MW-NVFP4 (4o6k) + H64"]["mean_rl2"],  base256["MW-NVFP4 (4o6k) + H64"]["max_rl2"],  "#C2410C", "D", 95, "144 B"),
        ("Quest-GQA 12%",     base256["Quest-GQA top12%"]["b_far_krn"],       base256["Quest-GQA top12%"]["mean_rl2"],       base256["Quest-GQA top12%"]["max_rl2"],       "#7C3AED", "s", 95, "528 B"),
        ("Quest-GQA 25%",     base256["Quest-GQA top25%"]["b_far_krn"],       base256["Quest-GQA top25%"]["mean_rl2"],       base256["Quest-GQA top25%"]["max_rl2"],       "#A855F7", "s", 85, "528 B"),
        ("Multipole-GQA 10%", base256["Multipole-GQA top10%"]["b_far_krn"],   base256["Multipole-GQA top10%"]["mean_rl2"],   base256["Multipole-GQA top10%"]["max_rl2"],   "#475569", "^", 105, "528 B"),
        ("Multipole-GQA 25%", base256["Multipole-GQA top25%"]["b_far_krn"],   base256["Multipole-GQA top25%"]["mean_rl2"],   base256["Multipole-GQA top25%"]["max_rl2"],   "#64748B", "^", 95, "528 B"),
    ]

    for ax, idx_y, ylabel, yticks, ylim, title_p in [
        (ax1, 2, "Mean Head Rel-L₂ Error (log scale)", [0.008, 0.01, 0.02, 0.05, 0.1], (0.0075, 0.13), "Mean Head Error vs. Read Traffic"),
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
            elif "Quest-GQA 25%" in lbl or "Multipole-GQA 25%" in lbl or "MW-NVFP4*" in lbl:
                dx, dy_mult, ha = -3.5, 1.12 if "Multipole" not in lbl else 0.82, "right"
            ax.text(bx + dx, yv * dy_mult, f"{lbl}\n({stor} stor)", fontsize=8.3, fontweight="bold",
                    color=col, ha=ha, va="center", zorder=8)
        set_log_yticks(ax, yticks)
        ax.set_ylim(*ylim)
        ax.set_xlim(30, 166)
        ax.set_xlabel("Far KV Read Bandwidth (B/tok/KV-head)")
        ax.set_ylabel(ylabel)
        ax.set_title(title_p, fontsize=11.8, fontweight="bold")
        ax.grid(axis="x", linestyle=":", color="#E2E8F0")
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    fig.text(
        0.5, 0.018,
        "Lower-left is strictly better. * = matched uncompressed window. Sparse BF16 caches store 528 B/tok (3.5× IsoCast); PerHead GQA-union rows (125–230 B/tok) are in Table 7.",
        ha="center", va="center", fontsize=9.1, color="#475569",
    )
    plt.tight_layout(rect=[0.01, 0.04, 0.99, 0.92], w_pad=2.2)
    p_par = OUT_DIR / "pareto_baselines.png"
    fig.savefig(p_par, dpi=DPI); plt.close(fig)
    out.append(p_par)
    return out


def save_clock_sensitivity_chart(s3_2200: dict, s3_2800: dict):
    fig, ax = make_fig(
        "SM-Clock Sensitivity: 2200 vs. 2800 MHz (↑)",
        "IsoCast balanced speedup over tuned b12x NVFP4 across 8K–256K (fixed 13,365 MHz GDDR7; > 1.0× = IsoCast faster)",
        [
            ("#0078FF", "o", "-",  "B=1  (2200 MHz)"),
            ("#0078FF", "o", "--", "B=1  (2800 MHz)"),
            ("#FF7000", "P", "-",  "B=8  (2200 MHz)"),
            ("#FF7000", "P", "--", "B=8  (2800 MHz)"),
            ("#0F172A", "D", "-",  "B=16 (2200 MHz)"),
            ("#0F172A", "D", "--", "B=16 (2800 MHz)"),
        ],
        ncol=3,
    )
    style_axes(ax, "Decode Speedup (b12x NVFP4 / IsoCast balanced)", right_pad=1.05)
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
    for b, col, mk in [(1, "#0078FF", "o"), (8, "#FF7000", "P"), (16, "#0F172A", "D")]:
        y22 = [m22[(L, b)] for L in CONTEXT_LENS]
        y28 = [m28[(L, b)] for L in CONTEXT_LENS]
        ax.plot(X, y22, color=col, marker=mk, linestyle="-", linewidth=2.5, markersize=7.0, markeredgecolor="white", zorder=5)
        ax.plot(X, y28, color=col, marker=mk, linestyle="--", linewidth=1.9, markersize=6.0, alpha=0.78, markeredgecolor="white", zorder=4)
        end_items.append((y22[-1], f"B={b} 2200: {y22[-1]:.2f}×", col))
        end_items.append((y28[-1], f"B={b} 2800: {y28[-1]:.2f}×", col))

    ax.set_ylim(0.52, 1.66)
    add_right_labels(ax, end_items, is_log=False, min_frac_gap=0.052)
    note = (
        f"Ragged B=8 speedup: {m22['Ragged']:.2f}× at 2200 MHz vs. {m28['Ragged']:.2f}× at 2800 MHz. "
        "Dense NVFP4 is more SM-clock-sensitive than IsoCast at fixed GDDR7 bandwidth."
    )
    return finalize_fig(fig, note, "clock_sensitivity.png")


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
    p3_2800 = args.results_dir / f"{SLUG}_stage3_showdown.json"
    p4 = args.results_dir / f"{SLUG}_stage4_ablations_occupancy.json"

    if args.primary_clock == "2200":
        if p3_2200.exists():
            s3_prim, lat, kv, nd = load_stage3_data(p3_2200)
            clk_lbl = "2200 MHz"
        elif args.allow_clock_fallback:
            s3_prim, lat, kv, nd = load_stage3_data(p3_2800)
            clk_lbl = "2800 MHz"
        else:
            raise FileNotFoundError(
                f"Missing {p3_2200} for --primary-clock 2200 (pass --allow-clock-fallback to fall back to 2800 MHz)."
            )
    else:
        s3_prim, lat, kv, nd = load_stage3_data(p3_2800)
        clk_lbl = "2800 MHz"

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

    for p in generated:
        print(f"Wrote {p}")


if __name__ == "__main__":
    main()
