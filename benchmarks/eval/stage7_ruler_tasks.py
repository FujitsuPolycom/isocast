"""
Stage 7 — Extended RULER Long-Context Reasoning & Aggregation Benchmark (VT, CWE, NIAH-MK).

Goes beyond single-/multi-value passkey NIAH by evaluating three distinct official RULER
capabilities (Hsieh et al., 2024) strictly inside compressed far cells [4, far_end) with
free-running greedy decoding (even generated token 0 attends through compressed KV):
  1. VT (Variable Tracking): 5-hop pointer-chasing assignment chain
     (VAR X1 = <5-digit>; VAR X2 = X1; ...; VAR X5 = X4) scattered across 5 far depths.
     Tests multi-hop reasoning across distant compressed cells.
  2. CWE (Common Word Extraction): 10 frequent target words (25x each) mixed uniformly with
     200 distractor words (3x each) across the full context. Tests global diffuse frequency
     aggregation (where hard top-K sparse attention degrades and IsoCast's Monopole shines).
  3. NIAH-MK (Multi-Key NIAH): 8 distinct keys with 7-digit values placed across far depths,
     querying 1 target key. Tests fine-grained discrimination among 7 identical-format distractors.

Methods (shared exact BF16 prefill per trial):
  BF16 Exact, FI-FP8-TH, b12x NVFP4 (4o6k), MW-NVFP4 (4o6k)*, IsoCast balanced, IsoCast fast.

Saves JSON to `results/<model>_stage7_ruler.json`.
"""

import argparse
import gc
import json
import os
import random
import re
import time

from env_utils import setup_paths

setup_paths(need_b12x=True)

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import isometric_cascade_attn as ica
import stage2_live_accuracy as s2
import stage5_niah_needle as s5

DEFAULT_MODEL = "meta-llama/Llama-3.1-8B-Instruct"

# Deterministic 240-word vocabulary for CWE (distinct single/clean English words, zero overlap with numbers)
CWE_VOCAB = [
    "apple", "river", "mountain", "lantern", "compass", "harbor", "meadow", "glacier",
    "canyon", "beacon", "orchard", "prairie", "summit", "valley", "anchor", "bridge",
    "castle", "desert", "forest", "garden", "island", "jungle", "kettle", "lizard",
    "marble", "needle", "orange", "palace", "quartz", "ribbon", "saddle", "temple",
    "velvet", "walnut", "yellow", "zephyr", "almond", "barrel", "cactus", "dagger",
    "ermine", "falcon", "goblet", "hammer", "iguana", "jacket", "kernel", "laurel",
    "magnet", "nectar", "osprey", "pebble", "quiver", "radish", "salmon", "thistle",
    "urchin", "violin", "willow", "badger", "cobalt", "donkey", "earwig", "fennel",
    "gopher", "herald", "impala", "jigsaw", "kimono", "linden", "marmot", "nutmeg",
    "ocelot", "parrot", "quince", "raptor", "spruce", "toucan", "ukulele", "vortex",
    "weasel", "yarrow", "alpaca", "banyan", "cedar", "dahlia", "egret", "ferret",
    "garnet", "hyssop", "indigo", "jasper", "kestrel", "locust", "magpie", "narwhal",
    "oriole", "pelican", "quokka", "redwood", "saffron", "tamarind", "vulture", "wombat",
    "agate", "birch", "coral", "dingo", "elder", "flint", "gecko", "hazel",
    "ivory", "juniper", "koala", "lemur", "maple", "newt", "olive", "panda",
    "quail", "robin", "shale", "tulip", "umber", "viper", "wren", "yucca",
    "amber", "basil", "clover", "drake", "ember", "finch", "gorse", "heron",
    "ibis", "jackal", "kelp", "lotus", "mink", "nymph", "otter", "poppy",
    "reed", "sable", "thyme", "verve", "wasp", "yew", "aspen", "bison",
    "crane", "dowel", "ephod", "fjord", "gavel", "hutch", "inlet", "joust",
    "knoll", "ledge", "mirth", "niche", "ovule", "plume", "quill", "ridge",
    "shoal", "taper", "usher", "vigil", "wharf", "yearn", "anvil", "brooch",
    "chisel", "easel", "flute", "glyph", "hinge", "ingot", "jewel", "kayak",
    "lathe", "mallet", "nozzle", "obelisk", "pulley", "rivet", "scythe", "trowel",
    "urn", "valve", "wrench", "yoke", "acorn", "berry", "cider", "dough",
    "flax", "grain", "honey", "icing", "jelly", "kefir", "lemon", "mango",
    "noodle", "oatmeal", "peach", "raisin", "syrup", "toast", "vanilla", "wafer",
    "yam", "zest", "apron", "beret", "cloak", "denim", "fleece", "glove",
    "hood", "jersey", "khaki", "linen", "mitten", "nylon", "parka", "quilt",
    "rayon", "scarf", "tunic", "vest", "wool", "zipper", "atlas", "folio",
]

VT_LETTERS = "ABCDEFGHJKLMNPQRSTUVWXYZ"


def _apply_chat(tok, header_txt: str, question_txt: str):
    sentinel = "<<<RULER_BODY>>>"
    if hasattr(tok, "apply_chat_template") and tok.chat_template:
        full_tmpl = tok.apply_chat_template(
            [{"role": "user", "content": header_txt + sentinel + question_txt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        pre_txt, post_txt = full_tmpl.split(sentinel)
        return tok.encode(pre_txt, add_special_tokens=False), tok.encode(post_txt, add_special_tokens=False)
    return tok.encode(header_txt, add_special_tokens=True), tok.encode(question_txt + "\nAnswer:", add_special_tokens=False)


def build_vt_prompt_ids(tok, haystack_slice: list[int], target_L: int, rng: random.Random):
    """Official RULER Variable Tracking (5-hop chain scattered across far compressed zone)."""
    used = set()
    var_names = []
    while len(var_names) < 5:
        v = "".join(rng.choices(VT_LETTERS, k=5))
        if v not in used:
            used.add(v)
            var_names.append(v)
    val = str(rng.randint(10000, 99999))
    stmts = [f"\nVAR {var_names[0]} = {val}\n"] + [
        f"\nVAR {var_names[i]} = {var_names[i - 1]}\n" for i in range(1, 5)
    ]
    header_txt = (
        "Memorize and track the chain(s) of variable assignment hidden in the following text.\n\n"
    )
    question_txt = (
        f"\n\nQuestion: Find all variables that are assigned the value {val} in the text above. "
        f"Answer with only the 5 variable names separated by commas."
    )
    pre_ids, post_ids = _apply_chat(tok, header_txt, question_txt)
    stmt_blocks = [tok.encode(s, add_special_tokens=False) for s in stmts]
    body_budget = target_L - len(pre_ids) - len(post_ids) - sum(len(b) for b in stmt_blocks)
    assert body_budget > 2048
    body = haystack_slice[:body_budget]

    depths = [0.12, 0.30, 0.48, 0.66, 0.84]
    out_ids = list(pre_ids)
    positions = []
    prev_cut = 0
    for d, blk in zip(depths, stmt_blocks):
        cut = max(prev_cut + 64, min(body_budget - 64, int(round(d * body_budget))))
        out_ids.extend(body[prev_cut:cut])
        positions.append(len(out_ids))
        out_ids.extend(blk)
        prev_cut = cut
    out_ids.extend(body[prev_cut:])
    out_ids.extend(post_ids)

    T_pre = len(out_ids) - 1
    far_end = 4 + max(0, ((T_pre - 1 - 128 - 4) // 512) * 512)
    for p, blk in zip(positions, stmt_blocks):
        assert 4 <= p and (p + len(blk)) <= far_end, f"VT stmt [{p}, {p+len(blk)}) outside far [4, {far_end})"
    return torch.tensor(out_ids, dtype=torch.long).unsqueeze(0), var_names, far_end


def build_cwe_prompt_ids(tok, haystack_slice: list[int], target_L: int, rng: random.Random):
    """Official RULER Common Word Extraction: 10 frequent words (25x) vs 200 distractors (3x) spread across context."""
    words = rng.sample(CWE_VOCAB, 210)
    common = words[:10]
    uncommon = words[10:]
    bag = common * 25 + uncommon * 3
    rng.shuffle(bag)

    # Chunk the 850 numbered words into 17 blocks of 50 words interspersed across the full haystack
    # so frequency counting genuinely spans compressed far cells from 5% to 90% depth!
    header_txt = (
        "Below is a long document interspersed with numbered word lists. "
        "Memorize all numbered words across the entire document. "
        "I will ask you for the 10 most common numbered words afterwards.\n\n"
    )
    question_txt = (
        "\n\nQuestion: What are the 10 most common words among the numbered words in the text above? "
        "Reply with only the 10 words separated by commas."
    )
    pre_ids, post_ids = _apply_chat(tok, header_txt, question_txt)
    blocks = []
    n_blk = 17
    per_blk = len(bag) // n_blk
    for bi in range(n_blk):
        s_idx = bi * per_blk
        chunk = bag[s_idx : s_idx + per_blk]
        txt = "\n[WORD LIST] " + " ".join(f"{s_idx + j + 1}. {w}" for j, w in enumerate(chunk)) + "\n"
        blocks.append(tok.encode(txt, add_special_tokens=False))
    body_budget = target_L - len(pre_ids) - len(post_ids) - sum(len(b) for b in blocks)
    assert body_budget > 2048
    body = haystack_slice[:body_budget]

    out_ids = list(pre_ids)
    positions = []
    prev_cut = 0
    for bi, blk in enumerate(blocks):
        depth = 0.05 + (0.85 * bi) / (n_blk - 1)
        cut = max(prev_cut + 32, min(body_budget - 32, int(round(depth * body_budget))))
        out_ids.extend(body[prev_cut:cut])
        positions.append(len(out_ids))
        out_ids.extend(blk)
        prev_cut = cut
    out_ids.extend(body[prev_cut:])
    out_ids.extend(post_ids)

    T_pre = len(out_ids) - 1
    far_end = 4 + max(0, ((T_pre - 1 - 128 - 4) // 512) * 512)
    for p, blk in zip(positions, blocks):
        assert 4 <= p and (p + len(blk)) <= far_end, f"CWE block [{p}, {p+len(blk)}) outside far [4, {far_end})"
    return torch.tensor(out_ids, dtype=torch.long).unsqueeze(0), common, far_end


def build_niah_mk_prompt_ids(tok, haystack_slice: list[int], target_L: int, rng: random.Random):
    """Official RULER Multi-Key NIAH: 8 distinct keys across far depths, querying 1 target key."""
    keys = rng.sample(s5.NOUNS, 8)
    vals = [str(rng.randint(1000000, 9999999)) for _ in range(8)]
    target_idx = rng.randrange(8)
    target_key, target_val = keys[target_idx], vals[target_idx]

    header_txt = (
        f"Some special magic numbers are hidden within the following text. "
        f"Make sure to memorize them. I will quiz you about the magic number for {target_key} afterwards.\n\n"
    )
    question_txt = (
        f"\n\nWhat is the special magic number for {target_key} mentioned in the provided text? "
        f"Reply with only the 7-digit number."
    )
    pre_ids, post_ids = _apply_chat(tok, header_txt, question_txt)
    blocks = [
        tok.encode(f"\nOne of the special magic numbers for {k} is: {v}.\n", add_special_tokens=False)
        for k, v in zip(keys, vals)
    ]
    body_budget = target_L - len(pre_ids) - len(post_ids) - sum(len(b) for b in blocks)
    assert body_budget > 2048
    body = haystack_slice[:body_budget]

    depths = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80]
    out_ids = list(pre_ids)
    positions = []
    prev_cut = 0
    for d, blk in zip(depths, blocks):
        cut = max(prev_cut + 64, min(body_budget - 64, int(round(d * body_budget))))
        out_ids.extend(body[prev_cut:cut])
        positions.append(len(out_ids))
        out_ids.extend(blk)
        prev_cut = cut
    out_ids.extend(body[prev_cut:])
    out_ids.extend(post_ids)

    T_pre = len(out_ids) - 1
    far_end = 4 + max(0, ((T_pre - 1 - 128 - 4) // 512) * 512)
    for p, blk in zip(positions, blocks):
        assert 4 <= p and (p + len(blk)) <= far_end, f"MK block [{p}, {p+len(blk)}) outside far [4, {far_end})"
    return torch.tensor(out_ids, dtype=torch.long).unsqueeze(0), [target_val], far_end


def _score_ruler(txt: str, expected: list[str], task: str) -> dict:
    low = txt.lower()
    if task == "niah_mk":
        hits = [bool(re.search(rf"(?<!\d){re.escape(v)}(?!\d)", txt)) for v in expected]
    elif task == "vt":
        hits = [bool(re.search(rf"\b{re.escape(v)}\b", txt)) for v in expected]
    else:
        hits = [bool(re.search(rf"\b{re.escape(v.lower())}\b", low)) for v in expected]
    return {
        "text": txt.strip()[:240],
        "n_hit": sum(hits),
        "n_tot": len(expected),
        "recall": sum(hits) / len(expected),
        "exact_all": all(hits),
    }


@torch.no_grad()
def eval_ruler_trial(model, tok, prompt_ids: torch.Tensor, expected: list[str], task: str, H_q: int, H_kv: int, D: int, max_gen: int):
    """Reuse Stage 5's exact shared-prefill + free-running greedy decode across all 6 methods, with untruncated RULER scoring."""
    raw = s5.eval_trial(model, tok, prompt_ids, expected, H_q, H_kv, D, max_gen)
    return {m: _score_ruler(d.get("full_text", d["text"]), expected, task) for m, d in raw.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--lengths", default="32768,65536", help="Comma-separated context lengths")
    ap.add_argument("--tasks", default="vt,cwe,niah_mk", help="Comma-separated RULER tasks (vt,cwe,niah_mk)")
    ap.add_argument("--trials-per-task", default="6,6", help="Comma-separated trials per task at each length")
    ap.add_argument("--max-gen", type=int, default=128)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--json-out", default="auto")
    args = ap.parse_args()

    lengths = [int(x) for x in args.lengths.split(",") if x.strip()]
    tasks = [x.strip() for x in args.tasks.split(",") if x.strip()]
    n_trials_list = [int(x) for x in args.trials_per_task.split(",") if x.strip()]
    assert len(lengths) == len(n_trials_list)
    json_path = s5._default_json_path(args.model, "stage7_ruler") if args.json_out == "auto" else args.json_out

    print(f"=== STAGE 7: Extended RULER ({tasks}) on {args.model} | lengths={lengths} ===", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="auto")
    model.eval()
    cfg = model.config
    H_q = int(cfg.num_attention_heads)
    H_kv = int(cfg.num_key_value_heads)
    D = int(getattr(cfg, "head_dim", None) or (cfg.hidden_size // H_q))
    ica.prepare_isocast_model(model)
    in_dev = model.get_input_embeddings().weight.device

    total_tokens_needed = sum(L * n_tr * len(tasks) for L, n_tr in zip(lengths, n_trials_list)) + 32768
    haystack = s5.load_reverse_govreport_haystack(tok, total_tokens_needed)
    rng = random.Random(args.seed)
    methods = ["bf16", "fp8_th", "nvfp4_4o6k", "mw_nvfp4_4o6k", "ic_bal", "ic_fast"]
    summary_rows = []
    trial_logs = []
    cur = 0

    s2._init_b12x(H_q, H_kv, D)
    try:
        for L, n_tr in zip(lengths, n_trials_list):
            for task in tasks:
                hits_m = {m: 0 for m in methods}
                tot_items = 0
                for ti in range(n_tr):
                    h_slice = haystack[cur : cur + L]
                    cur += L
                    if task == "vt":
                        p_ids, exp, far_end = build_vt_prompt_ids(tok, h_slice, L, rng)
                    elif task == "cwe":
                        p_ids, exp, far_end = build_cwe_prompt_ids(tok, h_slice, L, rng)
                    else:
                        p_ids, exp, far_end = build_niah_mk_prompt_ids(tok, h_slice, L, rng)

                    t0 = time.perf_counter()
                    res = eval_ruler_trial(model, tok, p_ids.to(in_dev), exp, task, H_q, H_kv, D, args.max_gen)
                    dt = time.perf_counter() - t0
                    tot_items += len(exp)
                    for m in methods:
                        hits_m[m] += res[m]["n_hit"]
                    trial_logs.append({"L": L, "task": task, "trial": ti, "far_end": far_end, "expected": exp, "methods": res})
                    print(
                        f"  L={L//1024:>3d}K {task:<7s} [{ti+1}/{n_tr}] ({dt:.1f}s) | "
                        + " ".join(f"{m}={res[m]['n_hit']}/{len(exp)}" for m in methods),
                        flush=True,
                    )
                row_m = {
                    m: {"hits": hits_m[m], "total": tot_items, "recall_pct": 100.0 * hits_m[m] / max(1, tot_items)}
                    for m in methods
                }
                summary_rows.append({"L": L, "task": task, "n_trials": n_tr, "n_items": tot_items, "methods": row_m})
                print(
                    f"==> SUMMARY L={L//1024:>3d}K {task:<7s} ({tot_items} items): "
                    + " | ".join(f"{m}={row_m[m]['recall_pct']:.1f}% ({hits_m[m]}/{tot_items})" for m in methods),
                    flush=True,
                )
    finally:
        s2._close_b12x()

    if json_path:
        os.makedirs(os.path.dirname(json_path) or ".", exist_ok=True)
        with open(json_path, "w") as f:
            json.dump({"model": args.model, "seed": args.seed, "max_gen": args.max_gen, "summary": summary_rows, "trials": trial_logs}, f, indent=2)
        print(f"Saved RULER JSON -> {json_path}", flush=True)


if __name__ == "__main__":
    main()
