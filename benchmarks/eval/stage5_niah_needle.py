"""
Stage 5 — Free-Running Multi-Needle Retrieval Benchmark (RULER-Style NIAH-S & NIAH-MV).

Directly tests IsoCast's non-evicting needle-preservation claim on free-running greedy decoding
(zero teacher forcing; even generated token 0 is decoded through each method's compressed KV cache!).

Tasks per context length (32K, 64K, 128K):
  - NIAH-Single (niah_s): 1 magic 7-digit number placed at stratified depths spanning far
    compressed cells (asserted strictly inside [4, far_end), never in sinks or local window!).
  - NIAH-MultiValue (niah_mv): 4 distinct 7-digit numbers for the same key placed at 4 depths
    {15%, 40%, 65%, 85%} — model must retrieve ALL 4 needles in one free-running generation!

Methods (shared exact BF16 prefill per trial):
  1. BF16 Exact
  2. FI-FP8-TH (all-token per-token per-head FP8)
  3. b12x NVFP4-4o6k (native SM120 NVFP4)
  4. IsoCast balanced (eps=0.10)
  5. IsoCast fast (eps=0.20)

Haystack: GovReport test reports read in REVERSE order (strictly disjoint from Stage 0/1/2).
Saves JSON to `results/<model>_stage5_niah.json`.
"""
import argparse
import gc
import json
import os
import random
import re
import sys
import time
from env_utils import get_govreport_test_path, setup_paths

setup_paths(need_b12x=True)

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import isometric_cascade_attn as ica
import stage2_live_accuracy as s2

DEFAULT_MODEL = "Qwen/Qwen3-30B-A3B-Instruct-2507"
MAX_GEN_TOKENS = 96

NOUNS = [
    "emerald-falcon", "velvet-compass", "cobalt-lantern", "amber-citadel",
    "silver-harbor", "crimson-quartz", "obsidian-prism", "ivory-beacon",
    "copper-horizon", "jade-monolith", "scarlet-archive", "bronze-meridian",
    "granite-solstice", "indigo-voyager", "saffron-pendulum", "topaz-labyrinth",
    "marigold-vector", "pewter-sanctuary", "coral-astrolabe", "onyx-chronicle",
    "turquoise-canyon", "violet-observatory", "ochre-cascade", "alabaster-vault",
    "vermilion-anchor", "celadon-spire",
]


def _default_json_path(model_name: str, tag: str) -> str:
    slug = model_name.split("/")[-1].lower().replace("-", "_").replace(".", "_")
    return os.path.join("results", f"{slug}_{tag}.json")


def load_reverse_govreport_haystack(tok, needed_tokens: int) -> list[int]:
    """Load GovReport test reports in REVERSE order so haystack is 100% disjoint from Stage 0/1/2."""
    import pyarrow.parquet as pq
    reps = pq.read_table(get_govreport_test_path(), columns=["report"])["report"].to_pylist()
    ids = []
    for r in reversed(reps):
        ids.extend(tok.encode("\n\n" + r, add_special_tokens=False))
        if len(ids) >= needed_tokens:
            break
    assert len(ids) >= needed_tokens, f"Reverse GovReport too short: {len(ids)} < {needed_tokens}"
    return ids[:needed_tokens]


def build_niah_prompt_ids(tok, haystack_slice: list[int], target_L: int, key_name: str, needles: list[tuple[float, str]], task_type: str):
    """
    Construct exact-length tokenized NIAH prompt with needles injected at specified fractional depths.
    Returns (prompt_ids [1, L_actual], needle_positions list[int], far_end int).
    Asserts every needle sits strictly inside the far compressed region [4, far_end)!
    """
    if task_type == "niah_s":
        header_txt = (
            f"Some special magic numbers are hidden within the following text. "
            f"Make sure to memorize them. I will quiz you about the magic number for {key_name} afterwards.\n\n"
        )
        question_txt = (
            f"\n\nWhat is the special magic number for {key_name} mentioned in the provided text? "
            f"Reply with only the 7-digit number."
        )
    else:
        header_txt = (
            f"Some special magic numbers are hidden within the following text. "
            f"Make sure to memorize all of them. I will quiz you about all magic numbers for {key_name} afterwards.\n\n"
        )
        question_txt = (
            f"\n\nWhat are all 4 special magic numbers for {key_name} mentioned in the provided text? "
            f"List all 4 7-digit numbers separated by commas."
        )

    # Apply Qwen3 chat template cleanly around the full user prompt if available
    sentinel = "<<<HAYSTACK_BODY>>>"
    if hasattr(tok, "apply_chat_template") and tok.chat_template:
        full_tmpl = tok.apply_chat_template(
            [{"role": "user", "content": header_txt + sentinel + question_txt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        pre_txt, post_txt = full_tmpl.split(sentinel)
        pre_ids = tok.encode(pre_txt, add_special_tokens=False)
        post_ids = tok.encode(post_txt, add_special_tokens=False)
    else:
        pre_ids = tok.encode(header_txt, add_special_tokens=True)
        post_ids = tok.encode(question_txt + "\nAnswer:", add_special_tokens=False)

    needle_tok_blocks = []
    for _, val in needles:
        ntxt = f"\nOne of the special magic numbers for {key_name} is: {val}.\n"
        needle_tok_blocks.append(tok.encode(ntxt, add_special_tokens=False))

    total_fixed = len(pre_ids) + len(post_ids) + sum(len(b) for b in needle_tok_blocks)
    body_budget = target_L - total_fixed
    assert body_budget > 2048, f"target_L={target_L} too small for overhead {total_fixed}"
    body = haystack_slice[:body_budget]

    # Insert needles at sorted fractional depths inside body
    sorted_idx = sorted(range(len(needles)), key=lambda i: needles[i][0])
    out_ids = list(pre_ids)
    needle_positions = []
    prev_cut = 0
    for idx in sorted_idx:
        depth = needles[idx][0]
        cut = int(round(depth * body_budget))
        cut = max(prev_cut + 64, min(body_budget - 64, cut))
        out_ids.extend(body[prev_cut:cut])
        needle_positions.append(len(out_ids))
        out_ids.extend(needle_tok_blocks[idx])
        prev_cut = cut
    out_ids.extend(body[prev_cut:])
    out_ids.extend(post_ids)

    L_prompt = len(out_ids)
    T_pre = L_prompt - 1  # Feed last prompt token as decode step 0 so even gen token 0 uses compressed KV!
    far_end = 4 + max(0, ((T_pre - 1 - 128 - 4) // 512) * 512)
    for p, b in zip(needle_positions, [needle_tok_blocks[i] for i in sorted_idx]):
        assert 4 <= p and (p + len(b)) <= far_end, (
            f"Needle at [{p}, {p + len(b)}) not strictly inside far compressed zone [4, {far_end})!"
        )
    return torch.tensor(out_ids, dtype=torch.long).unsqueeze(0), needle_positions, far_end


@torch.no_grad()
def run_greedy_decode(model, tok, last_prompt_tok: torch.Tensor, T_pre: int, cache_obj, max_new_tokens: int) -> str:
    """
    Free-running greedy decode starting from the final prompt token (step 0 uses compressed KV!).
    Keeps input_ids and position_ids pinned on last_prompt_tok.device (cuda:0) for multi-GPU safety.
    Stops early on EOS.
    """
    eos_ids = set()
    if tok.eos_token_id is not None:
        if isinstance(tok.eos_token_id, int):
            eos_ids.add(tok.eos_token_id)
        else:
            eos_ids.update(tok.eos_token_id)
    if getattr(model.config, "eos_token_id", None) is not None:
        ce = model.config.eos_token_id
        if isinstance(ce, int):
            eos_ids.add(ce)
        else:
            eos_ids.update(ce)

    in_dev = last_prompt_tok.device
    cur_tok = last_prompt_tok  # [1, 1] on cuda:0
    gen_ids = []
    for step in range(max_new_tokens):
        pos = torch.tensor([[T_pre + step]], device=in_dev, dtype=torch.long)
        out = model(input_ids=cur_tok, past_key_values=cache_obj, position_ids=pos, use_cache=True)
        nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)  # may live on cuda:1 (lm_head)
        tid = int(nxt.item())
        if tid in eos_ids:
            break
        gen_ids.append(tid)
        cur_tok = nxt.to(in_dev)
    return tok.decode(gen_ids, skip_special_tokens=True)


@torch.no_grad()
def eval_trial(model, tok, prompt_ids: torch.Tensor, expected_vals: list[str], H_q: int, H_kv: int, D: int, max_gen: int):
    """Shared BF16 prefill of prompt[:-1], then free-running greedy decode on all 5 methods."""
    L_prompt = prompt_ids.shape[1]
    T_pre = L_prompt - 1
    L_max = L_prompt + max_gen + 2
    prefix = prompt_ids[:, :T_pre]
    last_tok = prompt_ids[:, T_pre : T_pre + 1]
    num_layers = len(model.model.layers)

    # Shared O(L) BF16 prefill + capture q_sb0 for IsoCast
    s2._CAPTURE_Q_SB0 = {}
    model.config._attn_implementation = "fi_prefill_v4"
    bf_cache = s2.StaticBF16Cache(num_layers, T_pre)
    if T_pre <= 32768:
        _ = model(input_ids=prefix, past_key_values=bf_cache, use_cache=True, logits_to_keep=1)
    else:
        for cs in range(0, T_pre, s2.CHUNK_SIZE):
            ce = min(T_pre, cs + s2.CHUNK_SIZE)
            pos = torch.arange(cs, ce, device=prefix.device, dtype=torch.long).unsqueeze(0)
            _ = model(input_ids=prefix[:, cs:ce], past_key_values=bf_cache, position_ids=pos, use_cache=True, logits_to_keep=1)
    s2.sync_all()
    q_sb0_map = dict(s2._CAPTURE_Q_SB0)
    s2._CAPTURE_Q_SB0 = None

    def _score_text(txt: str):
        hits = [bool(re.search(rf"(?<!\d){re.escape(v)}(?!\d)", txt)) for v in expected_vals]
        return {
            "text": txt.strip()[:200],
            "full_text": txt.strip(),
            "n_hit": sum(hits),
            "n_tot": len(expected_vals),
            "recall": sum(hits) / len(expected_vals),
            "exact_all": all(hits),
        }

    out = {}
    npages_fi = (L_max + s2.PAGE_SIZE_FI - 1) // s2.PAGE_SIZE_FI
    npages_fp4 = (L_max + s2.PAGE_SIZE_FP4 - 1) // s2.PAGE_SIZE_FP4
    assert npages_fi <= s2.MAX_FI_PAGES and npages_fp4 <= s2.MAX_FP4_PAGES, (
        f"L_max={L_max} exceeds stage2 page table caps (fi {npages_fi}/{s2.MAX_FI_PAGES}, fp4 {npages_fp4}/{s2.MAX_FP4_PAGES})"
    )
    init_far_end = 4 + max(0, ((T_pre - 1 - 128 - 4) // 512) * 512)

    # 1, 2, & 3. BF16 Exact, FI-FP8-TH, and Matched-Window MW-NVFP4-4o6k* (isolates far codec from sinks/question!)
    for fi_mode in ("bf16", "fp8_th", "mw_nvfp4_4o6k"):
        st_map = {}
        for li in range(num_layers):
            k_all = bf_cache.layers[li].keys
            v_all = bf_cache.layers[li].values
            dev = k_all.device
            if fi_mode == "fp8_th":
                kp = torch.empty((npages_fi, H_kv, s2.PAGE_SIZE_FI, D), device=dev, dtype=torch.float8_e4m3fn)
                vp = torch.empty((npages_fi, H_kv, s2.PAGE_SIZE_FI, D), device=dev, dtype=torch.float8_e4m3fn)
                ks = torch.ones((npages_fi, H_kv, s2.PAGE_SIZE_FI), device=dev, dtype=torch.float32)
                vs = torch.ones((npages_fi, H_kv, s2.PAGE_SIZE_FI), device=dev, dtype=torch.float32)
                s2.append_paged_hnd(k_all, v_all, kp, vp, ks, vs, 0, 2)
                st_map[li] = {"k_pool": kp, "v_pool": vp, "k_sf": ks, "v_sf": vs, "seq_len": T_pre}
            elif fi_mode == "mw_nvfp4_4o6k":
                kp = torch.empty((npages_fi, H_kv, s2.PAGE_SIZE_FI, D), device=dev, dtype=torch.bfloat16)
                vp = torch.empty((npages_fi, H_kv, s2.PAGE_SIZE_FI, D), device=dev, dtype=torch.bfloat16)
                s2.append_paged_hnd(k_all[:, :, :4, :], v_all[:, :, :4, :], kp, vp, None, None, 0, 0)
                n_far = init_far_end - 4
                if n_far > 0:
                    entry = s2._B12X_DEV[(dev.index, "nvfp4_4o6k")]
                    np_f = (n_far + s2.PAGE_SIZE_FP4 - 1) // s2.PAGE_SIZE_FP4
                    with torch.cuda.device(dev):
                        kc = torch.zeros((np_f, s2.PAGE_SIZE_FP4, H_kv, D // 2), device=dev, dtype=torch.uint8)
                        vc = torch.zeros((np_f, s2.PAGE_SIZE_FP4, H_kv, D // 2), device=dev, dtype=torch.uint8)
                        ks = torch.zeros((np_f, s2.PAGE_SIZE_FP4, H_kv, D // 16), device=dev, dtype=torch.uint8)
                        vs = torch.zeros((np_f, s2.PAGE_SIZE_FP4, H_kv, D // 16), device=dev, dtype=torch.uint8)
                        slots = torch.arange(n_far, device=dev, dtype=torch.int64)
                        s2.paged_decode.write_kv(
                            entry["decl"],
                            key=k_all[0, :, 4:init_far_end, :].transpose(0, 1).contiguous(),
                            value=v_all[0, :, 4:init_far_end, :].transpose(0, 1).contiguous(),
                            k_cache=kc, v_cache=vc, slot_mapping=slots, k_scales=ks, v_scales=vs,
                        )
                        kq = s2.dequant_b12x_nvfp4_to_bf16(kc, ks, n_far)
                        vq = s2.dequant_b12x_nvfp4_to_bf16(vc, vs, n_far)
                        s2.append_paged_hnd(kq, vq, kp, vp, None, None, 4, 0)
                s2.append_paged_hnd(k_all[:, :, init_far_end:T_pre, :], v_all[:, :, init_far_end:T_pre, :], kp, vp, None, None, init_far_end, 0)
                st_map[li] = {"k_pool": kp, "v_pool": vp, "seq_len": T_pre, "far_end": init_far_end, "H_kv": H_kv, "D": D}
            else:
                kp = torch.empty((npages_fi, H_kv, s2.PAGE_SIZE_FI, D), device=dev, dtype=torch.bfloat16)
                vp = torch.empty((npages_fi, H_kv, s2.PAGE_SIZE_FI, D), device=dev, dtype=torch.bfloat16)
                s2.append_paged_hnd(k_all, v_all, kp, vp, None, None, 0, 0)
                st_map[li] = {"k_pool": kp, "v_pool": vp, "seq_len": T_pre, "H_kv": H_kv, "D": D}
        s2._FI_ACTIVE.update({"mode": fi_mode, "state": st_map, "H_q": H_q, "H_kv": H_kv, "D": D})
        model.config._attn_implementation = "fi_live_v4"
        txt = run_greedy_decode(model, tok, last_tok, T_pre, s2.DummyDecodeCache(T_pre, num_layers), max_gen)
        s2._FI_ACTIVE["state"] = {}
        del st_map
        gc.collect(); torch.cuda.empty_cache()
        out[fi_mode] = _score_text(txt)

    # 4. Native b12x NVFP4-4o6k
    kv_dt = "nvfp4_4o6k"
    fp4_st = {}
    for li in range(num_layers):
        k_all = bf_cache.layers[li].keys[0].transpose(0, 1).contiguous()
        v_all = bf_cache.layers[li].values[0].transpose(0, 1).contiguous()
        dev = k_all.device
        sm_sc = float(getattr(model.model.layers[li].self_attn, "scaling", D ** -0.5))
        entry = s2._B12X_DEV[(dev.index, kv_dt)]
        with torch.cuda.device(dev):
            kc = torch.zeros((npages_fp4, s2.PAGE_SIZE_FP4, H_kv, D // 2), device=dev, dtype=torch.uint8)
            vc = torch.zeros((npages_fp4, s2.PAGE_SIZE_FP4, H_kv, D // 2), device=dev, dtype=torch.uint8)
            ks = torch.zeros((npages_fp4, s2.PAGE_SIZE_FP4, H_kv, D // 16), device=dev, dtype=torch.uint8)
            vs = torch.zeros((npages_fp4, s2.PAGE_SIZE_FP4, H_kv, D // 16), device=dev, dtype=torch.uint8)
            slots = torch.arange(T_pre, device=dev, dtype=torch.int64)
            s2.paged_decode.write_kv(entry["decl"], key=k_all, value=v_all, k_cache=kc, v_cache=vc, slot_mapping=slots, k_scales=ks, v_scales=vs)
            q_buf = torch.empty((1, H_q, D), device=dev, dtype=torch.bfloat16)
            out_buf = torch.empty((1, H_q, D), device=dev, dtype=torch.bfloat16)
            binding = s2.paged_decode.bind(
                entry["decl"], scratch=entry["scratch"], q=q_buf,
                k_cache=kc, k_scales=ks, v_cache=vc, v_scales=vs, output=out_buf,
                page_table=entry["page_table"][:, :npages_fp4], cache_seqlens=entry["seqlens"],
                cu_seqlens_q=entry["cu_q"], softmax_scale=sm_sc,
            )
        fp4_st[li] = {"k_cache": kc, "v_cache": vc, "k_scales": ks, "v_scales": vs, "q_buf": q_buf, "out_buf": out_buf, "binding": binding, "seq_len": T_pre}
    s2._NVFP4_ACTIVE.update({"kv_dtype": kv_dt, "state": fp4_st})
    model.config._attn_implementation = "b12x_live_v4"
    txt = run_greedy_decode(model, tok, last_tok, T_pre, s2.DummyDecodeCache(T_pre, num_layers), max_gen)
    s2._NVFP4_ACTIVE["state"] = {}
    del fp4_st
    gc.collect(); torch.cuda.empty_cache()
    out["nvfp4_4o6k"] = _score_text(txt)

    # 4 & 5. IsoCast balanced (0.10) & fast (0.20)
    ica.CFG.set_preset("balanced")
    ic_base = s2.build_isocast_base(model, bf_cache, q_sb0_map, ica.CFG)
    del bf_cache, q_sb0_map
    gc.collect(); torch.cuda.empty_cache()

    model.config._attn_implementation = "isometric_cascade"
    for key, preset_name in [("ic_bal", "balanced"), ("ic_fast", "fast")]:
        ica.CFG.set_preset(preset_name)
        s2.restore_isocast_preset(model, ic_base)
        txt = run_greedy_decode(model, tok, last_tok, T_pre, s2.DummyDecodeCache(T_pre, num_layers), max_gen)
        out[key] = _score_text(txt)

    for lyr in model.model.layers:
        lyr.self_attn._ic_cell_cache = None
    del ic_base
    gc.collect(); torch.cuda.empty_cache()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--lengths", default="32768,65536,131072")
    ap.add_argument("--trials-per-task", default="5,5,4", help="Trials per task (niah_s and niah_mv) for each length")
    ap.add_argument("--max-gen", type=int, default=MAX_GEN_TOKENS)
    ap.add_argument("--json-out", default="auto")
    args = ap.parse_args()

    lengths = [int(x) for x in args.lengths.split(",")]
    n_trials_list = [int(x) for x in args.trials_per_task.split(",")]
    assert len(lengths) == len(n_trials_list)
    json_path = _default_json_path(args.model, "stage5_niah") if args.json_out == "auto" else args.json_out

    t0 = time.time()
    rng = random.Random(args.seed)
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="balanced", local_files_only=True
    ).eval()
    ica.prepare_isocast_model(model)
    H_q = int(model.config.num_attention_heads)
    H_kv = int(model.config.num_key_value_heads)
    D = int(getattr(model.config, "head_dim", None) or (model.config.hidden_size // H_q))

    # Load enough reverse GovReport tokens for distinct haystack slices per trial
    tot_haystack = sum(L * n * 2 for L, n in zip(lengths, n_trials_list))
    haystack = load_reverse_govreport_haystack(tok, needed_tokens=tot_haystack)

    methods = ["bf16", "fp8_th", "nvfp4_4o6k", "mw_nvfp4_4o6k", "ic_bal", "ic_fast"]
    method_labels = {
        "bf16": "BF16 Exact", "fp8_th": "FI-FP8-TH",
        "nvfp4_4o6k": "b12x NVFP4-4k", "mw_nvfp4_4o6k": "MW-NVFP4-4k*",
        "ic_bal": "IsoCast bal", "ic_fast": "IsoCast fast",
    }

    print(f"=== STAGE 5: Free-Running Needle Retrieval (NIAH-S & NIAH-MV): {args.model} ===", flush=True)
    print(f"All needles asserted strictly inside far compressed region [4, far_end); zero teacher forcing.", flush=True)

    json_out = {"model": args.model, "seed": args.seed, "max_gen": args.max_gen, "summary": [], "trials": []}
    cur = 0
    noun_idx = 0
    try:
        s2._init_b12x(H_q, H_kv, D)
        for L, n_tr in zip(lengths, n_trials_list):
            for task_type in ("niah_s", "niah_mv"):
                agg_hits = {m: 0 for m in methods}
                agg_tot = {m: 0 for m in methods}
                agg_exact = {m: 0 for m in methods}

                for ti in range(n_tr):
                    key_name = NOUNS[noun_idx % len(NOUNS)]
                    noun_idx += 1
                    if task_type == "niah_s":
                        # Stratified depths in [0.10, 0.90] spanning far compressed cells
                        depth = 0.10 + 0.80 * (ti / max(1, n_tr - 1)) if n_tr > 1 else 0.50
                        val = str(rng.randint(1000000, 9999999))
                        needles = [(depth, val)]
                    else:
                        depths = [0.15, 0.40, 0.65, 0.85]
                        vals = [str(v) for v in rng.sample(range(1000000, 10000000), 4)]
                        needles = list(zip(depths, vals))

                    h_slice = haystack[cur : cur + L]
                    cur += L
                    prompt_ids, n_pos, far_end = build_niah_prompt_ids(tok, h_slice, L, key_name, needles, task_type)
                    prompt_ids = prompt_ids.to("cuda:0")
                    exp_vals = [v for _, v in needles]
                    res = eval_trial(model, tok, prompt_ids, exp_vals, H_q, H_kv, D, args.max_gen)
                    for m in methods:
                        agg_hits[m] += res[m]["n_hit"]
                        agg_tot[m] += res[m]["n_tot"]
                        agg_exact[m] += int(res[m]["exact_all"])
                    json_out["trials"].append({
                        "L": L, "task": task_type, "trial": ti, "key": key_name,
                        "expected": exp_vals, "needle_positions": n_pos, "far_end": far_end,
                        "results": res,
                    })

                row_sum = {"L": L, "task": task_type, "n_trials": n_tr, "n_needles": agg_tot["bf16"], "methods": {}}
                line_parts = []
                for m in methods:
                    rec_pct = 100.0 * agg_hits[m] / max(1, agg_tot[m])
                    ex_pct = 100.0 * agg_exact[m] / max(1, n_tr)
                    row_sum["methods"][m] = {
                        "label": method_labels[m], "hits": agg_hits[m], "total": agg_tot[m],
                        "recall_pct": rec_pct, "exact_all_pct": ex_pct,
                    }
                    line_parts.append(f"{method_labels[m]}={rec_pct:5.1f}%({agg_hits[m]}/{agg_tot[m]})")
                json_out["summary"].append(row_sum)
                print(f"L={L//1024:3d}K {task_type:<7s} ({n_tr}t/{agg_tot['bf16']:2d}n) | " + " | ".join(line_parts), flush=True)
    finally:
        s2._close_b12x()

    if json_path:
        os.makedirs(os.path.dirname(json_path) or ".", exist_ok=True)
        with open(json_path, "w") as f:
            json.dump(json_out, f, indent=2)
        print(f"\nSaved JSON results to {json_path}", flush=True)
    print(f"Stage 5 (Free-Running NIAH) complete in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
