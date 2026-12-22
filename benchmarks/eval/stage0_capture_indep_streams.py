"""
Stage 0 — Independent Document Streams + Varied Mod-512 Offsets
Captures real KV/Q/SDPA snapshots across 6 layers for any HuggingFace CausalLM (default:
Qwen/Qwen3-30B-A3B-Instruct-2507) at L in {8K, 16K, 32K, 64K, 128K, 256K}.

Design highlights:
  1. Independent Document Streams (zero consecutive-token correlation at 8K-32K & Ragged B=8):
     - 8K, 16K, 32K: 16 genuinely independent non-overlapping documents (16 distinct prefixes,
       16 distinct SB0 gauges, 16 distinct sparsity profiles).
     - 64K:  8 independent documents (each with 2 far-separated query positions spaced 2112 tok for B=16).
     - 128K: 4 independent documents (each with 4 far-separated query positions spaced 2112 tok for B=16).
     - 256K: 2 independent documents (each with 8 far-separated query positions spaced 2112 tok for B=16).
     - Ragged B=8 ([8K, 16K, 32K, 32K, 64K, 128K, 128K, 256K]): 8 genuinely DIFFERENT documents!
  2. Stratified Mod-512 Length Offsets:
     - Each stream d uses L_doc = L - offset_d where offset_d cycles in low-discrepancy order through
       {128, 384, 256, 0, 192, 448, 320, 64} so B=1 hits tail_len=380 (midpoint of [129..640]), and
       B=8/B=16/Ragged cover all 8 offsets evenly (tail_len in [188..636], t_ex in [192..640]).
  3. Proper partial-RoPE / hybrid-layer metadata (`d_rot`, per-layer `inv_freq`, `scaling`) saved in snap.
  4. Exact FP32 online-softmax SDPA reference saved per stream & query position (ascending order;
     `stage3` indexes from the end so B=1 evaluates exact full L_doc!).
"""
import argparse
import gc
import json
import math
import os
import shutil
import sys
import time
from env_utils import default_kv_dir, get_govreport_test_path, get_multihop_corpus_path, setup_paths

setup_paths(need_b12x=False)

import torch
import flashinfer
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import Cache, CacheLayerMixin
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS

import isometric_cascade_attn as ica

DEFAULT_MODEL = "Qwen/Qwen3-30B-A3B-Instruct-2507"
CHUNK_SIZE = 8192

# (target_L, n_indep_docs, queries_per_doc, min_spacing_between_q)
# Spacing=2112 (2048 + 64) at 64K..256K keeps queries far-separated, keeps B=16 mean length >= 94% of target_L,
# AND shifts mod-512 offset by +64 per query so B=8 hits all 8 offsets once and B=16 hits all 8 twice!
CAPTURE_PLAN = [
    (8192,   16, 1, 0),
    (16384,  16, 1, 0),
    (32768,  16, 1, 0),
    (65536,   8, 2, 2112),
    (131072,  4, 4, 2112),
    (262144,  2, 8, 2112),
]
# Low-discrepancy order: d=0 (B=1) hits mod_off=128 (tail=380, exact midpoint of [129..640]);
# n_docs=2 (256K) gets {128, 384}; n_docs=4 (128K) gets {128, 384, 256, 0}; with spacing=2112 (+64 mod 512),
# B=8 covers all 8 offsets exactly once and B=16 covers all 8 exactly twice at EVERY length 8K..256K!
MOD512_OFFSETS = [128, 384, 256, 0, 192, 448, 320, 64]


class _CaptureState:
    save_layers: set = set()
    q_sb0: dict = {}
    q_pts: dict = {}
    wanted_positions: set = set()
    cur_start: int = 0


_CAP = _CaptureState()


def fi_capture_prefill_forward(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    li = module.layer_idx
    if li in _CAP.save_layers:
        T_q = query.shape[2]
        s0 = _CAP.cur_start
        e0 = s0 + T_q
        if s0 == 0 and T_q >= 516 and li not in _CAP.q_sb0:
            _CAP.q_sb0[li] = query[:, :, 4:516, :].detach().cpu()
        for wp in _CAP.wanted_positions:
            if s0 <= wp < e0:
                _CAP.q_pts.setdefault(li, {})[wp] = query[:, :, wp - s0 : wp - s0 + 1, :].detach().cpu()
    with torch.cuda.device(query.device):
        out = flashinfer.single_prefill_with_kv_cache(
            query[0].transpose(0, 1).contiguous(),
            key[0].contiguous(),
            value[0].contiguous(),
            causal=True,
            kv_layout="HND",
            sm_scale=scaling,
        )
    return out.unsqueeze(0), None


ALL_ATTENTION_FUNCTIONS.register("fi_capture_prefill", fi_capture_prefill_forward)
ALL_MASK_ATTENTION_FUNCTIONS.register("fi_capture_prefill", lambda **kwargs: None)


class StaticBF16Layer(CacheLayerMixin):
    is_sliding = False

    def __init__(self, total_len: int):
        super().__init__()
        self.total_len = int(total_len)
        self._seq_len = 0
        self.keys = None
        self.values = None

    def lazy_initialization(self, key_states: torch.Tensor, value_states=None):
        _, H_kv, _, D = key_states.shape
        dev = key_states.device
        self.dtype = key_states.dtype
        self.device = dev
        self.keys = torch.empty((1, H_kv, self.total_len, D), device=dev, dtype=torch.bfloat16)
        self.values = torch.empty((1, H_kv, self.total_len, D), device=dev, dtype=torch.bfloat16)
        self.is_initialized = True

    def update(self, key_states, value_states, *args, **kwargs):
        if not self.is_initialized:
            self.lazy_initialization(key_states)
        s = self._seq_len
        e = s + key_states.shape[2]
        self.keys[:, :, s:e, :] = key_states
        self.values[:, :, s:e, :] = value_states
        self._seq_len = e
        return self.keys[:, :, :e, :], self.values[:, :, :e, :]

    def get_seq_length(self) -> int:
        return self._seq_len

    def get_max_length(self) -> int:
        return self.total_len

    def get_mask_sizes(self, query_length: int) -> tuple[int, int]:
        return self._seq_len + query_length, 0

    def get_max_cache_shape(self) -> int:
        return self.total_len


class StaticBF16Cache(Cache):
    def __init__(self, num_layers: int, total_len: int):
        super().__init__(layer_class_to_replicate=lambda: StaticBF16Layer(total_len))
        self.layers = [StaticBF16Layer(total_len) for _ in range(num_layers)]


def load_disjoint_streams(tok, needed_total: int, start_offset: int = 0) -> torch.Tensor:
    corpus = json.load(open(get_multihop_corpus_path()))
    ids = []
    for art in corpus:
        txt = f"\n\n### {art.get('title', '')}\n{art.get('body', '')}"
        ids.extend(tok.encode(txt, add_special_tokens=(len(ids) == 0)))
        if len(ids) >= start_offset + needed_total:
            break
    if len(ids) < start_offset + needed_total:
        import pyarrow.parquet as pq
        reps = pq.read_table(get_govreport_test_path(), columns=["report"])["report"].to_pylist()
        for r in reps:
            ids.extend(tok.encode("\n\n" + r, add_special_tokens=False))
            if len(ids) >= start_offset + needed_total:
                break
    assert len(ids) >= start_offset + needed_total, f"Corpus too short: {len(ids)} < {start_offset + needed_total}"
    return torch.tensor(ids[start_offset : start_offset + needed_total], dtype=torch.long)


@torch.no_grad()
def exact_fp32_sdpa(q_one: torch.Tensor, k_d: torch.Tensor, v_d: torch.Tensor, L_qi: int, scale: float) -> torch.Tensor:
    _, H_q, _, D = q_one.shape
    H_kv = k_d.shape[1]
    G = H_q // H_kv
    dev = k_d.device
    m_run = torch.full((1, H_kv, G, 1), float("-inf"), device=dev, dtype=torch.float32)
    l_run = torch.zeros((1, H_kv, G, 1), device=dev, dtype=torch.float32)
    o_run = torch.zeros((1, H_kv, G, D), device=dev, dtype=torch.float32)
    qg = q_one.float().view(1, H_kv, G, D) * scale
    for cs in range(0, L_qi, 16384):
        ce = min(L_qi, cs + 16384)
        kc = k_d[:, :, cs:ce, :].float()
        vc = v_d[:, :, cs:ce, :].float()
        sc = torch.einsum("bhgd,bhnd->bhgn", qg, kc)
        bm = sc.amax(dim=-1, keepdim=True)
        mn = torch.maximum(m_run, bm)
        fix = torch.exp(m_run - mn)
        w = torch.exp(sc - mn)
        l_run = l_run * fix + w.sum(dim=-1, keepdim=True)
        o_run = o_run * fix + torch.einsum("bhgn,bhnd->bhgd", w, vc)
        m_run = mn
    return (o_run / l_run).reshape(1, 1, H_q, D).float().cpu()


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--out-dir", default=default_kv_dir())
    ap.add_argument("--layers", default="auto", help="Comma-separated layer indices, or 'auto' for 6 evenly spaced layers")
    ap.add_argument("--max-length", type=int, default=262144, help="Maximum context length to capture (e.g. 131072 for 128K, 32768 for 32K)")
    ap.add_argument("--skip-existing", action="store_true", help="Skip lengths whose indep_kv_<L>.pt already exists (preserving exact stream offsets)")
    ap.add_argument("--start-offset", type=int, default=0)
    args = ap.parse_args()

    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    free_gb = shutil.disk_usage(args.out_dir).free / (1024 ** 3)
    if free_gb < 34.0:
        print(f"WARNING: {args.out_dir} has only {free_gb:.1f} GiB free (full 6-layer capture needs ~31 GiB).", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="balanced", local_files_only=True
    ).eval()
    ica.prepare_isocast_model(model)
    model.config._attn_implementation = "fi_capture_prefill"

    num_layers = len(model.model.layers)
    if args.layers == "auto":
        if num_layers == 48:
            save_layers = [0, 9, 19, 28, 38, 47]
        else:
            save_layers = sorted({int(round(i * (num_layers - 1) / 5.0)) for i in range(6)})
    else:
        save_layers = [int(x) for x in args.layers.split(",")]
    _CAP.save_layers = set(save_layers)
    H_q = int(model.config.num_attention_heads)
    H_kv = int(model.config.num_key_value_heads)
    D = int(getattr(model.config, "head_dim", None) or (model.config.hidden_size // H_q))
    layer_meta = {}
    for li in save_layers:
        attn = model.model.layers[li].self_attn
        d_rot = int(ica.get_module_d_rot(attn, D))
        inv_f = ica.get_module_inv_freq(attn, D, d_rot, torch.device("cpu")) if d_rot > 0 else None
        sc = float(getattr(attn, "scaling", D ** -0.5))
        layer_meta[li] = {
            "d_rot": d_rot,
            "inv_freq": inv_f.detach().cpu() if inv_f is not None else None,
            "scaling": sc,
        }

    plan = [row for row in CAPTURE_PLAN if row[0] <= args.max_length]
    assert plan, f"No capture lengths <= {args.max_length}"
    total_toks_needed = sum(L * n_docs for L, n_docs, _, _ in plan)
    token_pool = load_disjoint_streams(tok, needed_total=total_toks_needed, start_offset=args.start_offset)
    cur_tok = 0

    for target_L, n_docs, q_per_doc, spacing in plan:
        out_path = os.path.join(args.out_dir, f"indep_kv_{target_L}.pt")
        if args.skip_existing and os.path.exists(out_path):
            print(f"Skipping existing {out_path} (advancing stream by {n_docs * target_L:,} tokens)", flush=True)
            cur_tok += n_docs * target_L
            continue
        streams = []
        for d_idx in range(n_docs):
            mod_off = MOD512_OFFSETS[d_idx % len(MOD512_OFFSETS)]
            L_doc = target_L - mod_off
            seq_ids = token_pool[cur_tok : cur_tok + L_doc].unsqueeze(0).to("cuda:0")
            cur_tok += target_L  # advance by full target_L so streams are strictly disjoint

            # Ascending positions ending at exact L_doc - 1 (stage3 indexes from end so B=1 uses exact L_doc!)
            q_positions = [L_doc - 1 - (q_per_doc - 1 - qi) * spacing for qi in range(q_per_doc)]
            assert all(p >= 1024 for p in q_positions)
            _CAP.q_sb0.clear()
            _CAP.q_pts.clear()
            _CAP.wanted_positions = set(q_positions)

            cache = StaticBF16Cache(num_layers, L_doc)
            for cs in range(0, L_doc, CHUNK_SIZE):
                ce = min(L_doc, cs + CHUNK_SIZE)
                _CAP.cur_start = cs
                pos = torch.arange(cs, ce, device=seq_ids.device, dtype=torch.long).unsqueeze(0)
                _ = model(
                    input_ids=seq_ids[:, cs:ce],
                    past_key_values=cache,
                    position_ids=pos,
                    use_cache=True,
                    logits_to_keep=1,
                )

            stream_entry = {
                "doc_idx": d_idx,
                "L_doc": L_doc,
                "mod512_offset": mod_off,
                "q_positions": q_positions,
                "layers": {},
            }
            for li in save_layers:
                attn = model.model.layers[li].self_attn
                dev = attn.o_proj.weight.device
                k_d = cache.layers[li].keys[:, :, :L_doc, :]
                v_d = cache.layers[li].values[:, :, :L_doc, :]
                d_rot = layer_meta[li]["d_rot"]
                sc_l = layer_meta[li]["scaling"]
                lam_v3 = ica.compute_act_sb0_gauge(
                    k_d[:, :, 4:516, :], D=D, q_sb0=_CAP.q_sb0[li].to(dev), d_rot=d_rot
                )
                omega_rms = ica._get_module_omega_rms(attn, H_kv, H_q // H_kv, D, dev)
                q_list = []
                ref_list = []
                kv_lens = []
                for wp in q_positions:
                    q_one = _CAP.q_pts[li][wp].to(dev).contiguous()
                    L_qi = wp + 1
                    kv_lens.append(L_qi)
                    q_list.append(q_one.cpu())
                    ref_list.append(exact_fp32_sdpa(q_one, k_d, v_d, L_qi, sc_l))
                stream_entry["layers"][li] = {
                    "q_list": torch.cat(q_list, dim=0).contiguous(),          # [q_per_doc, H_q, 1, D]
                    "out_sdpa_list": torch.cat(ref_list, dim=0).contiguous(), # [q_per_doc, 1, H_q, D]
                    "kv_lens": kv_lens,
                    "k": k_d.detach().cpu(),
                    "v": v_d.detach().cpu(),
                    "lam_v3": lam_v3.detach().cpu(),
                    "omega_rms": omega_rms.detach().cpu(),
                }
            streams.append(stream_entry)
            del cache
            gc.collect()
            torch.cuda.empty_cache()

        out_path = os.path.join(args.out_dir, f"indep_kv_{target_L}.pt")
        snap = {
            "model": args.model,
            "target_L": target_L,
            "n_indep_docs": n_docs,
            "q_per_doc": q_per_doc,
            "q_spacing": spacing,
            "num_model_layers": num_layers,
            "H_q": H_q,
            "H_kv": H_kv,
            "D": D,
            "layer_meta": layer_meta,
            "save_layers": save_layers,
            "streams": streams,
        }
        torch.save(snap, out_path)
        print(
            f"Saved {out_path} ({n_docs} indep docs x {q_per_doc} q/doc, spacing={spacing}, "
            f"mod512 offsets={[s['mod512_offset'] for s in streams[:8]]}) at t={time.time()-t0:.1f}s",
            flush=True,
        )
        del snap, streams
        gc.collect()

    print(f"Stage 0 (Independent Streams) complete in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
