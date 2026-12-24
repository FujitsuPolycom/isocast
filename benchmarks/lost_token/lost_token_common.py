"""
Shared constants, model geometry, strict far-context bounds, tokenizer utilities,
chat-template builders, SHA-256 manifest verification, and downstream task scorers
for the Adversarial Lost-Token & Per-Layer Softmax Mass Benchmark Suite.
"""
from __future__ import annotations

import difflib
import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

SEED = 20261223
DEFAULT_TRIALS_PER_SLICE = 12

SLICES = [
    "S1_MRCR_Crowding",
    "S2_UUID_Overflow",
    "S3_GraphWalks_TwoTurn",
    "S4_NoLiMa_KinkBand",
    "S5_Chimera_Shift",
]

ALL_QWEN4_QSA_LAYERS = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39]

# Default max generation tokens per slice (free-running greedy decode)
MAX_GEN_BY_SLICE = {
    "S1_MRCR_Crowding": 448,
    "S2_UUID_Overflow": 48,
    "S3_GraphWalks_TwoTurn": 384,
    "S4_NoLiMa_KinkBand": 32,
    "S5_Chimera_Shift": 96,
}


@dataclass(frozen=True)
class ModelSpec:
    slug: str
    model_id: str
    track: str  # "isoindex" or "isocast"
    lengths: tuple[int, ...]
    num_layers: int
    H_q: int
    H_kv: int
    D: int
    qsa_layers: tuple[int, ...] = ()


MODEL_SPECS: dict[str, ModelSpec] = {
    "qwen4_35b_a3b": ModelSpec(
        slug="qwen4_35b_a3b",
        model_id="Qwen/Qwen4-35B-A3B",
        track="isoindex",
        lengths=(32768, 65536, 131072, 262144),
        num_layers=40,
        H_q=16,
        H_kv=2,
        D=256,
        qsa_layers=tuple(ALL_QWEN4_QSA_LAYERS),
    ),
    "qwen3_30b_a3b": ModelSpec(
        slug="qwen3_30b_a3b",
        model_id="Qwen/Qwen3-30B-A3B-Instruct-2507",
        track="isocast",
        lengths=(32768, 65536, 131072, 262144),
        num_layers=48,
        H_q=32,
        H_kv=4,
        D=128,
    ),
    "llama31_8b": ModelSpec(
        slug="llama31_8b",
        model_id="meta-llama/Llama-3.1-8B-Instruct",
        track="isocast",
        lengths=(32768, 65536, 131072),
        num_layers=32,
        H_q=32,
        H_kv=8,
        D=128,
    ),
    "mistral_7b": ModelSpec(
        slug="mistral_7b",
        model_id="mistralai/Mistral-7B-Instruct-v0.3",
        track="isocast",
        lengths=(8192, 16384, 32768),
        num_layers=32,
        H_q=32,
        H_kv=8,
        D=128,
    ),
}

MODEL_ID_TO_SLUG = {spec.model_id: slug for slug, spec in MODEL_SPECS.items()}


def get_model_spec(model_or_slug: str) -> ModelSpec:
    if model_or_slug in MODEL_SPECS:
        return MODEL_SPECS[model_or_slug]
    if model_or_slug in MODEL_ID_TO_SLUG:
        return MODEL_SPECS[MODEL_ID_TO_SLUG[model_or_slug]]
    raise ValueError(f"Unknown model or slug: {model_or_slug!r}. Expected one of {list(MODEL_SPECS)}")


def worktree_root() -> Path:
    return Path(__file__).resolve().parents[2]


def default_suite_dir() -> Path:
    env = os.environ.get("LOST_TOKEN_SUITE_DIR", "").strip()
    if env:
        return Path(env)
    return worktree_root() / "data" / "lost_token_suite"


def default_results_dir() -> Path:
    env = os.environ.get("LOST_TOKEN_RESULTS_DIR", "").strip()
    if env:
        return Path(env)
    return worktree_root() / "results" / "lost_token_study"


# =============================================================================
# Strict Far-Context Target Placement Bounds (Ground Rule 3)
# =============================================================================

def isocast_far_end(
    T_pre: int,
    sink_tokens: int = 4,
    local_exact_tokens: int = 128,
    super_block: int = 512,
) -> int:
    """
    Exclusive upper bound T_far of IsoCast's closed 512-token far super-blocks [4, T_far)
    when prefill length is T_pre (query at index T_pre attends to keys [0..T_pre]).
    Matches `isometric_cascade_attn.py`:
        far_span = max(0, ((T_pre - 1 - 128 - 4) // 512) * 512)
        T_far = 4 + far_span
    """
    far_span = max(0, ((T_pre - 1 - local_exact_tokens - sink_tokens) // super_block) * super_block)
    return sink_tokens + far_span


def isoindex_far_end(
    T_k: int,
    group_size: int = 4,
    min_query_gap: int = 1024,
) -> int:
    """
    Exclusive upper bound of IsoIndex far compressed closed r=4 groups:
      - strictly outside the 3-token raw ring: i < (T_k // 4) * 4
      - strictly at least 1,024 tokens before the query token: i < T_k - 1024
    """
    closed_end = (T_k // group_size) * group_size
    return max(0, min(closed_end, T_k - min_query_gap))


def strict_far_upper_bound(prompt_len: int, track: str = "both") -> int:
    """
    Return exclusive upper bound for valid ground-truth far-context token indices.
    For a prompt of length `prompt_len`, decode step 0 feeds token at index `T_k = prompt_len - 1`
    (so prefill length is `T_pre = prompt_len - 1` and query position is `T_k = prompt_len - 1`).
    """
    T_pre = prompt_len - 1
    T_k = prompt_len - 1
    ic_end = isocast_far_end(T_pre)
    ii_end = isoindex_far_end(T_k)
    if track == "isocast":
        return ic_end
    if track == "isoindex":
        return ii_end
    if track == "both":
        return min(ic_end, ii_end)
    raise ValueError(f"Unknown track: {track!r}")


def assert_strict_far_placement(
    target_token_ids: Sequence[int],
    prompt_len: int,
    track: str = "both",
    sink_tokens: int = 4,
    context_label: str = "",
) -> dict[str, int]:
    """
    Hard assertion enforcing Ground Rule 3 on every ground-truth target token index:
      - Non-empty span
      - IsoCast: strictly inside closed 512-token super-blocks [4, T_far)
      - IsoIndex: strictly inside closed r=4 key groups outside raw ring AND i < T_k - 1024
    Returns placement metadata dict.
    """
    if not target_token_ids:
        raise AssertionError(f"{context_label}: gt_target_token_ids is empty")
    T_pre = prompt_len - 1
    T_k = prompt_len - 1
    ic_end = isocast_far_end(T_pre, sink_tokens=sink_tokens)
    ii_end = isoindex_far_end(T_k)
    closed_r4_end = (T_k // 4) * 4
    min_i = int(min(target_token_ids))
    max_i = int(max(target_token_ids))

    if min_i < sink_tokens:
        raise AssertionError(
            f"{context_label}: target token {min_i} intrudes into sink window [0, {sink_tokens})"
        )
    if track in ("isocast", "both"):
        if max_i >= ic_end:
            raise AssertionError(
                f"{context_label}: target token {max_i} >= IsoCast T_far={ic_end} "
                f"(prompt_len={prompt_len}, trailing_local={T_pre - ic_end + 1})"
            )
    if track in ("isoindex", "both"):
        if max_i >= closed_r4_end:
            raise AssertionError(
                f"{context_label}: target token {max_i} intrudes into IsoIndex raw ring [{closed_r4_end}, {T_k}]"
            )
        if max_i >= T_k - 1024:
            raise AssertionError(
                f"{context_label}: target token {max_i} violates i < T_k - 1024 ({T_k - 1024})"
            )
    return {
        "min_target_pos": min_i,
        "max_target_pos": max_i,
        "isocast_far_end": ic_end,
        "isoindex_far_end": ii_end,
        "closed_r4_end": closed_r4_end,
        "prompt_len": prompt_len,
    }


# =============================================================================
# Tokenizer & Chat-Template Helpers (CPU-only, Real Local Tokenizers)
# =============================================================================

def load_real_tokenizer(model_or_slug: str):
    """Load the exact real Hugging Face tokenizer from local cache (handles Qwen4 tokenizer-compat)."""
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    spec = get_model_spec(model_or_slug)
    snap_dir = snapshot_download(spec.model_id, local_files_only=True)
    compat_dir = os.path.join(snap_dir, "tokenizer-compat")
    tok_dir = compat_dir if os.path.isdir(compat_dir) else snap_dir
    tok = AutoTokenizer.from_pretrained(tok_dir, local_files_only=True)
    return tok


def chat_wrap_parts(
    tok,
    model_slug: str,
    header_txt: str,
    question_txt: str,
    system_txt: str | None = None,
) -> tuple[list[int], list[int]]:
    """
    Return (pre_ids, post_ids) wrapping `header_txt + <BODY> + question_txt` in the exact
    chat template for each model (with thinking disabled on Qwen4 so answers are direct).
    """
    sentinel = "<<<LOST_TOKEN_SENTINEL_BODY>>>"
    if model_slug == "qwen4_35b_a3b":
        sys_msg = system_txt if system_txt is not None else "Reasoning effort is set to off."
        pre = f"<|im_start|>system\n{sys_msg}<|im_end|>\n<|im_start|>user\n{header_txt}"
        post = f"{question_txt}<|im_end|>\n<|im_start|>assistant\n<think></think>"
        return (
            tok.encode(pre, add_special_tokens=False),
            tok.encode(post, add_special_tokens=False),
        )

    messages = []
    if system_txt:
        messages.append({"role": "system", "content": system_txt})
    messages.append({"role": "user", "content": header_txt + sentinel + question_txt})
    if hasattr(tok, "apply_chat_template") and tok.chat_template:
        full_tmpl = tok.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        pre_txt, post_txt = full_tmpl.split(sentinel, 1)
        return (
            tok.encode(pre_txt, add_special_tokens=False),
            tok.encode(post_txt, add_special_tokens=False),
        )
    return (
        tok.encode(header_txt, add_special_tokens=True),
        tok.encode(question_txt + "\nAnswer:", add_special_tokens=False),
    )


def format_turn2_continuation_ids(
    tok,
    model_slug: str,
    turn1_assistant_text: str,
    turn2_user_text: str,
) -> list[int]:
    """
    Format the Turn-1 assistant close + Turn-2 user follow-up + assistant generation prompt
    appended directly onto the SAME live KV cache for S3_GraphWalks_TwoTurn.
    """
    if model_slug == "qwen4_35b_a3b":
        txt = (
            f"{turn1_assistant_text}<|im_end|>\n"
            f"<|im_start|>user\n{turn2_user_text}<|im_end|>\n"
            f"<|im_start|>assistant\n<think></think>"
        )
        return tok.encode(txt, add_special_tokens=False)
    if model_slug == "qwen3_30b_a3b":
        txt = (
            f"{turn1_assistant_text}<|im_end|>\n"
            f"<|im_start|>user\n{turn2_user_text}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
        return tok.encode(txt, add_special_tokens=False)
    if model_slug == "llama31_8b":
        txt = (
            f"{turn1_assistant_text}<|eot_id|>"
            f"<|start_header_id|>user<|end_header_id|>\n\n{turn2_user_text}<|eot_id|>"
            f"<|start_header_id|>assistant<|end_header_id|>\n\n"
        )
        return tok.encode(txt, add_special_tokens=False)
    if model_slug == "mistral_7b":
        txt = f"{turn1_assistant_text}</s>[INST] {turn2_user_text} [/INST]"
        return tok.encode(txt, add_special_tokens=False)
    txt = f"{turn1_assistant_text}\n\nUser: {turn2_user_text}\nAssistant:"
    return tok.encode(txt, add_special_tokens=False)


# =============================================================================
# SHA-256 Provenance & Manifest Helpers
# =============================================================================

def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_int_list(vals: Sequence[int]) -> str:
    h = hashlib.sha256()
    # Deterministic 4-byte little-endian digest
    buf = bytearray(4 * len(vals))
    for idx, v in enumerate(vals):
        iv = int(v) & 0xFFFFFFFF
        o = idx * 4
        buf[o] = iv & 0xFF
        buf[o + 1] = (iv >> 8) & 0xFF
        buf[o + 2] = (iv >> 16) & 0xFF
        buf[o + 3] = (iv >> 24) & 0xFF
    h.update(buf)
    return h.hexdigest()


def verify_manifest(manifest_path: str | Path) -> dict[str, Any]:
    manifest_path = Path(manifest_path)
    manifest = json.loads(manifest_path.read_text())
    base_dir = manifest_path.parent
    checked = 0
    for entry in manifest.get("shards", []):
        p = base_dir / entry["relpath"]
        if not p.exists():
            raise FileNotFoundError(f"Missing suite shard: {p}")
        actual = sha256_file(p)
        if actual != entry["sha256"]:
            raise ValueError(
                f"SHA-256 mismatch on {p}: expected {entry['sha256']}, got {actual}"
            )
        checked += 1
    return {"manifest": manifest, "shards_verified": checked}


# =============================================================================
# Downstream Task Accuracy Scorers (All 5 Adversarial Slices)
# =============================================================================

_UUID4_RE = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)
_HEX_NODE_RE = re.compile(r"\b[0-9a-fA-F]{8,12}\b")


def score_s1_mrcr(pred_text: str, expected_answer: str, random_prefix: str) -> dict[str, float]:
    """
    Official OpenAI MRCR scoring:
      - Requires `random_prefix` at the start of response (after stripping leading whitespace).
      - Computes `difflib.SequenceMatcher(None, pred_body, exp_body).ratio()`.
      - Also reports `raw_seq_ratio` without prefix gating for diagnostic breakdown.
    """
    pred_s = pred_text.strip()
    exp_s = expected_answer.strip()
    exp_body = exp_s[len(random_prefix):] if exp_s.startswith(random_prefix) else exp_s
    has_prefix = pred_s.startswith(random_prefix)
    if has_prefix:
        pred_body = pred_s[len(random_prefix):]
        seq_ratio = difflib.SequenceMatcher(None, pred_body, exp_body).ratio()
        raw_ratio = seq_ratio
    else:
        # Check if prefix appears slightly later or score raw body similarity for diagnostics
        idx = pred_s.find(random_prefix)
        pred_body = pred_s[idx + len(random_prefix):] if idx >= 0 else pred_s
        raw_ratio = difflib.SequenceMatcher(None, pred_body, exp_body).ratio()
        seq_ratio = 0.0
    return {
        "primary_score": float(seq_ratio),
        "mrcr_seq_ratio": float(seq_ratio),
        "raw_seq_ratio": float(raw_ratio),
        "prefix_match": float(1.0 if has_prefix else 0.0),
    }


def score_s2_uuid(pred_text: str, expected_uuid: str) -> dict[str, float]:
    """Exact UUID4 extraction & match."""
    exp_low = expected_uuid.strip().lower()
    matches = [m.group(0).lower() for m in _UUID4_RE.finditer(pred_text)]
    exact = 1.0 if (len(matches) > 0 and matches[0] == exp_low) else 0.0
    any_match = 1.0 if (exp_low in matches) else 0.0
    return {
        "primary_score": float(exact),
        "uuid_exact_first": float(exact),
        "uuid_in_output": float(any_match),
    }


def _extract_graph_nodes(pred_text: str) -> set[str]:
    lines = [ln.strip() for ln in pred_text.strip().splitlines() if ln.strip()]
    # Prefer the explicit "Final Answer: [...]" line (matching openai/graphwalks)
    target_line = None
    for ln in reversed(lines):
        if "final answer" in ln.lower():
            target_line = ln
            break
    if target_line is None and lines:
        target_line = lines[-1]
    if target_line is None:
        return set()
    m = re.search(r"\[([^\]]*)\]", target_line)
    span = m.group(1) if m else target_line
    # Extract hex node IDs or comma-separated alphanumeric node names
    hex_ids = [h.lower() for h in _HEX_NODE_RE.findall(span)]
    if hex_ids:
        return set(hex_ids)
    toks = [t.strip().strip("'\"`").lower() for t in span.split(",") if t.strip().strip("'\"`")]
    return set(t for t in toks if re.fullmatch(r"[a-z0-9_]+", t))


def score_s3_graphwalks(pred_text: str, expected_nodes: Sequence[str]) -> dict[str, float]:
    """Exact node set-F1, precision, recall, and exact set match (matching openai/graphwalks)."""
    exp_set = {str(n).strip().lower() for n in expected_nodes}
    pred_set = _extract_graph_nodes(pred_text)
    if not exp_set and not pred_set:
        prec = rec = f1 = 1.0
    elif not pred_set or not exp_set:
        prec = rec = f1 = 0.0
    else:
        inter = len(exp_set & pred_set)
        prec = inter / len(pred_set)
        rec = inter / len(exp_set)
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    exact = 1.0 if (pred_set == exp_set) else 0.0
    return {
        "primary_score": float(f1),
        "set_f1": float(f1),
        "precision": float(prec),
        "recall": float(rec),
        "exact_set": float(exact),
    }


def _norm_words(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", s.lower())


def score_s4_nolima(
    pred_text: str,
    expected_char: str,
    distractor_chars: Sequence[str] = (),
) -> dict[str, float]:
    """Exact character match + token-level F1 for Adobe NoLiMa associative needles."""
    low = pred_text.strip().lower()
    exp_low = expected_char.strip().lower()
    has_exp = bool(re.search(rf"\b{re.escape(exp_low)}\b", low))
    has_dist = any(
        bool(re.search(rf"\b{re.escape(d.strip().lower())}\b", low))
        for d in distractor_chars
        if d.strip().lower() != exp_low
    )
    exact = 1.0 if (has_exp and not has_dist) else 0.0

    # Token-level F1 on first non-empty line
    first_ln = low.splitlines()[0] if low.splitlines() else ""
    p_toks = _norm_words(first_ln)
    e_toks = _norm_words(exp_low)
    if not p_toks or not e_toks:
        f1 = 0.0
    else:
        common = sum(min(p_toks.count(w), e_toks.count(w)) for w in set(e_toks))
        if common == 0:
            f1 = 0.0
        else:
            prec = common / len(p_toks)
            rec = common / len(e_toks)
            f1 = 2.0 * prec * rec / (prec + rec)
    return {
        "primary_score": float(exact),
        "exact_match": float(exact),
        "token_f1": float(f1),
        "mentioned_expected": float(1.0 if has_exp else 0.0),
    }


def _norm_code_expr(s: str) -> str:
    """Canonicalize code expression spacing around operators without losing identifier/operator identity."""
    s = s.strip().strip("`'\";")
    # Remove balanced outer parentheses around the entire expression
    while len(s) >= 2 and s[0] == "(" and s[-1] == ")":
        depth = 0
        ok = True
        for i, ch in enumerate(s):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0 and i < len(s) - 1:
                    ok = False
                    break
        if ok and depth == 0:
            s = s[1:-1].strip()
        else:
            break
    # Canonical single spaces around operators and tokens
    s = re.sub(r"\s*(<=|>=|==|!=|<|>|\+|-)\s*", r" \1 ", s)
    return re.sub(r"\s+", " ", s).strip()


def score_s5_chimera(
    pred_text: str,
    bug_expr: str,
    fix_expr: str,
    bug_op: str,
    fix_op: str,
    fn_name: str = "",
) -> dict[str, float]:
    """
    Strict exact bug-localization + 1-token fix scorer for S5_Chimera_Shift.
    Expected response format: `BUG: <bug_expr> -> FIX: <fix_expr>`.
    Requires canonical exact expression match (identifiers + operator) in BOTH clauses;
    rejects wrong variables, hallucinated lines, or stray operator substrings.
    """
    norm_pred = re.sub(r"\s+", " ", pred_text.strip())
    norm_bug = _norm_code_expr(bug_expr)
    norm_fix = _norm_code_expr(fix_expr)
    bug_pat = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(norm_bug)}(?![A-Za-z0-9_])")
    fix_pat = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(norm_fix)}(?![A-Za-z0-9_])")

    m_split = re.search(r"BUG\s*:\s*(.+?)\s*(?:->|=>|\n)\s*FIX\s*:\s*(.+)", norm_pred, re.IGNORECASE)
    if m_split:
        bug_part = _norm_code_expr(m_split.group(1))
        fix_part = _norm_code_expr(m_split.group(2))
        loc_exact = bool(bug_pat.search(bug_part))
        fix_exact = bool(fix_pat.search(fix_part)) and (not bool(bug_pat.search(fix_part)))
    else:
        # Strict fallback only if BOTH exact canonical expressions appear unambiguously without contradicting
        pred_canon = _norm_code_expr(norm_pred)
        loc_exact = bool(bug_pat.search(pred_canon))
        fix_exact = bool(fix_pat.search(pred_canon))

    both = bool(loc_exact and fix_exact)
    return {
        "primary_score": float(1.0 if both else 0.0),
        "loc_exact": float(1.0 if loc_exact else 0.0),
        "fix_exact": float(1.0 if fix_exact else 0.0),
        "both_exact": float(1.0 if both else 0.0),
    }


def score_slice_output(slice_name: str, pred_text: str, meta: dict[str, Any], turn: int = 1) -> dict[str, float]:
    if slice_name == "S1_MRCR_Crowding":
        return score_s1_mrcr(pred_text, meta["expected_answer"], meta["random_prefix"])
    if slice_name == "S2_UUID_Overflow":
        return score_s2_uuid(pred_text, meta["expected_uuid"])
    if slice_name == "S3_GraphWalks_TwoTurn":
        key = "expected_nodes_turn1" if turn == 1 else "expected_nodes_turn2"
        return score_s3_graphwalks(pred_text, meta[key])
    if slice_name == "S4_NoLiMa_KinkBand":
        return score_s4_nolima(pred_text, meta["expected_char"], meta.get("distractor_chars", []))
    if slice_name == "S5_Chimera_Shift":
        return score_s5_chimera(
            pred_text,
            bug_expr=meta["bug_expr"],
            fix_expr=meta["fix_expr"],
            bug_op=meta["bug_op"],
            fix_op=meta["fix_op"],
            fn_name=meta.get("fn_name", ""),
        )
    raise ValueError(f"Unknown slice_name: {slice_name!r}")
