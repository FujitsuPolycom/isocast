"""
Phase 1: Deterministic 5-Slice Adversarial "Lost-Token" Stress Dataset Builder.

Builds tokenizer-aligned evaluation suites across target models & context lengths:
  - Qwen/Qwen4-35B-A3B               : 32K, 64K, 128K, 256K
  - Qwen/Qwen3-30B-A3B-Instruct-2507 : 32K, 64K, 128K, 256K
  - meta-llama/Llama-3.1-8B-Instruct : 32K, 64K, 128K
  - mistralai/Mistral-7B-Instruct-v0.3: 8K, 16K, 32K

With 12 trials per (slice, length) and fixed SEED = 20261223 across five adversarial slices:
  1. S1_MRCR_Crowding      (real openai/mrcr 8-needle multi-turn verbatim copy)
  2. S2_UUID_Overflow      (HELMET/RULER-MK-UUID high-entropy dict crowding + mod-4/mod-32 straddling)
  3. S3_GraphWalks_TwoTurn (openai/graphwalks format branching BFS d=2,3 b=6 + Turn-2 query shift)
  4. S4_NoLiMa_KinkBand    (official adobe-research/NoLiMa 1- & 2-hop zero-lexical-overlap needles in disjoint GovReport)
  5. S5_Chimera_Shift      (clean English prose prefix -> abrupt Rust/C++ + Markdown tables + CJK logs + 1-token bug diffs adjacent to massive-activation delimiters)

Every example enforces Ground Rule 3 (strict far-context placement for BOTH IsoCast and IsoIndex)
and writes compact zstd-compressed Parquet shards plus a SHA-256 provenance manifest.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

SCRIPT_DIR = Path(__file__).resolve().parent
WORKTREE_ROOT = SCRIPT_DIR.parent.parent
for p in (str(WORKTREE_ROOT), str(SCRIPT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from lost_token_common import (
    DEFAULT_TRIALS_PER_SLICE,
    MODEL_SPECS,
    SEED,
    SLICES,
    assert_strict_far_placement,
    chat_wrap_parts,
    default_suite_dir,
    format_turn2_continuation_ids,
    get_model_spec,
    load_real_tokenizer,
    sha256_file,
    sha256_int_list,
    strict_far_upper_bound,
)


# =============================================================================
# Public Dataset Source Loaders (Real HF Datasets, Provenance Tracked)
# =============================================================================

class PublicSources:
    """Loads all real public dataset files from local HF cache and records their SHA-256 digests."""

    def __init__(self, allow_download: bool = False):
        local_only = not allow_download
        self.provenance: dict[str, dict[str, str]] = {}

        def _fetch(key: str, repo_id: str, filename: str) -> str:
            path = hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                repo_type="dataset",
                local_files_only=local_only,
            )
            self.provenance[key] = {
                "repo_id": repo_id,
                "filename": filename,
                "resolved_path": str(Path(path).resolve()),
                "sha256": sha256_file(path),
            }
            return path

        self.mrcr0_path = _fetch("mrcr_8needle_0", "openai/mrcr", "8needle/8needle_0.parquet")
        self.mrcr1_path = _fetch("mrcr_8needle_1", "openai/mrcr", "8needle/8needle_1.parquet")
        self.gw_path = _fetch("graphwalks_128k", "openai/graphwalks", "graphwalks_128k_and_shorter.parquet")
        self.nolima_main_path = _fetch("nolima_main", "amodaresi/NoLiMa", "needlesets/needle_set.json")
        self.nolima_hard_path = _fetch("nolima_hard", "amodaresi/NoLiMa", "needlesets/needle_set_hard.json")
        self.gov_val_path = _fetch("govreport_val", "ccdv/govreport-summarization", "document/validation-00000-of-00001.parquet")
        self.gov_train0_path = _fetch("govreport_train0", "ccdv/govreport-summarization", "document/train-00000-of-00002.parquet")
        self.mhr_path = _fetch("multihoprag_corpus", "yixuantt/MultiHopRAG", "corpus.json")
        self.hep_cpp_path = _fetch("humanevalpack_cpp", "bigcode/humanevalpack", "cpp/test-00000-of-00001.parquet")
        self.hep_rust_path = _fetch("humanevalpack_rust", "bigcode/humanevalpack", "rust/test-00000-of-00001.parquet")

        self._mrcr_examples: list[dict[str, Any]] | None = None
        self._mrcr_distractor_turns: list[tuple[str, str]] | None = None
        self._nolima_items: list[dict[str, Any]] | None = None
        self._gov_reports: list[str] | None = None
        self._prose_articles: list[str] | None = None
        self._code_blocks: list[str] | None = None
        self._bug_templates: list[dict[str, Any]] | None = None

    def load_mrcr_pool(self) -> tuple[list[dict[str, Any]], list[tuple[str, str]]]:
        if self._mrcr_examples is not None:
            return self._mrcr_examples, self._mrcr_distractor_turns  # type: ignore

        examples = []
        distractor_pool: list[tuple[str, str]] = []
        for path in (self.mrcr0_path, self.mrcr1_path):
            tbl = pq.read_table(path)
            n_rows = len(tbl)
            for i in range(n_rows):
                msgs = json.loads(tbl["prompt"][i].as_py())
                didx = int(tbl["desired_msg_index"][i].as_py())
                ans = str(tbl["answer"][i].as_py())
                pref = str(tbl["random_string_to_prepend"][i].as_py())
                if didx < 0 or didx + 1 >= len(msgs):
                    continue
                if msgs[didx]["role"] != "user" or msgs[didx + 1]["role"] != "assistant":
                    continue
                body = ans[len(pref):] if ans.startswith(pref) else ans
                if msgs[didx + 1]["content"] != body:
                    continue
                target_u = msgs[didx]["content"].strip().lower()
                needle_u_idxs = [
                    j
                    for j in range(len(msgs) - 1)
                    if msgs[j]["role"] == "user"
                    and msgs[j + 1]["role"] == "assistant"
                    and msgs[j]["content"].strip().lower() == target_u
                ]
                if len(needle_u_idxs) != 8 or didx not in needle_u_idxs:
                    continue
                needle_set = set(needle_u_idxs)
                # Collect real distractor (user, assistant) pairs from non-needle turns
                row_distractors = []
                j = 0
                while j + 1 < len(msgs) - 1:
                    if msgs[j]["role"] == "user" and msgs[j + 1]["role"] == "assistant":
                        if j not in needle_set:
                            u_t, a_t = msgs[j]["content"], msgs[j + 1]["content"]
                            if 40 <= len(a_t) <= 3000 and not u_t.startswith("Here are some examples"):
                                row_distractors.append((u_t, a_t))
                                if len(distractor_pool) < 6000:
                                    distractor_pool.append((u_t, a_t))
                        j += 2
                    else:
                        j += 1

                # Filter target body length to multi-hundred-token verbatim copy (tractable within 384 gen tokens)
                if 200 <= len(body) <= 1350:
                    needle_pairs = [(msgs[u]["content"], msgs[u + 1]["content"]) for u in needle_u_idxs]
                    target_occ_0idx = needle_u_idxs.index(didx)
                    examples.append({
                        "source_row": i,
                        "source_file": Path(path).name,
                        "needle_pairs": needle_pairs,
                        "target_occ_0idx": target_occ_0idx,
                        "final_question": msgs[-1]["content"],
                        "expected_answer": ans,
                        "random_prefix": pref,
                        "row_distractors": row_distractors,
                    })

        assert len(examples) >= 48, f"Expected >=48 valid 8-needle MRCR examples, got {len(examples)}"
        assert len(distractor_pool) >= 500, f"Expected >=500 MRCR distractor turns, got {len(distractor_pool)}"
        self._mrcr_examples = examples
        self._mrcr_distractor_turns = distractor_pool
        return examples, distractor_pool

    def load_nolima_items(self) -> list[dict[str, Any]]:
        if self._nolima_items is not None:
            return self._nolima_items
        items = []
        seen = set()
        for src_name, path in (("needle_set.json", self.nolima_main_path), ("needle_set_hard.json", self.nolima_hard_path)):
            data = json.load(open(path))
            for entry in data:
                eid = entry["id"]
                chars = list(entry["character_set"])
                needle_tmpl = entry["needle"]
                questions = entry.get("questions", {})
                tests = entry.get("tests", {})
                for tid, tspec in tests.items():
                    args = list(tspec["input_args"])
                    for hop_name, q_tmpl in questions.items():
                        key = (eid, tid, hop_name)
                        if key in seen:
                            continue
                        seen.add(key)
                        # Substitute {1}, {2}, {3} placeholders in needle & question
                        n_t = needle_tmpl
                        q_t = q_tmpl
                        for ai, aval in enumerate(args, start=1):
                            n_t = n_t.replace(f"{{{ai}}}", aval)
                            q_t = q_t.replace(f"{{{ai}}}", aval)
                        if "{" in q_t:
                            continue
                        # Verify zero lexical overlap on content words (>=4 chars) between needle and question
                        n_words = set(re.findall(r"[a-z]{4,}", n_t.replace("{CHAR}", "").lower()))
                        q_words = set(re.findall(r"[a-z]{4,}", q_t.lower()))
                        stop = {"which", "character", "been", "lives", "next", "with", "from", "that", "this", "have", "about", "what", "where", "when", "after", "before", "into", "over", "under", "actually", "finally", "hours", "original"}
                        if (n_words - stop) & (q_words - stop):
                            continue
                        # Collect sibling test args for distractors
                        sibling_args = [
                            list(v["input_args"])
                            for k2, v in tests.items()
                            if k2 != tid
                        ]
                        items.append({
                            "source_file": src_name,
                            "template_id": eid,
                            "test_id": tid,
                            "hop_type": hop_name,
                            "needle_template": n_t,
                            "needle_raw_template": needle_tmpl,
                            "question": q_t,
                            "character_set": chars,
                            "target_args": args,
                            "sibling_args": sibling_args,
                        })
        assert len(items) >= 24, f"Expected >=24 zero-overlap NoLiMa items, got {len(items)}"
        self._nolima_items = items
        return items

    def load_disjoint_govreport(self) -> list[str]:
        """Validation + Train-0 GovReport splits (100% disjoint from prior test-split evaluations)."""
        if self._gov_reports is not None:
            return self._gov_reports
        reps = []
        for p in (self.gov_val_path, self.gov_train0_path):
            tbl = pq.read_table(p, columns=["report"])
            for r in tbl["report"].to_pylist():
                if r and len(r) > 2000:
                    reps.append(r)
        self._gov_reports = reps
        return reps

    def load_prose_prefix_articles(self) -> list[str]:
        """Clean English prose articles for S5_Chimera_Shift prefix (0..8K)."""
        if self._prose_articles is not None:
            return self._prose_articles
        corpus = json.load(open(self.mhr_path))
        arts = []
        for art in corpus:
            body = art.get("body", "").strip()
            title = art.get("title", "").strip()
            if len(body) >= 600:
                arts.append(f"### {title}\n\n{body}\n\n")
        self._prose_articles = arts
        return arts

    def load_code_and_bugs(self) -> tuple[list[str], list[dict[str, Any]]]:
        """Real C++ & Rust code snippets from HumanEvalPack + deterministic 1-token operator bug diffs."""
        if self._code_blocks is not None and self._bug_templates is not None:
            return self._code_blocks, self._bug_templates

        code_blocks = []
        for lang, path in (("cpp", self.hep_cpp_path), ("rust", self.hep_rust_path)):
            tbl = pq.read_table(path)
            for i in range(len(tbl)):
                decl = str(tbl["declaration"][i].as_py() or "")
                sol = str(tbl["canonical_solution"][i].as_py() or "")
                ep = str(tbl["entry_point"][i].as_py() or f"fn_{i}")
                hdr = f"// [{lang.upper()}] file: src/modules/{lang}/{ep}.{ 'rs' if lang == 'rust' else 'cpp' }\n"
                code_blocks.append(hdr + decl + sol + "\n};\n")

        # Curated 1-token bug-diff templates styled identically to Rust/C++ systems kernels
        # with unambiguous invariants in docstrings and exact 1-token operator/off-by-one diffs!
        bug_templates = [
            {
                "lang": "rust",
                "base_fn": "check_ring_capacity",
                "doc": "/// Returns true iff `used` is strictly less than `capacity` (exclusive upper bound).",
                "sig": "pub fn {fn_name}(used: usize, capacity: usize) -> bool {{\n    let active = used;\n",
                "bug_line": "    if active <= capacity { return true; }",
                "fix_line": "    if active < capacity { return true; }",
                "bug_expr": "active <= capacity",
                "fix_expr": "active < capacity",
                "bug_op": "<=",
                "fix_op": "<",
                "tail": "\n    false\n}",
            },
            {
                "lang": "cpp",
                "base_fn": "verify_checksum_match",
                "doc": "// Returns 1 iff computed checksum `actual` equals `expected`.",
                "sig": "int {fn_name}(uint32_t actual, uint32_t expected) {{\n    uint32_t diff_tag = actual ^ 0u;\n",
                "bug_line": "    if (diff_tag != expected) { return 1; }",
                "fix_line": "    if (diff_tag == expected) { return 1; }",
                "bug_expr": "diff_tag != expected",
                "fix_expr": "diff_tag == expected",
                "bug_op": "!=",
                "fix_op": "==",
                "tail": "\n    return 0;\n}",
            },
            {
                "lang": "rust",
                "base_fn": "scan_prefix_slots",
                "doc": "/// Sums valid elements `buf[0..n]` without out-of-bounds access at index `n`.",
                "sig": "pub fn {fn_name}(buf: &[i64], n: usize) -> i64 {{\n    let mut acc: i64 = 0;\n    let mut i: usize = 0;\n",
                "bug_line": "    while i <= n { acc += buf[i]; i += 1; }",
                "fix_line": "    while i < n { acc += buf[i]; i += 1; }",
                "bug_expr": "i <= n",
                "fix_expr": "i < n",
                "bug_op": "<=",
                "fix_op": "<",
                "tail": "\n    acc\n}",
            },
            {
                "lang": "cpp",
                "base_fn": "is_nonempty_page",
                "doc": "// Returns true iff `count` is strictly greater than zero.",
                "sig": "bool {fn_name}(int count) {{\n    int n_items = count;\n",
                "bug_line": "    return n_items >= 0;",
                "fix_line": "    return n_items > 0;",
                "bug_expr": "n_items >= 0",
                "fix_expr": "n_items > 0",
                "bug_op": ">=",
                "fix_op": ">",
                "tail": "\n}",
            },
            {
                "lang": "rust",
                "base_fn": "reject_stale_epoch",
                "doc": "/// Returns Err when `epoch` does NOT equal `current_epoch`, and Ok when they match.",
                "sig": "pub fn {fn_name}(epoch: u64, current_epoch: u64) -> Result<(), u64> {{\n",
                "bug_line": "    if epoch == current_epoch { return Err(epoch); }",
                "fix_line": "    if epoch != current_epoch { return Err(epoch); }",
                "bug_expr": "epoch == current_epoch",
                "fix_expr": "epoch != current_epoch",
                "bug_op": "==",
                "fix_op": "!=",
                "tail": "\n    Ok(())\n}",
            },
            {
                "lang": "cpp",
                "base_fn": "last_valid_slot_index",
                "doc": "// Returns the 0-based index of the last valid slot in an array of length `len` (len >= 1), i.e. `len - 1`.",
                "sig": "int {fn_name}(int len) {{\n    if (len <= 0) return -1;\n",
                "bug_line": "    int last_idx = len + 1;",
                "fix_line": "    int last_idx = len - 1;",
                "bug_expr": "len + 1",
                "fix_expr": "len - 1",
                "bug_op": "+",
                "fix_op": "-",
                "tail": "\n    return last_idx;\n}",
            },
            {
                "lang": "rust",
                "base_fn": "exceeds_high_watermark",
                "doc": "/// Triggers flush iff `bytes_used` is greater than or equal to `watermark` (inclusive threshold).",
                "sig": "pub fn {fn_name}(bytes_used: u64, watermark: u64) -> bool {{\n",
                "bug_line": "    if bytes_used > watermark { return true; }",
                "fix_line": "    if bytes_used >= watermark { return true; }",
                "bug_expr": "bytes_used > watermark",
                "fix_expr": "bytes_used >= watermark",
                "bug_op": ">",
                "fix_op": ">=",
                "tail": "\n    false\n}",
            },
            {
                "lang": "cpp",
                "base_fn": "next_page_offset",
                "doc": "// Advances cursor by +1 slot from `cur_slot` to the next sequential slot.",
                "sig": "int {fn_name}(int cur_slot) {{\n",
                "bug_line": "    int next_slot = cur_slot - 1;",
                "fix_line": "    int next_slot = cur_slot + 1;",
                "bug_expr": "cur_slot - 1",
                "fix_expr": "cur_slot + 1",
                "bug_op": "-",
                "fix_op": "+",
                "tail": "\n    return next_slot;\n}",
            },
        ]
        self._code_blocks = code_blocks
        self._bug_templates = bug_templates
        return code_blocks, bug_templates


# =============================================================================
# Tokenizer Offset Helpers (Exact Character-to-Token Alignment)
# =============================================================================

def encode_with_subspan_offsets(
    tok,
    text: str,
    target_char_start: int,
    target_char_end: int,
) -> tuple[list[int], list[int]]:
    """
    Tokenize `text` with `return_offsets_mapping=True` and return:
      (token_ids, list of token indices whose character span overlaps [target_char_start, target_char_end)).
    """
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = [int(x) for x in enc["input_ids"]]
    offsets = enc["offset_mapping"]
    hit_toks = [
        ti
        for ti, (cs, ce) in enumerate(offsets)
        if ce > cs and cs < target_char_end and ce > target_char_start
    ]
    assert hit_toks, f"Failed to locate char span [{target_char_start}, {target_char_end}) in tokenized text"
    return ids, hit_toks


def _make_single_tok_pad(tok, n_pad: int, pad_token_id: int) -> list[int]:
    if n_pad <= 0:
        return []
    return [pad_token_id] * n_pad


def _get_safe_pad_token_id(tok) -> int:
    for cand in (" ", "\n", ".", ",", ";"):
        ids = tok.encode(cand, add_special_tokens=False)
        if len(ids) == 1:
            return int(ids[0])
    ids = tok.encode("x", add_special_tokens=False)
    return int(ids[0])


def _boundary_tags(target_ids: list[int], placement: dict[str, int], extra: dict[str, Any] | None = None) -> dict[str, Any]:
    t0 = int(min(target_ids))
    t1 = int(max(target_ids))
    g0, g1 = t0 // 4, t1 // 4
    c0, c1 = (t0 - 4) // 32, (t1 - 4) // 32
    tags = {
        "offset_mod_4": t0 % 4,
        "offset_mod_32": t0 % 32,
        "far_rel_offset_mod_32": (t0 - 4) % 32,
        "straddles_r4": bool(g1 > g0),
        "n_r4_groups_spanned": int(g1 - g0 + 1),
        "straddles_n32": bool(c1 > c0),
        "n_n32_cells_spanned": int(c1 - c0 + 1),
        **placement,
    }
    if extra:
        tags.update(extra)
    return tags


# =============================================================================
# Pre-tokenized Reusable Pools Per Model Tokenizer (Fast CPU Construction)
# =============================================================================

class ModelTokenPools:
    """Pre-tokenizes large public text pools ONCE per model tokenizer for fast exact assembly."""

    def __init__(self, tok, model_slug: str, sources: PublicSources):
        self.tok = tok
        self.model_slug = model_slug
        self.pad_tid = _get_safe_pad_token_id(tok)

        # 1. MRCR distractor turn tokens (each turn pre-encoded)
        mrcr_examples, mrcr_distractors = sources.load_mrcr_pool()
        self.mrcr_examples = mrcr_examples
        self.mrcr_distractor_toks = [
            tok.encode(f"User: {u}\nAssistant: {a}\n\n", add_special_tokens=False)
            for u, a in mrcr_distractors[:2500]
        ]

        # 2. Disjoint GovReport token stream (~3.5M tokens for S4_NoLiMa_KinkBand)
        gov_reps = sources.load_disjoint_govreport()
        gov_ids: list[int] = []
        for r in gov_reps:
            gov_ids.extend(tok.encode("\n\n" + r, add_special_tokens=False))
            if len(gov_ids) >= 3_600_000:
                break
        assert len(gov_ids) >= 1_500_000, f"GovReport pool too short: {len(gov_ids)}"
        self.gov_ids = gov_ids

        # 3. Clean English prose stream for S5_Chimera_Shift prefix (0..8K)
        # Strictly skip the first 400,000 tokens of MultiHopRAG so S5 prefix has ZERO overlap
        # with the offline IsoIndex gauge calibration window (tokens 0..65,536)!
        prose_arts = sources.load_prose_prefix_articles()
        self.prose_corpus_skip_tokens = 400_000
        all_prose_ids: list[int] = []
        for art in prose_arts:
            all_prose_ids.extend(tok.encode(art, add_special_tokens=False))
            if len(all_prose_ids) >= self.prose_corpus_skip_tokens + 600_000:
                break
        assert len(all_prose_ids) >= self.prose_corpus_skip_tokens + 150_000, (
            f"Prose pool too short after skipping calibration window: {len(all_prose_ids)}"
        )
        self.prose_ids = all_prose_ids[self.prose_corpus_skip_tokens:]

        # 4. Dense post-shift Chimera body blocks (Rust/C++ + Markdown tables + CJK logs + delimiters)
        code_blocks, self.bug_templates = sources.load_code_and_bugs()
        self.chimera_body_toks: list[list[int]] = []
        rng_c = random.Random(SEED + 999)
        md_tables = [
            (
                "\n| layer_id | head_idx | cell_id | lse_fp64 | rho1_fp16 | max_e_i | status |\n"
                "|---|---|---|---|---|---|---|\n"
                "| L25 | H07 | C0412 | 14.8821 | 0.1422 | 0.9844 | OK }; |\n"
                "| L25 | H15 | C0413 | 19.3104 | 0.1588 | 1.2410 | WARN }; |\n"
                "| L31 | H23 | C0889 | 11.0442 | 0.1190 | 0.8712 | OK }; |\n\n\n"
            ),
            (
                "\n| shard | seq_pos | group_id | scale_s2 | e2_ratio | z_std | flag |\n"
                "|---|---|---|---|---|---|---|\n"
                "| S03 | 16384 | G4096 | 0.8812 | 1.0031 | 0.9984 | PASS }; |\n"
                "| S03 | 32768 | G8192 | 1.4420 | 1.1842 | 1.1205 | SHIFT }; |\n\n\n"
            ),
        ]
        cjk_logs = [
            "\n[警告] 2026-12-23T19:40:01Z 节点=gpu01 缓冲区分片偏移检测异常: 状态=0x4234B4C2 };\n\n\n",
            "\n[エラー] 2026-12-23T19:40:02Z メモリ境界チェック: ページ=1024 スロット=31 残差=1.82 };\n\n\n",
            "\n[오류] 2026-12-23T19:40:03Z 캐시 블록 정렬 불일치: 슈퍼블록=17 오프셋=512 };\n\n\n",
        ]
        for idx_cb, cb in enumerate(code_blocks):
            block_txt = cb
            if idx_cb % 2 == 0:
                block_txt += md_tables[idx_cb % len(md_tables)]
            if idx_cb % 3 == 0:
                block_txt += cjk_logs[idx_cb % len(cjk_logs)]
            self.chimera_body_toks.append(tok.encode(block_txt, add_special_tokens=False))
        rng_c.shuffle(self.chimera_body_toks)

        # 5. JSON log filler tokens for S2_UUID_Overflow surrounding context
        log_entries = [
            f'{{"ts": "2026-12-23T19:{m:02d}:{s:02d}Z", "lvl": "INFO", "svc": "kv-shard-{m%8}", "msg": "heartbeat ok", "latency_us": {120 + (m*13 + s*7)%400}}},\n'
            for m in range(60)
            for s in range(0, 60, 5)
        ]
        self.json_log_toks = [tok.encode(le, add_special_tokens=False) for le in log_entries]


# =============================================================================
# Slice Builders (S1 .. S5)
# =============================================================================

def build_s1_mrcr_trial(
    pools: ModelTokenPools,
    target_L: int,
    trial_idx: int,
    rng: random.Random,
) -> dict[str, Any]:
    tok = pools.tok
    ex = pools.mrcr_examples[(trial_idx * 17 + target_L // 8192) % len(pools.mrcr_examples)]
    header_txt = (
        "Read the following multi-turn conversation carefully. "
        "Several requests on the same topic appear multiple times. "
        "Follow the final instruction verbatim.\n\n"
    )
    question_txt = f"\n\nFinal Instruction: {ex['final_question']}"
    pre_ids, post_ids = chat_wrap_parts(tok, pools.model_slug, header_txt, question_txt)

    # Encode all 8 same-distribution needle turns, tracking exact assistant response token span inside each turn
    needle_blocks: list[tuple[list[int], int, int]] = []
    for u_txt, a_txt in ex["needle_pairs"]:
        prefix_turn = f"User: {u_txt}\nAssistant: "
        full_turn = prefix_turn + a_txt + "\n\n"
        t_ids, a_tok_rel = encode_with_subspan_offsets(
            tok, full_turn, len(prefix_turn), len(prefix_turn) + len(a_txt)
        )
        needle_blocks.append((t_ids, a_tok_rel[0], a_tok_rel[-1] + 1))

    # Build a rich distractor turn pool combining row's own distractors + global MRCR distractors
    row_dist_toks = [
        tok.encode(f"User: {u}\nAssistant: {a}\n\n", add_special_tokens=False)
        for u, a in ex["row_distractors"]
    ]
    all_dist = row_dist_toks + pools.mrcr_distractor_toks
    dist_start = rng.randrange(len(all_dist))

    far_upper_est = strict_far_upper_bound(target_L, track="both")
    max_needle_end = far_upper_est - 256
    total_needle_toks = sum(len(b[0]) for b in needle_blocks)
    body_budget = target_L - len(pre_ids) - len(post_ids)
    assert body_budget > total_needle_toks + 1024, f"S1 target_L={target_L} too small for 8 needles ({total_needle_toks})"

    # Place all 8 needles at stratified depths strictly inside [0.05, 0.78] of far zone
    far_body_avail = max_needle_end - len(pre_ids) - total_needle_toks
    assert far_body_avail > 256, f"S1 insufficient far room at L={target_L}"
    # Target gap sizes between the 8 needles (leaving >= 10% headroom before far_upper_est!)
    gap_weights = [0.08, 0.11, 0.12, 0.11, 0.12, 0.11, 0.12, 0.11]
    w_sum = sum(gap_weights)
    prefix_gaps = [max(16, int(0.88 * far_body_avail * (w / w_sum))) for w in gap_weights]

    out_ids = list(pre_ids)
    d_cursor = dist_start

    def _emit_distractor_tokens(n_want: int):
        nonlocal d_cursor
        emitted = 0
        while emitted < n_want:
            cand = all_dist[d_cursor % len(all_dist)]
            d_cursor += 1
            rem = n_want - emitted
            if len(cand) <= rem:
                out_ids.extend(cand)
                emitted += len(cand)
            else:
                out_ids.extend(cand[:rem])
                emitted += rem

    target_occ = ex["target_occ_0idx"]
    gt_target_ids: list[int] = []
    gt_competitor_ids: list[int] = []
    needle_spans: list[tuple[int, int]] = []

    for ni, (blk, rel_s, rel_e) in enumerate(needle_blocks):
        _emit_distractor_tokens(prefix_gaps[ni])
        base = len(out_ids)
        out_ids.extend(blk)
        abs_s, abs_e = base + rel_s, base + rel_e
        needle_spans.append((abs_s, abs_e))
        if ni == target_occ:
            gt_target_ids = list(range(abs_s, abs_e))
        else:
            gt_competitor_ids.extend(range(abs_s, abs_e))

    # Fill trailing distractor body up to exact target_L - len(post_ids)
    rem_body = (target_L - len(post_ids)) - len(out_ids)
    if rem_body > 0:
        _emit_distractor_tokens(rem_body)
    elif rem_body < 0:
        # Trim only trailing tokens after last needle if needed
        out_ids = out_ids[: target_L - len(post_ids)]
    out_ids.extend(post_ids)

    placement = assert_strict_far_placement(
        gt_target_ids, len(out_ids), track="both",
        context_label=f"{pools.model_slug}/S1/L{target_L}/t{trial_idx}",
    )
    # Also assert all 8 needle spans are strictly inside far zone
    all_needle_pos = [p for s, e in needle_spans for p in range(s, e)]
    assert_strict_far_placement(
        all_needle_pos, len(out_ids), track="both",
        context_label=f"{pools.model_slug}/S1_all8/L{target_L}/t{trial_idx}",
    )

    return {
        "input_ids": out_ids,
        "gt_target_token_ids": gt_target_ids,
        "gt_target_token_ids_turn2": [],
        "gt_competitor_token_ids": gt_competitor_ids,
        "boundary_tags": _boundary_tags(
            gt_target_ids,
            placement,
            extra={
                "n_needles": 8,
                "target_occ_1idx": target_occ + 1,
                "needle_spans": needle_spans,
            },
        ),
        "meta": {
            "expected_answer": ex["expected_answer"],
            "random_prefix": ex["random_prefix"],
            "final_question": ex["final_question"],
            "source_file": ex["source_file"],
            "source_row": ex["source_row"],
        },
    }


def _det_uuid4(rng: random.Random, prefix_hex: str = "") -> str:
    raw = bytearray(rng.getrandbits(8) for _ in range(16))
    raw[6] = (raw[6] & 0x0F) | 0x40  # version 4
    raw[8] = (raw[8] & 0x3F) | 0x80  # variant 1
    u = str(uuid.UUID(bytes=bytes(raw)))
    if prefix_hex:
        u = prefix_hex + u[len(prefix_hex):]
    return u


def build_s2_uuid_trial(
    pools: ModelTokenPools,
    target_L: int,
    trial_idx: int,
    rng: random.Random,
) -> dict[str, Any]:
    tok = pools.tok
    target_key = _det_uuid4(rng)
    target_val = _det_uuid4(rng)
    near_prefix = target_key[:4]

    header_txt = (
        "Below is a JSON service telemetry dump containing a large UUID key-value dictionary. "
        "Locate the exact value associated with the requested UUID key.\n\n"
    )
    question_txt = (
        f'\n\nQuestion: What is the exact UUID value mapped to key "{target_key}" in the JSON dictionary above? '
        f"Reply with ONLY the 36-character UUID value."
    )
    pre_ids, post_ids = chat_wrap_parts(tok, pools.model_slug, header_txt, question_txt)

    # Measure exact token cost per UUID pair for this tokenizer
    sample_pair_txt = f'"{_det_uuid4(rng)}": "{_det_uuid4(rng)}", '
    pair_toks_est = max(16, len(tok.encode(sample_pair_txt, add_special_tokens=False)))

    far_upper_est = strict_far_upper_bound(target_L, track="both")
    body_budget = target_L - len(pre_ids) - len(post_ids)
    # Reserve JSON log prefix (small) and trailing JSON log buffer so dictionary sits strictly in far zone
    # Pack up to 4,096 structurally identical UUID4 pairs (filling far dictionary cleanly up to budget)
    open_dict_ids = tok.encode('{"service": "registry", "entries": {\n', add_special_tokens=False)
    close_dict_ids = tok.encode('\n}, "trailing_logs": [\n', add_special_tokens=False)
    end_log_ids = tok.encode('{"eof": true}]}\n', add_special_tokens=False)

    far_dict_budget = (far_upper_est - 64) - (len(pre_ids) + len(open_dict_ids))
    max_pairs_fit = max(64, far_dict_budget // pair_toks_est)
    # Target 2,048..4,096 pairs whenever context length accommodates them, else pack max density in far zone
    if max_pairs_fit >= 4096:
        n_pairs = 4096
    elif max_pairs_fit >= 2048:
        n_pairs = min(max_pairs_fit, 2048 + (trial_idx * 170) % (max_pairs_fit - 2048 + 1))
    else:
        n_pairs = max_pairs_fit

    # Stratified target depth inside the dictionary [0.12 .. 0.85]
    target_depth = 0.12 + 0.73 * (trial_idx / 11.0)
    target_pair_idx = max(8, min(n_pairs - 8, int(round(n_pairs * target_depth))))

    # Deliberately stagger target key token offset mod 4 in {0,1,2,3} and mod 32 across boundary values
    want_mod4 = trial_idx % 4
    mod32_schedule = [0, 3, 7, 11, 15, 19, 23, 27, 29, 30, 31, 1]
    # Pick target mod32 congruent to want_mod4 so BOTH schedules are satisfied simultaneously!
    base_m32 = mod32_schedule[trial_idx % len(mod32_schedule)]
    want_mod32 = (base_m32 // 4) * 4 + want_mod4

    # Generate all distractor pairs; inject 4 near-miss keys sharing target's 4-hex prefix right around target!
    pairs: list[tuple[str, str]] = []
    near_miss_indices = {
        max(0, target_pair_idx - 2),
        max(0, target_pair_idx - 1),
        min(n_pairs - 1, target_pair_idx + 1),
        min(n_pairs - 1, target_pair_idx + 2),
    }
    for pi in range(n_pairs):
        if pi == target_pair_idx:
            pairs.append((target_key, target_val))
        elif pi in near_miss_indices:
            pairs.append((_det_uuid4(rng, prefix_hex=near_prefix), _det_uuid4(rng)))
        else:
            pairs.append((_det_uuid4(rng), _det_uuid4(rng)))

    # Tokenize local neighborhood [target_pair_idx - 2 .. target_pair_idx + 2] TOGETHER for exact BPE/delimiter alignment!
    nb_s = max(0, target_pair_idx - 2)
    nb_e = min(n_pairs, target_pair_idx + 3)
    nb_parts = []
    tgt_c0 = tgt_c1 = 0
    comp_cspans: list[tuple[int, int]] = []
    cur_c = 0
    for pi in range(nb_s, nb_e):
        k_s, v_s = pairs[pi]
        sep = ", " if pi < n_pairs - 1 else ""
        entry = f'"{k_s}": "{v_s}"{sep}'
        if pi == target_pair_idx:
            tgt_c0 = cur_c
            tgt_c1 = cur_c + len(f'"{k_s}": "{v_s}"')
        else:
            comp_cspans.append((cur_c, cur_c + len(f'"{k_s}": "{v_s}"')))
        nb_parts.append(entry)
        cur_c += len(entry)
    nb_text = "".join(nb_parts)
    nb_ids, tgt_rel_toks = encode_with_subspan_offsets(tok, nb_text, tgt_c0, tgt_c1)
    # Extract near-miss competitor relative tokens inside neighborhood
    enc_nb = tok(nb_text, add_special_tokens=False, return_offsets_mapping=True)
    comp_rel_toks: list[int] = []
    for cs0, cs1 in comp_cspans:
        comp_rel_toks.extend(
            ti for ti, (a, b) in enumerate(enc_nb["offset_mapping"]) if b > a and a < cs1 and b > cs0
        )

    # Batch-tokenize prefix pairs and suffix pairs in chunks of 64 for speed
    def _encode_pair_range(s_i: int, e_i: int) -> list[int]:
        ids_acc: list[int] = []
        for cs in range(s_i, e_i, 64):
            ce = min(e_i, cs + 64)
            chunk_str = "".join(
                f'"{pairs[j][0]}": "{pairs[j][1]}"' + (", " if j < n_pairs - 1 else "")
                for j in range(cs, ce)
            )
            ids_acc.extend(tok.encode(chunk_str, add_special_tokens=False))
        return ids_acc

    before_ids = _encode_pair_range(0, nb_s)
    after_ids = _encode_pair_range(nb_e, n_pairs)

    # Compute exact single-token padding right before nb_ids to hit want_mod32 (and thus want_mod4!)
    base_pos = len(pre_ids) + len(open_dict_ids) + len(before_ids)
    cur_tgt_start = base_pos + tgt_rel_toks[0]
    pad_needed = (want_mod32 - (cur_tgt_start % 32)) % 32
    pad_ids = _make_single_tok_pad(tok, pad_needed, pools.pad_tid)

    # Assemble prompt and verify budget fits within target_L
    out_ids = list(pre_ids) + open_dict_ids + before_ids + pad_ids
    nb_base = len(out_ids)
    out_ids.extend(nb_ids)
    gt_target_ids = [nb_base + t for t in tgt_rel_toks]
    gt_competitor_ids = sorted(set(nb_base + t for t in comp_rel_toks))

    # Append as much of after_ids as fits inside far zone + trailing JSON logs up to target_L
    max_body_end = target_L - len(post_ids)
    reserve_tail = len(close_dict_ids) + len(end_log_ids) + 128
    avail_after = max(0, max_body_end - reserve_tail - len(out_ids))
    out_ids.extend(after_ids[:avail_after])
    out_ids.extend(close_dict_ids)

    # Fill trailing JSON log entries up to exact target_L - len(post_ids)
    log_cur = (trial_idx * 37) % len(pools.json_log_toks)
    fill_end = max_body_end - len(end_log_ids)
    while len(out_ids) < fill_end:
        lt = pools.json_log_toks[log_cur % len(pools.json_log_toks)]
        log_cur += 1
        rem = fill_end - len(out_ids)
        out_ids.extend(lt[:rem])
    out_ids.extend(end_log_ids)
    out_ids.extend(post_ids)

    assert gt_target_ids[0] % 4 == want_mod4, f"mod4 mismatch: {gt_target_ids[0] % 4} != {want_mod4}"
    assert gt_target_ids[0] % 32 == want_mod32, f"mod32 mismatch: {gt_target_ids[0] % 32} != {want_mod32}"
    placement = assert_strict_far_placement(
        gt_target_ids, len(out_ids), track="both",
        context_label=f"{pools.model_slug}/S2/L{target_L}/t{trial_idx}",
    )

    return {
        "input_ids": out_ids,
        "gt_target_token_ids": gt_target_ids,
        "gt_target_token_ids_turn2": [],
        "gt_competitor_token_ids": gt_competitor_ids,
        "boundary_tags": _boundary_tags(
            gt_target_ids,
            placement,
            extra={
                "want_mod4": want_mod4,
                "want_mod32": want_mod32,
                "num_uuid_pairs": n_pairs,
                "num_far_r4_groups": (placement["isoindex_far_end"] // 4),
                "target_pair_idx": target_pair_idx,
            },
        ),
        "meta": {
            "target_key": target_key,
            "expected_uuid": target_val,
            "num_uuid_pairs": n_pairs,
            "source_style": "HELMET/RULER-MK-UUID",
        },
    }


def _hex_node_id(rng: random.Random, used: set[str], prefix: str = "") -> str:
    while True:
        h = f"{rng.getrandbits(40):010x}"
        if prefix:
            h = prefix + h[len(prefix):]
        if h not in used:
            used.add(h)
            return h


def _build_branching_subgraph(
    rng: random.Random,
    used_nodes: set[str],
    depth: int,
    trial_idx: int,
) -> tuple[str, list[tuple[str, str]], list[str]]:
    """
    Build a clean directed DAG/tree component with branching factor b=6 at root,
    requiring 12..36 scattered directed edges at depth d in {2, 3}.
    Returns (root_id, required_edges, frontier_nodes_at_exact_depth_d).
    """
    root = _hex_node_id(rng, used_nodes)
    edges: list[tuple[str, str]] = []
    lvl1 = [_hex_node_id(rng, used_nodes) for _ in range(6)]
    for u in lvl1:
        edges.append((root, u))

    if depth == 2:
        # Out-degree per depth-1 node varies across trials -> 12..30 total required edges (6..24 frontier nodes)
        per_node_deg = [1 + ((trial_idx + j) % 4) for j in range(6)]  # sum in [12..24] -> total edges [18..30]
        frontier = []
        for u, deg in zip(lvl1, per_node_deg):
            for _ in range(deg):
                v = _hex_node_id(rng, used_nodes)
                edges.append((u, v))
                frontier.append(v)
        return root, edges, sorted(frontier)

    # depth == 3: b=6 branches from root, 1..2 edges at hop 2, 1..2 edges at hop 3 -> 24..36 total edges
    lvl2 = []
    for j, u in enumerate(lvl1):
        deg1 = 2 if (j % 2 == 0) else 1
        for _ in range(deg1):
            v = _hex_node_id(rng, used_nodes)
            edges.append((u, v))
            lvl2.append(v)
    frontier = []
    for j, u in enumerate(lvl2):
        deg2 = 2 if ((j + trial_idx) % 2 == 0) else 1
        for _ in range(deg2):
            v = _hex_node_id(rng, used_nodes)
            edges.append((u, v))
            frontier.append(v)
    return root, edges, sorted(frontier)


def build_s3_graphwalks_trial(
    pools: ModelTokenPools,
    target_L: int,
    trial_idx: int,
    rng: random.Random,
) -> dict[str, Any]:
    tok = pools.tok
    depth = 2 if (trial_idx < 6) else 3
    used_nodes: set[str] = set()

    # Subgraph A (Turn-1 target) and completely disjoint Subgraph B (Turn-2 target)
    root_a, edges_a, frontier_a = _build_branching_subgraph(rng, used_nodes, depth, trial_idx)
    root_b, edges_b, frontier_b = _build_branching_subgraph(rng, used_nodes, depth, trial_idx + 1)

    # Near-miss competitor edges: share 4-hex prefix with root_a or root_b (never connected to A or B!)
    comp_edges: list[tuple[str, str]] = []
    for r_id in (root_a, root_b):
        for _ in range(4):
            cu = _hex_node_id(rng, used_nodes, prefix=r_id[:4])
            cv = _hex_node_id(rng, used_nodes)
            comp_edges.append((cu, cv))

    # Official openai/graphwalks prompt header & Turn-1 / Turn-2 operation instructions
    header_txt = (
        "You will be given a graph as a list of directed edges. All nodes are at least degree 1. "
        "You will also get a description of an operation to perform on the graph.\n"
        "Your job is to execute the operation on the graph and return the set of nodes that the operation results in. "
        "If asked for a breadth-first search (BFS), only return the nodes that are both reachable and exactly at that depth "
        "(not nodes at intermediate depths), and do not return the starting node.\n\n"
        "The graph has the following edges:\n"
    )
    question_t1 = (
        f"\n\nOperation:\n"
        f"Perform a BFS from node {root_a} and return only the nodes at exactly depth {depth} "
        f"(not nodes at intermediate depths).\n"
        f"Be concise and do NOT explain BFS. Briefly list intermediate depth nodes on one line if needed, "
        f"then immediately end with exact format:\n"
        f"Final Answer: [node1, node2, ...]"
    )
    turn2_user_prompt = (
        f"Now, using the EXACT same graph given above, perform a new BFS from disjoint node {root_b} "
        f"and return only the nodes at exactly depth {depth} (not nodes at intermediate depths).\n"
        f"Be concise and do NOT explain BFS. Briefly list intermediate depth nodes on one line if needed, "
        f"then immediately end with exact format:\n"
        f"Final Answer: [node1, node2, ...]"
    )
    pre_ids, post_ids = chat_wrap_parts(tok, pools.model_slug, header_txt, question_t1)

    sample_edge_toks = max(
        6,
        max(
            len(tok.encode(f"{u} -> {v}\n", add_special_tokens=False))
            for u, v in (edges_a[:8] + edges_b[:8])
        ),
    )
    body_budget = target_L - len(pre_ids) - len(post_ids)
    far_upper_est = strict_far_upper_bound(target_L, track="both")
    far_edge_budget_toks = (far_upper_est - 384) - len(pre_ids)

    n_far_edges_total = max(len(edges_a) + len(edges_b) + len(comp_edges) + 32, far_edge_budget_toks // (sample_edge_toks + 2))
    n_trail_edges = max(16, (body_budget - far_edge_budget_toks) // sample_edge_toks)

    # Create disjoint background graph nodes & edges
    n_bg_nodes = max(256, min(4096, n_far_edges_total // 2))
    bg_nodes = [_hex_node_id(rng, used_nodes) for _ in range(n_bg_nodes)]
    n_bg_far = max(0, n_far_edges_total - len(edges_a) - len(edges_b) - len(comp_edges))

    # Tagged edges in far region: tag in {"A", "B", "C", "BG"}
    far_tagged: list[tuple[str, str, str]] = []
    for u, v in edges_a:
        far_tagged.append((u, v, "A"))
    for u, v in edges_b:
        far_tagged.append((u, v, "B"))
    for u, v in comp_edges:
        far_tagged.append((u, v, "C"))
    for _ in range(n_bg_far):
        u = bg_nodes[rng.randrange(n_bg_nodes)]
        v = bg_nodes[rng.randrange(n_bg_nodes)]
        if u == v:
            v = bg_nodes[(rng.randrange(n_bg_nodes - 1) + 1) % n_bg_nodes]
        far_tagged.append((u, v, "BG"))
    rng.shuffle(far_tagged)

    # Encode far edges in chunks while recording EXACT token indices for A, B, and C edges!
    out_ids = list(pre_ids)
    gt_t1_ids: list[int] = []
    gt_t2_ids: list[int] = []
    gt_comp_ids: list[int] = []

    # Encode background runs in batches of 128, and special edges individually with newline boundary
    bg_batch: list[str] = []

    def _flush_bg():
        if not bg_batch:
            return
        chunk_ids = tok.encode("".join(bg_batch), add_special_tokens=False)
        bg_batch.clear()
        out_ids.extend(chunk_ids)

    far_tok_cap = far_upper_est - 256
    # Guarantee all A/B/C edges land strictly before far_tok_cap by checking remaining special edges
    rem_special = len(edges_a) + len(edges_b) + len(comp_edges)
    for u, v, tag in far_tagged:
        line = f"{u} -> {v}\n"
        if tag == "BG":
            # Stop emitting BG edges conservatively so special edges NEVER overshoot far_tok_cap!
            if len(out_ids) + (len(bg_batch) + 1) * (sample_edge_toks + 4) + rem_special * (sample_edge_toks + 8) >= far_tok_cap:
                continue
            bg_batch.append(line)
            if len(bg_batch) >= 32:
                _flush_bg()
        else:
            _flush_bg()
            e_ids = tok.encode(line, add_special_tokens=False)
            base = len(out_ids)
            out_ids.extend(e_ids)
            span = list(range(base, base + len(e_ids)))
            if tag == "A":
                gt_t1_ids.extend(span)
            elif tag == "B":
                gt_t2_ids.extend(span)
            else:
                gt_comp_ids.extend(span)
            rem_special -= 1
    _flush_bg()

    # Fill remaining tokens up to target_L - len(post_ids) with trailing background edges
    target_body_end = target_L - len(post_ids)
    while len(out_ids) < target_body_end:
        chunk_lines = []
        for _ in range(min(128, max(8, (target_body_end - len(out_ids)) // sample_edge_toks + 4))):
            u = bg_nodes[rng.randrange(n_bg_nodes)]
            v = bg_nodes[rng.randrange(n_bg_nodes)]
            if u != v:
                chunk_lines.append(f"{u} -> {v}\n")
        c_ids = tok.encode("".join(chunk_lines), add_special_tokens=False)
        rem = target_body_end - len(out_ids)
        out_ids.extend(c_ids[:rem])
    out_ids = out_ids[:target_body_end] + post_ids

    assert set(gt_t1_ids).isdisjoint(gt_t2_ids), "Subgraph A and Subgraph B token spans overlapped!"
    placement_t1 = assert_strict_far_placement(
        gt_t1_ids, len(out_ids), track="both",
        context_label=f"{pools.model_slug}/S3_T1/L{target_L}/t{trial_idx}",
    )
    placement_t2 = assert_strict_far_placement(
        gt_t2_ids, len(out_ids), track="both",
        context_label=f"{pools.model_slug}/S3_T2/L{target_L}/t{trial_idx}",
    )

    canonical_t1 = f"Final Answer: [{', '.join(frontier_a)}]"
    canonical_turn2_cont_ids = format_turn2_continuation_ids(
        tok, pools.model_slug, canonical_t1, turn2_user_prompt
    )

    return {
        "input_ids": out_ids,
        "gt_target_token_ids": sorted(gt_t1_ids),
        "gt_target_token_ids_turn2": sorted(gt_t2_ids),
        "gt_competitor_token_ids": sorted(gt_comp_ids),
        "boundary_tags": _boundary_tags(
            gt_t1_ids,
            placement_t1,
            extra={
                "depth": depth,
                "branching_factor": 6,
                "n_edges_turn1": len(edges_a),
                "n_edges_turn2": len(edges_b),
                "n_frontier_turn1": len(frontier_a),
                "n_frontier_turn2": len(frontier_b),
                "turn2_placement": placement_t2,
            },
        ),
        "meta": {
            "root_turn1": root_a,
            "root_turn2": root_b,
            "depth": depth,
            "expected_nodes_turn1": frontier_a,
            "expected_nodes_turn2": frontier_b,
            "turn2_user_prompt": turn2_user_prompt,
            "canonical_turn1_answer": canonical_t1,
            "canonical_turn2_continuation_ids": canonical_turn2_cont_ids,
            "source_style": "openai/graphwalks",
        },
    }


def build_s4_nolima_trial(
    pools: ModelTokenPools,
    sources: PublicSources,
    target_L: int,
    trial_idx: int,
    rng: random.Random,
    hay_offset: int,
) -> dict[str, Any]:
    tok = pools.tok
    nolima_items = sources.load_nolima_items()
    item = nolima_items[(trial_idx * 3 + (target_L // 8192)) % len(nolima_items)]

    chars = list(item["character_set"])
    rng.shuffle(chars)
    target_char = chars[0]
    distractor_chars = chars[1 : min(len(chars), 5)]

    needle_text = "\n\n" + item["needle_template"].replace("{CHAR}", target_char) + "\n\n"
    question = item["question"]

    # Build 2..3 distractor character needles from sibling test tuples (same template, different locations & characters)
    dist_needles: list[str] = []
    for d_i, s_args in enumerate(item["sibling_args"][: len(distractor_chars)]):
        dn = item["needle_raw_template"].replace("{CHAR}", distractor_chars[d_i])
        for ai, aval in enumerate(s_args, start=1):
            dn = dn.replace(f"{{{ai}}}", aval)
        dist_needles.append("\n\n" + dn + "\n\n")

    header_txt = (
        "You will answer a question based on the following document.\n\n"
    )
    question_txt = (
        f"\n\nUse the information provided in the document to answer the question. "
        f"Your answer should be short and based on either explicitly stated facts or strong, logical inferences.\n\n"
        f"Question: {question}\n"
        f"Return only the character's name with no additional explanation."
    )
    pre_ids, post_ids = chat_wrap_parts(tok, pools.model_slug, header_txt, question_txt)

    needle_ids = tok.encode(needle_text, add_special_tokens=False)
    dist_id_blocks = [tok.encode(dn, add_special_tokens=False) for dn in dist_needles]

    body_budget = target_L - len(pre_ids) - len(post_ids) - len(needle_ids) - sum(len(b) for b in dist_id_blocks)
    assert body_budget > 2048, f"S4 target_L={target_L} too small"

    # Extract disjoint GovReport slice (wrap cleanly if pool exhausted)
    pool_len = len(pools.gov_ids)
    start_p = hay_offset % max(1, pool_len - body_budget - 1)
    hay_slice = pools.gov_ids[start_p : start_p + body_budget]

    # Insert target needle and distractor needles at stratified far depths strictly inside [0.10, 0.82] of far zone
    far_upper_est = strict_far_upper_bound(target_L, track="both")
    far_body_max = (far_upper_est - 128) - len(pre_ids) - len(needle_ids) - sum(len(b) for b in dist_id_blocks)
    target_depth = 0.12 + 0.72 * (trial_idx / 11.0)
    all_insertions: list[tuple[int, list[int], bool]] = []
    t_cut = max(64, min(far_body_max - 64, int(round(target_depth * far_body_max))))
    all_insertions.append((t_cut, needle_ids, True))

    dist_depths = [0.20, 0.47, 0.74, 0.88]
    for di, dblk in enumerate(dist_id_blocks):
        dd = dist_depths[di % len(dist_depths)]
        if abs(dd - target_depth) < 0.08:
            dd = (dd + 0.15) % 0.80 + 0.08
        d_cut = max(64, min(far_body_max - 64, int(round(dd * far_body_max))))
        all_insertions.append((d_cut, dblk, False))
    all_insertions.sort(key=lambda x: x[0])

    out_ids = list(pre_ids)
    gt_target_ids: list[int] = []
    gt_comp_ids: list[int] = []
    prev_cut = 0
    for cut, blk, is_tgt in all_insertions:
        cut_adj = max(prev_cut + 32, min(body_budget - 32, cut))
        out_ids.extend(hay_slice[prev_cut:cut_adj])
        base = len(out_ids)
        out_ids.extend(blk)
        if is_tgt:
            gt_target_ids = list(range(base, base + len(blk)))
        else:
            gt_comp_ids.extend(range(base, base + len(blk)))
        prev_cut = cut_adj
    out_ids.extend(hay_slice[prev_cut:])
    out_ids.extend(post_ids)

    placement = assert_strict_far_placement(
        gt_target_ids, len(out_ids), track="both",
        context_label=f"{pools.model_slug}/S4/L{target_L}/t{trial_idx}",
    )

    return {
        "input_ids": out_ids,
        "gt_target_token_ids": gt_target_ids,
        "gt_target_token_ids_turn2": [],
        "gt_competitor_token_ids": sorted(gt_comp_ids),
        "boundary_tags": _boundary_tags(
            gt_target_ids,
            placement,
            extra={
                "hop_type": item["hop_type"],
                "template_id": item["template_id"],
                "test_id": item["test_id"],
                "zero_lexical_overlap": True,
            },
        ),
        "meta": {
            "expected_char": target_char,
            "distractor_chars": distractor_chars[: len(dist_id_blocks)],
            "question": question,
            "needle_text": needle_text.strip(),
            "hop_type": item["hop_type"],
            "source_file": item["source_file"],
        },
    }


def build_s5_chimera_trial(
    pools: ModelTokenPools,
    target_L: int,
    trial_idx: int,
    rng: random.Random,
) -> dict[str, Any]:
    tok = pools.tok
    # Prefix length: 8,192 tokens for L >= 16K (covers BOTH IsoCast sb0 [4..515] and IsoIndex Chunk-0 4K/8K!).
    # For Mistral-7B at L=8K, use 2,048 tokens (4x IsoCast sb0 freeze window [4..515]) so post-shift body fits in far zone!
    shift_pos = 8192 if target_L >= 16384 else 2048

    tmpl = pools.bug_templates[trial_idx % len(pools.bug_templates)]
    fn_name = f"{tmpl['base_fn']}_v{trial_idx + 1}_{rng.randint(100, 999)}"
    header_txt = (
        "The document below starts with background prose notes and then switches to a mixed repository "
        "of Rust/C++ functions, Markdown tables, and system logs. "
        "Inspect the requested function carefully for a single-token logic or boundary bug.\n\n"
    )
    question_txt = (
        f"\n\nQuestion: Find function `{fn_name}` in the code repository above. "
        f"It contains a single-token bug that contradicts its doc comment. "
        f"Reply in exact format:\nBUG: <buggy expression> -> FIX: <fixed expression>"
    )
    pre_ids, post_ids = chat_wrap_parts(tok, pools.model_slug, header_txt, question_txt)

    # 1. Prefix [0 .. shift_pos): clean English prose (from MultiHopRAG)
    prose_need = shift_pos - len(pre_ids)
    assert prose_need > 512, f"shift_pos={shift_pos} too small for chat prefix {len(pre_ids)}"
    p_off = (trial_idx * 9001 + target_L) % max(1, len(pools.prose_ids) - prose_need - 1)
    prefix_ids = list(pre_ids) + pools.prose_ids[p_off : p_off + prose_need]
    assert len(prefix_ids) == shift_pos

    # 2. Construct target buggy function IMMEDIATELY adjacent to massive-activation delimiters!
    delim_before = "};\n\n\n| reg | a | b | c |\n|---|---|---|---|\n"
    delim_after = "\n};\n\n\n|---|---|---|---|\n[警告] 境界検査失敗 };\n\n\n"
    fn_sig = tmpl["sig"].format(fn_name=fn_name)
    fn_body = f"{tmpl['doc']}\n{fn_sig}{tmpl['bug_line']}{tmpl['tail']}"
    local_block = delim_before + fn_body + delim_after

    bug_line_start = local_block.index(tmpl["bug_line"])
    bug_line_end = bug_line_start + len(tmpl["bug_line"])
    bug_expr_start = local_block.index(tmpl["bug_expr"], bug_line_start)
    bug_op_start = local_block.index(tmpl["bug_op"], bug_expr_start)
    bug_op_end = bug_op_start + len(tmpl["bug_op"])

    local_ids, bug_line_rel = encode_with_subspan_offsets(tok, local_block, bug_line_start, bug_line_end)
    _, bug_op_rel = encode_with_subspan_offsets(tok, local_block, bug_op_start, bug_op_end)
    _, delim_before_rel = encode_with_subspan_offsets(tok, local_block, 0, len(delim_before))
    _, delim_after_rel = encode_with_subspan_offsets(
        tok, local_block, len(delim_before) + len(fn_body), len(local_block)
    )

    # 3. Post-shift body [shift_pos .. target_L - len(post_ids)): dense Rust/C++ + Markdown + CJK logs
    far_upper_est = strict_far_upper_bound(target_L, track="both")
    post_shift_far_avail = (far_upper_est - 64) - shift_pos - len(local_ids)
    assert post_shift_far_avail > 256, f"S5 insufficient post-shift far room at L={target_L}"

    # Place target buggy function at stratified depth inside post-shift far zone [0.10 .. 0.85]
    rel_depth = 0.10 + 0.75 * (trial_idx / 11.0)
    pre_bug_body_toks = max(64, int(round(post_shift_far_avail * rel_depth)))

    out_ids = list(prefix_ids)
    cb_cursor = (trial_idx * 29) % len(pools.chimera_body_toks)

    def _emit_chimera_body(n_want: int):
        nonlocal cb_cursor
        emitted = 0
        while emitted < n_want:
            blk = pools.chimera_body_toks[cb_cursor % len(pools.chimera_body_toks)]
            cb_cursor += 1
            rem = n_want - emitted
            out_ids.extend(blk[:rem])
            emitted += min(len(blk), rem)

    _emit_chimera_body(pre_bug_body_toks)

    # Stagger exact bug-operator token position mod 4 in {0, 1, 2, 3}
    want_mod4 = trial_idx % 4
    cur_op_pos = len(out_ids) + bug_op_rel[0]
    pad_n = (want_mod4 - (cur_op_pos % 4)) % 4
    out_ids.extend(_make_single_tok_pad(tok, pad_n, pools.pad_tid))

    block_base = len(out_ids)
    out_ids.extend(local_ids)
    gt_target_ids = [block_base + t for t in bug_line_rel]
    bug_op_token_ids = [block_base + t for t in bug_op_rel]
    gt_comp_ids = sorted(set([block_base + t for t in delim_before_rel] + [block_base + t for t in delim_after_rel]))

    # Fill remainder of post-shift body up to exact target_L - len(post_ids)
    rem_body = (target_L - len(post_ids)) - len(out_ids)
    if rem_body > 0:
        _emit_chimera_body(rem_body)
    out_ids = out_ids[: target_L - len(post_ids)] + post_ids

    assert min(gt_target_ids) >= shift_pos, f"S5 target {min(gt_target_ids)} < shift_pos={shift_pos}"
    assert bug_op_token_ids[0] % 4 == want_mod4
    placement = assert_strict_far_placement(
        gt_target_ids, len(out_ids), track="both",
        context_label=f"{pools.model_slug}/S5/L{target_L}/t{trial_idx}",
    )

    return {
        "input_ids": out_ids,
        "gt_target_token_ids": gt_target_ids,
        "gt_target_token_ids_turn2": [],
        "gt_competitor_token_ids": gt_comp_ids,
        "boundary_tags": _boundary_tags(
            gt_target_ids,
            placement,
            extra={
                "shift_token_pos": shift_pos,
                "prose_corpus_offset_start": pools.prose_corpus_skip_tokens + p_off,
                "bug_op_token_ids": bug_op_token_ids,
                "bug_op_mod_4": bug_op_token_ids[0] % 4,
                "lang": tmpl["lang"],
            },
        ),
        "meta": {
            "fn_name": fn_name,
            "lang": tmpl["lang"],
            "bug_expr": tmpl["bug_expr"],
            "fix_expr": tmpl["fix_expr"],
            "bug_op": tmpl["bug_op"],
            "fix_op": tmpl["fix_op"],
            "bug_line": tmpl["bug_line"],
            "fix_line": tmpl["fix_line"],
            "shift_token_pos": shift_pos,
        },
    }


# =============================================================================
# Parquet Shard Writer & Suite Orchestrator
# =============================================================================

SHARD_SCHEMA = pa.schema([
    ("example_id", pa.string()),
    ("model_slug", pa.string()),
    ("model_id", pa.string()),
    ("slice_name", pa.string()),
    ("target_length", pa.int32()),
    ("prompt_len", pa.int32()),
    ("trial_idx", pa.int32()),
    ("input_ids", pa.list_(pa.int32())),
    ("input_ids_sha256", pa.string()),
    ("gt_target_token_ids", pa.list_(pa.int32())),
    ("gt_target_token_ids_turn2", pa.list_(pa.int32())),
    ("gt_competitor_token_ids", pa.list_(pa.int32())),
    ("boundary_tags_json", pa.string()),
    ("meta_json", pa.string()),
])


def build_suite(
    model_slugs: list[str],
    slices: list[str],
    trials_per_slice: int,
    out_dir: Path,
    lengths_override: list[int] | None = None,
    allow_download: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    sources = PublicSources(allow_download=allow_download)

    manifest_shards = []
    summary_counts = {}

    for m_slug in model_slugs:
        spec = get_model_spec(m_slug)
        lengths = lengths_override if lengths_override else list(spec.lengths)
        print(f"\n=== Building suite for {spec.model_id} ({m_slug}) | lengths={lengths} ===", flush=True)
        tok = load_real_tokenizer(m_slug)
        pools = ModelTokenPools(tok, m_slug, sources)
        gov_cursor = 0

        for s_name in slices:
            for L in lengths:
                rows = []
                # Deterministic per-(model, slice, length) RNG seeded from SEED
                seed_str = f"{SEED}:{m_slug}:{s_name}:{L}"
                shard_seed = int(hashlib.sha256(seed_str.encode()).hexdigest()[:16], 16)
                rng = random.Random(shard_seed)

                for ti in range(trials_per_slice):
                    if s_name == "S1_MRCR_Crowding":
                        ex = build_s1_mrcr_trial(pools, L, ti, rng)
                    elif s_name == "S2_UUID_Overflow":
                        ex = build_s2_uuid_trial(pools, L, ti, rng)
                    elif s_name == "S3_GraphWalks_TwoTurn":
                        ex = build_s3_graphwalks_trial(pools, L, ti, rng)
                    elif s_name == "S4_NoLiMa_KinkBand":
                        ex = build_s4_nolima_trial(pools, sources, L, ti, rng, gov_cursor)
                        gov_cursor += L
                    elif s_name == "S5_Chimera_Shift":
                        ex = build_s5_chimera_trial(pools, L, ti, rng)
                    else:
                        raise ValueError(f"Unknown slice: {s_name}")

                    in_ids = [int(x) for x in ex["input_ids"]]
                    rows.append({
                        "example_id": f"{m_slug}_{s_name}_L{L}_t{ti:02d}",
                        "model_slug": m_slug,
                        "model_id": spec.model_id,
                        "slice_name": s_name,
                        "target_length": int(L),
                        "prompt_len": int(len(in_ids)),
                        "trial_idx": int(ti),
                        "input_ids": in_ids,
                        "input_ids_sha256": sha256_int_list(in_ids),
                        "gt_target_token_ids": [int(x) for x in ex["gt_target_token_ids"]],
                        "gt_target_token_ids_turn2": [int(x) for x in ex["gt_target_token_ids_turn2"]],
                        "gt_competitor_token_ids": [int(x) for x in ex["gt_competitor_token_ids"]],
                        "boundary_tags_json": json.dumps(ex["boundary_tags"], sort_keys=True),
                        "meta_json": json.dumps(ex["meta"], sort_keys=True),
                    })

                relpath = f"{m_slug}/{s_name}_L{L}.parquet"
                shard_path = out_dir / relpath
                shard_path.parent.mkdir(parents=True, exist_ok=True)
                tbl = pa.Table.from_pylist(rows, schema=SHARD_SCHEMA)
                pq.write_table(tbl, shard_path, compression="zstd")
                digest = sha256_file(shard_path)
                min_tgt = min(min(r["gt_target_token_ids"]) for r in rows)
                max_tgt = max(max(r["gt_target_token_ids"]) for r in rows)
                manifest_shards.append({
                    "relpath": relpath,
                    "model_slug": m_slug,
                    "model_id": spec.model_id,
                    "slice_name": s_name,
                    "target_length": int(L),
                    "n_trials": len(rows),
                    "sha256": digest,
                    "size_bytes": shard_path.stat().st_size,
                    "min_gt_pos": int(min_tgt),
                    "max_gt_pos": int(max_tgt),
                })
                summary_counts[f"{m_slug}/{s_name}/L{L}"] = len(rows)
                print(
                    f"  {relpath:48s} | {len(rows):2d} trials | gt_pos=[{min_tgt:6d}..{max_tgt:6d}] | "
                    f"{shard_path.stat().st_size / 1024:.1f} KiB | sha256={digest[:12]}",
                    flush=True,
                )

    manifest = {
        "seed": SEED,
        "trials_per_slice": trials_per_slice,
        "models": model_slugs,
        "slices": slices,
        "sources_provenance": sources.provenance,
        "total_shards": len(manifest_shards),
        "total_examples": sum(s["n_trials"] for s in manifest_shards),
        "shards": manifest_shards,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    dt = time.perf_counter() - t0
    print(
        f"\nSUITE BUILD COMPLETE: {manifest['total_examples']} examples across {manifest['total_shards']} shards "
        f"in {dt:.1f}s -> {manifest_path}",
        flush=True,
    )
    return manifest


def load_shard_examples(suite_dir: Path, model_slug: str, slice_name: str, target_length: int) -> list[dict[str, Any]]:
    path = suite_dir / model_slug / f"{slice_name}_L{target_length}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"Missing suite shard: {path}")
    tbl = pq.read_table(path)
    out = []
    for row in tbl.to_pylist():
        row["boundary_tags"] = json.loads(row.pop("boundary_tags_json"))
        row["meta"] = json.loads(row.pop("meta_json"))
        out.append(row)
    return out


def main():
    ap = argparse.ArgumentParser(description="Build the 5-Slice Adversarial Lost-Token Suite (CPU-only).")
    ap.add_argument("--models", nargs="*", default=list(MODEL_SPECS.keys()))
    ap.add_argument("--slices", nargs="*", default=list(SLICES))
    ap.add_argument("--lengths", type=int, nargs="*", default=None)
    ap.add_argument("--trials", type=int, default=DEFAULT_TRIALS_PER_SLICE)
    ap.add_argument("--out-dir", type=Path, default=default_suite_dir())
    ap.add_argument("--allow-download", action="store_true")
    args = ap.parse_args()

    build_suite(
        model_slugs=args.models,
        slices=args.slices,
        trials_per_slice=args.trials,
        out_dir=args.out_dir,
        lengths_override=args.lengths,
        allow_download=args.allow_download,
    )


if __name__ == "__main__":
    main()
