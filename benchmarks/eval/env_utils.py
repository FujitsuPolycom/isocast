"""Portable path and dataset resolution helpers for IsoCast evaluation scripts."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = Path(__file__).resolve().parent


def setup_paths(need_b12x: bool = False) -> Path:
    """Add repository root (and optional FlashInfer b12x compat path) to sys.path."""
    for p in (str(REPO_ROOT), str(EVAL_DIR)):
        if p not in sys.path:
            sys.path.insert(0, p)

    fi_env = os.environ.get("FLASHINFER_PATH", "").strip()
    if fi_env:
        fi_root = Path(fi_env).expanduser().resolve()
        if str(fi_root) not in sys.path:
            sys.path.insert(0, str(fi_root))
        compat = fi_root / "flashinfer" / "experimental" / "b12x" / "_compat"
        if need_b12x and compat.is_dir() and str(compat) not in sys.path:
            sys.path.insert(0, str(compat))
    elif need_b12x:
        try:
            import flashinfer  # type: ignore

            compat = Path(flashinfer.__file__).resolve().parent / "experimental" / "b12x" / "_compat"
            if compat.is_dir() and str(compat) not in sys.path:
                sys.path.insert(0, str(compat))
        except Exception:
            pass

    return REPO_ROOT


def default_kv_dir() -> str:
    return os.environ.get("ISOCAST_KV_DIR", os.path.join(tempfile.gettempdir(), "isocast_eval_kv"))


def _resolve_hf_dataset_file(env_var: str, repo_id: str, filename: str) -> str:
    override = os.environ.get(env_var, "").strip()
    if override:
        return override
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo_id=repo_id, filename=filename, repo_type="dataset")


def get_multihop_corpus_path() -> str:
    return _resolve_hf_dataset_file("ISOCAST_MULTIHOP_PATH", "yixuantt/MultiHopRAG", "corpus.json")


def get_govreport_test_path() -> str:
    return _resolve_hf_dataset_file(
        "ISOCAST_GOVREPORT_TEST_PATH",
        "ccdv/govreport-summarization",
        "document/test-00000-of-00001.parquet",
    )


def get_govreport_val_path() -> str:
    return _resolve_hf_dataset_file(
        "ISOCAST_GOVREPORT_VAL_PATH",
        "ccdv/govreport-summarization",
        "document/validation-00000-of-00001.parquet",
    )
