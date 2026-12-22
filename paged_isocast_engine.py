"""
Production Paged KV Serving Engine for IsoCast v3 (SM120).

Provides:
  1. StaticLayerPoolManager: Fixed-capacity per-layer PagedIsoCastPool allocated upfront from a
     page count or packed-KV VRAM budget with allow_grow=False (zero reallocations, CUDAGraph-stable
     device pointers).
  2. ExactTailPool: Fixed-slot pooled exact sink+local KV buffer, preallocated raw uncommitted tail
     buffer, and per-slot dual-gauge buffer per layer (indexed directly by pass1_paged_v3 via
     k_ex_slot_ids — zero cross-request padding, zero gather copy, O(1) in-place token append).
  3. PrefixBlockManager: Transactional 2-phase-commit 512-token super-block content-addressed prefix
     cache with refcounting, LRU eviction of refcount-0 blocks, atomic pre-OOM validation, deferred
     multi-layer publishing, rollback on failure, shared frozen SB0 dual-gauge (lam_d, s_q, s_k),
     and cached causal v_ref_state across shared prefixes.
  4. PagedIsoCastEngine: Unified serving engine supporting:
     - Prefix-cached initial, chunked, and multi-turn prefill (including cache hits on old_sb > 0),
     - Direct attention over packed PagedIsoCastPool pages via cuda_v3_paged_decode(..., return_lse=True)
       merged with native-GQA FlashAttention intra-chunk self-attention via exact online-softmax LSE
       (zero DynamicCache fallback, zero FP32 reference fallback, zero page unpacking),
     - Ragged multi-request batched decode with hoisted once-per-step metadata H2D transfer,
       pooled exact-tail slot indexing, O(1) in-place raw-tail updates, and live super-block closure.
"""

from collections import OrderedDict
from dataclasses import dataclass, field
import hashlib
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

import isometric_cascade_attn as ica
import cuda_isocast_kernels as cik


def _hash_block(prev_digest: bytes, tokens: Sequence[int], salt: bytes = b"") -> bytes:
    h = hashlib.blake2b(digest_size=16)
    h.update(prev_digest)
    h.update(salt)
    h.update(bytes(f"{len(tokens)}:", "ascii"))
    for tok in tokens:
        h.update(int(tok).to_bytes(8, "little", signed=True))
    return h.digest()


def _align_bf16_4d(x: torch.Tensor, D: int) -> torch.Tensor:
    """Ensure [1, H, T, D] BF16 satisfies fused CUDA pack/gauge/transform stride & pointer alignment."""
    vec_align = 2 * (D // 32)  # 4 B (D=64), 8 B (D=128), 16 B (D=256)
    y = x if x.dtype == torch.bfloat16 else x.to(torch.bfloat16)
    if (
        y.stride(3) != 1
        or y.stride(1) % D != 0
        or y.stride(2) % D != 0
        or y.data_ptr() % vec_align != 0
    ):
        y = y.contiguous()
        if y.data_ptr() % vec_align != 0:
            y = y.clone()
    return y


@dataclass
class _PrefixNode:
    digest: bytes
    page_id: int
    block_idx: int
    refcount: int = 0
    published: bool = False
    v_ref_states: Dict[int, Tuple[torch.Tensor, int]] = field(default_factory=dict)
    gauge_states: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = None


@dataclass
class _BlockPlan:
    old_sb: int
    new_sb: int
    entries: List[Tuple[_PrefixNode, bool]]  # (node, is_hit) for sb in [old_sb .. new_sb - 1]
    hit_nodes: List[_PrefixNode]
    miss_nodes: List[_PrefixNode]
    new_tokens_int: List[int]
    created_req: bool = False


class StaticLayerPoolManager:
    """
    Preallocates one static (allow_grow=False) PagedIsoCastPool per transformer layer.
    Note: vram_budget_bytes budgets the packed super-block page pools across all layers
    (separate from ExactTailPool).
    """

    def __init__(
        self,
        num_layers: int,
        H_kv: int,
        D: int,
        device: torch.device,
        num_pages: Optional[int] = None,
        vram_budget_bytes: Optional[int] = None,
    ):
        assert num_layers > 0 and H_kv > 0 and D in (64, 128, 256)
        if (num_pages is None) == (vram_budget_bytes is None):
            raise ValueError("Specify exactly one of num_pages or vram_budget_bytes")
        if num_pages is None:
            assert vram_budget_bytes is not None and vram_budget_bytes > 0
            p1_stride = 2 * D + 8 * D + 64 + 64
            bpp = H_kv * 16 * (
                p1_stride
                + 4 * 2
                + D * 2
                + (D // 16) * 2 * 32 * 4
                + 32 * 2
                + 2 * (D // 32) * 32 * 4
            )
            num_pages = int(vram_budget_bytes // (num_layers * bpp))
            if num_pages <= 0:
                raise RuntimeError(
                    f"vram_budget_bytes={vram_budget_bytes} too small for even 1 page across "
                    f"{num_layers} layers (needs {num_layers * bpp} B/page)"
                )
        self.num_layers = int(num_layers)
        self.num_pages = int(num_pages)
        self.H_kv = int(H_kv)
        self.D = int(D)
        self.device = device
        # Allocate one contiguous multi-layer backing pool so all layers can be packed in a
        # single cross-layer CUDA wave while preserving zero-copy per-layer PagedIsoCastPool views.
        self.unified_pool = cik.PagedIsoCastPool(
            self.num_layers * self.num_pages, H_kv, D, device, allow_grow=False
        )
        self.pools: List[cik.PagedIsoCastPool] = [
            self.unified_pool.slice_view(l * self.num_pages, self.num_pages)
            for l in range(self.num_layers)
        ]

    def total_nbytes(self) -> int:
        return sum(p.nbytes() for p in self.pools)

    def bytes_per_page_all_layers(self) -> int:
        return self.total_nbytes() // self.num_pages


class ExactTailPool:
    """
    Fixed-slot pooled exact sink+local KV buffer, preallocated raw uncommitted tail buffer,
    and per-slot dual-gauge buffer per layer.
    Indexed directly by pass1_paged_v3 via k_ex_slot_ids (zero copy / zero padding across requests,
    and O(1) in-place token append with zero per-step torch.cat).
    """

    def __init__(
        self,
        num_layers: int,
        max_active_seqs: int,
        H_kv: int,
        D: int,
        slot_cap: int,
        raw_cap: int,
        device: torch.device,
    ):
        assert num_layers > 0 and max_active_seqs > 0 and H_kv > 0 and D in (64, 128, 256)
        assert slot_cap > 0 and raw_cap > 0
        self.num_layers = int(num_layers)
        self.max_active_seqs = int(max_active_seqs)
        self.H_kv = int(H_kv)
        self.D = int(D)
        self.slot_cap = int(slot_cap)
        self.raw_cap = int(raw_cap)
        self.device = device
        # Single contiguous [num_layers, max_active_seqs, H_kv, ...] allocations with zero-copy
        # per-layer views so cross-layer batched super-block closure runs in one kernel wave.
        self._k_all = torch.empty((num_layers, max_active_seqs, H_kv, slot_cap, D), device=device, dtype=torch.bfloat16)
        self._v_all = torch.empty((num_layers, max_active_seqs, H_kv, slot_cap, D), device=device, dtype=torch.bfloat16)
        self._raw_k_all = torch.empty((num_layers, max_active_seqs, H_kv, raw_cap, D), device=device, dtype=torch.bfloat16)
        self._raw_v_all = torch.empty((num_layers, max_active_seqs, H_kv, raw_cap, D), device=device, dtype=torch.bfloat16)
        self._s_q_all = torch.empty((num_layers, max_active_seqs, H_kv, D), device=device, dtype=torch.float32)
        self._s_k_all = torch.empty((num_layers, max_active_seqs, H_kv, D), device=device, dtype=torch.float32)
        self.k_pools = [self._k_all[l] for l in range(num_layers)]
        self.v_pools = [self._v_all[l] for l in range(num_layers)]
        self.raw_k_pools = [self._raw_k_all[l] for l in range(num_layers)]
        self.raw_v_pools = [self._raw_v_all[l] for l in range(num_layers)]
        self.s_q_pools = [self._s_q_all[l] for l in range(num_layers)]
        self.s_k_pools = [self._s_k_all[l] for l in range(num_layers)]
        self._free: List[int] = list(range(max_active_seqs - 1, -1, -1))
        self._free_set = set(self._free)

    def alloc_slot(self) -> int:
        if not self._free:
            raise RuntimeError(f"ExactTailPool exhausted (max_active_seqs={self.max_active_seqs})")
        sid = self._free.pop()
        self._free_set.remove(sid)
        return sid

    def free_slot(self, sid: int) -> None:
        sid = int(sid)
        assert 0 <= sid < self.max_active_seqs and sid not in self._free_set, f"Invalid/double free slot {sid}"
        self._free.append(sid)
        self._free_set.add(sid)

    def nbytes(self) -> int:
        return sum(
            t.numel() * t.element_size()
            for t in (
                self.k_pools + self.v_pools + self.raw_k_pools + self.raw_v_pools
                + self.s_q_pools + self.s_k_pools
            )
        )


class PrefixBlockManager:
    """
    Transactional 2-phase-commit refcounted 512-token super-block prefix cache with LRU eviction.
    Manages synchronized physical page IDs across all layers of StaticLayerPoolManager:
      - plan_blocks(): atomic OOM pre-check before any state mutation; pins matched hits and
        reserves unpublished physical pages for misses (never poisoning _hash_to_node).
      - commit_plan(): publishes newly packed pages to _hash_to_node only after all layers succeed.
      - abort_plan(): rolls back matched refcounts and returns unpublished pages directly to _free_pages.
    """

    def __init__(self, pool_mgr: StaticLayerPoolManager, sink_tokens: int = 4, super_block: int = 512):
        self.pool_mgr = pool_mgr
        self.sink_tokens = int(sink_tokens)
        self.super_block = int(super_block)
        self._free_pages: List[int] = list(range(pool_mgr.num_pages - 1, -1, -1))
        self._free_set = set(self._free_pages)
        self._hash_to_node: Dict[bytes, _PrefixNode] = {}
        self._page_to_node: Dict[int, _PrefixNode] = {}
        self._lru_evictable: "OrderedDict[int, _PrefixNode]" = OrderedDict()
        self.pool_mgr.unified_pool._free.clear()
        self.pool_mgr.unified_pool._free_set.clear()
        for p in self.pool_mgr.pools:
            p._free.clear()
            p._free_set.clear()

    @property
    def num_free_pages(self) -> int:
        return len(self._free_pages)

    @property
    def num_cached_evictable(self) -> int:
        return len(self._lru_evictable)

    def compute_block_hashes(self, token_ids: Sequence[int], num_sb: int) -> List[bytes]:
        if num_sb <= 0:
            return []
        assert len(token_ids) >= self.sink_tokens + num_sb * self.super_block
        sink_slice = token_ids[: self.sink_tokens]
        prev = _hash_block(b"ISOCAST_SINK_V3", sink_slice)
        out = []
        for sb in range(num_sb):
            s = self.sink_tokens + sb * self.super_block
            e = s + self.super_block
            prev = _hash_block(prev, token_ids[s:e])
            out.append(prev)
        return out

    def _acquire_physical_page(self) -> int:
        if self._free_pages:
            pid = self._free_pages.pop()
            self._free_set.remove(pid)
            return pid
        if self._lru_evictable:
            pid, node = self._lru_evictable.popitem(last=False)
            assert node.refcount == 0
            if self._hash_to_node.get(node.digest) is node:
                del self._hash_to_node[node.digest]
            del self._page_to_node[pid]
            return pid
        raise RuntimeError(
            f"Static PagedIsoCastPool OOM: all {self.pool_mgr.num_pages} pages are actively pinned (0 free, 0 evictable)"
        )

    def plan_blocks(
        self,
        existing_page_ids: Sequence[int],
        all_hashes: Sequence[bytes],
        new_tokens_int: List[int],
        created_req: bool = False,
    ) -> _BlockPlan:
        """
        Atomically validate capacity, pin prefix hits (works for both old_sb == 0 and old_sb > 0),
        and reserve unpublished physical pages for misses. Raises OOM with ZERO side effects if
        insufficient free + evictable capacity exists.
        """
        old_sb = len(existing_page_ids)
        new_sb = len(all_hashes)
        if new_sb <= old_sb:
            return _BlockPlan(old_sb, old_sb, [], [], [], new_tokens_int, created_req)

        # Phase A: Read-only scan (ZERO state mutations before capacity check).
        # If old_sb > 0, only allow subsequent prefix hits if SB0 and parent SB_{old_sb-1} are the
        # canonical published nodes (guarantees identical frozen SB0 gauge & causal v_ref_state!).
        missed = False
        if old_sb > 0:
            sb0_ok = self._hash_to_node.get(all_hashes[0]) is self._page_to_node.get(int(existing_page_ids[0]))
            par_ok = self._hash_to_node.get(all_hashes[old_sb - 1]) is self._page_to_node.get(int(existing_page_ids[old_sb - 1]))
            if not (sb0_ok and par_ok):
                missed = True
        hit_nodes: List[_PrefixNode] = []
        miss_specs: List[Tuple[int, bytes]] = []
        for sb in range(old_sb, new_sb):
            digest = all_hashes[sb]
            node = None if missed else self._hash_to_node.get(digest)
            if node is not None:
                hit_nodes.append(node)
            else:
                missed = True
                miss_specs.append((sb, digest))

        hit_from_lru = sum(
            1 for n in hit_nodes if n.refcount == 0 and n.page_id in self._lru_evictable
        )
        available = len(self._free_pages) + len(self._lru_evictable) - hit_from_lru
        if len(miss_specs) > available:
            raise RuntimeError(
                f"Static PagedIsoCastPool OOM: need {len(miss_specs)} new pages, only {available} available "
                f"(free={len(self._free_pages)}, evictable={len(self._lru_evictable)}, "
                f"pinned_by_hits={hit_from_lru})"
            )

        # Phase B: Guaranteed-succeeding reservation (new miss nodes remain UNPUBLISHED until commit_plan)
        entries: List[Tuple[_PrefixNode, bool]] = []
        for node in hit_nodes:
            if node.refcount == 0 and node.page_id in self._lru_evictable:
                del self._lru_evictable[node.page_id]
            node.refcount += 1
            entries.append((node, True))

        miss_nodes: List[_PrefixNode] = []
        for sb, digest in miss_specs:
            pid = self._acquire_physical_page()
            node = _PrefixNode(digest=digest, page_id=pid, block_idx=sb, refcount=1, published=False)
            miss_nodes.append(node)
            entries.append((node, False))

        return _BlockPlan(old_sb, new_sb, entries, hit_nodes, miss_nodes, new_tokens_int, created_req)

    def commit_plan(self, plan: _BlockPlan) -> None:
        """Publish newly packed pages into the prefix cache once all layers have finished packing."""
        for node in plan.miss_nodes:
            self._page_to_node[node.page_id] = node
            if node.digest not in self._hash_to_node:
                self._hash_to_node[node.digest] = node
                node.published = True
            else:
                # Rare concurrent duplicate prefix: keep private & return straight to _free_pages on release
                node.published = False

    def abort_plan(self, plan: _BlockPlan) -> None:
        """Roll back a pending plan on error with zero refcount leaks and zero cache poisoning."""
        for node in reversed(plan.hit_nodes):
            assert node.refcount > 0
            node.refcount -= 1
            if node.refcount == 0 and node.published:
                self._lru_evictable[node.page_id] = node
                self._lru_evictable.move_to_end(node.page_id)
        for node in reversed(plan.miss_nodes):
            pid = node.page_id
            assert pid not in self._free_set and pid not in self._page_to_node
            self._free_pages.append(pid)
            self._free_set.add(pid)

    def release_blocks(self, page_ids: Sequence[int]) -> None:
        """Decrement refcounts on committed pages; refcount-0 published pages enter LRU cache."""
        for pid in reversed(page_ids):
            node = self._page_to_node[int(pid)]
            assert node.refcount > 0, f"Double release of page_id={pid}"
            node.refcount -= 1
            if node.refcount == 0:
                if node.published:
                    self._lru_evictable[node.page_id] = node
                    self._lru_evictable.move_to_end(node.page_id)
                else:
                    del self._page_to_node[node.page_id]
                    self._free_pages.append(node.page_id)
                    self._free_set.add(node.page_id)


@dataclass
class _RequestState:
    req_id: str
    slot_id: int
    token_ids: List[int] = field(default_factory=list)
    page_ids: List[int] = field(default_factory=list)
    block_hashes: List[bytes] = field(default_factory=list)
    total_tokens: int = 0
    far_span: int = 0
    tail_len: int = 0
    has_sink: bool = False
    ex_is_raw: bool = True
    # Per-layer gauge & causal state
    lam_d: Dict[int, torch.Tensor] = field(default_factory=dict)
    v_ref_state: Dict[int, Tuple[torch.Tensor, int]] = field(default_factory=dict)
    q_sq_sum: Dict[int, torch.Tensor] = field(default_factory=dict)
    q_sq_cnt: Dict[int, int] = field(default_factory=dict)
    # Per-layer length counters (data lives in ExactTailPool.k/v_pools and raw_k/v_pools!)
    _layer_far_sb: Dict[int, int] = field(default_factory=dict)
    _layer_t_ex: Dict[int, int] = field(default_factory=dict)
    _layer_raw_len: Dict[int, int] = field(default_factory=dict)
    _pending_plan: Optional[_BlockPlan] = None


@torch.no_grad()
def _causal_chunk_attn_with_lse(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Native-GQA FlashAttention causal intra-chunk self-attention returning:
      out: [1, H_q, T_q, D] FP32
      lse: [1, H_q, T_q] FP32
    Zero FP32 O(T_q^2) materialization and zero GQA head expansion.
    """
    out_bf, lse = torch.ops.aten._scaled_dot_product_flash_attention(
        q.contiguous(), k.contiguous(), v.contiguous(),
        dropout_p=0.0, is_causal=True, return_debug_mask=False, scale=scale,
    )[:2]
    return out_bf.float(), lse.float()


class PagedIsoCastEngine:
    """
    Production multi-request paged KV engine for IsoCast v3.
    Zero pool reallocations, transactional 512-token prefix sharing, pooled exact + raw tails,
    and native multi-turn / chunked prefill directly over packed PagedIsoCastPool pages.
    """

    def __init__(
        self,
        num_layers: int,
        H_q: int,
        H_kv: int,
        D: int,
        device: torch.device,
        cfg: Optional[ica.CascadeConfig] = None,
        num_pages: Optional[int] = None,
        vram_budget_bytes: Optional[int] = None,
        max_active_seqs: int = 32,
        d_rot: Optional[int] = None,
        rope_theta: Optional[float] = None,
        inv_freq: Optional[torch.Tensor] = None,
    ):
        self.cfg = cfg if cfg is not None else ica.CascadeConfig()
        if cfg is None:
            self.cfg.set_preset("balanced")
        assert self.cfg.super_block == 512 and self.cfg.cell_size == 32
        self.num_layers = int(num_layers)
        self.H_q = int(H_q)
        self.H_kv = int(H_kv)
        assert self.H_kv > 0 and self.H_q % self.H_kv == 0, f"H_q={H_q} must be divisible by H_kv={H_kv}"
        self.G = self.H_q // self.H_kv
        assert 1 <= self.G <= 8, f"Expected 1 <= G <= 8, got G={self.G}"
        self.D = int(D)
        self.d_rot = self.D if d_rot is None else int(d_rot)
        assert 0 <= self.d_rot <= self.D and self.d_rot % 2 == 0, f"Invalid d_rot={self.d_rot} for D={self.D}"
        if inv_freq is not None and self.d_rot > 0:
            assert inv_freq.ndim == 1 and inv_freq.numel() == self.d_rot // 2, (
                f"Expected 1D inv_freq of length {self.d_rot // 2}, got shape {tuple(inv_freq.shape)}"
            )
        self.device = device
        self.use_stride = ica.should_use_stride(self.D, self.d_rot, self.cfg)
        self.stride_m = (self.D // 64) if self.use_stride else 1
        self.signs = ica.get_rademacher(self.D, device)

        if self.cfg.phase_cluster:
            if inv_freq is not None or rope_theta is not None:
                class _RopeCfg:
                    pass
                class _RopeStub:
                    pass
                stub = _RopeStub()
                if inv_freq is not None:
                    stub._ic_inv_freq = inv_freq.to(device=device, dtype=torch.float32).contiguous()
                if rope_theta is not None:
                    rc = _RopeCfg()
                    rc.rope_theta = float(rope_theta)
                    stub.config = rc
                self.w_phase = ica.compute_phase_weights(stub, self.D, self.d_rot, self.cfg, device)
            else:
                self.w_phase = ica.compute_phase_weights(None, self.D, self.d_rot, self.cfg, device)
        else:
            self.w_phase = None

        self.pool_mgr = StaticLayerPoolManager(
            num_layers=num_layers, H_kv=H_kv, D=D, device=device,
            num_pages=num_pages, vram_budget_bytes=vram_budget_bytes,
        )
        slot_cap = self.cfg.sink_tokens + self.cfg.local_exact_tokens + self.cfg.super_block + 64
        raw_cap = self.cfg.local_exact_tokens + self.cfg.super_block + 64
        self.exact_pool = ExactTailPool(
            num_layers=num_layers, max_active_seqs=max_active_seqs, H_kv=H_kv, D=D,
            slot_cap=slot_cap, raw_cap=raw_cap, device=device,
        )
        self.block_mgr = PrefixBlockManager(
            self.pool_mgr, sink_tokens=self.cfg.sink_tokens, super_block=self.cfg.super_block,
        )
        self.requests: Dict[str, _RequestState] = {}
        self.prefix_cache_hits = 0
        self.prefix_cache_misses = 0
        self._decode_step_plan: Optional[Dict[str, Any]] = None

    def create_request(self, req_id: str) -> _RequestState:
        assert req_id not in self.requests, f"Request {req_id} already active"
        sid = self.exact_pool.alloc_slot()
        st = _RequestState(req_id=req_id, slot_id=sid)
        self.requests[req_id] = st
        return st

    def release_request(self, req_id: str) -> None:
        st = self.requests.pop(req_id)
        if st._pending_plan is not None:
            self.block_mgr.abort_plan(st._pending_plan)
            st._pending_plan = None
        if st.page_ids:
            self.block_mgr.release_blocks(st.page_ids)
        self.exact_pool.free_slot(st.slot_id)

    def _abort_pending_on_error(self, st: _RequestState, evict_on_midlayer: bool = False) -> None:
        """
        Roll back pending block reservations cleanly on error.
        If evict_on_midlayer=True (a GPU/runtime failure occurred after earlier layers already
        mutated ExactTailPool in-place), evict/release the request cleanly so no caller can
        ever attend over partially-updated cross-layer GPU buffers, with zero page/slot leaks.
        """
        plan = st._pending_plan
        st._pending_plan = None
        if plan is not None:
            self.block_mgr.abort_plan(plan)
            if (plan.created_req or evict_on_midlayer) and st.req_id in self.requests:
                self.release_request(st.req_id)

    def _plan_chunk_layer0(
        self, st: _RequestState, new_token_ids: Sequence[int], created_here: bool
    ) -> _BlockPlan:
        assert st._pending_plan is None, f"Request {st.req_id} has an uncommitted pending plan"
        new_tokens_int = [int(t) for t in new_token_ids]
        old_sb = len(st.page_ids)
        T_cand = len(st.token_ids) + len(new_tokens_int)
        max_far_span = max(0, ((T_cand - 1 - self.cfg.local_exact_tokens - self.cfg.sink_tokens) // 512) * 512)
        new_num_sb = max_far_span // 512
        if new_num_sb > old_sb:
            cand_tokens = st.token_ids + new_tokens_int
            all_hashes = self.block_mgr.compute_block_hashes(cand_tokens, new_num_sb)
            plan = self.block_mgr.plan_blocks(st.page_ids, all_hashes, new_tokens_int, created_req=created_here)
        else:
            plan = _BlockPlan(old_sb, old_sb, [], [], [], new_tokens_int, created_req=created_here)
        st._pending_plan = plan
        return plan

    @torch.no_grad()
    def prefill_chunk(
        self,
        layer_idx: int,
        req_id: str,
        new_token_ids: Sequence[int],
        q_chunk: torch.Tensor,
        k_chunk: torch.Tensor,
        v_chunk: torch.Tensor,
        scale: Optional[float] = None,
        omega_rms: Optional[torch.Tensor] = None,
        q_tile_past: int = 32,
        _plan_precomputed: bool = False,
    ) -> torch.Tensor:
        """
        Unified initial, chunked, or multi-turn prefill for 1 layer.
        - Must be called in layer order 0, 1, ..., num_layers - 1 for a given chunk.
        - When the request already has packed pages in StaticLayerPoolManager, attends directly
          over those packed pages via cuda_v3_paged_decode(..., return_lse=True) + exact online-softmax
          LSE merge with native-GQA FlashAttention intra-chunk self-attention.
        - Automatically reuses prefix-cached pages, SB0 dual gauge, and causal v_ref_state on BOTH
          initial (old_sb == 0) and multi-turn/chunked (old_sb > 0) prefix hits without overwriting
          live pinned pages.
        - Error contract:
          * Pool OOM at layer_idx == 0 raises BEFORE any GPU/request mutation (existing requests stay
            100% intact; newly auto-created requests are cleaned up with zero leaks).
          * Mid-layer GPU/runtime errors (after earlier layers mutated ExactTailPool in-place) roll
            back pending block reservations and cleanly evict the failed request with zero page/slot
            leaks so no caller can read partially-updated cross-layer buffers.
        """
        assert 0 <= layer_idx < self.num_layers, f"layer_idx={layer_idx} out of range [0, {self.num_layers})"
        assert q_chunk.ndim == 4 and q_chunk.shape[0] == 1 and q_chunk.shape[1] == self.H_q and q_chunk.shape[3] == self.D
        T_q = int(q_chunk.shape[2])
        assert T_q > 0, "prefill_chunk requires T_q > 0"
        assert len(new_token_ids) == T_q and k_chunk.shape == (1, self.H_kv, T_q, self.D) and v_chunk.shape == k_chunk.shape
        q_sc = float(scale) if scale is not None else (self.D ** -0.5)
        orig_dtype = q_chunk.dtype
        q_bf = _align_bf16_4d(q_chunk, self.D)
        k_bf = _align_bf16_4d(k_chunk, self.D)
        v_bf = _align_bf16_4d(v_chunk, self.D)

        created_here = False
        if req_id not in self.requests:
            assert layer_idx == 0, f"Request {req_id} must start at layer_idx=0, got {layer_idx}"
            st = self.create_request(req_id)
            created_here = True
        else:
            st = self.requests[req_id]

        # Plan global block allocations atomically once on layer 0 (ZERO state mutation on OOM!)
        if layer_idx == 0 and not _plan_precomputed:
            try:
                plan = self._plan_chunk_layer0(st, new_token_ids, created_here=created_here)
            except Exception:
                if created_here and req_id in self.requests:
                    self.requests.pop(req_id)
                    self.exact_pool.free_slot(st.slot_id)
                raise
        else:
            plan = st._pending_plan
            assert plan is not None, f"Request {req_id} layer_idx={layer_idx} called without layer 0 plan"

        try:
            return self._prefill_chunk_layer(
                layer_idx, st, plan, T_q, q_bf, k_bf, v_bf, q_sc, orig_dtype, omega_rms, q_tile_past
            )
        except Exception:
            self._abort_pending_on_error(st, evict_on_midlayer=True)
            raise

    def _prefill_chunk_layer(
        self,
        layer_idx: int,
        st: _RequestState,
        plan: _BlockPlan,
        T_q: int,
        q_bf: torch.Tensor,
        k_bf: torch.Tensor,
        v_bf: torch.Tensor,
        q_sc: float,
        orig_dtype: torch.dtype,
        omega_rms: Optional[torch.Tensor],
        q_tile_past: int,
    ) -> torch.Tensor:
        old_sb = plan.old_sb
        new_num_sb = plan.new_sb
        sid = st.slot_id
        k_pool = self.exact_pool.k_pools[layer_idx]
        v_pool = self.exact_pool.v_pools[layer_idx]
        raw_k_pool = self.exact_pool.raw_k_pools[layer_idx]
        raw_v_pool = self.exact_pool.raw_v_pools[layer_idx]
        s_q_pool = self.exact_pool.s_q_pools[layer_idx]
        s_k_pool = self.exact_pool.s_k_pools[layer_idx]
        layer_pool = self.pool_mgr.pools[layer_idx]

        prev_T = st._layer_t_ex.get(layer_idx, 0) if old_sb == 0 else (
            self.cfg.sink_tokens + old_sb * 512 + (st._layer_t_ex[layer_idx] - self.cfg.sink_tokens)
        )
        T_tot = prev_T + T_q

        # ---- 1. COMPUTE ATTENTION OUTPUT ----
        if old_sb == 0:
            if prev_T > 0:
                if T_tot <= self.exact_pool.slot_cap and new_num_sb == 0:
                    # Zero-copy in-place write before SDPA (eliminates O(T) torch.cat on C == 0 decode!)
                    k_pool[sid : sid + 1, :, prev_T:T_tot, :].copy_(k_bf)
                    v_pool[sid : sid + 1, :, prev_T:T_tot, :].copy_(v_bf)
                    k_all = k_pool[sid : sid + 1, :, :T_tot, :]
                    v_all = v_pool[sid : sid + 1, :, :T_tot, :]
                else:
                    k_all = torch.cat([k_pool[sid : sid + 1, :, :prev_T, :], k_bf], dim=2)
                    v_all = torch.cat([v_pool[sid : sid + 1, :, :prev_T, :], v_bf], dim=2)
                k_pos = torch.arange(T_tot, device=self.device)
                q_pos = torch.arange(prev_T, T_tot, device=self.device)
                attn_mask = (k_pos[None, :] <= q_pos[:, None])
                out_attn = F.scaled_dot_product_attention(
                    q_bf, k_all, v_all, attn_mask=attn_mask, scale=q_sc, enable_gqa=(self.H_q != self.H_kv)
                )
            else:
                k_all, v_all = k_bf, v_bf
                out_attn = F.scaled_dot_product_attention(
                    q_bf, k_bf, v_bf, is_causal=(T_q > 1), scale=q_sc, enable_gqa=(self.H_q != self.H_kv)
                )
            out_ret = out_attn.transpose(1, 2).contiguous().to(orig_dtype)
        else:
            # Request ALREADY has packed pages -> attend directly over packed pages + FlashAttention LSE merge!
            t_ex_past = st._layer_t_ex[layer_idx]
            C_past = old_sb * 16
            pt_1 = torch.tensor(st.page_ids[:old_sb], device=self.device, dtype=torch.int32).view(1, old_sb)
            sq_p = s_q_pool if (layer_idx in st.lam_d) else None
            sk_p = s_k_pool if (layer_idx in st.lam_d) else None

            out_past_tiles = []
            lse_past_tiles = []
            for qs in range(0, T_q, q_tile_past):
                qe = min(T_q, qs + q_tile_past)
                bt = qe - qs
                q_t = q_bf[:, :, qs:qe, :].permute(2, 1, 0, 3).contiguous()  # [bt, H_q, 1, D]
                pt_b = pt_1.expand(bt, old_sb).contiguous()
                nc_b = torch.full((bt,), C_past, device=self.device, dtype=torch.int32)
                tex_b = torch.full((bt,), t_ex_past, device=self.device, dtype=torch.int32)
                sl_b = torch.full((bt,), sid, device=self.device, dtype=torch.int32)
                o_p, l_p = cik.cuda_v3_paged_decode(
                    q_t, k_pool[:, :, :t_ex_past, :], v_pool[:, :, :t_ex_past, :],
                    layer_pool, pt_b, nc_b, tex_b, C_past,
                    self.signs, self.cfg, q_scale=q_sc,
                    signs_q=sq_p, signs_k=sk_p, omega_rms=omega_rms,
                    stride_m=self.stride_m, k_ex_slot_ids=sl_b, return_lse=True,
                )
                out_past_tiles.append(o_p.squeeze(1).transpose(0, 1).unsqueeze(0).float())
                lse_past_tiles.append(l_p.transpose(0, 1).unsqueeze(0))

            out_past = torch.cat(out_past_tiles, dim=2)
            lse_past = torch.cat(lse_past_tiles, dim=2)
            out_self, lse_self = _causal_chunk_attn_with_lse(q_bf, k_bf, v_bf, q_sc)

            # Exact online-softmax LSE merge (no clamp: empty-past -1e30 -> exp(-1e30) == 0.0 exact)
            m = torch.maximum(lse_past, lse_self)
            ep = torch.exp(lse_past - m)
            es = torch.exp(lse_self - m)
            wp = (ep / (ep + es)).unsqueeze(-1)
            out_merged = wp * out_past + (1.0 - wp) * out_self
            out_ret = out_merged.transpose(1, 2).contiguous().to(orig_dtype)

        # ---- 2. UPDATE CAUSAL SB0 QUERY ENERGY (skip on 1-shot prefill where compute_sb0_gauge handles it) ----
        if (
            self.cfg.use_act_cs
            and self.cfg.use_live_q_sb0
            and layer_idx not in st.lam_d
            and not (prev_T == 0 and new_num_sb > 0)
        ):
            ov_s = max(prev_T, self.cfg.sink_tokens)
            ov_e = min(T_tot, self.cfg.sink_tokens + 512)
            if ov_e > ov_s:
                q_sl = q_bf[:, :, ov_s - prev_T : ov_e - prev_T, :].float()
                q_e = q_sl.reshape(1, self.H_kv, self.G, ov_e - ov_s, self.D).pow(2).mean(dim=2).sum(dim=2)
                if layer_idx in st.q_sq_sum:
                    st.q_sq_sum[layer_idx] = st.q_sq_sum[layer_idx] + q_e
                    st.q_sq_cnt[layer_idx] += ov_e - ov_s
                else:
                    st.q_sq_sum[layer_idx] = q_e
                    st.q_sq_cnt[layer_idx] = ov_e - ov_s

        # ---- 3. PACK NEW SUPER-BLOCKS & UPDATE POOLED EXACT + RAW TAILS ----
        if old_sb == 0 and new_num_sb == 0:
            if prev_T == 0:
                k_pool[sid : sid + 1, :, :T_tot, :].copy_(k_bf)
                v_pool[sid : sid + 1, :, :T_tot, :].copy_(v_bf)
            # (When prev_T > 0 and new_num_sb == 0, k_bf/v_bf were already copied in-place above!)
            st._layer_t_ex[layer_idx] = T_tot
            st._layer_far_sb[layer_idx] = 0
            st._layer_raw_len[layer_idx] = 0
        elif old_sb == 0 and new_num_sb > 0:
            n_hit = len(plan.hit_nodes)
            if n_hit > 0 and plan.hit_nodes[0].gauge_states is not None and layer_idx in plan.hit_nodes[0].gauge_states:
                lam_d, s_q_l, s_k_l = plan.hit_nodes[0].gauge_states[layer_idx]
            elif self.cfg.use_act_cs:
                k_sb0 = _align_bf16_4d(k_all[:, :, self.cfg.sink_tokens : self.cfg.sink_tokens + 512, :], self.D)
                if prev_T == 0 and self.cfg.use_live_q_sb0:
                    q_sb0 = _align_bf16_4d(q_bf[:, :, self.cfg.sink_tokens : self.cfg.sink_tokens + 512, :], self.D)
                    lam_d, s_q_l, s_k_l = cik.compute_sb0_gauge_v3_cuda(
                        k_sb0, self.signs, q_sb0=q_sb0, d_rot=self.d_rot, stride_m=self.stride_m,
                    )
                else:
                    qc = st.q_sq_cnt.get(layer_idx, 0)
                    q_sq_mean = (st.q_sq_sum[layer_idx] / qc) if (self.cfg.use_live_q_sb0 and qc > 0) else None
                    lam_d = ica.compute_act_sb0_gauge(k_sb0, D=self.D, q_sq_mean=q_sq_mean, d_rot=self.d_rot)
                    lam_perm = ica.stride_interleave(lam_d) if self.use_stride else lam_d
                    s_q_l = (self.signs.view(1, 1, self.D) * lam_perm).contiguous()
                    s_k_l = (self.signs.view(1, 1, self.D) / lam_perm).contiguous()
            else:
                lam_d = s_q_l = s_k_l = None

            if lam_d is not None:
                st.lam_d[layer_idx] = lam_d
                s_q_pool[sid].copy_(s_q_l[0])
                s_k_pool[sid].copy_(s_k_l[0])
                node0 = plan.entries[0][0]
                if node0.gauge_states is None:
                    node0.gauge_states = {}
                node0.gauge_states.setdefault(layer_idx, (lam_d, s_q_l, s_k_l))
            st.q_sq_sum.pop(layer_idx, None)
            st.q_sq_cnt.pop(layer_idx, None)

            v_ref_prev = None
            for sb, (node, is_hit) in enumerate(plan.entries):
                if is_hit:
                    v_ref_prev = node.v_ref_states[layer_idx]
                else:
                    s0 = self.cfg.sink_tokens + sb * 512
                    e0 = s0 + 512
                    k_sb = _align_bf16_4d(k_all[:, :, s0:e0, :], self.D)
                    v_sb = _align_bf16_4d(v_all[:, :, s0:e0, :], self.D)
                    pt_sb = torch.tensor([[node.page_id]], device=self.device, dtype=torch.int32)
                    res = cik.bisect_and_pack_v3_cuda(
                        k_sb, v_sb, self.signs,
                        lam_d=lam_d, signs_k=s_k_l, w_d=self.w_phase,
                        lam_v=self.cfg.joint_kv_bisect_lam, phase_cluster=self.cfg.phase_cluster,
                        stride_m=self.stride_m, v_ref_state=v_ref_prev,
                        pool=layer_pool, page_table=pt_sb, page_off=0,
                    )
                    v_ref_prev = res["v_ref_state"]
                    node.v_ref_states[layer_idx] = v_ref_prev
            st.v_ref_state[layer_idx] = v_ref_prev

            far_end = self.cfg.sink_tokens + new_num_sb * 512
            tail_len = T_tot - far_end
            k_s_raw = _align_bf16_4d(k_all[:, :, : self.cfg.sink_tokens, :].clone(), self.D)
            v_s_raw = _align_bf16_4d(v_all[:, :, : self.cfg.sink_tokens, :].clone(), self.D)
            k_t_raw = _align_bf16_4d(k_all[:, :, far_end:T_tot, :].clone(), self.D)
            v_t_raw = _align_bf16_4d(v_all[:, :, far_end:T_tot, :].clone(), self.D)
            cik.transform_exact_v3_cuda(
                k_s_raw, v_s_raw, self.signs, s_k_l,
                k_pool[sid : sid + 1], v_pool[sid : sid + 1], out_tok_off=0, stride_m=self.stride_m,
            )
            if tail_len > 0:
                cik.transform_exact_v3_cuda(
                    k_t_raw, v_t_raw, self.signs, s_k_l,
                    k_pool[sid : sid + 1], v_pool[sid : sid + 1],
                    out_tok_off=self.cfg.sink_tokens, stride_m=self.stride_m,
                    k_raw_out=raw_k_pool[sid : sid + 1], v_raw_out=raw_v_pool[sid : sid + 1],
                    raw_tok_off=0,
                )
            st._layer_t_ex[layer_idx] = self.cfg.sink_tokens + tail_len
            st._layer_far_sb[layer_idx] = new_num_sb
            st._layer_raw_len[layer_idx] = tail_len
        else:
            # Request ALREADY had packed pages (old_sb > 0)
            lam_d = st.lam_d.get(layer_idx)
            s_k_l = s_k_pool[sid : sid + 1] if lam_d is not None else None
            prev_raw_len = st._layer_raw_len[layer_idx]
            add_sb = new_num_sb - old_sb
            if add_sb > 0:
                k_tail_all = torch.cat([raw_k_pool[sid : sid + 1, :, :prev_raw_len, :], k_bf], dim=2)
                v_tail_all = torch.cat([raw_v_pool[sid : sid + 1, :, :prev_raw_len, :], v_bf], dim=2)
                v_ref_prev = st.v_ref_state[layer_idx]
                for idx_sb, (node, is_hit) in enumerate(plan.entries):
                    if is_hit:
                        # Prefix cache hit on multi-turn/chunked SB closure: NEVER overwrite live page!
                        v_ref_prev = node.v_ref_states[layer_idx]
                    else:
                        s0 = idx_sb * 512
                        e0 = s0 + 512
                        k_sb = _align_bf16_4d(k_tail_all[:, :, s0:e0, :], self.D)
                        v_sb = _align_bf16_4d(v_tail_all[:, :, s0:e0, :], self.D)
                        pt_sb = torch.tensor([[node.page_id]], device=self.device, dtype=torch.int32)
                        res = cik.bisect_and_pack_v3_cuda(
                            k_sb, v_sb, self.signs,
                            lam_d=lam_d, signs_k=s_k_l, w_d=self.w_phase,
                            lam_v=self.cfg.joint_kv_bisect_lam, phase_cluster=self.cfg.phase_cluster,
                            stride_m=self.stride_m, v_ref_state=v_ref_prev,
                            pool=layer_pool, page_table=pt_sb, page_off=0,
                        )
                        v_ref_prev = res["v_ref_state"]
                        node.v_ref_states[layer_idx] = v_ref_prev
                st.v_ref_state[layer_idx] = v_ref_prev
                rem_k = _align_bf16_4d(k_tail_all[:, :, add_sb * 512 :, :], self.D)
                rem_v = _align_bf16_4d(v_tail_all[:, :, add_sb * 512 :, :], self.D)
                rem_len = int(rem_k.shape[2])
                if rem_len > 0:
                    cik.transform_exact_v3_cuda(
                        rem_k, rem_v, self.signs, s_k_l,
                        k_pool[sid : sid + 1], v_pool[sid : sid + 1],
                        out_tok_off=self.cfg.sink_tokens, stride_m=self.stride_m,
                        k_raw_out=raw_k_pool[sid : sid + 1], v_raw_out=raw_v_pool[sid : sid + 1],
                        raw_tok_off=0,
                    )
                st._layer_t_ex[layer_idx] = self.cfg.sink_tokens + rem_len
                st._layer_far_sb[layer_idx] = new_num_sb
                st._layer_raw_len[layer_idx] = rem_len
            else:
                old_t_ex = st._layer_t_ex[layer_idx]
                cik.transform_exact_v3_cuda(
                    k_bf, v_bf, self.signs, s_k_l,
                    k_pool[sid : sid + 1], v_pool[sid : sid + 1],
                    out_tok_off=old_t_ex, stride_m=self.stride_m,
                    k_raw_out=raw_k_pool[sid : sid + 1], v_raw_out=raw_v_pool[sid : sid + 1],
                    raw_tok_off=prev_raw_len,
                )
                st._layer_t_ex[layer_idx] = old_t_ex + T_q
                st._layer_raw_len[layer_idx] = prev_raw_len + T_q

        # ---- 4. COMMIT TRANSACTION ON FINAL LAYER ----
        if layer_idx == self.num_layers - 1:
            if plan.entries:
                self.block_mgr.commit_plan(plan)
                self.prefix_cache_hits += len(plan.hit_nodes)
                self.prefix_cache_misses += len(plan.miss_nodes)
                st.page_ids.extend(n.page_id for n, _ in plan.entries)
                st.block_hashes.extend(n.digest for n, _ in plan.entries)
            st.token_ids.extend(plan.new_tokens_int)
            st.total_tokens = T_tot
            st.far_span = new_num_sb * 512
            st.ex_is_raw = (new_num_sb == 0)
            st.has_sink = (T_tot >= self.cfg.sink_tokens)
            st.tail_len = (T_tot - self.cfg.sink_tokens - st.far_span) if st.has_sink else T_tot
            st._pending_plan = None

        return out_ret

    @torch.no_grad()
    def decode_batch(
        self,
        layer_idx: int,
        req_ids: Sequence[str],
        new_token_ids: Sequence[int],
        q_raw: torch.Tensor,
        k_new_raw: torch.Tensor,
        v_new_raw: torch.Tensor,
        scale: Optional[float] = None,
        omega_rms: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Ragged multi-request batched decode (1 token/request) across arbitrary active requests
        using pooled exact-tail slots (k_ex_slot_ids) and zero-reallocation static pools.
        - Must be called in layer order 0, 1, ..., num_layers - 1 for each decode step.
        - Steady-state C > 0 requests execute in a single ragged SM120 CUDA paged decode launch with
          hoisted once-per-step metadata H2D transfer, zero-copy fast path when all requests are
          steady-state, and O(1) in-place raw-tail updates.
        - Requests still in raw C == 0 (T < 645) or crossing a 512-token SB boundary (1/512 steps)
          route cleanly through prefill_chunk (zero-copy in-place SDPA for C == 0, direct SB pack on
          boundary crossing).
        """
        assert 0 <= layer_idx < self.num_layers, f"layer_idx={layer_idx} out of range [0, {self.num_layers})"
        B = len(req_ids)
        assert B > 0, "decode_batch requires non-empty req_ids"
        assert len(set(req_ids)) == B, "Duplicate req_ids in decode_batch"
        assert len(new_token_ids) == B
        assert q_raw.shape == (B, self.H_q, 1, self.D)
        assert k_new_raw.shape == (B, self.H_kv, 1, self.D) and v_new_raw.shape == k_new_raw.shape
        q_sc = float(scale) if scale is not None else (self.D ** -0.5)
        orig_dtype = q_raw.dtype
        q_bf = q_raw if q_raw.dtype == torch.bfloat16 else q_raw.to(torch.bfloat16)
        k_bf = k_new_raw if k_new_raw.dtype == torch.bfloat16 else k_new_raw.to(torch.bfloat16)
        v_bf = v_new_raw if v_new_raw.dtype == torch.bfloat16 else v_new_raw.to(torch.bfloat16)

        # Build ragged decode metadata AND pre-plan ALL fallback_idx block allocations atomically
        # on layer 0 BEFORE launching any kernel or mutating any steady_idx state!
        if layer_idx == 0:
            steady_idx: List[int] = []
            fallback_idx: List[int] = []
            for b, rid in enumerate(req_ids):
                st = self.requests[rid]
                next_T = st.total_tokens + 1
                next_sb = max(0, (next_T - 1 - self.cfg.local_exact_tokens - self.cfg.sink_tokens) // 512)
                cur_sb = len(st.page_ids)
                if cur_sb > 0 and next_sb == cur_sb:
                    steady_idx.append(b)
                else:
                    fallback_idx.append(b)

            # Atomic pre-plan of all fallback requests (if ANY boundary-crossing request OOMs,
            # roll back all earlier fallback plans and raise with ZERO mutation to steady_idx!)
            planned_fb: List[_RequestState] = []
            try:
                for b in fallback_idx:
                    st_fb = self.requests[req_ids[b]]
                    self._plan_chunk_layer0(st_fb, [int(new_token_ids[b])], created_here=False)
                    planned_fb.append(st_fb)
            except Exception:
                for st_fb in reversed(planned_fb):
                    self._abort_pending_on_error(st_fb, evict_on_midlayer=False)
                self._decode_step_plan = None
                raise

            step_plan: Dict[str, Any] = {
                "req_ids": tuple(req_ids),
                "steady_idx": steady_idx,
                "fallback_idx": fallback_idx,
                "all_steady": (len(steady_idx) == B),
            }
            if steady_idx:
                Bs = len(steady_idx)
                max_sb = max(len(self.requests[req_ids[b]].page_ids) for b in steady_idx)
                # Pack [nc (Bs), tex (Bs), sl (Bs), pt (Bs * max_sb)] into ONE pinned staging tensor -> 1 async H2D!
                nc_list, tex_list, sl_list, pt_flat = [], [], [], []
                max_tex = 0
                for b in steady_idx:
                    st = self.requests[req_ids[b]]
                    nsb = len(st.page_ids)
                    new_t_ex = st._layer_t_ex[0] + 1
                    nc_list.append(nsb * 16)
                    tex_list.append(new_t_ex)
                    sl_list.append(st.slot_id)
                    pt_flat.extend(st.page_ids)
                    if nsb < max_sb:
                        pt_flat.extend([0] * (max_sb - nsb))
                    max_tex = max(max_tex, new_t_ex)
                meta_pin = torch.tensor(nc_list + tex_list + sl_list + pt_flat, dtype=torch.int32).pin_memory()
                meta_gpu = meta_pin.to(self.device, non_blocking=True)
                nc_g = meta_gpu[0:Bs]
                tex_g = meta_gpu[Bs : 2 * Bs]
                sl_g = meta_gpu[2 * Bs : 3 * Bs]
                pt_g = meta_gpu[3 * Bs :].view(Bs, max_sb)
                step_plan.update({
                    "max_sb": max_sb,
                    "max_tex": max_tex,
                    "pt": pt_g,
                    "nc": nc_g,
                    "tex": tex_g,
                    "sl": sl_g,
                    "idx_t": None if len(steady_idx) == B else torch.tensor(steady_idx, device=self.device, dtype=torch.long),
                })
            self._decode_step_plan = step_plan
        else:
            step_plan = self._decode_step_plan
            assert step_plan is not None and step_plan["req_ids"] == tuple(req_ids), (
                f"decode_batch layer_idx={layer_idx} does not match layer 0 batch"
            )

        steady_idx = step_plan["steady_idx"]
        fallback_idx = step_plan["fallback_idx"]
        all_steady = step_plan["all_steady"]
        out = None if all_steady else torch.empty((B, 1, self.H_q, self.D), device=self.device, dtype=orig_dtype)

        steady_mutated = bool(steady_idx) and (layer_idx > 0)
        fb_mutated = set(fallback_idx) if layer_idx > 0 else set()
        try:
            # 1. Steady-state ragged batched decode (single SM120 4-kernel launch with k_ex_slot_ids!)
            if steady_idx:
                k_pool = self.exact_pool.k_pools[layer_idx]
                v_pool = self.exact_pool.v_pools[layer_idx]
                raw_k_pool = self.exact_pool.raw_k_pools[layer_idx]
                raw_v_pool = self.exact_pool.raw_v_pools[layer_idx]
                s_q_pool = self.exact_pool.s_q_pools[layer_idx]
                s_k_pool = self.exact_pool.s_k_pools[layer_idx]
                layer_pool = self.pool_mgr.pools[layer_idx]

                max_tex = step_plan["max_tex"]
                max_sb = step_plan["max_sb"]
                sl = step_plan["sl"]
                sq_p = s_q_pool if self.cfg.use_act_cs else None
                sk_p = s_k_pool if self.cfg.use_act_cs else None

                if all_steady:
                    q_s, k_s, v_s = q_bf, k_bf, v_bf
                else:
                    idx_t = step_plan["idx_t"]
                    q_s, k_s, v_s = q_bf.index_select(0, idx_t), k_bf.index_select(0, idx_t), v_bf.index_select(0, idx_t)

                o_s = cik.cuda_v3_paged_decode(
                    q_s, k_pool[:, :, :max_tex, :], v_pool[:, :, :max_tex, :],
                    layer_pool, step_plan["pt"], step_plan["nc"], step_plan["tex"], max_sb * 16,
                    self.signs, self.cfg, q_scale=q_sc,
                    k_new_raw=k_s, v_new_raw=v_s,
                    signs_q=sq_p, signs_k=sk_p, omega_rms=omega_rms,
                    stride_m=self.stride_m, k_ex_slot_ids=sl,
                )
                steady_mutated = True

                for b in steady_idx:
                    st = self.requests[req_ids[b]]
                    rlen = st._layer_raw_len[layer_idx]
                    raw_k_pool[st.slot_id, :, rlen, :].copy_(k_bf[b, :, 0, :])
                    raw_v_pool[st.slot_id, :, rlen, :].copy_(v_bf[b, :, 0, :])
                    st._layer_raw_len[layer_idx] = rlen + 1
                    st._layer_t_ex[layer_idx] += 1
                    if layer_idx == self.num_layers - 1:
                        st.token_ids.append(int(new_token_ids[b]))
                        st.total_tokens += 1
                        st.tail_len += 1

                if all_steady:
                    out = o_s.to(orig_dtype)
                else:
                    out[step_plan["idx_t"]] = o_s.to(orig_dtype)

            # 2. Requests at C == 0 or crossing a 512-token super-block boundary (1/512 steps)
            for b in fallback_idx:
                rid = req_ids[b]
                fb_mutated.add(b)
                o_b = self.prefill_chunk(
                    layer_idx, rid, [int(new_token_ids[b])],
                    q_bf[b : b + 1], k_bf[b : b + 1], v_bf[b : b + 1],
                    scale=q_sc, omega_rms=omega_rms,
                    _plan_precomputed=(layer_idx == 0),
                )
                out[b : b + 1] = o_b.to(orig_dtype)
        except Exception:
            self._decode_step_plan = None
            if steady_mutated:
                for b in steady_idx:
                    rid = req_ids[b]
                    if rid in self.requests:
                        self.release_request(rid)
            for b in fallback_idx:
                rid = req_ids[b]
                if rid not in self.requests:
                    continue
                if b in fb_mutated:
                    self.release_request(rid)
                elif self.requests[rid]._pending_plan is not None:
                    self._abort_pending_on_error(self.requests[rid], evict_on_midlayer=False)
            raise

        if layer_idx == self.num_layers - 1:
            self._decode_step_plan = None

        return out
