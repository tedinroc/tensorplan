"""Pure 64-bit integer schedule verifier matching ExecuTorch verify_storage_reuse(False).

Validates container types and schedule lengths in O(1) before hashing or sweeping,
enforces u64 offset bounds and closed-closed [birth, death] 2D non-overlap, and
provides an LRU VerificationCache keyed by instance_id and schedule digest.
"""

from __future__ import annotations

import bisect
from collections import OrderedDict
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

from .ir import GraphIR, MEM_ID_DRAM, MEM_ID_SRAM, Schedule, U64_MAX, is_strict_u64


@dataclass(frozen=True)
class VerificationResult:
    valid: bool
    reason: str
    m_sram: int = 0
    m_dram: int = 0
    c_roof: int = 0


def dram_cap_bytes(graph: GraphIR, m_base_single_pool: int) -> int:
    """Tightened 1.25x DRAM anti-bloat cap aligned to graph.hw.align_bytes."""
    return graph.align_up((5 * m_base_single_pool + 3) // 4)


def compute_lifetimes(
    graph: GraphIR, op_order: Tuple[int, ...]
) -> Tuple[Optional[Dict[int, Tuple[int, int]]], str]:
    """Verify valid topological order and recompute exact closed-closed [birth, death] lifetimes."""
    if not isinstance(op_order, (tuple, list)):
        return None, f"op_order must be tuple or list, got {type(op_order).__name__}"
    n_ops = len(graph.ops)
    if len(op_order) != n_ops:
        return None, f"op_order length {len(op_order)} != {n_ops}"

    op_map = graph.op_map()
    pos: Dict[int, int] = {}
    for step, oid in enumerate(op_order):
        if not is_strict_u64(oid):
            return None, f"non-u64 or bool op_id {oid!r}"
        if oid not in op_map:
            return None, f"unknown op_id {oid}"
        if oid in pos:
            return None, f"duplicate op_id {oid}"
        pos[oid] = step

    for oid, step in pos.items():
        for dep in op_map[oid].deps:
            if dep not in pos or pos[dep] >= step:
                return None, f"dependency violation: op {dep} must precede op {oid} (step {step})"

    last_step = n_ops - 1
    lifetimes: Dict[int, Tuple[int, int]] = {}
    for s in graph.dynamic_storages():
        if s.producer_op not in pos:
            return None, f"unknown producer_op {s.producer_op} for storage {s.storage_id}"
        birth = pos[s.producer_op]
        death = last_step if s.is_graph_output else birth
        for cid in s.consumer_ops:
            if cid not in pos:
                return None, f"unknown consumer_op {cid} for storage {s.storage_id}"
            cstep = pos[cid]
            if cstep <= birth:
                return None, f"storage {s.storage_id} consumed at step {cstep} <= birth {birth}"
            if not s.is_graph_output and cstep > death:
                death = cstep
        lifetimes[s.storage_id] = (birth, death)

    return lifetimes, "ok"


def _check_pool_non_overlap_and_peak(
    intervals: List[Tuple[int, int, int, int, int]],
) -> Tuple[bool, int, str]:
    """Exact closed-closed [birth, death] x [offset, offset + aligned_size) zero-overlap check."""
    if not intervals:
        return True, 0, "ok"

    peak = 0
    events: List[Tuple[int, int, int, int, int]] = []
    for sid, birth, death, off, end in intervals:
        if end <= off:
            continue  # Skip empty 0-byte intervals cleanly
        if end > peak:
            peak = end
        events.append((birth, 0, sid, off, end))
        events.append((death, 1, sid, off, end))

    if not events:
        return True, 0, "ok"

    events.sort(key=lambda e: (e[0], e[1], e[3]))
    active: List[Tuple[int, int, int]] = []

    for _step, etype, sid, off, end in events:
        if etype == 0:
            item = (off, end, sid)
            idx = bisect.bisect_left(active, item)
            if idx > 0:
                p_off, p_end, p_sid = active[idx - 1]
                if p_end > off:
                    return (
                        False,
                        0,
                        f"overlap between storage {p_sid} [{p_off},{p_end}) and {sid} [{off},{end})",
                    )
            if idx < len(active):
                n_off, n_end, n_sid = active[idx]
                if end > n_off:
                    return (
                        False,
                        0,
                        f"overlap between storage {sid} [{off},{end}) and {n_sid} [{n_off},{n_end})",
                    )
            active.insert(idx, item)
        else:
            item = (off, end, sid)
            idx = bisect.bisect_left(active, item)
            if idx < len(active) and active[idx] == item:
                active.pop(idx)

    return True, peak, "ok"


def _validate_schedule_types(
    schedule: Schedule,
    expected_n_ops: Optional[int] = None,
    expected_n_dyn: Optional[int] = None,
) -> Tuple[bool, str]:
    """O(1) container/length guard and strict u64 non-bool element validation."""
    if not isinstance(schedule, Schedule):
        return False, "schedule must be a Schedule instance"
    if not isinstance(schedule.op_order, (tuple, list)):
        return False, f"op_order must be tuple or list, got {type(schedule.op_order).__name__}"
    if not isinstance(schedule.mem_ids, dict) or not isinstance(schedule.mem_offsets, dict):
        return False, "mem_ids and mem_offsets must be dicts"
    if expected_n_ops is not None and len(schedule.op_order) != expected_n_ops:
        return False, f"op_order length {len(schedule.op_order)} != {expected_n_ops}"
    if len(schedule.mem_ids) != len(schedule.mem_offsets):
        return False, "mem_ids and mem_offsets length mismatch"
    if expected_n_dyn is not None and len(schedule.mem_ids) != expected_n_dyn:
        return False, f"mem_ids length {len(schedule.mem_ids)} != {expected_n_dyn}"

    for oid in schedule.op_order:
        if not is_strict_u64(oid):
            return False, f"invalid op_id type/value: {oid!r}"
    for k, v in schedule.mem_ids.items():
        if not is_strict_u64(k) or not is_strict_u64(v):
            return False, f"invalid mem_ids entry: ({k!r}, {v!r})"
    for k, v in schedule.mem_offsets.items():
        if not is_strict_u64(k) or not is_strict_u64(v):
            return False, f"invalid mem_offsets entry: ({k!r}, {v!r})"
    if set(schedule.mem_ids.keys()) != set(schedule.mem_offsets.keys()):
        return False, "mem_ids and mem_offsets key sets mismatch"
    return True, "ok"


def verify_schedule(
    graph: GraphIR,
    schedule: Schedule,
    b0_sram_cap: Optional[int] = None,
    m_base_single_pool: Optional[int] = None,
    c_base_all_sram: Optional[int] = None,
    beta_dram: Optional[int] = None,
) -> VerificationResult:
    """Verify a schedule against 64-bit integer alignment, Roofline, cap, and 2D non-overlap rules."""
    align = graph.hw.align_bytes
    if not is_strict_u64(align) or align <= 0 or (align & (align - 1)) != 0:
        return VerificationResult(False, f"invalid align_bytes {align!r}")

    dyn_storages = graph.dynamic_storages()
    ok_types, type_msg = _validate_schedule_types(
        schedule, expected_n_ops=len(graph.ops), expected_n_dyn=len(dyn_storages)
    )
    if not ok_types:
        return VerificationResult(False, type_msg)

    dyn_ids = {s.storage_id for s in dyn_storages}
    if set(schedule.mem_ids.keys()) != dyn_ids:
        return VerificationResult(False, "mem_ids/mem_offsets keys must match dynamic storage_ids exactly")

    c_base = c_base_all_sram if c_base_all_sram is not None else graph.c_all_sram()
    beta = beta_dram if beta_dram is not None else graph.beta_dram()
    m_dram_cap = dram_cap_bytes(graph, m_base_single_pool) if m_base_single_pool is not None else None

    dram_io_bytes = 0
    fast_m_sram = 0
    fast_m_dram = 0
    for s in dyn_storages:
        sid = s.storage_id
        mid = schedule.mem_ids[sid]
        off = schedule.mem_offsets[sid]
        if mid not in (MEM_ID_DRAM, MEM_ID_SRAM):
            return VerificationResult(False, f"invalid mem_id {mid} for storage {sid}")
        if (off % align) != 0:
            return VerificationResult(False, f"misaligned offset {off} for storage {sid}")
        aligned_sz = graph.align_up(s.size_bytes)
        if aligned_sz == 0 and off != 0:
            return VerificationResult(False, f"zero-byte storage {sid} must have offset 0, got {off}")
        end = off + aligned_sz
        if end > U64_MAX:
            return VerificationResult(False, f"offset + aligned_size overflows u64 for storage {sid}")
        if mid == MEM_ID_DRAM:
            dram_io_bytes += graph.storage_io_bytes(s)
            if end > fast_m_dram:
                fast_m_dram = end
        else:
            if end > fast_m_sram:
                fast_m_sram = end

    c_roof = c_base + beta * dram_io_bytes
    if 100 * c_roof > 150 * c_base:
        return VerificationResult(
            False, f"c_roof {c_roof} exceeds 1.50 * c_base ({150 * c_base // 100})", fast_m_sram, fast_m_dram, c_roof
        )
    if b0_sram_cap is not None and fast_m_sram > b0_sram_cap:
        return VerificationResult(
            False, f"m_sram {fast_m_sram} exceeds B_0 cap {b0_sram_cap}", fast_m_sram, fast_m_dram, c_roof
        )
    if m_dram_cap is not None and fast_m_dram > m_dram_cap:
        return VerificationResult(
            False, f"m_dram {fast_m_dram} exceeds 1.25*M_base cap {m_dram_cap}", fast_m_sram, fast_m_dram, c_roof
        )

    lifetimes, msg = compute_lifetimes(graph, schedule.op_order)
    if lifetimes is None:
        return VerificationResult(False, msg)

    dram_intervals: List[Tuple[int, int, int, int, int]] = []
    sram_intervals: List[Tuple[int, int, int, int, int]] = []
    for s in dyn_storages:
        sid = s.storage_id
        off = schedule.mem_offsets[sid]
        end = off + graph.align_up(s.size_bytes)
        birth, death = lifetimes[sid]
        rec = (sid, birth, death, off, end)
        if schedule.mem_ids[sid] == MEM_ID_DRAM:
            dram_intervals.append(rec)
        else:
            sram_intervals.append(rec)

    ok_sram, m_sram, msg_sram = _check_pool_non_overlap_and_peak(sram_intervals)
    if not ok_sram:
        return VerificationResult(False, f"SRAM {msg_sram}")

    ok_dram, m_dram, msg_dram = _check_pool_non_overlap_and_peak(dram_intervals)
    if not ok_dram:
        return VerificationResult(False, f"DRAM {msg_dram}")

    return VerificationResult(True, "ok", m_sram=m_sram, m_dram=m_dram, c_roof=c_roof)


class VerificationCache:
    """Bounded LRU schedule-hash cache for validator verification."""

    def __init__(self, max_entries: int = 100_000) -> None:
        self._cache: OrderedDict[Tuple, VerificationResult] = OrderedDict()
        self.max_entries = max_entries
        self.hits = 0
        self.misses = 0

    def prune_instances(self, active_instance_ids: Iterable[bytes]) -> int:
        keep = set(active_instance_ids)
        to_del = [k for k in self._cache if k[0] not in keep]
        for k in to_del:
            del self._cache[k]
        return len(to_del)

    def verify(
        self,
        instance_id: bytes,
        graph: GraphIR,
        schedule: Schedule,
        b0_sram_cap: Optional[int] = None,
        m_base_single_pool: Optional[int] = None,
        c_base_all_sram: Optional[int] = None,
        beta_dram: Optional[int] = None,
    ) -> VerificationResult:
        # Validate container types and sizes in O(1) before hashing.
        ok_types, type_msg = _validate_schedule_types(
            schedule, expected_n_ops=len(graph.ops), expected_n_dyn=len(graph.dynamic_storages())
        )
        if not ok_types:
            return VerificationResult(False, type_msg)

        key = (
            instance_id,
            b0_sram_cap,
            m_base_single_pool,
            c_base_all_sram,
            beta_dram,
            schedule.sha256(),
        )
        cached = self._cache.get(key)
        if cached is not None:
            self.hits += 1
            self._cache.move_to_end(key)
            return cached

        self.misses += 1
        res = verify_schedule(
            graph,
            schedule,
            b0_sram_cap=b0_sram_cap,
            m_base_single_pool=m_base_single_pool,
            c_base_all_sram=c_base_all_sram,
            beta_dram=beta_dram,
        )
        self._cache[key] = res
        if len(self._cache) > self.max_entries:
            self._cache.popitem(last=False)
        return res
