"""Canonical 64-bit integer Graph IR for TensorPlan (stdlib only, no PyTorch dependency).

Provides structural SSA/DAG validation (`validate_graph_ir`), domain-separated
slot instance hashing (`compute_instance_id`), and canonical schedule encoding.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Dict, List, Tuple


MEM_ID_DRAM = 1
MEM_ID_SRAM = 2
U64_MAX = (1 << 64) - 1


def is_strict_u64(val: object) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and 0 <= val <= U64_MAX


def align_up_int(size: int, align_bytes: int) -> int:
    return ((size + align_bytes - 1) // align_bytes) * align_bytes


@dataclass(frozen=True)
class StorageTensor:
    """Canonical dynamic activation storage object (1:1 with ExecuTorch non-const TensorSpec)."""

    storage_id: int
    size_bytes: int
    producer_op: int  # unique op_id writing this storage_id (-1 if graph input)
    consumer_ops: Tuple[int, ...]  # ALL ops reading this storage_id OR any transitive view
    is_graph_output: bool = False  # True if this storage_id OR any view reaches FX output
    is_graph_input: bool = False
    name: str = ""

    @property
    def is_dynamic(self) -> bool:
        """Graph inputs (alloc_graph_input=False) and const weights are excluded from U_dyn."""
        return (not self.is_graph_input) and self.producer_op >= 0

    @property
    def io_count(self) -> int:
        """Exact per-storage_id write + distinct consumer read accesses (0-consumer outputs still count 1 write)."""
        if not self.is_dynamic:
            return 0
        return 1 + len(self.consumer_ops) + (1 if self.is_graph_output else 0)

    def aligned_size(self, align_bytes: int) -> int:
        return align_up_int(self.size_bytes, align_bytes)

    def aligned_io_bytes(self, align_bytes: int) -> int:
        return self.aligned_size(align_bytes) * self.io_count

    @property
    def io_bytes(self) -> int:
        return self.size_bytes * self.io_count


@dataclass(frozen=True)
class OpNode:
    """Canonical functional operator node (natural PyTorch Edge IR / ExecuTorch ATen op)."""

    op_id: int
    name: str
    op_type: str
    input_storages: Tuple[int, ...]
    output_storages: Tuple[int, ...]
    flops: int
    const_weight_bytes: int
    deps: Tuple[int, ...]


@dataclass(frozen=True)
class HardwareProfile:
    """Exact integer Edge NPU / DSP / MCU / AI ASIC hardware cost parameters (zero floats)."""

    name: str
    align_bytes: int = 64
    rho_sram: int = 32
    beta_hw: int = 128
    launch_overhead: int = 50_000


@dataclass(frozen=True)
class GraphIR:
    """Deterministic, SHA-256-verifiable canonical computation graph."""

    graph_id: str
    model_family: str
    ops: Tuple[OpNode, ...]
    storages: Tuple[StorageTensor, ...]
    hw: HardwareProfile
    default_order: Tuple[int, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if not self.default_order:
            object.__setattr__(self, "default_order", tuple(op.op_id for op in self.ops))

    def storage_map(self) -> Dict[int, StorageTensor]:
        return {s.storage_id: s for s in self.storages}

    def op_map(self) -> Dict[int, OpNode]:
        return {op.op_id: op for op in self.ops}

    def dynamic_storages(self) -> List[StorageTensor]:
        return [s for s in self.storages if s.is_dynamic]

    def align_up(self, size: int) -> int:
        return align_up_int(size, self.hw.align_bytes)

    def storage_io_bytes(self, s: StorageTensor) -> int:
        return s.aligned_io_bytes(self.hw.align_bytes)

    def total_act_io_bytes(self) -> int:
        return sum(self.storage_io_bytes(s) for s in self.dynamic_storages())

    def op_all_bytes(self, op: OpNode, smap: Dict[int, StorageTensor]) -> int:
        act_in = sum(self.align_up(smap[sid].size_bytes) for sid in op.input_storages if sid in smap)
        act_out = sum(self.align_up(smap[sid].size_bytes) for sid in op.output_storages if sid in smap)
        return op.const_weight_bytes + act_in + act_out

    def op_base_cycles(self, op: OpNode, smap: Dict[int, StorageTensor]) -> int:
        all_b = self.op_all_bytes(op, smap)
        return max(op.flops, self.hw.rho_sram * all_b) + self.hw.launch_overhead

    def c_all_sram(self) -> int:
        smap = self.storage_map()
        return sum(self.op_base_cycles(op, smap) for op in self.ops)

    def beta_dram(self) -> int:
        """Lower-bounded synchronous DRAM penalty guaranteeing 100%-DRAM spill >= 2.00x C_base."""
        total_io = self.total_act_io_bytes()
        if total_io <= 0:
            return self.hw.beta_hw
        c_base = self.c_all_sram()
        ceil_div = (c_base + total_io - 1) // total_io
        return max(self.hw.beta_hw, ceil_div)

    def canonical_json(self) -> bytes:
        payload = {
            "graph_id": self.graph_id,
            "model_family": self.model_family,
            "hw": {
                "name": self.hw.name,
                "align_bytes": self.hw.align_bytes,
                "rho_sram": self.hw.rho_sram,
                "beta_hw": self.hw.beta_hw,
                "launch_overhead": self.hw.launch_overhead,
            },
            "default_order": list(self.default_order),
            "ops": [
                {
                    "op_id": o.op_id,
                    "name": o.name,
                    "op_type": o.op_type,
                    "input_storages": list(o.input_storages),
                    "output_storages": list(o.output_storages),
                    "flops": o.flops,
                    "const_weight_bytes": o.const_weight_bytes,
                    "deps": list(o.deps),
                }
                for o in self.ops
            ],
            "storages": [
                {
                    "storage_id": s.storage_id,
                    "size_bytes": s.size_bytes,
                    "aligned_bytes": self.align_up(s.size_bytes),
                    "producer_op": s.producer_op,
                    "consumer_ops": list(s.consumer_ops),
                    "is_graph_output": s.is_graph_output,
                    "is_graph_input": s.is_graph_input,
                    "name": s.name,
                }
                for s in self.storages
            ],
        }
        return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")

    def sha256(self) -> bytes:
        return hashlib.sha256(self.canonical_json()).digest()


def validate_graph_ir(graph: GraphIR) -> Tuple[bool, str]:
    """Validate SSA, DAG acyclicity, hardware parameters, and default_order invariants."""
    hw = graph.hw
    if (
        not is_strict_u64(hw.align_bytes)
        or hw.align_bytes <= 0
        or hw.align_bytes > 0xFFFFFFFF
        or (hw.align_bytes & (hw.align_bytes - 1)) != 0
    ):
        return False, f"align_bytes {hw.align_bytes!r} must be positive u32 power of two"
    if (
        not is_strict_u64(hw.rho_sram)
        or not is_strict_u64(hw.beta_hw)
        or hw.beta_hw <= 0
        or not is_strict_u64(hw.launch_overhead)
    ):
        return False, "invalid HardwareProfile integer parameters"
    if not graph.ops:
        return False, "GraphIR must contain at least one op"

    op_map = graph.op_map()
    if len(op_map) != len(graph.ops):
        return False, "duplicate op_id in GraphIR"
    smap = graph.storage_map()
    if len(smap) != len(graph.storages):
        return False, "duplicate storage_id in GraphIR"

    for s in graph.storages:
        if not is_strict_u64(s.storage_id):
            return False, f"invalid storage_id {s.storage_id!r}"
        if not is_strict_u64(s.size_bytes):
            return False, f"invalid size_bytes {s.size_bytes!r} for storage {s.storage_id}"
        if align_up_int(s.size_bytes, hw.align_bytes) > U64_MAX:
            return False, f"aligned size overflows u64 for storage {s.storage_id}"
        if len(set(s.consumer_ops)) != len(s.consumer_ops):
            return False, f"duplicate consumer_op in storage {s.storage_id}"
        for cid in s.consumer_ops:
            if not is_strict_u64(cid) or cid not in op_map:
                return False, f"storage {s.storage_id} has unknown consumer_op {cid!r}"
        if s.is_graph_input:
            if isinstance(s.producer_op, bool) or s.producer_op != -1:
                return False, f"graph input storage {s.storage_id} must have producer_op == -1"
        else:
            if not is_strict_u64(s.producer_op) or s.producer_op not in op_map:
                return False, f"dynamic storage {s.storage_id} has invalid producer_op {s.producer_op!r}"
            if s.storage_id not in op_map[s.producer_op].output_storages:
                return False, f"storage {s.storage_id} missing from producer op {s.producer_op}.output_storages"

    writers: Dict[int, int] = {}
    children: Dict[int, List[int]] = {op.op_id: [] for op in graph.ops}
    in_deg: Dict[int, int] = {}
    for op in graph.ops:
        if not is_strict_u64(op.op_id):
            return False, f"invalid op_id {op.op_id!r}"
        if not is_strict_u64(op.flops) or not is_strict_u64(op.const_weight_bytes):
            return False, f"invalid flops/const_weight_bytes for op {op.op_id}"
        if len(set(op.input_storages)) != len(op.input_storages):
            return False, f"duplicate input_storages in op {op.op_id}"
        if len(set(op.output_storages)) != len(op.output_storages):
            return False, f"duplicate output_storages in op {op.op_id}"
        if len(set(op.deps)) != len(op.deps):
            return False, f"duplicate deps in op {op.op_id}"
        for dep in op.deps:
            if not is_strict_u64(dep) or dep not in op_map:
                return False, f"op {op.op_id} has unknown dep {dep!r}"
            if dep == op.op_id:
                return False, f"self-dependency cycle on op {op.op_id}"
            children[dep].append(op.op_id)
        in_deg[op.op_id] = len(op.deps)
        for sid in op.output_storages:
            if sid not in smap:
                return False, f"op {op.op_id} outputs unknown storage {sid}"
            if smap[sid].is_graph_input:
                return False, f"op {op.op_id} cannot write graph input storage {sid}"
            if sid in writers:
                return False, f"SSA violation: storage {sid} written by ops {writers[sid]} and {op.op_id}"
            writers[sid] = op.op_id
            if smap[sid].producer_op != op.op_id:
                return False, f"storage {sid} producer_op {smap[sid].producer_op} != {op.op_id}"
        for sid in op.input_storages:
            if sid not in smap:
                return False, f"op {op.op_id} reads unknown storage {sid}"
            s = smap[sid]
            if s.is_dynamic:
                if op.op_id not in s.consumer_ops:
                    return False, f"op {op.op_id} missing from storage {sid}.consumer_ops"
                if s.producer_op not in op.deps:
                    return False, f"producer {s.producer_op} of storage {sid} missing from op {op.op_id}.deps"

    for s in graph.dynamic_storages():
        for cid in s.consumer_ops:
            if s.producer_op not in op_map[cid].deps:
                return False, f"consumer op {cid} of storage {s.storage_id} missing producer {s.producer_op} in deps"

    # Kahn's algorithm: reject any dependency cycle
    queue = [oid for oid, deg in in_deg.items() if deg == 0]
    visited = 0
    while queue:
        u = queue.pop()
        visited += 1
        for v in children[u]:
            in_deg[v] -= 1
            if in_deg[v] == 0:
                queue.append(v)
    if visited != len(graph.ops):
        return False, "dependency cycle detected in GraphIR"

    # Validate default_order is a valid topological permutation
    if len(graph.default_order) != len(graph.ops):
        return False, "default_order length mismatch"
    dpos: Dict[int, int] = {}
    for idx, oid in enumerate(graph.default_order):
        if not is_strict_u64(oid) or oid not in op_map or oid in dpos:
            return False, f"invalid or duplicate op_id {oid!r} in default_order"
        dpos[oid] = idx
    for oid, idx in dpos.items():
        for dep in op_map[oid].deps:
            if dpos[dep] >= idx:
                return False, f"default_order violates dependency {dep} -> {oid}"

    if graph.c_all_sram() <= 0:
        return False, "c_all_sram must be strictly positive"
    return True, "ok"


def compute_instance_id(
    graph_sha256: bytes,
    b0_cap: int,
    m_base: int,
    beta_dram: int,
    align_bytes: int,
    birth_epoch: int,
    slot_index: int,
) -> bytes:
    """Domain-separated instance ID binding graph hash, hardware caps, and pool slot."""
    if len(graph_sha256) != 32:
        raise ValueError(f"graph_sha256 must be 32 bytes, got {len(graph_sha256)}")
    if isinstance(slot_index, bool) or not (0 <= slot_index <= 255):
        raise ValueError(f"slot_index {slot_index!r} out of u8 range [0, 255]")
    if isinstance(birth_epoch, bool) or not (0 <= birth_epoch <= 0xFFFFFFFF):
        raise ValueError(f"birth_epoch {birth_epoch!r} out of u32 range")
    h = hashlib.sha256()
    h.update(b"TP1:inst:")
    h.update(graph_sha256)
    h.update(b0_cap.to_bytes(8, "big"))
    h.update(m_base.to_bytes(8, "big"))
    h.update(beta_dram.to_bytes(8, "big"))
    h.update(align_bytes.to_bytes(4, "big"))
    h.update(birth_epoch.to_bytes(4, "big"))
    h.update(slot_index.to_bytes(1, "big"))
    return h.digest()


@dataclass(frozen=True)
class Schedule:
    """Miner-submitted 1-to-1 ExecuTorch schedule (topological order + native mem_id & mem_offset)."""

    op_order: Tuple[int, ...]
    mem_ids: Dict[int, int]
    mem_offsets: Dict[int, int]

    def canonical_bytes(self) -> bytes:
        """Canonical JSON encoding hashing both mem_ids and mem_offsets."""
        payload = {
            "op_order": list(self.op_order),
            "mem_ids": [[sid, self.mem_ids[sid]] for sid in sorted(self.mem_ids.keys())],
            "mem_offsets": [[sid, self.mem_offsets[sid]] for sid in sorted(self.mem_offsets.keys())],
        }
        return json.dumps(payload, separators=(",", ":")).encode("utf-8")

    def sha256(self) -> bytes:
        return hashlib.sha256(self.canonical_bytes()).digest()
