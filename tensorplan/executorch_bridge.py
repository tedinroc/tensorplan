"""ExecuTorch 1.6+ .pte compiler bridge and numerical parity checker.

Intended to run inside `Dockerfile.executorch` (separate from the stdlib-only validator):
1. `extract_graph_ir_from_edge_gm`: converts a functional Edge FX GraphModule to `GraphIR`,
   accounting for lifted tensor constants, multi-output tuples, and `tp_node_key` tags.
2. `apply_fx_topological_reorder`: dependency-closed FX node reordering for use in
   `EdgeProgramManager.transform()` prior to `to_executorch()`.
3. `make_tensorplan_memory_planning_pass`: custom `MemoryPlanningPass` injecting exact 2-pool
   `(mem_id, mem_offset)` allocations, propagating multi-hop `storage_base` alias chains, and
   returning `[0, m_dram_bytes, m_sram_bytes]` for ExecuTorch 1.6 `apply_algo`.
4. `verify_pte_numerical_parity`: executes baseline and optimized `.pte` binaries under
   `Verification.InternalConsistency` on single-threaded portable CPU and returns max abs diff.
"""

from __future__ import annotations

import inspect
import math
import operator
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from .ir import GraphIR, HardwareProfile, OpNode, StorageTensor, align_up_int


def _is_alloc_node(node) -> bool:
    if node.op != "call_function":
        return False
    target = node.target
    try:
        from executorch.exir import memory as exir_memory

        if target is exir_memory.alloc:
            return True
    except ImportError:
        pass
    mod = getattr(target, "__module__", "") or ""
    name = getattr(target, "__name__", "") or ""
    return (mod.endswith(".memory") and name == "alloc") or ("memory.alloc" in str(target))


def _is_getitem_node(node) -> bool:
    return node.op == "call_function" and (
        node.target is operator.getitem or getattr(node.target, "__name__", "") == "getitem"
    )


def apply_fx_topological_reorder(graph_module, op_name_order: List[str]):
    """Lossless recursive-closure topological reorder on a functional Edge FX GraphModule BEFORE to_executorch()."""
    graph = graph_module.graph
    fixed_front = [n for n in graph.nodes if n.op in ("placeholder", "get_attr")]
    outputs = [n for n in graph.nodes if n.op == "output"]
    fixed_set = set(fixed_front) | set(outputs)
    by_name = {n.name: n for n in graph.nodes if n not in fixed_set}

    visited = set(fixed_front)
    ordered_nodes: List = []

    def emit_with_deps(node) -> None:
        if node in visited or node in fixed_set:
            return
        for inp in node.all_input_nodes:
            if inp not in visited and inp not in fixed_set:
                emit_with_deps(inp)
        visited.add(node)
        ordered_nodes.append(node)
        for user in list(node.users.keys()):
            if _is_getitem_node(user) and user not in visited and user not in fixed_set:
                visited.add(user)
                ordered_nodes.append(user)

    for name in op_name_order:
        if name in by_name:
            emit_with_deps(by_name[name])

    for n in list(graph.nodes):
        if n not in visited and n not in fixed_set:
            emit_with_deps(n)

    if fixed_front:
        anchor = fixed_front[-1]
        for node in ordered_nodes:
            anchor.append(node)
            anchor = node
    elif ordered_nodes:
        first_out = outputs[0] if outputs else None
        for node in ordered_nodes:
            if first_out is not None:
                first_out.prepend(node)
        anchor = ordered_nodes[-1]
    else:
        anchor = None

    if anchor is not None:
        for out_n in outputs:
            anchor.append(out_n)
            anchor = out_n

    # Stamp persistent tp_node_key on every functional op node so ToOutVarPass renames never break lookup
    for n in graph.nodes:
        if n not in fixed_set and not _is_getitem_node(n):
            n.meta.setdefault("tp_node_key", n.name)

    graph.lint()
    graph_module.recompile()
    return graph_module


def _estimate_fx_node_flops(node, val) -> int:
    """Deterministic integer FLOPs estimate for functional Edge ATen ops."""
    import torch
    import torch.utils._pytree as pytree

    tname = str(node.target)
    leaves = [t for t in pytree.tree_leaves(val) if isinstance(t, torch.Tensor)]
    out_elems = sum(t.numel() for t in leaves)
    if "convolution" in tname and len(node.args) >= 2:
        w = node.args[1].meta.get("val") if hasattr(node.args[1], "meta") else None
        if isinstance(w, torch.Tensor) and w.ndim >= 4 and leaves:
            out_t = leaves[0]
            k_prod = 1
            for d in w.shape[1:]:
                k_prod *= int(d)
            return int(2 * out_t.numel() * k_prod)
    if ("mm" in tname or "linear" in tname or "addmm" in tname) and len(node.args) >= 2:
        w = node.args[1].meta.get("val") if hasattr(node.args[1], "meta") else None
        if isinstance(w, torch.Tensor) and w.ndim == 2 and leaves:
            return int(2 * leaves[0].numel() * int(w.shape[1]))
    return max(1, int(out_elems * 4))


def extract_graph_ir_from_edge_gm(
    graph_module,
    graph_signature,
    hw: HardwareProfile,
    graph_id: str,
    model_family: str = "executorch_fx",
) -> Tuple[GraphIR, Dict[int, str], Dict[int, Tuple[str, int]]]:
    """Extract a canonical pure-integer `GraphIR` directly from a functional Edge FX `GraphModule`."""
    import torch
    import torch.utils._pytree as pytree

    graph = graph_module.graph
    param_inputs = (
        set(getattr(graph_signature, "inputs_to_parameters", {}).keys())
        | set(getattr(graph_signature, "inputs_to_buffers", {}).keys())
        | set(getattr(graph_signature, "inputs_to_lifted_tensor_constants", {}).keys())
    )

    output_nodes = [n for n in graph.nodes if n.op == "output"]
    graph_output_producers: Set = set()
    for out_n in output_nodes:
        for leaf in pytree.tree_leaves(out_n.args):
            if hasattr(leaf, "op"):
                graph_output_producers.add(leaf)

    next_sid = 0
    node_out_sids: Dict[Any, List[int]] = {}
    s_size: Dict[int, int] = {}
    s_prod: Dict[int, int] = {}
    s_cons: Dict[int, List[int]] = {}
    s_name: Dict[int, str] = {}
    s_is_in: Set[int] = set()
    s_is_out: Set[int] = set()
    sid_to_spec_key: Dict[int, Tuple[str, int]] = {}
    const_node_bytes: Dict[Any, int] = {}

    for node in graph.nodes:
        if node.op in ("placeholder", "get_attr"):
            val = node.meta.get("val")
            tbytes = sum(t.numel() * t.element_size() for t in pytree.tree_leaves(val) if isinstance(t, torch.Tensor))
            if node.name in param_inputs or node.op == "get_attr":
                const_node_bytes[node] = tbytes
            else:
                sid = next_sid
                next_sid += 1
                s_size[sid] = tbytes
                s_prod[sid] = -1
                s_cons[sid] = []
                s_name[sid] = node.name
                s_is_in.add(sid)
                node_out_sids[node] = [sid]

    ops: List[OpNode] = []
    op_id_to_node_name: Dict[int, str] = {}
    getitem_alias: Dict[Any, int] = {}

    for node in graph.nodes:
        if node.op in ("placeholder", "get_attr", "output"):
            continue
        if _is_getitem_node(node):
            parent, idx = node.args[0], int(node.args[1])
            if parent in node_out_sids and idx < len(node_out_sids[parent]):
                getitem_alias[node] = node_out_sids[parent][idx]
            continue

        oid = len(ops)
        op_id_to_node_name[oid] = node.name
        node.meta["tp_node_key"] = node.name

        in_sids: List[int] = []
        w_bytes = 0
        for inp in node.all_input_nodes:
            if inp in const_node_bytes:
                w_bytes += const_node_bytes[inp]
            elif inp in getitem_alias:
                in_sids.append(getitem_alias[inp])
            elif inp in node_out_sids:
                in_sids.extend(node_out_sids[inp])

        uniq_in = tuple(dict.fromkeys(in_sids))
        deps = tuple(dict.fromkeys(s_prod[i] for i in uniq_in if s_prod[i] >= 0))
        for i in uniq_in:
            s_cons[i].append(oid)

        val = node.meta.get("val")
        out_tensors = [t for t in pytree.tree_leaves(val) if isinstance(t, torch.Tensor)]
        out_sids: List[int] = []
        for idx, t in enumerate(out_tensors):
            sid = next_sid
            next_sid += 1
            s_size[sid] = int(t.numel() * t.element_size())
            s_prod[sid] = oid
            s_cons[sid] = []
            s_name[sid] = f"{node.name}:{idx}"
            sid_to_spec_key[sid] = (node.name, idx)
            out_sids.append(sid)
        node_out_sids[node] = out_sids

        if node in graph_output_producers:
            for sid in out_sids:
                s_is_out.add(sid)

        ops.append(
            OpNode(
                op_id=oid,
                name=node.name,
                op_type=str(node.target),
                input_storages=uniq_in,
                output_storages=tuple(out_sids),
                flops=_estimate_fx_node_flops(node, val),
                const_weight_bytes=w_bytes,
                deps=deps,
            )
        )

    for g_node, sid in getitem_alias.items():
        if g_node in graph_output_producers:
            s_is_out.add(sid)

    storages = tuple(
        StorageTensor(
            storage_id=sid,
            size_bytes=s_size[sid],
            producer_op=s_prod[sid],
            consumer_ops=tuple(dict.fromkeys(s_cons[sid])),
            is_graph_output=(sid in s_is_out),
            is_graph_input=(sid in s_is_in),
            name=s_name[sid],
        )
        for sid in range(next_sid)
    )
    ir = GraphIR(
        graph_id=graph_id,
        model_family=model_family,
        ops=tuple(ops),
        storages=storages,
        hw=hw,
        default_order=tuple(range(len(ops))),
    )
    return ir, op_id_to_node_name, sid_to_spec_key


def make_tensorplan_memory_planning_pass(
    spec_key_to_alloc: Dict[Tuple[str, int], Tuple[int, int]],
    m_dram_bytes: int,
    m_sram_bytes: int,
    align_bytes: int = 64,
):
    """Build an ExecuTorch 1.6+ MemoryPlanningPass injecting exact 2-pool (mem_id, mem_offset)."""
    import torch
    import torch.utils._pytree as pytree
    from executorch.exir.passes import MemoryPlanningPass

    def _is_tensor_spec(obj) -> bool:
        return obj is not None and hasattr(obj, "shape") and hasattr(obj, "dtype")

    def tensorplan_algo(alignment, specs, graph_module, graph_signature, *args, **kwargs):
        eff_align = max(int(alignment), int(align_bytes))
        spec_to_key: Dict[Any, Tuple[str, int]] = {}
        alloc_nodes: List[Any] = []

        for subgm in graph_module.modules():
            if not hasattr(subgm, "graph"):
                continue
            for node in subgm.graph.nodes:
                if node.op in ("placeholder", "get_attr", "output") or _is_getitem_node(node):
                    continue
                if _is_alloc_node(node):
                    alloc_nodes.append(node)
                    continue
                node_key = node.meta.get("tp_node_key", node.name)
                spec_leaves = [s for s in pytree.tree_leaves(node.meta.get("spec")) if _is_tensor_spec(s)]
                for idx, spec in enumerate(spec_leaves):
                    if spec in specs and spec not in spec_to_key:
                        spec_to_key[spec] = (node_key, idx)

        # Fallback: map any spec attached only to a `memory.alloc` node via its unique `.out` consumer
        for alloc_n in alloc_nodes:
            spec_leaves = [s for s in pytree.tree_leaves(alloc_n.meta.get("spec")) if _is_tensor_spec(s)]
            users = [u for u in alloc_n.users.keys() if not _is_getitem_node(u)]
            if len(users) == 1:
                owner_key = users[0].meta.get("tp_node_key", users[0].name)
                for idx, spec in enumerate(spec_leaves):
                    if spec in specs and spec not in spec_to_key:
                        spec_to_key[spec] = (owner_key, idx)

        actual_max = {1: 0, 2: 0}
        mem_obj_counter = 1

        assigned_primary: Dict[Any, Tuple[int, int, int]] = {}
        for spec in specs:
            if getattr(spec, "const", False) or getattr(spec, "storage_base", None) is not None:
                continue
            key = spec_to_key.get(spec)
            if key not in spec_key_to_alloc:
                raise RuntimeError(f"Unmapped dynamic TensorSpec in TensorPlan pass: key={key}, spec={spec}")
            mid, moff = spec_key_to_alloc[key]
            if mid not in (1, 2) or moff < 0 or (moff % eff_align) != 0:
                raise ValueError(f"Invalid allocation ({mid}, {moff}) for {key} (alignment={eff_align})")

            raw_sz = int(getattr(spec, "allocated_memory", 0) or 0)
            if raw_sz <= 0:
                raw_sz = math.prod(int(d) for d in spec.shape) * torch.empty(0, dtype=spec.dtype).element_size()
            alloc_sz = align_up_int(raw_sz, eff_align)
            end = moff + alloc_sz
            if end > actual_max[mid]:
                actual_max[mid] = end

            obj_id = mem_obj_counter
            mem_obj_counter += 1
            spec.mem_id = mid
            spec.mem_offset = moff
            spec.mem_obj_id = obj_id
            assigned_primary[spec] = (mid, obj_id, moff)

        # Propagate across multi-hop `storage_base` alias chains with cycle guard
        for spec in specs:
            if getattr(spec, "const", False) or getattr(spec, "storage_base", None) is None:
                continue
            seen = {spec}
            root = spec.storage_base
            while getattr(root, "storage_base", None) is not None:
                if root in seen:
                    raise RuntimeError(f"Circular storage_base chain for spec={spec}")
                seen.add(root)
                root = root.storage_base
            if root not in assigned_primary:
                raise RuntimeError(f"View alias spec={spec} points to unassigned root={root}")
            mid, obj_id, moff = assigned_primary[root]
            spec.mem_id = mid
            spec.mem_offset = moff
            spec.mem_obj_id = obj_id

        if actual_max[1] > m_dram_bytes or actual_max[2] > m_sram_bytes:
            raise RuntimeError(
                f"Buffer bound overflow: actual_max={actual_max} exceeds declared ({m_dram_bytes}, {m_sram_bytes})"
            )

        # ExecuTorch 1.6 apply_algo expects raw 1-indexed List[int] (`global_bufsizes.extend(device_bufsizes[1:])`)
        return [0, m_dram_bytes, m_sram_bytes]

    sig_params = inspect.signature(MemoryPlanningPass.__init__).parameters
    mp_kwargs: Dict[str, Any] = {}
    if "memory_planning_algo" in sig_params:
        mp_kwargs["memory_planning_algo"] = tensorplan_algo
    elif "algo_list" in sig_params:
        mp_kwargs["algo_list"] = [tensorplan_algo]
    if "alignment" in sig_params:
        mp_kwargs["alignment"] = align_bytes
    if "alloc_graph_input" in sig_params:
        mp_kwargs["alloc_graph_input"] = False
    if "alloc_graph_output" in sig_params:
        mp_kwargs["alloc_graph_output"] = True
    if "share_mutable_buffers" in sig_params:
        mp_kwargs["share_mutable_buffers"] = False

    mp_pass = MemoryPlanningPass(**mp_kwargs)
    if hasattr(mp_pass, "alignment"):
        mp_pass.alignment = align_bytes
    return mp_pass


def verify_pte_numerical_parity(baseline_pte_path: str, optimized_pte_path: str, example_inputs) -> float:
    """Execute both .pte binaries on single-threaded portable CPU and return max_abs_output_diff."""
    import torch
    from executorch.runtime import Runtime, Verification

    torch.set_num_threads(1)
    rt = Runtime.get()
    m_base = rt.load_program(Path(baseline_pte_path), verification=Verification.InternalConsistency).load_method("forward")
    m_opt = rt.load_program(Path(optimized_pte_path), verification=Verification.InternalConsistency).load_method("forward")

    out_base = m_base.execute(list(example_inputs))
    out_opt = m_opt.execute(list(example_inputs))
    if len(out_base) == 0 or len(out_base) != len(out_opt):
        raise RuntimeError(f"Output count mismatch or empty outputs: {len(out_base)} vs {len(out_opt)}")

    max_diff = 0.0
    for a, b in zip(out_base, out_opt, strict=True):
        ta = a if isinstance(a, torch.Tensor) else torch.as_tensor(a)
        tb = b if isinstance(b, torch.Tensor) else torch.as_tensor(b)
        if not (torch.isfinite(ta).all() and torch.isfinite(tb).all()):
            raise RuntimeError("Non-finite (NaN/Inf) output tensor detected in .pte execution")
        diff = float((ta - tb).abs().max().item())
        if math.isnan(diff) or math.isinf(diff):
            raise RuntimeError(f"Invalid numerical diff {diff} detected")
        if diff > max_diff:
            max_diff = diff
    return max_diff
