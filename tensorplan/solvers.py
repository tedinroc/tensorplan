"""Single-pool greedy baseline, peak-targeted 2-pool reference F_ref, and ALNS joint solver."""

from __future__ import annotations

import random
from typing import Dict, List, Sequence, Tuple

from .ir import GraphIR, MEM_ID_DRAM, MEM_ID_SRAM, Schedule
from .scoring import BAND_MULT, K_MAX_PORTFOLIO, Point
from .verifier import compute_lifetimes, dram_cap_bytes


def pack_2d_best_fit(
    graph: GraphIR,
    lifetimes: Dict[int, Tuple[int, int]],
    sids: Sequence[int],
    order_mode: str = "size_desc",
    rng: random.Random | None = None,
) -> Tuple[Dict[int, int], int]:
    """Exact closed-closed [birth, death] 2D Best-Fit offset packer (ExecuTorch verify_storage_reuse safe)."""
    if not sids:
        return {}, 0
    smap = graph.storage_map()
    items = []
    offsets: Dict[int, int] = {}
    for sid in dict.fromkeys(sids):
        b, d = lifetimes[sid]
        sz = graph.align_up(smap[sid].size_bytes)
        if sz == 0:
            offsets[sid] = 0
            continue
        items.append((sid, b, d, sz))
    if not items:
        return offsets, 0

    if order_mode == "size_desc":
        items.sort(key=lambda x: (-x[3], -(x[2] - x[1]), x[1], x[0]))
    elif order_mode == "area_desc":
        items.sort(key=lambda x: (-x[3] * (x[2] - x[1] + 1), -x[3], x[0]))
    elif order_mode == "life_desc":
        items.sort(key=lambda x: (-(x[2] - x[1]), -x[3], x[0]))
    elif order_mode == "birth_asc":
        items.sort(key=lambda x: (x[1], -x[3], x[0]))
    elif order_mode == "jitter_size" and rng is not None:
        items.sort(key=lambda x: (-int(x[3] * rng.uniform(0.82, 1.18)), -(x[2] - x[1]), x[0]))

    placed: List[Tuple[int, int, int, int]] = []
    peak = 0

    for sid, b, d, sz in items:
        occ = [(poff, pend) for pb, pd, poff, pend in placed if pb <= d and b <= pd]
        if not occ:
            best_off = 0
        else:
            occ.sort()
            merged: List[Tuple[int, int]] = []
            for o_s, o_e in occ:
                if merged and o_s <= merged[-1][1]:
                    if o_e > merged[-1][1]:
                        merged[-1] = (merged[-1][0], o_e)
                else:
                    merged.append((o_s, o_e))

            best_off = merged[-1][1]
            best_waste = None
            prev_end = 0
            for o_s, o_e in merged:
                gap = o_s - prev_end
                if gap >= sz:
                    waste = gap - sz
                    if best_waste is None or waste < best_waste:
                        best_waste = waste
                        best_off = prev_end
                prev_end = o_e

        end = best_off + sz
        offsets[sid] = best_off
        placed.append((b, d, best_off, end))
        if end > peak:
            peak = end

    return offsets, peak


def _build_schedule_from_order_and_pools(
    graph: GraphIR,
    op_order: Tuple[int, ...],
    dram_set: set[int],
    pack_mode: str = "size_desc",
    rng: random.Random | None = None,
) -> Tuple[Schedule, int, int, int]:
    lifetimes, msg = compute_lifetimes(graph, op_order)
    assert lifetimes is not None, f"Invalid order: {msg}"
    dyn = graph.dynamic_storages()
    sram_sids = [s.storage_id for s in dyn if s.storage_id not in dram_set]
    dram_sids = [s.storage_id for s in dyn if s.storage_id in dram_set]

    sram_offs, m_sram = pack_2d_best_fit(graph, lifetimes, sram_sids, order_mode=pack_mode, rng=rng)
    dram_offs, m_dram = pack_2d_best_fit(graph, lifetimes, dram_sids, order_mode="size_desc")

    mem_ids = {s.storage_id: (MEM_ID_DRAM if s.storage_id in dram_set else MEM_ID_SRAM) for s in dyn}
    mem_offs = {}
    mem_offs.update(sram_offs)
    mem_offs.update(dram_offs)

    c_base = graph.c_all_sram()
    beta = graph.beta_dram()
    dram_io = sum(graph.storage_io_bytes(s) for s in dyn if s.storage_id in dram_set)
    c_roof = c_base + beta * dram_io
    return Schedule(op_order=op_order, mem_ids=mem_ids, mem_offsets=mem_offs), m_sram, m_dram, c_roof


def solve_single_pool_greedy(graph: GraphIR) -> Tuple[Schedule, int, int]:
    """Meta ExecuTorch default single-pool `greedy` baseline on natural PyTorch `default_order`."""
    sch, m_sram, _m_dram, c_roof = _build_schedule_from_order_and_pools(
        graph, graph.default_order, set(), pack_mode="size_desc"
    )
    return sch, m_sram, c_roof


def _greedy_spill_for_budget(
    graph: GraphIR,
    op_order: Tuple[int, ...],
    io_budget: int,
    m_base: int,
    priority_mode: str = "peak_targeted",
    pack_mode: str = "size_desc",
    rng: random.Random | None = None,
) -> Tuple[Schedule, int, int, int, set[int]]:
    """Deterministic peak-targeted 2-pool spill within an exact DRAM I/O byte budget."""
    lifetimes, _ = compute_lifetimes(graph, op_order)
    assert lifetimes is not None
    dyn = graph.dynamic_storages()

    n_ops = len(op_order)
    if not dyn or n_ops == 0:
        sch, m_sram, m_dram, c_roof = _build_schedule_from_order_and_pools(
            graph, op_order, set(), pack_mode=pack_mode, rng=rng
        )
        return sch, m_sram, m_dram, c_roof, set()
    step_live = [0] * n_ops
    for s in dyn:
        b, d = lifetimes[s.storage_id]
        sz = graph.align_up(s.size_bytes)
        for t in range(b, d + 1):
            step_live[t] += sz

    dram_set: set[int] = set()
    used_io = 0

    if priority_mode == "peak_size_first":
        # Deterministic reference heuristic: spill highest-size/io tensor crossing the current peak.
        while True:
            peak_step = max(range(n_ops), key=lambda t: step_live[t])
            crossing = [
                s
                for s in dyn
                if s.storage_id not in dram_set
                and lifetimes[s.storage_id][0] <= peak_step <= lifetimes[s.storage_id][1]
                and used_io + graph.storage_io_bytes(s) <= io_budget
            ]
            if not crossing:
                break
            best_s = max(
                crossing,
                key=lambda s: (graph.align_up(s.size_bytes), -graph.storage_io_bytes(s), -s.storage_id),
            )
            dram_set.add(best_s.storage_id)
            used_io += graph.storage_io_bytes(best_s)
            b, d = lifetimes[best_s.storage_id]
            sz = graph.align_up(best_s.size_bytes)
            for t in range(b, d + 1):
                step_live[t] -= sz
    else:
        while True:
            peak_step = max(range(n_ops), key=lambda t: step_live[t])
            crossing = [
                s
                for s in dyn
                if s.storage_id not in dram_set
                and lifetimes[s.storage_id][0] <= peak_step <= lifetimes[s.storage_id][1]
                and used_io + graph.storage_io_bytes(s) <= io_budget
            ]
            if not crossing:
                break
            best_s = max(
                crossing,
                key=lambda s: (
                    graph.align_up(s.size_bytes)
                    * (1.0 + 0.04 * (lifetimes[s.storage_id][1] - lifetimes[s.storage_id][0]))
                    / max(1, graph.storage_io_bytes(s)),
                    -s.storage_id,
                ),
            )
            dram_set.add(best_s.storage_id)
            used_io += graph.storage_io_bytes(best_s)
            b, d = lifetimes[best_s.storage_id]
            sz = graph.align_up(best_s.size_bytes)
            for t in range(b, d + 1):
                step_live[t] -= sz

    sch, m_sram, m_dram, c_roof = _build_schedule_from_order_and_pools(
        graph, op_order, dram_set, pack_mode=pack_mode, rng=rng
    )
    dcap = dram_cap_bytes(graph, m_base)
    if m_dram > dcap:
        dram_set = set()
        sch, m_sram, m_dram, c_roof = _build_schedule_from_order_and_pools(
            graph, op_order, dram_set, pack_mode=pack_mode, rng=rng
        )
    return sch, m_sram, m_dram, c_roof, dram_set


def solve_reference_two_pool_greedy(
    graph: GraphIR, m_base: int
) -> Tuple[List[Schedule], List[Point]]:
    """Deterministic peak-targeted 2-pool greedy reference frontier F_ref(g) on default_order."""
    c_base = graph.c_all_sram()
    beta = graph.beta_dram()
    knots = [m * c_base for m in BAND_MULT]
    schedules: List[Schedule] = []
    points: List[Point] = []

    budgets = [0] + [(knots[j + 1] - 100 * c_base) // (100 * beta) for j in range(4)]
    for b_io in budgets:
        sch, m_sram, _m_dram, c_roof, _ = _greedy_spill_for_budget(
            graph, graph.default_order, b_io, m_base, priority_mode="peak_size_first", pack_mode="size_desc"
        )
        schedules.append(sch)
        points.append(Point(scaled_c=100 * c_roof, m_sram=m_sram))
    return schedules, points


def topological_branch_reorder(graph: GraphIR, mode: str = "dfs_heavy_first", seed: int = 0) -> Tuple[int, ...]:
    """Multi-strategy topological DAG scheduler (LIFO-DFS heavy/light/min-delta + stage-major BFS)."""
    op_map = graph.op_map()
    smap = graph.storage_map()
    children: Dict[int, List[int]] = {o.op_id: [] for o in graph.ops}
    in_deg: Dict[int, int] = {o.op_id: len(o.deps) for o in graph.ops}
    for o in graph.ops:
        for d in o.deps:
            children[d].append(o.op_id)

    rem_consumers: Dict[int, int] = {s.storage_id: len(s.consumer_ops) for s in graph.dynamic_storages()}
    out_bytes_of_op: Dict[int, int] = {
        o.op_id: sum(graph.align_up(smap[sid].size_bytes) for sid in o.output_storages if sid in smap)
        for o in graph.ops
    }

    # Kahn topological sort so depth and chain_peak work even if graph.ops is unsorted.
    kahn_deg = dict(in_deg)
    kahn_q = [oid for oid, deg in kahn_deg.items() if deg == 0]
    topo: List[int] = []
    while kahn_q:
        u = kahn_q.pop(0)
        topo.append(u)
        for ch in children[u]:
            kahn_deg[ch] -= 1
            if kahn_deg[ch] == 0:
                kahn_q.append(ch)
    if len(topo) != len(graph.ops):
        raise ValueError("GraphIR contains a dependency cycle")

    depth: Dict[int, int] = {}
    for oid in topo:
        deps = op_map[oid].deps
        depth[oid] = 0 if not deps else 1 + max(depth[d] for d in deps)

    chain_peak: Dict[int, int] = {}
    for oid in reversed(topo):
        ch = children[oid]
        if len(ch) == 1 and len(op_map[ch[0]].deps) == 1:
            chain_peak[oid] = max(out_bytes_of_op[oid], chain_peak[ch[0]])
        else:
            chain_peak[oid] = out_bytes_of_op[oid]

    rng = random.Random(seed)
    rand_tie = {o.op_id: rng.random() for o in graph.ops}
    ready = [oid for oid, deg in in_deg.items() if deg == 0]
    order: List[int] = []
    step_added: Dict[int, int] = {oid: 0 for oid in ready}

    while ready:
        def priority(oid: int):
            op = op_map[oid]
            freed = 0
            for sid in op.input_storages:
                if sid in rem_consumers and rem_consumers[sid] == 1 and not smap[sid].is_graph_output:
                    freed += graph.align_up(smap[sid].size_bytes)
            delta_live = out_bytes_of_op[oid] - freed
            is_join = 0 if len(op.deps) >= 2 else 1

            if mode == "dfs_heavy_first":
                return (is_join, -step_added[oid], -chain_peak[oid], delta_live, oid)
            elif mode == "dfs_light_first":
                # Schedule light branches first so parent tensors free before heavy branches peak.
                return (is_join, -step_added[oid], chain_peak[oid], delta_live, oid)
            elif mode == "dfs_min_delta":
                return (is_join, -step_added[oid], delta_live, oid)
            elif mode == "stage_bfs_fifo":
                # Stage-major across independent sub-backbones (effective for multi-camera FPNs).
                # Finish inner unary expansion chain (depth // 4) before moving to next stage across cameras
                return (depth[oid] // 4, -step_added[oid], delta_live, oid)
            elif mode == "randomized_dfs":
                return (is_join, -step_added[oid], rand_tie[oid], oid)
            else:
                return (delta_live, -step_added[oid], oid)

        ready.sort(key=priority)
        chosen = ready.pop(0)
        order.append(chosen)

        for sid in op_map[chosen].input_storages:
            if sid in rem_consumers:
                rem_consumers[sid] -= 1

        cur_step = len(order)
        for ch in children[chosen]:
            in_deg[ch] -= 1
            if in_deg[ch] == 0:
                step_added[ch] = cur_step
                ready.append(ch)

    if len(order) != len(graph.ops):
        raise ValueError("GraphIR contains a dependency cycle")
    return tuple(order)


def _alns_refine_spills(
    graph: GraphIR,
    op_order: Tuple[int, ...],
    init_dram: set[int],
    io_budget: int,
    m_base: int,
    rng: random.Random,
    iters: int = 24,
) -> Tuple[Schedule, int, int, int]:
    """Fast ALNS destroy/repair neighborhood search directly on true 2D Best-Fit SRAM peak."""
    lifetimes, _ = compute_lifetimes(graph, op_order)
    assert lifetimes is not None
    dyn = graph.dynamic_storages()
    smap = graph.storage_map()

    best_dram = set(init_dram)
    best_sch, best_m, best_mdram, best_c = _build_schedule_from_order_and_pools(
        graph, op_order, best_dram, pack_mode="size_desc"
    )
    if io_budget <= 0 or not dyn or not op_order:
        return best_sch, best_m, best_mdram, best_c

    cur_dram = set(best_dram)
    cur_io = sum(graph.storage_io_bytes(smap[sid]) for sid in cur_dram)
    dcap = dram_cap_bytes(graph, m_base)

    for _ in range(iters):
        cand_dram = set(cur_dram)
        cand_io = cur_io
        if cand_dram:
            k_drop = min(len(cand_dram), rng.randint(1, 2))
            for sid in rng.sample(list(cand_dram), k_drop):
                cand_dram.remove(sid)
                cand_io -= graph.storage_io_bytes(smap[sid])

        n_ops = len(op_order)
        step_live = [0] * n_ops
        for s in dyn:
            if s.storage_id not in cand_dram:
                b, d = lifetimes[s.storage_id]
                sz = graph.align_up(s.size_bytes)
                for t in range(b, d + 1):
                    step_live[t] += sz
        peak_step = max(range(n_ops), key=lambda t: step_live[t])
        crossing = [
            s
            for s in dyn
            if s.storage_id not in cand_dram
            and lifetimes[s.storage_id][0] <= peak_step <= lifetimes[s.storage_id][1]
            and cand_io + graph.storage_io_bytes(s) <= io_budget
        ]
        while crossing:
            crossing.sort(
                key=lambda s: (
                    -graph.align_up(s.size_bytes) * rng.uniform(0.6, 1.4) / max(1, graph.storage_io_bytes(s))
                )
            )
            pick = crossing[0]
            cand_dram.add(pick.storage_id)
            cand_io += graph.storage_io_bytes(pick)
            b, d = lifetimes[pick.storage_id]
            sz = graph.align_up(pick.size_bytes)
            for t in range(b, d + 1):
                step_live[t] -= sz
            peak_step = max(range(n_ops), key=lambda t: step_live[t])
            crossing = [
                s
                for s in dyn
                if s.storage_id not in cand_dram
                and lifetimes[s.storage_id][0] <= peak_step <= lifetimes[s.storage_id][1]
                and cand_io + graph.storage_io_bytes(s) <= io_budget
            ]

        pmode = rng.choice(("size_desc", "area_desc", "life_desc", "jitter_size"))
        sch, m_sram, m_dram, c_roof = _build_schedule_from_order_and_pools(
            graph, op_order, cand_dram, pack_mode=pmode, rng=rng
        )
        if m_dram <= dcap and (best_mdram > dcap or m_sram < best_m or (m_sram == best_m and c_roof < best_c)):
            best_m, best_mdram, best_c, best_sch = m_sram, m_dram, c_roof, sch
            cur_dram, cur_io = cand_dram, cand_io

    return best_sch, best_m, best_mdram, best_c


def solve_alns_joint_miner(
    graph: GraphIR, m_base: int, b0_cap: int, seed: int = 42, n_orders: int = 10
) -> Tuple[Schedule, ...]:
    """Multi-start ALNS joint optimizer (topological reorder x 2-pool spill x 2D packing)."""
    c_base = graph.c_all_sram()
    beta = graph.beta_dram()
    knots = [m * c_base for m in BAND_MULT]
    rng = random.Random(seed)

    orders: List[Tuple[int, ...]] = [
        topological_branch_reorder(graph, "dfs_heavy_first", seed),
        topological_branch_reorder(graph, "dfs_light_first", seed),
        topological_branch_reorder(graph, "dfs_min_delta", seed),
        topological_branch_reorder(graph, "stage_bfs_fifo", seed),
        graph.default_order,
    ]
    for k in range(n_orders):
        orders.append(topological_branch_reorder(graph, "randomized_dfs", seed + 100 + k))

    uniq_orders = list(dict.fromkeys(orders))

    scored_orders: List[Tuple[int, Tuple[int, ...]]] = []
    for op_order in uniq_orders:
        _sch, m0, _md, _c0 = _build_schedule_from_order_and_pools(graph, op_order, set(), "size_desc")
        scored_orders.append((m0, op_order))
    scored_orders.sort(key=lambda x: x[0])
    top_orders = [op_ord for _, op_ord in scored_orders[:6]]

    b1 = (knots[1] - 100 * c_base) // (100 * beta)
    b2 = (knots[2] - 100 * c_base) // (100 * beta)
    b3 = (knots[3] - 100 * c_base) // (100 * beta)
    b4 = (knots[4] - 100 * c_base) // (100 * beta)
    band_ios = sorted({0, b1 // 2, b1, (b1 + b2) // 2, b2, (b2 + b3) // 2, b3, b4})

    dcap = dram_cap_bytes(graph, m_base)
    best_by_c: Dict[int, Tuple[int, Schedule]] = {}
    for ord_idx, op_order in enumerate(top_orders):
        for b_io in band_ios:
            sch, m_sram, m_dram, c_roof, init_dram = _greedy_spill_for_budget(
                graph, op_order, b_io, m_base, priority_mode="peak_targeted", pack_mode="size_desc"
            )
            if m_sram <= b0_cap and m_dram <= dcap and 100 * c_roof <= 150 * c_base:
                prev = best_by_c.get(c_roof)
                if prev is None or m_sram < prev[0]:
                    best_by_c[c_roof] = (m_sram, sch)

            if ord_idx < 3 and b_io > 0:
                rsch, rm, rmd, rc = _alns_refine_spills(
                    graph, op_order, init_dram, b_io, m_base, rng, iters=24
                )
                if rm <= b0_cap and rmd <= dcap and 100 * rc <= 150 * c_base:
                    prev = best_by_c.get(rc)
                    if prev is None or rm < prev[0]:
                        best_by_c[rc] = (rm, rsch)

    nd_scheds: List[Tuple[int, int, Schedule]] = []
    best_m = b0_cap + 1
    for c_roof in sorted(best_by_c.keys()):
        m_sram, sch = best_by_c[c_roof]
        if m_sram < best_m:
            nd_scheds.append((c_roof, m_sram, sch))
            best_m = m_sram

    if len(nd_scheds) > K_MAX_PORTFOLIO:
        idxs = [round(i * (len(nd_scheds) - 1) / (K_MAX_PORTFOLIO - 1)) for i in range(K_MAX_PORTFOLIO)]
        nd_scheds = [nd_scheds[i] for i in sorted(set(idxs))]

    return tuple(item[2] for item in nd_scheds)
