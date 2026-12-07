"""Pure-integer 4-band WHV scoring, Submodular Greedy attribution, and epoch state logic."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from functools import cmp_to_key
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from .ir import GraphIR, Schedule, compute_instance_id, validate_graph_ir
from .verifier import VerificationCache, verify_schedule

S_C = 100
BAND_MULT = (100, 105, 115, 130, 150)
BAND_WEIGHTS = (8, 4, 2, 1)
WEIGHT_SCALE = 10**18
U16_MAX = 65535
K_MAX_PORTFOLIO = 32
POOL_SLOTS = 12
QUICKNET_GENESIS_SEC = 1692803367
BURN_SENTINEL = "__BURN__"


@dataclass(frozen=True)
class EpochSchedule:
    """3-Phase Subtensor v423+ Epoch Boundaries (stateful SubnetEpochIndex + LastEpochBlock)."""

    epoch_idx: int
    epoch_start: int
    commit_close_block: int
    sealed_upload_close_block: int
    decrypt_start_block: int
    score_deadline_block: int
    offset: int
    phase: str  # "pre_epoch" | "commit" | "public_tlock_upload" | "tlock_wait" | "decrypt_score_crv4" | "buffer"


def compute_epoch_schedule_from_state(
    block: int,
    subnet_epoch_index: int,
    last_epoch_block: int,
    tempo: int = 360,
    pending_epoch_at: int = 0,
) -> EpochSchedule:
    """Compute Subtensor v423+ epoch phase boundaries from get_epoch_schedule_state(netuid)."""
    if isinstance(tempo, bool) or tempo < 4:
        raise ValueError(f"tempo {tempo!r} must be an integer >= 4")
    epoch_start = last_epoch_block + 1
    epoch_len = (pending_epoch_at - last_epoch_block) if pending_epoch_at > last_epoch_block else (tempo + 1)
    if epoch_len < 5:
        raise ValueError(f"epoch_len {epoch_len} must be >= 5")

    offset = block - epoch_start  # Signed offset; negative indicates pre_epoch.

    # Anchor commit/upload/decrypt cutoffs to base_len = min(tempo + 1, epoch_len) so late congestion
    # deferral (pending_epoch_at > last_epoch_block + tempo + 1) never retroactively shifts commit_close.
    base_len = min(tempo + 1, epoch_len)
    score_off = (epoch_len - 3) if epoch_len >= 6 else (epoch_len - 1)
    decrypt_off = min(335, max(2, min(score_off - 1, (base_len * 335) // 361)))
    upload_off = min(319, max(1, min(decrypt_off - 1, (base_len * 319) // 361)))
    commit_off = min(299, max(0, min(upload_off - 1, (base_len * 299) // 361)))

    if offset < 0:
        phase = "pre_epoch"
    elif offset <= commit_off:
        phase = "commit"
    elif offset <= upload_off:
        phase = "public_tlock_upload"
    elif offset < decrypt_off:
        phase = "tlock_wait"
    elif offset <= score_off:
        phase = "decrypt_score_crv4"
    else:
        phase = "buffer"

    return EpochSchedule(
        epoch_idx=subnet_epoch_index,
        epoch_start=epoch_start,
        commit_close_block=epoch_start + commit_off,
        sealed_upload_close_block=epoch_start + upload_off,
        decrypt_start_block=epoch_start + decrypt_off,
        score_deadline_block=epoch_start + score_off,
        offset=offset,
        phase=phase,
    )


def target_tlock_drand_round_from_block_ts(
    commit_close_ts_ms: int,
    safety_rounds: Optional[int] = None,
    epoch_schedule: Optional[EpochSchedule] = None,
) -> int:
    """Derive deterministic Drand Quicknet unlock round from commit_close block timestamp (ms)."""
    if isinstance(commit_close_ts_ms, bool) or commit_close_ts_ms < QUICKNET_GENESIS_SEC * 1000:
        raise ValueError(f"commit_close_ts_ms {commit_close_ts_ms!r} must be ms >= Quicknet genesis")
    if safety_rounds is None:
        if epoch_schedule is not None:
            wait_blocks = max(1, epoch_schedule.decrypt_start_block - epoch_schedule.commit_close_block)
            safety_rounds = max(4, wait_blocks * 4 - 4)
        else:
            safety_rounds = 140
    if isinstance(safety_rounds, bool) or safety_rounds < 0:
        raise ValueError("safety_rounds must be a non-negative integer")
    base_round = ((commit_close_ts_ms // 1000) - QUICKNET_GENESIS_SEC) // 3 + 1
    return base_round + safety_rounds


@dataclass(frozen=True)
class Point:
    """Admissible 2D Pareto point: (scaled_c = 100 * C_roof, m_sram)."""

    scaled_c: int
    m_sram: int


@dataclass(frozen=True)
class GraphScoringContext:
    graph: GraphIR
    instance_id: bytes
    m_base: int
    b0_cap: int
    c_base: int
    beta_dram: int
    m_lb: Tuple[int, int, int, int]
    whv_box: int
    f_ref: Tuple[Point, ...]
    whv_ref: int
    whv_rem: int
    delta_min: int

    @property
    def instance_key(self) -> str:
        return self.instance_id.hex()


def non_dominated(points: Iterable[Point], b0_cap: int, c_base: int) -> Tuple[Point, ...]:
    """Filter strictly to admissible [100,150]*C_base x [0,B_0] and return non-dominated staircase."""
    max_sc = 150 * c_base
    min_sc = 100 * c_base
    admissible = [p for p in points if 0 <= p.m_sram <= b0_cap and min_sc <= p.scaled_c <= max_sc]
    if not admissible:
        return ()
    admissible.sort(key=lambda p: (p.scaled_c, p.m_sram))
    frontier: List[Point] = []
    best_m = b0_cap + 1
    for p in admissible:
        if p.m_sram < best_m:
            if frontier and frontier[-1].scaled_c == p.scaled_c:
                frontier[-1] = p
            else:
                frontier.append(p)
            best_m = p.m_sram
    return tuple(frontier)


def compute_whv(points: Iterable[Point], b0_cap: int, c_base: int) -> int:
    """Exact integer utility-weighted 2D hypervolume over [100, 150]*C_base x [0, B_0]."""
    nd = non_dominated(points, b0_cap, c_base)
    if not nd:
        return 0
    knots = tuple(m * c_base for m in BAND_MULT)
    max_sc = knots[-1]
    total = 0
    for r, p in enumerate(nd):
        c_lo = p.scaled_c
        c_hi = nd[r + 1].scaled_c if (r + 1) < len(nd) else max_sc
        height = b0_cap - p.m_sram
        if height <= 0 or c_hi <= c_lo:
            continue
        band_sum = 0
        for j in range(4):
            ov = min(c_hi, knots[j + 1]) - max(c_lo, knots[j])
            if ov > 0:
                band_sum += BAND_WEIGHTS[j] * ov
        total += height * band_sum
    return total


def min_sram_for_op_cut(
    touch_sids: Sequence[int],
    aligned_sizes: Dict[int, int],
    io_bytes: Dict[int, int],
    spill_budget: int,
) -> int:
    """Sound lower bound on SRAM simultaneously live at an op under DRAM I/O budget."""
    if not touch_sids:
        return 0
    total_size = sum(aligned_sizes[s] for s in touch_sids)
    if spill_budget <= 0:
        return total_size
    n = len(touch_sids)
    if n <= 12:
        max_spilled_sz = 0
        for mask in range(1, 1 << n):
            io_sum = 0
            sz_sum = 0
            valid = True
            for bit in range(n):
                if (mask >> bit) & 1:
                    s = touch_sids[bit]
                    io_sum += io_bytes[s]
                    if io_sum > spill_budget:
                        valid = False
                        break
                    sz_sum += aligned_sizes[s]
            if valid and sz_sum > max_spilled_sz:
                max_spilled_sz = sz_sum
        return total_size - max_spilled_sz

    # Pre-spill zero-IO items before fractional knapsack over positive-IO items.
    spilled_ub = sum(aligned_sizes[s] for s in touch_sids if io_bytes[s] <= 0)
    positive = [s for s in touch_sids if io_bytes[s] > 0]

    def _cmp(a: int, b: int) -> int:
        lhs = aligned_sizes[a] * io_bytes[b]
        rhs = aligned_sizes[b] * io_bytes[a]
        if lhs > rhs:
            return -1
        if lhs < rhs:
            return 1
        return a - b

    ordered = sorted(positive, key=cmp_to_key(_cmp))
    rem = spill_budget
    for s in ordered:
        io_s = io_bytes[s]
        sz_s = aligned_sizes[s]
        if io_s <= rem:
            spilled_ub += sz_s
            rem -= io_s
        else:
            spilled_ub += (sz_s * rem + io_s - 1) // io_s
            break
    return max(0, total_size - spilled_ub)


def compute_band_lower_bounds(graph: GraphIR, c_base: int, beta_dram: int) -> Tuple[int, int, int, int]:
    """Tightened provable per-band SRAM lower bound combining single-tensor AND per-op cut bounds."""
    dyn = graph.dynamic_storages()
    if not dyn:
        return (0, 0, 0, 0)
    dyn_ids = {s.storage_id for s in dyn}
    aligned_sizes = {s.storage_id: graph.align_up(s.size_bytes) for s in dyn}
    io_bytes = {s.storage_id: graph.storage_io_bytes(s) for s in dyn}

    distinct_sizes = sorted(set(aligned_sizes.values()))
    s_ge = {sr: sum(io_bytes[sid] for sid in dyn_ids if aligned_sizes[sid] >= sr) for sr in distinct_sizes}

    op_touch_sets: List[List[int]] = []
    for op in graph.ops:
        touch = list(
            dict.fromkeys(
                [sid for sid in op.input_storages if sid in dyn_ids]
                + [sid for sid in op.output_storages if sid in dyn_ids]
            )
        )
        if touch:
            op_touch_sets.append(touch)

    knots = tuple(m * c_base for m in BAND_MULT)
    lbs: List[int] = []
    for j in range(4):
        b_spill = (knots[j + 1] - 100 * c_base) // (100 * beta_dram)
        single_cands = [sr for sr in distinct_sizes if s_ge[sr] > b_spill]
        lb_single = max(single_cands) if single_cands else 0
        lb_cut = max(
            (min_sram_for_op_cut(touch, aligned_sizes, io_bytes, b_spill) for touch in op_touch_sets),
            default=0,
        )
        lbs.append(max(lb_single, lb_cut))
    return (lbs[0], lbs[1], lbs[2], lbs[3])


def compute_whv_box(b0_cap: int, c_base: int, m_lb: Tuple[int, int, int, int]) -> int:
    knots = tuple(m * c_base for m in BAND_MULT)
    total = 0
    for j in range(4):
        eff_lb = min(m_lb[j], b0_cap)
        total += (b0_cap - eff_lb) * BAND_WEIGHTS[j] * (knots[j + 1] - knots[j])
    return total


def sample_b0_cap(
    graph: GraphIR, m_base: int, m_ref_band2: int, drand_pulse: bytes, slot_index: int
) -> int:
    """Uniformly sample aligned B_0(g) over [max(M_ref_band2, ceil(0.75*M_base)), M_base] grid steps."""
    if isinstance(slot_index, bool) or not (0 <= slot_index <= 0xFFFFFFFF):
        raise ValueError(f"slot_index {slot_index!r} out of u32 range")
    align = graph.hw.align_bytes
    m_base_aligned = graph.align_up(m_base)
    floor_75 = (75 * m_base_aligned + 99) // 100
    b0_min = min(m_base_aligned, graph.align_up(max(m_ref_band2, floor_75)))
    if b0_min >= m_base_aligned:
        return m_base_aligned
    n_steps = (m_base_aligned - b0_min) // align
    h = hashlib.sha256(b"TP1:b0:" + drand_pulse + slot_index.to_bytes(4, "big")).digest()
    r = int.from_bytes(h[:8], "big")
    return b0_min + (r % (n_steps + 1)) * align


def build_scoring_context(
    graph: GraphIR,
    m_base: int,
    b0_cap: int,
    ref_points: Sequence[Point],
    birth_epoch: int = 0,
    slot_index: int = 0,
) -> GraphScoringContext:
    ok_ir, ir_msg = validate_graph_ir(graph)
    if not ok_ir:
        raise ValueError(f"Invalid GraphIR {graph.graph_id}: {ir_msg}")
    c_base = graph.c_all_sram()
    beta = graph.beta_dram()
    m_lb = compute_band_lower_bounds(graph, c_base, beta)
    whv_box = compute_whv_box(b0_cap, c_base, m_lb)
    f_ref = non_dominated(ref_points, b0_cap, c_base)
    whv_ref = compute_whv(f_ref, b0_cap, c_base)
    whv_rem = whv_box - whv_ref
    if whv_rem <= 0:
        raise ValueError(f"Non-positive WHV_rem ({whv_rem}) for graph {graph.graph_id}; reject instance")
    delta_min = (whv_rem + 499) // 500
    inst_id = compute_instance_id(
        graph.sha256(), b0_cap, m_base, beta, graph.hw.align_bytes, birth_epoch, slot_index
    )
    return GraphScoringContext(
        graph=graph,
        instance_id=inst_id,
        m_base=m_base,
        b0_cap=b0_cap,
        c_base=c_base,
        beta_dram=beta,
        m_lb=m_lb,
        whv_box=whv_box,
        f_ref=f_ref,
        whv_ref=whv_ref,
        whv_rem=whv_rem,
        delta_min=delta_min,
    )


def compute_unlock_fp(r_tot: int, whv_rem: int) -> int:
    """Concave two-slope pure-integer emission unlock in [0, WEIGHT_SCALE]."""
    if r_tot <= 0 or whv_rem <= 0:
        return 0
    if 100 * r_tot <= 8 * whv_rem:
        return (85 * r_tot * WEIGHT_SCALE) // (8 * whv_rem)
    if 100 * r_tot <= 25 * whv_rem:
        base_fp = (85 * WEIGHT_SCALE) // 100
        extra_fp = (15 * (100 * r_tot - 8 * whv_rem) * WEIGHT_SCALE) // (1700 * whv_rem)
        return min(WEIGHT_SCALE, base_fp + extra_fp)
    return WEIGHT_SCALE


def hiding_commit_leaf(
    netuid: int,
    epoch: int,
    hotkey_pubkey: bytes,
    instance_id: bytes,
    leaf_nonce_16b: bytes,
    portfolio: Sequence[Schedule],
) -> bytes:
    """Hiding, domain-separated commit leaf with fixed-width field checks."""
    if len(hotkey_pubkey) != 32:
        raise ValueError(f"hotkey_pubkey must be 32 bytes, got {len(hotkey_pubkey)}")
    if len(instance_id) != 32:
        raise ValueError(f"instance_id must be 32 bytes, got {len(instance_id)}")
    if len(leaf_nonce_16b) != 16:
        raise ValueError("leaf_nonce must be exactly 16 bytes")
    h = hashlib.sha256()
    h.update(b"TP1:leaf:")
    h.update(netuid.to_bytes(2, "big"))
    h.update(epoch.to_bytes(4, "big"))
    h.update(hotkey_pubkey)
    h.update(instance_id)
    h.update(leaf_nonce_16b)
    h.update(len(portfolio).to_bytes(2, "big"))
    for sch in portfolio:
        raw = sch.canonical_bytes()
        h.update(len(raw).to_bytes(4, "big"))
        h.update(raw)
    return h.digest()


def flat_commit_root(leaves: Sequence[bytes]) -> bytes:
    """Fixed-arity ordered flat commit root over 32-byte leaves."""
    h = hashlib.sha256()
    h.update(b"TP1:root:")
    h.update(len(leaves).to_bytes(2, "big"))
    for lf in leaves:
        if len(lf) != 32:
            raise ValueError(f"every leaf must be 32 bytes, got {len(lf)}")
        h.update(lf)
    return h.digest()


def encode_commit_44b(epoch: int, root: bytes, salt: int) -> bytes:
    if len(root) != 32:
        raise ValueError(f"root must be 32 bytes, got {len(root)}")
    return b"TP01" + epoch.to_bytes(4, "big") + root + (salt & 0xFFFFFFFF).to_bytes(4, "big")


@dataclass(frozen=True)
class MinerSubmission:
    hotkey: str
    hotkey_pubkey: bytes
    commit_block: int
    schedules: Tuple[Schedule, ...]
    uid: int


def verify_and_extract_points(
    ctx: GraphScoringContext,
    sub: MinerSubmission,
    cache: Optional[VerificationCache] = None,
) -> Tuple[bool, Tuple[Point, ...], str]:
    """Strict whole-portfolio validation: any single invalid schedule invalidates the hotkey's portfolio."""
    if len(sub.schedules) > K_MAX_PORTFOLIO:
        return False, (), f"portfolio size {len(sub.schedules)} > {K_MAX_PORTFOLIO}"
    if not sub.schedules:
        return True, (), "empty"
    pts: List[Point] = []
    for idx, sch in enumerate(sub.schedules):
        if cache is not None:
            res = cache.verify(
                ctx.instance_id, ctx.graph, sch, ctx.b0_cap, ctx.m_base, ctx.c_base, ctx.beta_dram
            )
        else:
            res = verify_schedule(
                ctx.graph, sch, ctx.b0_cap, ctx.m_base, ctx.c_base, ctx.beta_dram
            )
        if not res.valid:
            return False, (), f"schedule[{idx}] invalid: {res.reason}"
        pts.append(Point(scaled_c=S_C * res.c_roof, m_sram=res.m_sram))
    return True, non_dominated(pts, ctx.b0_cap, ctx.c_base), "ok"


def attribute_epoch_submodular_greedy(
    ctx: GraphScoringContext,
    prev_frontier: Tuple[Point, ...],
    submissions: Sequence[MinerSubmission],
    drand_pulse_at_300: bytes,
    epoch_start: Optional[int] = None,
    commit_close_block: Optional[int] = None,
    cooldown_until: Optional[Dict[str, int]] = None,
    current_epoch: int = 0,
    cache: Optional[VerificationCache] = None,
) -> Tuple[Tuple[Point, ...], Dict[str, int]]:
    """Within-epoch Submodular Greedy marginal WHV attribution.

    - Rejects duplicate hotkey submissions order-independently.
    - Anchors f_cur to prev_frontier + ctx.f_ref so the baseline earns 0.
    - Iterates sorted(remaining) with (tkey, hk) tie-break (independent of PYTHONHASHSEED).
    - Rejects uid <= 0 and bool uid values.
    """
    hk_counts: Dict[str, int] = {}
    for sub in submissions:
        hk_counts[sub.hotkey] = hk_counts.get(sub.hotkey, 0) + 1

    valid_portfolios: Dict[str, Tuple[Point, ...]] = {}
    tie_keys: Dict[str, bytes] = {}
    for sub in submissions:
        if hk_counts[sub.hotkey] > 1:
            continue  # Order-independent rejection of duplicate/equivocating hotkey entries
        if isinstance(sub.uid, bool) or sub.uid <= 0 or sub.hotkey == BURN_SENTINEL:
            continue
        if cooldown_until is not None and cooldown_until.get(sub.hotkey, -1) >= current_epoch:
            continue
        if epoch_start is not None and sub.commit_block < epoch_start:
            continue
        if commit_close_block is not None and sub.commit_block > commit_close_block:
            continue
        ok, pts, _ = verify_and_extract_points(ctx, sub, cache=cache)
        if ok and pts:
            valid_portfolios[sub.hotkey] = pts
            tie_keys[sub.hotkey] = hashlib.sha256(
                b"TP1:tie:" + drand_pulse_at_300 + ctx.instance_id + sub.hotkey_pubkey
            ).digest()

    f_cur = non_dominated(tuple(prev_frontier) + ctx.f_ref, ctx.b0_cap, ctx.c_base)
    whv_cur = compute_whv(f_cur, ctx.b0_cap, ctx.c_base)
    remaining = set(valid_portfolios.keys())
    credits: Dict[str, int] = {}

    while remaining:
        best_hk: Optional[str] = None
        best_gain = -1
        best_tie: Optional[Tuple[bytes, str]] = None
        for hk in sorted(remaining):
            cand_f = non_dominated(f_cur + valid_portfolios[hk], ctx.b0_cap, ctx.c_base)
            gain = compute_whv(cand_f, ctx.b0_cap, ctx.c_base) - whv_cur
            tkey = (tie_keys[hk], hk)
            if gain > best_gain or (gain == best_gain and (best_tie is None or tkey < best_tie)):
                best_gain = gain
                best_hk = hk
                best_tie = tkey

        if best_hk is None or best_gain < ctx.delta_min:
            break

        credits[best_hk] = best_gain
        f_cur = non_dominated(f_cur + valid_portfolios[best_hk], ctx.b0_cap, ctx.c_base)
        whv_cur += best_gain
        remaining.remove(best_hk)

    return f_cur, credits


def apply_withhold_slashing(
    epoch_t: int,
    committed_hotkeys: Set[str],
    valid_revealed_hotkeys: Set[str],
    cumulative_credits: Dict[str, Dict[str, int]],
    withhold_strikes: Dict[str, int],
    cooldown_until: Dict[str, int],
    last_strike_epoch: Optional[Dict[str, int]] = None,
    strike_decay_epochs: int = 50,
) -> List[str]:
    """Apply commit-without-reveal slashing, burn transfer, cooldown, and per-strike decay."""
    offenders = [
        hk
        for hk in sorted(committed_hotkeys - valid_revealed_hotkeys)
        if hk != BURN_SENTINEL and cooldown_until.get(hk, -1) < epoch_t
    ]
    offender_set = set(offenders)

    # Decay only non-offenders and reset the clean-epoch clock after each single-strike decay.
    if last_strike_epoch is not None and strike_decay_epochs > 0:
        for hk in list(withhold_strikes.keys()):
            if hk in offender_set:
                continue
            last_ep = last_strike_epoch.get(hk)
            if last_ep is None:
                last_strike_epoch[hk] = epoch_t
                continue
            if epoch_t - last_ep >= strike_decay_epochs:
                withhold_strikes[hk] = max(0, withhold_strikes[hk] - 1)
                if withhold_strikes[hk] == 0:
                    del withhold_strikes[hk]
                    last_strike_epoch.pop(hk, None)
                else:
                    last_strike_epoch[hk] = epoch_t

    slashed: List[str] = []
    for hk in offenders:
        withhold_strikes[hk] = withhold_strikes.get(hk, 0) + 1
        if last_strike_epoch is not None:
            last_strike_epoch[hk] = epoch_t
        cooldown_until[hk] = max(
            cooldown_until.get(hk, -1),
            epoch_t + (5 if withhold_strikes[hk] >= 2 else 0),
        )
        for g_creds in cumulative_credits.values():
            if hk in g_creds and g_creds[hk] > 0:
                old = g_creds[hk]
                new = old // 2
                g_creds[hk] = new
                g_creds[BURN_SENTINEL] = g_creds.get(BURN_SENTINEL, 0) + (old - new)
        slashed.append(hk)
    return slashed


def compute_epoch_weights_u16(
    active_contexts: Sequence[GraphScoringContext],
    cumulative_credits: Dict[str, Dict[str, int]],
    hotkey_to_uid: Dict[str, int],
    cooldown_until: Optional[Dict[str, int]] = None,
    current_epoch: int = 0,
) -> Dict[int, int]:
    """Compute exact fixed-point 10**18 -> uint16 weights keyed by ctx.instance_key."""
    n_graphs = len(active_contexts)
    if n_graphs == 0:
        return {0: U16_MAX}

    w_fp_by_uid: Dict[int, int] = {}
    for ctx in active_contexts:
        g_creds = cumulative_credits.get(ctx.instance_key, {})
        r_tot = sum(v for v in g_creds.values() if v > 0)
        if r_tot <= 0 or ctx.whv_rem <= 0:
            continue
        unlock_fp = compute_unlock_fp(r_tot, ctx.whv_rem)
        if unlock_fp <= 0:
            continue
        denom = n_graphs * r_tot
        for hk, r_i in g_creds.items():
            if r_i <= 0 or hk == BURN_SENTINEL:
                continue
            if cooldown_until is not None and cooldown_until.get(hk, -1) >= current_epoch:
                continue
            uid = hotkey_to_uid.get(hk)
            if uid is None or isinstance(uid, bool) or uid <= 0:
                continue
            share_fp = (unlock_fp * r_i) // denom
            w_fp_by_uid[uid] = w_fp_by_uid.get(uid, 0) + share_fp

    weights_u16: Dict[int, int] = {}
    non_burn_sum = 0
    for uid, w_fp in sorted(w_fp_by_uid.items()):
        u16_val = (w_fp * U16_MAX) // WEIGHT_SCALE
        if u16_val > 0:
            weights_u16[uid] = u16_val
            non_burn_sum += u16_val

    burn_u16 = max(0, U16_MAX - non_burn_sum)
    if burn_u16 > 0 or not weights_u16:
        weights_u16[0] = burn_u16
    return weights_u16


@dataclass(frozen=True)
class SlotDescriptor:
    """Self-contained active slot metadata allowing archive-free graph reconstruction on validator restart."""

    slot_index: int
    birth_epoch: int
    drand_round: int
    b0_cap: int
    m_base: int
    graph_sha256_hex: str
    instance_key: str


@dataclass(frozen=True)
class EpochCheckpoint:
    """Deterministic validator epoch state snapshot with strike-decay tracking."""

    netuid: int
    epoch_idx: int
    prev_state_root_hex: str
    anchor_block_hash_hex: str
    active_slots: Tuple[SlotDescriptor, ...]
    revealed_hotkeys_by_epoch: Dict[int, Tuple[str, ...]]
    frontiers: Dict[str, Tuple[Tuple[int, int], ...]]
    cumulative_credits: Dict[str, Dict[str, int]]
    withhold_strikes: Dict[str, int]
    cooldown_until: Dict[str, int]
    last_strike_epoch: Dict[str, int] = field(default_factory=dict)

    def pruned(self, active_window: int = 6) -> "EpochCheckpoint":
        min_ep = self.epoch_idx - active_window + 1
        active_keys = {s.instance_key for s in self.active_slots}
        active_strikes = {hk: v for hk, v in self.withhold_strikes.items() if v > 0}
        return EpochCheckpoint(
            netuid=self.netuid,
            epoch_idx=self.epoch_idx,
            prev_state_root_hex=self.prev_state_root_hex,
            anchor_block_hash_hex=self.anchor_block_hash_hex,
            active_slots=tuple(sorted(self.active_slots, key=lambda s: (s.slot_index, s.birth_epoch, s.instance_key))),
            revealed_hotkeys_by_epoch={
                ep: tuple(sorted(set(hks))) for ep, hks in self.revealed_hotkeys_by_epoch.items() if ep >= min_ep
            },
            frontiers={k: v for k, v in self.frontiers.items() if k in active_keys},
            cumulative_credits={k: v for k, v in self.cumulative_credits.items() if k in active_keys},
            withhold_strikes=active_strikes,
            cooldown_until={hk: ep for hk, ep in self.cooldown_until.items() if ep >= self.epoch_idx},
            last_strike_epoch={hk: ep for hk, ep in self.last_strike_epoch.items() if hk in active_strikes},
        )

    def canonical_bytes(self) -> bytes:
        ordered_slots = sorted(self.active_slots, key=lambda s: (s.slot_index, s.birth_epoch, s.instance_key))
        payload = {
            "netuid": self.netuid,
            "epoch_idx": self.epoch_idx,
            "prev_state_root_hex": self.prev_state_root_hex,
            "anchor_block_hash_hex": self.anchor_block_hash_hex,
            "active_slots": [
                {
                    "slot_index": s.slot_index,
                    "birth_epoch": s.birth_epoch,
                    "drand_round": s.drand_round,
                    "b0_cap": s.b0_cap,
                    "m_base": s.m_base,
                    "graph_sha256_hex": s.graph_sha256_hex,
                    "instance_key": s.instance_key,
                }
                for s in ordered_slots
            ],
            "revealed_hotkeys_by_epoch": {
                str(ep): list(sorted(set(hks))) for ep, hks in sorted(self.revealed_hotkeys_by_epoch.items())
            },
            "frontiers": {
                ikey: [[c, m] for c, m in pts] for ikey, pts in sorted(self.frontiers.items())
            },
            "cumulative_credits": {
                ikey: {hk: val for hk, val in sorted(cm.items())}
                for ikey, cm in sorted(self.cumulative_credits.items())
            },
            "withhold_strikes": {hk: val for hk, val in sorted(self.withhold_strikes.items())},
            "cooldown_until": {hk: val for hk, val in sorted(self.cooldown_until.items())},
            "last_strike_epoch": {hk: val for hk, val in sorted(self.last_strike_epoch.items())},
        }
        return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")

    def state_root(self) -> bytes:
        return hashlib.sha256(b"TP1:ckpt:" + self.canonical_bytes()).digest()

    def accepts_historical_reveal(self, epoch: int, hotkey: str) -> bool:
        if epoch > self.epoch_idx:
            return True
        return hotkey in self.revealed_hotkeys_by_epoch.get(epoch, ())
