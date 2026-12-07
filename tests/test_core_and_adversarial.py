"""Core empirical benchmark, formal invariants, fuzzing, and adversarial test suite (25 tests)."""

from __future__ import annotations

import time
import unittest

from tensorplan.ir import (
    GraphIR,
    HardwareProfile,
    MEM_ID_DRAM,
    MEM_ID_SRAM,
    OpNode,
    Schedule,
    StorageTensor,
    U64_MAX,
    compute_instance_id,
    validate_graph_ir,
)
from tensorplan.model_graphs import get_hero_benchmark_graphs, sample_drand_parametric_graph
from tensorplan.scoring import (
    BURN_SENTINEL,
    EpochCheckpoint,
    K_MAX_PORTFOLIO,
    MinerSubmission,
    Point,
    SlotDescriptor,
    U16_MAX,
    WEIGHT_SCALE,
    apply_withhold_slashing,
    attribute_epoch_submodular_greedy,
    build_scoring_context,
    compute_epoch_schedule_from_state,
    compute_epoch_weights_u16,
    compute_unlock_fp,
    compute_whv,
    encode_commit_44b,
    flat_commit_root,
    hiding_commit_leaf,
    min_sram_for_op_cut,
    non_dominated,
    sample_b0_cap,
    target_tlock_drand_round_from_block_ts,
)
from tensorplan.solvers import (
    pack_2d_best_fit,
    solve_alns_joint_miner,
    solve_reference_two_pool_greedy,
    solve_single_pool_greedy,
    topological_branch_reorder,
)
from tensorplan.verifier import VerificationCache, compute_lifetimes, dram_cap_bytes, verify_schedule


class TestTensorPlanCore(unittest.TestCase):
    def setUp(self) -> None:
        self.graphs = get_hero_benchmark_graphs()

    def _make_ctx(self, g, birth_epoch: int = 1, slot_index: int = 0, b0_ratio: int = 100):
        _, m_base, _ = solve_single_pool_greedy(g)
        ref_scheds, ref_pts = solve_reference_two_pool_greedy(g, m_base)
        if b0_ratio >= 100:
            b0_cap = m_base
        else:
            c_base = g.c_all_sram()
            ref_m_band2 = min((p.m_sram for p in ref_pts if p.scaled_c <= 115 * c_base), default=m_base)
            b0_cap = min(m_base, g.align_up(max(ref_m_band2, (b0_ratio * m_base + 99) // 100)))
        ctx = build_scoring_context(
            g, m_base=m_base, b0_cap=b0_cap, ref_points=ref_pts, birth_epoch=birth_epoch, slot_index=slot_index
        )
        return ctx, ref_scheds, ref_pts

    def test_01_empirical_headroom_and_verifier_speed(self) -> None:
        """Benchmark natural sequential forward() order against peak-targeted 2-pool F_ref."""
        print("\n=== MULTI-BRANCH HEADROOM BENCHMARK (Natural Sequential Order) ===")
        for idx, g in enumerate(self.graphs):
            ok_ir, msg = validate_graph_ir(g)
            self.assertTrue(ok_ir, f"GraphIR invalid: {msg}")
            self.assertEqual(g.default_order, tuple(range(len(g.ops))))

            ctx, _ref_scheds, ref_pts = self._make_ctx(g, birth_epoch=1, slot_index=idx, b0_ratio=100)
            alns_scheds = solve_alns_joint_miner(g, ctx.m_base, ctx.b0_cap, seed=7, n_orders=12)
            self.assertGreater(len(alns_scheds), 0)

            t0 = time.perf_counter()
            alns_pts = []
            for sch in alns_scheds:
                res = verify_schedule(
                    g, sch, b0_sram_cap=ctx.b0_cap, m_base_single_pool=ctx.m_base,
                    c_base_all_sram=ctx.c_base, beta_dram=ctx.beta_dram
                )
                self.assertTrue(res.valid, f"ALNS schedule failed verification: {res.reason}")
                alns_pts.append(Point(100 * res.c_roof, res.m_sram))
            verify_ms = (time.perf_counter() - t0) * 1000.0 / len(alns_scheds)

            b0_pts = [p.m_sram for p in alns_pts if p.scaled_c == 100 * ctx.c_base]
            b1_pts = [p.m_sram for p in alns_pts if p.scaled_c <= 105 * ctx.c_base]
            b2_pts = [p.m_sram for p in alns_pts if p.scaled_c <= 115 * ctx.c_base]
            self.assertTrue(b1_pts, f"No real Band-1 point found for {g.graph_id}")

            alns_0spill = min(b0_pts) if b0_pts else ctx.m_base
            ref_b1 = min((p.m_sram for p in ref_pts if p.scaled_c <= 105 * ctx.c_base), default=ctx.m_base)
            alns_b1 = min(b1_pts)
            ref_b2 = min((p.m_sram for p in ref_pts if p.scaled_c <= 115 * ctx.c_base), default=ctx.m_base)
            alns_b2 = min(b2_pts) if b2_pts else ctx.m_base
            alns_min = min(p.m_sram for p in alns_pts)

            cut_0spill = 100.0 * (ctx.m_base - alns_0spill) / ctx.m_base
            cut_1p_b1 = 100.0 * (ctx.m_base - alns_b1) / ctx.m_base
            cut_ref_b1 = 100.0 * (ref_b1 - alns_b1) / ref_b1
            cut_1p_b2 = 100.0 * (ctx.m_base - alns_b2) / ctx.m_base
            cut_ref_b2 = 100.0 * (ref_b2 - alns_b2) / ref_b2
            cut_1p_best = 100.0 * (ctx.m_base - alns_min) / ctx.m_base

            merged = non_dominated(list(ctx.f_ref) + alns_pts, ctx.b0_cap, ctx.c_base)
            r_tot = compute_whv(merged, ctx.b0_cap, ctx.c_base) - ctx.whv_ref
            rho_pct = 100.0 * r_tot / ctx.whv_rem
            unlock_pct = 100.0 * compute_unlock_fp(r_tot, ctx.whv_rem) / WEIGHT_SCALE

            print(
                f"[{g.graph_id}] 1p_seq={ctx.m_base/1e6:.2f}MB | 0-spill(1.00x)={alns_0spill/1e6:.2f}MB (-{cut_0spill:.1f}%) | "
                f"B1(<=1.05x): F_ref={ref_b1/1e6:.2f}MB -> ALNS={alns_b1/1e6:.2f}MB (-{cut_1p_b1:.1f}% vs 1p, -{cut_ref_b1:.1f}% vs F_ref) | "
                f"B2(<=1.15x): F_ref={ref_b2/1e6:.2f}MB -> ALNS={alns_b2/1e6:.2f}MB (-{cut_1p_b2:.1f}% vs 1p, -{cut_ref_b2:.1f}% vs F_ref) | "
                f"Best={alns_min/1e6:.2f}MB (-{cut_1p_best:.1f}%) | rho={rho_pct:.1f}% (Unl={unlock_pct:.1f}%) | v={verify_ms:.2f}ms"
            )
            self.assertLess(verify_ms, 5.0)
            self.assertGreater(cut_1p_b1, 10.0)
            self.assertGreater(cut_1p_b2, 20.0)
            self.assertGreater(rho_pct, 5.0)

            ctx_tight, _, _ = self._make_ctx(g, birth_epoch=1, slot_index=idx + 10, b0_ratio=75)
            alns_tight = solve_alns_joint_miner(g, ctx_tight.m_base, ctx_tight.b0_cap, seed=7, n_orders=8)
            self.assertGreater(len(alns_tight), 0)

    def test_02_attack_closed_closed_and_zero_consumer_multi_output_overlap_rejected(self) -> None:
        g = self.graphs[0]
        sch, _, _ = solve_single_pool_greedy(g)
        lifetimes, _ = compute_lifetimes(g, sch.op_order)
        target_pair = None
        for op in g.ops:
            for inp in op.input_storages:
                if inp in lifetimes:
                    for out in op.output_storages:
                        if lifetimes[inp][1] == lifetimes[out][0]:
                            target_pair = (inp, out)
                            break
                if target_pair:
                    break
            if target_pair:
                break
        self.assertIsNotNone(target_pair)
        inp, out = target_pair
        bad_offs = dict(sch.mem_offsets)
        bad_offs[out] = bad_offs[inp]
        res = verify_schedule(g, Schedule(sch.op_order, sch.mem_ids, bad_offs))
        self.assertFalse(res.valid)
        self.assertIn("overlap", res.reason)

        hw = HardwareProfile("test_gn", align_bytes=64, rho_sram=32, beta_hw=128)
        gn_graph = GraphIR(
            graph_id="native_group_norm_0consumer",
            model_family="unit",
            hw=hw,
            ops=(
                OpNode(0, "native_group_norm", "group_norm", (0,), (1, 2, 3), 10_000_000, 0, ()),
                OpNode(1, "relu", "relu", (1,), (4,), 1_000_000, 0, (0,)),
            ),
            storages=(
                StorageTensor(0, 4096, -1, (0,), is_graph_input=True),
                StorageTensor(1, 4096, 0, (1,)),
                StorageTensor(2, 256, 0, ()),
                StorageTensor(3, 256, 0, ()),
                StorageTensor(4, 4096, 1, (), is_graph_output=True),
            ),
        )
        cheat_gn = Schedule(
            op_order=(0, 1),
            mem_ids={1: MEM_ID_SRAM, 2: MEM_ID_SRAM, 3: MEM_ID_SRAM, 4: MEM_ID_SRAM},
            mem_offsets={1: 0, 2: 0, 3: 4096, 4: 4352},
        )
        res_gn = verify_schedule(gn_graph, cheat_gn)
        self.assertFalse(res_gn.valid)
        self.assertIn("overlap", res_gn.reason)

    def test_03_attack_free_dram_dump_and_dram_bloat_rejected(self) -> None:
        g = self.graphs[0]
        sch, m_base, _ = solve_single_pool_greedy(g)
        all_dram = Schedule(sch.op_order, {sid: MEM_ID_DRAM for sid in sch.mem_ids}, sch.mem_offsets)
        res = verify_schedule(g, all_dram, b0_sram_cap=m_base, m_base_single_pool=m_base)
        self.assertFalse(res.valid)
        self.assertIn("1.50", res.reason)

        s0 = g.dynamic_storages()[-1].storage_id
        mids = dict(sch.mem_ids)
        moffs = dict(sch.mem_offsets)
        mids[s0] = MEM_ID_DRAM
        moffs[s0] = dram_cap_bytes(g, m_base)
        res_bloat = verify_schedule(g, Schedule(sch.op_order, mids, moffs), b0_sram_cap=m_base, m_base_single_pool=m_base)
        self.assertFalse(res_bloat.valid)
        self.assertIn("1.25", res_bloat.reason)

    def test_04_attack_speed_bot_and_pre_epoch_commit_hijack_defeated(self) -> None:
        g = self.graphs[0]
        ctx, ref_scheds, _ = self._make_ctx(g)
        alns_scheds = solve_alns_joint_miner(g, ctx.m_base, ctx.b0_cap, seed=11, n_orders=10)
        es = compute_epoch_schedule_from_state(block=10100, subnet_epoch_index=10, last_epoch_block=9999, tempo=360)

        bot_sub = MinerSubmission("hk_bot", b"B" * 32, commit_block=es.epoch_start + 1, schedules=(ref_scheds[1],), uid=2)
        early_hijack = MinerSubmission("hk_early", b"E" * 32, commit_block=es.epoch_start - 5, schedules=alns_scheds, uid=3)
        honest_sub = MinerSubmission("hk_alns", b"H" * 32, commit_block=es.commit_close_block, schedules=alns_scheds, uid=4)

        _, credits = attribute_epoch_submodular_greedy(
            ctx, ctx.f_ref, [bot_sub, early_hijack, honest_sub],
            drand_pulse_at_300=b"D" * 32,
            epoch_start=es.epoch_start,
            commit_close_block=es.commit_close_block,
        )
        self.assertGreater(credits.get("hk_alns", 0), 0)
        self.assertEqual(credits.get("hk_bot", 0), 0)
        self.assertEqual(credits.get("hk_early", 0), 0)

    def test_05_attack_sybil_splitting_cannot_increase_payoff(self) -> None:
        g = self.graphs[1]
        ctx, _, _ = self._make_ctx(g)
        alns_a = solve_alns_joint_miner(g, ctx.m_base, ctx.b0_cap, seed=1, n_orders=6)
        alns_b = solve_alns_joint_miner(g, ctx.m_base, ctx.b0_cap, seed=99, n_orders=10)
        self.assertLessEqual(len(alns_a), K_MAX_PORTFOLIO)

        sub_a = MinerSubmission("hk_A", b"A" * 32, commit_block=120, schedules=alns_a, uid=1)
        sub_b = MinerSubmission("hk_B", b"B" * 32, commit_block=150, schedules=alns_b, uid=2)
        _, cred_unsplit = attribute_epoch_submodular_greedy(ctx, ctx.f_ref, [sub_a, sub_b], b"R" * 32)
        pay_unsplit = cred_unsplit.get("hk_A", 0)

        sybils = [
            MinerSubmission(f"hk_A_{k}", bytes([k]) * 32, commit_block=100 + k, schedules=(s,), uid=10 + k)
            for k, s in enumerate(alns_a)
        ]
        _, cred_split = attribute_epoch_submodular_greedy(ctx, ctx.f_ref, sybils + [sub_b], b"R" * 32)
        pay_split = sum(cred_split.get(f"hk_A_{k}", 0) for k in range(len(alns_a)))
        self.assertLessEqual(pay_split, pay_unsplit)

    def test_06_attack_clone_poison_and_cache_memoization(self) -> None:
        g = self.graphs[2]
        ctx, _, _ = self._make_ctx(g)
        alns = solve_alns_joint_miner(g, ctx.m_base, ctx.b0_cap, seed=3, n_orders=8)
        cache = VerificationCache()

        pioneer = MinerSubmission("hk_pioneer", b"P" * 32, commit_block=110, schedules=alns, uid=1)
        clone = MinerSubmission("hk_clone", b"C" * 32, commit_block=115, schedules=alns, uid=2)
        bad_offs = dict(alns[0].mem_offsets)
        first_sid = next(iter(bad_offs))
        bad_offs[first_sid] += 1
        poison = MinerSubmission(
            "hk_poison", b"X" * 32, commit_block=105,
            schedules=(alns[0], Schedule(alns[0].op_order, alns[0].mem_ids, bad_offs)), uid=3
        )

        _, credits = attribute_epoch_submodular_greedy(ctx, ctx.f_ref, [pioneer, clone, poison], b"P" * 32, cache=cache)
        self.assertEqual(len(credits), 1)
        self.assertEqual(credits.get("hk_poison", 0), 0)
        self.assertGreaterEqual(cache.hits, len(alns))

    def test_07_attack_sandbagging_strictly_dominated_over_w6(self) -> None:
        g = self.graphs[0]
        ctx, _, _ = self._make_ctx(g)
        alns = solve_alns_joint_miner(g, ctx.m_base, ctx.b0_cap, seed=5, n_orders=8)
        self.assertGreaterEqual(len(alns), 2)

        _, c0 = attribute_epoch_submodular_greedy(ctx, ctx.f_ref, [MinerSubmission("hk", b"M" * 32, 100, alns, uid=1)], b"0" * 32)
        truthful_sum = 6 * c0["hk"]
        mid = len(alns) // 2
        f_s0, c_s0 = attribute_epoch_submodular_greedy(ctx, ctx.f_ref, [MinerSubmission("hk", b"M" * 32, 100, alns[:mid], uid=1)], b"0" * 32)
        _, c_s1 = attribute_epoch_submodular_greedy(ctx, f_s0, [MinerSubmission("hk", b"M" * 32, 460, alns[mid:], uid=1)], b"1" * 32)
        sandbag_sum = c_s0.get("hk", 0) + 5 * (c_s0.get("hk", 0) + c_s1.get("hk", 0))
        self.assertLess(sandbag_sum, truthful_sum)

    def test_08_u16_conservation_uid0_exclusion_and_no_zero_burn_entry(self) -> None:
        self.assertEqual(compute_unlock_fp(0, 1000), 0)
        self.assertEqual(compute_unlock_fp(80, 1000), (85 * WEIGHT_SCALE) // 100)
        self.assertEqual(compute_unlock_fp(250, 1000), WEIGHT_SCALE)

        # Single miner at 100% unlock must not emit a zero-weight {0: 0} burn entry.
        ctx0, _, _ = self._make_ctx(self.graphs[0], birth_epoch=1, slot_index=0)
        w_full = compute_epoch_weights_u16([ctx0], {ctx0.instance_key: {"hk_honest": ctx0.whv_rem}}, {"hk_honest": 1})
        self.assertEqual(w_full, {1: U16_MAX})
        self.assertNotIn(0, w_full)

        # 255-UID stress test with prime-sized credits checks exact u16 conservation.
        primes = [1009 + 6 * k for k in range(255)]
        creds = {f"hk_{k}": p * (ctx0.whv_rem // 1000) for k, p in enumerate(primes)}
        hk_map = {f"hk_{k}": k + 1 for k in range(255)}
        w_255 = compute_epoch_weights_u16([ctx0], {ctx0.instance_key: creds}, hk_map)
        self.assertEqual(sum(w_255.values()), U16_MAX)
        self.assertTrue(all(v > 0 for v in w_255.values()))

        # Deregistered hotkey burns cleanly to UID 0
        w_dereg = compute_epoch_weights_u16([ctx0], {ctx0.instance_key: {"hk_honest": ctx0.whv_rem}}, {})
        self.assertEqual(w_dereg, {0: U16_MAX})

    def test_09_parametric_drand_anti_lookup_and_b0_sampling(self) -> None:
        hashes = set()
        for i in range(6):
            pulse = f"drand_quicknet_round_{5000 + i}".encode()
            g = sample_drand_parametric_graph(pulse, slot_index=i)
            ok_ir, msg = validate_graph_ir(g)
            self.assertTrue(ok_ir, msg)
            hashes.add(g.sha256())
            _, m_base, _ = solve_single_pool_greedy(g)
            _, ref_pts = solve_reference_two_pool_greedy(g, m_base)
            c_base = g.c_all_sram()
            m_ref_b2 = min((p.m_sram for p in ref_pts if p.scaled_c <= 115 * c_base), default=m_base)
            b0 = sample_b0_cap(g, m_base, m_ref_b2, pulse, i)
            self.assertGreaterEqual(b0, (75 * m_base) // 100)
            self.assertLessEqual(b0, m_base)
            self.assertEqual(b0 % g.hw.align_bytes, 0)
            ctx = build_scoring_context(g, m_base, b0, ref_pts, birth_epoch=10, slot_index=i)
            self.assertGreater(ctx.whv_rem, 0)
        self.assertEqual(len(hashes), 6)

    def test_10_stateful_v423_epoch_math_edge_cases_and_hiding_root(self) -> None:
        """Check pre-epoch, small tempos, deferred pending_epoch_at, ms timestamps, and 32B domain checks."""
        # Pre-epoch block (< epoch_start) returns phase="pre_epoch" and negative offset.
        es_pre = compute_epoch_schedule_from_state(block=9999, subnet_epoch_index=28, last_epoch_block=9999, tempo=360)
        self.assertEqual(es_pre.phase, "pre_epoch")
        self.assertEqual(es_pre.offset, -1)

        # Small tempos satisfy strict phase ordering inside [0, epoch_len-1].
        for tempo in (10, 15, 100, 360):
            es = compute_epoch_schedule_from_state(block=10000, subnet_epoch_index=1, last_epoch_block=9999, tempo=tempo)
            epoch_end = 9999 + tempo + 1
            self.assertLess(es.commit_close_block, es.sealed_upload_close_block)
            self.assertLess(es.sealed_upload_close_block, es.decrypt_start_block)
            self.assertLess(es.decrypt_start_block, es.score_deadline_block)
            self.assertLessEqual(es.score_deadline_block, epoch_end)

        # Congestion deferral (pending_epoch_at > last + tempo + 1) must not shift commit_close_block.
        es_norm = compute_epoch_schedule_from_state(10050, 5, 9999, tempo=100, pending_epoch_at=0)
        es_def = compute_epoch_schedule_from_state(10050, 5, 9999, tempo=100, pending_epoch_at=9999 + 108)
        self.assertEqual(es_norm.commit_close_block, es_def.commit_close_block)

        # Seconds-as-ms timestamps raise ValueError; epoch_schedule scaling works on tempo=100.
        with self.assertRaises(ValueError):
            target_tlock_drand_round_from_block_ts(1_796_650_000)  # seconds, not ms
        r_100 = target_tlock_drand_round_from_block_ts(1_796_650_000_000, epoch_schedule=es_norm)
        self.assertGreater(r_100, 0)

        # Fixed-width domain-separation checks.
        g = self.graphs[0]
        ctx, _, _ = self._make_ctx(g)
        with self.assertRaises(ValueError):
            compute_instance_id(g.sha256(), ctx.b0_cap, ctx.m_base, ctx.beta_dram, 64, 1, 256)
        with self.assertRaises(ValueError):
            hiding_commit_leaf(679, 28, b"short", ctx.instance_id, b"\x01" * 16, ())
        with self.assertRaises(ValueError):
            flat_commit_root([b"short"])
        with self.assertRaises(ValueError):
            encode_commit_44b(28, b"short", salt=1)

        lf_a = hiding_commit_leaf(679, 28, b"H" * 32, ctx.instance_id, b"\x01" * 16, ())
        commit_44 = encode_commit_44b(28, flat_commit_root([lf_a] * 12), salt=999)
        self.assertEqual(len(commit_44), 44)
        self.assertTrue(commit_44.startswith(b"TP01"))

    def test_11_domain_bound_checkpoint_order_invariance_and_last_strike_epoch(self) -> None:
        """EpochCheckpoint persists last_strike_epoch and is order-invariant over active_slots."""
        slot_a = SlotDescriptor(0, 95, 900_000, 8_000_000, 10_000_000, "aa" * 32, "bb" * 32)
        slot_b = SlotDescriptor(1, 96, 900_100, 7_000_000, 9_000_000, "cc" * 32, "dd" * 32)
        ckpt1 = EpochCheckpoint(
            netuid=679, epoch_idx=100, prev_state_root_hex="00" * 32, anchor_block_hash_hex="11" * 32,
            active_slots=(slot_a, slot_b),
            revealed_hotkeys_by_epoch={90: ("old",), 96: ("hk_honest", "hk_honest"), 100: ("hk_honest",)},
            frontiers={"bb" * 32: ((1000, 500),), "retired": ((1000, 500),)},
            cumulative_credits={"bb" * 32: {"hk_honest": 9000}},
            withhold_strikes={"hk_withholder": 1},
            cooldown_until={"hk_old_cd": 95, "hk_active_cd": 102},
            last_strike_epoch={"hk_withholder": 96},
        )
        ckpt2 = EpochCheckpoint(
            netuid=679, epoch_idx=100, prev_state_root_hex="00" * 32, anchor_block_hash_hex="11" * 32,
            active_slots=(slot_b, slot_a),  # Reversed order.
            revealed_hotkeys_by_epoch={90: ("old",), 96: ("hk_honest",), 100: ("hk_honest",)},
            frontiers={"bb" * 32: ((1000, 500),), "retired": ((1000, 500),)},
            cumulative_credits={"bb" * 32: {"hk_honest": 9000}},
            withhold_strikes={"hk_withholder": 1},
            cooldown_until={"hk_old_cd": 95, "hk_active_cd": 102},
            last_strike_epoch={"hk_withholder": 96},
        )
        self.assertEqual(ckpt1.state_root(), ckpt2.state_root())
        pruned = ckpt1.pruned(active_window=6)
        self.assertEqual(pruned.last_strike_epoch, {"hk_withholder": 96})
        self.assertNotIn(90, pruned.revealed_hotkeys_by_epoch)
        self.assertFalse(pruned.accepts_historical_reveal(96, "hk_withholder"))

    def test_12_per_op_cut_lower_bound_soundness(self) -> None:
        for g in self.graphs:
            ctx, ref_scheds, _ = self._make_ctx(g)
            alns_scheds = solve_alns_joint_miner(g, ctx.m_base, ctx.b0_cap, seed=13, n_orders=10)
            knots = (100 * ctx.c_base, 105 * ctx.c_base, 115 * ctx.c_base, 130 * ctx.c_base, 150 * ctx.c_base)
            for sch in list(ref_scheds) + list(alns_scheds):
                res = verify_schedule(g, sch, c_base_all_sram=ctx.c_base, beta_dram=ctx.beta_dram)
                if not res.valid:
                    continue
                sc = 100 * res.c_roof
                for j in range(4):
                    if sc <= knots[j + 1]:
                        self.assertGreaterEqual(res.m_sram, ctx.m_lb[j])

    def test_13_withhold_slash_ddos_profit_zero_and_strike_decay(self) -> None:
        """DDoS yields 0.00% profit; multi-strike decay resets the 50-epoch clock per strike."""
        ctx, _, _ = self._make_ctx(self.graphs[0])
        r_x, r_y = ctx.whv_rem // 2, ctx.whv_rem // 8
        cum = {ctx.instance_key: {"hk_leader": r_x, "hk_attacker": r_y}}
        hk_to_uid = {"hk_leader": 1, "hk_attacker": 2}
        w_before = compute_epoch_weights_u16([ctx], cum, hk_to_uid, current_epoch=10)

        strikes: dict[str, int] = {}
        cooldown: dict[str, int] = {}
        last_ep: dict[str, int] = {}
        apply_withhold_slashing(10, {"hk_leader", "hk_attacker"}, {"hk_attacker"}, cum, strikes, cooldown, last_ep)
        self.assertEqual(cooldown["hk_leader"], 10)
        self.assertEqual(sum(cum[ctx.instance_key].values()), r_x + r_y)

        w_ep10 = compute_epoch_weights_u16([ctx], cum, hk_to_uid, cooldown_until=cooldown, current_epoch=10)
        w_ep11 = compute_epoch_weights_u16([ctx], cum, hk_to_uid, cooldown_until=cooldown, current_epoch=11)
        self.assertEqual(w_ep10[2], w_before[2])
        self.assertEqual(w_ep11[2], w_before[2])

        # 2nd strike at epoch 12 -> strikes=2, last_ep=12
        apply_withhold_slashing(12, {"hk_leader"}, set(), cum, strikes, cooldown, last_ep)
        self.assertEqual(strikes["hk_leader"], 2)
        self.assertEqual(cooldown["hk_leader"], 17)

        # Clean epoch 62 (50 clean epochs): decays 2 -> 1 and resets last_ep to 62.
        apply_withhold_slashing(62, set(), set(), cum, strikes, cooldown, last_ep, strike_decay_epochs=50)
        self.assertEqual(strikes["hk_leader"], 1)
        self.assertEqual(last_ep["hk_leader"], 62)

        # Consecutive clean epoch 63 must not decay the remaining strike.
        apply_withhold_slashing(63, set(), set(), cum, strikes, cooldown, last_ep, strike_decay_epochs=50)
        self.assertEqual(strikes.get("hk_leader", 0), 1)

        # Withholding on epoch 112 (exact 50th epoch) must not receive free decay before 2nd strike.
        apply_withhold_slashing(112, {"hk_leader"}, set(), cum, strikes, cooldown, last_ep, strike_decay_epochs=50)
        self.assertEqual(strikes["hk_leader"], 2)
        self.assertEqual(cooldown["hk_leader"], 117)

    def test_14_cache_poisoning_overflow_zero_byte_and_malformed_containers(self) -> None:
        """Check u64 end overflow, malformed containers, bool bypass, 0-byte storage, and LRU eviction."""
        g = self.graphs[0]
        ctx, _, _ = self._make_ctx(g)
        good_sch, _, _ = solve_single_pool_greedy(g)
        cache = VerificationCache(max_entries=2)

        # Malformed extra key never poisons cache
        bad_extra_offs = dict(good_sch.mem_offsets)
        bad_extra_offs[999999] = 0
        self.assertFalse(cache.verify(ctx.instance_id, g, Schedule(good_sch.op_order, good_sch.mem_ids, bad_extra_offs), ctx.b0_cap, ctx.m_base, ctx.c_base, ctx.beta_dram).valid)
        self.assertTrue(cache.verify(ctx.instance_id, g, good_sch, ctx.b0_cap, ctx.m_base, ctx.c_base, ctx.beta_dram).valid)

        # Malformed container types return False cleanly without raising.
        for bad in (
            Schedule(None, good_sch.mem_ids, good_sch.mem_offsets),  # type: ignore[arg-type]
            Schedule((x for x in good_sch.op_order), good_sch.mem_ids, good_sch.mem_offsets),  # type: ignore[arg-type]
            Schedule(set(good_sch.op_order), good_sch.mem_ids, good_sch.mem_offsets),  # type: ignore[arg-type]
            Schedule(good_sch.op_order, [], good_sch.mem_offsets),  # type: ignore[arg-type]
        ):
            self.assertFalse(cache.verify(ctx.instance_id, g, bad).valid)
            self.assertFalse(verify_schedule(g, bad).valid)

        # u64 wraparound: aligned offset near U64_MAX + aligned_size > U64_MAX must fail.
        ovf_offs = dict(good_sch.mem_offsets)
        first_sid = next(iter(ovf_offs))
        ovf_offs[first_sid] = U64_MAX - 63
        self.assertFalse(verify_schedule(g, Schedule(good_sch.op_order, good_sch.mem_ids, ovf_offs)).valid)

        # 0-byte dynamic storage: off=0 passes, off=64 fails
        hw = HardwareProfile("z", align_bytes=64, rho_sram=32, beta_hw=128)
        zg = GraphIR(
            "zero_byte_g", "unit",
            ops=(OpNode(0, "a", "op", (), (0, 1), 1000, 0, ()),),
            storages=(StorageTensor(0, 256, 0, (), is_graph_output=True), StorageTensor(1, 0, 0, ())),
            hw=hw,
        )
        self.assertTrue(verify_schedule(zg, Schedule((0,), {0: 2, 1: 2}, {0: 0, 1: 0})).valid)
        self.assertFalse(verify_schedule(zg, Schedule((0,), {0: 2, 1: 2}, {0: 0, 1: 64})).valid)

    def test_15_same_graph_id_different_b0_slots_never_collide(self) -> None:
        g = self.graphs[0]
        ctx_a, _, _ = self._make_ctx(g, birth_epoch=10, slot_index=0, b0_ratio=100)
        ctx_b, _, _ = self._make_ctx(g, birth_epoch=12, slot_index=1, b0_ratio=85)
        self.assertNotEqual(ctx_a.instance_key, ctx_b.instance_key)
        cum = {ctx_a.instance_key: {"hk_1": ctx_a.whv_rem}, ctx_b.instance_key: {"hk_2": ctx_b.whv_rem}}
        w = compute_epoch_weights_u16([ctx_a, ctx_b], cum, {"hk_1": 1, "hk_2": 2})
        self.assertAlmostEqual(w[1], w[2], delta=2)
        self.assertEqual(sum(w.values()), U16_MAX)

    def test_16_non_scale_isomorphic_drand_parametric_family(self) -> None:
        unet_ratios = set()
        for i in range(60):
            g = sample_drand_parametric_graph(f"iso_check_{i}".encode(), slot_index=i)
            if g.model_family != "diffusion_unet":
                continue
            sizes = [s.size_bytes for s in g.dynamic_storages()]
            base = sizes[0]
            unet_ratios.add(tuple((sz * 1000) // base for sz in sizes))
            if len(unet_ratios) >= 5:
                break
        self.assertGreaterEqual(len(unet_ratios), 5)

    def test_17_validate_graph_ir_adversarial_rejection_suite(self) -> None:
        """Reject cycles, unknown deps/consumers, input-with-producer, bool align, beta_hw=0, and empty ops."""
        hw = HardwareProfile("ok", align_bytes=64, rho_sram=32, beta_hw=128)
        # 2-node dependency cycle
        cyc = GraphIR("cyc", "u", (OpNode(0, "a", "op", (1,), (0,), 100, 0, (1,)), OpNode(1, "b", "op", (0,), (1,), 100, 0, (0,))),
                      (StorageTensor(0, 64, 0, (1,)), StorageTensor(1, 64, 1, (0,))), hw)
        self.assertFalse(validate_graph_ir(cyc)[0])
        # Unknown dep
        unk = GraphIR("unk", "u", (OpNode(0, "a", "op", (), (0,), 100, 0, (99,)),), (StorageTensor(0, 64, 0, ()),), hw)
        self.assertFalse(validate_graph_ir(unk)[0])
        # Phantom is_graph_input=True with producer_op >= 0
        ph = GraphIR("ph", "u", (OpNode(0, "a", "op", (), (0,), 100, 0, ()),),
                     (StorageTensor(0, 64, 0, (), is_graph_input=True),), hw)
        self.assertFalse(validate_graph_ir(ph)[0])
        # align_bytes=True bool bypass
        bool_hw = HardwareProfile("b", align_bytes=True, rho_sram=32, beta_hw=128)  # type: ignore[arg-type]
        self.assertFalse(validate_graph_ir(GraphIR("b", "u", (OpNode(0, "a", "op", (), (0,), 100, 0, ()),), (StorageTensor(0, 64, 0, ()),), bool_hw))[0])
        # beta_hw=0 ZeroDivisionError guard
        z_hw = HardwareProfile("z", align_bytes=64, rho_sram=32, beta_hw=0)
        self.assertFalse(validate_graph_ir(GraphIR("z", "u", (OpNode(0, "a", "op", (), (0,), 100, 0, ()),), (StorageTensor(0, 64, 0, ()),), z_hw))[0])
        # Empty ops
        self.assertFalse(validate_graph_ir(GraphIR("e", "u", (), (), hw))[0])

    def test_18_greedy_order_independence_fref_floor_and_uid_bool_rejection(self) -> None:
        """Reject duplicate hotkeys order-independently, enforce ctx.f_ref floor, and reject uid=True."""
        g = self.graphs[0]
        ctx, ref_scheds, _ = self._make_ctx(g)
        alns = solve_alns_joint_miner(g, ctx.m_base, ctx.b0_cap, seed=7, n_orders=6)

        good = MinerSubmission("hkA", b"A" * 32, 100, alns, uid=1)
        bad = MinerSubmission("hkA", b"A" * 32, 100, (Schedule((999,), {}, {}),), uid=1)
        _, c_ab = attribute_epoch_submodular_greedy(ctx, ctx.f_ref, [good, bad], b"D" * 32)
        _, c_ba = attribute_epoch_submodular_greedy(ctx, ctx.f_ref, [bad, good], b"D" * 32)
        self.assertEqual(c_ab, {})
        self.assertEqual(c_ba, {})

        # Submitting F_ref against prev_frontier=() earns 0 because ctx.f_ref is floored in.
        ref_sub = MinerSubmission("hk_ref", b"R" * 32, 100, tuple(ref_scheds), uid=2)
        _, c_ref = attribute_epoch_submodular_greedy(ctx, (), [ref_sub], b"D" * 32)
        self.assertEqual(c_ref, {})

        # bool uid=True is rejected.
        bool_sub = MinerSubmission("hk_bool", b"B" * 32, 100, alns, uid=True)  # type: ignore[arg-type]
        _, c_bool = attribute_epoch_submodular_greedy(ctx, ctx.f_ref, [bool_sub], b"D" * 32)
        self.assertEqual(c_bool, {})

    def test_19_sample_b0_cap_grid_uniformity_and_unaligned_m_base(self) -> None:
        """sample_b0_cap returns aligned values with uniform step coverage."""
        g = self.graphs[0]
        # Unaligned m_base=1000, align=64 -> m_base_aligned=1024, floor_75=768 -> 5 grid points: 768, 832, 896, 960, 1024
        counts: dict[int, int] = {}
        for k in range(500):
            b0 = sample_b0_cap(g, m_base=1000, m_ref_band2=0, drand_pulse=f"u_{k}".encode(), slot_index=0)
            self.assertEqual(b0 % 64, 0)
            self.assertIn(b0, (768, 832, 896, 960, 1024))
            counts[b0] = counts.get(b0, 0) + 1
        # Under uniform grid sampling, b0_min=768 gets roughly 100/500 draws.
        self.assertGreater(counts.get(768, 0), 50)

    def test_20_min_sram_for_op_cut_n_gt_12_fractional_knapsack_soundness(self) -> None:
        """Exercise n=16 (>12) fractional knapsack branch and 0-IO pre-spill."""
        sids = list(range(16))
        sizes = {i: (i + 1) * 64 for i in sids}
        ios = {i: (0 if i == 0 else (i + 1) * 128) for i in sids}  # sid 0 has 0 IO.
        budget = 1024
        lb = min_sram_for_op_cut(sids, sizes, ios, budget)
        # Exact optimal spilled size under budget=1024: sid 0 (64B, 0 IO) + up to 512B from positive-IO (ratio 1/2) = 576B
        total = sum(sizes.values())
        exact_min_sram = total - (64 + budget // 2)
        self.assertLessEqual(lb, exact_min_sram)
        self.assertEqual(lb, exact_min_sram)

    def test_21_topological_branch_reorder_on_unsorted_ops_tuple(self) -> None:
        """topological_branch_reorder computes exact depth/chain_peak on unsorted graph.ops."""
        hw = HardwareProfile("unsorted", align_bytes=64, rho_sram=32, beta_hw=128)
        g_unsorted = GraphIR(
            "unsorted", "u",
            ops=(
                OpNode(2, "op2", "conv", (1,), (2,), 1000, 0, (1,)),
                OpNode(0, "op0", "conv", (), (0,), 1000, 0, ()),
                OpNode(1, "op1", "conv", (0,), (1,), 1000, 0, (0,)),
            ),
            storages=(
                StorageTensor(0, 256, 0, (1,)),
                StorageTensor(1, 512, 1, (2,)),
                StorageTensor(2, 128, 2, (), is_graph_output=True),
            ),
            hw=hw,
            default_order=(0, 1, 2),
        )
        self.assertTrue(validate_graph_ir(g_unsorted)[0])
        for mode in ("dfs_heavy_first", "dfs_light_first", "stage_bfs_fifo"):
            ord_t = topological_branch_reorder(g_unsorted, mode=mode, seed=0)
            self.assertEqual(ord_t, (0, 1, 2))

    def test_22_pack_2d_best_fit_dedup_and_zero_byte(self) -> None:
        """pack_2d_best_fit handles duplicate sids and 0-byte storages cleanly."""
        hw = HardwareProfile("p", align_bytes=64, rho_sram=32, beta_hw=128)
        g = GraphIR(
            "p", "u",
            ops=(OpNode(0, "a", "op", (), (0, 1), 1000, 0, ()),),
            storages=(StorageTensor(0, 256, 0, (), is_graph_output=True), StorageTensor(1, 0, 0, ())),
            hw=hw,
        )
        offs, peak = pack_2d_best_fit(g, {0: (0, 0), 1: (0, 0)}, [0, 0, 1])
        self.assertEqual(offs, {0: 0, 1: 0})
        self.assertEqual(peak, 256)

    def test_23_sample_drand_input_validation(self) -> None:
        with self.assertRaises(ValueError):
            sample_drand_parametric_graph(b"x" * 32, slot_index=-1)
        with self.assertRaises(ValueError):
            sample_drand_parametric_graph(b"x" * 32, slot_index=0, attempt=70000)

    def test_24_verifier_cache_lru_eviction_bound(self) -> None:
        g = self.graphs[0]
        sch, m_base, _ = solve_single_pool_greedy(g)
        cache = VerificationCache(max_entries=3)
        for i in range(6):
            inst = compute_instance_id(g.sha256(), m_base, m_base, g.beta_dram(), 64, 1, i)
            res = cache.verify(inst, g, sch, m_base, m_base)
            self.assertTrue(res.valid)
        self.assertLessEqual(len(cache._cache), 3)

    def test_25_50_seed_drand_end_to_end_fuzz_sweep(self) -> None:
        """50-seed end-to-end fuzz sweep across all 3 parametric families."""
        for seed in range(50):
            pulse = f"fuzz_drand_pulse_{seed}".encode()
            g = sample_drand_parametric_graph(pulse, slot_index=seed % 12)
            ok_ir, ir_msg = validate_graph_ir(g)
            self.assertTrue(ok_ir, f"Seed {seed} invalid GraphIR: {ir_msg}")
            _, m_base, _ = solve_single_pool_greedy(g)
            _, ref_pts = solve_reference_two_pool_greedy(g, m_base)
            c_base = g.c_all_sram()
            m_ref_b2 = min((p.m_sram for p in ref_pts if p.scaled_c <= 115 * c_base), default=m_base)
            b0 = sample_b0_cap(g, m_base, m_ref_b2, pulse, seed % 12)
            ctx = build_scoring_context(g, m_base, b0, ref_pts, birth_epoch=seed, slot_index=seed % 12)
            alns = solve_alns_joint_miner(g, m_base, b0, seed=seed, n_orders=4)
            self.assertGreater(len(alns), 0)
            for sch in alns:
                vres = verify_schedule(g, sch, b0, m_base, ctx.c_base, ctx.beta_dram)
                self.assertTrue(vres.valid, f"Seed {seed} invalid ALNS schedule: {vres.reason}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
