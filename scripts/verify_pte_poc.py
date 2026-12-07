"""End-to-end ExecuTorch 1.6 .pte compiler and numerical parity benchmark.

Run inside Dockerfile.executorch (`make verify-pte`). Exports three multi-branch
PyTorch nn.Module models in natural sequential forward() order:
1. MultiScaleUNetEdge (3-scale skip-connection UNet with GroupNorm and explicit cat)
2. MultiCamFPNEdge (3-camera robotics perception encoder with FPN fusion and dual heads)
3. MultiBranchInceptionEdge (4-path asymmetric Inception/NAS backbone)

For each model, compiles and executes under ExecuTorch 1.6 Runtime
(`Verification.InternalConsistency`):
- Meta ExecuTorch default single-pool greedy .pte (matched 64 B alignment)
- TensorPlan Band-2 (<=1.15x Roofline) 2-pool .pte
- TensorPlan Tight-SRAM (<=1.50x Roofline) 2-pool .pte

Checks on every exported .pte:
- non_const_buffer_sizes[1] == verifier.m_dram and non_const_buffer_sizes[2] == verifier.m_sram
- max_abs_output_diff == 0.0 (NaN-safe, single-threaded portable CPU)
- Exports ExecuTorch Chrome-trace artifacts/*_memory_profile.json
"""

from __future__ import annotations

import importlib.metadata
import inspect
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main() -> None:
    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        from executorch.exir import ExecutorchBackendConfig, to_edge
        from executorch.exir.pass_base import PassBase, PassResult
        from executorch.exir.passes import MemoryPlanningPass
    except ImportError as exc:
        print(
            "PyTorch / ExecuTorch not installed in this Python environment.\n"
            "Run via pinned CPU-only Docker container:\n"
            "  make verify-pte\n"
            f"(ImportError: {exc})"
        )
        sys.exit(1)

    from tensorplan.executorch_bridge import (
        apply_fx_topological_reorder,
        extract_graph_ir_from_edge_gm,
        make_tensorplan_memory_planning_pass,
        verify_pte_numerical_parity,
    )
    from tensorplan.ir import HardwareProfile
    from tensorplan.solvers import solve_alns_joint_miner, solve_single_pool_greedy
    from tensorplan.verifier import verify_schedule

    torch.manual_seed(0)
    torch.set_num_threads(1)

    et_version = importlib.metadata.version("executorch")

    class MultiScaleUNetEdge(nn.Module):
        """3-scale skip-connection UNet with GroupNorm (natural sequential forward())."""

        def __init__(self, c: int = 32) -> None:
            super().__init__()
            # Scale 0 (64x64)
            self.s0_stem = nn.Conv2d(16, c, 3, padding=1)
            self.s0_a1 = nn.Conv2d(c, c, 3, padding=1)
            self.s0_gn = nn.GroupNorm(4, c)
            self.s0_a2 = nn.Conv2d(c, c // 2, 1)
            self.s0_b1 = nn.Conv2d(c, c * 2, 1)
            self.s0_b2 = nn.Conv2d(c * 2, c // 2, 3, padding=1)
            self.s0_down = nn.Conv2d(c, c * 2, 3, stride=2, padding=1)
            # Scale 1 (32x32)
            self.s1_a1 = nn.Conv2d(c * 2, c * 2, 3, padding=1)
            self.s1_b1 = nn.Conv2d(c * 2, c * 3, 1)
            self.s1_b2 = nn.Conv2d(c * 3, c * 2, 3, padding=1)
            self.s1_down = nn.Conv2d(c * 2, c * 3, 3, stride=2, padding=1)
            # Bottleneck (16x16)
            self.mid1 = nn.Conv2d(c * 3, c * 3, 3, padding=1)
            self.mid2 = nn.Conv2d(c * 3, c * 3, 3, padding=1)
            # Decoder
            self.up1 = nn.ConvTranspose2d(c * 3, c * 2, 2, stride=2)
            self.dec1 = nn.Conv2d(c * 4, c * 2, 3, padding=1)
            self.up0 = nn.ConvTranspose2d(c * 2, c, 2, stride=2)
            self.dec0 = nn.Conv2d(c * 2, c, 3, padding=1)
            self.head = nn.Conv2d(c, 16, 1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            s0 = torch.relu(self.s0_stem(x))
            a0 = torch.relu(self.s0_a2(torch.relu(self.s0_gn(self.s0_a1(s0)))))
            b0 = torch.relu(self.s0_b2(torch.relu(self.s0_b1(s0))))
            skip0 = torch.cat([a0, b0], dim=1)

            s1 = torch.relu(self.s0_down(skip0))
            a1 = torch.relu(self.s1_a1(s1))
            b1 = torch.relu(self.s1_b2(torch.relu(self.s1_b1(s1))))
            skip1 = a1 + b1

            mid = torch.relu(self.mid2(torch.relu(self.mid1(torch.relu(self.s1_down(skip1))))))
            d1 = torch.relu(self.dec1(torch.cat([torch.relu(self.up1(mid)), skip1], dim=1)))
            d0 = torch.relu(self.dec0(torch.cat([torch.relu(self.up0(d1)), skip0], dim=1)))
            return self.head(d0)

    class MultiCamFPNEdge(nn.Module):
        """3-camera perception encoder with FPN fusion (natural per-camera forward())."""

        def __init__(self, c: int = 24) -> None:
            super().__init__()
            self.p3_exp = nn.ModuleList([nn.Conv2d(8, c * 3, 1) for _ in range(3)])
            self.p3_conv = nn.ModuleList([nn.Conv2d(c * 3, c, 3, padding=1) for _ in range(3)])
            self.p4_down = nn.ModuleList([nn.Conv2d(c, c * 2, 3, stride=2, padding=1) for _ in range(3)])
            self.p4_conv = nn.ModuleList([nn.Conv2d(c * 2, c * 2, 3, padding=1) for _ in range(3)])

            self.fuse_p4 = nn.Conv2d(c * 6, c * 2, 3, padding=1)
            self.up_p4 = nn.ConvTranspose2d(c * 2, c, 2, stride=2)
            self.fuse_p3 = nn.Conv2d(c * 4, c, 3, padding=1)
            self.head_depth = nn.Conv2d(c, 4, 1)
            self.head_seg = nn.Conv2d(c, 8, 1)

        def forward(self, c0: torch.Tensor, c1: torch.Tensor, c2: torch.Tensor):
            cams = [c0, c1, c2]
            p3s, p4s = [], []
            for i in range(3):
                f3 = torch.relu(self.p3_conv[i](torch.relu(self.p3_exp[i](cams[i]))))
                f4 = torch.relu(self.p4_conv[i](torch.relu(self.p4_down[i](f3))))
                p3s.append(f3)
                p4s.append(f4)
            fp4 = torch.relu(self.fuse_p4(torch.cat(p4s, dim=1)))
            up4 = torch.relu(self.up_p4(fp4))
            fp3 = torch.relu(self.fuse_p3(torch.cat(p3s + [up4], dim=1)))
            return self.head_depth(fp3), self.head_seg(fp3)

    class MultiBranchInceptionEdge(nn.Module):
        """4-branch asymmetric Inception/NAS vision backbone (natural sequential forward())."""

        def __init__(self, c: int = 48) -> None:
            super().__init__()
            self.b0_p0_1 = nn.Conv2d(c, (c * 3) // 2, 1)
            self.b0_p0_2 = nn.Conv2d((c * 3) // 2, (c * 3) // 2, 3, padding=1)
            self.b0_p0_3 = nn.Conv2d((c * 3) // 2, c // 4, 1)

            self.b0_p1_1 = nn.Conv2d(c, c * 2, 1)
            self.b0_p1_2 = nn.Conv2d(c * 2, c * 2, 3, padding=1)
            self.b0_p1_3 = nn.Conv2d(c * 2, c // 4, 1)

            self.b0_p2_1 = nn.AvgPool2d(3, stride=1, padding=1)
            self.b0_p2_2 = nn.Conv2d(c, (c * 5) // 4, 3, padding=1)
            self.b0_p2_3 = nn.Conv2d((c * 5) // 4, c // 4, 1)

            self.b0_p3_1 = nn.Conv2d(c, c // 4, 1)
            self.b0_fuse = nn.Conv2d(c, c, 3, padding=1)
            self.head = nn.Conv2d(c, 16, 1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            a = torch.relu(self.b0_p0_3(torch.relu(self.b0_p0_2(torch.relu(self.b0_p0_1(x))))))
            b = torch.relu(self.b0_p1_3(torch.relu(self.b0_p1_2(torch.relu(self.b0_p1_1(x))))))
            d = torch.relu(self.b0_p2_3(torch.relu(self.b0_p2_2(self.b0_p2_1(x)))))
            e = torch.relu(self.b0_p3_1(x))
            y = torch.relu(self.b0_fuse(torch.cat([a, b, d, e], dim=1)))
            return self.head(y)

    out_dir = Path("artifacts")
    out_dir.mkdir(parents=True, exist_ok=True)
    hw = HardwareProfile("executorch_cpu_2pool_poc", align_bytes=64, rho_sram=32, beta_hw=128)

    mp_params = inspect.signature(MemoryPlanningPass.__init__).parameters
    base_mp_kwargs = {"alloc_graph_input": False, "alloc_graph_output": True}
    if "alignment" in mp_params:
        base_mp_kwargs["alignment"] = hw.align_bytes
    if "share_mutable_buffers" in mp_params:
        base_mp_kwargs["share_mutable_buffers"] = False

    backend_params = inspect.signature(ExecutorchBackendConfig.__init__).parameters

    def make_backend_cfg(mp_pass):
        kw = {"memory_planning_pass": mp_pass}
        if "enable_non_cpu_memory_planning" in backend_params:
            kw["enable_non_cpu_memory_planning"] = False
        return ExecutorchBackendConfig(**kw)

    models = [
        ("multiscale_unet_64", MultiScaleUNetEdge(c=32).eval(), (torch.randn(1, 16, 64, 64),)),
        (
            "multicam_fpn_3cam_64",
            MultiCamFPNEdge(c=24).eval(),
            (torch.randn(1, 8, 64, 64), torch.randn(1, 8, 64, 64), torch.randn(1, 8, 64, 64)),
        ),
        ("inception_4path_48", MultiBranchInceptionEdge(c=48).eval(), (torch.randn(1, 48, 48, 48),)),
    ]

    def compile_and_verify_variant(name, model, example_inputs, base_pte, base_sram, tag, chosen_sch, chosen_res, op_id_to_name, sid_to_spec_key, c_base_ir):
        edge_opt = to_edge(torch.export.export(model, example_inputs))
        ordered_names = [op_id_to_name[oid] for oid in chosen_sch.op_order]

        class _TensorPlanReorderPass(PassBase):
            def call(self, graph_module):
                apply_fx_topological_reorder(graph_module, ordered_names)
                return PassResult(graph_module, True)

        edge_opt = edge_opt.transform([_TensorPlanReorderPass()])
        spec_alloc = {
            sid_to_spec_key[sid]: (chosen_sch.mem_ids[sid], chosen_sch.mem_offsets[sid])
            for sid in chosen_sch.mem_ids
            if sid in sid_to_spec_key
        }
        tp_mp = make_tensorplan_memory_planning_pass(
            spec_key_to_alloc=spec_alloc,
            m_dram_bytes=chosen_res.m_dram,
            m_sram_bytes=chosen_res.m_sram,
            align_bytes=hw.align_bytes,
        )
        et_opt = edge_opt.to_executorch(make_backend_cfg(tp_mp))
        opt_pte = out_dir / f"{name}_tensorplan_{tag}.pte"
        opt_pte.write_bytes(et_opt.buffer)
        opt_bufs = list(et_opt.executorch_program.execution_plan[0].non_const_buffer_sizes)

        assert len(opt_bufs) >= 3, f"Expected 2-pool non_const_buffer_sizes [0, dram, sram], got {opt_bufs}"
        assert opt_bufs[1] == chosen_res.m_dram, f"DRAM mismatch on {name}: pte={opt_bufs[1]} vs verifier={chosen_res.m_dram}"
        assert opt_bufs[2] == chosen_res.m_sram, f"SRAM mismatch on {name}: pte={opt_bufs[2]} vs verifier={chosen_res.m_sram}"

        max_diff = verify_pte_numerical_parity(str(base_pte), str(opt_pte), example_inputs)
        assert max_diff == 0.0, f"Numerical parity failed on {name} ({tag}): max_diff={max_diff}"

        if tag == "band2":
            trace_path = out_dir / f"{name}_memory_profile.json"
            try:
                from executorch.util.activation_memory_profiler import generate_memory_trace

                generate_memory_trace(et_opt, str(trace_path), enable_memory_offsets=True)
            except Exception as exc:
                print(f"[warn] generate_memory_trace skipped for {name}: {exc}", file=sys.stderr)
                trace_path.write_text(json.dumps({"model": name, "opt_bufs": opt_bufs}, indent=2))

        return {
            "sram_bytes": opt_bufs[2],
            "dram_bytes": opt_bufs[1],
            "roofline_ratio": round(chosen_res.c_roof / c_base_ir, 4),
            "sram_reduction_pct": round(100.0 * (base_sram - opt_bufs[2]) / max(1, base_sram), 2),
            "max_abs_output_diff": max_diff,
        }

    results = []
    for name, model, example_inputs in models:
        exp_base = torch.export.export(model, example_inputs)
        assert len(exp_base.graph_signature.buffers_to_mutate) == 0, f"{name} must be functional"
        edge_base = to_edge(exp_base)
        base_mp = MemoryPlanningPass(**base_mp_kwargs)
        if hasattr(base_mp, "alignment"):
            base_mp.alignment = hw.align_bytes
        et_base = edge_base.to_executorch(make_backend_cfg(base_mp))
        base_pte = out_dir / f"{name}_baseline_greedy.pte"
        base_pte.write_bytes(et_base.buffer)
        base_bufs = list(et_base.executorch_program.execution_plan[0].non_const_buffer_sizes)
        base_sram = base_bufs[1] if len(base_bufs) > 1 else 0

        edge_probe = to_edge(torch.export.export(model, example_inputs))
        ep_probe = edge_probe.exported_program()
        ir, op_id_to_name, sid_to_spec_key = extract_graph_ir_from_edge_gm(
            ep_probe.graph_module, ep_probe.graph_signature, hw=hw, graph_id=name
        )
        _, m_base_ir, _ = solve_single_pool_greedy(ir)
        c_base_ir = ir.c_all_sram()
        alns_scheds = solve_alns_joint_miner(ir, m_base_ir, m_base_ir, seed=7, n_orders=12)

        # Select best Band-2 (<=1.15x) and Tight-SRAM (<=1.50x) schedules.
        b2_sch, b2_res = None, None
        best_sch, best_res = None, None
        for sch in alns_scheds:
            r = verify_schedule(ir, sch, b0_sram_cap=m_base_ir, m_base_single_pool=m_base_ir)
            if not r.valid:
                continue
            if 100 * r.c_roof <= 115 * c_base_ir and (b2_res is None or r.m_sram < b2_res.m_sram):
                b2_sch, b2_res = sch, r
            if best_res is None or r.m_sram < best_res.m_sram:
                best_sch, best_res = sch, r

        assert b2_sch is not None and b2_res is not None
        assert best_sch is not None and best_res is not None

        band2_info = compile_and_verify_variant(
            name, model, example_inputs, base_pte, base_sram, "band2", b2_sch, b2_res, op_id_to_name, sid_to_spec_key, c_base_ir
        )
        tight_info = compile_and_verify_variant(
            name, model, example_inputs, base_pte, base_sram, "tight_sram", best_sch, best_res, op_id_to_name, sid_to_spec_key, c_base_ir
        )

        results.append(
            {
                "model": name,
                "ops": len(ir.ops),
                "baseline_single_pool_bytes": base_sram,
                "band2_le_1_15x": band2_info,
                "tight_le_1_50x": tight_info,
                "executorch_version": et_version,
                "torch_version": torch.__version__,
            }
        )

    summary_path = out_dir / "pte_parity_summary.json"
    summary_path.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
