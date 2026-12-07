# TensorPlan: Checkpoint #1 Proposal

2026 Bittensor Global Hackathon (Track 1: Build a Subnet)  
Repository: https://github.com/tedinroc/tensorplan  
Reproduce locally: `make test` (25 tests, Python 3.11 stdlib only) and `make verify-pte` (CPU-only Docker image with `torch==2.15.0` and `executorch==1.6.0`).

---

## 1. Summary

TensorPlan is a Bittensor subnet for static neural-graph memory planning and operator scheduling. Miners compete to jointly optimize three coupled decisions on functional PyTorch Edge FX graphs:

1. Topological operator execution order.
2. Dual-pool tensor placement (`mem_id=1` DRAM vs `mem_id=2` SRAM in ExecuTorch `HierarchicalAllocator`).
3. Aligned 2D non-overlapping memory-arena offsets (`mem_offset`).

Validators check every submitted schedule in under `0.2 ms` using pure 64-bit integer arithmetic, with no PyTorch or GPU dependencies on validator nodes. Winning schedules lower directly into runnable Meta ExecuTorch `.pte` binaries with `max_abs_output_diff == 0.0`.

---

## 2. Problem and Proposed Solution

### Problem

On-chip SRAM is tight on edge targets: roughly `256 KB` to `4 MB` on MCUs, DSPs, and wearables, and `4 MB` to `32 MB` on robotics SoCs, RISC-V NPUs, and explicit-SRAM AI ASICs. On multi-branch models (UNet, multi-camera FPN, Inception/NAS backbones), skip tensors and parallel branch activations overlap in lifetime and determine whether a model fits on-chip.

Closed vendor toolchains (Qualcomm QNN, TensorRT, Arm Vela) keep advanced memory planning inside proprietary stacks. Open runtimes like Meta ExecuTorch ship fixed-trace-order single-pool planners (`naive` and `greedy`), which do not reorder independent FX branches or jointly trade off selective DRAM spilling against 2D arena packing.

### Approach

Jointly optimizing operator order, dual-pool placement, and 2D interval packing is NP-hard, while verifying a candidate schedule takes sub-millisecond integer sweep-line checks. That asymmetry maps directly to a Bittensor subnet:

- Miners run arbitrary offline search strategies (multi-strategy topological scheduling, ALNS, CP-SAT, MILP, or learned heuristics) against active graphs.
- Validators verify topological validity, closed-closed `[birth, death]` lifetime non-overlap, alignment, memory caps, and a deterministic integer Roofline bandwidth cost model, without running PyTorch.
- Clients lower winning schedules into ExecuTorch `.pte` files via `EdgeProgramManager.transform()` and a custom `MemoryPlanningPass`. SRAM arena sizes match validator math byte-for-byte (`non_const_buffer_sizes[1] == m_dram`, `non_const_buffer_sizes[2] == m_sram`), and inference outputs match the baseline `.pte` bit-for-bit (`max_abs_output_diff == 0.0`).
- Because TensorPlan only reorders functional ops and packs activation memory, it composes directly with weight-compression subnets such as SN65 TPN and serving-kernel subnets such as SN14 Cacheon.

### Measured ExecuTorch `1.6.0` `.pte` Results

The table below comes from running `make verify-pte` on three multi-branch PyTorch `2.15.0` `nn.Module` models in natural sequential `forward()` order (`64 B` alignment). Every exported `.pte` is checked for exact `non_const_buffer_sizes` parity against `tensorplan/verifier.py` and executed through `executorch.runtime.Runtime` with `Verification.InternalConsistency`:

| PyTorch `nn.Module` | Ops | Meta Greedy `.pte` | TensorPlan Low-Latency `.pte` | TensorPlan Tight-SRAM `.pte` | `max_abs_output_diff` |
|---|---:|---:|---:|---:|---:|
| `MultiScaleUNetEdge` (3-scale UNet + GroupNorm, 64x64) | 38 | `2.50 MiB` (`2,621,440 B`) | `2.00 MiB` (`-20.0%` at `1.0425x`, DRAM `256 KiB`) | `1.50 MiB` (`-40.0%` at `1.2977x`, DRAM `1.00 MiB`) | `0.0` |
| `MultiCamFPNEdge` (3-Cam Robotics FPN, 64x64) | 34 | `3.75 MiB` (`3,932,160 B`) | `2.63 MiB` (`-30.0%` at `1.0927x`, DRAM `384 KiB`) | `2.25 MiB` (`-40.0%` at `1.1855x`, DRAM `768 KiB`) | `0.0` |
| `MultiBranchInceptionEdge` (4-Path Inception, 48x48) | 23 | `1.79 MiB` (`1,880,064 B`) | `1.69 MiB` (`-5.88%` at `1.0000x`, `0 B` DRAM) | `1.27 MiB` (`-29.41%` at `1.4809x`, DRAM `864 KiB`) | `0.0` |

`make verify-pte` also exports ExecuTorch Chrome-trace `artifacts/*_memory_profile.json` files for each optimized `.pte`. Separately, `make test` runs 25 unit, adversarial, and 50-seed Drand fuzz tests in Python stdlib with `0.07-0.18 ms` per-schedule verification time.

---

## 3. Technical Architecture

```text
  PyTorch nn.Module / torch.device("meta") Graph
                        |
          torch.export + to_edge()
                        v
    Canonical 64-bit Integer Graph IR (SHA-256)
      - validate_graph_ir() (SSA, Kahn acyclicity, u64 bounds)
      - aligned_nbytes, consumer_ops, 0-consumer multi-output tuples
                        |
        +---------------+---------------+
        v                               v
  Miners (Off-Chain Solvers)      Validators (Stdlib Only, <0.2ms)
  - Multi-topo reordering         - O(|U_dyn|) Roofline/cap fast reject
  - ALNS / CP-SAT / MILP          - Closed-closed [birth, death] sweep-line
  - 2D Best-Fit arena packing     - Bounded LRU VerificationCache
  - Up to K_max=32 Pareto pts     - Integer 4-band WHV + Submodular Greedy
        |                               |
        +----------> Winning Schedule <-+
                        |
   EdgeProgramManager.transform(ReorderPass) + MemoryPlanningPass(2-pool)
                        v
   Runnable ExecuTorch (.pte) Binary + Chrome memory_profile.json
   (Exact non_const_buffer_sizes and max_abs_output_diff == 0.0)
```

### Implemented Modules

1. **Integer Graph IR and Verifier (`tensorplan/ir.py`, `tensorplan/verifier.py`)**
   - `validate_graph_ir()` checks SSA single-writer invariants, dependency acyclicity via Kahn's algorithm, power-of-two alignment, u64 overflow limits, and valid `default_order`.
   - `verify_schedule()` recomputes closed-closed `[birth, death]` lifetimes across transitive view aliases, graph outputs (`alloc_graph_output=True`), and 0-consumer multi-output tuple slots (such as `native_group_norm` `mean` and `rstd`), matching ExecuTorch `verify_storage_reuse(False)`.
   - Fast-reject checks run before the `O(E log E)` sweep-line: SRAM cap `M_SRAM <= B_0`, DRAM cap `M_DRAM <= 1.25 * M_base`, and synchronous Roofline cap `C_roof <= 1.50 * C_base` (with lower-bounded `beta_DRAM` so spilling 100% of activations costs at least `2.00x C_base`).
   - `VerificationCache` validates container types and schedule lengths in `O(1)` before hashing and evicts entries with a bounded LRU cap.

2. **Drand Parametric Graph Pool (`tensorplan/model_graphs.py`)**
   - Drand Quicknet rotates 12 active slots (2 new per epoch, 6-epoch window) across parameterized UNet, multi-camera FPN, and Inception/NAS families, alongside user-submitted graphs.
   - Each draw independently varies per-stage channel counts, per-branch expansion ratios, per-stage FP16/FP32 bitwidths, spatial resolutions, alignment (`16 B` or `64 B`), and SRAM ceiling `B_0`, so precomputed scale-factor tables do not transfer across draws.
   - Each slot is keyed by a domain-separated `instance_id` hashing `(graph_sha256, B_0, M_base, beta_DRAM, align, birth_epoch, slot_index)`.

3. **ExecuTorch 1.6 `.pte` Bridge (`tensorplan/executorch_bridge.py`, `scripts/verify_pte_poc.py`)**
   - `extract_graph_ir_from_edge_gm()` converts a functional Edge FX graph into `GraphIR` while tagging ops with persistent `tp_node_key` metadata across ExecuTorch lowering passes.
   - `apply_fx_topological_reorder()` applies dependency-closed FX node reordering inside `EdgeProgramManager.transform()`.
   - `make_tensorplan_memory_planning_pass()` injects exact 2-pool `(mem_id, mem_offset)` assignments and propagates them across `storage_base` alias chains.
   - `verify_pte_numerical_parity()` loads both `.pte` files with `Verification.InternalConsistency` on single-threaded portable CPU and asserts finite outputs with `max_abs_output_diff == 0.0`.

---

## 4. Bittensor Integration and Incentive Design

TensorPlan targets a unified 256-UID subnet on `bittensor==11.3.8` (native `btcli` v11, `bt.timelock` in `bittensor-core`, Drand CRv4, Etao `0-5%` owner cut).

### Three-Phase Public Timelock Consensus

Validators sync epoch boundaries from Subtensor v423+ state via `subtensor.get_epoch_schedule_state(netuid)` (`SubnetEpochIndex`, `LastEpochBlock`, `PendingEpochAt`). Each 360-block tempo runs in three phases without custom validator-to-validator gossip:

1. **Commit (`offset 0..299`):** Miners submit one 44-byte on-chain commitment via `Commitments.set_commitment`, read strictly at finalized `block_hash(commit_close_block)`. The commitment stores a hiding 12-leaf flat root (16-byte per-instance `leaf_nonce`, up to `K_max = 32` schedules per graph).
2. **Public Timelock Upload (`offset 300..319`, cutoff `drand_round <= R_target - 40`):** Miners encrypt their `<= 512 KiB` reveal bundle using `bt.timelock` (`encrypt_at_round`) to an on-chain-timestamp-anchored Drand round `R_target` (`+420s` / `+140` Quicknet rounds past `commit_close_block`), upload the ciphertext to public content-addressed storage (IPFS/R2), and publish its `ct_hash` pointer. Because the ciphertext is public and immutable, miners cannot selectively withhold reveals from specific validators or serve conflicting payloads.
3. **Decrypt, Verify, and CRv4 Weights (`offset 335..358`):** Validators fetch the Drand signature for `R_target`, call `decrypt_with_signature`, stream-decompress with a `4 MiB` ceiling, verify `flat_commit_root` before parsing schedules, emit exact `u16` CRv4 weights, and write deterministic domain-bound `EpochCheckpoint` snapshots (`Phase-2 Mainnet` adds stake-weighted quorum sync).

### Scoring and Anti-Exploit Mechanics (`tensorplan/scoring.py`)

- **4-Band Weighted Pareto Hypervolume (`WHV`):** Pure-integer hypervolume over `[1.00, 1.50] * C_base x [0, B_0]`. Low-latency bands (`<= 1.05x`) carry `8x` the weight of `1.30-1.50x`.
- **Submodular Greedy Marginal Attribution:** Before running the greedy loop, validators exclude `UID 0`, duplicate/equivocating hotkeys, and hotkeys in cooldown. Within each epoch, miners are credited by marginal `WHV` improvement over the union of `prev_frontier` and reference baseline `F_ref`. Exact integer ties break via post-close Drand hashes rather than `commit_block`, removing commit-latency front-running. Submodularity with `delta_min = 0.2%` and `K_max = 32` ensures splitting a portfolio across Sybil hotkeys cannot increase total payoff.
- **6-Epoch Window and Withhold Slashing:** Holding back schedules to drip-feed across epochs strictly reduces cumulative 6-epoch payout. Committers who fail to reveal receive a 50% cumulative credit slash transferred to `BURN_SENTINEL` (`UID 0`). Because `R_tot` and emission unlock stay unchanged, DDoSing a rival yields `0.00%` gain to the attacker. Offenders also receive an inclusive 1-to-6-epoch cooldown with 50-epoch per-strike decay.
- **Per-Op Simultaneous-Live Lower Bounds and Two-Slope Unlock:** Band lower bounds `M_lb[j]` combine single-tensor and per-op simultaneous-live cuts against a deterministic 5 ms peak-targeted 2-pool reference (`F_ref`). A concave integer unlock curve (`0-8% -> 0-85%`, `8-25% -> 85-100%`) burns `100%` to `UID 0` when miners fail to beat `F_ref`. Final weights compute in fixed-point integer math summing to `65535`, routing burned, slashed, and deregistered shares to `UID 0`.

---

## 5. Commercialization and Sustainability

Clients send weight-free `torch.device("meta")` computation graphs (with optional anonymized node names) and receive verified schedules or `.pte` binaries. No model weights or training data leave the client's environment.

1. **Developer Adoption:** An installable `tensorplan-executorch` `MemoryPlanningPass` package, reproducible `.pte` benchmarks, and a static browser-based 2D SRAM/DRAM timeline viewer built from ExecuTorch `*_memory_profile.json` traces.
2. **B2B Compiler Service (`$2k-$20k/mo`):** Automated CI/CD memory planning for robotics OEMs, edge-AI teams, and RISC-V or custom ASIC vendors recompiling quantized or pruned models against fixed SRAM budgets.
3. **Bittensor Composability:** Direct pairing with SN65 TPN (compressed weights plus TensorPlan packed activations) for full edge deployment.
4. **Post-Hackathon Expansion and Buybacks:** The same integer static-planning IR extends to TVM USMP, MLIR/IREE, custom ASIC backends, and CUDA-Graph/TorchInductor static arenas. B2B API revenue routes into Subtensor EVM `IStakingV2 (0x...0805) addStakeLimit` Alpha buybacks to support Spec-440 emission sustainability.

---

## 6. 5-Week Roadmap

- **Week 1 (Dec 7-13, Completed):** Integer Graph IR and verifier, 4-band WHV and Submodular Greedy scoring engine, parametric Drand graph sampler, 25-test formal/fuzz/adversarial suite (`make test`), end-to-end ExecuTorch `1.6.0` `.pte` bridge (`make verify-pte`, `-20%` to `-40%` SRAM, `max_abs_output_diff == 0.0`, Chrome memory traces across 3 PyTorch models), public GitHub repository, and local Finney Testnet wallet bootstrap (`tp_owner` ready; awaiting Testnet TAO faucet).
- **Week 2 (Dec 14-18):** Implement `bittensor==11.3.8` `validator.py` and `miner.py` with 3-phase public CAS `bt.timelock` reveal, `get_epoch_schedule_state` sync, signed `EpochCheckpoint` persistence, stronger ALNS/CP-SAT miners, and mocked-chain integration tests.
- **Checkpoint #2 (Dec 19-22):** Register and activate live Finney Testnet `netuid` (CRv4, `tempo=360`) running a 24/7 validator, greedy vs ALNS/CP-SAT miners, and 2 adversarial miners (interval-overlap and DRAM-dump) verified at `0.0` weight on-chain.
- **Week 4 (Dec 23-Jan 3):** Build a static HTML/JS Canvas 2D SRAM/DRAM arena and Pareto WHV viewer consuming ExecuTorch `*_memory_profile.json` traces, package `tensorplan-executorch` via `pyproject.toml`, and monitor Testnet stability.
- **Final Week (Jan 4-12):** Clean-machine CPU-only Docker reproduction check (`make test` and `make verify-pte`), 3-week Finney Testnet uptime and convergence report, 3-minute side-by-side demo video (Meta greedy OOM vs TensorPlan `.pte` passing with `max_abs_output_diff == 0.0`), pitch deck, and final submission.
