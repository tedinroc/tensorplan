# TensorPlan

Decentralized verifiable static memory-planning and operator-scheduling compiler subnet for **Meta ExecuTorch (`.pte`)** and explicit-SRAM AI hardware.

Built for the **2026 Bittensor Global Hackathon (Track 1: Build a Subnet)**. See [docs/PROPOSAL.md](docs/PROPOSAL.md) for the full architecture, Bittensor integration spec, and 5-week roadmap.

---

## Quick Start

| Target | Command | Requirements | Result |
|---|---|---|---|
| Core verifier, fuzz & adversarial tests | `make test` | Python 3.11+ stdlib only | `25/25 PASS` (includes 50-seed Drand fuzz sweep; `0.07-0.18 ms` verify) |
| Synthetic multi-branch benchmark | `make benchmark` | Python 3.11+ stdlib only | `-12.5%` to `-22.7%` SRAM at `<=1.05x`; `-25.0%` to `-40.0%` at `<=1.15x` |
| End-to-end ExecuTorch 1.6 `.pte` parity | `make verify-pte` | Docker (`linux/arm64` or `linux/amd64`, CPU-only) | `-20.0%` to `-40.0%` `.pte` SRAM reduction, `max_abs_output_diff == 0.0` |
| Script & bytecode syntax check | `make lint-scripts` | `bash`, `python3` | Checks `scripts/setup_wallets.sh` and compiles all Python modules |
| Finney Testnet wallet bootstrap | `make wallets` | Network access (`bittensor==11.3.8`) | Creates `tp_owner` coldkey + 5 hotkeys via native `btcli` v11 |

---

## ExecuTorch `1.6.0` `.pte` Benchmarks (`make verify-pte`)

Compiled and executed end-to-end inside `Dockerfile.executorch` (`torch==2.15.0`, `executorch==1.6.0`, CPU-only, `64 B` alignment, natural sequential `forward()` order). Each optimized `.pte` asserts byte-exact `non_const_buffer_sizes[1] == verifier.m_dram` and `non_const_buffer_sizes[2] == verifier.m_sram`, runs under `Runtime.get().load_program(..., Verification.InternalConsistency)`, and exports Chrome-trace `artifacts/*_memory_profile.json`.

| PyTorch `nn.Module` | Ops | Meta Default Greedy `.pte` | TensorPlan Low-Latency `.pte` | TensorPlan Tight-SRAM `.pte` | `max_abs_output_diff` |
|---|---:|---:|---:|---:|---:|
| `MultiScaleUNetEdge` (3-scale UNet + GroupNorm, 64x64) | 38 | `2.50 MiB` (`2,621,440 B`) | `2.00 MiB` (`-20.0%` at `1.0425x`, DRAM `256 KiB`) | `1.50 MiB` (`-40.0%` at `1.2977x`, DRAM `1.00 MiB`) | `0.0` |
| `MultiCamFPNEdge` (3-Cam Robotics FPN, 64x64) | 34 | `3.75 MiB` (`3,932,160 B`) | `2.63 MiB` (`-30.0%` at `1.0927x`, DRAM `384 KiB`) | `2.25 MiB` (`-40.0%` at `1.1855x`, DRAM `768 KiB`) | `0.0` |
| `MultiBranchInceptionEdge` (4-Path Inception, 48x48) | 23 | `1.79 MiB` (`1,880,064 B`) | `1.69 MiB` (`-5.88%` at `1.0000x`, `0 B` DRAM) | `1.27 MiB` (`-29.41%` at `1.4809x`, DRAM `864 KiB`) | `0.0` |

---

## Synthetic Multi-Branch DAG Benchmark (`make benchmark`)

Evaluated on natural sequential `default_order` (`0..N-1`) against a deterministic peak-targeted 2-pool greedy reference (`F_ref`) on ATen-structured multi-branch graphs (explicit `cat` buffers, upsamples, `native_group_norm`/`native_batch_norm` 3-tuples, `align=64 B`, `rho_sram=32`, `beta_hw=128`):

| Graph | 1-Pool Greedy (`M_base`) | 0-Spill (`1.00x`) Reorder | Band 1 (`<=1.05x`) `F_ref` -> `ALNS` | Band 2 (`<=1.15x`) `F_ref` -> `ALNS` | Best (`<=1.50x`) `ALNS` | `rho` / Unlock | Verify |
|---|---:|---:|---:|---:|---:|---:|---:|
| `unet2d_diffusion_policy_128` | `8.39 MB` | `8.39 MB` (`0.0%`) | `8.39 -> 7.34 MB` (`-12.5%` vs 1p / `-12.5%` vs `F_ref`) | `7.34 -> 6.29 MB` (`-25.0%` vs 1p / `-14.3%` vs `F_ref`) | `2.36 MB` (`-71.9%`) | `29.0%` (`100.0%`) | `0.18 ms` |
| `multicam_fpn_perception_3cam` | `8.85 MB` | `8.85 MB` (`0.0%`) | `7.08 -> 7.08 MB` (`-20.0%` vs 1p) | `6.19 -> 5.31 MB` (`-40.0%` vs 1p / `-14.3%` vs `F_ref`) | `2.65 MB` (`-70.0%`) | `23.4%` (`98.6%`) | `0.13 ms` |
| `inception_nas_4path_edge` | `6.49 MB` | `5.90 MB` (`-9.1%`) | `6.49 -> 5.01 MB` (`-22.7%` vs 1p / `-22.7%` vs `F_ref`) | `5.01 -> 4.72 MB` (`-27.3%` vs 1p / `-5.9%` vs `F_ref`) | `2.36 MB` (`-63.6%`) | `30.3%` (`100.0%`) | `0.07 ms` |

---

## Verified Protocol & Security Properties (`tests/test_core_and_adversarial.py`, 25 Tests)

- **Closed-closed `[birth, death]` lifetimes:** Rejects in-place overlap and 0-consumer multi-output tuple overlap (`native_group_norm` `mean`/`rstd`), matching ExecuTorch `verify_storage_reuse(False)`.
- **Roofline and DRAM caps:** Fast-rejects schedules exceeding `1.50 * C_base`, `B_0`, or `1.25 * M_base` in `O(|U_dyn|)` before the sweep-line pass.
- **Commit-window and tie-break fairness:** Enforces `[epoch_start, commit_close_block]` bounds and breaks exact WHV ties with post-close Drand hashes rather than `commit_block`.
- **Sybil split-resistance:** Within-epoch Submodular Greedy marginal WHV attribution with `K_max = 32` and `delta_min = 0.2%` ensures splitting a portfolio across hotkeys cannot increase total credit.
- **Whole-portfolio validation and bounded cache:** Any invalid schedule invalidates the hotkey's portfolio for that instance; `VerificationCache` checks container types, lengths, `u64` bounds, and non-`bool` integers in `O(1)` before hashing and applies LRU eviction.
- **Withhold slashing and cooldown:** Non-revealing committers lose 50% of cumulative credits to `BURN_SENTINEL` (`UID 0`) without changing `R_tot` or unlock ratios (0% gain to a DDoS attacker), with 1-to-6-epoch inclusive cooldown and 50-epoch per-strike decay.
- **Exact `u16` weights:** Two-slope integer unlock (`0-8% -> 0-85%`, `8-25% -> 85-100%`) maps cleanly to `uint16` weights summing to `65535`, routing burned, slashed, and deregistered shares to `UID 0`.
- **Non-isomorphic Drand graph pool:** `sample_drand_parametric_graph` varies per-stage channels, branch expansions, and FP16/FP32 bitwidths independently; tested across a 50-seed end-to-end fuzz sweep.
- **Stateful Subtensor v423+ epoch timing and checkpoints:** `compute_epoch_schedule_from_state`, timestamp-anchored `bt.timelock` round calculation, hiding 12-leaf flat commit roots, and order-invariant `EpochCheckpoint` snapshots.
- **Graph IR validation and cut lower bounds:** Upfront `validate_graph_ir()` checks SSA, Kahn acyclicity, and hardware parameters; per-op simultaneous-live cut lower bounds `M_lb[j]` hold across all valid schedules.

---

## Repository Layout

```text
tensorplan/
├── ir.py                  # 64-bit integer GraphIR, validate_graph_ir, Schedule, instance_id
├── verifier.py            # <0.2ms closed-closed 2D sweep-line verifier and LRU VerificationCache
├── scoring.py             # 4-band WHV, Submodular Greedy, 2-slope unlock, v423+ epoch phases, checkpoints
├── solvers.py             # 1-pool greedy, peak-targeted 2-pool F_ref, multi-topo + ALNS joint solver
├── model_graphs.py        # Natural-order UNet/FPN/Inception DAGs and parametric Drand sampler
└── executorch_bridge.py   # Edge FX -> GraphIR extractor, FX reorder pass, 2-pool MemoryPlanningPass, parity check
tests/
└── test_core_and_adversarial.py   # 25 unit, fuzz, and adversarial tests (stdlib only)
scripts/
├── setup_wallets.sh       # Finney Testnet wallet setup (bittensor==11.3.8, native btcli v11)
└── verify_pte_poc.py      # End-to-end ExecuTorch 1.6 .pte export and numerical parity check
docs/
├── PROPOSAL.md            # Checkpoint #1 technical proposal, architecture, and roadmap
└── TESTNET_SETUP.md       # Finney Testnet wallet, faucet, and btcli v11 registration commands
Dockerfile.executorch      # Pinned CPU-only PyTorch 2.15 + ExecuTorch 1.6 image
Makefile                   # test / benchmark / lint-scripts / verify-pte / wallets targets
```
