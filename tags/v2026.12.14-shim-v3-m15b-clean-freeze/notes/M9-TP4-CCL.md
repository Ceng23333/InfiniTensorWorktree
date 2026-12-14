# M9-TP4 — CCL proof + TP4 shim model (2026-12-09, host tj-112)

Stage 1 PASS (ctypes infiniccl ring test on cards 4–7); Stage 2 executed —
eager TP4 Qwen3-8B parity vs native HF: **token match 5/5 pre-fork, first
divergence at step 5 is a documented near-tie (margin 0.125)**; perf gate
NOT met (eager floor, below).

## Stage 1 — ctypes ccl proof (`tests/m9ccl.py`, `tests/m9ccl_probe.py`)

Evidence: `artifacts/m9/tp4_ccl_probe.json`.

**Findings that shape everything (F-M9-9…F-M9-12):**

- **F-M9-9: infiniccl is MPI-parallel on paper but the Mars/HCCL backend is
  NOT reachable through `infinicclInit`.** The C-API `Init` impl exists only
  for the ompi backend (`src/backends/mpi/ompi/impl/init.h`), and
  `backend_device_map.h` marks `kOmpi + kMars` as explicitly
  `std::false_type` — so `infinicclInit` ALWAYS returns
  `infinicclNotSupported (8)` on Mars, even under mpirun (verified: NULL
  argv and real argv, mpirun -np 4, both → rc 8). HCCL itself needs no
  global init, so the binding SKIPS Init entirely.
- **F-M9-10: the correct single-node pattern is the vendor one**
  (`IL/csrc/engine/distributed/communication_group.cpp::initializeCommunicators`):
  ONE process, one thread per device; each thread calls the native runtime
  device setter `infini::rt::runtime::SetDevice(dev)` (exported as mangled
  symbol `_ZN6infini2rt7runtime9SetDeviceEi` from
  `build/prefix/lib/libinfinirt.so`; NO plain C API exists), then
  `infinicclCommInitRank(&comm, world_size, shared_uid, rank)` with the one
  `infinicclGetUniqueId` from rank 0. **`SetDevice` before anything is
  required**: skipping it (torch.cuda.set_device only) makes
  `hcclCommInitRank` fail with `infinicclSystemError (2)` /
  `HCCL socketStartConnect: Connect to 0.0.0.0 failed`
  (probe logs, F-M9-10-hang-signature). `HCCL_SOCKET_IFNAME=lo` does NOT fix
  it — the runtime device is what fixes it.
- **F-M9-11: single-thread sequential issue across the 4 comms cannot
  work** — HCCL `WithStream` synchronizes internally when stream==NULL
  (`backends/ccl/hccl/api.h`), so each call blocks; all 4 ranks must issue
  concurrently. Probe uses 4 threads with lockstep barriers.
- **F-M9-12: `infinicclBroadcast`/`Bcast`/`Gather`/`Scatter`/`AllToAll`/
  `Reduce` are NotSupported on the Mars/HCCL backend** (no impl in the
  InfiniCCL subrepo: only all_gather, all_reduce, reduce_scatter, send, recv,
  comm_init_rank/destroy, get_unique_id). TP4 uses AllReduce + AllGather
  only — sufficient.

### Ring results (cards 4–7, 4096 elems)

| test | result |
|---|---|
| CommInitRank ×4, single process | PASS, CommDestroy all `infinicclSuccess` |
| AllReduce(sum) f32 | **bitwise == golden** on all ranks |
| AllReduce(sum) bf16 | **bitwise == golden** on all ranks |
| AllGather f32 | bitwise == golden (rank-major concat) |
| ReduceScatter(sum) f32 | bitwise == golden |
| Broadcast f32 | rc 8 NotSupported (F-M9-12, expected) |
| latency AllReduce 4096 bf16 | **~36 µs/iter** per rank (200 lockstep iters, still bitwise-correct after) |

Re-run: `$PY tests/m9ccl_probe.py` (no mpirun; cards 4–7 only).

## Stage 2 — TP4 eager Qwen3-8B (`vendored_vllm/m9_tp4_model.py`,
`tests/m9_tp4_eager.py`)

Evidence: `artifacts/m9/tp4_eager_8b.json` (16 tok),
`artifacts/m9/tp4_eager_8b_32.json` (32 tok, deterministic — identical token
stream across runs).

Sharding (36L, H=32, KV=8, HD=128): per rank 8 q heads / 2 kv heads;
q/k/v/gate/up column-parallel (weight dim0 slices), o/down row-parallel
(partial + **AllReduce**), embedding replicated, lm_head vocab-parallel
(partial logits + **AllGather**), norms/rope fp32 replicated. Collectives via
`tests/m9ccl.py` on raw torch data_ptrs, NULL stream (HCCL syncs inside),
one thread per card 4–7. Weights loaded per rank from safetensors via the
`model.safetensors.index.json` weight map.

### Gates

| gate | result |
|---|---|
| parity vs native HF (eager, card 4, greedy) | match steps 0–4 (` Paris. The capital of France is` fork point), **diverge at step 5**: HF → ` France` (9625), TP4 → ` Italy` (15344) with **9625 as TP4's top-2 at logit margin 0.125** — literal near-tie (F-M5a-2 class), not a wiring error. After the fork TP4 produces its own coherent stream ` Paris. The capital of Italy is Rome. The capital of Spain is Madrid.`; deterministic across runs. |
| ms/tok TP4 eager | **~238–250 ms/tok** (wall, 16/32 tok) vs captured refs 51.9 @0.6B / 66.2 @8B — **FAIL** (expected: pure eager, 72 blocking collectives/step + ~290 small torch launches/step; the P3 captured path exists precisely to amortize this; TP4 captured is a later stage) |
| per-card memory | **4.7–4.8 GB/rank** vs ~16 GB single-card 8B bf16 (~3.4× saving) |

### Near-tie log

step 5 TP4 top-5: ` Italy`(15344) margin-to-#2 0.125, ` France`(9625),
9856, ` The`, ` Spain`. The reference token is TP4's #2 within bf16 noise —
same literal near-tie class as M9-P3 gm83 p0 (margin 0.0–0.0625).

### Design notes for the later paged-KV TP4 stage (not attempted)

- Per-rank paged pool + per-rank block tables; block tables are host-side
  state (F-M9-5 standing rule) — identical per rank, so replicate the table,
  append per rank locally (KV is per-rank shards, no CCL traffic for KV).
- Attention stays eager per F-M9-5 (GEMM kernel-selection sensitivity);
  capture only the ln/proj/mlp segments per rank as P3 does.
- Collectives must stay out of captured segments (NULL-stream HCCL syncs
  inside; would serialize the graph). o_proj/down AllReduce + logits
  AllGather run eagerly between segment replays, one `_ictx.sync_stream()`
  per device before each collective (F-M8-P1-8).

## Files

- `tests/m9ccl.py` — ctypes binding (Init-skip, GetUniqueId, CommInitRank/
  All, AllReduce, AllGather, ReduceScatter, Broadcast, CommDestroy, enums,
  result-to-string)
- `tests/m9ccl_probe.py` — Stage-1 ring probe (cards 4–7)
- `vendored_vllm/m9_tp4_model.py` (copy of `tests/m9_tp4_model.py`) — TP4
  shard loader + eager forward
- `tests/m9_tp4_eager.py` — Stage-2 runner (parity + perf + memory)
- No existing files modified; no `.bak-tp4` needed.

## Re-run commands

```
ssh tj-112 "set -a; source $W/../env_v3.sh; set +a; cd $V && $PY tests/m9ccl_probe.py"
ssh tj-112 "set -a; source .../env_v3.sh; set +a; cd $V && $PY tests/m9_tp4_eager.py --max-new 16 [--model /private/zenghua/Qwen3-8B]"
```

## Blockers / risks

- none hard: Stage 1 fully green; Stage 2 parity is a documented near-tie.
- ms/tok gate requires the TP4 captured decoder (next stage) — eager cannot
  approach 66.2.

---
# Stage 3 addendum (2026-12-09) — see notes/M9-TP4-RESULT.md
Captured TP4 (torch CUDA graphs + eager collectives): gate (a) bitwise vs TP4-eager (32/32), gate (b) same near-tie as Stage 2 (fork at 5, margin 0.125), gate (c) 200.6 ms/tok vs 283 eager = only 1.4x (F-M9-14: capture works on rank 0 only; ranks 1-3 fall back eager). F-M9-13 capture state process-wide; F-M9-15 ic recording multi-device ATU/Xnack fault. Full details: notes/M9-TP4-RESULT.md.

---
# Stage 3b addendum (2026-12-09) — subprocess captured decoder + guest-pybind transport
All 4 ranks capture (per-process isolation defeats F-M9-13/14). Gates: near-tie-parity vs TP4-eager (fork at 1, margin 0.5 logits; cross-process HCCL reduction order differs from in-process comms), 60.5-78.5 ms/tok vs 200.6/283.2 (run1 beats the 66.2 single-card captured ref), 4.7 GB/rank. Findings F-M9-16 (uid 4108-byte blob + HCCL_SOCKET_IFNAME=interface-name), F-M9-17 (pybind GIL release required), F-M9-18 (context::setDevice thread-unsafety; lock-serialized op launches), F-M9-19 (atomic token-file publish), F-M9-20 (capture-safe collectives require ic-owned buffers — the in-graph-collectives route). Full details: notes/M9-TP4-DIST-RESULT.md.
