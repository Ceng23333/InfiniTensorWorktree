# P5 TP4 FEASIBILITY — revised after design check (2026-12-09, tj-112)

Supersedes the initial "NO-GO" read. The design is confirmed as suspected:
**collectives live in infiniccl**, surfaced as infinicore C++ ops.

## Facts (all verified on pod)

1. `IL/csrc/engine/distributed/communication_group.{hpp,cpp}` is a thin wrapper
   over `<infiniccl/infiniccl.h>` (`infinicclCommInitRank`, `infinicclComm_t`,
   `infinicclUniqueId`, `infinicclRedOp_t`).
2. infiniccl is a **pinned IC subrepo** — `lineage/v2026.11.03-qy-lmhead-tp-nccl.env`
   carries `PIN_IC_INFINICCL=960ecca6…` (precedent: a prior TP/nccl lmhead
   snapshot exists and pins a known-good infiniccl).
3. **infinicore C++ already exposes the collectives as ops**
   (`csrc/infinicore/include/infinicore/ops/distributed/`):
   - `allgather / allgather_ / allgatherv(_many)` — (input, world_size|split_sizes, comm)
   - `allreduce / allreduce_` — (input, infinicclRedOp_t, comm)
   - `reduce_scatter`, `send_recv`
   - AllGather/AllReduce are `graph::GraphOperator`s with an explicit
     `is_device_graph_capture_safe()` flag — i.e. the design anticipates
     captured-graph TP.
4. **The only gap is python-binding exposure**: `_infinicore` exports none of
   these, no `infinicore.distributed` module, `dir(infinicore)` has no
   dist/comm symbols. The ops are namespace-C++ (`infinicore::op::distributed`),
   not a ctypes-friendly surface.

## Revised P5 verdict

Shim-tier TP4 = **GO pending a small vendor binding patch**: expose in
`_infinicore` (a) comm init (`infinicclCommInitRank` / unique-id exchange),
(b) `allgather`, `allreduce`, `reduce_scatter`, `send_recv` as python ops,
(c) ideally the capture-safety flag. No new vendor capability is required —
the C++ design is already in place and pinned in lineage. This folds into the
same ticket channel as #1 (binding exposure class, like `linear_packed`).

Path after the patch (shim-tier TP4 sketch): vendored vLLM TP components
(QKVParallelLinear/RowParallelLinear) re-pointed at the exposed ic collectives;
per-rank model shards; IL paged pool per rank with the shim pool bound first
(F-M8-P1-6); gates = G-M8-5 (logits parity vs single card + per-rank
block-table consistency). Est. shim-side effort after patch: the L4-class
segment work is already done — the delta is sharding + collectives in the
vendored model.

## Ticket text (folds into the #1 vendor ticket)

"Expose infinicore op::distributed (allgather/allreduce/reduce_scatter/
send_recv) + infinicclCommInitRank in the infinicore python binding. The C++
ops exist (csrc/infinicore/{include,src}/ops/distributed), are
graph-capture-aware, and are backed by the pinned infiniccl subrepo
(lineage precedent v2026.11.03-qy-lmhead-tp-nccl). Needed for shim-tier TP4
(G-M8-5) — currently unreachable from python (zero distributed symbols in
_infinicore)."

## UPDATE 2026-12-09 (later same day): UNBLOCKED WITHOUT the binding patch

`libinfiniccl.so` exports a full nccl-style **C API** (stable, unmangled) —
`infinicclCommInitRank/CommInitAll`, `AllReduce`, `AllGather`, `ReduceScatter`,
`Send/Recv` — callable directly via ctypes. The pybind patch is therefore
OPTIONAL (comfort/long-term), not a prerequisite. Evidence: ctypes binding
`tests/m9ccl.py` + probe `tests/m9ccl_probe.py` on mars:4..7 —
AllReduce(f32/bf16), AllGather, ReduceScatter **bitwise vs golden**,
~36 µs AllReduce of 4096 bf16 (`artifacts/m9/tp4_ccl_probe.json`).

Operational findings (details in notes/M9-TP4-CCL.md):
- F-M9-9: skip `infinicclInit` (ompi-only impl; NotSupported under Mars/HCCL).
- F-M9-10: call `infini::rt::runtime::SetDevice(dev)` (mangled symbol from
  libinfinirt.so, no C API) before CommInitRank — torch device setup alone
  fails HCCL socket connect.
- F-M9-12: no Broadcast/Gather/Scatter/AllToAll on Mars/HCCL — TP4 needs only
  AllReduce + AllGather; fine.

Stage 2 (TP4 eager Qwen3-8B, cards 4–7, `vendored_vllm/m9_tp4_model.py` +
`tests/m9_tp4_eager.py`): greedy parity vs native HF steps 0–4 then a
deterministic near-tie fork (step 5, margin 0.125, ` France` present as #2 —
F-M5a-2 class); coherent post-fork text; ~238–250 ms/tok pure eager (72
blocking collectives + ~290 small launches/step — capture is the next stage);
4.7–4.8 GB/rank vs ~16 GB single-card (3.4×).

Remaining for full G-M8-5: captured TP4 decoder (segment structure of
m9_captured_paged per-rank + collectives), then per-rank paged pools +
block-table consistency check.
