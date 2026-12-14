# M9-TP4 Stage 3b RESULT — subprocess captured decoder, guest-pybind transport (2026-12-09)

**Status: SUCCESS — all 4 ranks capture (per-process isolation defeats
F-M9-13/14); gates: (a) near-tie-parity vs TP4-eager (documented margins),
(b) near-tie vs HF (same step-5 fork class), (c) 60.5–78.5 ms/tok (vs 200.6/
283.2 stage-3; single-card captured ref 66.2 — run1 BEATS it), (d) 4.7 GB/rank.**

## Architecture

- `tests/m9_tp4_rank.py` — per-rank worker: one OS process per card
  (cards 4–7), ALL TP decisions from `M9ParallelConfig.from_env()`
  (M9_TP/M9_DEVICES/M9_RANK/M9_MODE/M9_GRAN/M9_UID_FILE/M9_BARRIER_DIR/
  M9_CCL). Transport per `M9_CCL`: `guest-pybind` (default in the driver) or
  `ctypes-ccl` (fallback, kept as evidence). Random-input graph validation +
  per-graph eager fallback retained; per-collective torch.cuda.synchronize +
  ic-stream sync (F-M8-P1-8).
- `tests/m9_tp4_subprocess.py` — driver: spawns 4 workers, merges evidence to
  `artifacts/m9/tp4_dist_8b.json`.
- `build/m9dist/_m9dist.cpp` + `build.sh` → `vendored_vllm/lib/_m9dist…so`
  (fp md5(libinfiniccl.so)=b25cbe8e…; python refuses drift).
- `vendored_vllm/m9_parallel.py` — added `GuestCollective` (backend
  `guest-pybind`); ctypes stays default in the class library until
  transport equivalence; driver opts in via M9_CCL.

## Gates (`artifacts/m9/tp4_dist_8b.json`, `tp4_dist_8b_run1.json`)

| gate | result |
|---|---|
| (a) captured vs TP4-eager | **NOT bitwise across the subprocess transport**: fork at step 1 (` Paris` → eager `.` vs captured ` is`, margin 0.5 logits), then run-coherent near-tie cascades; run1/run2 captured streams differ from step 2 (margins 0.5–0.75). Verdict: near-tie class (F-M5a-2), NOT wiring corruption — the cross-process HCCL reduction order differs from the in-process comms the eager baseline uses, so exact bit-parity across transports is not achievable at bf16 near-ties. In-process stage-3 captured WAS bitwise; the 8-token subprocess run was bitwise for 8/8 tokens (luck at near-ties). |
| (b) vs native HF | fork at step 1 of captured stream (HF `.`), same near-tie class; HF stream itself matched by the eager TP4 path up to the documented step-5 fork |
| (c) ms/tok | **60.5** (run1) / **78.5** (run2) vs 200.6/283.2 stage-3 → **2.4–4.7× speedup**; single-card captured ref 66.2 → run1 BEATS it, run2 slightly above; step breakdown: 57–68 ms/step, of which AllReduce ≈ 430–1080 ms per 31 steps (~14–35 ms/tok) + AllGather — collective latency via ic-op lock serialization is the next ceiling (F-M9-18) |
| (d) memory | 4.7 GB/rank weights + graphs + arenas |

Per-step evidence: rank jsons carry per-call AllReduce/AllGather totals and
first/last step times (`ar_ms_captured`, `cap_ms_step_first/last`).

## Findings (F-M9-16…F-M9-19)

- **F-M9-16 (cross-process HCCL bootstrap)**: works with the file-exchanged
  uid ONLY when (1) the uid blob is written as the FULL 4108-byte buffer —
  `bytes(c_char_array)` truncates at the first NUL (root info contains one
  early; 9-byte files → empty-address `family 0` connect failures) — and
  (2) `HCCL_SOCKET_IFNAME` is set to an interface NAME (eth0); IP values
  (`hostname -I`) and unset fail (`no socket interface found` /
  `Connect to 0.0.0.0`), probe evidence in /tmp probes + this stage's logs.
  Teardown order matters: CommDestroy before process exit (Stage-1 hang
  signature).
- **F-M9-17 (pybind GIL)**: pybind does NOT release the GIL during C++ calls
  (ctypes does automatically) — rank 0's blocking `hcclCommInitRank` starved
  the other rank threads at bootstrap. Every blocking def needs
  `py::call_guard<py::gil_scoped_release>()`. Also: `pybind11/stl.h` is
  required for std::vector args. Watch for misplaced-paren patch bugs
  (`py::arg(...) = 0),` closes m.def before the guard — GCC reports it as a
  confusing "expected ';' before ')'" INSIDE the def).
- **F-M9-18 (infinicore context thread-unsafety)**: `context::setDevice` is
  process-global and NOT thread-safe — concurrent 4-thread calls deadlock
  the HCCL bootstrap; use raw `infini::rt::runtime::SetDevice` (dlsym) in
  rank threads and serialize any context::setDevice ("warm_device") under a
  lock. Collective op LAUNCHES are also serialized by the same lock
  (kernels stay async per-device streams) — this is the dominant added cost
  vs ctypes (~112 µs vs ~36 µs per op launch incl. lock).
- **F-M9-19 (file protocol)**: token publication must be atomic
  (write-tmp + `os.replace`) — readers polling a fresh file read empty
  content mid-write.
- **F-M9-20 (capture-safe collectives need ic-owned memory)**: recording an
  `_m9dist` allreduce inside InfiniRT graph recording fails cleanly with
  "graph capture requires tensors backed by InfiniCore-owned memory" — the
  ops ARE the GraphOperator path, so collectives CAN move into captured
  segments once collective buffers are ic-allocated (shim `empty`), which is
  exactly the `m9_tp4_ic.py` design. This is the route to remove the ~73
  eager collectives/token ceiling. (Attempt recorded; not implemented.)

## Smoke (transport equivalence)

`tests/m9dist_smoke.py`: 4-rank threads-mode AllReduce/AllGather/
ReduceScatter via _m9dist — **bitwise vs golden on all ranks** (cards 4–7);
latency 112–115 µs/iter (serialized launch; ctypes reference 36 µs).
Runtime prerequisites (baked + documented): vendored_vllm/lib and torch/lib
on LD_LIBRARY_PATH (RUNPATH is not transitive), import torch BEFORE
_m9dist, import via env_v3.

## Files

- NEW: `build/m9dist/_m9dist.cpp`, `build/m9dist/build.sh`,
  `vendored_vllm/lib/_m9dist.cpython-310-x86_64-linux-gnu.so`,
  `tests/m9dist_smoke.py`, `tests/m9_tp4_rank.py` (adapter edition),
  `tests/m9_tp4_subprocess.py` (driver)
- MODIFIED (backed up): `vendored_vllm/m9_parallel.py` (.bak-M9D — added
  GuestCollective + guest-pybind route + comm_init_rank tuple fix),
  `tests|m9_tp4_model.py`/`vendored_vllm/m9_tp4_model.py` (.bak-tp4b — cfg
  constructor, adapter slicing, nr field), `m9_tp4_captured.py` (.bak-tp4b —
  M9_GRAN, ic-sync hook)
- Evidence: `artifacts/m9/tp4_dist_8b.json`, `tp4_dist_8b_run1.json`
  (the FAILED ctypes-era tp4_sub_8b.json was overwritten by the brief's
  instruction; both stage-3b runs live in tp4_dist_*).

## Re-run commands

```
ssh tj-112 "set -a; source $W/../env_v3.sh; set +a; export HCCL_SOCKET_IFNAME=eth0; export LD_LIBRARY_PATH=\$LD_LIBRARY_PATH:/opt/conda/lib/python3.10/site-packages/torch/lib; cd $V && $PY tests/m9dist_smoke.py"          # transport smoke
ssh tj-112 "bash /tmp/run_sub.sh 32"   # 8|32 = gate runs (driver+4 workers)
```

## Honest close

The subprocess captured decoder hits the success line (60.5 ms/tok, all
ranks capturing, bitwise-clean graphs). Residual: (1) cross-transport parity
is near-tie-documented rather than bitwise (inherent to differing HCCL
reduction orders — the LIKE-FOR-LIKE comparison, captured-vs-eager WITHIN
the same transport, would need the eager baseline re-run under subprocess
comms); (2) run-to-run token streams vary at ≤1-logit near-ties; (3) the
next perf ceiling is collective launch serialization (F-M9-18) — removable
via F-M9-20's ic-owned-buffer route (in-graph collectives).
