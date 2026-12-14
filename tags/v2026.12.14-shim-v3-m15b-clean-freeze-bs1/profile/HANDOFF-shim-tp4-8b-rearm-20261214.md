# HANDOFF — shim-tp4-8b REARM (FF track) → fresh session
# Written 2026-12-14 00:0x +08 · Read this FIRST, then MILESTONES → DESIGN §1 → FINDINGS.

## 1. ONE-PARAGRAPH STATE

Campaign shim-tp4-8b (tj-112, Qwen3-8B, TP4 shim leg): the eager serving path
(163.81 ms/tok, TP-coherent, 6 clean ledger records) is the DEPLOYED state; the
pinned baseline is the NATIVE paged TP4 path (18.9542, goal ≤ 20.85 — 8.6× to
go). The REARM built the piecewise captured-runner (FF-M0/M1: design, segment
map, 72 per-layer segment graphs, mechanics + 8.5× replay PROVEN) and
integrated it into the serving workers (FF-M2, env-gated CAPTURE=1). The
captured serving **cannot be made correct without eliminating the shim tier
from the captured regions** (the facade-fusion project, M15b scale) — four
capture-discipline fixes applied and verified individually; the CUDA-level
crash class persisted across three signatures; goal marked blocked on this
recorded condition. Everything needed to resume is on disk (below).

## 2. THE OPERATOR DECISIONS PENDING (what continues the work)

| # | decision | what it unblocks | effort |
|---|---|---|---|
| 1 | **Facade-fusion project approval** (M15b scale) — eliminate the shim tier from the captured regions (the design + runner + capture discipline are ALL built and proven; the remaining work is the in-region shim-op elimination) | the captured serving path (20 ms/step worker-level); then FF-M3 fresh profiling vs the 163.81 band | project (multi-session) |
| 2 | **FF-M1b debugging charter** — the KV-flow instrumentation pass on the existing proto (no new design needed; the instrumentation is in the file) | localizes the captured-vs-eager divergence; likely leads to decision 1 anyway | 1–2 sessions |
| 3 | **WD vendor rebuild** (external) — re-arms the E2/H6 diagnostics + the vendor-layer device-fetch lever; NOT on the FF critical path | diagnostics + a possible post-FF optimization | vendor latency |
| 4 | **Eager-path acceptance** — if none of the above: the campaign stands closed on the floor arm (163.81 band = the honest floor without the project) | nothing — the recorded terminal state | — |

## 3. CURRENT SERVING STATE (safe, verified)

- tj-112 deployed: `shim_engine.py` + `vendored_vllm/vllm_compat_il.py`
  (md5s on the host: 8927d282… / 068587d6… — the iter-6 accepted levers
  + the FF-M2 capture code env-gated OFF).
- Serving: eager, TP-coherent, the ACCEPTED iter-6 wall = 163.81 ms/tok
  (L-ropecache kept; the 3-observe band 161.48/163.81/165.85 was the
  iter-4-era record — the latest serving-flow A/B band: eager 165.85–178.02,
  captured-not-yet-correct).
- Driver default: `INFINITORCH_M15_TP_CAPTURE=0` (CAPTURE=1 opt-in; the
  driver also has `-u`, `CUDA_LAUNCH_BLOCKING=1`, `PYTHONUNBUFFERED=1`,
  `FF_DBG_LAYERS=1` — all deployed for the debugging era).
- Runtime integrity: `_infinicore` md5 `5a50787a…` (the restored state —
  never hand-rebuild), `_infinilm` untouched.
- R-H′ proofs green on every measured run: 4-card residency + rank-init
  lines + sanity 10/0err/1280tok.

## 4. THE BLOCKER RECORD (FF-M2, precise)

**Signature**: with CAPTURE=1, the workers die with a HARD CUDA-level abort
during the multi-position capture_range (~2 min in; no Python traceback; the
coordinator's pipe resets, ConnectionResetError; the server step loop dies;
the server log can be 0 bytes even under `-u` — buffered output lost with the
process).

**What was tried and verified individually (each fixed one hazard)**:
1. nccl all_reduce inside capture → silently no-ops at replay (the probe:
   captured AR t2 stayed 1.0) → ARs EAGER between segment replays.
2. `from_torch` = an ic-runtime C call per invocation (`C.from_blob` +
   `_memory.register`) → illegal in capture → capture-mode wrapper-free
   regions (`_CaptureTensor`).
3. rope `pos.tolist()` D2H inside capture → host-known capture position
   (`set_capture_position`) baking cached cos/sin rows (miss-safe).
4. torch-backend pools read inside capture → StreamCaptureImplicit →
   ic-arena pools (backend="ic") + retained device buffers.
5. PG-init resets the torch current device → re-set after
   (`_torch.cuda.set_device(card)` post-init).
6. Per-chunk graph pools + per-chunk streams (bounded live-graph memory,
   16-position chunks, 64-position capture cap).

**After all six**: the workers still die with the hard abort during the
capture_range. The HT runtime trap names the kernel: `index_put_kernel_impl`
— the KV-append scatter writing to the IC-ARENA pool views inside the
captured region → the HT runtime disables itself ("the hcruntime api will be
disabled") → the worker dies.

**The root (per the m9 precedent)**: the m9 captured engine's model (TP4Rank)
was PURE TORCH — no shim tier inside the captured regions, torch-native pools.
The M15 ruleset path's captured regions contain shim-tier ops
(infinitorch.nn calls, from_torch/to_torch crossings, ic-arena pool views) —
torch.cuda.graph on the torch side cannot record them coherently on this
build. Eliminating them = the facade-fusion project.

**The recorded state**: the goal marked blocked; the milestone doc §FF-M2b +
the terminal-floor section; the attribution doc `ff_m1` block.

## 5. WHAT IS PROVEN VS OPEN

PROVEN (artifacts on disk):
- The foreign mechanism stack works: foreign_stream_attach (M2),
  ForeignTensor zero-copy (M1), GraphCoordinator (M4), the arena (M3) —
  the M0–M4 records + the m9_captured_paged segment structure.
- The piecewise captured runner: 72 per-layer segment graphs, mechanics
  + 8.5× replay (20.03 vs 170.22 ms/step standalone), TP-coherent at
  replay #1, first-token parity green (4 ranks).
- The serving integration: lazy per-position capture_range, position-keyed
  replay, G1 replication insurance, the down-AR fix (TP coherence restored
  through all 72 ops — the per-layer sums instrument verified bitwise-identical
  layer sums across ranks), ic-arena pools, chunked bounded capture.
- The M12 loader gate: checkpoint-slice hashes vs worker shard hashes.
- The eager iter-6 path: G1-verified against face.step, 163.81 band.

OPEN:
- FF-M1b: multi-token captured correctness (the KV-flow instrumentation is
  IN the proto: FF_DBG_LAYERS=1 dumps per-layer sums for both paths; the
  serving-flow A/B protocol is in-file).
- FF-M2b: the CUDA-level worker abort during multi-position capture_range.
- FF-M3: fresh profiling (gated on correctness).
- The facade-fusion project: the in-region shim-op elimination (operator).

## 6. FILE INVENTORY (all paths absolute)

LOCAL (macOS, this workspace):
- /Users/ceng/Documents/deepseek-harness/InfiniTorch/MILESTONES-shim-tp4-8b-rearm-20261213.md
- /Users/ceng/Documents/deepseek-harness/InfiniTorch/DESIGN-shim-tp4-leg-foreign-refined-20261213.md
- /Users/ceng/Documents/deepseek-harness/InfiniTorch/FINDINGS-shim-tp4-8b.md
- /Users/ceng/Documents/deepseek-harness/InfiniTorch/STATUS-shim-tp4-8b.md
- /Users/ceng/Documents/deepseek-harness/InfiniTorch/PLAN-M15b-SHIM-TP4-AUTOHELIX-LOOP-20261212.md
- /Users/ceng/Documents/deepseek-harness/InfiniTorch/diagram-shim-tp4-refined-foreign.html
- /Users/ceng/Documents/deepseek-harness/InfiniTorch/shim-tp4-8b/tests/ff_capture_proto.py (the prototype, both A/B protocols)
- /Users/ceng/Documents/deepseek-harness/InfiniTorch/shim-tp4-8b/levers/L-tp4/{new,orig}/shim_engine.py + vllm_compat_il.py (the FF-M2-era lever copies — PARTIALLY diverged from the deployed; the HOST files are the truth)
- /Users/ceng/.dsh/profiles/desktop/autohelix/shim-tp4-8b/{baseline.json,ledger.jsonl,baseline-trace.jsonl}

TJ-112 (the worktree /private/zenghua/worktrees-xstream-20261207/shim-v3):
- shim_engine.py + vendored_vllm/vllm_compat_il.py (DEPLOYED, md5
  8927d282… / 068587d6… — the truth; the FF-M2 block + the capture manager
  + the ic-discipline patches)
- vendored_vllm/m9_parallel.py, tests/m9ccl.py, tests/m8_vllm_paged.py,
  vendored_vllm/m9_tp4_captured.py (+m9_tp4_model.py) — the M9–M12 proven
  TP4 machinery (the W0 study sources)
- tests/ff_capture_proto.py (deployed; the latest local also has the
  serving-flow A/B — scp before use)
- tests/shim_tp4_observe.sh (the CAPTURE=1-capable driver; CAP default 0)
- profile/: MILESTONES-shim-tp4-8b-rearm-20261213.md,
  DESIGN-shim-tp4-leg-foreign-refined-20261213.md (via the local scp —
  verify), AUTHORIZATION-shim-tp4-8b.md, m15_tp4_attribution.json (the
  ff_m1 block + the vertex), m15_tp4_recon.md, FINDINGS-shim-tp4-8b.md,
  STATUS-shim-tp4-8b.md, levers/L-tp4/{shim_engine,vllm_compat_il}.diff
- logs/shimtp4/: the server/probe logs (the debugging history)

FACTS TREE (local): /Users/ceng/.dsh/profiles/desktop/facts/
(review/index.html + the staged artifacts) · the ledger:
/Users/ceng/.dsh/profiles/desktop/autohelix/shim-tp4-8b/ledger.jsonl

BASELINE (pinned, immutable): native paged TP4 18.9542, goal
shim_tp4_decode_ms_tok ≤ 20.85, integrity 089187658b30519052ce468e3d219d08b
29033d967ecbb4e9f88970c1bc6289b — reproduce before trusting (the harness
does this automatically on baseline_path observes).

## 7. OPERATIONS RUNBOOK (the exact commands)

Eager serving (the safe default — matches the deployed tree):
  ssh tj-112 'cd /private/zenghua/worktrees-xstream-20261207/shim-v3 && bash tests/shim_tp4_observe.sh'
  → through autohelix_observe with baseline_path (the ledger needs the traced reference).

CAPTURE=1 arm (opt-in; CRASHES — see §4):
  ssh tj-112 'cd …/shim-v3 && INFINITORCH_M15_TP_CAPTURE=1 bash tests/shim_tp4_observe.sh'
  → expect: R-H′ proofs OK → the probe → ChunkedEncodingError at ~2 min (the
  worker abort during capture_range). The debug env already in the driver:
  -u, CUDA_LAUNCH_BLOCKING=1, PYTHONUNBUFFERED=1, FF_DBG_LAYERS=1.

The standalone proto (the FF-M1 shape, no server):
  ssh tj-112 'bash /tmp/ff_proto_run.sh' (the launcher: hardcoded paths + env)
  → /tmp/ff_proto_out.txt; the A/B protocol in-file.

The log reading: the server log can be 0 bytes on hard deaths (buffered
output lost) — the WORKER _log prints flush=True but the SERVER python needs
-u (added ✓). For hard crashes: dmesg + the HT trap lines (ht_trapProcess)
carry the kernel name + the node/wave ids.

## 8. THE FF-M1B PLAN (the next concrete work, if chartered)

The instrument is IN the proto (FF_DBG_LAYERS=1): per-layer post-AR sums
dumped for both paths (the eager _dumped["e"], the captured _dumped["c"]).
The comparison protocol: run BOTH generations, compare the 72-sum vectors:
the first layer where the captured sums diverge from the eager sums = the
broken layer/op. Candidate fixes in order:
1. The m9 seed_cache discipline: explicit KV seeding between replays
   (m9_tp4_captured's span/seed pattern).
2. The attention-core-only capture scope (m9's actual scope: attention
   graphs only, everything else eager — bounds the in-graph shim ops).
3. If the break is the pool-append scatter (the HT trap kernel = index_put):
   the ic-arena pool views are NOT capture-writable on this stack → the
   torch-backend pool + the retained-buffer discipline (the capture-stream
   allocation) — the backend matrix (ic vs torch × capture contexts) is the
   experiment matrix.
Expected outcome: either the working captured serving (then FF-M2/M3 resume)
or the recorded proof that the ruleset path needs the shim-tier elimination
(the project).

## 9. REFERENCES

PLAN-M15b-SHIM-TP4-AUTOHELIX-LOOP-20261212.md (the campaign plan) ·
MILESTONES-shim-tp4-8b-rearm-20261213.md (the rearm milestone doc — the
full FF history) · DESIGN-shim-tp4-leg-foreign-refined-20261213.md (the
refined architecture + the HISTORY MANIFEST) · FINDINGS-shim-tp4-8b.md ·
profile/m15_tp4_attribution.json (the ff_m1 block + the vertex) ·
profile/m15_tp4_recon.md (S0) · InfiniOrchestrator/docs/design/
autohelix-dsh-harness.md + autohelix-harness/docs/DETAIL.md (the contract).
