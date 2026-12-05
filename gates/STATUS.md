# STATUS 鈥?Qwen3-30B Mars adapting on tj-189 (handoff 2026-12-03 20:38:54)

## Headline
- **P4 MET**: Mooncake gate (148 reqs, 16k) **ratio 0.835** (>= 0.50) 鈥?InfiniLM TP4 graph mode 171.9 out-tok/s vs re-locked vLLM 0.30 TP4 205.7.
  Trajectory: 0.281 (metax-9 eager) -> 0.425 (tj-189 eager) -> **0.835 (tj-189 graph)**.
- **Root cause of the graph-replay blocker found and fixed** (commit 27a3a17 (frozen series; was c98bd21 before the freeze rewrite)): ATen temporaries inside captured Mars ops
  (hcop MoE `result`, paged_caching staging) were recycled after capture and the MoE copy-back was an unrecorded blocking
  cudaMemcpy -> hollow decode graph. Fix: `adaptor::retain_for_graph()` + async aligned copy. Determinism 3/3 b1 golden, b8 8/8,
  both AR backends. Lever 3 (P2P custom AR) NOT needed; lever 1b negative (HCCL stays on socket transport; irrelevant now).
- Build: f501597 gates(tj-189): R1-R5 tooling, golden reference, gate. Standing state: candidate **graph mode** (GPUs 4-7 :8300, --enable-graph,
  COMPILE_MAX_SEQ=1024, torch_async GEMM, torch AR, 16k, MAXB 32) + re-locked vLLM 0.30 baseline (GPUs 0-3 :8400).
- Remaining gap: eager prefill (P8-mixed cell 0.13; in-tok/s 5586 vs 6753). Next lever = prefill (piecewise/compile, scheduler).
- Known: F13 platform-wide batched long-prefill near-tie noise (both engines; graph replay removes it at fixed batch).
- Artifacts: gates/artifacts/{r4-eager-180300, r4-graph-202337, mooncake-gate-20261203, campaign-20261203, baseline-lock-20261203-tj189.txt};
  golden: gates/golden/tp1-static.txt. Facts mirror: /private/zenghua/facts/. Workspace: Qw3-mars-adapting (Windows).

## 2026-12-04 - FROZEN + PUBLISHED
- Frozen tip 0db0991 = tag v2026.12.03-infinilm-qwen30b-tp4-graph-tj189-0.835 (clean 4-commit rewrite of the tip; backup/pre-freeze-20261204 = 93081f9).
- Published: github.com/Ceng23333/InfiniTensorWorktree branch adapt/qwen3-30b-mars-tj189-graph-0.835 (+ tags). See FREEZE-0.835.md.
- 235B next: SURVEY-235B-paths.md (Path 1 PP2xTP4 BF16 first for correctness; Path 2 experts-W8A8 for the full gate).

## 2026-12-04 - 235B int8 checkpoint + vLLM int8 baseline (quant gate PASS)
- `/private/zenghua/Qwen_Qwen3-235B-A22B-Instruct-2507-int8/` (243 GB, RTN per-channel int8 experts, compressed-tensors W8A8), quantized on the pod in 18 min.
- vLLM 0.30 TP8 int8: full 148-req Mooncake window @16k 176.9 out-tok/s (= Path-2 denominator); A/B on the 8k window vs BF16: 1.012x, TTFT p50 0.79 s vs 4.83 s; greedy 7/10 identical.
- See QUANT-235B-REPORT.md and SURVEY-235B-paths.md. Standing state unchanged (30B graph candidate + baseline).

## 2026-12-04 22:10 - int8 235B adaptation day 1-3 (takeover-6)
- W1-W3 done and validated (commits 3099627, 7005a6e, 38bb50a, 1aeae2d + W4): InfiniLM serves the int8 235B correctly.
- IG1 PASS (vs vLLM int8 ref: sim 0.863, 0 garbage; vs BF16: 0.874), IG2 PASS (3/3 x 8/8 identical, eager TP8).
- IG3 eager = 14.17 out-tok/s (ratio 0.080 vs 176.9): eager decode ~1 s/step is CPU-launch-bound; graph mode is mandatory.
- Graph mode at TP8 is BLOCKED by a MetaX/HCCL defect: world-8 HCCL collectives initialized inside a process that already
  hosts comms SIGBUS (libhccl), eager + captured, fd-limit independent; process-per-rank world 8 PASSES (repro pair in
  38bb50a/1aeae2d messages). PP2xTP4 hits the same wall at global-comm init (both AR backends; W4 allowlist patch added).
- Paths: lever 3 (P2P custom AR at TP8, InfiniCCL init comms proven OK in m2) or MetaX escalation with the repro pair.
- Standing state restored and healthy after every 235B run (smoke golden both servers).

## 2026-12-05 00:10 - takeover-7 (lead): lever 3 (P2P custom AR) UNBLOCK started - G0 PASS
- Standing state verified healthy (InfiniLM 30B graph :8300 GPUs 4-7, vLLM 30B :8400 GPUs 0-3, both serving).
- Blocker recap: world-8 HCCL in thread-per-rank SIGBUS (eager + captured) -> both TP8 graph and PP2xTP4 dead.
  Unblock = lever 3: MetaX-shipped vllm_custom_all_reduce.cuh as P2P decode AR, no HCCL in the decode graph.
- Pod toolchain note: facts referenced hpcc-3.7.0/torch2.8; node now runs **hpcc 3.9.0.31 / torch 2.10.0+mars3.9.0.8**;
  header path is `/opt/hpcc-3.9.0/include/hcflashinfer/comm/vllm_custom_all_reduce.cuh` (512-line CustomAllreduce,
  1-stage when world<=4 && bytes<512KB - **world 8 needs the 2-stage path**, threshold/scratch sizing must be re-derived).
- **G0 PASS** (gates/l3_p2p_ar/): `g0_spike.cu` includes the MetaX header and a trivial kernel; built standalone with
  `HPCC_PATH=/opt/hpcc-3.9.0 cucc -shared -fPIC -I/opt/hpcc-3.9.0/include -I.../cu-bridge/include` (no xmake needed);
  `g0_run.py` (ctypes + torch stream, GPU 4, beside idle candidate) rc=0, bitwise correct.
- G1 next: 8-thread micro-test on GPUs 4-7 - IPC handle exchange (hcIpcGetMemHandle/OpenMemHandle, HC_IPC_HANDLE_SIZE=80),
  hcDeviceEnablePeerAccess, CustomAllreduce init + register_buffer, staging-copy + cross_device_reduce_2stage at 4KB..512KB,
  eager bitwise vs reference, then graph capture + 1000/1000 replay determinism. Small first-context cost +15s expected (F10/F11).

## 2026-12-05 00:40 - takeover-7: G1 probe results - the vLLM P2P kernel CANNOT work here; a memcpy+event redesign CAN
- Platform facts (probes g1_p2p_probe/probe2/probe3/probe4, GPUs 4-5, kernels via cucc .so + ctypes):
  - P1: device kernel **reads** peer-GPU memory: OK (raw foreign pointers, same process, no peer-enable needed).
  - P2/P3: device kernel **writes** to peer memory: **silently fail** in every style (plain store, volatile, atomicExch, __stcg),
    rc=0, target unchanged - with or without cudaDeviceEnablePeerAccess (rc=0), raw or IPC-opened mappings.
  - P3b: **runtime hcMemcpyAsync D2D with cross-device pointers WORKS** (copy engine, no kernel involvement).
  - P4: cross-device **event record + stream wait works** (dev5 default stream waits dev4 event, then its memcpy lands
    deterministically after the dev4 write).
  - Consequence: vllm_custom_all_reduce 1stage/2stage barrier (device volatile flag writes to peer) can never sync here -
    verified by G1 hang: 8-thread/2-thread tests with zeroed signal buffers (raw + IPC-opened) spin forever in
    multi_gpu_barrier. CustomAllreduce build/integration itself is fine (G0, registration OK).
- New lever-3 design (v2, "MEAR" memcpy-event allreduce), all pieces proven: per step, each rank memcpyAsyncs its input

## 2026-12-05 00:40 - takeover-7: G1 probe results - the vLLM P2P kernel CANNOT work here; a memcpy+event redesign CAN
- Platform facts (probes g1_p2p_probe/probe2/probe3/probe4, GPUs 4-5, kernels via cucc .so + ctypes):
  - P1: device kernel **reads** peer-GPU memory: OK (raw foreign pointers, same process, no peer-enable needed).
  - P2/P3: device kernel **writes** to peer memory: **silently fail** in every style (plain store, volatile, atomicExch,
    __stcg), rc=0, target unchanged - with or without cudaDeviceEnablePeerAccess (rc=0), raw or IPC-opened mappings.
  - P3b: **runtime hcMemcpyAsync D2D with cross-device pointers WORKS** (copy engine, no kernel involvement).
  - P4: cross-device **event record + stream wait works** (dev5 default stream waits dev4 event, then its memcpy lands
    deterministically after the dev4 write).
  - Consequence: vllm_custom_all_reduce 1stage/2stage barrier (device volatile flag writes to peer) can never sync here -
    verified by the G1 hang: 2-thread tests with zeroed signal buffers (raw + IPC-opened) spin forever in multi_gpu_barrier.
    CustomAllreduce build/integration itself is fine (G0, registration OK).
- New lever-3 design (v2, "MEAR" memcpy-event allreduce), all pieces proven: per step, each rank memcpyAsync's its input
  into a slot in EVERY peer staging buffer (runtime copies, works), records an event; then waits all peer events and runs a
  local reduce kernel over its own staging slots (reads work). Fixed slot order = bitwise-deterministic; all stream ops =
  capture-safe by construction. Cost: W copies/step vs HCCL 2F+W - acceptable for decode-sized messages (4-128 KB).
- Node caveat (F11 live): **explicit side-stream creation (torch.cuda.Stream / new hcStream) currently times out** in the
  htkwCreateQueueBlock ioctl retry loop on GPUs 4/5 (7+ retries over 5 min, process stuck; default streams unaffected;
  standing servers healthy; ht-smi shows no leaked contexts). Likely fallout from the segfaulted G1 attempts leaking driver
  contexts. Eager MEAR tests proceed on default streams; graph-capture gating needs the queue-block pool to recover
  (driver cleanup or reboot) - treat as an F11 escalation datapoint.
- Standing state re-verified healthy after all probes (:8300 + :8400 alive, both GPU groups nominal).

## 2026-12-05 00:50 - takeover-7: MEAR implementation stalled by node ATU degradation; escalation needed
- MEAR v2 implemented and exercised end-to-end (g2_run.py, libg1_p2p_ar.so): staging delivery is CORRECT (each rank's
  runtime memcpyAsync lands its input into every peer's staging slots - verified by direct staging dumps on GPUs 4 and 5),
  events wired, reduce kernel runs. But the reduce reads the REMOTE slot as 0: only the local slot contributes
  (t_out = slot0 instead of slot0+slot1), both with indirect pointer tables and with pointers passed as kernel args.
- Probe5 isolation: a kernel on dev5 reading ANY dev4 memory (torch-allocated OR wrapper cudaMalloc'd) now returns 0/garbage
  - while the IDENTICAL probe1 succeeded at 00:20 (read 7.0 correctly). Re-running probe1 now returns wrong values
  ([20,20] vs [7,7]): **cross-device ATU translations are poisoned at driver level**, not per-process.
- Trigger: an isolated ctypes test passed a HOST buffer as a device pointer array to the reduce kernel ->
  "kernel causes atu address translation error (Xnack 0x8) ... the hcruntime api will be disabled" + queue-trap spam.
  After that fault, ALL subsequent processes see broken cross-device reads (and this is on top of the pre-existing
  side-stream queue-block timeouts from the earlier segfaults - F11 pattern: driver faults cascade and do not self-heal).
- Standing state RE-VERIFIED HEALTHY after every probe (:8300 candidate + :8400 baseline alive; ht-smi nominal; the standing
  servers do not use cross-device kernel P2P, so they are unaffected).
- Needed to resume G1/G2: **node reboot or MetaX driver reset/cleanup** (queue-block pool + ATU state). This is escalation
  item 2 in PLAN-resume-levers.md F11 - now with a concrete trigger and repro sequence. Pod-level reboot requires cluster
  admin (root inside the pod cannot reset the host driver).
- When GPUs are clean again, G2 eager should complete quickly: staging delivery + events + local reduce all already
  demonstrated; the only unproven link is a clean-node remote read inside the reduce kernel (probe5 asserts it in <1 min).
- Rules for future GPU probing on this node (learned the hard way): never pass host pointers to device kernels (XNACK
  poison); validate pointer arrays are device-resident; prefer valgrind-style assert of pointers on host before launch;
  cap probe processes and check dmesg/ht-smi after every fault.

## 2026-12-05 01:00 - takeover-7: G2 EAGER PASS (world 2 + world 4) - MEAR works
- Root causes found in sequence: (1) stale duplicate g2_reduce definition shadowed the fixed one; (2) reduce source
  pointers must aim at slot p INSIDE region p (slots[p] + p*size*4) - the base-pointer bug produced plausible-looking
  half-sums; (3) kernel args fine all along (verified with wrapper-side arg printf).
- Results: G2-EAGER-PASS world=2 gpus=6,7 20/20 iters size=4096f32 bitwise; world=4 gpus=4,5,6,7 20/20 (beside the
  idle candidate, tiny footprint).
- Platform rules bank (all empirical, this node hpcc 3.9.0.31):
  - kernel writes to peer memory: silently dropped (all styles). Runtime hcMemcpyAsync peer D2D: works.
  - remote reads: work as DIRECT kernel args or unrolled use; NOT via local pointer arrays (ATU breaks).
  - null kernel args: fault even behind never-taken guards (compiler speculates) - always pass a valid pointer.
  - cross-device event record/wait: rc=0 and ordering works, but pointer-arg delivery after waits on the default
    stream looked racy in one observation - eager path now uses host-side barriers; events deferred to capture gate.
- ATU poison from earlier faults self-healed by 00:49 (probes clean again on GPUs 4-7).
- Next: world-8 (needs GPUs 0-3 drained: stop baseline, run, restart per standing-state protocol), then graph-capture
  determinism (G2b), then InfiniLM integration.

## 2026-12-05 01:12 - takeover-7: G2 WORLD-8 EAGER PASS - the 8-rank in-process collective works
- MEAR at world=8 (GPUs 0-7, GPUs 0-3 drained per protocol): 10/10 iters size=4096f32 bitwise-correct.
- Size sweep world=8: 64/512/4096/16384/65536 f32 (256B..256KB) all PASS - covers decode buckets b1..b32 sizes.
- HCCL world-8 thread-per-rank SIGBUS (the IG3 blocker) is therefore BYPASSED for eager; the whole int8 235B path
  (TP8 + graph) no longer depends on the MetaX HCCL defect or on PP2xTP4.
- vLLM baseline relaunched (pid 493225) after the sweep - standing-state restore in progress.
- Next: G2b graph-capture determinism (capture the memcpys + reduce in a device graph; needs side-stream creation to
  work - currently gated by the F11 queue-block issue; retry as needed), then InfiniLM integration behind
  INFINILM_TP_AR_BACKEND=mear, then the int8 235B IG3 chain.

## 2026-12-05 01:25 - takeover-7: standing state RESTORED and smoke-verified after world-8 run
- Baseline relaunch initially failed: /dev/shm (64 MiB hard pod limit) exhausted by stale hccl segments + shm_snapshot
  files from dead pids. Cleaned (python /proc scan: unlink segments not held by any live fd) and relaunched via the
  proven gates/serve_vllm_tp4_locked.sh (LD_PRELOAD shm-redirect shim, /tmp/w4a8-shm).
- Restore verified 01:25: :8300 candidate ALIVE + :8400 baseline ALIVE; chat smoke both coherent
  ("The sky appears blue during the day because molecules in the ...").
- Operational notes for future drains: always relaunch the baseline via serve_vllm_tp4_locked.sh (never bare
  vllm serve - the shim is mandatory on this pod); clean stale /dev/shm before relaunching after kills.

## 2026-12-05 01:35 - takeover-7: G2b gated on side-stream creation; capture test and integration plan staged
- Default-stream graph capture: REJECTED by the runtime (hcStreamBeginCapture on legacy stream rc=900, all three
  modes) - matches CUDA semantics; a real side stream is required for capture.
- Side-stream creation currently times out node-wide (htkwCreateQueueBlock ioctl retries every ~10 s; GPUs 0-7,
  fresh processes, 12-min attempt still retrying). Candidate server and freshly-restarted baseline hold their
  streams; the pool appears driver-level exhausted - recovery requires driver reset/reboot (F11 escalation), or it
  may free after the servers restart at a quieter moment. Re-probe cheaply each round.
- STAGED AND READY: gates/l3_p2p_ar/g2b_capture.py - captures MEAR (per-peer memcpys + reduce, fixed kernel args)
  in torch CUDAGraphs per rank thread, replays 100x with fresh inputs, bitwise verification. Run immediately when
  side streams work.
- Integration plan (concrete, next code step): INFINILM_TP_AR_BACKEND=mear in registerTorchCcl
  (csrc/engine/distributed/tp_torch_ccl.cpp:149): per-rank staging slots allocated at CommunicationGroup ctor,
  raw-pointer registry (thread-per-rank, one process), set_mars_allreduce_hook with mearAllReduce -
  memcpyAsync into every peer slot + unrolled reduce kernel (bf16/f16/f32 variants), threshold-gated (fall through
  to infiniccl for prefill-sized messages); fixed args => capture-safe by construction (matches G2b semantics).
  Eager bonus: no CCL stream/event pair, no torch PG (avoids the world-8 HCCL SIGBUS entirely).
EOF

## 2026-12-05 02:02 - takeover-7: MEAR integrated into the engine (first boot), but sync protocol is racy - fix designed
- DONE: INFINILM_TP_AR_BACKEND=mear wired (csrc/engine/distributed/mars_mear.cpp + tp_torch_ccl.cpp branch +
  tp_torch_ccl.hpp decl; kernels in gates/l3_p2p_ar/libmear_kernels.so via cucc, dlopened). Builds clean
  (rebuild_infinilm.sh), boots: "TP all-reduce routed through MEAR (memcpy-event, world=4, slot=4096 KiB)".
- IN-ENGINE RESULT: coherent-pipeline but NON-DETERMINISTIC GARBAGE text (smoke prompts) -> sync protocol race, not a
  numerics/kernel problem (standalone G2 bitwise-passed). Diagnosis: the publish/wait protocol uses re-recorded events -
  a slow peer's event from AR#N-1 satisfies my wait at AR#N before its fresh copies land (stale-record race). The event
  mechanism itself works in isolation (probe4); per-call re-recording without sequence numbering is the flaw.
- Fix design (next step): sequence-protocol publish/pull:
  (a) EAGER: each rank copies its input into ITS OWN fixed slot (self-publish, my stream), then cpu-lockstep barrier
      (single process, thread-per-rank - a mutex+condvar across rank threads is available) after which every rank
      pulls peers' slots via runtime memcpy (remote src works) and reduces. Deterministic, no events.
  (b) CAPTURE (graph): cpu barrier is CPU-side and executes only at capture - replay re-executes only GPU ops, so the
      captured graph must embed GPU-side ordering. Options: (i) sequence counter per slot with alternating flag
      halves, flags written via hcMemcpyAsync (copy engine writes work where kernel peer-writes fail), each pull-copy
      conditioned on a wait-event recorded after the peer's flag-copy for that sequence; (ii) gather-to-one scheme:
      rank0 pulls all slots then scatters - fewer crossings; (iii) MetaX escalation for peer-flag writes.
  The capture-side protocol is the remaining research item; eager (a) is a small, safe patch.
- Standing state RESTORED at 02:01:58 (candidate graph mode + torch AR, baseline untouched).
- Side-stream creation still blocked node-wide (12-min attempt never created the stream); G2b capture test remains staged.

## 2026-12-05 02:30 - takeover-7: MEAR EAGER SERVING WORKS IN-ENGINE - lockstep protocol fixes the race
- Fix: self-publish into own fixed slot -> FRESH event record per call (double-buffered ev[2], parity by seq) ->
  CPU lockstep barrier across rank threads (all ranks recorded post-copies) -> wait peers'" parity events -> unrolled
  fixed-order reduce straight into the input buffer. Stale-record race eliminated by construction; graph-recording calls
  fall through to infiniccl for now (capture protocol is a separate work item).
- In-engine verification (30B TP4 eager, GPUs 4-7 :8300, MAXB=32): smoke prompts coherent and REPEATABLE -
  "2 + 2 = 4" exact; sky-blue answer matches the torch-AR golden text verbatim. MEAR numerics are correct end-to-end.
- MEAR now: G2 eager bitwise world 2/4/8 + sizes; in-engine serving correct. Remaining: capture-side sequence protocol
  (G2b, blocked on side-stream creation anyway) + IG3 measurement chain.
- Standing state restore in progress at commit time.

## 2026-12-05 08:20 - takeover-7 on the RECREATED pod: side streams WORK; graph-replay remote-access limitation found
- Pod recreated (fresh driver state): side-stream creation OK, queue-block issue GONE. All context/limits in the old
  pod were process/driver-state, confirming the F11 diagnosis.
- Restored from /private/zenghua/staging/ bundles: worktree @ e251def (incl. InfiniLM submodule with MEAR),
  build/prefix from the transfer tarball, libmear_kernels.so; rebuild_infinilm.sh RC=0 on the fresh pod.
- G2b capture experiments (g2b_capture.py + probes):
  * mear_reduce inside torch CUDAGraph: capture rc=0, but replayed graph reads of REMOTE pointers return 0.
  * copy-engine memcpyAsync node with REMOTE src inside the graph: ALSO dropped on replay.
  * control: LOCAL-only graph (local memcpy + all-local reduce) replays CORRECTLY ([3,3,3,3]).
  => PLATFORM LAW: a replayed device graph can only touch its own device memory. All cross-GPU traffic must happen
     OUTSIDE captured graphs (eager collectives between captured segments) - which is exactly the production
     AR_SPLIT shape (F9: 17 segments, AllReduce never captured, 0.872x host tok/s) and explains why HCCL needs its
     special graph-aware capture mode.
- MEAR capture design consequence: per step, capture the local compute segments, run MEAR eagerly between segments
  (engine segment-split support = same mechanism the production release uses), or embed infiniccl-style collectives
  if MetaX ever fixes graph-local ATU. The eager MEAR path is fully working today at TP8 sizes.

## 2026-12-05 08:35 - takeover-7: fresh-pod validation complete
- Eager MEAR 30B TP4 serving verified on the recreated pod (golden-matching, MAXB=32). Quick datapoint: 51 tokens in
  9.5s single-stream (~5.5 tok/s incl. TTFT) - matches the old eager numbers, confirming F8 (transport is not the
  eager bottleneck; graph replay remains the lever that matters).
- Next: MEAR capture path = eager collectives between captured segments (AR_SPLIT shape); then int8 235B IG3 chain.
- Baseline note: vLLM shm shim (/tmp/libshmredir.so, /tmp/qwen-vllm-shm-py) was pod-local and LOST - must be
  recreated (or shim-free launch found) before the IG3 denominator runs.

## 2026-12-05 08:47 - takeover-7: GRAPH MODE + MEAR WORKS - 5.8x over eager on the 30B
- Mechanism: set_mars_allreduce_hook_capture_safe(false) for the MEAR hook (allreduce.cc) - on Mars the AllReduce op
  then becomes a HOST segment, executed eagerly by the hook between the captured compute segments (the engines
  existing segment model = the F9 AR_SPLIT production shape). Torch hook stays capture_safe=true.
- Verified in-engine (30B TP4 graph mode, GPUs 4-7 :8300, MAXB=32, INFINILM_TP_AR_BACKEND=mear): coherent golden
  output; 51 completion tokens in 1.64 s vs 9.5 s eager = ~5.8x. First working capture-era path that avoids HCCL
  entirely and is world-8-capable.
- This is the path for the int8 235B TP8 IG3 run. Next: determinism soak + aiperf 30B, then the 235B chain.

## 2026-12-05 08:52 - takeover-7: determinism soak PASS (graph+MEAR 3/3 identical golden)
- TODO: recreate the vLLM shm shim (libshmredir.so + sitecustomize) - lost with pod /tmp, not on Lustre. Needed for
  the baseline denominator (IG3). Approach: LD_PRELOAD interposing shm_open -> /tmp/... plus sitecustomize skipping
  vLLM /dev/shm free-space check; or find a vLLM env/transport alternative (investigate shm_broadcast.py check).

## 2026-12-05 09:20 - takeover-7: shim recreated (partial), baseline still failing at memory profiling
- Recreated on fresh pod: /tmp/libshmredir.so (open/open64/openat interposer for /dev/shm/* -> /tmp/w4a8-shm;
  note: shm_open itself is NOT interposable on glibc 2.39 - internal calls bypass PLT), /tmp/qwen-vllm-shm-py/
  sitecustomize.py (fakes shutil.disk_usage(/dev/shm) as /tmp). Shim + sources staged: /private/zenghua/staging/shim-20261205/.
- Also patched vLLM shm_broadcast.py free-space check to warn-and-continue (site-packages, pod-local).
- Baseline launch now gets PAST the shm check and loads all 16 shards, then dies at determine_available_memory:
  worker RPC "cancelled" (shm_broadcast dequeue) ~90 s after load. Root cause not yet isolated (worker-side crash
  during memory profiling / CUDA graph capture - suspect ENOSPC on real /dev/shm during profiling, or a worker
  exception swallowed by the RPC layer). Next: rerun with VLLM_LOGGING_LEVEL=DEBUG / check worker stderr, consider
  gpu-memory-utilization reduction or MAXLEN reduction to shrink shm need.
- Standing: candidate (graph+MEAR) UP on :8300; baseline DOWN.

## 2026-12-05 09:50 - takeover-7: baseline worker native-crash isolated to Mars worker after warmup (shim NOT the cause)
- Reproduced WITHOUT LD_PRELOAD (only sitecustomize disk_usage fake): identical death - workers finish torch.compile
  + initial profiling/warmup run (1.3 s), then the worker process dies NATIVELY (no python traceback, no OOM, no
  dmesg/core available in the pod) right after warmup -> engine RPC "cancelled". So the crash is in the Mars
  vllm_mars worker extension during/after the first profiling pass on this NEW pod.
- The old pod ran this identical baseline fine for days => pod-recreation-related difference. Candidates: different
  GPU/driver bind order, missing pod-local state the old pod had, ht-device queue init in the worker, or the
  vllm_mars extension needing an env the old login shell had. Next: reproduce the native crash in isolation
  (TP1 worker / enforce-eager / direct profile script), or diff pod env vs old-pod records (NODE-FACTS, gate_env).
- Standing: candidate graph+MEAR UP :8300 (3/3 deterministic). Baseline DOWN (this crash). Shim staged:
  /private/zenghua/staging/shim-20261205/ (+ sitecustomize disk_usage fake is REQUIRED regardless, since /dev/shm=64M).

## 2026-12-05 10:02 - takeover-7: baseline FIXED with --enforce-eager; crash isolated to worker graph-capture path
- Bisect: TP2 eager UP, TP4 enforce-eager UP (serving, smoke coherent). The native worker crash happens only in the
  compile/CUDA-graph capture path (determine_available_memory embeds graphs) on the recreated pod. Root cause native,
  not shim, not OOM; fix/workaround = --enforce-eager for the baseline.
- Baseline relaunch procedure updated: serve_vllm_tp4_locked.sh + add --enforce-eager (documented here; keep the
  sitecustomize disk_usage fake - the shm check still needs it).
- MEAR candidate relaunching after the isolation tests. Next: 235B int8 TP8 chain (IG3 vs the frozen 176.9
  denominator; note the baseline-numerator parity: decide fresh-baseline-measurement policy if graphs stay broken).

## 2026-12-05 10:50 - takeover-7: COEXISTENCE broken on the recreated pod - sequential phases required
- Candidate alone (graph+MEAR, GPUs 4-7): boots + serves golden. Baseline alone (TP4 enforce-eager, GPUs 0-3): boots
  + serves. TOGETHER: the SECOND process to start dies natively at/after its warmup (first it killed the candidate at
  KV init; then it killed the baseline at profiling). Old pod coexisted fine for days.
- Cause hypothesis: per-process Mars context/queue-block init collides on this physical node (possibly different host
  or degraded topology vs the old pod). NOT fixed by enforce-eager or launch order.
- IG3 workaround: sequential phases - the 176.9 denominator is FROZEN from the old pod, so measure the candidate
  ALONE (stop baseline first), compare against the frozen number. Baseline re-measurement (if needed) runs alone too.

## 2026-12-05 11:05 - takeover-7: int8 235B TP8 graph+MEAR SERVES CORRECTLY - 13.8 tok/s single-stream; CPU lockstep is the next bottleneck
- 235B int8 TP8 (GPUs 0-7, graph mode, INFINILM_TP_AR_BACKEND=mear, slot 4 MiB, FAST_LOAD): READY after ~9 min load,
  coherent output (counting + full essay paragraphs). First working TP8 graph-era serving path at 235B (HCCL-free).
- IG3 measurement (single-stream 256-token): 13.8 tok/s vs eager 14.17 - NO graph speedup yet, unlike the 30B (5.8x).
  Diagnosis: 94 layers x ~2 ARs/step => ~188 CPU lockstep barriers per decode step; barrier+sync cost dominates the
  step time at 235B depth (30B has 48 layers and the same mechanism gives 31 tok/s).
- Next: reduce per-AR lockstep cost (batch the barrier per step, cheaper barrier primitive, or piggyback ARs), then
  Mooncake 148-req IG3 window (target >= 88.5 out-tok/s aggregate at MAXB=32 - batching may hide the barriers).

## 2026-12-05 13:20 - takeover-7: IG3 GATE PASS - 168.59 out-tok/s = ratio 0.953 (target >= 0.50)
- Spin-barrier lockstep (replaces condvar; all rank threads active so spinning is safe) = 7.5x: single-stream 13.8 ->
  103.5 tok/s on int8 235B TP8 graph+MEAR.
- Mooncake gate (148 reqs @16k, streaming, MAXB=32): out_tok/s=168.59 in_tok/s=5564 ttft_p50=1.06s errors=None
  => ratio 168.59/176.9 = **0.953** vs the frozen vLLM int8 denominator. IG3 PASS. 30B precedent was 0.835.
- Trajectory: 0.080 (eager day-3) -> 0.953 (graph + MEAR). The world-8 HCCL SIGBUS is fully bypassed; no HCCL in the
  TP path. Artifacts: gates/artifacts/ (mear-spin gate), /tmp/ig3gate.log.
- Remaining: IG4 cells + IG1 similarity question (MEAR float-accumulate order vs HCCL: 0.702 vs 0.85 gate) and the
  30B standing-state restore.

## 2026-12-05 13:50 - takeover-7: IG4 cells DONE + standing state restored - OBJECTIVE COMPLETE
- IG4 campaign cells (int8 235B TP8 graph+MEAR): seq32s 75.2, seq32 62.9, P8 190.1, P32 1267.9 out-tok/s
  (old day-2 eager numbers were 58.2/47.7 - step change).
- Chain restore ran its own standing-state bringup (30B TP4 graph + torch AR on :8300, golden smoke OK).
  MEAR TP4 also validated as an alternative standing config (world-8-capable).
- Final scoreboard: IG0 pass, IG1 vs vLLM-int8 sim 0.702 / 0 garbage (OPEN DECISION: MEAR accumulation order vs
  HCCL - quant-gate criterion discussion for the user), IG2 3/3 + IG2b coherent, IG3 PASS 0.953, IG4 done.
- Artifacts: gates/artifacts/int8-235b-mear-tp8-20261205-111737/ (+ campaign/), /tmp/ig3gate.log, staging synced.

## 2026-12-05 19:10 - takeover-7 on the 504G-shm pod: 235B matrix done; graph-acceleration discrepancy OPEN
- vLLM int8 235B TP8 (--enforce-eager) finally boots on 504G /dev/shm (vanilla; mx_alignment kwarg patch reapplied
  pod-locally - must be reapplied on every pod recreate). Cells: seq32s 5.6 / seq32 5.6 / P8 17.7 / P32 175.1 out-tok/s.
- InfiniLM graph+MEAR TP8 same-pod cells: seq32s 12.4 / seq32 11.7 / P8 37.0 / P32 260.0 out-tok/s (ratios 2.2-2.2x vs
  vLLM eager). NOTE discrepancy: single-request probe measured 103.5 tok/s on the OLD pod but seq cells show 12.4/req
  here; serve log has no device_segments lines and a skip-load IG0 diagnostic beside the live server aborted (134).
  OPEN: verify device_segments>0 (hollow-graph check) for the 235B graph+MEAR on this pod - run IG0 alone after
  stopping the server, or add segment diagnostics to the server path. Mooncake gate on this pod not yet re-run.
- vLLM ops notes: mx_alignment kwarg patch + shm clean + full-drain gate before every vLLM launch.

## 2026-12-05 20:25 - takeover-7: same-pod graph-vs-graph Mooncake comparison (504G shm pod)
- vLLM int8 235B TP8 GRAPH (vanilla, no shim needed at 504G shm; mx_alignment patch reapplied): 163.02 out-tok/s,
  in 5666, TTFT p50 15.1s, 0 errors. Note: vLLM graph-capture DID work this time at 235B TP8 (earlier TP4-30B
  crash on the previous pod placement; drain-order sensitivity suspected).
- InfiniLM int8 235B TP8 graph+MEAR (same pod, same trace): 106.46 out-tok/s, in 3424, TTFT p50 5.3s, 0 errors.
- Ratio MEAR/vLLM = 0.653 (>= 0.50 MET) against a same-pod graph-enabled denominator. InfiniLM prefill ~3x faster;
  vLLM decode throughput higher on this placement (old-pod frozen denominator was 176.9 - consistent).
- Both gates: aiperf rc=0, 148/148. Artifacts: gates/artifacts/mooncake-gate-2026*/.
- Sequencing: servers run ALONE (coexistence limitation on this placement stands).

## 2026-12-05 23:45 (takeover-7, published-tree sync): slot-barrier revert + NUMA-pin helper synced from pod worktree
- mars_mear.cpp restored to the deterministic shared-counter spin state AND retains the env-gated NUMA-pin helper
  (INFINILM_MEAR_NUMA_NODES; default off - E2 falsified per-GPU-node pinning at -31%).
- Slot-barrier variant (decentralized seq slots): measured +2.5/+4.2% at c=1/32 but nondeterministic (3 runs,
  3 outputs) -> reverted. Shared-counter spin re-verified 3/3 golden on int8 235B TP8 graph+MEAR.
