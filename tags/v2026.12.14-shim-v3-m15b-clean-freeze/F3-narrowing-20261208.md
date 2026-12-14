# F-3 teardown exit hang / "hc_memory bad ptr" — evidence and narrowing (2026-12-08)

Symptom (established): after results are computed and printed, at process exit
the HC runtime (`hc_memory.cpp:1091`) prints a storm of `bad ptr 0x…` errors
(addresses clustered in one ~256 KiB region at ~512 B granularity — small
ic-owned objects); some runs then hang ignoring SIGTERM (14/20 exit 0, 6/20
needed KILL in teardown ×20); one earlier 56L run aborted with `double free or
corruption (!prev)`.

Ruled out by probes today (`tests/g_probe_f3_exit.py`,
`g_probe_f3_escalate.py`, logs `logs/postfix/f3_*.log`):
- plain ic-owned allocations (64 × 4 KiB buffers, released / unreleased /
  os._exit) — exit clean, 0 bad ptrs
- ic graph segments captured + replayed — clean
- StaticKVCache arena with appends — clean
- hcPytorch CUDA-graph capture/replay writing ic-owned memory views — clean
- torch↔ic coherence both directions at small scale — clean (probe L)

So none of the obvious compositions reproduces it; the storm only appears in
full-scale gate runs, which additionally load the real 32B checkpoint (619
foreign handles, retain_external-ed, transposed weight copies, weakref holder
ledger, ~55 GiB of device memory) and run hundreds of segment replays.
Leading hypotheses for vendor triage (unproven — needs hc_memory internals):
1. teardown-ordered double-release between the ic runtime's heap bookkeeping
   and hcPytorch's allocator for foreign/retained regions (bad ptr = free of a
   pointer outside the heap's live table);
2. atexit ordering: Python GC finalizes shim/foreign tensors after the HC
   runtime context is torn down — supported by the hang ignoring SIGTERM
   (blocked inside HC exit path) and by `os._exit(0)` producing no storm at
   small scale (mode C of `g_probe_f3_exit.py`).
3. scale-dependent: 619 retained foreign regions may overflow a fixed-size
   free-list the exit path validates (the clustered 512 B stride looks like a
   freed-object table walk).

Workaround (documented, masks nothing functional — results/JSONs are already
on disk when the storm starts): gate scripts may `os._exit(0)` after writing
evidence. Not applied to the gate scripts by default so F-3 stays visible.

Vendor ticket should include: this narrowing matrix, one full gate log with
the storm, and a request to instrument `hc_memory.cpp:1091` free-path
(bookkeeping dump of the region owning the bad pointers) plus the recommended
teardown-order contract between hc_memory and hcPytorch's allocator.
