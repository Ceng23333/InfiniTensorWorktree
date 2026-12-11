# Sync log — cp-profile-8b-resume closeout (2026-12-10 07:10 +08)

Mac mirror -> lustre push of the full campaign record (40 files, md5-verified):
ledger.jsonl (iter-3 metrics_reject + iter-4b surpass_stop), baseline.json
(cp-paged-8b-8ba7812a-gateA, Gate A 28.2404 / Gate B 13.2895) + trace,
STATUS.md, FINDINGS.md (F-M9-29/30), iter-3.md, iter-4b.md + evidence files
(iter-3-pre/post-REJECTED.py, iter-4b-pre.py revert point @8ba7812a,
iter-4b.py accepted @c51915c9, probe scripts), failed_levers.jsonl,
CP-RESUME-RESULT.md, facts/ (iters.jsonl, sync-manifest, sync.jsonl) and
review/ page (fixed direction-aware renderer: "goal <= 28.2404 (lower-better) — MET").

Result: Gate A (BP-prod parity 28.2404) SURPASSED at 22.1461 ms/tok (-40.4%),
gm82 8B bitwise PASS, tree kept at c51915c9. Ship decision: human-owned.
