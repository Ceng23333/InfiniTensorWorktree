# Iteration 3 — L-stitch (REJECTED, gate-noise)

- **Candidate tree**: 8ba7812a (pre md5 8ba7812a9940b217ed57f338dd4600ac → post md5 4d005580811cc1526a343f27e9a620fc)
- **Lever**: L-stitch — merge shim→torch DLPACK boundary conversions; clone discipline preserved.
- **Constraint**: gm82 PASS.
- **Gate observe**: +5.75% vs pre-lever 37.1675 → gate fail (>2%).
- **A/B evidence (in-process, same host, minutes apart)**: `/tmp/probe_edit_A.log` 37.088 vs `/tmp/probe_base_B.log` 37.423 ms/step → edit **FASTER by 0.34 ms/step** while reverted.
- **Classification**: host/evalscope-path noise per **F-M9-29** tiebreaker protocol (gate observe fell in the +2.6% same-tree drift window: 37.1675 → 38.1339).
- **Disposition**: rejected and **reverted** per contract; ledger recorded as metrics_reject (cp-resume/ledger.jsonl, 1 line).
- **Next**: retry queued as **iter-5** with the F-M9-29 tiebreaker protocol (one reverted-tree observe decides drift vs true regression).

Local artifacts: `iter-3-pre.py`, `iter-3-post-REJECTED.py`.
