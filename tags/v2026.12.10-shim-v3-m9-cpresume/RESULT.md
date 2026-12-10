# RESULT 鈥?cp-resume promotion (frozen 2026-12-10, tj-112 -> pod tj-yklw)

Full evidence: cp-resume/STATUS.md, cp-resume/CP-RESUME-RESULT.md,
cp-resume/iter-3.md, cp-resume/iter-4b.md, cp-resume/ledger.jsonl.

## Headline
cp_decode_ms_tok (evalscope CP-leg, 10x128 greedy decode p50):
- baseline pin (8ba7812a, Gate A contract): 37.1675
- iter 3 L-stitch: metrics_reject (gate-noise, F-M9-29 tiebreaker; reverted)
- iter 4b L-wholelayer-torchonly: 22.1461 (-40.4%) -> **surpass_stop, Gate A
  (<= 28.2404 BP-prod parity) SURPASSED**; Gate B 13.2895 (VL-prod parity)
  not reached. gm82 stream bitwise PASS with lever loaded.

## Frozen artifact
vendored_vllm/m9_captured_paged.py md5 c51915c9615e36cb4c2879ce3da1ed74
(pre-campaign ancestor: b62e7718 in v2026.12.09-shim-v3-m9; plateau pin
8ba7812a carried iters 1-2 of cp-profile-8b).

## Mechanism (diagnostic trace, untraced gate observe authoritative)
hcGraphLaunch ~290 -> ~42.6/step; hcStreamSynchronize ~150-200 -> ~5.3/step.

## Findings carried
- F-M9-29: same-tree observe drift +2.6% exceeds the 2% gate; tiebreaker
  protocol (one reverted-tree observe decides drift vs regression).
- F-M9-30: merged closures must bind stage fns via default args (Python
  late-binding otherwise silently resolves to the LAST loop iteration).
