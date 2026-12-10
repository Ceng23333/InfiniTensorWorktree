# LOCK v2026.12.10-shim-v3-m10-cptp4 (2026-12-10)

cp-tp4-profile-8b campaign promoted tree frozen (GOAL MET, surpass_stop at iter-2).
Candidate md5: 425aded77e6087fb03a168381390bd6b
  = vendored_vllm/m9_tp4_captured.py (iter-1 L-capstream + iter-2 L-capattn:
  per-rank capture stream; eager exact-S attention captured verbatim as one
  torch CUDA graph per (layer, s), random-input validated, eager fallback).
Result: cp_tp4_decode_ms_tok 154.6394 -> 65.6867 (iter-1) -> 22.3600 (iter-2)
  = -85.5%. Goal <= 33.79 (BP-TP4 parity) MET. Re-run observe (independent
  process, same tree): 22.5244 (+0.7% vs gate) -> reproduces.
  C1 scope / C2 parity (independent 64-tok workload, stream identical to
  pre-lever reference) / C3 tooling: ALL PASS. Ledger 2 lines (accept,
  surpass_stop). Budget 2 of 6 used.
Baseline pin cp-tp4-tag-v2026.12.10-shim-v3-m9-cpresume, snapshot 154.6394
  tol 10%, integrity d6b143214c3af94b2deb1d0cf7cffea1eefc3b003715a1903ab2385511ace344.
Tarball (NOT in git — redundant with this tree): sha256
  1898a5a4e0b669f0df27f633b88e3705453885f5d5a058b7e76f56741dde95a9
  (12 MB, 947 files) on Lustre at
  worktrees-xstream-20261207/cptp4-tagstage/<tag>/<tag>.tar.gz. It is a
  gzipped copy of the shim-v3/ tree in this directory and carries nothing
  the commit lacks; it was dropped from git because the publishing link
  cannot sustain a large upload. manifest.md5 (947 entries, regenerated FROM
  the tarball bytes) IS committed and verified byte-exact against the git
  index blobs (947/947) — that is the content-addressing of record.
Nested snapshot tarballs of OLDER tags are NOT in this tree or in git
  (already published as tags m7 / m9); left untouched at the source, sha256:
  v2026.12.08-shim-v3-m7.tar.gz 16a1d47ca8d9a6503c54d1f9302005d07776e0f5eacae6e525e91e864e6a1a1d
  v2026.12.09-shim-v3-m9.tar.gz df186b12ceb6f648b76c762b5da21b0f66ac0435832fa9c6da96b419934e1776
  (m7 tarball holds the only frozen copy of its RESULT.md; m9 tarball holds
  255 files no longer at those paths — do NOT delete them on the cluster.)
  4 CRLF test scripts were normalized to LF at the source BEFORE the build so
  the committed tree matches the manifest under git's `*.sh text eol=lf`
  rule; `tags/** -text` keeps every file byte-exact on checkout.
Rollback base for any further change: this manifest. Revert path:
  tests/m9tp4_revert.sh iter-2 vendored_vllm/m9_tp4_captured.py (-> iter-1
  state 3f9d1547), then iter-1 (-> tag m9-cpresume state 5c4a6692).
Ship decision was taken by the human operator (retag + publish requested
  2026-12-10); landing on main is NOT implied by this tag.

KNOWN ISSUES carried in this tree (see RESULT.md):
  F-TP4-6  L-capattn lazy build = one-time 24.68 s in decode step 1
           (2556 captures x 4 ranks); builds s 0..70, replays only s0..
  F-TP4-2  hcTracer incompatible with the 4-thread-per-process harness
  F-TP4-4  baseline-regime noise (run-level regime shifts); post-lever tight
  tooling  runner field timing_ms_per_step is mislabeled (values are SECONDS)
  exclude  raw hcTracer captures (~8.6 GB), build/, workdir/ NOT in tarball
