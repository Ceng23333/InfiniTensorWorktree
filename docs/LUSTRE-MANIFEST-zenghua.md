# /private/zenghua MANIFEST — tools, network, worktree rules

For new agent sessions on the tj cluster (first written 2026-12-10).
This is a human-readable orientation file. It is NOT the release MANIFEST
(that one is `InfiniTensorWorktree-*/MANIFEST`: ITW_SHA/IC_SHA/IL_SHA).
Update this file when you add tools, change a rule, or hit a new issue.
Owner of this tree: uid 2004 (zenghua). Pods run as root: files you create
will be root-owned unless you chown them.

## 1. NETWORK — the pods have NO internet

- `github.com` is unreachable from the pods (tj-112, tj-yklw, ...). Do not
  add remotes and expect `git push`/`fetch`/`clone` to work. Do not
  `pip install` from PyPI; wheels are staged locally (section 2).
- The Lustre tree `/private/zenghua` IS shared with the local PC over ssh
  (`ssh tj-112`, `scp`). That is the only transport on and off the cluster.
- **Publishing rule:** stage/commit/tag on the pod only if you must; the
  PUSH is done from a connected PC:
  1. on the pod: build the artifact (tarball + manifest) under Lustre;
  2. on the PC: `scp` it out, build the tag dir in the local clone of
     `InfiniTensorWorktree` (`itw-publish`), commit, annotated tag;
  3. on the PC: `git push origin HEAD --tags`.
- **Known issue — GitHub TLS/transfer from the local PC is severely degraded
  (measured 2026-12-10, publish of m10-cptp4):** tiny requests crawl through
  (`GET github.com` ~20 s for the front page; `git ls-remote` works), but
  **uploads die after ~64 KB** (`curl 52 Empty reply` / `Recv failure:
  Connection was reset` / `HTTP 408`), then stall; `raw.githubusercontent.com`
  did not answer at all. Download ~32 KB/s. Observed with HTTP/2, HTTP/1.1
  and chunked transfer alike, and with a 10 KB docs-only push — so it is the
  link, not a git setting. Rules:
  - **Never conclude "pushed"** without `git ls-remote` showing the new SHA
    AND the new tag on the remote. A failed push leaves the remote untouched
    (verified: still at the parent commit) — the local commit + tag are safe;
    just retry from a working network.
  - Do not loop retries into a dead link; probe first
    (`curl -s -o /dev/null -w "%{http_code}" --max-time 25 https://github.com`).
  - **Keep git payloads small: no tarballs in git.** A snapshot tag carries
    the extracted tree + `<tag>.manifest.md5` (the content-addressing of
    record) + LOCK + RESULT. The `<tag>.tar.gz` is a redundant gz copy of the
    same tree: keep it on Lustre under `cptp4-tagstage/<tag>/` and record its
    sha256 in LOCK/RESULT. Nested tarballs of older tags (`shim-v3/snapshots/
    *.tar.gz`) are likewise excluded from new tags — they are already
    published as tags m7/m9. Largest single blob in the m10-cptp4 push is now
    164 KB (was 20 MB).
- **Do NOT delete `shim-v3/snapshots/*.tar.gz` on the cluster** even though
  they are not in git: the m7 tarball holds the only frozen copy of its
  `RESULT.md`, and the m9 tarball holds 255 files no longer at those paths.
- **Line endings / byte-exact tags (rule added 2026-12-10):** `tags/**` is
  `-text` in `.gitattributes` so a content-addressed snapshot verifies
  against its manifest on every platform. Before freezing a tag, normalize
  CRLF scripts **at the source** on the pod (`sed -i 's/\r$//'`), regenerate
  the manifest from the tarball bytes, and prove the index is byte-exact
  (`git cat-file blob :path` md5 vs manifest, every entry). On the PC clone
  (`core.autocrlf=true`) never run `git read-tree <other-commit>` in the real
  checkout — use a temp worktree/branch for experiments; if you do, recover
  with `git reset -q HEAD` and `git checkout -- <paths>`.
- **Known issue — Lustre client is unreliable for in-place `md5sum -c`**
  (F from the m9-cpresume publish). Always regenerate manifests FROM the
  tarball bytes (`tar -x` into a scratch dir, `md5sum` there) and verify by
  tarball extraction on the destination machine, not against the live tree.
- **Known issue — the Windows OpenSSH client strips inner quotes** from
  inline `ssh host "..."` commands, and PowerShell parses `$(...)` locally
  in double-quoted strings. The robust pattern from a Windows PC:
  write a script file locally, `scp` it, run `sed -i 's/\r$//' f && bash f`
  — or pipe it: `Get-Content -Raw f.sh | ssh host bash -s` (append
  `exit 0` because the pipe adds a trailing CR).

## 2. EXISTING TOOLS (under /private/zenghua/tools)

| path | what | how to use |
|---|---|---|
| `tools/git-portable/git` | portable git 2.43.0 (Ubuntu noble pkgs, `dpkg-deb -x`; no root install) | **use the wrapper `tools/git-portable/git <args>`** — it exports `GIT_EXEC_PATH`/`TEMPLATE_DIR`/`MAN_PATH` itself. Binary: `tools/git-portable/usr/bin/git`. Needs glibc >= 2.39 (Ubuntu 24.04 pods: tj-66, tj-219, tj-112); on older-glibc pods it fails with a loader error — do not force. Rebuild: fetch `git_2.43.0-1ubuntu7.5_amd64.deb` + `git-man_*_all.deb` from an Ubuntu pool mirror, `dpkg-deb -x <deb> tools/git-portable`. |
| `tools/git-home/.gitconfig` | git identity + safe.directory list for the ITW repo and its leaf dirs | `export HOME=/private/zenghua/tools/git-home` before any git command (otherwise "dubious ownership": repo/leaves are uid 2004, pods run as root). Identity: `zenghua-agent <agent@tj-112>`. **To work in a NEW repo, add its path (and leaf sub-dirs) under `[safe] directory` here** — currently only `worktrees-xstream-20261207/InfiniTensorWorktree-qwen3-235b` (+ InfiniCore, InfiniLM) is listed. |
| `tools/InfiniProfiler/` | InfiniProfiler sources (schemas, hcTracer capture scripts, runbooks, tests) | `scripts/capture_hctracer.sh`, `scripts/run_autohelix_measure.sh`; docs under `docs/`. |
| `tools/aiperf-0.13.0/`, `tools/aiperf-0.13.0-cp312/`, `tools/aiperf-0.13.0-wheels/` | AIPerf 0.13.0 + its wheels (cp312 build) | offline install source; do not hit PyPI |
| `tools/pybind11-2.13.6/` | pybind11 2.13.6 sources | build dependency source |
| `/opt/hpcc` | HPCC 3.9.0.31 stack (driver 3.6.11), `ht-smi` | GPU tooling: `ht-smi` (8x Mars X203, 64 GB) |

Known issue: `docs/GIT-TOOLING-tj112.md` (in the ITW repo) says
"activate with `source $W/env_v3.sh`" for git — **that is wrong**:
`env_v3.sh` exports no `GIT_*` variables. Use the wrapper in the table
above (or export `GIT_EXEC_PATH=tools/git-portable/usr/libexec/git-core`
yourself). This MANIFEST supersedes that line.

Python: `/opt/conda/bin/python` (3.10). Models under `/private/zenghua/`:
`Qwen3-0.6B`, `Qwen3-8B`, `Qwen3-30B-A3B-Instruct-2507` (+`-int8`),
`Qwen3-32B`, `Qwen_Qwen3-235B-A22B-Instruct-2507` (+`-int8`).

## 3. WORKTREE RULES

### Layout (xstream root `/private/zenghua/worktrees-xstream-20261207` = `$W`)
- `env_v3.sh` — **the campaign env** (source it first): exports `W`, `QREPO`,
  `IL`, `HPCC_PATH`, `LD_LIBRARY_PATH` (infinicore/infinilm/build-prefix +
  hpcc + ompi + conda), `PYTHONPATH` (`shim-v3:` + InfiniLM/python), `PY`,
  `V=$W/shim-v3`. (`env_xstream.sh` is the OLDER v0 env for
  `infini-torch-shim`; do not use it for shim-v3 work — finding F-4.)
- `shim-v3/` — the working tree that is measured and published (infinitorch
  package, `vendored_vllm/`, `tests/`, `notes/`, `leg-campaign/`, `profile/`,
  `artifacts/`, `snapshots/`). NOT a git repo; identity = md5 manifests and
  published tarballs. Raw hcTracer output lands in `shim-v3/tracer_out*`
  (multi-GB; never ship it).
- `InfiniTensorWorktree-qwen3-235b/` (= `$QREPO`) — the git repo, branch
  `adapt/qwen3-235b-mars`. `InfiniCore/` and `InfiniLM/` are **vendored
  trees tracked in-tree** (`git ls-tree HEAD InfiniCore` shows `tree`, NOT
  `commit`), even though `.gitmodules` exists. So the submodule flow
  (`pin_worktree.sh`, `git submodule update`) DOES NOT APPLY; a pin = commit
  the leaf trees. No remote is configured here (no internet, section 1).
- Other roots: `infini-torch-shim/` (v0 shim), `build-p0/`,
  `leaf-archive-20261210/` (experiment junk archived OUT of the repo),
  `cptp4-tagstage/` (tag tarball staging). Sibling roots on Lustre:
  `worktrees-famars-20261209/`, `worktrees-iso-20261206/`,
  `FROZEN-AB-B1B2-20261207/` (has its own `MANIFEST.md` + `.md5`),
  `staging/` (bundles), `facts/`, `evaldata/`, `projects/`, `runs/`.

### Tag conventions (two live side by side — do not mix them)
1. **Release pins** (`vYYYY.MM.DD` annotated git tags, `lineage/<tag>.env`,
   `lineage.json`, `docs/lineage.md`, `scripts/lineage.sh verify`). Fields
   `TAG/PIN_IC/PIN_IL/STREAM/KIND/PARENT/BASE`. `KIND` is one of `pin`,
   `snapshot`, `fork`, `republish`. `lineage.json` currently ends at
   `v2026.11.25-infinilm-showroom-freeze`.
2. **shim-v3 snapshot tags** (`tags/vYYYY.MM.DD-shim-v3-*/` in the ITW
   repo): tree copy + `LOCK-<tag>.md` + `RESULT.md` + `<tag>.manifest.md5`
   (regenerated from the tarball bytes). The `<tag>.tar.gz` (+ `.sha256`)
   lives on Lustre (`cptp4-tagstage/<tag>/`), NOT in git (see section 1).
   These are NOT in `lineage.json`. On the pod they are untracked; in the PC
   clone (`itw-publish`) they ARE committed and carried by an annotated tag.
   Published so far: `v2026.12.08-shim-v3-m7`, `v2026.12.09-shim-v3-m9`,
   `v2026.12.10-shim-v3-m9-cpresume` (cp-resume, candidate c51915c9),
   and `v2026.12.10-shim-v3-m10-cptp4` (cp-tp4, candidate 425aded7;
   published to GitHub 2026-12-10, commit `d62a9a7` — see 4).

### Rules
- **Canonical files are byte-frozen.** A published harness/runner
  (`tests/m9_tp4_captured_runner.py`, `vendored_vllm/m9_tp4_captured.py` at
  its tag md5, ...) is never edited in place for a campaign. Campaign-owned
  derivatives get a new name (`tests/m9tp4_runner.py` = canonical harness +
  instrumentation only) and the baseline tree is md5-verified against the
  tag copy before iteration 1.
- **Levers go through apply/revert tooling** (`tests/m9tp4_apply.sh` /
  `m9tp4_revert.sh`): in-place overwrite that preserves owner/mode, with a
  per-iteration `.pre` snapshot under `leg-campaign/<suite>/iters/<iter>/`.
  Never hand-edit a lever file mid-iteration; never multi-lever before
  re-observe.
- **Scope is enforced by a hard constraint** (C1: manifest diff of
  `vendored_vllm/` + `tests/` must be a subset of `scope.editable`), run in
  yaml order with C2 parity on an INDEPENDENT workload and C3 tooling md5s
  before any metric gate.
- **Measurements are taken over ssh** (`autohelix_observe` runs
  `ssh tj-112 'bash .../tests/m9tp4_observe.sh'`); the baseline lives on the
  PC (`cp-tp4/baseline.json`, pinned + integrity-hashed). Every observation
  attaches the baseline path.
- **GPU etiquette:** cards 4-7 are the TP4 set; observe scripts fail closed
  on GPU tenants (`ht-smi` process table) and kill stale
  `tests/m9tp4_runner.py` processes first. Check `ht-smi` before launching;
  leave no runner behind.
- **Never edit measure scripts, `scripts/promo/`, or `autohelix/` as a
  performance lever**; tooling md5 changes are a constraint failure (C3).
- **Ship/land/retag is a human decision.** A campaign stops at
  `surpass_stop` and reports; it does not push.

## 4. CURRENT STATE (2026-12-10)

- Latest snapshot tag: **`v2026.12.10-shim-v3-m10-cptp4`** —
  CP TP=4 leg campaign `cp-tp4-profile-8b`, goal met at iter-2:
  `cp_tp4_decode_ms_tok` 154.64 -> 65.69 (L-capstream) -> **22.36**
  (L-capattn), independent re-run observe 22.52. Lever tree md5
  `vendored_vllm/m9_tp4_captured.py = 425aded77e6087fb03a168381390bd6b`.
  Evidence: `shim-v3/leg-campaign/cp-tp4/` (STATUS.md, ledger.jsonl,
  iters/, profile/). Known issues F-TP4-1..6 in the tag's RESULT.md
  (notably F-TP4-6: one-time 24.68 s first-step warm-up from the lazy
  attention-graph build).
  **Re-run on the frozen tree (2026-12-10, `m10-rerun-20261210-1739`):** 5
  independent unprofiled observes, all gates PASS (bitwise vs eager, votes
  match, 73 graphs/rank, md5 guard): 22.16 / 22.68 / 22.74 / 22.75 / 24.12 —
  **median 22.74, stdev 0.65, goal met 5/5**, reproducing the 22.36 gate
  value within 1.7%. Result on Lustre:
  `shim-v3/leg-campaign/cp-tp4/reruns/m10-rerun-20261210-1739/`
  (`RERUN-RESULT.md`, `rerun_result.json`) and
  `/private/zenghua/CP-TP4-RERUN-RESULT-20261210.{md,json}`. Rerun tool:
  `tests/m9tp4_rerun.sh <label> <N>` (md5-guards the tree, never edits it).
  **PUBLISHED (2026-12-10 17:49):** commit `d62a9a7` on
  `adapt/qwen3-235b-mars` (parent `edf074e`) + annotated tag
  `v2026.12.10-shim-v3-m10-cptp4` (tag object `d793be18`, peels to
  `d62a9a7`) are on GitHub, verified by `ls-remote` right after the push:
  remote branch `d62a9a7bcf8a79f3e89d0c439cfe54f4badc3667`, remote tag
  `d793be18ffe30f21969b07d4b6e6ea32a64896eb`. Payload was 953 files /
  13.4 MB compressed, largest blob 164 KB; the link came up on the 5th
  probe (4 x `http=000`) and carried it in ~70 s. Publish tool:
  `cp-tp4/publish.sh` (probe -> push -> verify-by-ls-remote; when checking an
  ANNOTATED tag, compare the tag OBJECT sha — peel with `^{}` to get the
  commit; comparing the commit sha against the tag ref is a false negative).
- Tooling finding: hcTracer is incompatible with the 4-thread-per-process
  TP4 harness (F-TP4-2) — `-t api,stream` kills threaded weight load, `-t
  api` SIGSEGVs at the first concurrent eager step. Use in-process
  instrumentation (`tests/m9tp4_diag.sh`, `M9TP4_TIMING=1`,
  `M9TP4_DEVTIME=1`) for attribution on that harness.
- **PUBLISHED (2026-12-11 12:20): freeze `v2026.12.11-shim-v3-m12-servefair-ni`**
  — commit `6c83ceb` on `adapt/qwen3-235b-mars` (parent `f8ecb90`) + annotated
  tag (tag object `cc664c28`, peels to `6c83ceb`), verified by `ls-remote`
  (tag OBJECT sha compared, per the annotated-tag rule above). Payload 1,171
  files; manifest.md5 1,167/1,167 byte-exact (hash-object vs index, and
  worktree-vs-manifest). Push needed 2 attempts on the degraded link
  (HTTP/1.1 + postBuffer 500 MB; attempt 1 died mid-upload with `curl 55`,
  attempt 2 carried it — same recipe as the m10 publish).
  Tree state frozen: M11.1 fair matrix (GATE PASSED + independent CP-TP4
  column reproduction 5/5 sane, deltas −6.0%…+5.2%, inside ±3–8% regime) and
  M12 NI-throw discipline (GATE PASSED: 5 unique NI sites on the Qwen3-MoE
  30B shim attempt, AST closure 13/13, dense guard clean; summary
  `M12-NI-SUMMARY-20261211.md`). PRUNE RULE from this tag on: tracer_out*/,
  workdir/, leg-campaign/*/profile/traces/, and model-dir blobs/symlinks
  (m8/qwen3-0.6B-1L weights/tokenizers — only the real config.json carried,
  as in m10) stay on Lustre; tag tarball sha256 ff242339…433ff0 at
  `worktrees-xstream-20261207/cptp4-tagstage/<tag>/`.
- Publish worktree on the PC: `C:\Users\thssz\itw-publish` (branch
  `adapt-publish` off `origin/adapt/qwen3-235b-mars`) — kept for the next
  publish; the main clone at `C:\Users\thssz\InfiniTensorWorktree` stays on
  `main` and must NOT receive tag commits (its vendored-tree checkout and
  gitattributes predate the tags/** -text rule).
- **M13 PUBLISHED + SCOPE AMENDMENT (2026-12-11 13:30): freeze
  `v2026.12.11-shim-v3-m13-stdnaming`** — commit `c45425b` on
  `adapt/qwen3-235b-mars` (parent `76536aa`) + annotated tag (tag object
  `091ee3a4`, peels to `c45425b`), verified by `ls-remote` (object sha).
  M13 = standard-form naming cleanup (`INFINITORCH_*` namespace, legacy names
  as silent aliases) + `ni.require_device()` structured decline, gated by the
  SHIMMING LEG reproduction: **S1 shim HF model (InfiniLM shim server,
  Qwen3-8B, graph ON, fid128) decode p50 18.65 ms/tok** vs history 20.06
  graph-on / 34.14 eager (final re-scoped run 13:24–13:26 +08; earlier runs of
  the same gate: 19.56, 18.98 — all inside the band) + **S3 NI decline**
  ((Qwen3MoE 30B, cpu)/(dense, cpu) declined at the API with structured
  ShimNotImplemented [device/cpu]; (moe, mars) proceeds structured).
  **CORRECTION (2026-12-11 13:51): Example-2/Scenario-2 instrument** — the
  vLLM scenario is infinitorch SHIMMING THE vLLM MODEL FILE
  (`vendored_vllm/vllm_qwen3_model_v3.py`, `import infinitorch as torch`)
  driven by `tests/m8_vllm_paged.py` stage gm84 (0.6B, I=128 O=128), NOT the
  vanilla vLLM server. Historical datum 203.03 ms/tok (M8 gm84; preserved at
  `artifacts/m8_vllm_paged_gm84.history.json`); reproduction measured
  **163.3 ms/tok** (−19.6%). The vanilla-server run from the first gate attempt
  (29.04 ms/tok with server defaults; 6.77 with the fair-matrix recipe) is
  retained only as a mis-scoped-instrument lesson in
  `leg-campaign/m13/M13-STANDARD-NAMING-RESULT.md`. The amended notes + driver
  live on Lustre (`shim-v3/notes/QUICKSTART-infinitorch.md`,
  `shim-v3/tests/run_m13_gate_20261211.sh`); the refreshed stage (tarball sha
  32fc73ab19cbfdf3c786f84756b868c9c8788bba207ffe89785586418d0baaba, manifest
  1184/1184) sits at `cptp4-tagstage/v2026.12.11-shim-v3-m13-stdnaming/` —
  the published tag object still peels to `c45425b` (freeze of record); the
  correction rides the next freeze per the no-tag-rewrite rule.
  **Operator scope amendment: the reproduction requirement is the SHIMMING
  LEG only** — the vendored-vLLM leg (S2) ran supplementary and matched
  history (6.77 vs 6.82 ±8%) but is not an M13 gate requirement; the driver
  now runs it only with `M13_RUN_S2=1`. F-M13-1 recorded: g_m4 replay-decode
  instrument parity break PRE-DATES M13 (A/B on the m12 tag snapshot tree:
  identical failure) — renames exonerated; bisect CapturedStaticDecoder as
  follow-up. Amended notes on Lustre:
  `shim-v3/leg-campaign/m13/` + `/private/zenghua/M13-STANDARD-NAMING-RESULT.md`;
  refreshed tag stage (tarball sha256
  f4b7886bfda21aab5ccbd845c41930320dcdf2a241687c26a8e7cf6747ae31e9,
  manifest.md5 1184/1184) at `cptp4-tagstage/v2026.12.11-shim-v3-m13-stdnaming/`;
  quick start: `shim-v3/notes/QUICKSTART-infinitorch.md`.
- Session notes at the top level (`SESSIONS-*-<date>.md`,
  `session-*.md`, `*-summary-*.md`) are historical hand-offs; read the
  newest by date, trust this MANIFEST for rules.

## 2026-12-11 18:2x +08 - M14 publish: v2026.12.11-shim-v3-m14-cpbackend (captured_tp engine)

- **M14 GATE PASSED** (all six stages, host tj-112, 16:43-17:38 +08; driver
  shim-v3/tests/run_m14_gate_20261212.sh, marker M14_CP_BACKEND_GATE_DONE
  rc=0). The captured_tp engine (infinitorch/backends/captured_tp.py) is
  the CP captured-TP4 path as an EXPLICIT underlying engine: attach -> warm ->
  generate -> stats -> release; frozen module md5 961917921f... verified at
  attach; attach-time structured declines (MoE / <4 cards / non-dense /
  arena overflow); one engine per process (F-M9-13). model.generate()
  untouched; no ackend= kwarg.
- **G-D ladder (J1 acceptance)** vs the M11.1 served column (+-8%), 5/5 in
  band, 0 lazy builds, votes+parity clean: fid128 24.51 (25.15) /
  in2k_128 28.21 (26.86) / in2k_512 29.58 (28.25) / in4k_128 31.54 (30.52) /
  in4k_512 33.37 (31.45) ms/tok, server-internal accounting; 201,960 attn
  graphs/rank, 0 eager fallbacks. **G-F** native leg (client-side family):
  27.11 <= 31.89 band, 10/10, 0 errors, 1280 tok.
- Publish (this PC, per operator "push via local pc"): tag dir
  	ags/v2026.12.11-shim-v3-m14-cpbackend/ committed in
  4c4bf71 (freeze of record) after 2ac0c42 (m13 tag-dir corrections
  riding this freeze per the no-tag-rewrite rule). Manifest 1208/1208
  verified byte-exact vs the tarball re-extraction (md5 per file: 0
  mismatches). Lustre original: cptp4-tagstage/v2026.12.11-shim-v3-m14-cpbackend/,
  tarball sha256 901b50f2d49dc9abe9e72e5ad003da35962d555db53f4045be52c904eeefbe04.
- Result notes: shim-v3/notes/RESULT-M14-cpbackend-20261211.md +
  QUICKSTART Example 4 (shim-v3/notes/QUICKSTART-infinitorch.md).
- Both legs ON DEMAND: R1 via captured_tp.attach(...) (Example 4), R2 via
  the G-F invocation; markers logs/m14/M14_CP_PHASE_DONE /
  M14_BPPROD_ON_DEMAND_DONE sequence the host.

### 2026-12-11 19:0x +08 - repo hygiene: tarballs dropped from git (4ce8552)

The m14 freeze push exposed the pack-weight problem (~200 MB): tag dirs
carried *.tar.gz blobs (m13 21 MB, m14 34 MB, plus m9/m10/m12 tarballs and
the m7/m9 snapshot tarballs duplicated in every tag's shim-v3/snapshots/).
Commit 4ce8552 removes all tracked tar.gz blobs - matching the m10/m12 rule
as written (tarball NOT in git; Lustre tag stage is the archive of record;
sha256 of every removed tarball already recorded in the tag LOCK docs and
this MANIFEST). Forward removal only: past history still carries the blobs;
a history rewrite / server-side repack remains a human decision. Future
freezes: commit the tag dir WITHOUT the tar.gz (keep LOCK/RESULT/manifest/
gate artifacts), Lustre keeps the tarball.

### 2026-12-11 19:1x +08 - Lustre tarball cleanup (operator request)

Deleted on tj-112 (Lustre, cptp4-tagstage/): all 12 tar.gz files (~127 MB):
the m10/m12/m13/m14 top-level tag tarballs, the m7/m9 snapshot tarballs
duplicated in each tag's shim-v3/snapshots/, plus the leftover m12 staging
extraction dir (x/) and /tmp transfer copies. Kept: every tag's full
shim-v3 tree, manifest.md5, LOCK/RESULT docs, gate artifacts - tag stage
now 81 MB total (was 208 MB). NOTE: the recorded tarball sha256 values in
LOCK docs are no longer re-hashing material; the tag trees + manifests are
the verification of record (manifest can re-derive the tree md5 set).
Publishing-clone working tree tarballs also deleted (untracked since
4ce8552).

### 2026-12-11 20:3x +08 - M14 addendum: native leg column measured + quickstart perf matrix

- **InfiniLM native column filled** (was fid128-only): production entry over
  the full 5-cell ladder, cards 0-3, tune4 envs, client-side streaming
  accounting (tests/run_native_column_20261212.sh, one server start,
  19:46-20:25 +08 incl. one failed start fixed by exporting HPCC_PATH=/opt/hpcc
  - required by the vllm_mars kernel bridge; the M11/G-F recipes inherited it
  from env_v3.sh). Measured: fid128 28.86 (M11 anchor 28.99 reproduced),
  in2k_128 38.27, in2k_512 38.99, in4k_128 46.05, in4k_512 46.85 ms/tok.
  Native is slower than the shim graph-on in every cell (+62% fid128 ->
  in4k_512 context slope). Artifacts: shim-v3/artifacts/m14/native_column_20261212/.
- **QUICKSTART-infinitorch.md updated**: new section "Perf matrix -
  infinitorch shim / InfiniLM native / vLLM (campaign cross)" (3+1 legs x
  5 cells with accounting caveats); Example 4 = native leg (PRIMARY
  on-demand leg), Example 5 = captured_tp engine; heading corruption of the
  first Example 4 append fixed.
- Doc-only; rides the next freeze per the no-tag-rewrite rule.

### 2026-12-11 19:5x +08 - ARCH doc: infinitorch shim vs InfiniLM native (+ captured_tp third column)

New: shim-v3/notes/ARCH-shim-vs-native-20261211.md - Mermaid-architected
comparison of the two stacks (entry point, op dispatch/NI discipline, KV
memory, graphs, TP, deployment shape), decode-step sequence diagram, memory
architecture, the captured_tp engine as the shim's own TP4 backend, and a
which-stack-when table tied to the quickstart perf matrix (3+1 legs).
Quickstart gained a cross-ref under the perf matrix. Doc-only; rides the
next freeze.

### 2026-12-11 21:0x +08 - QUICKSTART Example 6: shimming a FOREIGN model.py (editing recipe)

New Example 6 in shim-v3/notes/QUICKSTART-infinitorch.md: the two ways a
foreign model file meets the shim - 6a HF modeling file bound WITHOUT edits
(from_modeling_file: AST inventory -> template bind, fails loudly on
drift); 6b foreign engine model.py (vLLM-style) vendored with the import
flip (import infinitorch as torch) + facade wiring + recorded bridge hops,
M8 discipline (structure frozen, only shape-only hops bridged, sanctioned
ops only, parity before perf, NI ledger enumerates YOUR file's missing
surface). Sections reordered: Perf matrix, Examples 1-6, config reference.
Doc-only; rides the next freeze.

### 2026-12-11 21:2x +08 - ARCH HTML (self-contained, mermaid inlined)

notes/ARCH-shim-vs-native-20261211.html - standalone HTML render of the
arch doc (mermaid.min.js 10.9.1 inlined, 3.3 MB, renders offline; verified
via headless-Edge screenshot: 3 diagrams + 2 HTML tables render). Same
content as the .md; source of truth stays the .md, the HTML is generated
(build_arch_html.py + fix_arch_html_tables.py on the publishing PC).

### 2026-12-11 21:4x +08 - CORRECTION: the "BP"/"shim server" leg is InfiniLM, not infinitorch (docs unlabeled black box opened)

Reading tests/eval_8b_server_infinilm_paged.py shows it imports
infinilm.infer_engine + infinicore and NEVER infinitorch: it is InfiniLM's
own InferEngine (paged KV, enable_graph_compiling) in a test-owned OpenAI
shell. Docs corrected (doc-only):
- QUICKSTART Example 1 retitled "the InfiniLM paged engine in the TESTS
  server (campaign BP leg)" with the naming warning, the black box opened
  (engine construction, endpoints, greedy/lock, probe-subtraction
  accounting + the probe-doubles-prefill caveat, BP_DECODE_ONLY F-M9-8a
  mode, teardown note) and the full env-knob table (BP_TP/BP_DEVICE_IDS/
  BP_ENABLE_GRAPH/EVAL_*).
- Perf-matrix column relabeled "InfiniLM paged engine (tests server,
  graph-on)" + a note that NO 8B column in that matrix runs infinitorch;
  infinitorch 8B = captured_tp column; infinitorch HF/vLLM-model shim =
  0.6B gm84 instrument.
- ARCH md/html: campaign naming-trap callout added; which-stack-when row
  and sequence-diagram label fixed. HTML regenerated (mermaid inlined).
Rides the next freeze per the no-tag-rewrite rule.

### 2026-12-11 21:1x +08 - QUICKSTART editorial pass

Whole-document pass after the day's accretion: header now says six examples;
the surface table rebuilt to FIVE rows (BP/IL-paged-tests-server with the
misnomer warning, IL native production entry, VL, captured_tp engine,
infinitorch model-file instruments) each marked whether infinitorch runs
inside; two corrupted paths fixed (tab-ests/, n-otes/ from an earlier append);
doubled separators collapsed; matrix section retitled "the campaign legs
crossed"; Example 6b no longer restates Example 2's gm84 numbers;
companion-docs footer added. No content removed; naming made consistent
("IL paged tests server" everywhere). Doc-only; rides the next freeze.

### 2026-12-12 15:0x +08 - PLAN-M15 added: shimmed model.py REGISTERED in the vLLM package, Infini stack underlying

notes/PLAN-M15-vllm-registered-shim-20261212.md - the never-measured leg:
infinitorch-shimmed qwen3 model file resolved through the REAL vLLM model
registry (mars platform build = Infini stack underlying), ops dispatched to
ic inside the package's engine. Scope: recon-first (G-0 tensor-boundary
map: does from_torch zero-copy apply to vllm-mars tensor types - go/no-go
before effort), v4 package-native shim edition (facade removed), registry
wiring (registry entry or recorded patch), NI completeness in-package,
parity vs gm-family, perf fid128 vs SAME-DAY vanilla registered reference
(no historical anchor exists - first measurement; shim/vanilla ratio is
the datum), ladder if sane. TP1 only (0.6B first-break, then 8B on one
card); TP4 deferred to M15b (shim template has no sharding/collective).
Planning doc only; no gate run yet.

### 2026-12-12 15:4x +08 - M15 SUPERSEDED by operator: now the InfiniLM ENGINE EXPANSION hosting the shimming instance

PLAN-M15-vllm-registered-shim-20261212.md is WITHDRAWN before execution
(removed from Lustre notes/ and local staging; its git-era footprint is
only the MANIFEST paragraph above). M15 is now
notes/PLAN-M15-il-shim-engine-20261212.md + draft
notes/M15-il-shim-engine-ARCH-draft.html: the infinitorch shimming instance
(Python Qwen3ForCausalLM, ic-backed params) hosted BY the InfiniLM
production engine via a new ExternalModelProvider hook (C++). Enabling
insight: InfiniLM model state is ALREADY infinicore tensors - same handle
space as the shim's zero-copy views - so the boundary collapses to ONE
C++<->Python crossing per decode step. Engine keeps scheduler/paged-KV/
DistConfig TP/API; delegates the forward; EXPOSES paged-attention kernels,
collectives, and device allocation to the provider. Phases: P0 vendor
design review (blocking) -> P1 TP1 graphs-off 8B fid128 -> P2 DistConfig
TP4 via infinitorch.dist il_engine lowering (new; cross-checked vs
captured_tp bitwise anchor) -> P3 provider-side graphs -> P4 full ladder.
Gates G-A..G-H; artifacts m15/; markers M15_IL_SHIM_ENGINE_DONE /
M15_TP4_DONE. Dist semantics note: il_engine completes the infinitorch.dist
lowering table (noop/vllm_tp/infiniccl/il_engine); InfiniLM DistConfig is
not directly lowerable for a Python model - the expansion is what makes it
meaningful. Rides the next freeze.

### 2026-12-12 15:5x +08 - M15 FINAL SHAPE: four-phase shimming ladder + IL engine expansion as Phase 4 (operator phase order)

notes/PLAN-M15-shim-phases-20261212.md (+ draft
notes/M15-shim-phases-ARCH-draft.html) replace both earlier M15 drafts.
Operator-specified phase order, each phase adding exactly ONE difficulty,
gated before the next, every reference leg measured same-day:
- Phase 1 HF shimming @ TP=1: HF modeling file bound (from_modeling_file),
  8B one Mars card, minimal OpenAI shell; reference = same-day BP-TP1;
  NI ledger closed vs AST inventory. Capture/graph POST-M15 (F-M13-1 first).
- Phase 2 vLLM shimming @ TP=1: v4 registered shim edition (facade removed)
  in the real vLLM package; boundary recon GO-gated; 0.6B gm84 parity then
  8B TP1 shim/vanilla ratio (same-day vanilla mandatory).
- Phase 3 vLLM shimming @ TP=4: infinitorch.dist + vllm_tp lowering; shard
  plan = M14 _SHARD_PLAN (bitwise-proven); 8B TP4 ladder, shim/vanilla ratio.
- Phase 4 InfiniLM ENGINE EXPANSION (the culmination, kept per operator):
  ExternalModelProvider hook (C++) hosts the shim instance - engine keeps
  scheduler/paged-KV/DistConfig TP/API; il_engine lowering (DistConfig TP4
  of the shim, parity vs captured_tp bitwise anchor); provider-side graphs;
  full ladder. Vendor-dependent, sequenced last; D0 sign-off blocks D-work.
Markers M15_P1/P2/P3/P4_DONE -> M15_SHIMMING_PHASES_DONE. Both earlier M15
plan files removed (withdrawn/folded). Rides the next freeze.

### 2026-12-12 15:5x +08 - M15 clarification: the Phase-1 instance is provider-ready by construction (operator question)

PLAN-M15-shim-phases-20261212.md updated: the Phase 1 (HF shim @ TP1)
instance is THE SAME object Phase 4 hosts via ExternalModelProvider - the
minimal shell is a temporary host; the instance exposes the provider-facing
surface (init/step/load_weights, ic-backed params) from day one. Phase 4 =
hosting swap, not a rewrite. Early-D0 contingency recorded: if InfiniLM
signs off early, Phase 1 may run directly as a provider instance. Why
provider-first-for-everything does NOT hold: ExternalModelProvider is
InfiniLM-specific - Phases 2/3 are vLLM-package legs structurally (vLLM's
own registry is their hosting mechanism); provider-first would also block
all measurements behind vendor sign-off. Doc-only; rides the next freeze.

### 2026-12-14 02:1x +08 - m15b-ff-m4-aringraph publish (5ecd3d6) - captured TP4 decode serving; GOAL SURPASSED

Freeze v2026.12.14-shim-v3-m15b-ff-m4-aringraph = the M15b facade-fusion
REARM resolution on the shim TP4 leg (Qwen3-8B, tj-112, cards 0-3):
captured TP4 decode serving via per-position AR-in-graph piecewise runner
crossed the campaign stop rule - ledger iter-8 surpass_stop.
- Wall: 3 tool-routed observes 14.8658/15.0402/14.9043 (median 14.90 ms/tok,
  ±0.5%) = 0.80x the native paged reference (18.7039, baseline reproduced
  same day, 1.32% drift) and 0.091x the eager iter-6 band (163.81); lock
  reproduction post-clean 14.6677. Sanity 10/0err/1280tok + R-H' proofs +
  coherent votes every run; g2-span parity BITWISE at p=8/96/128 (proto).
- Root causes fixed en route (each proto-reproduced then serving-verified):
  FF-M1b proto feed-wiring (layer-0 static + segB residual chain); FF-M2c
  pool-axis KV scatter (shape[2]=KVH vs shape[1] - the p=256 OOB SIGABRT
  that blocked capture AND eager arms identically; REFUTES the recorded
  shim-tier-cannot-be-captured blocker conclusion); ctx table_t retention;
  sweep block-table off-by-one. FF-M4 AR-in-graph on a dedicated captured PG
  (design law 4 revised - probes v2-v4); FF-M4b lazy chunk pools (the
  (512,128) io-point OOM).
- IO de-risk: block crossings 256/512/768 clean; (514,128) = 14.6195;
  (514,512) = 126.52 mixed-regime (CAP_MAX coverage knob, not a defect).
- Stage: Lustre cptp4-tagstage/v2026.12.14-shim-v3-m15b-ff-m4-aringraph/
  (tarball sha256 4c94d602... NOT in git - redundant with the committed
  tree, m12 rule; manifest.md5 1505/1505 verified).
- Caveats: speed + self-consistency gates only - eval/quality pass on
  correct-KV tokens recommended before promotion. Generic decode graph
  policy planned next (PLAN-generic-decode-graph-20261214.md, in-tree
  profile/) to remove the CAP_MAX coverage class before the full
  io-length ladder.
