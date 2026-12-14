# PLAN — Quickstart Recipes A & B on C610 (qwen3-8b, `--device qy`)

Written 2026-12-14 +08, after the Recipe C startup proof passed on C610
(`SERVE_SURFACE_CHECK_PASS`; see STATUS-C610-recipeC-20261214.md).
Source recipes: `notes/QUICKSTART-shimming-generic-20261214.md` @ freeze
`54c9ea48` (tag v2026.12.14-shim-v3-m15b-clean-freeze) — Recipe A = serve
GENERIC arm (TP4), Recipe B = HF-bound instance (TP1 diagnostic). Port rule
per user: **switch the `--device` arg** (`mars` → `qy`); every other
deviation is recorded below.

## 0. Where the stack lives on C610 (assembled & verified)

```
/home/admin01/workspace_c610/shim-freeze-20261214/
├── v2026.12.14-shim-v3-m15b-clean-freeze.tracked.tar.gz  (sha256 c5c063ae… ✓)
├── il-tree-m15b.tar                                      (sha256 568fe77b… ✓, git archive of IL_TREE 62db3a86)
├── tree/                        ← THE PORTED STACK (GG_STAGE for all runs)
│   ├── infinitorch/             (freeze, tracked tarball)
│   ├── vendored_vllm/           (freeze, tracked tarball; lib/_m9dist is cp310!)
│   ├── shim_engine.py           (freeze blob dd5fb41a — MARS hardcoded at L124/L940)
│   ├── InfiniLM/python/infinilm/          (freeze IL — shim-capable server + 9 patches)
│   ├── InfiniLM/python/infinicore.mars-era-src/  (set aside — expects Type.MARS)
│   └── tests/                   (probe drivers, gg_ladder, serve-surface check)
├── synthetic-moe-idx/           (Recipe C mechanics fixture)
└── recipeC_surface_check.py, runner-recipeC.sh, setup-il.sh
```

Runtime binding (container `dl-vllm-minicpm5-16a3-qy:v2026.09.21`, py3.12):
`sys.path` = tree → tree/vendored_vllm → tree/InfiniLM/python (infinilm,
freeze) → `/uni/InfiniLM/python` (infinicore, unified-20261117 — matches the
qy `_infinicore.cpython-312.so`); `LD_LIBRARY_PATH` = dlgpu sdk +
infini-root/lib + torch lib. Proven by the surface-check import chain.

## 1. Recorded port deviations (ledger — extend, never hide)

| # | deviation | why | proof/anchor |
|---|---|---|---|
| P1 | IL tree from git `54c9ea48:InfiniLM` (not in tracked tarball) | tarball = shim tree only | il-tree tar sha256 568fe77b… vs IL_TREE 62db3a86 |
| P2 | `infinicore` python pkg from unified-20261117 tree; freeze wrapper set aside (`infinicore.mars-era-src`) | freeze wrapper maps `"mars": _infinicore.Device.Type.MARS`; qy .so has no MARS type | surface-check import chain green |
| P3 | native `_infinicore.cpython-312…so` + `libinfinicore_runtime.so` grafted from C610 unified build (Dec-11 build, py312) | git tree carries source only; Mars .so wrong arch/API | cp into unified tree's infinicore/lib |
| P4 | CPU-only surface check ran WITHOUT dlrt runtime (plain container) | gate is CPU-only by design | dl-modprobe noise ignored |
| P5 | (Recipe C only) negative path used synthetic 2-layer qwen3_moe index | C610 has no sharded MoE ckpt; single-file minicpm5 no-ops by contract | recorded in STATUS doc |

**Pending deviations (this plan):**
| P6 | `shim_engine.py`: `_ic.device("mars", card)` → device-type from env (`INFINITORCH_DEVICE_TYPE`, default `mars`); `card=mars:` log lines follow the env | `--device qy` reaches the server, but the shim builds its own ic device object with a hardcoded "mars" | 2 code sites (L124, L940) + log lines |
| P7 | `vendored_vllm/lib/_m9dist.cpython-310…so` unusable on py3.12 | container py3.12 | TP1 (Recipe B) must be proven m9dist-free first; TP4 (Recipe A) needs a py312 rebuild from `build/m9dist` source or a recorded shim |

## 2. Hardware & tenancy (2026-12-14 15:0x)

- C610: 4× Denglin ZL340 QUAD (32 GB). **GPU 0**: try2b-default-attn
  container, ~7.1 GB held · **GPU 1**: c610-16a3-tp1-small, ~29.9 GB held
  (both Up 2 days, 0% util — NOT ours to preempt; mixed4096 STATUS already
  recorded them as another user's) · **GPUs 2, 3: FREE** (289 MiB baseline).
- Recipe A needs TP4 on cards 0–3 → **blocked until GPUs 0/1 free**.
  Quickstart discipline applies: preflight is fail-closed, no tenant
  preemption, `dlsmi` re-check before any measured phase.
- Recipe B is TP1 (one card) → runs NOW on GPU 2 (or 3), zero conflict.

## 3. Recipe B — HF-bound instance (TP1 diagnostic) — READY, run first

Steps:
1. **P6 patch**: env-selectable device type in `shim_engine.py` (recorded
   diff kept at `patches/c610-port-shim_engine.diff`; md5 of patched file
   recorded). No other file edited.
2. **m9dist audit**: grep the instance-H TP1 thread-mode import chain for
   `_m9dist`; expectation: TP1 thread mode never loads it (m9 = TP4 dist
   utils). If it does — stop, apply P7 first.
3. Preflight: `dlsmi` tenant re-check; pkill scoped to OUR names only
   (`c610-recipeb-*`) — never the tenants on 0/1.
4. Launch (quickstart Recipe B verbatim except port/dev/path): env block
   with `INFINITORCH_M15_INSTANCE=hf`, `INFINILM_SHIM_BACKEND=1`,
   `INFINITORCH_SHIM_ROOT=$GG_STAGE`, `INFINITORCH_DEVICE_TYPE=qy`;
   server `--device qy --model-backend shim --enable-paged-attn --cache-type
   paged --num-blocks 128 --block-size 256 --max-batch-size 1
   --disable-prefix-caching --ignore-eos --host 127.0.0.1 --port 8895`,
   `DL_DEVICES=2 DENGLIN_DEVICES=2`; log `/tmp/gb_serve_c610.log`.
5. Health (~2 min budget) → gates: `instance H (HF-bound) up <t>s (<N>
   tensors)` and `ShimInferEngine ready: instance=hf TP=…`.
6. Probe: `tests/leg_stream_probe.py --port 8895 --model qwen3-8b --leg
   gb_shim_hf_c610 --dataset <gsm8k200 jsonl — must be shipped to C610, not
   on the pod> --max-tokens 128 --limit 10 --warmup 1` (dataset: scp from PC
   `InfiniTorch/itw-publish/tags/…/evaldata` or tj-112
   `/private/zenghua/evaldata/gsm8k200/default_test.jsonl`).
7. Teardown: `pkill -9 -f inference_server.py` (ours), latency JSON lands
   first. Record ms/tok as **C610-qy first observation** (Mars history
   230.09 — no cross-device gate, context only).

Success: server READY, hf-bind gate line present, 10/10 probe success,
0 GPU-0/1 memory delta, ms/tok + full log archived to
`artifacts/c610/recipeB_20261214/`.

## 4. Recipe A — serve GENERIC arm (TP4) — BLOCKED on GPUs 0/1

Preconditions (all hard): GPUs 0–3 all free in `dlsmi` (or host claimed);
P6 patch in; P7 resolved (py312 `_m9dist` — rebuild from `build/m9dist`
source inside the image, or prove the GENERIC TP4 path loads it lazily and
rebuild only what's imported); gsm8k200 dataset staged on C610.

Steps (quickstart Recipe A verbatim, ported):
1. Env block: `TP_CAPTURE=1 TP_GENERIC=1`, `INFINITORCH_DEVICE_TYPE=qy`,
   GEMM `infiniops`, paged `native`, `INSTANCE=vllm`, `E2=0`.
2. Launch 4-rank server, port 8894, cards 0–3, log `/tmp/gg_serve_c610.log`.
3. Startup gates (all four ranks): `SHIM_TP_RANK_INIT rank=0..3 card=qy:0..3
   pool=128x256 weights=399 mode=process` · `TP_GENERIC rank=N: G-A rope-table
   assert OK …` · `G-B startup capture done graphs=36 …` · `G-C parity probe
   done matches=3/3`. **G-A/G-C failures ⇒ STOP, do not serve** (same rule).
4. Probe: `leg gg_shim_tp4_c610`, 128 tokens ×10, warmup 1 → record ms/tok
   (Mars anchor 17.46 GENERIC / 18.70 native paged; C610 has NO anchor —
   this is the first qy seam observation; also record native-paged qy
   reference separately if time allows).
5. Optional one-command variant `tests/shim_tp4_observe.sh` (needs its
   `ht-smi` calls ported to `dlsmi` — record as P8 if used).
6. Artifacts: `artifacts/c610/recipeA_20261214/` (log, probe JSON, gates).

**Deviated interim option (only if GPUs 0/1 stay occupied and a data point
is wanted): TP2 on cards 2–3**, same GENERIC arm, leg `gg_shim_tp2_c610` —
labeled a DEVIATION (changes TP world size + AR group; not recipe-A
evidence, seam-boot evidence only).

## 5. Risks / open questions (in attack order)

1. `import infinilm` server → shim dispatch on py3.12 (server code paths
   beyond the surface check; first exercised by Recipe B bring-up).
2. G-A rope-table bitwise assert on qy aten/MARS-split kernels (freeze IL
   carried mars MoE/aten patches — the aten split may not exist on qy).
3. GG capture on dlrt: torch CUDA-graph capture works on qy under vLLM
   (mixed4096 STATUS: FULL mode 11/11 captured), but the shim captures
   through `infinitorch.cuda` streams on the ic context — unproven.
4. TP4 AR via libinfiniccl on 4 ranks + `INFINILM_MARS_GEMM_BACKEND=infiniops`
   naming (env keys say MARS; values are backend names — audited before A).
5. `_m9dist` py312 rebuild toolchain inside the dl-vllm image (gcc/ninja).

## 6. Cleanup & provenance rules

- Only our containers/processes are touched (names `c610-recipe*`,
  our pids). Tenants on GPUs 0/1 are never preempted.
- No tag rewrite anywhere; the freeze commit stays `54c9ea48`; all port
  changes live in the C610 workspace + recorded diffs/ledger above.
- Every run archives: full server log, probe JSON, `dlsmi` snapshot,
  env dump, patched-file md5s.
