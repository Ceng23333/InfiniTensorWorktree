# STATUS — Recipes A & B executed on C610 (qwen3-8b, `--device qy`) — 2026-12-14

Plan: PLAN-C610-recipeAB-20261214.md · Startup proof: STATUS-C610-recipeC-20261214.md
Operator authorization for killing stale processes was given mid-run
("kill old process is ok") — applied to the two tenant containers and the
wedged Recipe B attempt (see §B).

## Recipe A — serve GENERIC arm (TP4, cards 0–3): **FULL REPRODUCTION**

Launch: `runner-recipeA.sh` (port 8894, `--device qy --tp 4 --model-backend
shim`, container `c610-recipea-gg`, `INFINITORCH_DEVICE_TYPE=qy`,
`TP_CAPTURE=1 TP_GENERIC=1`). Bring-up READY ~40 s.

All startup gates green (quickstart contract, ×4 ranks):

```
SHIM_TP_RANK_INIT rank=0..3 card=qy:0..3 pool=128x256 kvh=2 weights=399 mode=process
TP_GENERIC rank=N: G-A rope-table assert OK p=0/1/127/255/4095 win=4096
TP_GENERIC rank=N: G-B startup capture done graphs=36 win=4096 wall=0.6s
TP_GENERIC rank=N: G-C probe p=8/96/128 tok_match=True   (3/3 per rank)
```

Measured observe (`gg_shim_tp4_c610`, gsm8k200 ×10 @128 tok, warmup 1):

| metric | C610 qy (this run) | tj-112 Mars anchor |
|---|---|---|
| decode ms/tok (p50, client-side) | **184.96** | 17.46 (GENERIC) |
| requests / errors / tokens | 10 / 0 / 1280 = expected | — |
| TTFT (first req) | 3.24 s | — |
| per-request e2e | ~26.7 s | — |
| graph capture | 36 graphs, 0.6 s | 36 graphs, 0.3 s |

**First C610 qy observation of the seam leg** — no prior qy anchor existed;
the Mars anchor is cross-device context, not a gate. 4,176 decode steps
logged; teardown clean (all 4 GPUs back to 289 MiB baseline, no leaks).
Artifacts: `artifacts/c610/recipeA_20261214/` (probe JSON, full server log,
dlsmi at/after teardown, container env).

## Recipe B — HF-bound instance (TP1): **startup PASS, measured leg blocked**

Gates (exact quickstart contract):

```
[m15-seam] instance H (HF-bound) up 17s (399 tensors)
[m15-seam] ShimInferEngine ready: instance=hf model=/models/Qwen3-8B
```

399 tensors = the tj-112 record. The probe then wedged: 3 chat completions
served (200 OK), the 4th request made no progress for >20 min (GPU resident
but no completions; hf-bound TP1 thread mode decode does not advance on qy).
Killed under operator authorization. NOT retried in this session (host was
needed for Recipe A); the wedge is recorded as open item **O-B1** — first
suspects: the in-process step dispatch loop on the qy torch build, or
hf-bound eager decode hitting an unimplemented-but-silent path on qy.

## Port ledger (new entries this run)

| # | deviation | evidence |
|---|---|---|
| P6 | shim_engine.py: 5 mars sites → `INFINITORCH_DEVICE_TYPE` env (default mars); orig md5 `2060fe0d…` = LOCK's md5 of record | patches/c610-port-shim_engine.diff |
| P6b | same env sweep across 8 shim-tree files (device twin map, cuda stand-in, tensor dtor, ni surface, 3× qwen3 model, vllm_compat_il pool bind) | patches/c610-port-p6b.diff |
| P9 | **freeze delivery gap**: the M15 W3' `model_backend` seam wiring (base_config + model_runner shim slot) exists ONLY in the live tj-112 IL worktree — it is NOT in the published freeze IL tree (62db3a86; its 9 patches predate the seam). C610 grafts `infinilm/` python from the live tree (tar md5 `54abcfd8…`; base_config `374487b3…`, model_runner `7cceef23…` = tj-112 live md5s) | graft-p9.sh, graft-p9-fix.sh |
| P10 | native `_infinilm`/`_infinicore` py312 .so grafted from C610 unified-20261117 build root | P3 extension |
| P11 | Recipe B HF pin via documented knob: `INFINITORCH_M15_HF_MODELING=<image transformers 5.14.1 modeling_qwen3.py>` (shim_engine's default is tj-112's conda path) | runner-recipeB.sh |
| — | tenant containers `c610-16a3-tp1-small`, `try2b-default-attn` removed under operator authorization | dlsmi before/after in artifacts |

**P9 matters beyond C610**: any device assembling from the published freeze
alone gets a server that silently IGNORES `--model-backend shim` (falls back
to native — exactly what our first B attempt did) — the quickstart recipes
require the live-IL seam wiring. Recommend a follow-up publish of the seam
wiring into the vendored IL tree (pod-side, house rules).

## Host state after run

All 4 GPUs at 289 MiB baseline; containers removed: c610-recipea-gg,
c610-recipeb-hf, c610-16a3-tp1-small, try2b-default-attn. tj-112 untouched
since the abort at 14:52 (verified clean, 8/8 Available).
