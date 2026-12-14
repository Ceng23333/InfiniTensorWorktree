# C610 PORT — patch series for the InfiniTensorWorktree freeze deliverable

These patches adapt the `v2026.12.14-shim-v3-m15b-clean-freeze` deliverable
(commit 54c9ea48) to run the M15 seam quickstart (Recipes A/B/C) on **C610**
(4× Denglin ZL340 QUAD, `--device qy`, dl-vllm image, py3.12). Executed and
verified 2026-12-14: Recipe C surface check PASS, Recipe A TP4 GENERIC full
serve 10/10 @ 184.96 ms/tok (see STATUS docs in `c610-port/`).

## Apply (on a refined deliverable checkout)

```
git am --keep-cr /path/to/c610-port-patches/000*.patch
```

`--keep-cr` (or `git config am.keepcr true`) is REQUIRED: the vendored IL
files carry CRLF content; without it `git am` strips the CRs from patch
lines and 0003 fails to apply (plain `git apply` is unaffected).

Series (in order):

| patch | content |
|---|---|
| 0001 | **P6** — `shim_engine.py`: device type from `INFINITORCH_DEVICE_TYPE` (default `mars`), 5 sites |
| 0002 | **P6b** — env-selected device type across the shim tree (device twin alias map, cuda stand-in, tensor dtor inference, ni supported-devices, 3× qwen3 model, vllm_compat_il pool bind) |
| 0003 | **P9** — vendored IL seam layer: `InfiniLM/python/infinilm/**` replaced by the live-IL python that carries the M15 W3' `model_backend` seam wiring (base_config knob + model_runner shim slot). Without it, `--model-backend shim` is silently ignored. Key-file md5s match tj-112 live: base_config `374487b3…`, model_runner `7cceef23…` |
| 0004 | **tooling** — `c610-port/`: setup/patch/runners/pollers/probes/teardown + PLAN/STATUS records |

## Post-apply steps (NOT expressible as git patches)

1. **Native device build (P10, binaries)** — the freeze ships source only;
   `_infinicore` / `_infinilm` py312 builds come from the C610 build root:
   ```
   UNI_IL=<unified-20261117>/InfiniLM/python
   cp $UNI_IL/infinicore/lib/_infinicore.cpython-312-x86_64-linux-gnu.so InfiniLM/python/infinicore/lib/   # if using the unified infinicore wrapper
   cp $UNI_IL/infinicore/lib/libinfinicore_runtime.so            InfiniLM/python/infinicore/lib/
   cp $UNI_IL/infinilm/lib/_infinilm.cpython-312-x86_64-linux-gnu.so  InfiniLM/python/infinilm/lib/
   ```
   Note (P2): the freeze IL's own `infinicore` wrapper requires
   `_infinicore.Device.Type.MARS`, absent from the qy build — at runtime,
   `infinicore` resolves from a device-matched wrapper tree (unified-20261117
   on C610) placed AFTER `InfiniLM/python` on `sys.path`; `infinilm` (seam
   layer) resolves from THIS tree first. A refined deliverable that ships a
   multi-device infinicore wrapper makes this substitution obsolete.
2. **Runtime contract** (all in `c610-port/runner-recipe*.sh`):
   - env: `INFINITORCH_DEVICE_TYPE=qy`, `INFINILM_SHIM_BACKEND=1`,
     `INFINITORCH_SHIM_ROOT=<tree>`, `INFINITORCH_M15_INSTANCE=vllm|hf`,
     capture arms `INFINITORCH_M15_TP_CAPTURE/TP_GENERIC=1` (Recipe A),
     `INFINITORCH_M15_HF_MODELING=<transformers modeling_qwen3.py>` (Recipe B
     pin; default is tj-112's conda path — P11).
   - `PYTHONPATH`: tree → tree/vendored_vllm → tree/InfiniLM/python →
     device-matched infinicore wrapper tree.
   - `LD_LIBRARY_PATH`: device SDK lib → device build root lib →
     infinicore/lib → infinilm/lib → torch lib.
   - Container: `dl-vllm-minicpm5-16a3-qy:v2026.09.21`, `--runtime dlrt`,
     `DL_DEVICES`/`DENGLIN_DEVICES` pin the cards.
3. **Probe dataset**: `evaldata/gsm8k200/default_test.jsonl` (from tj-112
   `/private/zenghua/evaldata/`).

## Provenance anchors

- tracked tarball sha256 `c5c063ae…` · IL tree archive sha256 `568fe77b…`
  (= IL_TREE 62db3a86, MANIFEST pin) · freeze shim_engine md5 `2060fe0d…`
  (= LOCK md5 of record).
- Full deviation ledger: `c610-port/PLAN-C610-recipeAB-20261214.md` §1 and
  `c610-port/STATUS-C610-recipeAB-20261214.md`.
