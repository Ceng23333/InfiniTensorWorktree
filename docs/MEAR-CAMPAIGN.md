# MEAR: HCCL-free TP all-reduce for Mars X203 — and how to reproduce the 2026-12-05 campaign

## What MEAR is
MEAR (memcpy-event all-reduce) replaces HCCL as the TP all-reduce for InfiniLM on Mars X203 GPUs.
It exists because **MetaX HCCL SIGBUSes at world_size 8 inside a thread-per-rank process** (both eager and
captured; fd-limit independent; repro pair in commits 38bb50a/1aeae2d) — so TP8 was impossible with any
HCCL-based backend. MEAR takes HCCL out of the picture entirely:

1. **Self-publish**: each rank `hcMemcpyAsync`s its input into a fixed slot of its own staging region
   (slot r, region r; regions/slots are preallocated at engine init — fixed addresses => capture-friendly args).
2. **Fresh event**: `hcEventRecord` on the rank stream after its copies, double-buffered (parity by call
   sequence) so no wait can ever catch a stale record.
3. **CPU spin-barrier** across the rank threads (single process, thread-per-rank; all threads are active so
   spinning is correct and ~100x cheaper than a condvar — this was worth 7.5x at 235B depth).
4. **Wait peers + reduce**: wait peers' parity events, then an unrolled fixed-order (rank-ascending) reduce
   kernel reads every rank's slot directly and writes the sum into the input buffer. Fixed ascending order =
   bitwise-deterministic across ranks.

## Platform facts it is built on (all verified by probes, see gates/STATUS.md 2026-12-05)
- Device kernels CANNOT write peer GPU memory on this stack (silently dropped, all styles) — so a
  vLLM-style flag-barrier kernel is impossible; the runtime copy engine CAN cross devices.
- Replayed device graphs drop ALL remote accesses (kernel reads and memcpy nodes) — so ARs must run as
  eager host segments between captured compute segments. MEAR sets
  `set_mars_allreduce_hook_capture_safe(false)` and the engine splits the graph accordingly.
- Remote reads work eagerly as direct/unrolled kernel arguments (never via local pointer arrays; never
  through null args — both break silently or fault).

## Enabling MEAR
    INFINILM_TP_AR_BACKEND=mear INFINILM_MEAR_SLOT_BYTES=4194304 INFINILM_MEAR_LIB=<libmear_kernels.so> <server launch>

Kernels: `gates/l3_p2p_ar/mear_kernels.cu` -> build with cu-bridge:

    HPCC_PATH=/opt/hpcc cucc -shared -fPIC -I$HPCC/include -I$HPCC/tools/cu-bridge/include -O2 -o libmear_kernels.so mear_kernels.cu

Larger-than-slot messages and non-fp dtypes fall through to libinfiniccl.

## Results (2026-12-05, int8 Qwen3-235B-A22B, TP8, graph mode)
- Mooncake gate (148 reqs @16k, streaming, MAXB=32): **106.5 out-tok/s vs same-pod vLLM-graph 163.0
  (ratio 0.653, gate >= 0.50 MET)**; TTFT p50 5.3 s vs vLLM 15.1 s (prefill ~3x faster). 0 errors both.
- vs the frozen old-pod vLLM int8 TP8 denominator (176.9): ratio 0.953.
- 30B campaign matrix vs vLLM (enforce-eager on this pod placement): seq32s 6.5x, seq32 5.2x, P8 5.3x, P32 3.5x.
- Determinism: IG2 3/3 identical, IG2b coherent; IG1 vs vLLM-int8 ref sim 0.702 / 0 garbage (accumulation-order
  difference vs HCCL — open item).

## Reproducing the campaign (30B TP4 and/or 235B TP8)
0. One-time per pod: apply the vllm_mars `mx_alignment` kwarg patch (see gates/STATUS.md 2026-12-05 19:10) and
   confirm /dev/shm >= ~1 GiB (else add the sitecustomize disk_usage fake — pod /dev/shm of 64 MiB breaks vLLM TP8).
1. Build: `bash gates/rebuild_infinilm.sh` (~2 min; needs build/prefix lineage libs + xmake bundle).
2. Baseline (alone — see coexistence note): GPUs 0-3/0-7, `--enforce-eager` on this pod placement:

       HPCC_VISIBLE_DEVICES=... CUDA_VISIBLE_DEVICES=... /opt/conda/bin/vllm serve <model> --tp N ... --enforce-eager

3. InfiniLM (alone): `bash gates/serve_infinilm_tp4.sh` (30B, GPUs 4-7) or `bash gates/serve_infinilm_tp8.sh`
   (235B int8, GPUs 0-7) with `INFINILM_TP_AR_BACKEND=mear` and graph env (`--enable-graph`,
   `INFINI_COMPILE_MAX_SEQ=1024`, `MAXB=32`, `CACHELEN=16384`, `NBLOCKS=1024`).
4. Cells + gate: `SERVE_TAG=tp8 MODEL_NAME=... CAMPAIGN_DIR=... bash gates/campaign.sh infinilm` and
   `MODEL_NAME=... TOKENIZER_LOCAL=<tokenizer dir> bash gates/mooncake_gate.sh <label> http://127.0.0.1:8300`.
5. Sequencing rule: only ONE GPU server at a time on this pod placement — the second process to start dies at
   warmup; always full-drain (ht-smi < 1 GB/GPU) before launching the next server.
6. Clean /dev/shm segments not held by live processes between relaunches (leaked segments accumulate and kill
   later launches).

## Status / open items
- IG1 accumulation-order parity vs HCCL (decision needed).
- Coexistence of two GPU servers on one pod placement (second process crashes at warmup).
- vLLM graph-capture native crash at 30B TP4 on this placement (235B TP8 graphs work).
