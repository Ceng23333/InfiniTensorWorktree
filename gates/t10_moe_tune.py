#!/usr/bin/env python3
"""Tune the vllm_mars fused-MoE Triton configs for one shard shape (the X203 ships no tuned int8 config; both engines fall
back to the default). Plain kernel timing through the same op the InfiniLM bridge calls; no graph capture.

Usage (from gates/, HPCC_HOME set):
  CUDA_VISIBLE_DEVICES=4 $PY t10_moe_tune.py --E 128 --N 192 --H 4096 --topk 8 --dtype int8_w8a8 --M 1 8 32 64 256 1024 4096
Writes <out>/H=<H>,E=<E>,N=<N>,device_name=<dev>,dtype=<dtype>.json = {"<M>": {"stage1": {...}, "stage2": {...}}, ...}, the file
vllm_mars looks up first under $VLLM_TUNED_CONFIG_FOLDER (serve with VLLM_TUNED_CONFIG_FOLDER=<out>). bf16 experts: --dtype bf16.
  --stages joint  : one config for both stages (fast; ~15-20 min)
  --stages split  : tune stage2 with stage1 fixed to the joint best, then stage1 with stage2 fixed (default; ~35-45 min)
"""
import argparse, itertools, json, os, time
import torch

p = argparse.ArgumentParser()
p.add_argument("--E", type=int, default=128); p.add_argument("--N", type=int, default=192); p.add_argument("--H", type=int, default=4096)
p.add_argument("--topk", type=int, default=8); p.add_argument("--dtype", default="int8_w8a8", choices=["int8_w8a8", "bf16"])
p.add_argument("--M", type=int, nargs="+", default=[1, 8, 32, 64, 256, 1024, 4096])
p.add_argument("--out", default="/root/zenghua/moe-configs"); p.add_argument("--stages", default="split", choices=["joint", "split"])
p.add_argument("--quick", action="store_true"); p.add_argument("--max-ms", type=float, default=1500.0, help="timing budget per config per M")
a = p.parse_args()

import vllm_mars  # noqa: F401
from vllm_mars.model_executor.layers.fused_moe import fused_moe as fm
from vllm.model_executor.layers.fused_moe.config import override_config

dev = torch.device("cuda"); OP = torch.ops.vllm.hpcc_outplace_fused_experts
INT8 = a.dtype == "int8_w8a8"
E, N, H, TOPK = a.E, a.N, a.H, a.topk
dev_name = torch.cuda.get_device_name(0).replace(" ", "_")
print(f"tune E={E} N={N} H={H} topk={TOPK} dtype={a.dtype} dev={dev_name} M={a.M} stages={a.stages}", flush=True)


def call(x, w13, w2, tw, ti, s13, s2):
    return OP(hidden_states=x, w1=w13, w2=w2, topk_weights=tw, topk_ids=ti, activation="silu",
              apply_router_weight_on_input=False, use_fp8_w8a8=False, use_int8_w8a8=INT8, use_int8_w8a16=False,
              use_int4_w4a8=False, use_int4_w4a16=False, use_mxfp4_w4a16=False, ocp_mx_scheme=None,
              per_channel_quant=INT8, global_num_experts=E, expert_map=None, w1_scale=s13, w2_scale=s2,
              w1_zp=None, w2_zp=None, a1_scale=None, a2_scale=None, block_shape=None, w1_bias=None, w2_bias=None)


def timed(fn):
    fn(); fn(); torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
    n = 8; s.record()
    for _ in range(n): fn()
    e.record(); torch.cuda.synchronize(); t = s.elapsed_time(e) / n
    if t < 5.0:  # more reps for fast kernels
        n = int(min(200, max(8, 200.0 / t))); s.record()
        for _ in range(n): fn()
        e.record(); torch.cuda.synchronize(); t = s.elapsed_time(e) / n
    return t


def search_space(quick):
    bms = [16, 32, 64, 128]; bns = [32, 64, 128, 256]; bks = [64, 128] if quick else [64, 128, 256]
    gms = [1, 16]; ws = [4, 8]; ss = [2, 3, 4] if not quick else [2, 3]
    out = []
    for bm, bn, bk, gm, w, st in itertools.product(bms, bns, bks, gms, ws, ss):
        if bm * bn >= 128 * 256: continue
        if bm < 32 and w == 8: continue
        if bm * bn <= 64 * 32 and w > 4: continue
        if bm == 128 and st > 3: continue
        out.append({"BLOCK_SIZE_M": bm, "BLOCK_SIZE_N": bn, "BLOCK_SIZE_K": bk, "GROUP_SIZE_M": gm, "num_warps": w, "num_stages": st})
    return out


gen = torch.Generator(device=dev); gen.manual_seed(7)
if INT8:
    w13 = torch.randint(-127, 128, (E, 2 * N, H), device=dev, dtype=torch.int8)
    w2 = torch.randint(-127, 128, (E, H, N), device=dev, dtype=torch.int8)
    s13 = torch.full((E, 2 * N, 1), 0.01, device=dev); s2 = torch.full((E, H, 1), 0.01, device=dev)
else:
    w13 = (torch.randn(E, 2 * N, H, generator=gen, device=dev) * 0.02).bfloat16(); w2 = (torch.randn(E, H, N, generator=gen, device=dev) * 0.02).bfloat16()
    s13 = s2 = None
inputs = {}
for M in a.M:
    x = torch.randn(M, H, generator=gen, device=dev).bfloat16()
    ti = torch.stack([torch.randperm(E, generator=gen, device=dev)[:TOPK] for _ in range(M)]).to(torch.int32)
    tw = torch.softmax(torch.randn(M, TOPK, generator=gen, device=dev), dim=-1).float()
    inputs[M] = (x, tw, ti)

def run_cfg(M, cfg):
    x, tw, ti = inputs[M]
    with override_config(cfg):
        return timed(lambda: call(x, w13, w2, tw, ti, s13, s2))

def valid_shape(cfg):
    return all(k in cfg for k in ("BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K", "GROUP_SIZE_M", "num_warps", "num_stages"))

results, invalid = {}, set()
space = search_space(a.quick)
print(f"search space: {len(space)} configs", flush=True)
t_start = time.time()
# 1) joint sweep at every M (compiles once per config)
best = {M: (float("inf"), None) for M in a.M}
default_t = {}
for M in a.M:
    default_t[M] = run_cfg(M, {})   # empty override -> hmm: an empty dict is falsy -> default path
for i, cfg in enumerate(space, 1):
    key = json.dumps(cfg, sort_keys=True)
    if key in invalid: continue
    try:
        for M in a.M:
            if time.time() - t_start > 60 * 120: break
            t = run_cfg(M, {"stage1": cfg, "stage2": cfg})
            if t < best[M][0]: best[M] = (t, dict(cfg))
    except Exception as ex:
        invalid.add(key)
    if i % 25 == 0:
        print(f"[{time.strftime('%T')}] {i}/{len(space)} configs, invalid {len(invalid)}, elapsed {time.time()-t_start:.0}s", flush=True)
for M in a.M:
    t, cfg = best[M]
    print(f"JOINT M={M:5d} default {default_t[M]:8.3f} ms -> best {t:8.3f} ms ({default_t[M]/t if t else 0:4.2f}x) {cfg}", flush=True)
    results[M] = {"stage1": dict(cfg), "stage2": dict(cfg)}

if a.stages == "split":
    # 2) stage2 sweep with stage1 fixed; 3) stage1 sweep with stage2 fixed
    for stage in ("stage2", "stage1"):
        other = "stage1" if stage == "stage2" else "stage2"
        for M in a.M:
            bt, bcfg = best[M]
            for cfg in space:
                if json.dumps(cfg, sort_keys=True) in invalid: continue
                cand = {other: results[M][other], stage: cfg}
                try:
                    t = run_cfg(M, cand)
                except Exception:
                    continue
                if t < bt: bt, bcfg = t, dict(cfg)
            best[M] = (bt, bcfg); results[M][stage] = bcfg
            print(f"SPLIT-{stage} M={M:5d} -> {bt:8.3f} ms ({default_t[M]/bt if bt else 0:4.2f}x vs default)", flush=True)

os.makedirs(a.out, exist_ok=True)
out = os.path.join(a.out, f"H={H},E={E},N={N},device_name={dev_name},dtype={a.dtype}.json")
json.dump({str(M): results[M] for M in a.M}, open(out, "w"), indent=1)
print(f"TUNE-DONE -> {out}", flush=True)
for M in a.M:
    print(f"FINAL M={M:5d} default {default_t[M]:8.3f} ms best {best[M][0]:8.3f} ms ({default_t[M]/best[M][0] if best[M][0] else 0:4.2f}x)", flush=True)
