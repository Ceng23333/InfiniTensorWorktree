#!/usr/bin/env python3
"""W9 preflight: CPU-side launch overhead of the Mars fused-MoE op, bf16 vs int8, at small M (decode b1/b8) and prefill M.
Each call is followed by a device sync, so the wall time per call = CPU launch overhead + GPU time; compare with the CUDA-event
GPU time to split the two. Plain timing only (no profiler). Run from gates/ on a GPU with >= 2 GB free; no graph capture.
Usage: CUDA_VISIBLE_DEVICES=4 $PY t10_moe_launch_overhead.py [--M 1 8 2048] [--tp 8]"""
import argparse, time
import torch
p = argparse.ArgumentParser(); p.add_argument("--M", type=int, nargs="+", default=[1, 8, 2048]); p.add_argument("--tp", type=int, default=8)
p.add_argument("--iters", type=int, default=40)
a = p.parse_args()
import vllm_mars  # noqa: F401
from vllm_mars.model_executor.layers.fused_moe.fused_moe import fused_moe as fm
dev = torch.device("cuda"); OP = torch.ops.vllm.hpcc_outplace_fused_experts
E, I, H, TOPK = 128, 1536 // a.tp, 4096, 8
gen = torch.Generator(device=dev); gen.manual_seed(1)
w13b = (torch.randn(E, 2 * I, H, generator=gen, device=dev) * 0.02).bfloat16(); w2b = (torch.randn(E, H, I, generator=gen, device=dev) * 0.02).bfloat16()
w13q = w13b.round().clamp(-127, 127).to(torch.int8); w2q = w2b.round().clamp(-127, 127).to(torch.int8)
s13 = torch.full((E, 2 * I, 1), 1.0, device=dev); s2 = torch.full((E, H, 1), 1.0, device=dev)

def op(x, tw, ti, int8):
    return OP(hidden_states=x, w1=w13q if int8 else w13b, w2=w2q if int8 else w2b, topk_weights=tw, topk_ids=ti, activation="silu",
              apply_router_weight_on_input=False, use_fp8_w8a8=False, use_int8_w8a8=int8, use_int8_w8a16=False, use_int4_w4a8=False,
              use_int4_w4a16=False, use_mxfp4_w4a16=False, ocp_mx_scheme=None, per_channel_quant=int8, global_num_experts=E,
              expert_map=None, w1_scale=s13 if int8 else None, w2_scale=s2 if int8 else None, w1_zp=None, w2_zp=None,
              a1_scale=None, a2_scale=None, block_shape=None, w1_bias=None, w2_bias=None)

print(f"dev={torch.cuda.get_device_name(0)} E={E} I'={I} H={H} topk={TOPK} iters={a.iters}", flush=True)
print(f"{'M':>5} {'path':>7} {'wall/call ms':>12} {'gpu/call ms':>11} {'cpu-only ms':>10}  (wall = sync'd per call; cpu-only ~ wall - gpu)")
for M in a.M:
    x = torch.randn(M, H, generator=gen, device=dev).bfloat16()
    ti = torch.stack([torch.randperm(E, generator=gen, device=dev)[:TOPK] for _ in range(M)]).to(torch.int32)
    tw = torch.softmax(torch.randn(M, TOPK, generator=gen, device=dev), dim=-1).float()
    for int8 in (False, True):
        for _ in range(5): op(x, tw, ti, int8)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(a.iters): op(x, tw, ti, int8); torch.cuda.synchronize()
        wall = (time.perf_counter() - t0) / a.iters * 1e3
        s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(a.iters): op(x, tw, ti, int8)
        e.record(); torch.cuda.synchronize(); gpu = s.elapsed_time(e) / a.iters
        print(f"{M:5d} {'int8' if int8 else 'bf16':>7} {wall:12.3f} {gpu:11.3f} {max(0.0, wall - gpu):10.3f}", flush=True)
# sub-step wall time of the int8 additions at the smallest M
M = a.M[0]; x = torch.randn(M, H, generator=gen, device=dev).bfloat16()
t0 = time.perf_counter()
for _ in range(a.iters): q = fm.moe_kernel_quantize_input(A=x, A_scale=None, quant_dtype=torch.int8, per_act_token_quant=True, block_shape=None); torch.cuda.synchronize()
print(f"per_token_quant_int8 x{a.iters} (M={M}): wall/call {(time.perf_counter()-t0)/a.iters*1e3:.3f} ms", flush=True)
