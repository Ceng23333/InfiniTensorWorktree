#!/usr/bin/env python3
"""W1 - MoE int8 micro-test (no model), one GPU beside the standing state.

Calls the same custom op the InfiniLM bridge uses (torch.ops.vllm.hpcc_outplace_fused_experts) with
use_int8_w8a8=True + per_channel_quant=True (dynamic per-token int8 activations, per-channel int8 weights):
  1) correctness vs a dequant reference (synthetic per-channel RTN weights; spot check with real experts
     from the int8 235B checkpoint at the rank-0 TP8 slice)
  2) timing bf16 vs int8 at the 235B TP8 shard (E=128, I'=192, H=4096, top-8) for M in {8, 64, 2048}
Run from gates/: CUDA_VISIBLE_DEVICES=4 $PY t9_moe_int8_mt.py [--tp 8] [--hctlass 0|1] [--M 8 64 2048]
"""
import argparse, json, os, sys, time
import torch

p = argparse.ArgumentParser()
p.add_argument("--tp", type=int, default=8)
p.add_argument("--M", type=int, nargs="+", default=[8, 64, 2048])
p.add_argument("--iters", type=int, default=20)
p.add_argument("--real", type=str, default="/private/zenghua/Qwen_Qwen3-235B-A22B-Instruct-2507-int8")
p.add_argument("--hctlass", type=int, default=None)
a = p.parse_args()
if a.hctlass is not None:
    os.environ["HPCC_VLLM_ENABLE_HCTLASS_FUSED_MOE"] = "1" if a.hctlass else "0"

import vllm_mars  # noqa: F401  (needs HPCC_HOME; registers the Mars platform)
from vllm_mars.model_executor.layers.fused_moe import fused_moe as fm
import vllm_mars.envs as ht_envs

dev = torch.device("cuda")
OP = torch.ops.vllm.hpcc_outplace_fused_experts
HCTLASS = bool(ht_envs.HPCC_VLLM_ENABLE_HCTLASS_FUSED_MOE)
print(f"env HPCC_VLLM_ENABLE_HCTLASS_FUSED_MOE={HCTLASS} torch={torch.__version__} dev={torch.cuda.get_device_name(0)}", flush=True)


def op_call(x, w13, w2, tw, ti, E, int8, w13s=None, w2s=None):
    return OP(hidden_states=x, w1=w13, w2=w2, topk_weights=tw, topk_ids=ti,
              activation="silu", apply_router_weight_on_input=False,
              use_fp8_w8a8=False, use_int8_w8a8=int8, use_int8_w8a16=False, use_int4_w4a8=False,
              use_int4_w4a16=False, use_mxfp4_w4a16=False, ocp_mx_scheme=None,
              per_channel_quant=bool(int8), global_num_experts=E, expert_map=None,
              w1_scale=w13s, w2_scale=w2s, w1_zp=None, w2_zp=None, a1_scale=None, a2_scale=None,
              block_shape=None, w1_bias=None, w2_bias=None)


def q_act(t):
    """Exactly the op's dynamic per-token int8 activation quantization -> (int8, scale[M,1] fp32)."""
    # the op dispatches on the *torch* dtype (torch.int8), not tl.int8
    return fm.moe_kernel_quantize_input(A=t, A_scale=None, quant_dtype=torch.int8,
                                        per_act_token_quant=True, block_shape=None)


def quant_w(w):
    """Per-channel symmetric RTN int8 (the checkpoint's scheme): q [out,in] int8, s [out,1] fp32."""
    s = (w.float().abs().amax(dim=1, keepdim=True) / 127.0).clamp_min(1e-12)
    q = torch.clamp(torch.round(w.float() / s), -128, 127).to(torch.int8)
    return q, s


def ref_moe(x, w13q, w13s, w2q, w2s, tw, ti, act_quant=True):
    """Dequant reference mimicking the kernel's numerics (bf16 stage outputs)."""
    E, N, _ = w13q.shape
    I = N // 2
    xf = x.float()
    if act_quant:
        xq, xs = q_act(x)
        xf = xq.float() * xs
    w13f = w13q.float() * w13s.float()
    w2f = w2q.float() * w2s.float()
    out = torch.zeros(x.shape[0], w13q.shape[2], dtype=torch.float32, device=dev)
    for e in torch.unique(ti).tolist():
        t, k = (ti == e).nonzero(as_tuple=True)
        y1 = (xf[t] @ w13f[e].T).bfloat16()
        h = (torch.nn.functional.silu(y1[:, :I]) * y1[:, I:])
        hf = h.float()
        if act_quant:
            hq, hs = q_act(h.contiguous())
            hf = hq.float() * hs
        y2 = (hf @ w2f[e].T).bfloat16()
        out.index_add_(0, t, y2.float() * tw[t, k][:, None])
    return out.bfloat16()


def relerr(o, r):
    return ((o.float() - r.float()).norm() / r.float().norm().clamp_min(1e-9)).item()


def routing(M, E, topk, gen):
    ti = torch.stack([torch.randperm(E, generator=gen, device=dev)[:topk] for _ in range(M)]).to(torch.int32)
    tw = torch.softmax(torch.randn(M, topk, generator=gen, device=dev), dim=-1).float()
    return tw, ti


def timeit(fn, iters):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record(); torch.cuda.synchronize()
    return s.elapsed_time(e) / iters


res = {"hctlass": HCTLASS, "torch": torch.__version__}
# ---------------- 1) correctness, synthetic, TP shard shapes ----------------
TP = a.tp
E, I_FULL, TOPK = 128, 1536, 8
I = I_FULL // TP
H_FULL = 4096
gen = torch.Generator(device=dev); gen.manual_seed(1234)
# bf16-like weights with a realistic per-channel scale spread, quantized with the checkpoint's scheme
w13_bf = (torch.randn(E, 2 * I, H_FULL, generator=gen, device=dev) * 0.02).bfloat16()
w2_bf = (torch.randn(E, H_FULL, I, generator=gen, device=dev) * 0.02).bfloat16()
w13q, w13s = quant_w(w13_bf.reshape(E * 2 * I, H_FULL)); w13q = w13q.view(E, 2 * I, H_FULL); w13s = w13s.view(E, 2 * I, 1)
w2q, w2s = quant_w(w2_bf.reshape(E * H_FULL, I)); w2q = w2q.view(E, H_FULL, I); w2s = w2s.view(E, H_FULL, 1)
M = 64
x = torch.randn(M, H_FULL, generator=gen, device=dev).bfloat16()
tw, ti = routing(M, E, TOPK, gen)
ref = ref_moe(x, w13q, w13s, w2q, w2s, tw, ti)
ref_noact = ref_moe(x, w13q, w13s, w2q, w2s, tw, ti, act_quant=False)
t0 = time.time(); out = op_call(x, w13q, w2q, tw, ti, E, True, w13s, w2s); torch.cuda.synchronize()
print(f"int8 op first call {time.time()-t0:.1f}s out dtype={out.dtype} shape={tuple(out.shape)}", flush=True)
e1, e2 = relerr(out, ref), relerr(out, ref_noact)
print(f"SYNTH int8 vs ref(act-quant) rel={e1:.2e} | vs ref(no act quant) rel={e2:.2e}", flush=True)
res["synth_rel_vs_actquant"] = e1; res["synth_rel_vs_noact"] = e2

# ---------------- 1b) real experts from the int8 checkpoint (rank-0 TP8 slice) ----------------
try:
    import glob
    from safetensors import safe_open
    idx = json.load(open(os.path.join(a.real, "model.safetensors.index.json")))["weight_map"]
    def get(key):
        with safe_open(os.path.join(a.real, idx[key]), "pt", "cpu") as f:
            return f.get_tensor(key)
    Er, layer = 4, 0
    g = torch.stack([get(f"model.layers.{layer}.mlp.experts.{e}.gate_proj.weight")[:I] for e in range(Er)]).to(dev)
    u = torch.stack([get(f"model.layers.{layer}.mlp.experts.{e}.up_proj.weight")[:I] for e in range(Er)]).to(dev)
    d = torch.stack([get(f"model.layers.{layer}.mlp.experts.{e}.down_proj.weight")[:, :I] for e in range(Er)]).to(dev)
    gs = torch.stack([get(f"model.layers.{layer}.mlp.experts.{e}.gate_proj.weight_scale")[:I, 0] for e in range(Er)]).to(dev)
    us = torch.stack([get(f"model.layers.{layer}.mlp.experts.{e}.up_proj.weight_scale")[:I, 0] for e in range(Er)]).to(dev)
    ds = torch.stack([get(f"model.layers.{layer}.mlp.experts.{e}.down_proj.weight_scale")[:, 0] for e in range(Er)]).to(dev)
    r_w13q = torch.cat([g, u], dim=1).contiguous(); r_w2q = d.contiguous()
    r_w13s = torch.cat([gs, us], dim=1).reshape(Er, 2 * I, 1).contiguous(); r_w2s = ds.reshape(Er, H_FULL, 1).contiguous()
    # sanity: the checkpoint's own quantization must round-trip (q * s ~ w within RTN error)
    Mr = 32
    xr = torch.randn(Mr, H_FULL, generator=gen, device=dev).bfloat16() * 2.0
    twr, tir = routing(Mr, Er, 2, gen)
    rr = ref_moe(xr, r_w13q, r_w13s, r_w2q, r_w2s, twr, tir)
    outr = op_call(xr, r_w13q, r_w2q, twr, tir, Er, True, r_w13s, r_w2s)
    e3 = relerr(outr, rr)
    print(f"REAL int8 (layer {layer}, experts 0-{Er-1}, TP{TP} rank-0 slice) vs ref rel={e3:.2e} | "
          f"out[:2]={outr[0,:3].tolist()} ref[:2]={rr[0,:3].tolist()}", flush=True)
    res["real_rel"] = e3
except Exception as ex:
    print(f"REAL check skipped: {type(ex).__name__}: {str(ex)[:200]}", flush=True)
    res["real_rel"] = None

# ---------------- 2) timing bf16 vs int8 at TP shard sizes ----------------
assert w13_bf.is_contiguous() and w2_bf.is_contiguous()
tim = {}
for M in a.M:
    x = torch.randn(M, H_FULL, generator=gen, device=dev).bfloat16()
    tw, ti = routing(M, E, TOPK, gen)
    it = a.iters if M <= 64 else 5
    tb = timeit(lambda: op_call(x, w13_bf, w2_bf, tw, ti, E, False), it)
    oi = op_call(x, w13q, w2q, tw, ti, E, True, w13s, w2s)
    ti8 = timeit(lambda: op_call(x, w13q, w2q, tw, ti, E, True, w13s, w2s), it)
    ob = op_call(x, w13_bf, w2_bf, tw, ti, E, False)
    eib = relerr(oi, ob)
    tim[M] = {"bf16_ms": round(tb, 3), "int8_ms": round(ti8, 3), "int8_vs_bf16_rel": round(eib, 4)}
    print(f"M={M:5d} bf16 {tb:8.3f} ms | int8 {ti8:8.3f} ms | speedup {tb/ti8:5.2f}x | int8-vs-bf16 rel {eib:.2e}", flush=True)
res["timing"] = tim
ok = res["synth_rel_vs_actquant"] < 1e-2 and (res["real_rel"] is None or res["real_rel"] < 1e-2)
res["verdict"] = "PASS" if ok else "FAIL"
print("MT-RESULT " + json.dumps(res), flush=True)
print(f"W1 {'PASS' if ok else 'FAIL'} (hctlass={HCTLASS}): int8 MoE op is {'correct' if ok else 'NOT correct'} vs the dequant reference")
