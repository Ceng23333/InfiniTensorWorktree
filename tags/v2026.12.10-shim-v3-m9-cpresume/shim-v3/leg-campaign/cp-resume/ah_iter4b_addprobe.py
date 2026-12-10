#!/usr/bin/env python
"""ah_iter4b_addprobe: is h_t.add_(x) on the ic-backed view correct, and is
the view still aliased to the ic buffer?"""
import os, sys
os.environ.setdefault("INFINILM_MARS_GEMM_BACKEND", "infiniops")
os.environ.setdefault("M9_IC_GEMM", "1")
import importlib
import torch as _torch
WORKTREE = "/private/zenghua/worktrees-xstream-20261207/shim-v3"
sys.path.insert(0, os.path.join(WORKTREE, "vendored_vllm"))
sys.path.insert(0, os.path.join(WORKTREE, "tests"))
import m8_vllm_paged as m8
cand = importlib.import_module(os.environ.get("M9CAP_MODULE", "m9_captured_paged"))
mp, ms, svc, tok, cfg, engine = m8.build_all("/private/zenghua/Qwen3-8B",
                                             pool_source=m8.POOL_SRC)
dec = cand.CapturedPagedDecoder(mp, svc)
g = _torch.Generator(device="cpu").manual_seed(3)
x = _torch.randn(1, 4096, generator=g).to(_torch.bfloat16).cuda(0) * 0.05
y = _torch.randn(1, 4096, generator=g).to(_torch.bfloat16).cuda(0) * 0.05
z = _torch.randn(1, 4096, generator=g).to(_torch.bfloat16).cuda(0) * 0.05
dec.h_t.copy_(x)
dec.o_out_t[0].copy_(y)
dec.mlp_out_t[0].copy_(z)
_torch.cuda.synchronize()
h2 = dec.h.to_torch()   # second, independent torch view of the same ic buffer
print("alias check (copy_ visible via h2):", float((h2 - x).abs().max()))
dec.h_t.add_(dec.o_out_t[0])
_torch.cuda.synchronize()
print("after add1 h_t vs x+y:", float((dec.h_t - (x + y)).abs().max()))
print("after add1 h2 vs x+y:", float((h2 - (x + y)).abs().max()))
dec.h_t.add_(dec.mlp_out_t[0])
_torch.cuda.synchronize()
print("after add2 h_t vs x+y+z:", float((dec.h_t - (x + y + z)).abs().max()))
print("after add2 h2 vs x+y+z:", float((h2 - (x + y + z)).abs().max()))
