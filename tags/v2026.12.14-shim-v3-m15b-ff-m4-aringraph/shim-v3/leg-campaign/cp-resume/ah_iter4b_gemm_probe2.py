#!/usr/bin/env python
"""ah_iter4b_gemm_probe2: torch.matmul vs C.matmul_ bitwise parity on ALL
decoder GEMM shapes with random bf16 operands."""
import os, sys
os.environ.setdefault("INFINILM_MARS_GEMM_BACKEND", "infiniops")
os.environ.setdefault("M9_IC_GEMM", "1")
import torch as _torch
WORKTREE = "/private/zenghua/worktrees-xstream-20261207/shim-v3"
sys.path.insert(0, os.path.join(WORKTREE, "vendored_vllm"))
sys.path.insert(0, os.path.join(WORKTREE, "tests"))
import m8_vllm_paged as m8
from m9_captured_paged import CapturedPagedDecoder
from infinicore import context as _ictx
from infinitorch import from_torch, empty as icempty

MODEL = os.environ.get("M8_MODEL", "/private/zenghua/Qwen3-8B")
mp, ms, svc, tok, cfg, engine = m8.build_all(MODEL, pool_source=m8.POOL_SRC)
dec = CapturedPagedDecoder(mp, svc)
C = dec._C
g = _torch.Generator(device="cpu").manual_seed(7)
shapes = [("q", 4096, 4096), ("k", 1024, 4096), ("v", 1024, 4096),
          ("o", 4096, 4096), ("gate", 12288, 4096), ("up", 12288, 4096),
          ("down", 4096, 12288)]
for nm, OUT, IN in shapes:
    x = _torch.randn(1, IN, generator=g).to(_torch.bfloat16).cuda(0)
    w = _torch.randn(IN, OUT, generator=g).to(_torch.bfloat16).cuda(0)
    t_out = x @ w
    buf = _torch.zeros(1, OUT, dtype=_torch.bfloat16, device="cuda:0")
    ic_x = icempty(1, IN, dtype=__import__("infinitorch").dtype.bfloat16, device="mars:0")
    ic_o = icempty(1, OUT, dtype=__import__("infinitorch").dtype.bfloat16, device="mars:0")
    ic_x.to_torch().copy_(x)
    wh = from_torch(w); _ictx.retain_external(wh._prov.data, wh._prov.nbytes)
    C.matmul_(ic_o._u, ic_x._u, wh._u, 1.0)
    _torch.cuda.synchronize()
    ic_out = ic_o.to_torch().clone()
    print(nm, "diff:", float((t_out - ic_out).abs().max()),
          "exact:", bool((t_out == ic_out).all()))
