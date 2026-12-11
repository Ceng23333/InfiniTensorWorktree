#!/usr/bin/env python
"""ah_iter4b_bisect: decoder EAGER full step (all _fns, no graphs) vs native
model forward (greedy_step) — per-layer h comparison via forward hooks."""
import os, sys
os.environ.setdefault("INFINILM_MARS_GEMM_BACKEND", "infiniops")
os.environ.setdefault("M9_IC_GEMM", "1")
os.environ.setdefault("HCCL_SOCKET_IFNAME", "eth0")
import torch as _torch
import torch.nn.functional as _F

WORKTREE = "/private/zenghua/worktrees-xstream-20261207/shim-v3"
sys.path.insert(0, os.path.join(WORKTREE, "vendored_vllm"))
sys.path.insert(0, os.path.join(WORKTREE, "tests"))
import m8_vllm_paged as m8
import importlib
_cand = importlib.import_module(os.environ.get("M9CAP_MODULE", "m9_captured_paged"))
CapturedPagedDecoder = _cand.CapturedPagedDecoder

MODEL = os.environ.get("M8_MODEL", "/private/zenghua/Qwen3-8B")
PROMPT = "The capital of France is"

mp, ms, svc, tok, cfg, engine = m8.build_all(MODEL, pool_source=m8.POOL_SRC)
dec = CapturedPagedDecoder(mp, svc)   # never captured → eager fallback
ids = tok(PROMPT)["input_ids"]
svc.register("W")
nxt = m8.greedy_step(mp, svc, "W", _torch.tensor(ids, dtype=_torch.int64), 0)
toks = [int(nxt.argmax(-1))]

lg_native = m8.greedy_step(mp, svc, "W", _torch.tensor(toks, dtype=_torch.int64),
                           len(ids)).clone().float()

# fresh request V: prefill only (seqlen == len(ids)), then decoder EAGER step
svc.register("V")
_ = m8.greedy_step(mp, svc, "V", _torch.tensor(ids, dtype=_torch.int64), 0)
svc.begin_request("V", 1)
dec._roll_req = "V"
dec.tok_t.fill_(toks[0])
dec.h_t.copy_(_F.embedding(dec.tok_t, dec._wemb))
t = svc.seqlen["V"]
print("decoder t:", t, "expected", len(ids))
dec.cos_step.copy_(dec.cos_tab[t:t + 1].view(1, 1, 1, dec.HD))
dec.sin_step.copy_(dec.sin_tab[t:t + 1].view(1, 1, 1, dec.HD))
_torch.mul(dec.sin_step, dec._negsign, out=dec._sin_neg_buf)
def fn(base, li):
    k = f"{base}_{li}"
    if k in dec._fns:
        return dec._fns[k]
    return lambda: (dec._fns[f"ln1_{li}"]() if f"ln1_{li}" in dec._fns else None,
                    dec._fns[f"proj_{li}"](), dec._fns[f"pre_attn_{li}"]())
def pfn(base, li):
    k = f"{base}_{li}"
    if k in dec._fns:
        return dec._fns[k]
    return lambda: (dec._fns[f"o_{li}"](), dec._fns[f"ln2_{li}"](),
                    dec._fns[f"mlpa_{li}"](), dec._fns[f"act_{li}"](),
                    dec._fns[f"mlpb_{li}"]())
for li in range(dec.L):
    fn("pre", li)()
    dec._eager_attn(li)
    pfn("post", li)()
dec._fns["lnf"]()
dec._fns["lmh"]()
_torch.cuda.synchronize()
lg_dec = dec.logits_t.clone().float()
print("final logits native-vs-decoder-eager diff:",
      float((lg_native - lg_dec).abs().max()))
print("decoder argmax:", int(lg_dec.argmax()), "native argmax:", int(lg_native.argmax()))
top2 = _torch.topk(lg_dec.flatten(), 2).values
print("decoder-eager step1 margin:", float(top2[0] - top2[1]), "(native margin)",
      float((_torch.topk(lg_native.flatten(), 2).values[0] - _torch.topk(lg_native.flatten(), 2).values[1])))
