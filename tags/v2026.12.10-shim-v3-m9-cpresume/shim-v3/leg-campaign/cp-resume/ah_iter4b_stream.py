#!/usr/bin/env python
"""ah_iter4b_stream: pure 32-token greedy stream on the iter-4b candidate,
no A/B, mirrors stage_gm82 exactly. Also dumps step-1 logits + margins."""
import os, sys, json
os.environ.setdefault("INFINILM_MARS_GEMM_BACKEND", "infiniops")
os.environ.setdefault("M9_IC_GEMM", "1")
os.environ.setdefault("HCCL_SOCKET_IFNAME", "eth0")
os.environ.setdefault("PYTHONUNBUFFERED", "1")
import torch as _torch

WORKTREE = "/private/zenghua/worktrees-xstream-20261207/shim-v3"
sys.path.insert(0, os.path.join(WORKTREE, "vendored_vllm"))
sys.path.insert(0, os.path.join(WORKTREE, "tests"))
import m8_vllm_paged as m8
from m9_captured_paged import CapturedPagedDecoder

MODEL = os.environ.get("M8_MODEL", "/private/zenghua/Qwen3-8B")
PROMPT = "The capital of France is"

mp, ms, svc, tok, cfg, engine = m8.build_all(MODEL, pool_source=m8.POOL_SRC)
dec = CapturedPagedDecoder(mp, svc)
dec.capture()
_torch.cuda.synchronize()
ids = tok(PROMPT)["input_ids"]
svc.register("W")
nxt = m8.greedy_step(mp, svc, "W", _torch.tensor(ids, dtype=_torch.int64), 0)
toks = [int(nxt.argmax(-1))]
margins = []
first_logits = None
for i in range(31):
    lg = dec.step("W", toks[-1])
    if i == 0:
        first_logits = lg.clone().float()
    top2 = _torch.topk(lg.float().flatten(), 2).values
    margins.append(float(top2[0] - top2[1]))
    toks.append(int(lg.argmax(-1)))
art = json.load(open(os.path.join(WORKTREE, "artifacts/m9/m9cap_gm82_8b.json")))
print("tokens:", toks)
print("artifact:", art["captured"]["tokens"])
print("match:", toks == art["captured"]["tokens"])
print("step1 margins:", margins[:5])
print("step1 top5:", _torch.topk(first_logits.flatten(), 5).values.tolist(),
      _torch.topk(first_logits.flatten(), 5).indices.tolist())
print("artifact step1 margin (pre-edit):", art["top2_margins"][1])
