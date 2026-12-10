#!/usr/bin/env python
"""M9cap probe: per-layer compare captured decoder vs eager path."""
import os
import sys

os.environ.setdefault("INFINILM_MARS_GEMM_BACKEND", "infiniops")
os.environ["M8_CAPTURE"] = "1"
os.environ.setdefault("M9_IC_GEMM", "1")

import torch as _torch

WORKTREE = "/private/zenghua/worktrees-xstream-20261207/shim-v3"
sys.path.insert(0, os.path.join(WORKTREE, "vendored_vllm"))
sys.path.insert(0, os.path.join(WORKTREE, "tests"))

import m8_vllm_paged as m8
from m9_captured_paged import CapturedPagedDecoder

MODEL = os.environ.get("M8_MODEL", "/private/zenghua/Qwen3-0.6B")
mp, ms, svc, tok, cfg, engine = m8.build_all(MODEL, pool_source=m8.POOL_SRC)
ids = tok("The capital of France is")["input_ids"]
ids_t = _torch.tensor(ids, dtype=_torch.int64)
nl = cfg.num_hidden_layers

dec = CapturedPagedDecoder(mp, svc)
dec.capture()
_torch.cuda.synchronize()
print("captured:", sum(1 for s in dec.coord.states().values() if s == "READY"))

# eager step internals on request E (prefill + 1 decode token)
svc.register("E")
nxt = m8.greedy_step(mp, svc, "E", ids_t, 0)
tok1 = int(nxt.argmax(-1))
nxt = m8.greedy_step(mp, svc, "E", _torch.tensor([tok1], dtype=_torch.int64), len(ids))
eag_logits = nxt.clone()
svc.release("E")

attn_mods = [l.self_attn.attn for l in mp.model.layers]
eag = [(a._last_q4, a._last_k4, a._last_v4, a._last_out) for a in attn_mods]

# captured decoder step on request C (own prefill first)
svc.register("C")
nxt = m8.greedy_step(mp, svc, "C", ids_t, 0)
lg = dec.step("C", tok1)
cap_logits = lg.clone()

def d(a, b):
    return float((a.float() - b.float()).abs().max())

for li in range(nl):
    q4, k4, v4, out = eag[li]
    print(f"L{li:02d} q {d(dec.q_rope_t[li].view(1, -1, dec.H * dec.HD), q4.view(1, -1, q4.shape[-1])) if False else d(dec.q_rope_t[li], q4.reshape(1, -1)):.4e} "
          f"k {d(dec.k_rope_t[li], k4.reshape(1, -1)):.4e} "
          f"v {d(dec.v2_t[li], v4.reshape(1, -1)):.4e} "
          f"attn {d(dec.attn_out_t[li], out):.4e}")
print("logits diff:", d(eag_logits, cap_logits),
      "argmax", int(eag_logits.argmax(-1)), int(cap_logits.argmax(-1)))
print("q2[0] eager-ish vs ln1 check skipped")
