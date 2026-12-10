import os
import sys
import time

os.environ.setdefault("INFINILM_MARS_GEMM_BACKEND", "infiniops")
os.environ.setdefault("M9_IC_GEMM", "1")
import torch as _torch

WORKTREE = "/private/zenghua/worktrees-xstream-20261207/shim-v3"
sys.path.insert(0, os.path.join(WORKTREE, "vendored_vllm"))
sys.path.insert(0, os.path.join(WORKTREE, "tests"))
import m8_vllm_paged as m8
from m9_captured_paged import CapturedPagedDecoder
from infinicore import context as _ictx

mp, ms, svc, tok, cfg, engine = m8.build_all("/private/zenghua/Qwen3-0.6B",
                                             pool_source=m8.POOL_SRC)
dec = CapturedPagedDecoder(mp, svc)
dec.capture()
_torch.cuda.synchronize()

ids = tok("The quick brown fox jumps over the lazy dog near the river.")["input_ids"]
svc.register("P")
nxt = m8.greedy_step(mp, svc, "P", _torch.tensor(ids, dtype=_torch.int64), 0)
for _ in range(3):
    nxt = dec.step("P", int(nxt.argmax(-1)))

N = 10
acc = {}
def tick(k, t0):
    acc[k] = acc.get(k, 0.0) + (time.perf_counter() - t0)

# instrumented step: host-enqueue time per phase + end sync
for it in range(N):
    C = dec._C
    t0 = time.perf_counter()
    dec.tok_t.fill_(int(nxt.argmax(-1)))
    dec.h_t.copy_(_F.embedding(dec.tok_t, dec._wemb)) if False else None
    import torch.nn.functional as _F
    dec.h_t.copy_(_F.embedding(dec.tok_t, dec._wemb))
    t = svc.seqlen["P"]
    dec.cos_step.copy_(dec.cos_tab[t:t + 1].view(1, 1, 1, dec.HD))
    dec.sin_step.copy_(dec.sin_tab[t:t + 1].view(1, 1, 1, dec.HD))
    _torch.mul(dec.sin_step, dec._negsign, out=dec._sin_neg_buf)
    tick("stage", t0)
    t0 = time.perf_counter()
    svc.begin_request("P", 1)
    tick("begin_req", t0)
    for li in range(dec.L):
        t0 = time.perf_counter()
        for nm in ("ln1", "proj", "pre_attn"):
            dec._run(f"{nm}_{li}")
        tick("replay_front", t0)
        t0 = time.perf_counter()
        dec._eager_attn(li)
        tick("attn", t0)
        t0 = time.perf_counter()
        for nm in ("o", "ln2", "mlpa", "act", "mlpb"):
            dec._run(f"{nm}_{li}")
        tick("replay_back", t0)
    t0 = time.perf_counter()
    dec._run("lnf"); dec._run("lmh")
    svc.commit("P", 1)
    tick("tail", t0)
    t0 = time.perf_counter()
    _ictx.sync_stream()
    tick("sync_ic", t0)
    t0 = time.perf_counter()
    _torch.cuda.synchronize()
    tick("sync_torch", t0)
    t0 = time.perf_counter()
    nxt = dec.logits_t.clone()
    tick("clone", t0)

for k, v in acc.items():
    print(f"{k:12s}: {v / N * 1e3:7.2f} ms")
print(f"{'TOTAL':12s}: {sum(acc.values()) / N * 1e3:7.2f} ms")
