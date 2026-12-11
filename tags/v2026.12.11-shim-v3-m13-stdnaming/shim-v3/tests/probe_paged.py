import json
import os
import sys

WORKTREE = "/private/zenghua/worktrees-xstream-20261207/shim-v3"
sys.path.insert(0, os.path.join(WORKTREE, "vendored_vllm"))
sys.path.insert(1, os.path.join(WORKTREE, "tests"))

import m8_vllm_paged as m8
import m9_captured_paged as m9cap
import torch as _t

MODEL_DIR = "/private/zenghua/Qwen3-8B"
mp, ms, svc, tok, cfg, engine = m8.build_all(MODEL_DIR, pool_source="shim")
def nfree():
    s = svc.stats()
    return s["free"] if isinstance(s["free"], list) else s["free"]


print("stats after build: nfree=", nfree())
dec = m9cap.CapturedPagedDecoder(mp, svc, device_index=0)
dec.capture()
_t.cuda.synchronize()
print("captured; nfree=", nfree())
ids = tok("What is 2+2? Answer with a number only.")["input_ids"]
print("prompt tokens:", len(ids))
svc.register("probe")
try:
    nxt = m8.greedy_step(mp, svc, "probe", _t.tensor(ids, dtype=_t.int64), 0)
    print("prefill ok; nfree=", nfree())
    first = int(nxt.argmax(-1))
    toks = []
    for i in range(8):
        lg = dec.step("probe", first)
        first = int(lg.argmax(-1))
        toks.append(first)
    print("decode toks:", toks, tok.decode(toks))
    print("nfree before release=", nfree())
    svc.release("probe")
    print("nfree after release=", nfree())
    # second sequential request
    svc.register("probe2")
    nxt = m8.greedy_step(mp, svc, "probe2", _t.tensor(ids, dtype=_t.int64), 0)
    first = int(nxt.argmax(-1))
    toks2 = []
    for i in range(8):
        lg = dec.step("probe2", first)
        first = int(lg.argmax(-1))
        toks2.append(first)
    print("second stream:", tok.decode(toks2))
    svc.release("probe2")
    print("PROBE_OK")
except Exception as e:
    import traceback
    traceback.print_exc()
    print("stats:", json.dumps(svc.stats())[:400])

