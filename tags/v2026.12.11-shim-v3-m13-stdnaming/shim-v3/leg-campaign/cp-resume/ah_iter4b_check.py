#!/usr/bin/env python
"""ah_iter4b_check: in-process gate-free check for iter-4b (torch-only
whole-layer graphs). (1) layer-0 A/B eager-vs-replay at t=1 and t=5;
(2) 32-token greedy stream vs the gm82 artifact captured.tokens."""
import os, sys, json, traceback
os.environ.setdefault("INFINILM_MARS_GEMM_BACKEND", "infiniops")
os.environ.setdefault("M9_IC_GEMM", "1")
os.environ.setdefault("HCCL_SOCKET_IFNAME", "eth0")
os.environ.setdefault("PYTHONUNBUFFERED", "1")

import torch as _torch
import torch.nn.functional as _F

WORKTREE = "/private/zenghua/worktrees-xstream-20261207/shim-v3"
sys.path.insert(0, os.path.join(WORKTREE, "vendored_vllm"))
sys.path.insert(0, os.path.join(WORKTREE, "tests"))
import m8_vllm_paged as m8
from m9_captured_paged import CapturedPagedDecoder

MODEL = os.environ.get("M8_MODEL", "/private/zenghua/Qwen3-8B")
PROMPT = "The capital of France is"
ART = os.path.join(WORKTREE, "artifacts/m9/m9cap_gm82_8b.json")


def d(a, b):
    return float((a.float() - b.float()).abs().max())


def main():
    print("== build ==", flush=True)
    mp, ms, svc, tok, cfg, engine = m8.build_all(MODEL, pool_source=m8.POOL_SRC)
    dec = CapturedPagedDecoder(mp, svc)
    dec.capture()
    _torch.cuda.synchronize()
    names = dec.capture_names()
    print("segments:", len(names), names[:4], "...", names[-2:], flush=True)

    ids = tok(PROMPT)["input_ids"]
    svc.register("W")
    nxt = m8.greedy_step(mp, svc, "W", _torch.tensor(ids, dtype=_torch.int64), 0)
    toks = [int(nxt.argmax(-1))]
    _torch.cuda.synchronize()

    def set_inputs(tid):
        dec._roll_req = "W"
        dec.tok_t.fill_(int(tid))
        dec.h_t.copy_(_F.embedding(dec.tok_t, dec._wemb))
        t = svc.seqlen["W"]
        dec.cos_step.copy_(dec.cos_tab[t:t + 1].view(1, 1, 1, dec.HD))
        dec.sin_step.copy_(dec.sin_tab[t:t + 1].view(1, 1, 1, dec.HD))
        _torch.mul(dec.sin_step, dec._negsign, out=dec._sin_neg_buf)

    def layer0(mode):
        svc.begin_request("W", 1)
        set_inputs(toks[-1])
        run = dec._fns["pre_0"] if mode == "eager" else (lambda: dec._run("pre_0"))
        postr = dec._fns["post_0"] if mode == "eager" else (lambda: dec._run("post_0"))
        run()
        dec._eager_attn(0)
        postr()
        _torch.cuda.synchronize()
        return dict(q_rope=dec.q_rope_t[0].clone(), k_rope=dec.k_rope_t[0].clone(),
                    v2=dec.v2_t[0].clone(), attn_out=dec.attn_out_t[0].clone(),
                    ln2=dec.ln2_t[0].clone(), act=dec.act_t[0].clone(),
                    h=dec.h_t.clone())

    def ab(tag):
        e = layer0("eager")
        g = layer0("graph")
        diffs = {k: d(e[k], g[k]) for k in e}
        print(f"{tag}: eager-vs-replay maxabsdiff {diffs}", flush=True)
        return diffs

    res = {"t1": ab("t1"), "t5": None}

    for _ in range(4):   # advance to the 5th decode step
        lg = dec.step("W", toks[-1])
        toks.append(int(lg.argmax(-1)))
    res["t5"] = ab("t5")

    for _ in range(32 - len(toks)):
        lg = dec.step("W", toks[-1])
        toks.append(int(lg.argmax(-1)))
    res["tokens"] = toks
    art = json.load(open(ART))
    res["artifact_tokens"] = art["captured"]["tokens"]
    res["tokens_match"] = bool(toks == art["captured"]["tokens"])
    maxdiff = max(list(res["t1"].values()) + list(res["t5"].values()))
    res["max_layer_diff"] = maxdiff
    res["pass"] = bool(maxdiff <= 1e-5 and res["tokens_match"])
    print("tokens_match:", res["tokens_match"], "max_layer_diff:", maxdiff,
          "PASS" if res["pass"] else "FAIL", flush=True)
    with open("/tmp/ah_iter4b_check_result.txt", "w") as f:
        f.write(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        with open("/tmp/ah_iter4b_check_result.txt", "w") as f:
            f.write("EXCEPTION\n")
    finally:
        try:
            _torch.cuda.synchronize()
        except Exception:
            pass
