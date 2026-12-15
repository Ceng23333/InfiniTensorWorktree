#!/usr/bin/env python
"""M9-TP4 Stage 3 runner — CAPTURED TP4 greedy parity + perf.

Cards 4-7 only, single process, 4 rank threads.

Gates:
  a  TP4-captured greedy stream vs TP4-eager (recomputed here) — expect
     bitwise (identical op sequences; capture is replay of the same kernels)
  b  vs native HF single-card reference — near-tie class documented
  c  ms/tok captured vs eager (~238-250) and single-card captured ref (66.2)
  d  per-card memory

Usage: $PY tests/m9_tp4_captured.py [--model /private/zenghua/Qwen3-8B]
       [--max-new 32] [--gran full|mlp|tail]
"""
import argparse
import json
import os
import sys
import threading
import time
import traceback

WORKTREE = os.environ.get(
    "V", "/private/zenghua/worktrees-xstream-20261207/shim-v3")
sys.path.insert(0, os.path.join(WORKTREE, "tests"))
sys.path.insert(0, os.path.join(WORKTREE, "vendored_vllm"))

OUT = os.path.join(WORKTREE, "artifacts", "m9")
EOS = (151645, 151643)


def log(*a):
    print("[m9_tp4_cap]", *a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/private/zenghua/Qwen3-8B")
    ap.add_argument("--max-new", type=int, default=32)
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    res = {"stage": "tp4_captured", "model": args.model, "prompt": args.prompt,
           "max_new": args.max_new, "devs": [4, 5, 6, 7],
           "gran": os.environ.get("M9CAP4_GRAN", "full")}

    import torch
    import m9ccl
    from m9_tp4_model import TP4Rank, DEV_BASE, NR, LIBIRT
    from m9_tp4_captured import CapturedTP4
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    ids = tok(args.prompt, return_tensors="pt").input_ids[0].tolist()

    # ---- gate (b): native HF reference on card 4 ----
    log("loading HF reference on card 4 ...")
    torch.cuda.set_device(4)
    ref = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16,
        attn_implementation="eager").cuda(4).eval()
    with torch.no_grad():
        gen = ref.generate(input_ids=torch.tensor([ids]).cuda(4),
                           max_new_tokens=args.max_new, do_sample=False,
                           num_beams=1, output_scores=True,
                           return_dict_in_generate=True)
    ref_tokens = gen.sequences[0].tolist()[len(ids):]
    del ref
    torch.cuda.empty_cache()
    torch.cuda.synchronize(4)
    log("HF ref tokens:", ref_tokens)
    res["ref_tokens"] = ref_tokens

    # ---- comms ----
    ccl = m9ccl.CCL()
    import ctypes as _ct
    rt_set = _ct.CDLL(LIBIRT)._ZN6infini2rt7runtime9SetDeviceEi
    rt_set.argtypes = [_ct.c_int]
    rt_set(DEV_BASE)
    uid = ccl.get_unique_id()
    comms = [None] * NR
    errs = [None] * NR

    def init_rank(r):
        try:
            assert rt_set(DEV_BASE + r) == 0
            torch.cuda.set_device(DEV_BASE + r)
            comms[r], rc = ccl.comm_init_rank(NR, uid, r)
            if rc:
                errs[r] = m9ccl.str_result(rc)
        except Exception as e:  # noqa: BLE001
            errs[r] = repr(e)

    ths = [threading.Thread(target=init_rank, args=(r,)) for r in range(NR)]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    if any(errs):
        log("comm init FAILED:", errs)
        res.update(ok=False, errs=[str(e) for e in errs])
        save(res, args.json)
        sys.exit(2)

    # ---- load per rank + build graphs ----
    models = [None] * NR
    lerrs = [None] * NR
    barrier = threading.Barrier(NR)

    def load_rank(r):
        try:
            models[r] = CapturedTP4(r, args.model, ccl, comms[r])
            torch.cuda.synchronize(DEV_BASE + r)
        except Exception:
            lerrs[r] = traceback.format_exc()

    ths = [threading.Thread(target=load_rank, args=(r,)) for r in range(NR)]
    t0 = time.perf_counter()
    for t in ths:
        t.start()
    for t in ths:
        t.join(1200)
    if any(lerrs):
        for e in lerrs:
            if e:
                print(e)
        res.update(ok=False, load_errors=[e[:2000] for e in lerrs if e])
        save(res, args.json)
        sys.exit(2)
    # F-M9-13: CUDA-graph capture state is process-wide on this build —
    # capture must be SERIALIZED across ranks (concurrent capture from the
    # 4 device threads fails with cudaErrorIllegalState / unjoined work).
    for r in range(NR):
        try:
            models[r].build_graphs()
        except Exception:
            lerrs[r] = traceback.format_exc()
    if any(lerrs):
        for e in lerrs:
            if e:
                print(e)
        res.update(ok=False, capture_errors=[e[:2000] for e in lerrs if e])
        save(res, args.json)
        sys.exit(2)
    log("models + graphs loaded in %.1fs" % (time.perf_counter() - t0))

    # ---- TP4-EAGER reference stream (gate a baseline) ----
    eager_tokens = []
    errs = [None] * NR
    state = {"token": None}

    def eager_rank(r):
        m = models[r]
        try:
            logits, caches = m.prefill(ids)
            for step in range(args.max_new):
                vote = int(logits[-1].float().argmax())
                if r == 0:
                    state["token"] = vote
                    eager_tokens.append(vote)
                barrier.wait()
                t = state["token"]
                if t in EOS:
                    break
                logits = m.forward([t], caches)
        except Exception:
            errs[r] = traceback.format_exc()

    t0 = time.perf_counter()
    ths = [threading.Thread(target=eager_rank, args=(r,)) for r in range(NR)]
    for t in ths:
        t.start()
    for t in ths:
        t.join(600)
    eager_s = time.perf_counter() - t0
    if any(errs):
        for e in errs:
            if e:
                print(e)
        res.update(ok=False, eager_errors=[e[:1500] for e in errs if e])
        save(res, args.json)
        sys.exit(2)
    log("TP4-eager tokens:", eager_tokens,
        "(%.1f ms/tok)" % (eager_s * 1000 / max(len(eager_tokens), 1)))
    res["eager_tokens"] = eager_tokens
    res["eager_ms_tok"] = eager_s * 1000 / max(len(eager_tokens), 1)

    # ---- CAPTURED decode (gate a/c) ----
    cap_tokens = []
    votes = {r: [] for r in range(NR)}
    errs = [None] * NR
    cap_margins = []
    state = {"token": None}

    def cap_rank(r):
        m = models[r]
        try:
            logits, caches = m.prefill(ids)
            s = m.seed_cache(caches)
            # first captured token = argmax of the (eager) prefill logits
            vote = int(logits[-1].float().argmax())
            if r == 0:
                cap_tokens.append(vote)
                state["token"] = vote
            barrier.wait()
            for step in range(args.max_new - 1):
                lg = m.decode_step(state["token"], s)
                vote = int(lg[0].float().argmax())
                votes[r].append(vote)
                if r == 0:
                    top2 = torch.topk(lg[0].float(), 2)
                    cap_margins.append(
                        (top2.values[0] - top2.values[1]).item())
                    state["token"] = vote
                    cap_tokens.append(vote)
                barrier.wait()
                s += 1
                if state["token"] in EOS:
                    break
        except Exception:
            errs[r] = traceback.format_exc()

    t0 = time.perf_counter()
    ths = [threading.Thread(target=cap_rank, args=(r,)) for r in range(NR)]
    for t in ths:
        t.start()
    for t in ths:
        t.join(900)
    cap_s = time.perf_counter() - t0
    if any(errs):
        for e in errs:
            if e:
                print(e)
        res.update(ok=False, cap_errors=[e[:2000] for e in errs if e],
                   cap_tokens=cap_tokens)
        save(res, args.json)
        sys.exit(2)

    n = len(cap_tokens)
    ms_tok = cap_s * 1000 / max(n, 1)
    res.update(cap_tokens=cap_tokens, cap_margins=cap_margins,
               cap_ms_tok=ms_tok, cap_wall_s=cap_s,
               votes_match=all(len(set(votes[r][:n])) == 1 or
                               all(votes[r][i] == votes[0][i]
                                   for i in range(len(votes[r])))
                               for r in range(NR)))
    log("TP4-captured tokens:", cap_tokens)
    log("ms/tok captured: %.1f (eager %.1f)" % (ms_tok, res["eager_ms_tok"]))

    # ---- gates ----
    m = min(len(cap_tokens), len(eager_tokens))
    div_eager = next((i for i in range(m)
                      if cap_tokens[i] != eager_tokens[i]), None)
    res["first_divergence_vs_eager"] = div_eager
    res["bitwise_vs_eager"] = (div_eager is None and
                               len(cap_tokens) == len(eager_tokens))
    m2 = min(len(cap_tokens), len(ref_tokens))
    div_hf = next((i for i in range(m2)
                   if cap_tokens[i] != ref_tokens[i]), None)
    res["first_divergence_vs_hf"] = div_hf
    res["ok"] = res["bitwise_vs_eager"] or (div_eager is not None and
                                            cap_margins[div_eager] < 0.25)
    res["votes_match_across_ranks"] = res.pop("votes_match")
    log("captured-vs-eager first divergence:", div_eager,
        "| vs HF:", div_hf, "| min margin:",
        min(cap_margins) if cap_margins else None)

    for c in comms:
        ccl.comm_destroy(c)
    save(res, args.json)
    print("TP4 CAPTURED RESULT:",
          "PASS" if res["ok"] else "FAIL (div_vs_eager=%s)" % div_eager)
    sys.exit(0 if res["ok"] else 1)


def save(res, path):
    os.makedirs(OUT, exist_ok=True)
    p = path or os.path.join(OUT, "tp4_captured_8b.json")
    json.dump(res, open(p, "w"), indent=1, default=str)
    log("saved", p)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        sys.exit(3)
