#!/usr/bin/env python
"""M9-TP4 Stage 3b runner — ic-segment captured TP4 (gates a-d).

$PY tests/m9_tp4_ic_runner.py [--max-new 32]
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
    print("[m9_tp4_ic]", *a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/private/zenghua/Qwen3-8B")
    ap.add_argument("--max-new", type=int, default=32)
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    res = {"stage": "tp4_ic_captured", "model": args.model,
           "prompt": args.prompt, "max_new": args.max_new, "devs": [4, 5, 6, 7]}

    import torch
    import m9ccl
    from m9_tp4_model import DEV_BASE, NR, LIBIRT
    from m9_tp4_ic import ICTP4
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    ids = tok(args.prompt, return_tensors="pt").input_ids[0].tolist()

    log("loading HF reference on card 4 ...")
    torch.cuda.set_device(4)
    ref = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16,
        attn_implementation="eager").cuda(4).eval()
    with torch.no_grad():
        gen = ref.generate(input_ids=torch.tensor([ids]).cuda(4),
                           max_new_tokens=args.max_new, do_sample=False,
                           num_beams=1)
    seq = gen.sequences if hasattr(gen, "sequences") else gen
    ref_tokens = seq[0].tolist()[len(ids):]
    del ref
    torch.cuda.empty_cache()
    torch.cuda.synchronize(4)
    log("HF ref tokens:", ref_tokens)
    res["ref_tokens"] = ref_tokens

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
        res.update(ok=False, errs=[str(e) for e in errs])
        save(res, args.json)
        sys.exit(2)

    models = [None] * NR
    lerrs = [None] * NR
    barrier = threading.Barrier(NR)

    def load_rank(r):
        try:
            models[r] = ICTP4(r, args.model, ccl, comms[r])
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
    # F-M9-13: recording state is process-global — serialize build across ranks
    for r in range(NR):
        try:
            models[r].build_ic_segments()
            log("rank %d ic segments built" % r)
        except Exception:
            lerrs[r] = traceback.format_exc()
    if any(lerrs):
        for e in lerrs:
            if e:
                print(e)
        res.update(ok=False, capture_errors=[e[:2000] for e in lerrs if e])
        save(res, args.json)
        sys.exit(2)
    log("models + ic segments in %.1fs" % (time.perf_counter() - t0))

    # ---- eager reference stream (gate a baseline, inherited forward) ----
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
        t.join(900)
    eager_s = time.perf_counter() - t0
    if any(errs):
        for e in errs:
            if e:
                print(e)
        res.update(ok=False, eager_errors=[e[:1500] for e in errs if e])
        save(res, args.json)
        sys.exit(2)
    log("TP4-eager tokens:", eager_tokens)
    res["eager_tokens"] = eager_tokens
    res["eager_ms_tok"] = eager_s * 1000 / max(len(eager_tokens), 1)

    # ---- ic-captured decode ----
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
               votes_match_across_ranks=all(
                   votes[r][:n] == votes[0][:n] for r in range(NR)))
    log("TP4-ic-captured tokens:", cap_tokens)
    log("ms/tok ic-captured: %.1f (eager %.1f)" % (ms_tok, res["eager_ms_tok"]))

    m_ = min(len(cap_tokens), len(eager_tokens))
    div_eager = next((i for i in range(m_)
                      if cap_tokens[i] != eager_tokens[i]), None)
    res["first_divergence_vs_eager"] = div_eager
    res["bitwise_vs_eager"] = (div_eager is None and
                               len(cap_tokens) == len(eager_tokens))
    m2 = min(len(cap_tokens), len(ref_tokens))
    div_hf = next((i for i in range(m2)
                   if cap_tokens[i] != ref_tokens[i]), None)
    res["first_divergence_vs_hf"] = div_hf
    res["ok"] = res["bitwise_vs_eager"]
    log("ic-captured-vs-eager divergence:", div_eager, "| vs HF:", div_hf)

    for c in comms:
        ccl.comm_destroy(c)
    save(res, args.json)
    print("TP4 IC-CAPTURED RESULT:",
          "PASS" if res["ok"] else "FAIL (div=%s)" % div_eager)
    sys.exit(0 if res["ok"] else 1)


def save(res, path):
    os.makedirs(OUT, exist_ok=True)
    p = path or os.path.join(OUT, "tp4_ic_8b.json")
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
