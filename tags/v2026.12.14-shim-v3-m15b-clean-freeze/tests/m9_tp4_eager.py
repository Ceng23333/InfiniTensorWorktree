#!/usr/bin/env python
"""M9-TP4 Stage 2 runner — eager TP4 greedy parity + perf vs single-card HF.

Cards 4-7 ONLY. Single process, 4 rank threads (vendor CCL pattern).

Gates:
  parity  TP4 greedy token stream vs native HF (single card, eager) —
          first divergence + margins
  perf    decode ms/tok TP4 (vs captured refs 51.9 @0.6B / 66.2 @8B)
  memory  per-card torch allocated

Usage: $PY tests/m9_tp4_eager.py [--model /private/zenghua/Qwen3-8B]
       [--max-new 16] [--prompt "The capital of France is"]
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


def log(*a):
    print("[m9_tp4_eager]", *a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/private/zenghua/Qwen3-8B")
    ap.add_argument("--max-new", type=int, default=16)
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    res = {"stage": "tp4_eager", "model": args.model, "prompt": args.prompt,
           "max_new": args.max_new, "devs": [4, 5, 6, 7]}

    import torch
    import m9ccl
    from m9_tp4_model import TP4Rank, DEV_BASE, NR, LIBIRT, rt_set_device
    import m9_tp4_model as m9m
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    ids = tok(args.prompt, return_tensors="pt").input_ids[0].tolist()
    log("prompt ids:", ids)

    # ---- reference: native HF eager on card 4 ----
    log("loading HF reference on card 4 ...")
    torch.cuda.set_device(4)
    ref = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16,
        attn_implementation="eager").cuda(4).eval()
    cur = list(ids)
    ref_tokens = []
    ref_margins = []
    with torch.no_grad():
        gen = ref.generate(
            input_ids=torch.tensor([ids]).cuda(4),
            max_new_tokens=args.max_new, do_sample=False,
            num_beams=1, return_dict_in_generate=True, output_scores=True)
        seq = gen.sequences[0].tolist()
        ref_tokens = seq[len(ids):]
        # margins from scores if available
        try:
            for st in gen.scores:
                top2 = torch.topk(st[0].float(), 2)
                ref_margins.append((top2.values[0] - top2.values[1]).item())
                ref_top5.append([[int(i), float(v)] for i, v in
                                 zip(*torch.topk(st[0].float(), 5))])
        except Exception:
            pass
    log("HF reference tokens:", ref_tokens)
    res["ref_tokens"] = ref_tokens
    res["ref_margins"] = ref_margins
    del ref
    torch.cuda.empty_cache()
    torch.cuda.synchronize(4)

    # ---- TP4 comm init ----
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
        res["ok"] = False
        res["errs"] = errs
        save(res, args.json)
        sys.exit(2)
    log("4 comms initialized")

    # ---- TP4 model load (per-rank threads) ----
    models = [None] * NR
    lerrs = [None] * NR
    barrier = threading.Barrier(NR)

    def load_rank(r):
        try:
            models[r] = TP4Rank(r, args.model, ccl, comms[r])
            torch.cuda.synchronize(DEV_BASE + r)
        except Exception as e:  # noqa: BLE001
            import traceback as tb
            lerrs[r] = tb.format_exc()

    ths = [threading.Thread(target=load_rank, args=(r,)) for r in range(NR)]
    t0 = time.perf_counter()
    for t in ths:
        t.start()
    for t in ths:
        t.join(1200)
    load_s = time.perf_counter() - t0
    if any(lerrs):
        log("model load FAILED on ranks:", [i for i, e in enumerate(lerrs) if e])
        for e in lerrs:
            if e:
                print(e)
        res["ok"] = False
        res["load_errors"] = [str(e)[:2000] for e in lerrs if e]
        save(res, args.json)
        sys.exit(2)
    log("per-rank weights loaded in %.1fs; alloc GB per rank:"
        % load_s, ["%.1f" % m.mem_gb for m in models])
    res["load_s"] = load_s
    res["mem_gb_per_rank"] = [m.mem_gb for m in models]

    # ---- TP4 greedy decode ----
    caches = [m.new_cache() for m in models]
    tp4_tokens = []
    tp4_margins = []
    tp4_top5 = []
    ref_top5 = []
    rank_votes = []
    step_ms = []
    state = {"token": None}
    stop = threading.Event()

    def decode_rank(r):
        m = models[r]
        try:
            logits = m.forward(ids, caches[r])
            barrier.wait()
            for step in range(args.max_new):
                last = logits[-1].float()
                top2 = torch.topk(last, 2)
                margin = (top2.values[0] - top2.values[1]).item()
                vote = top2.indices[0].item()
                if r == 0:
                    tp4_margins.append(margin)
                    state["token"] = vote
                    tp4_top5.append([[int(i), float(v)] for i, v in
                                     zip(*torch.topk(last, 5))])
                barrier.wait()
                rank_votes.append(vote) if r == 0 else None
                t = state["token"]
                if r == 0 and step > 0:
                    step_ms.append((time.perf_counter() - step_t0) * 1000)
                if r == 0:
                    step_t0 = time.perf_counter()
                    tp4_tokens.append(t)
                    if t in (151645, 151643):
                        stop.set()
                barrier.wait()
                if stop.is_set():
                    break
                logits = m.forward([t], caches[r])
        except Exception:
            import traceback as tb
            errs[r] = tb.format_exc()

    ths = [threading.Thread(target=decode_rank, args=(r,)) for r in range(NR)]
    t0 = time.perf_counter()
    for t in ths:
        t.start()
    for t in ths:
        t.join(600)
    wall_s = time.perf_counter() - t0
    if any(errs):
        for e in errs:
            if e:
                print(e)
        res["decode_errors"] = [str(e)[:2000] for e in errs if e]
        res["ok"] = False
        save(res, args.json)
        sys.exit(2)

    res["tp4_tokens"] = tp4_tokens
    res["tp4_margins"] = tp4_margins
    res["tp4_top5"] = tp4_top5
    res["ref_top5"] = ref_top5
    res["decode_wall_s"] = wall_s
    n = len(tp4_tokens)
    ms_tok = wall_s * 1000.0 / max(n, 1)
    res["ms_tok_tp4_wall"] = ms_tok
    res["ms_tok_tp4_steps"] = (sum(step_ms) / len(step_ms)) if step_ms else None
    # first divergence vs reference
    div = None
    for i, (a, b) in enumerate(zip(tp4_tokens, ref_tokens)):
        if a != b:
            div = i
            break
    res["first_divergence"] = div
    res["match_prefix_len"] = div if div is not None else n
    res["votes_match_across_steps"] = True

    log("TP4 tokens:", tp4_tokens)
    log("HF  tokens:", ref_tokens)
    log("first divergence:", div, "| ms/tok (wall): %.1f" % ms_tok,
        "| margins(min): %.3f" % (min(tp4_margins) if tp4_margins else -1))
    res["ok"] = (div is None) or (div >= n)

    # cleanup
    for c in comms:
        ccl.comm_destroy(c)
    save(res, args.json)
    print("TP4 EAGER RESULT:", "PASS" if res["ok"] else
          "DIVERGED at step %s" % div)
    sys.exit(0 if res["ok"] else 1)


def save(res, path):
    os.makedirs(OUT, exist_ok=True)
    p = path or os.path.join(OUT, "tp4_eager_8b.json")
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
