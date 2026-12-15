#!/usr/bin/env python
"""M9 probe — gm83 fork margins (F-M8-P1-5 near-tie evidence).

Runs the gm83 flow (0.6B) capturing per-step top-2 logit margins for
request 0 in the SOLO context and in the CONCURRENT (P=4) context.
If the token-6 flip has sub-noise margins in both contexts (bf16 GEMM
noise band ~1e-2 for these magnitudes), the gate failure is the
documented near-tie class, not corruption.
"""
import json
import os
import sys

os.environ.setdefault("INFINILM_MARS_GEMM_BACKEND", "infiniops")

import torch as _torch

WORKTREE = os.environ.get(
    "V", "/private/zenghua/worktrees-xstream-20261207/shim-v3")
sys.path.insert(0, WORKTREE)
sys.path.insert(0, os.path.join(WORKTREE, "vendored_vllm"))

import m8_vllm_paged as R


def margin_step(mp, svc, req, ids_new, past_len):
    lt = R.greedy_step(mp, svc, req, ids_new, past_len).reshape(-1)
    top2 = _torch.topk(lt.float(), 2)
    m = float(top2.values[0] - top2.values[1])
    return int(top2.indices[0]), m


def tok_step(mp, svc, req, ids_new, past_len):
    return int(R.greedy_step(mp, svc, req, ids_new, past_len).reshape(-1).argmax(-1))


def main():
    model_dir = "/private/zenghua/Qwen3-0.6B"
    max_new = 12
    mp, ms, svc, tok, cfg, engine = R.build_all(model_dir, pool_source=R.POOL_SRC)
    sent = ("The quick brown fox jumps over the lazy dog near the river bank "
            "while the old lighthouse keeper counts the waves and the "
            "seagulls circle above the harbor bells ring at noon and the "
            "fishermen mend their nets before the storm arrives at dawn. ")
    pre = tok(sent)["input_ids"]
    while len(pre) < 600:
        pre = pre + tok(sent)["input_ids"]
    pre = pre[:600]
    suffixes = [tok(t)["input_ids"][:8] for t in
                (" Paris is a city", " Rome is a city", " Berlin is a city",
                 " Madrid is a city")]

    res = {"stage": "m9_gm83_margin", "model": model_dir}

    # --- solo p0 with margins ---
    svc.register("solo0")
    ids = _torch.tensor(pre + suffixes[0], dtype=_torch.int64)
    nxt, m = margin_step(mp, svc, "solo0", ids, 0)
    toks, margins = [nxt], [m]
    for _ in range(max_new - 1):
        nxt, m = margin_step(mp, svc, "solo0",
                             _torch.tensor([toks[-1]], dtype=_torch.int64),
                             len(pre) + len(suffixes[0]) + len(toks) - 1)
        toks.append(nxt)
        margins.append(m)
    res["solo0_tokens"] = toks
    res["solo0_margins"] = margins
    svc.release("solo0")

    # --- concurrent with p0 margins ---
    svc.register("prefix")
    R.greedy_step(mp, svc, "prefix", _torch.tensor(pre, dtype=_torch.int64), 0)
    for i in range(4):
        svc.register(f"p{i}")
        svc.fork("prefix", f"p{i}")
    outs = {}
    p0_margins = []
    for i, suf in enumerate(suffixes):
        ids = _torch.tensor(suf, dtype=_torch.int64)
        t0 = svc.seqlen[f"p{i}"]
        if i == 0:
            nxt, m = margin_step(mp, svc, "p0", ids, t0)
            p0_margins.append(m)
        else:
            nxt = tok_step(mp, svc, f"p{i}", ids, t0)
        outs[f"p{i}"] = [int(nxt)]
    for step in range(max_new - 1):
        for i in range(4):
            cur = outs[f"p{i}"]
            ids = _torch.tensor([cur[-1]], dtype=_torch.int64)
            past = len(pre) + len(suffixes[i]) + len(cur) - 1
            if i == 0:
                nxt, m = margin_step(mp, svc, "p0", ids, past)
                p0_margins.append(m)
            else:
                nxt = tok_step(mp, svc, f"p{i}", ids, past)
            outs[f"p{i}"].append(int(nxt))
    res["conc_p0_tokens"] = outs["p0"]
    res["conc_p0_margins"] = p0_margins
    res["fork_position"] = next(
        (i for i, (a, b) in enumerate(zip(res["solo0_tokens"], outs["p0"]))
         if a != b), None)
    res["solo_tokens_match_bridge"] = res["solo0_tokens"]

    out = os.path.join(WORKTREE, "artifacts", "m9", "m9_gm83_margin.json")
    with open(out, "w") as f:
        json.dump(res, f, indent=1)
    print("[m9-margin] solo0 :", toks)
    print("[m9-margin] solomg:", [round(x, 4) for x in margins])
    print("[m9-margin] conc0 :", outs["p0"])
    print("[m9-margin] concmg:", [round(x, 4) for x in p0_margins])
    print("[m9-margin] fork_at:", res["fork_position"], "->", out)


if __name__ == "__main__":
    main()
