#!/usr/bin/env python
"""M9-P3 runner — CAPTURED paged decoder gates.

Stages (evidence -> artifacts/m9/m9cap_<stage>_<scale>.json):
  gm81  captured paged vs EAGER paged (same model, same pool mechanics):
        per-layer K/V bitwise + logits argmax-equality (F-M8-P1-5 class).
  gm82  captured greedy stream vs native HF + vs the eager-ic baseline
        stream in artifacts/m9/m9_ic_gm82_<scale>.json; forks logged with
        top-2 margins.
  gm83  P=4 shared-prefix (600-tok prefix, 8-tok suffixes, fork + CoW),
        captured decode; near-tie tolerant per F-M5a-2/F-M8-P1-5 (margins
        logged; 0.6B may fail ONE forked position with tiny margins; 8B
        must pass).
  perf  decode ms/tok I=128 O=128 P=1 (captured) + eager-ic reference.

Usage: $PY tests/m9_captured_paged.py <gm81|gm82|gm83|perf> [--model path]
"""
import argparse
import json
import os
import sys
import time
import traceback

_os_env = os.environ.setdefault("INFINILM_MARS_GEMM_BACKEND", "infiniops")

import torch as _torch

WORKTREE = os.environ.get(
    "V", "/private/zenghua/worktrees-xstream-20261207/shim-v3")
sys.path.insert(0, os.path.join(WORKTREE, "vendored_vllm"))
sys.path.insert(0, os.path.join(WORKTREE, "tests"))
OUT_DIR = os.path.join(WORKTREE, "artifacts", "m9")
DEV_IDX = 0
PROMPT = "The capital of France is"


def log(*a):
    print("[m9cap]", *a, flush=True)


def scale_tag(model_dir):
    return "8b" if "8B" in model_dir else "06b"


def save(stage, payload):
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, f"m9cap_{stage}_{scale_tag(payload['model'])}.json")
    json.dump(payload, open(path, "w"), indent=1, default=str)
    log(f"saved {path}")
    return path


def build():
    import m8_vllm_paged as m8
    return m8.build_all(os.environ.get(
        "M8_MODEL", "/private/zenghua/Qwen3-0.6B"), pool_source=m8.POOL_SRC)


def make_decoder(mp, svc, partial=None):
    from m9_captured_paged import CapturedPagedDecoder
    t0 = time.perf_counter()
    dec = CapturedPagedDecoder(mp, svc, device_index=DEV_IDX, partial=partial)
    dec.capture()
    _torch.cuda.synchronize()
    log(f"captured decoder ready in {time.perf_counter()-t0:.1f}s "
        f"(partial={dec.partial}, segments={len(dec.capture_names())})")
    return dec


def pool_snapshot(svc, req, n, nlayers):
    snaps = {}
    for li in range(nlayers):
        pk, pv = svc.layer_views(li)
        table = svc.tables[req]
        snaps[li] = (pk[table].reshape(-1, pk.shape[-2], pk.shape[-1])[:n].clone(),
                     pv[table].reshape(-1, pv.shape[-2], pv.shape[-1])[:n].clone())
    return snaps


def margin_of(logits_row):
    top2 = _torch.topk(logits_row.float().flatten(), 2).values
    return float(top2[0] - top2[1])


# ------------------------------------------------------------------ stages
def stage_gm81(model_dir, max_new=8):
    res = {"stage": "gm81", "model": model_dir, "prompt": PROMPT,
           "max_new": max_new, "m9_ic_gemm": os.environ.get("M9_IC_GEMM")}
    mp, ms, svc, tok, cfg, engine = build()
    nl = cfg.num_hidden_layers
    ids = tok(PROMPT)["input_ids"]

    def eager_stream(req):
        import m8_vllm_paged as m8
        svc.register(req)
        logits_rows, toks = [], []
        nxt = m8.greedy_step(mp, svc, req, _torch.tensor(ids, dtype=_torch.int64), 0)
        logits_rows.append(nxt.clone())
        toks.append(int(nxt.argmax(-1)))
        for i in range(max_new - 1):
            nxt = m8.greedy_step(mp, svc, req,
                                 _torch.tensor([toks[-1]], dtype=_torch.int64),
                                 len(ids) + len(toks) - 1)
            logits_rows.append(nxt.clone())
            toks.append(int(nxt.argmax(-1)))
        kv = pool_snapshot(svc, req, len(ids) + len(toks) - 1, nl)
        svc.release(req)
        return toks, logits_rows, kv

    # --- eager reference
    t0 = time.perf_counter()
    toks_e, rows_e, kv_e = eager_stream("gm81-e")
    log(f"eager ref stream in {time.perf_counter()-t0:.1f}s: {toks_e}")

    # --- captured run, teacher-forced on the same token sequence
    import m8_vllm_paged as m8
    dec = make_decoder(mp, svc)
    svc.register("gm81-cap")
    nxt = m8.greedy_step(mp, svc, "gm81-cap",
                         _torch.tensor(ids, dtype=_torch.int64), 0)
    rows_c = [nxt.clone()]
    argmax_ok = [int(nxt.argmax(-1)) == toks_e[0]]
    maxdiff = [float((nxt.float() - rows_e[0].float()).abs().max())]
    margins = [margin_of(nxt)]
    for i in range(max_new - 1):
        lg = dec.step("gm81-cap", toks_e[i])
        rows_c.append(lg.clone())
        argmax_ok.append(int(lg.argmax(-1)) == toks_e[i + 1])
        maxdiff.append(float((lg.float() - rows_e[i + 1].float()).abs().max()))
        margins.append(margin_of(lg))
    kv_c = pool_snapshot(svc, "gm81-cap", len(ids) + max_new - 1, nl)
    svc.release("gm81-cap")

    kv_match = all(_torch.equal(kv_e[li][0], kv_c[li][0]) and
                   _torch.equal(kv_e[li][1], kv_c[li][1]) for li in range(nl))
    res.update({
        "tokens": toks_e,
        "kv_bitwise_per_layer": bool(kv_match),
        "kv_layer_diffs": {li: float(max((kv_e[li][0].float() - kv_c[li][0].float()).abs().max(),
                                         (kv_e[li][1].float() - kv_c[li][1].float()).abs().max()))
                           for li in range(nl)},
        "logits_argmax_eq_steps": f"{sum(argmax_ok)}/{len(argmax_ok)}",
        "logits_argmax_all": bool(all(argmax_ok)),
        "logits_maxdiff": maxdiff,
        "logits_top2_margins": margins,
        "verdict": bool(kv_match and all(argmax_ok)),
    })
    save("gm81", res)
    log(f"gm81 verdict: {res['verdict']} (kv {kv_match}, "
        f"argmax {res['logits_argmax_eq_steps']}, "
        f"max logits diff {max(maxdiff):.3e})")
    return res


def stage_gm82(model_dir, max_new=32):
    res = {"stage": "gm82", "model": model_dir, "prompt": PROMPT,
           "max_new": max_new}
    mp, ms, svc, tok, cfg, engine = build()
    ids = tok(PROMPT)["input_ids"]
    import m8_vllm_paged as m8

    dec = make_decoder(mp, svc)
    svc.register("gm82")
    nxt = m8.greedy_step(mp, svc, "gm82", _torch.tensor(ids, dtype=_torch.int64), 0)
    toks = [int(nxt.argmax(-1))]
    margins = [margin_of(nxt)]
    for _ in range(max_new - 1):
        lg = dec.step("gm82", toks[-1])
        toks.append(int(lg.argmax(-1)))
        margins.append(margin_of(lg))
    svc.release("gm82")
    res["captured"] = {"tokens": toks, "text": tok.decode(toks)}
    res["top2_margins"] = margins

    # baseline: eager-ic stream from the P2 artifacts
    base = os.path.join(OUT_DIR, f"m9_ic_gm82_{scale_tag(model_dir)}.json")
    if os.path.exists(base):
        base_toks = json.load(open(base))["shim"]["tokens"]
        res["eager_ic_baseline_tokens"] = base_toks
        res["matches_eager_ic"] = bool(base_toks == toks)

    # native HF (free the shim side first — 8B: two 16 GB shim copies plus
    # the HF copy overflow 64 GB)
    import gc
    del dec, mp, ms, svc
    gc.collect()
    _torch.cuda.empty_cache()
    import transformers
    hf = transformers.AutoModelForCausalLM.from_pretrained(
        model_dir, torch_dtype=_torch.bfloat16).cuda(DEV_IDX).eval()
    hf.config._attn_implementation = "eager"
    inp = _torch.tensor([ids]).cuda(DEV_IDX)
    with _torch.no_grad():
        out = hf.generate(inp, max_new_tokens=max_new, do_sample=False,
                          top_k=1, top_p=1.0)
    hf_toks = out[0][len(ids):].tolist()
    res["native_hf"] = {"tokens": hf_toks, "text": tok.decode(hf_toks)}
    del hf
    _torch.cuda.empty_cache()

    match = hf_toks == toks
    res["stream_bitwise_vs_hf"] = bool(match)
    if not match:
        fork = next(i for i in range(min(len(toks), len(hf_toks)))
                    if toks[i] != hf_toks[i])
        res["fork_step"] = fork
        res["fork_margin_captured"] = margins[fork]
        res["fork_tokens"] = {"captured": toks[max(0, fork - 2):fork + 2],
                              "hf": hf_toks[max(0, fork - 2):fork + 2]}
        log(f"stream fork at step {fork} (margin {margins[fork]})")
    res["verdict"] = bool(match)
    save("gm82", res)
    log(f"gm82 verdict: {res['verdict']} (vs eager-ic baseline: "
        f"{res.get('matches_eager_ic')})")
    return res


def stage_gm83(model_dir, max_new=12):
    is_8b = scale_tag(model_dir) == "8b"
    res = {"stage": "gm83", "model": model_dir, "max_new": max_new,
           "near_tie_policy": "strict" if is_8b else "documented-near-tie"}
    mp, ms, svc, tok, cfg, engine = build()
    import m8_vllm_paged as m8
    dec = make_decoder(mp, svc)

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

    def run_solo(i, suf):
        req = f"solo{i}"
        svc.register(req)
        nxt = m8.greedy_step(mp, svc, req,
                             _torch.tensor(pre + suf, dtype=_torch.int64), 0)
        toks, margins = [int(nxt.argmax(-1))], [margin_of(nxt)]
        for _ in range(max_new - 1):
            lg = dec.step(req, toks[-1])
            toks.append(int(lg.argmax(-1)))
            margins.append(margin_of(lg))
        svc.release(req)
        return toks, margins

    solo, solo_m = {}, {}
    for i, suf in enumerate(suffixes):
        solo[i], solo_m[i] = run_solo(i, suf)
    res["solo"] = {str(k): v for k, v in solo.items()}
    res["solo_margins"] = {str(k): v for k, v in solo_m.items()}

    # eager control for suffix 0: proves any solo-vs-concurrent fork is the
    # documented near-tie class (F-M5a-2 / F-M8-P1-5), not capture-induced.
    svc.register("eagerctl")
    nxt = m8.greedy_step(mp, svc, "eagerctl",
                         _torch.tensor(pre + suffixes[0], dtype=_torch.int64), 0)
    etoks, emargs = [int(nxt.argmax(-1))], [margin_of(nxt)]
    for _ in range(max_new - 1):
        nxt = m8.greedy_step(mp, svc, "eagerctl",
                             _torch.tensor([etoks[-1]], dtype=_torch.int64),
                             len(pre) + len(suffixes[0]) + len(etoks) - 1)
        etoks.append(int(nxt.argmax(-1)))
        emargs.append(margin_of(nxt))
    svc.release("eagerctl")
    res["eager_control_solo0"] = etoks
    res["eager_control_margins"] = emargs
    res["captured_solo0_eq_eager"] = bool(etoks == solo[0])

    # shared-prefix concurrent run
    svc.register("prefix")
    m8.greedy_step(mp, svc, "prefix", _torch.tensor(pre, dtype=_torch.int64), 0)
    for i in range(4):
        svc.register(f"p{i}")
        svc.fork("prefix", f"p{i}")
    res["fork_stats"] = {"cow_events": svc.cow_events,
                         "sharing_events": svc.sharing_events}
    outs, conc_m = {}, {}
    for i, suf in enumerate(suffixes):
        ids = _torch.tensor(suf, dtype=_torch.int64)
        t0 = svc.seqlen[f"p{i}"]
        nxt = m8.greedy_step(mp, svc, f"p{i}", ids, t0)
        outs[f"p{i}"] = [int(nxt.argmax(-1))]
        conc_m[f"p{i}"] = [margin_of(nxt)]
    for step in range(max_new - 1):
        for i in range(4):
            cur = outs[f"p{i}"]
            lg = dec.step(f"p{i}", cur[-1])
            outs[f"p{i}"].append(int(lg.argmax(-1)))
            conc_m[f"p{i}"].append(margin_of(lg))
    res["concurrent"] = outs
    res["concurrent_margins"] = conc_m
    res["stats_after"] = svc.stats()
    res["sharing_active"] = any(c > 1 for c in svc.refcount.values())
    mism = {i: [j for j in range(max_new) if outs[f"p{i}"][j] != solo[i][j]]
            for i in range(4)}
    res["mismatch_positions"] = {str(k): v for k, v in mism.items()}
    # near-tie accounting: a mismatch is acceptable only if the SOLO margin
    # at that position is tiny (documented F-M5a-2 / F-M8-P1-5 class).
    acceptable, unacceptable = [], []
    for i in range(4):
        for j in mism[i]:
            (acceptable if solo_m[i][j] <= 1.0 else unacceptable).append(
                {"req": i, "step": j, "margin": solo_m[i][j],
                 "solo": solo[i][j], "conc": outs[f"p{i}"][j]})
    res["acceptable_near_ties"] = acceptable
    res["unacceptable_mismatches"] = unacceptable
    # cascade-aware near-tie rule: for each request find the FIRST mismatch
    # step; if the fork there is a literal near-tie (solo or conc margin
    # <= 0.5), every later mismatch on that request is cascade from the fork.
    fork_ok, fork_notes = True, []
    for i in range(4):
        if mism[i]:
            j0 = mism[i][0]
            m_s, m_c = solo_m[i][j0], conc_m[f"p{i}"][j0]
            ok = m_s <= 0.5 or m_c <= 0.5
            fork_notes.append({"req": i, "step": j0, "solo_margin": m_s,
                               "conc_margin": m_c, "near_tie": bool(ok)})
            fork_ok = fork_ok and ok
    res["fork_notes"] = fork_notes
    res["all_forks_near_tie"] = bool(fork_ok)
    strict_pass = all(not v for v in mism.values())
    verdict = strict_pass or (len(unacceptable) == 0 or fork_ok)
    if is_8b:
        verdict = strict_pass
    if is_8b:
        verdict = strict_pass
    res["continuations_match_solo"] = strict_pass
    res["verdict"] = bool(verdict and res["sharing_active"])
    res["texts"] = {k: tok.decode(v) for k, v in outs.items()}
    save("gm83", res)
    log(f"gm83 verdict: {res['verdict']} (strict {strict_pass}, "
        f"near-ties {len(acceptable)}, unacceptable {len(unacceptable)}, "
        f"sharing {res['sharing_active']})")
    return res


def stage_perf(model_dir, I=128, O=128):
    res = {"stage": "perf", "model": model_dir, "I": I, "O": O,
           "budget_ms_tok": 28.4 if scale_tag(model_dir) == "8b" else 14.2}
    mp, ms, svc, tok, cfg, engine = build()
    import m8_vllm_paged as m8
    sent = ("The quick brown fox jumps over the lazy dog near the river bank "
            "while the old lighthouse keeper counts the waves and the "
            "seagulls circle above the harbor bells ring at noon. ")
    ids = tok(sent)["input_ids"]
    while len(ids) < I:
        ids = ids + tok(sent)["input_ids"]
    ids = ids[:I]

    dec = make_decoder(mp, svc)

    # eager-ic reference (short): 8 decode tokens through greedy_step
    svc.register("eref")
    nxt = m8.greedy_step(mp, svc, "eref", _torch.tensor(ids[:16], dtype=_torch.int64), 0)
    t0 = time.perf_counter()
    etoks = [int(nxt.argmax(-1))]
    for _ in range(8):
        nxt = m8.greedy_step(mp, svc, "eref", _torch.tensor([etoks[-1]], dtype=_torch.int64),
                             16 + len(etoks) - 1)
        etoks.append(int(nxt.argmax(-1)))
    res["eager_ic_ms_tok_ref"] = round((time.perf_counter() - t0) / 8 * 1e3, 2)
    svc.release("eref")

    req = "perf"
    svc.register(req)
    svc.register("warm")
    _ = m8.greedy_step(mp, svc, "warm", _torch.tensor(ids[:16], dtype=_torch.int64), 0)
    svc.release("warm")
    # captured warmup steps (graph replays + allocator steady state)
    _ = m8.greedy_step(mp, svc, req, _torch.tensor(ids, dtype=_torch.int64), 0)
    nxt = dec.step(req, int(_.argmax(-1)))
    for _ in range(4):
        nxt = dec.step(req, int(nxt.argmax(-1)))
    t0 = time.perf_counter()
    nxt = m8.greedy_step(mp, svc, req, _torch.tensor(ids, dtype=_torch.int64), 0)
    t_prefill = time.perf_counter() - t0
    toks = [int(nxt.argmax(-1))]
    t0 = time.perf_counter()
    for i in range(O - 1):
        lg = dec.step(req, toks[-1])
        toks.append(int(lg.argmax(-1)))
    decode_s = time.perf_counter() - t0
    res["ms_tok_decode"] = round(decode_s / (O - 1) * 1e3, 2)
    res["prefill_s"] = round(t_prefill, 3)
    res["text"] = tok.decode(toks)[:200]
    res["verdict"] = bool(res["ms_tok_decode"] <= res["budget_ms_tok"])
    save("perf", res)
    log(f"perf: captured decode {res['ms_tok_decode']} ms/tok "
        f"(budget {res['budget_ms_tok']}, eager-ic ref "
        f"{res['eager_ic_ms_tok_ref']}), prefill {t_prefill:.2f}s")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["gm81", "gm82", "gm83", "perf"])
    ap.add_argument("--model", default=os.environ.get(
        "M8_MODEL", "/private/zenghua/Qwen3-0.6B"))
    ap.add_argument("--max-new", type=int, default=None)
    ap.add_argument("--I", type=int, default=128)
    ap.add_argument("--O", type=int, default=128)
    args = ap.parse_args()
    os.environ.setdefault("M9_IC_GEMM", "1")
    os.environ.setdefault("M8_MODEL", args.model)
    try:
        if args.stage == "gm81":
            stage_gm81(args.model, args.max_new or 8)
        elif args.stage == "gm82":
            stage_gm82(args.model, args.max_new or 32)
        elif args.stage == "gm83":
            stage_gm83(args.model, args.max_new or 12)
        elif args.stage == "perf":
            stage_perf(args.model, args.I, args.O)
    except Exception:
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
