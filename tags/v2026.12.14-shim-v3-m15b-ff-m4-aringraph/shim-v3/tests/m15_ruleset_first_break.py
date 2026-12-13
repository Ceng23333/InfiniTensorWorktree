#!/usr/bin/env python
"""M15 S1 first-break — the vLLM-shim instance through the vllm_compat_il
RULESET on the gm84 instrument (Qwen3-0.6B, shim-side IL paged pool).

Design (S1 exit criteria, PLAN-M15-il-provider-ruleset-20261212.md):
  REF : the vendored model on REAL vllm_compat_v3 (m8.build_all — the
        proven instrument) -> greedy token stream  (the shim ground truth)
  IL  : the SAME svc pool (released between runs), SAME prompt/decoding,
        model built through the RULESET via the harness-side import flip
        (zero model-file edits) -> greedy token stream
  PASS: token streams BITWISE equal (gm82 target class at 0.6B); AST
        inventory + NI ledger emitted (ledger opened; declines recorded).

The E2 kernel face is a stub at first-break (decode_available=False), so the
whole run exercises the ruleset's own score-math path — the S4 binding
upgrades decode later. This is the R1 mitigation: ruleset correctness BEFORE
any C++ exists.

Usage: $PY tests/m15_ruleset_first_break.py [--model /path] [--max-new N]
       [--json-out path]
Artifacts: artifacts/m15/ruleset_first_break_0p6b.json (+ AST inventory);
NI ledger at $INFINITORCH_NI_LEDGER (opened here).
"""
import argparse
import ast
import json
import os
import sys
import time

WORKTREE = os.environ.get(
    "V", "/private/zenghua/worktrees-xstream-20261207/shim-v3")
sys.path.insert(0, os.path.join(WORKTREE, "tests"))

import m8_vllm_paged as m8   # noqa: E402  (sets env, paths, DEV_IDX)

import torch as _torch       # noqa: E402
from infinitorch.nn.modules import set_param_dtype  # noqa: E402

import vllm_compat_il as vc_il  # noqa: E402  (imports real v3 for shared math)

EOS = (151645, 151643)


def log(*a):
    print("[m15]", *a, flush=True)


# ------------------------------------------------------------------ helpers
class FeedView:
    """B2 adapter over the gm84 svc for the first-break run: the svc sets
    step_ctx per step (proven flow); the provider-fed translation
    (StepContextFeed over forward_raw kwargs) is the S2 shape."""

    def __init__(self, svc):
        self._svc = svc

    @property
    def ctx(self):
        return self._svc.step_ctx


def raw_hf_state(model_dir):
    """The checkpoint verbatim (no transposes) — for the ruleset-loader
    surface check. The proven m8 loader runs AFTER it and owns final state."""
    from safetensors import safe_open
    idxp = os.path.join(model_dir, "model.safetensors.index.json")
    shards = (sorted(set(json.load(open(idxp))["weight_map"].values()))
              if os.path.exists(idxp) else ["model.safetensors"])
    sd = {}
    for shard in shards:
        with safe_open(os.path.join(model_dir, shard), framework="pt",
                       device="cpu") as f:
            for key in f.keys():
                sd[key] = f.get_tensor(key)
    return sd


def ast_inventory(vendored_dir):
    """Classes/methods of the vendored model file + what the ruleset binds
    (the S1 ledger closure evidence)."""
    src = open(os.path.join(vendored_dir, "vllm_qwen3_model_v3.py"),
               encoding="utf-8").read()
    tree = ast.parse(src)
    classes = {}
    for n in tree.body:
        if isinstance(n, ast.ClassDef):
            classes[n.name] = [m.name for m in n.body
                               if isinstance(m, ast.FunctionDef)]
    rule_map = {
        "B1": "PagedAttentionIL: decode -> IL kernel via ILKernelFace (S4 "
              "binding); T>1 -> shared gathered-view score math (F-M9-8a)",
        "B2": "StepContextFeed / FeedView: forward_raw bundle -> "
              "{\"slots\",\"table\",\"t0\"}",
        "B3": "build_vllm_config_from_il / build_cache_config_from_il",
        "B4": "load_weights (HF 1:1 + fused splits; m8 loader owns final "
              "state at first-break)",
        "B5": "greedy_argmax passthrough (provider.step -> token id)",
        "B6": "REGIME accepted restriction (graphs-off, B=1, TP1)",
        "B7": "TP1 only (infinitorch.dist noop); TP4 = M15b",
    }
    return {"model_file": "vllm_qwen3_model_v3.py", "classes": classes,
            "ruleset_module": "vllm_compat_il.py", "b_rule_map": rule_map,
            "model_file_edits": 0}


# --------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get(
        "M8_MODEL", "/private/zenghua/Qwen3-0.6B"))
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--json-out", default=os.path.join(
        WORKTREE, "artifacts/m15/ruleset_first_break_0p6b.json"))
    args = ap.parse_args()

    ledger = os.environ.get("INFINITORCH_NI_LEDGER")
    if ledger:
        os.makedirs(os.path.dirname(ledger), exist_ok=True)
        open(ledger, "a").close()   # NI ledger OPENED (declines appended by
        # infinitorch.ni require_* calls; none expected on this dense 0.6B path)
        log(f"NI ledger opened: {ledger}")

    res = {"stage": "m15_ruleset_first_break", "model": args.model,
           "max_new": args.max_new, "ruleset": "vendored_vllm/vllm_compat_il.py",
           "regime": vc_il.REGIME}
    set_param_dtype(_torch.bfloat16)

    # ---------------- STAGE REF — real v3 (no flip), the proven instrument
    t0 = time.time()
    mp, ms, svc, tok, cfg, engine = m8.build_all(args.model,
                                                 pool_source=m8.POOL_SRC)
    log(f"REF build (real v3) {time.time() - t0:.0f}s "
        f"(pool_source={m8.POOL_SRC}, blocks={svc.num_blocks})")
    ids = tok(m8.PROMPT)["input_ids"]
    toks_ref = m8.gen_greedy(mp, svc, "m15-ref", ids, args.max_new)
    ref_steps = None
    res["ref_tokens"] = toks_ref
    log(f"REF stream ({len(toks_ref)} tok): {toks_ref[:16]} ...")
    svc.release("m15-ref")
    _torch.cuda.synchronize()
    st = svc.stats()
    res["svc_after_ref"] = st
    assert st["free"] == svc.num_blocks, f"pool not clean after REF: {st}"

    # ---------------- FLIP + STAGE IL — the ruleset instance
    sys.modules["vllm_compat_v3"] = vc_il            # the harness-side flip
    sys.modules.pop("vllm_qwen3_model_v3", None)     # force fresh binding
    import vllm_qwen3_model_v3 as vq_il              # binds the RULESET
    t0 = time.time()
    feed = FeedView(svc)
    kernels = vc_il.ILKernelFace()                   # E2 stub: fallback path
    vllm_config = vc_il.build_vllm_config_from_il(
        cfg, svc, feed, kernels, svc.layer_views, max_len=4096)
    model_il = vq_il.Qwen3ForCausalLM(vllm_config=vllm_config, prefix="")
    # ruleset-loader surface check (informational at first-break; the proven
    # m8 loader runs after and owns final state)
    try:
        keys = vc_il.load_weights(model_il, raw_hf_state(args.model))
        res["ruleset_loader"] = {"ok": True, "keys": len(keys)}
    except Exception as e:                           # noqa: BLE001 — recorded
        res["ruleset_loader"] = {"ok": False, "error": repr(e)}
    n = m8.load_model_weights(model_il, args.model)
    log(f"IL build (ruleset flip) {time.time() - t0:.0f}s, weights {n}")

    # attention-core binding proof: the paged core must BE PagedAttentionIL
    cores = {type(a).__name__ for a in _iter_attn(model_il)}
    res["il_attention_cores"] = sorted(cores)
    log(f"IL attention cores: {sorted(cores)}")

    toks_il = m8.gen_greedy(model_il, svc, "m15-il", ids, args.max_new)
    res["il_tokens"] = toks_il
    log(f"IL  stream ({len(toks_il)} tok): {toks_il[:16]} ...")
    svc.release("m15-il")
    _torch.cuda.synchronize()

    # ---------------- verdict
    ok = (toks_ref == toks_il) and \
        res.get("ruleset_loader", {}).get("ok") is not False and \
        cores == {"PagedAttentionIL"}
    res["tokens_bitwise_equal"] = toks_ref == toks_il
    res["verdict"] = "PASS" if ok else "FAIL"
    res["ast_inventory"] = ast_inventory(m8.VENDORED)
    os.makedirs(os.path.dirname(args.json_out), exist_ok=True)
    json.dump(res, open(args.json_out, "w"), indent=1, default=str)
    log(f"saved {args.json_out}")
    if toks_ref != toks_il:
        for i, (a, b) in enumerate(zip(toks_ref, toks_il)):
            if a != b:
                log(f"FORK at step {i}: ref={a} il={b} "
                    f"(ref ctx: {toks_ref[max(0, i - 4):i]})")
                break
    log(f"VERDICT: {res['verdict']}")
    sys.exit(0 if ok else 1)


def _iter_attn(model):
    for name, mod in model.named_modules():
        if name.endswith(".self_attn") and hasattr(mod, "attn"):
            yield mod.attn


if __name__ == "__main__":
    main()
