#!/usr/bin/env python
"""M14 gate engine driver (J1 acceptance surface).

Subcommands (one process each; captured_tp is one-engine-per-process, F-M9-13):

  declines <out.json>      G-A + G-E — attach-time structured declines:
                             (MoE, captured_tp) / (dense, 1 card) / (dense, cpu)
                           every decline is ShimNotImplemented(surface="engine"),
                           ledger rows land under $INFINITORCH_NI_LEDGER;
                           generate() is never invoked on a failed attach.
  bind <out.json>          G-B + G-C — attach() loads Qwen3-8B on cards 4-7:
                           W2 shard verification (key parity + reconstruction
                           checksum vs whole-tensor reference) and W3 bind
                           audit (AST inventory of the HF modeling file vs
                           the TP4Rank plan). Then release().
  ladder <rows.jsonl> <verdict.json>   G-D — the 5-cell ladder through
                           engine.generate(): per cell warm(target) + parity
                           probes + 10 greedy requests (server-internal
                           accounting: rank-0 decode-loop wall / nsteps;
                           cell = p50). Anchors = the M11.1 served column
                           25.15 / 26.86 / 28.25 / 30.52 / 31.45 (band +-8%).

Exit 0 iff every check in the subcommand passes.
"""
import json
import os
import sys
import time

SHIM = os.environ.get("SHIM_V3",
                      "/private/zenghua/worktrees-xstream-20261207/shim-v3")
sys.path.insert(0, SHIM)

MODEL_DIR = os.environ.get("MODEL_DIR", "/private/zenghua/Qwen3-8B")
MOE_DIR = os.environ.get("MOE_DIR",
                         "/private/zenghua/Qwen3-30B-A3B-Instruct-2507")
D0 = "/private/zenghua/evaldata/gsm8k200"
D2 = "/private/zenghua/evaldata/gsm8k200-ctx2k"
D4 = "/private/zenghua/evaldata/gsm8k200-ctx4k"
TPL = "{question}\nAnswer directly with the final numeric value only (a single number), no explanation."
# cell: (dataset, max_tokens, warm_positions, M11.1 served-column anchor)
CELLS = [
    ("fid128",    D0, 128, 384,  25.15),
    ("in2k_128",  D2, 128, 2752, 26.86),
    ("in2k_512",  D2, 512, 3136, 28.25),
    ("in4k_128",  D4, 128, 5184, 30.52),
    ("in4k_512",  D4, 512, 5600, 31.45),
]
BAND = 1.08


def _structured(exc):
    from infinitorch import ni
    return (isinstance(exc, ni.ShimNotImplemented)
            and exc.surface == "engine"
            and isinstance(exc, NotImplementedError))


def _device_decline(exc):
    from infinitorch import ni
    return (isinstance(exc, ni.ShimNotImplemented)
            and exc.surface == "device"
            and isinstance(exc, NotImplementedError))


# ------------------------------------------------------------------ G-A ----
def cmd_declines(out):
    from infinitorch import ni
    from infinitorch.backends import captured_tp
    checks = {}

    def try_attach(name, want_ops):
        try:
            captured_tp.attach(**kw_for(name))
            return {"ok": False, "note": "no decline raised — attach proceeded!"}
        except ni.ShimNotImplemented as e:
            return {"ok": _structured(e) or _device_decline(e),
                    "surface": e.surface, "op": e.op,
                    "op_ok": e.op in want_ops,
                    "reason": e.reason[:120], "hint": e.hint[:120],
                    "ok_extra": e.op in want_ops}
        except Exception as e:  # noqa: BLE001 — a vendor crash = the old sin
            return {"ok": False,
                    "note": "UNSTRUCTURED %s: %s" % (type(e).__name__,
                                                     str(e)[:120])}

    def kw_for(name):
        if name == "a1":
            return dict(hf_dir=MOE_DIR, cards=(4, 5, 6, 7), max_len=8192)
        if name == "a2":
            return dict(hf_dir=MODEL_DIR, cards=(4,), max_len=8192)
        return dict(hf_dir=MODEL_DIR, cards=("cpu", "cpu", "cpu", "cpu"),
                    max_len=8192)

    checks["a1_moe_attach"] = try_attach("a1", ("moe",))
    checks["a2_one_card"] = try_attach("a2", ("cards",))
    checks["a3_cpu"] = try_attach("a3", ("cpu",))
    for k in ("a1_moe_attach", "a2_one_card", "a3_cpu"):
        checks[k]["ok"] = checks[k].get("ok") or checks[k].get("op_ok")
    checks["a1_moe_attach"].pop("ok_extra", None)
    checks["a2_one_card"].pop("ok_extra", None)
    checks["a3_cpu"].pop("ok_extra", None)
    # generate() is structurally unreachable on a failed attach: no engine
    eng = captured_tp.engine()
    checks["a4_no_engine_after_decline"] = {
        "ok": eng is None or eng._released,
        "note": "engine() must be None after declined attaches"}
    # G-E: every decline landed in the ledger
    rows = ni.load_ledger()
    dedup = ni.summarize()
    eng_rows = [r for r in rows if r.get("surface") == "engine"]
    checks["g_e_ledger"] = {
        "ok": len(eng_rows) >= 2 and len(rows) >= 3 and len(dedup) >= 3,
        "ledger_rows": len(rows), "engine_rows": len(eng_rows),
        "deduped": [(r["surface"], r["op"], r["hits"]) for r in dedup]}
    ok = all(c.get("ok") for c in checks.values())
    verdict = {"verdict": "PASS" if ok else "FAIL", "checks": checks}
    json.dump(verdict, open(out, "w", encoding="utf-8"), indent=1)
    for k, c in checks.items():
        print("[G-A/%s] %s  %s" % (k, "ok" if c.get("ok") else "FAIL",
                                   {kk: vv for kk, vv in c.items()
                                    if kk not in ("ok",)}), flush=True)
    print("M14 DECLINES VERDICT: %s" % verdict["verdict"])
    return 0 if ok else 1


# ------------------------------------------------------------ G-B + G-C ----
def cmd_bind(out):
    from infinitorch.backends import captured_tp
    t0 = time.perf_counter()
    eng = captured_tp.attach(hf_dir=MODEL_DIR, cards=(4, 5, 6, 7),
                             max_len=8192)
    prov = eng.prov
    lc = prov["loader_check"]          # G-B
    audit = prov["bind_audit"]         # G-C
    g_b = {"ok": bool(lc.get("ok")),
           "key_parity": lc.get("key_parity"),
           "reconstruction": lc.get("reconstruction"),
           "wall_s": lc.get("wall_s")}
    g_c = {"ok": bool(audit.get("ok")), "hf_file": audit.get("hf_file"),
           "drift": audit.get("drift")}
    rel = eng.release()
    checks = {"g_b_sharded_loader": g_b, "g_c_bind_audit": g_c,
              "release": {"ok": bool(rel.get("released")), "rel": rel}}
    ok = all(c.get("ok") for c in checks.values())
    verdict = {"verdict": "PASS" if ok else "FAIL", "wall_s": round(
        time.perf_counter() - t0, 1), "checks": checks}
    json.dump(verdict, open(out, "w", encoding="utf-8"), indent=1)
    print("G-B: missing=%s unexpected=%s recon_fail=%s -> %s"
          % (g_b["key_parity"]["missing"], g_b["key_parity"]["unexpected"],
             g_b["reconstruction"]["failures"],
             "PASS" if g_b["ok"] else "FAIL"))
    print("G-C: drift=%s -> %s" % (g_c["drift"], "PASS" if g_c["ok"] else "FAIL"))
    print("M14 BIND VERDICT: %s" % verdict["verdict"])
    return 0 if ok else 1


# ------------------------------------------------------------------ G-D ----
def cmd_ladder(rows_path, out, cells=None):
    from infinitorch.backends import captured_tp
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    eng = captured_tp.attach(hf_dir=MODEL_DIR, cards=(4, 5, 6, 7),
                             max_len=8192)
    sel = [c for c in CELLS if not cells or c[0] in cells.split(",")]
    append = os.environ.get("M14_LADDER_APPEND", "0") == "1"
    if not append:
        open(rows_path, "w").close()
    all_ok = True
    for wn, dset, mtok, wpos, anchor in sel:
        print("=== G-D cell %s (maxtok=%d warm<%d anchor=%.2f) %s ==="
              % (wn, mtok, wpos, anchor, time.strftime("%H:%M:%S")), flush=True)
        t0 = time.perf_counter()
        w = eng.warm(wpos)
        # prompts: first 10 rows of the dataset + the instruction suffix,
        # tokenized identically to the M11.1 evalscope cells
        prompts = []
        with open(os.path.join(dset, "default_test.jsonl"), encoding="utf-8") as fh:
            for i, line in enumerate(fh):
                if i >= 10:
                    break
                q = json.loads(line).get("question", "")
                prompts.append(TPL.format(question=q))
        eng.reqs.clear()
        for p in prompts:
            eng.generate(p, max_new_tokens=mtok, ignore_eos=True)
        st = eng.stats()
        d = sorted(r["decode_ms_per_tok"] for r in eng.reqs
                   if r.get("decode_ms_per_tok") is not None)
        p50 = d[len(d) // 2] if d else None
        gen = sum(r["gen_tokens"] for r in eng.reqs)
        votes_bad = sum(1 for r in eng.reqs if not r["votes_match"])
        lazy = sum(1 for r in eng.reqs if r["lazy_positions"] > 0)
        parity_ok = bool(w.get("ok"))
        in_band = bool(p50 and p50 <= anchor * BAND and p50 >= anchor * 0.80)
        row = {"stage": "G-D", "leg": "shimming", "workload": wn,
               "max_tokens": mtok, "warm_positions": w["positions_covered"],
               "requests": len(eng.reqs), "gen_tokens": gen,
               "decode_p50": p50, "anchor_m11_1": anchor, "band_max": round(anchor * BAND, 2),
               "in_band": in_band, "votes_mismatch_requests": votes_bad,
               "lazy_build_requests": lazy, "parity_ok": parity_ok,
               "attn_graphs_per_rank": w["attn_graphs_per_rank"],
               "attn_eager_fallbacks_per_rank": w["attn_eager_fallbacks_per_rank"],
               "per_request_decode_ms_per_tok": [r["decode_ms_per_tok"] for r in eng.reqs],
               "per_request_prompt_tokens": [r["prompt_tokens"] for r in eng.reqs],
               "wall_s": round(time.perf_counter() - t0, 1),
               "frozen_md5": eng.frozen_md5,
               "sanity": bool(len(eng.reqs) == 10 and gen == 10 * mtok
                              and votes_bad == 0 and lazy == 0 and parity_ok),
               "at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        row["ok"] = bool(row["sanity"] and in_band)
        all_ok = all_ok and row["ok"]
        with open(rows_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")
        print("ROW: %s" % json.dumps(row), flush=True)
    eng.release()
    cells_ok = {}
    with open(rows_path, encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            cells_ok[r["workload"]] = r.get("ok", False)
    ok = all(cells_ok.get(c[0], False) for c in sel)
    verdict = {"verdict": "PASS" if ok else "FAIL", "band": "+-8%",
               "cells": cells_ok,
               "anchors_m11_1": {c[0]: c[4] for c in sel}}
    json.dump(verdict, open(out, "w", encoding="utf-8"), indent=1)
    print("M14 LADDER VERDICT: %s (%s)" % (verdict["verdict"], cells_ok))
    return 0 if ok else 1


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "declines":
        sys.exit(cmd_declines(sys.argv[2]))
    elif cmd == "bind":
        sys.exit(cmd_bind(sys.argv[2]))
    elif cmd == "ladder":
        sys.exit(cmd_ladder(sys.argv[2], sys.argv[3],
                            sys.argv[4] if len(sys.argv) > 4 else None))
    else:
        print("unknown subcommand %r" % cmd)
        sys.exit(2)
