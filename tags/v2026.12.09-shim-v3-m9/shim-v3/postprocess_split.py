#!/usr/bin/env python
"""Derive bench_v3 split jsons from runner jsons (post-process for runs made
before the teardown-tolerant driver fix; init/capture come from the runner json
fields init_build_plus_load_s / warmup_s)."""
import json
import os
import sys

ART = "/private/zenghua/worktrees-xstream-20261207/shim-v3/artifacts"

for mode, fn in [("off", "m0_band_off.json"), ("on", "m0_band_on.json"),
                 ("hybrid", "m0_band_hybrid.json"), ("off_rerun", "m0_band_off_rerun.json")]:
    p = os.path.join(ART, fn)
    if not os.path.exists(p):
        print("skip", fn)
        continue
    r = json.load(open(p))
    cases = {}
    for name, c in r.get("cases", {}).items():
        cases[name] = {k: c.get(k) for k in
                       ("warmup_s", "prefill_1tok_s", "decode_ms_per_token",
                        "ms_per_token_incl_prefill", "text")}
    first = next(iter(r.get("cases", {}).values()), {})
    split = {
        "driver": "postprocess_split.py",
        "mode": mode,
        "enable_graph": r.get("enable_graph"),
        "init_s": r.get("init_build_plus_load_s"),
        "capture_s": first.get("warmup_s"),
        "cases": cases,
        "runner_json": p,
    }
    out = p.replace(".json", ".split.json")
    json.dump(split, open(out, "w"), indent=2)
    print(mode, "init", split["init_s"], "capture", split["capture_s"],
          {k: v["decode_ms_per_token"] for k, v in cases.items()})
