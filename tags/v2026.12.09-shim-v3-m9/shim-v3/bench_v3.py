#!/usr/bin/env python
"""bench_v3.py — M0 band harness with the init | capture | decode timing split.

Runs the FROZEN native runner protocol (bench_matrix_infinilm.py --tp 4,
Qwen3-32B bf16, static KV, greedy 32 tok) in the three G-M0 band modes and
normalizes results into {init_s, capture_s, decode_ms_per_token}:

  off     INFINILM_MARS_GEMM_BACKEND=infiniops                 -> floor band 69±2
  on      mars_aten + LD_PRELOAD=/tmp/libgemmfix_native.so     -> aten band 115/118
  hybrid  on + --enable-graph (C-pass protocol)                -> hybrid band 82±2

The split (G-M0's contract, reused by G-M4-4):
  init_s    = runner-reported build+load time
  capture_s = first warmup of the first case (hybrid captures there; eager ~ 0)
  decode    = per-case decode_ms_per_token from the runner JSON

Usage: python bench_v3.py --mode off|on|hybrid --tp 4 --json-out FILE
This driver only orchestrates; the band numbers come from the frozen runner.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
P_SHIM = os.environ.get("XSTREAM_P", "/private/zenghua/worktrees-xstream-20261207/infini-torch-shim")
RUNNER = os.path.join(P_SHIM, "bench_matrix_infinilm.py")
PRELOAD = "/tmp/libgemmfix_native.so"

MODES = {
    "off": {"backend": "infiniops", "preload": None, "graph": False},
    "on": {"backend": "mars_aten", "preload": PRELOAD, "graph": False},
    "hybrid": {"backend": "mars_aten", "preload": PRELOAD, "graph": True},
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=sorted(MODES))
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--max-new", type=int, default=32)
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()
    mode = MODES[args.mode]

    env = dict(os.environ)
    env["INFINILM_MARS_GEMM_BACKEND"] = mode["backend"]
    if mode["preload"]:
        env["LD_PRELOAD"] = mode["preload"]
    else:
        env.pop("LD_PRELOAD", None)

    out_json = args.json_out or os.path.join(HERE, "artifacts", f"bench_v3_{args.mode}.json")
    cmd = [sys.executable, RUNNER, "--tp", str(args.tp), "--max-new", str(args.max_new),
           "--json-out", out_json]
    if mode["graph"]:
        cmd.append("--enable-graph")

    t0 = time.time()
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    wall_s = round(time.time() - t0, 1)
    # The frozen runner crashes at teardown AFTER saving its json (documented,
    # pre-existing; must be fixed by M4-6). Tolerate rc != 0 when the json landed.
    if proc.returncode != 0 and not os.path.exists(out_json):
        tail = "\n".join((proc.stdout + proc.stderr).splitlines()[-25:])
        print(f"[bench_v3] runner failed rc={proc.returncode}\n{tail}", file=sys.stderr)
        sys.exit(proc.returncode or 1)
    teardown_rc = proc.returncode

    init_s = None
    m = re.search(r"LLM ready \(build\+load\) in ([0-9.]+)s", proc.stdout)
    if m:
        init_s = float(m.group(1))

    with open(out_json) as f:
        runner = json.load(f)
    cases = {}
    for name, c in runner.get("cases", {}).items():
        cases[name] = {
            "warmup_s": c.get("warmup_s"),
            "prefill_1tok_s": c.get("prefill_1tok_s"),
            "decode_ms_per_token": c.get("decode_ms_per_token"),
            "ms_per_token_incl_prefill": c.get("ms_per_token_incl_prefill"),
            "text": c.get("text"),
        }
    first = next(iter(runner.get("cases", {}).values()), None)
    result = {
        "driver": "bench_v3.py",
        "mode": args.mode,
        "backend": mode["backend"],
        "preload": mode["preload"],
        "enable_graph": mode["graph"],
        "tp": args.tp,
        "init_s": init_s,
        "capture_s": first.get("warmup_s") if first else None,
        "wall_s": wall_s,
        "cases": cases,
        "runner_json": out_json,
        "runner_teardown_rc": teardown_rc,
        "stderr_tail": "\n".join(proc.stderr.splitlines()[-10:]),
    }
    split_json = out_json.replace(".json", ".split.json")
    with open(split_json, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps({k: result[k] for k in ("mode", "init_s", "capture_s", "wall_s")}, indent=None))
    for name, c in cases.items():
        print(f"[bench_v3] {name}: decode {c['decode_ms_per_token']} ms/tok "
              f"(warmup {c['warmup_s']}s, prefill {c['prefill_1tok_s']}s)")
    print(f"[bench_v3] split -> {split_json}")


if __name__ == "__main__":
    main()
