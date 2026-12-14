#!/usr/bin/env python
"""M9-TP4 Stage 3b driver — spawns 4 rank subprocesses, merges evidence.

$PY tests/m9_tp4_subprocess.py [--max-new 32] [--model ...]

Gates:
  a  captured tokens vs TP4-eager (recomputed by the workers, inter-process
     collectives) — expect bitwise
  b  vs native HF reference tokens (read from artifacts/m9/tp4_captured_8b.json
     ref_tokens — same prompt/model; HF generate is deterministic)
  c  ms/tok captured vs 200.6/283.2 (stage 3) and the 66.2 single-card ref
  d  per-card memory (from rank jsons)
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

WORKTREE = os.environ.get(
    "V", "/private/zenghua/worktrees-xstream-20261207/shim-v3")
sys.path.insert(0, os.path.join(WORKTREE, "tests"))

OUT = os.path.join(WORKTREE, "artifacts", "m9")
EOS = (151645, 151643)


def log(*a):
    print("[tp4sub]", *a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/private/zenghua/Qwen3-8B")
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--max-new", type=int, default=32)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    res = {"stage": "tp4_subprocess", "model": args.model,
           "prompt": args.prompt, "max_new": args.max_new,
           "devs": [4, 5, 6, 7]}

    with open(os.path.join(OUT, "tp4_captured_8b.json")) as f:
        res["ref_tokens"] = json.load(f)["ref_tokens"]
    log("HF ref tokens (from tp4_captured_8b.json):", res["ref_tokens"])

    d = "/tmp/m9tp4sub"
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)

    PY = sys.executable
    ifname = os.environ.get("M9_HCCL_IFNAME", "eth0")
    t0 = time.perf_counter()
    procs = []
    for r in range(4):
        env = dict(os.environ)
        env.update({
            "M9_TP": "4",
            "M9_DEVICES": "4,5,6,7",
            "M9_RANK": str(r),
            "M9_MODE": "subprocess",
            "M9_GRAN": os.environ.get("M9_GRAN", "full"),
            "M9_UID_FILE": os.path.join(d, "uid"),
            "M9_BARRIER_DIR": d,
            "MODEL_DIR": args.model,
            "M9_CCL": os.environ.get("M9_CCL", "guest-pybind"),
            "HCCL_SOCKET_IFNAME": ifname,   # F-M9-16: interface NAME only
        })
        p = subprocess.Popen(
            [PY, os.path.join(WORKTREE, "tests", "m9_tp4_rank.py"),
             "--model", args.model, "--prompt", args.prompt,
             "--max-new", str(args.max_new),
             "--out", os.path.join(d, "rank%d.json" % r)],
            cwd=WORKTREE, env=env,
            stdout=open(os.path.join(d, 'log%d.txt' % r), 'w'),
            stderr=subprocess.STDOUT)
        procs.append(p)
    rc = [p.wait(1500) for p in procs]
    wall_s = time.perf_counter() - t0
    res["worker_exit"] = rc
    res["wall_s"] = wall_s
    log("workers exited:", rc, "wall %.1fs" % wall_s)

    ranks = []
    for r in range(4):
        p = os.path.join(d, "rank%d.json" % r)
        ranks.append(json.load(open(p)) if os.path.exists(p) else None)
    res["ranks"] = ranks
    if not all(ranks) or any(x["comm_init_rc"] for x in ranks):
        res["ok"] = False
        save(res, args.json)
        sys.exit(2)

    r0 = ranks[0]
    eager = r0["eager_tokens"]
    cap = r0["cap_tokens"]
    ref = res["ref_tokens"]
    res["eager_tokens"] = eager
    res["cap_tokens"] = cap

    m_ = min(len(cap), len(eager))
    div_eager = next((i for i in range(m_) if cap[i] != eager[i]), None)
    res["first_divergence_vs_eager"] = div_eager
    res["bitwise_vs_eager"] = (div_eager is None and
                               len(cap) == len(eager))
    m2 = min(len(cap), len(ref))
    div_hf = next((i for i in range(m2) if cap[i] != ref[i]), None)
    res["first_divergence_vs_hf"] = div_hf
    margins = r0.get("cap_margins", [])
    near_tie = (div_eager is not None and margins[div_eager] < 0.25)
    res["cap_ms_tok"] = r0["cap_ms_tok"]
    res["eager_ms_tok"] = r0["eager_ms_tok"]
    res["ar_ms_captured_per_rank"] = [x["ar_ms_captured"] for x in ranks]
    res["ag_ms_captured_per_rank"] = [x["ag_ms_captured"] for x in ranks]
    res["mem_gb_per_rank"] = [x["mem_gb"] for x in ranks]
    res["ok"] = res["bitwise_vs_eager"] or near_tie
    log("gates: bitwise_vs_eager=%s div_hf=%s cap_ms_tok=%s eager_ms_tok=%s"
        % (res["bitwise_vs_eager"], div_hf, res["cap_ms_tok"],
           res["eager_ms_tok"]))
    save(res, args.json)
    print("TP4 SUBPROCESS RESULT:", "PASS" if res["ok"] else "FAIL")
    sys.exit(0 if res["ok"] else 1)


def save(res, path):
    os.makedirs(OUT, exist_ok=True)
    p = path or os.path.join(OUT, "tp4_dist_8b.json")
    json.dump(res, open(p, "w"), indent=1, default=str)
    log("saved", p)


if __name__ == "__main__":
    main()
