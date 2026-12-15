#!/usr/bin/env python
"""cp-tp4 phase analysis (DIAGNOSTIC ONLY — never a gate input).

Reads a campaign-runner JSON (tests/m9tp4_runner.py). With M9TP4_TIMING=1 it
prints, per rank, the mean ms/step of every sub-phase of decode_step:

  gA_replay/gB_replay/gC_replay  host cost of graph replay() (enqueue)
  fn_a_eager/fn_b_eager/fn_c_eager  host cost of eager fallback closures
  attn_eager                     host cost of the eager attention (launch submit)
  ar_sync/ag_sync                torch.cuda.synchronize() before a collective
                                 (= drain of this rank's own pending device work)
  ar_call/ag_call                HCCL collective call (host-blocking; includes
                                 waiting for the slowest rank)
  other                          step wall - sum(phases): residual adds, staging
                                 copies, python interpreter + GIL waits

and a per-step table (rank 0) to expose regime shifts.  Ranks run lockstep
through the collectives, so the step wall is set by the SLOWEST rank each step.
"""
import json
import sys


def q(v, p):
    s = sorted(v)
    k = (len(s) - 1) * p
    f = int(k)
    c = min(f + 1, len(s) - 1)
    return s[f] + (s[c] - s[f]) * (k - f)


def main():
    d = json.load(open(sys.argv[1]))
    steps = d.get("cap_step_ms") or []
    print("label=%s timing=%s pin=%s graphs_live=%s" % (
        d.get("label"), d.get("timing"), (d.get("pin") or {}).get("enabled"),
        d.get("graphs_live")))
    if (d.get("pin") or {}).get("enabled"):
        print("pin cpulist (cap):", d["pin"].get("cpulist_cap"))
    for r, v in enumerate(steps):
        if v:
            print("  rank%d step ms: min=%.1f p10=%.1f p50=%.1f p90=%.1f max=%.1f mean=%.1f n=%d"
                  % (r, min(v), q(v, .1), q(v, .5), q(v, .9), max(v),
                     sum(v) / len(v), len(v)))
    dv = d.get("devtime")
    if dv:
        print("  uncontended micro-benchmark (ms per step, main thread, events x10 reps):")
        for x in dv:
            print("    rank%d graphs_live=%s graphs_ms=%.3f eager_closures_ms=%.3f (kv_len=%d)"
                  % (x["rank"], x["graphs_live"], x["graphs_ms"],
                     x["eager_closures_ms"], x["kv_len_probe"]))
    tp = d.get("timing_ms_per_step")
    tc = d.get("cap_thread_cpu")
    if tc and all(tc):
        n = max(len(steps[0]), 1)
        print("  thread CPU accounting over the captured loop (ms per step):")
        print("  %-6s %8s %8s %8s %8s %9s" % ("rank", "wall", "on_cpu", "rq_wait", "utime", "off_cpu"))
        for r, c in enumerate(tc):
            print("  %-6d %8.1f %8.1f %8.1f %8.1f %9.1f" % (
                r, c["wall_ms"] / n, c["on_cpu_ms"] / n, c["rq_wait_ms"] / n,
                c["utime_ms"] / n, c["off_cpu_ms"] / n))
        print("  SUM on_cpu/step = %.1f ms ; SUM off_cpu/step = %.1f ms ; wall/step = %.1f ms"
              % (sum(c["on_cpu_ms"] for c in tc) / n,
                 sum(c["off_cpu_ms"] for c in tc) / n,
                 sum(c["wall_ms"] for c in tc) / n / len(tc)))
    if not tp:
        return
    order = ["gA_replay", "gB_replay", "gC_replay", "fn_a_eager", "fn_b_eager",
             "fn_c_eager", "attn_eager", "ar_sync", "ar_call", "ag_sync",
             "ag_call"]
    print("  mean ms/step per phase (ms):")
    print("  %-6s %8s " % ("rank", "step") + " ".join("%9s" % k[:9] for k in order)
          + " %9s" % "other")
    for r, ph in enumerate(tp):
        wall = sum(steps[r]) / max(len(steps[r]), 1)
        tot = sum(ph.values())
        print("  %-6d %8.2f " % (r, wall)
              + " ".join("%9.2f" % (ph.get(k, 0.0) * 1000) for k in order)
              + " %9.2f" % (wall - tot * 1000))
    cum = d.get("timing_phase_cum")
    if not cum:
        return
    maxs = int(sys.argv[2]) if len(sys.argv) > 2 else 24
    n_all = len(cum[0])
    keys = [k for k in order if any(c.get(k) for c in cum[0])]
    # per-step deltas for rank 0 (+ slowest-rank wall per step)
    print("  per-step (rank 0) : wall | " + " ".join(k.replace("_eager", "").replace("_replay", "") for k in keys) + " | other")
    prev = {k: 0.0 for k in keys}
    for i in range(n_all):
        if i >= maxs and i < n_all - 4:
            if i == maxs:
                print("    ... (%d steps omitted) ..." % (n_all - maxs - 4))
            cur = cum[0][i]
            prev = cur
            continue
        cur = cum[0][i]
        dlt = {k: (cur.get(k, 0.0) - prev[k]) * 1000 for k in keys}
        prev = cur
        wall = steps[0][i]
        wallmax = max(steps[r][i] for r in range(len(steps)) if i < len(steps[r]))
        oth = wall - sum(dlt.values())
        print("    step %3d: %6.1f (max %6.1f) | " % (i, wall, wallmax)
              + " ".join("%6.1f" % dlt[k] for k in keys) + " | %6.1f" % oth)


if __name__ == "__main__":
    main()
