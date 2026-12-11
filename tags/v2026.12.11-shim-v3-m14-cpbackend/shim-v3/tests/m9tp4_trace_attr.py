#!/usr/bin/env python
"""cp-tp4 hcTracer attribution (DIAGNOSTIC ONLY — ranking evidence, never a gate).

Streaming parser (traces are >1 GB; never loads the file whole) over a
hcTracer -t api,stream trace of tests/m9tp4_runner.py.

  API events (cat "") carry the OS tid -> mapped to a rank through
  runner.json cap_tid / eager_tid; only events inside the phase's epoch-ns
  window [cap_t0_ns, cap_t1_ns] are counted (weight load / capture /
  one-time init excluded).
  Stream events (cat "1") are device-side kernel records; they carry no
  device id, so they are aggregated over all 4 devices (per step).

Per rank per step (ms):  HOST submit (hcLaunchKernel/hcGraphLaunch/memcpy),
SYNC (hcStreamSynchronize/...), COLLECTIVE (hccl*), OTHER API, and
PYTHON/GIL = traced step wall - all API time of that thread.

usage: m9tp4_trace_attr.py <trace.json> <runner.json> <out.json> [--summary]
"""
import json
import os
import statistics as st
import sys

HOST = ("hcLaunchKernel", "hcGraphLaunch", "hcMemcpyAsync", "hcMemcpy",
        "hcModuleLaunchKernel", "hcMemsetAsync")
SYNC = ("hcStreamSynchronize", "hcDeviceSynchronize", "hcEventSynchronize",
        "hcStreamWaitEvent")


def cls(name):
    n = name.lower()
    if "hccl" in n or "allreduce" in n or "allgather" in n or "infiniccl" in n:
        return "collective"
    if "synchronize" in n or "waitevent" in n:
        return "sync"
    if any(k in name for k in HOST):
        return "host_submit"
    return "other_api"


def kcls(name):
    n = name.lower()
    if "gemv" in n or "gemm" in n:
        return "gemv"
    if "hccl" in n or "allreduce" in n or "allgather" in n:
        return "collective"
    if "elementwise" in n or "unrolled" in n or "vectorized" in n:
        return "elementwise"
    if "reduce" in n:
        return "reduce"
    if "softmax" in n:
        return "softmax"
    if "cat" in n.split("_")[0:2] or "catarray" in n or "copy" in n:
        return "copy_cat"
    return "other"


def iter_events(path):
    dec = json.JSONDecoder()
    with open(path, encoding="utf-8", errors="replace") as fh:
        head = fh.read(1 << 20)
        i = head.find("[")
        buf = head[i + 1:] if i >= 0 else head
        idx = 0
        eof = False
        while True:
            n = len(buf)
            while idx < n and buf[idx] in " \t\r\n,":
                idx += 1
            if idx >= n:
                chunk = fh.read(1 << 24)
                if not chunk:
                    break
                buf = chunk
                idx = 0
                continue
            if buf[idx] == "]":
                break
            try:
                obj, end = dec.raw_decode(buf, idx)
            except ValueError:
                chunk = fh.read(1 << 24)
                if not chunk:
                    # truncated tail: stop
                    break
                buf = buf[idx:] + chunk
                idx = 0
                continue
            idx = end
            yield obj


def main():
    trace, rj, out = sys.argv[1], sys.argv[2], sys.argv[3]
    summary = "--summary" in sys.argv
    r = json.load(open(rj))
    phases = {}
    for ph in ("eager", "cap"):
        tids = r.get(ph + "_tid")
        t0, t1 = r.get(ph + "_t0_ns"), r.get(ph + "_t1_ns")
        if tids and t0 and t1:
            phases[ph] = {"tid2rank": {int(t): i for i, t in enumerate(tids)},
                          "t0": t0, "t1": t1,
                          "steps": len((r.get(ph + "_step_ms") or [[]])[0])}
    api = {ph: [dict() for _ in range(4)] for ph in phases}   # per-rank name->durs
    kern = {}            # name -> durs (all devices, union of windows)
    dev = {}             # stream-event pid (device handle) -> [count, sum_ns]
    cat_tid = {}
    n_all = 0
    t_lo = min(p["t0"] for p in phases.values())
    t_hi = max(p["t1"] for p in phases.values())
    for e in iter_events(trace):
        n_all += 1
        cat = e.get("cat", "")
        if e.get("ph") == "M":
            continue
        ts = e.get("ts", 0.0)
        if summary:
            k = (cat, e.get("pid"), e.get("tid"))
            c = cat_tid.setdefault(k, [0, None])
            c[0] += 1
            c[1] = e.get("name")
        if ts < t_lo or ts > t_hi:
            continue
        name = e.get("name", "")
        dur = float(e.get("dur", 0.0))
        if cat in ("", None):
            for ph, p in phases.items():
                rk = p["tid2rank"].get(int(e.get("tid", -1)))
                if rk is not None and p["t0"] <= ts <= p["t1"]:
                    api[ph][rk].setdefault(name, []).append(dur)
                    break
        else:
            kern.setdefault(name, []).append(dur)
            if ts >= phases.get("cap", {"t0": t_hi + 1})["t0"]:
                dv = dev.setdefault(str(e.get("pid")), [0, 0.0])
                dv[0] += 1
                dv[1] += dur
    res = {"schema": "cp-tp4-trace-attribution-1", "trace": trace,
           "runner_json": rj, "events_total": n_all,
           "captured_md5": r["src"]["md5"]["vendored_vllm/m9_tp4_captured.py"],
           "phases": {}}
    for ph, p in phases.items():
        nst = max(p["steps"], 1)
        rows = {}
        for rk in range(4):
            agg = {}
            for name, durs in api[ph][rk].items():
                c = cls(name)
                a = agg.setdefault(c, {"ms": 0.0, "count": 0})
                a["ms"] += sum(durs) / 1e6
                a["count"] += len(durs)
                top = agg.setdefault("_top", {})
                t = top.setdefault(name, [0, 0.0, []])
                t[0] += len(durs)
                t[1] += sum(durs) / 1e6
                if len(t[2]) < 4000:
                    t[2].extend(durs[:4000 - len(t[2])])
            wall = r[ph + "_step_ms"][rk]
            wall_ms = sum(wall) / max(len(wall), 1)
            api_ms = sum(v["ms"] for k, v in agg.items() if not k.startswith("_"))
            rows["rank%d" % rk] = {
                "traced_step_wall_ms": round(wall_ms, 3),
                "api_ms_per_step": round(api_ms / nst, 3),
                "python_gil_ms_per_step": round(wall_ms - api_ms / nst, 3),
                "by_class": {k: {"ms_per_step": round(v["ms"] / nst, 3),
                                 "count_per_step": round(v["count"] / nst, 1)}
                             for k, v in agg.items() if not k.startswith("_")},
                "top_api": sorted(
                    ({"name": n, "count_per_step": round(t[0] / nst, 1),
                      "ms_per_step": round(t[1] / nst, 3),
                      "median_us": round(st.median(t[2]) / 1e3, 1) if t[2] else None}
                     for n, t in agg.get("_top", {}).items()),
                    key=lambda x: -x["ms_per_step"])[:14]}
        res["phases"][ph] = {"window_s": round((p["t1"] - p["t0"]) / 1e9, 3),
                             "steps": p["steps"], "ranks": rows}
    nst = max(phases.get("cap", {}).get("steps", 1), 1)
    kagg = {}
    for name, durs in kern.items():
        a = kagg.setdefault(kcls(name), {"ms": 0.0, "count": 0})
        a["ms"] += sum(durs) / 1e6
        a["count"] += len(durs)
    res["device_kernels_all4_per_cap_step"] = {
        k: {"ms_per_step": round(v["ms"] / nst, 3),
            "count_per_step": round(v["count"] / nst, 1)}
        for k, v in sorted(kagg.items(), key=lambda kv: -kv[1]["ms"])}
    res["device_kernels_note"] = ("stream events carry no device id: sums are "
                                  "over all 4 cards; eager-phase kernels are "
                                  "included when their ts falls in the union window")
    if summary:
        res["summary_cat_pid_tid"] = [
            {"cat": k[0], "pid": k[1], "tid": k[2], "count": v[0],
             "name_example": v[1]}
            for k, v in sorted(cat_tid.items(), key=lambda kv: -kv[1][0])[:40]]
        for row in res["summary_cat_pid_tid"][:40]:
            print(row)
    json.dump(res, open(out, "w"), indent=1)
    for ph in res["phases"]:
        print("== phase", ph, "steps", res["phases"][ph]["steps"])
        for rk, row in res["phases"][ph]["ranks"].items():
            print(" ", rk, "traced_wall=%.1f api=%.1f python_gil=%.1f" % (
                row["traced_step_wall_ms"], row["api_ms_per_step"],
                row["python_gil_ms_per_step"]),
                {k: (v["ms_per_step"], v["count_per_step"])
                 for k, v in row["by_class"].items()})
    print("device kernels (all 4 cards) per cap step:",
          res["device_kernels_all4_per_cap_step"])
    print("written", out)


if __name__ == "__main__":
    main()
