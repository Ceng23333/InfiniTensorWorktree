#!/usr/bin/env python
"""Stream-extract + aggregate the CP hcTracer trace (fixed index-advancing
raw_decode scanner — no per-event buffer slicing).

Outputs:
  - tracer_out_cp/20261209171347/raw/m9cp_window.json  (events after the LAST
    hcGraphInstantiate — small; canonical InfiniProfiler attribute-trace can
    run on THIS in minutes)
  - profile/m9cp_stream_attr.json (per-API / per-kernel window tables)
"""
import json, os, sys, time

W = "/private/zenghua/worktrees-xstream-20261207/shim-v3"
import glob
_dirs = sorted(glob.glob(os.path.join(W, "tracer_out_cp", "*")))
TRACE = os.path.join(_dirs[-1], "raw", "m9cp-*.json") if _dirs else ""
import glob as _g
TRACE = (_g.glob(os.path.join(_dirs[-1], "raw", "m9cp-*.json")) or [None])[-1] if _dirs else ""
WIN_OUT = os.path.join(_dirs[-1], "raw", "m9cp_window.json") if _dirs else ""
OUT = os.path.join(W, "profile/m9cp_stream_attr.json")
SEGMENTS_PER_STEP = 290
CHUNK = 1 << 24  # 16 MB

decoder = json.JSONDecoder()

def main():
    t0 = time.time()
    rows = []          # (start_us, dur_us, cat, tid, name) for X events
    n = 0
    with open(TRACE, "r", encoding="utf-8", errors="replace") as f:
        head = f.read(1 << 20)
        i = head.find("[")
        if i == -1:
            raise SystemExit("no array start in first MB")
        buf = head[i + 1:]
        idx = 0
        eof = False
        while True:
            # skip whitespace and commas
            while idx < len(buf) and buf[idx] in " \t\r\n,":
                idx += 1
            if idx >= len(buf):
                if eof:
                    break
                chunk = f.read(CHUNK)
                if not chunk:
                    eof = True
                    continue
                buf = buf[idx:] + chunk
                idx = 0
                continue
            if buf[idx] == "]":
                break
            try:
                obj, end = decoder.raw_decode(buf, idx)
            except json.JSONDecodeError:
                if eof:
                    break
                chunk = f.read(CHUNK)
                if not chunk:
                    eof = True
                    continue
                buf = buf[idx:] + chunk
                idx = 0
                continue
            idx = end
            n += 1
            if n % 250000 == 0:
                print(f"  parsed {n} ({time.time()-t0:.0f}s)", flush=True)
            if obj.get("ph") != "X":
                continue
            ts = obj.get("ts"); dur = obj.get("dur")
            if ts is None or dur is None:
                continue
            rows.append((float(ts), float(dur), obj.get("cat", ""),
                         obj.get("tid"), obj.get("name", "")))
    print(f"parsed {n} events, kept {len(rows)} X-events ({time.time()-t0:.0f}s)", flush=True)

    last_inst = max((r[0] + r[1] for r in rows if r[4] == "hcGraphInstantiate"),
                    default=None)
    if last_inst is None:
        print("NO hcGraphInstantiate"); sys.exit(1)

    win = [r for r in rows if r[0] >= last_inst]
    win_end = max((r[0] + r[1] for r in win), default=last_inst)
    n_graph_launch = sum(1 for r in win if r[4] == "hcGraphLaunch")
    steps = max(1, round(n_graph_launch / SEGMENTS_PER_STEP))
    print(f"window wall {(win_end-last_inst)/1e6:.1f}s, hcGraphLaunch {n_graph_launch}, steps {steps}", flush=True)

    # dump the window sub-trace for canonical InfiniProfiler attribution
    win_events = [
        {"ph": "X", "ts": r[0], "dur": r[1], "cat": r[2], "tid": r[3], "name": r[4], "pid": 1}
        for r in win]
    with open(WIN_OUT, "w") as f:
        json.dump({"traceEvents": win_events}, f)
    print(f"window sub-trace written: {WIN_OUT} ({len(win_events)} events)", flush=True)

    api, kern, cats = {}, {}, {}
    sync_ms = launch_ms = graph_ms = getdev_ms = memcpy_ms = 0.0
    sync_cnt = launch_cnt = graph_cnt = getdev_cnt = memcpy_cnt = 0
    api_us = 0.0
    tid_set = set()
    for ts, dur, cat, tid, name in win:
        tid_set.add(tid)
        if cat == "api_submit":
            api_us += dur
            a = api.setdefault(name, [0, 0.0]); a[0] += 1; a[1] += dur
            nl = name.lower()
            if "synchronize" in nl: sync_ms += dur/1e3; sync_cnt += 1
            elif name == "hcLaunchKernel": launch_ms += dur/1e3; launch_cnt += 1
            elif name == "hcGraphLaunch": graph_ms += dur/1e3; graph_cnt += 1
            elif name == "hcGetDevice": getdev_ms += dur/1e3; getdev_cnt += 1
            elif "memcpy" in nl: memcpy_ms += dur/1e3; memcpy_cnt += 1
        else:
            cats[cat] = cats.get(cat, 0.0) + dur
            e = kern.setdefault((cat, name), [0, 0.0]); e[0] += 1; e[1] += dur

    ps = lambda ms: round(ms / steps, 4)
    doc = {
        "schema": "m9cp-stream-attr-1",
        "provenance": {"trace": TRACE, "method": "index-advancing raw_decode stream pass",
                       "window_subtrace": WIN_OUT},
        "window": {"start_us": last_inst, "end_us": win_end,
                   "wall_s": round((win_end - last_inst)/1e6, 1),
                   "hcGraphLaunch_count": n_graph_launch, "steps": steps,
                   "tids": sorted(str(t) for t in tid_set)[:8]},
        "cats_device_us": {k: round(v, 1) for k, v in
                           sorted(cats.items(), key=lambda kv: -kv[1])},
        "phase": {
            "api_submit_ms_per_step": ps(api_us/1e3),
            "host_submit_ms_per_step": ps(launch_ms),
            "launch_per_step": round(launch_cnt/steps, 1),
            "sync_wait_ms_per_step": ps(sync_ms),
            "sync_per_step": round(sync_cnt/steps, 1),
            "graph_dispatch_ms_per_step": ps(graph_ms),
            "graphlaunch_per_step": round(graph_cnt/steps, 1),
            "getdev_ms_per_step": ps(getdev_ms),
            "getdev_per_step": round(getdev_cnt/steps, 1),
            "memcpy_ms_per_step": ps(memcpy_ms),
            "memcpy_per_step": round(memcpy_cnt/steps, 1),
        },
        "per_api_top": [
            {"name": n_, "count": c, "wall_ms_total": round(ms, 2), "ms_per_step": ps(ms)}
            for n_, (c, ms) in sorted(api.items(), key=lambda kv: -kv[1][1])[:30]],
        "per_kernel_top": [
            {"cat": c, "name": n_, "count": c_, "wall_ms_total": round(ms, 2), "ms_per_step": ps(ms)}
            for (c, n_), (c_, ms) in sorted(kern.items(), key=lambda kv: -kv[1][1])[:40]],
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(doc, open(OUT, "w"), indent=1)
    print("written:", OUT, flush=True)
    print("phase:", json.dumps(doc["phase"], indent=1), flush=True)

if __name__ == "__main__":
    main()
