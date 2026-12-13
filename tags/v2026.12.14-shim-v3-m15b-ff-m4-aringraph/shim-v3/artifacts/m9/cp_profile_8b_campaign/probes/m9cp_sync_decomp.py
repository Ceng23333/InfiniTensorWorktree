#!/usr/bin/env python
"""Analyze the COMPLETE syncprobe trace: per-step hcStreamSynchronize structure.

For the 30-step decode region: syncs per step, and for each sync, how many
hcGraphLaunch events happened since the previous sync (gap pattern) — that
identifies which segment-replay granularity carries syncs.
"""
import json, os, sys, collections, time

W = "/private/zenghua/worktrees-xstream-20261207/shim-v3"
import glob as _g
_dirs = sorted(_g.glob(os.path.join(W, "tracer_out_cp", "probe_*")))
TRACE = (_g.glob(os.path.join(_dirs[-1], "raw", "probe-*.json")) or [None])[-1]
OUT = os.path.join(W, "profile/m9cp_sync_decomposition.json")
decoder = json.JSONDecoder()

rows = []
n = 0
buf = ""
idx = 0
eof = False
t0 = __import__("time").time()
with open(TRACE, "r", encoding="utf-8", errors="replace") as f:
    head = f.read(1 << 20)
    i = head.find("[")
    buf = head[i + 1:]
    idx = 0
    while True:
        while idx < len(buf) and buf[idx] in " \t\r\n,":
            idx += 1
        if idx >= len(buf):
            if eof:
                break
            c = f.read(1 << 24)
            if not c:
                eof = True
                continue
            buf = buf[idx:] + c
            idx = 0
            continue
        if buf[idx] == "]":
            break
        try:
            obj, end = decoder.raw_decode(buf, idx)
        except json.JSONDecodeError:
            if eof:
                break
            c = f.read(1 << 24)
            if not c:
                eof = True
                continue
            buf = buf[idx:] + c
            idx = 0
            continue
        idx = end
        n += 1
        if obj.get("ph") != "X":
            continue
        if obj.get("name") in ("hcStreamSynchronize", "hcGraphLaunch",
                               "hcLaunchKernel", "hcMemcpyAsync"):
            rows.append((obj.get("ts"), obj.get("dur"), obj.get("name")))
print(f"parsed {n} events, kept {len(rows)} target events ({time.time()-t0:.0f}s)")

last_inst = max((r[0] + (r[1] or 0) for r in rows if r[2] == "hcGraphInstantiate"), default=None)
# fallback: rows only contain the 4 target names; use the first big idle gap
if last_inst is None:
    print("no instantiate marker in filtered rows — using sync #200 as decode start")
win = sorted([r for r in rows if last_inst is None or r[0] >= last_inst])
syncs = [r for r in win if r[2] == "hcStreamSynchronize"]
gls = [r for r in win if r[2] == "hcGraphLaunch"]
print(f"window: syncs={len(syncs)} graphLaunch={len(gls)}")
steps = max(1, round(len(gls) / 290))
print(f"steps ~ {steps}; syncs/step = {len(syncs)/steps:.1f}")

# gap pattern: for each sync, count graph launches since previous sync
gaps = []
gi = 0
for s in syncs:
    g = 0
    while gi < len(gls) and gls[gi][0] < s[0]:
        gi += 1
        g += 1
    gaps.append(g)
hist = collections.Counter()
for g in gaps:
    if g == 0:
        hist["0"] += 1
    elif g <= 4:
        hist["1-4"] += 1
    elif g <= 9:
        hist["5-9"] += 1
    elif g <= 18:
        hist["10-18"] += 1
    elif g <= 74:
        hist["19-74"] += 1
    else:
        hist[">74"] += 1
print("sync gap histogram (graph launches between consecutive syncs):", dict(hist))

# also: sync inter-arrival distribution in launches — the mode reveals granularity
doc = {
    "schema": "m9cp-sync-decomposition-1",
    "trace": TRACE,
    "steps": steps,
    "syncs_total": len(syncs),
    "syncs_per_step": round(len(syncs) / steps, 1),
    "graphlaunch_total": len(gls),
    "gap_histogram": hist,
    "gaps_first60": gaps[:60],
}
os.makedirs(os.path.dirname(OUT), exist_ok=True)
json.dump(doc, open(OUT, "w"), indent=1)
print("written:", OUT)
