#!/usr/bin/env python
"""H5 gap splitter (campaign shim-profile-8b, round-2 S5 step 1).

Question: is the 81.19 ms/tok idle-gap (no API in flight) SERVER idle or
CLIENT streaming pacing? Method: hcTracer kernel timestamps give the
server-side step clock directly — b16gemvt_wave fires once per layer per
decode step (B=1), so consecutive gemvt_wave timestamps within a layer
cycle bound one step. We cluster steps by inter-event delta: deltas inside
a request's decode run are intra-request pacing; deltas > BOUNDARY_MULT x
median are request boundaries (TTFT gaps).

Reads:  server step wall = median intra-request delta.
        client-observed wall = 182.19 ms/tok (unprofiled probe).
Split:  client-pacing share ~ 182.19 - server_step_wall (upper bound:
        includes network + probe read loop).

usage: m15_pacing_split.py <trace.json> <out.json>
"""
import json
import statistics as st
import sys


def iter_events(path):
    dec = json.JSONDecoder()
    with open(path, encoding="utf-8", errors="replace") as fh:
        head = fh.read(1 << 20)
        i = head.find("[")
        buf = head[i + 1:] if i >= 0 else head
        idx = 0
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
                    break
                buf = buf[idx:] + chunk
                idx = 0
                continue
            idx = end
            yield obj


def main():
    trace, out = sys.argv[1], sys.argv[2]
    ts = []
    t_first = None
    for e in iter_events(trace):
        if e.get("ph") == "M":
            continue
        name = e.get("name", "")
        cat = e.get("cat", "")
        if cat in ("", None):
            if t_first is None and e.get("ts"):
                t_first = e["ts"]
            continue
        if "gemvt_wave" in name:
            ts.append(e["ts"])
    ts.sort()
    if t_first is not None:
        ts = [t for t in ts if t >= t_first + 50 * int(1e9)]
    if len(ts) < 10:
        json.dump({"error": "too few gemvt_wave events", "n": len(ts)}, open(out, "w"))
        sys.exit(1)
    deltas = [b - a for a, b in zip(ts, ts[1:])]
    med = st.median(deltas)
    boundary_mult = 3.0
    intra = [d for d in deltas if d < med * boundary_mult]
    bounds = [d for d in deltas if d >= med * boundary_mult]
    # steps per request: layer-cycle grouping — gemvt_wave appears once per
    # layer (36) per step; consecutive same-layer events are one step apart.
    # Robust step clock: sample every 36th event.
    step_ts = ts[0::36]
    sdeltas = [b - a for a, b in zip(step_ts, step_ts[1:])]
    smed = st.median(sdeltas)
    sbounds = [d for d in sdeltas if d >= smed * 3]
    doc = {
        "schema": "shim-pacing-split-1",
        "trace": trace,
        "gemvt_wave_events": len(ts),
        "steps_estimated": len(step_ts),
        "step_wall_median_ms": round(smed / 1e6, 3),
        "step_wall_p90_ms": round(sorted(sdeltas)[int(0.9 * (len(sdeltas) - 1))] / 1e6, 3),
        "step_wall_mean_ms": round(st.mean(sdeltas) / 1e6, 3),
        "request_boundaries_detected": len(sbounds),
        "boundary_deltas_ms": [round(d / 1e6, 1) for d in sbounds[:12]],
        "client_observed_ms_tok": 182.1914,
        "server_share_pct": round(100.0 * (smed / 1e6) / 182.1914, 1),
        "client_pacing_share_ms_tok_upper": round(182.1914 - smed / 1e6, 3),
        "method_note": ("server step clock = gemvt_wave every 36th event (per-layer "
                        "cycle, B=1); boundary = delta >= 3x median step"),
    }
    json.dump(doc, open(out, "w"), indent=1)
    print(json.dumps({k: doc[k] for k in ("steps_estimated", "step_wall_median_ms",
                                          "step_wall_p90_ms", "request_boundaries_detected",
                                          "server_share_pct", "client_pacing_share_ms_tok_upper")}, indent=1))


if __name__ == "__main__":
    main()
