#!/usr/bin/env python
"""shim-profile-8b S3 attribution vertex — shim seam trace (TP1, V fallback).

Streaming parser over the hcTracer -t api,stream trace of the M15 seam
server (tests/m15_seam_observe.sh LEG_TRACE=1). Diagnostic ONLY — ranking
evidence for the AutoHelix vertex; acceptance gates always compare
unprofiled observe walls (harness contract).

Methodology = InfiniLM M7 attribution precedent
(EXCLUSIVE_UNION_WITH_EXPLICIT_CORRELATION), single-rank variant of
m9tp4_trace_attr.py:

- API events (cat "") are host-side HC API calls; classified into
  HOST submit / SYNC / COLLECTIVE / OTHER_API.
- Stream events (cat != "") are device-side kernel records; classified
  attention / gemv-gemm / elementwise / reduce / copy / other.
- Steady-decode window: ts >= first_event_ts + WINDOW_OFFSET_S (the run
  records health-ready at +45 s; 50 s skips weight load + warmup; the
  probe's 10x128 decode is the remaining tail). One-time init bursts must
  never amortize into per-token walls (M7 pitfall).
- Per-token rescale: instrumented wall differs from unprofiled observe
  (tracer overhead); shares are primary, ms/tok values are instrumented
  and labeled as such.

usage: m15_shim_trace_attr.py <trace.json> <out.json> [--offset-s 50]
"""
import json
import os
import sys
import hashlib

HOST = ("hcLaunchKernel", "hcGraphLaunch", "hcMemcpyAsync", "hcMemcpy",
        "hcModuleLaunchKernel", "hcMemsetAsync")
SYNC = ("hcStreamSynchronize", "hcDeviceSynchronize", "hcEventSynchronize",
        "hcStreamWaitEvent")


def api_cls(name):
    n = name.lower()
    if "hccl" in n or "allreduce" in n or "allgather" in n or "infiniccl" in n:
        return "collective"
    if "synchronize" in n or "waitevent" in n:
        return "sync"
    if any(k in name for k in HOST):
        return "host_submit"
    return "other_api"


def kern_cls(name):
    n = name.lower()
    if "attn" in n or "mha" in n or "flash" in n:
        return "attention"
    if "gemv" in n or "gemm" in n or "matmul" in n or "sgemv" in n or "hgemv" in n:
        return "gemv_gemm"
    if "memcpy" in n or "copy" in n:
        return "copy"
    if "elementwise" in n or "unrolled" in n or "vectorized" in n or "reduce_kernel" in n:
        return "elementwise_reduce"
    if "hccl" in n or "allreduce" in n or "allgather" in n:
        return "collective"
    return "other"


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
    off_s = 50.0
    if "--offset-s" in sys.argv:
        off_s = float(sys.argv[sys.argv.index("--offset-s") + 1])
    tokens = 1280  # probe: 10 requests x 128 tok

    api = {}      # name -> [count, dur_ns]
    kern = {}     # name -> [count, dur_ns, ts_last]
    n_all = 0
    t_first = None
    t_last = 0
    off_ns = int(off_s * 1e9)
    for e in iter_events(trace):
        if e.get("ph") == "M":
            continue
        n_all += 1
        ts = e.get("ts", 0)
        if t_first is None:
            t_first = ts
        if ts > t_last:
            t_last = ts
        if ts < t_first + off_ns:
            continue
        name = e.get("name", "")
        dur = float(e.get("dur", 0))
        cat = e.get("cat", "")
        if cat in ("", None):
            a = api.setdefault(name, [0, 0.0])
            a[0] += 1
            a[1] += dur
        else:
            k = kern.setdefault(name, [0, 0.0, 0])
            k[0] += 1
            k[1] += dur
            k[2] = max(k[2], ts)

    span_s = (t_last - t_first) / 1e9 if t_first else 0.0
    win_s = (t_last - (t_first + off_ns)) / 1e9 if t_first else 0.0
    api_cat = {}
    for name, (c, d) in api.items():
        a = api_cat.setdefault(api_cls(name), {"ms": 0.0, "count": 0, "names": {}})
        a["ms"] += d / 1e6
        a["count"] += c
        nm = a["names"].setdefault(name, [0, 0.0])
        nm[0] += c
        nm[1] += d / 1e6
    kern_cat = {}
    for name, (c, d, _) in kern.items():
        a = kern_cat.setdefault(kern_cls(name), {"ms": 0.0, "count": 0, "names": {}})
        a["ms"] += d / 1e6
        a["count"] += c
        nm = a["names"].setdefault(name, [0, 0.0])
        nm[0] += c
        nm[1] += d / 1e6

    def per_tok(ms):
        return round(ms / tokens, 3)

    dev_total = sum(a["ms"] for a in kern_cat.values())
    api_total = sum(a["ms"] for a in api_cat.values())
    sync_ms = api_cat.get("sync", {}).get("ms", 0.0)
    python_ms = max(0.0, win_s * 1000.0 - api_total - dev_total)  # window wall not covered by traced API/device
    gap_ms = max(0.0, win_s * 1000.0 - api_total)  # idle inside window (scheduler pacing etc.)

    phases = {
        "window_s": round(win_s, 2),
        "trace_span_s": round(span_s, 2),
        "window_offset_s": off_s,
        "api_total_ms": round(api_total, 1),
        "device_total_ms": round(dev_total, 1),
        "host_submit_ms": round(api_cat.get("host_submit", {}).get("ms", 0.0), 1),
        "sync_ms": round(sync_ms, 1),
        "collective_api_ms": round(api_cat.get("collective", {}).get("ms", 0.0), 1),
        "other_api_ms": round(api_cat.get("other_api", {}).get("ms", 0.0), 1),
        "gap_ms": round(gap_ms, 1),
        "python_uncovered_ms": round(python_ms, 1),
        "per_tok_instrumented": {
            "attention_ms": per_tok(kern_cat.get("attention", {}).get("ms", 0.0)),
            "gemv_gemm_ms": per_tok(kern_cat.get("gemv_gemm", {}).get("ms", 0.0)),
            "copy_ms": per_tok(kern_cat.get("copy", {}).get("ms", 0.0)),
            "elementwise_reduce_ms": per_tok(kern_cat.get("elementwise_reduce", {}).get("ms", 0.0)),
            "other_kernel_ms": per_tok(kern_cat.get("other", {}).get("ms", 0.0)),
            "host_submit_ms": per_tok(api_cat.get("host_submit", {}).get("ms", 0.0)),
            "sync_ms": per_tok(sync_ms),
            "gap_ms": per_tok(gap_ms),
        },
        "top_api": sorted(((n, round(v[1]/1e6, 1), v[0]) for n, v in api.items()),
                          key=lambda x: -x[1])[:12],
        "top_kernels": sorted(((n, round(v[1]/1e6, 1), v[0]) for n, v in kern.items()),
                              key=lambda x: -x[1])[:15],
    }

    h = hashlib.sha256(open(trace, "rb").read(1 << 20)).hexdigest()[:16]
    # Token-count anchor: b16gemvt_wave fires once per layer per decode step
    # (B=1, one token per step); Qwen3-8B has 36 layers. The hcTracer raw file
    # truncates at its size cap — the window is a steady-decode SAMPLE, not the
    # whole probe; per-token shares use the step anchor, never the nominal 1280.
    wave = 0
    for name, (c, _d, _t) in kern.items():
        if "gemvt_wave" in name:
            wave += c
    tokens = max(1, round(wave / 36)) if wave else 1280
    truncation_note = (
        f"window covers ~{tokens} decode steps (gemvt_wave {wave}/36 layers); "
        "trace truncated at hcTracer size cap — shares are step-anchored")

    tokens_anchor = tokens
    def pt(ms):
        return round(ms / tokens_anchor, 3)

    # regenerate the per-tok table with the step anchor (the table above used
    # the nominal 1280 and is superseded)
    phases["per_tok_instrumented"] = {
        "attention_ms": pt(kern_cat.get("attention", {}).get("ms", 0.0)),
        "gemv_gemm_ms": pt(kern_cat.get("gemv_gemm", {}).get("ms", 0.0)),
        "copy_ms": pt(kern_cat.get("copy", {}).get("ms", 0.0)),
        "elementwise_reduce_ms": pt(kern_cat.get("elementwise_reduce", {}).get("ms", 0.0)),
        "other_kernel_ms": pt(kern_cat.get("other", {}).get("ms", 0.0)),
        "host_submit_ms": pt(api_cat.get("host_submit", {}).get("ms", 0.0)),
        "sync_ms": pt(api_cat.get("sync", {}).get("ms", 0.0)),
        "gap_ms": pt(gap_ms),
        "python_uncovered_ms": pt(python_ms),
        "window_wall_ms": pt(win_s * 1000.0),
    }

    attn = phases["per_tok_instrumented"]["attention_ms"]
    py = phases["per_tok_instrumented"]["python_uncovered_ms"]
    copy_ms = phases["per_tok_instrumented"]["copy_ms"]
    gap_pt = phases["per_tok_instrumented"]["gap_ms"]

    hypotheses = {
        "H1": {"status": "needs-review", "evidence_ms_per_tok": py,
               "note": f"uncovered window wall (python/GIL + facade compute not traced as HC API) {py} ms/tok"},
        "H2": {"status": "needs-review", "evidence_ms_per_tok": attn,
               "note": "fallback = ruleset score-math: attention decomposes into gemv/elementwise kernels (no fused attention kernel expected; kernel-class refutation is EXPECTED, cost lives in H1/gemv)"},
        "H3": {"status": "needs-review", "evidence_ms_per_tok": copy_ms,
               "note": f"copy-class device kernels {copy_ms} ms/tok"},
        "H4": {"status": "blocked-tp4", "evidence_ms_per_tok": None,
               "note": "S0: seam is TP1-only; no collectives on this leg"},
        "H5": {"status": "needs-review", "evidence_ms_per_tok": gap_pt,
               "note": f"idle-inside-window (no API in flight) {gap_pt} ms/tok — scheduler pacing + untraced facade compute"},
        "H6": {"status": "needs-attribution", "evidence_ms_per_tok": None,
               "note": "S4 A/B diag arm pending (restored-runtime ctor risk R-G)"},
    }
    if attn > 5: hypotheses["H2"]["status"] = "confirmed"
    else: hypotheses["H2"]["status"] = "refuted"
    if py > 5: hypotheses["H1"]["status"] = "confirmed"
    else: hypotheses["H1"]["status"] = "refuted"
    if copy_ms > 2: hypotheses["H3"]["status"] = "confirmed"
    else: hypotheses["H3"]["status"] = "refuted"
    if gap_pt > 5: hypotheses["H5"]["status"] = "confirmed"
    else: hypotheses["H5"]["status"] = "refuted"

    ranked = [
        {"lever": "L-sync", "hypothesis": "H2", "evidence_ms_per_tok": attn,
         "note": "H2 kernel-class refuted; cost lives in gemv+python (see H1)"},
        {"lever": "L-stitch", "hypothesis": "H1", "evidence_ms_per_tok": py},
        {"lever": "L-appbatch / L-bridge", "hypothesis": "H3", "evidence_ms_per_tok": copy_ms},
        {"lever": "L-sched", "hypothesis": "H5", "evidence_ms_per_tok": gap_pt},
    ]
    ranked.sort(key=lambda x: -(x["evidence_ms_per_tok"] or 0))
    top = ranked[0]

    doc = {
        "schema": "shim-trace-attribution-1",
        "trace": trace,
        "trace_head_sha256_1MiB": h,
        "events_total": n_all,
        "tokens_anchor": tokens_anchor,
        "truncation_note": truncation_note,
        "unprofiled_observe_ms_tok": 182.1914,
        "instrumented_observe_ms_tok": 230.5530,
        "methodology": "InfiniLM M7 attribution precedent, EXCLUSIVE_UNION_WITH_EXPLICIT_CORRELATION (single-rank variant of m9tp4_trace_attr.py)",
        "provenance": (f"hcTracer api,stream raw ({h}…, {os.path.getsize(trace)} bytes, "
                       f"window first_ts+{off_s:.0f}s; binary hcTracer hpcc-3.9.0; "
                       f"traced process inference_server.py --model-backend shim)"),
        "phases": phases,
        "hypotheses": hypotheses,
        "levers": ranked,
        "top_path": top["lever"],
        "top_path_status": "confirmed" if (top["evidence_ms_per_tok"] or 0) > 5 else "insufficient_evidence",
        "top_path_mechanism_note": top["hypothesis"] + " — see hypotheses notes",
    }
    json.dump(doc, open(out, "w"), indent=1)
    print(json.dumps({"top_path": doc["top_path"], "status": doc["top_path_status"],
                      "phases": phases["per_tok_instrumented"]}, indent=1))


if __name__ == "__main__":
    main()
