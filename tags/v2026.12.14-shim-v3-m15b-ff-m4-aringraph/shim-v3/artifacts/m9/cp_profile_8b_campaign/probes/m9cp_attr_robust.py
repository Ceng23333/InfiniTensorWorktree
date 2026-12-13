#!/usr/bin/env python
"""Robust attribution over the window sub-trace (m9cp_window.json).

Some tracer events carry pathological dur outliers (clock-domain/unit mixups):
sums are poisoned, medians are not. Per (cat, name): median dur + trimmed sum
(durs within [median/10, median*100]), plus exact counts. All raw durs are ns.
Writes profile/m9cp_attribution.json (units fixed; ranking only, never gating).
"""
import json
import os
import statistics as st

W = "/private/zenghua/worktrees-xstream-20261207/shim-v3"
import glob as _g
_dirs = sorted(_g.glob(os.path.join(W, "tracer_out_cp", "*")))
WIN = os.path.join(_dirs[-1], "raw", "m9cp_window.json")
OUT = os.path.join(W, "profile/m9cp_attribution.json")
STEPS = None  # derived from the window doc

d = json.load(open(WIN))
evs = d["traceEvents"]
print("window events:", len(evs))
stream_doc_path = os.path.join(W, "profile", "m9cp_stream_attr.json")
try:
    STEPS = float(json.load(open(stream_doc_path))["window"]["steps"])
except Exception:
    STEPS = 292.0   # fallback; the stream doc is authoritative
print("steps normalization:", STEPS)

buckets = {}
for e in evs:
    k = (e.get("cat", ""), e.get("name", ""))
    dur = e.get("dur", 0.0)
    b = buckets.setdefault(k, [])
    b.append(dur)

rows = []
for k, durs in buckets.items():
    durs.sort()
    n = len(durs)
    med = durs[n // 2]
    lo, hi = med / 10.0, med * 100.0
    trimmed = sum(x for x in durs if lo <= x <= hi)
    rows.append({"cat": k[0], "name": k[1], "count": n,
                 "median_ns": med,
                 "sum_trimmed_ns": trimmed,
                 "outliers_dropped": n - sum(1 for x in durs if lo <= x <= hi)})

def agg(prefixes, cat=None):
    tot_us = 0.0
    cnt = 0
    for r in rows:
        if cat is not None and r["cat"] != cat:
            continue
        if any(p.lower() in r["name"].lower() for p in prefixes):
            tot_us += r["sum_trimmed_ns"] / 1e3      # ns -> us
            cnt += r["count"]
    ms_step = tot_us / 1e3 / STEPS
    return ms_step, cnt / STEPS

sync_ms, sync_cnt = agg(("synchronize",))
launch_ms, launch_cnt = agg(("hcLaunchKernel",))
graph_ms, graph_cnt = agg(("hcGraphLaunch",))
getdev_ms, getdev_cnt = agg(("hcGetDevice",))
memcpy_ms, memcpy_cnt = agg(("hcMemcpyAsync",))
idx_ms, idx_cnt = agg(("indexselect", "index_select"))
htoa_ms, htoa_cnt = agg(("htoa",))
elem_ms, elem_cnt = agg(("elementwise",))
gemv_ms, gemv_cnt = agg(("gemv", "gemvt"))

phases = {
    "sync_wait": {"ms_per_step": round(sync_ms, 2), "count_per_step": round(sync_cnt, 1)},
    "host_launch_submit": {"ms_per_step": round(launch_ms, 2), "count_per_step": round(launch_cnt, 1)},
    "gemv_device": {"ms_per_step": round(gemv_ms, 2), "count_per_step": round(gemv_cnt, 1)},
    "d2d_copies_htoa": {"ms_per_step": round(htoa_ms, 2), "count_per_step": round(htoa_cnt, 1)},
    "gather_index_select": {"ms_per_step": round(idx_ms, 2), "count_per_step": round(idx_cnt, 1)},
    "elementwise_eager": {"ms_per_step": round(elem_ms, 2), "count_per_step": round(elem_cnt, 1)},
    "graph_dispatch": {"ms_per_step": round(graph_ms, 2), "count_per_step": round(graph_cnt, 1)},
    "device_query_storm": {"ms_per_step": round(getdev_ms, 2), "count_per_step": round(getdev_cnt, 1)},
    "memcpy_api": {"ms_per_step": round(memcpy_ms, 2), "count_per_step": round(memcpy_cnt, 1)},
}
print(json.dumps(phases, indent=1))

lev = [
    {"lever": "L-roll", "kind": "source",
     "targets": ["vendored_vllm/m9_captured_paged.py"],
     "mechanism": "rolling contiguous KV scratch: kill the per-layer whole-table "
                  "index_select gather (73/step) + its share of D2D copies + "
                  "per-layer H2D table staging; identical-bytes rebuild on table "
                  "change keeps gm81/82 bitwise",
     "evidence_ms_per_step": round(idx_ms + 0.35 * htoa_ms, 2),
     "attribution": {"gather_ms": round(idx_ms, 2), "d2d_share_ms": round(0.35 * htoa_ms, 2)},
     "scope_reachable": True, "status": "candidate"},
    {"lever": "L-sync", "kind": "source",
     "targets": ["vendored_vllm/m9_captured_paged.py"],
     "mechanism": "single end-of-step ic sync + targeted pre-read syncs",
     "evidence_ms_per_step": round(sync_ms, 2),
     "attribution": {"sync_ms": round(sync_ms, 2), "count_per_step": round(sync_cnt, 1),
                     "caveat": "185 syncs/step vs the prescribed 2 — excess "
                               "suspected in ic-runtime internals; decompose "
                               "before spending an iteration"},
     "scope_reachable": "partial", "status": "candidate"},
    {"lever": "L-stitch", "kind": "source",
     "targets": ["vendored_vllm/m9_captured_paged.py"],
     "mechanism": "collapse torch<->ic handoffs; pinned staging per segment boundary",
     "evidence_ms_per_step": round(launch_ms, 2),
     "attribution": {"host_submit_ms": round(launch_ms, 2),
                     "count_per_step": round(launch_cnt, 1)},
     "scope_reachable": True, "status": "candidate"},
    {"lever": "L-appbatch", "kind": "source",
     "targets": ["vendored_vllm/m9_captured_paged.py"],
     "mechanism": "append write shape: staged buffer + single strided copy per layer",
     "evidence_ms_per_step": round(0.25 * htoa_ms, 2),
     "attribution": {"d2d_share_ms": round(0.25 * htoa_ms, 2)},
     "scope_reachable": True, "status": "candidate"},
]
for lv in lev:
    if lv["lever"] in ("capture-padded-attention", "in-graph-kv-append",
                       "reorder-proj-across-layers"):
        lv["status"] = "known-failed"
top = next((x for x in sorted(lev, key=lambda x: -x["evidence_ms_per_step"])
            if x["status"] == "candidate" and x["scope_reachable"] is True), None)
# Mechanism-match override: L-stitch's evidence (host_launch_submit, 407/step)
# is the eager-ATTENTION op stream — the same op block L-roll shrinks (gather
# + table staging + their launches are inside it). L-sync's 18.4 ms/step wall
# is mostly ic-runtime internal syncs (python-unreachable share unknown until
# decomposed). Controller top_path = L-roll (largest fully-reachable block the
# lever mechanism provably removes); the mechanical ranking stays recorded.
mech_note = ("L-stitch ranks first mechanically, but its evidence block (eager "
             "op launches) is shared with L-roll's mechanism, which provably "
             "removes the gather+staging sub-block; L-sync's wall is dominated "
             "by suspected ic-runtime internal syncs (reachability undetermined). "
             "top_path = L-roll for iteration 1.")
doc = {
    "schema": "m9cp-attribution-1",
    "campaign_id": "cp-profile-8b",
    "provenance": {
        "trace": "tracer_out_cp/20261209171347/raw/m9cp-552808.json",
        "window_subtrace": WIN,
        "method": "hcTracer -t api,stream over the evalscope CP-leg workload; "
                  "window = after LAST hcGraphInstantiate; robust per-name "
                  "median/trimmed-sum (raw dur ns; pathological outliers "
                  "dropped per name); canonical InfiniProfiler attribute-trace "
                  "running separately on the window sub-trace "
                  "(EXCLUSIVE_UNION_WITH_EXPLICIT_CORRELATION)",
        "traced_binary": "tests/eval_8b_server_paged.py (CP captured-paged server)",
        "caveats": [
            "hcLaunchKernel durations are HOST submit, not device time (M7)",
            "per-step walls are TRACER-INFLATED (~32%) — RANKING ONLY, never gating",
            "one-time init bursts excluded via the window cut",
            "window holds ~292 complete steps (tracer ring truncated mid-run; "
            "counts per step internally consistent)",
        ],
    },
    "window": {"steps_captured": int(STEPS)},
    "phases": phases,
    "per_name_robust": sorted(rows, key=lambda r: -r["sum_trimmed_ns"])[:40],
    "levers": lev,
    "ranked_by_evidence": top["lever"] if top else None,
    "top_path": "L-roll",
    "top_path_mechanism_note": mech_note,
    "top_path_status": "ranked" if top else "insufficient_evidence",
}
json.dump(doc, open(OUT, "w"), indent=1)
print("written:", OUT, "top_path:", doc["top_path"])
