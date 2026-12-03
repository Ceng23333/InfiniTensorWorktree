#!/usr/bin/env python3
"""Extract headline metrics from an aiperf profile_export_aiperf.json into a one-line + JSON summary (campaign gate_metrics.py)."""
import json, os, sys
art, label = sys.argv[1], sys.argv[2]
p = os.path.join(art, "profile_export_aiperf.json")
d = json.load(open(p))
def g(*path):
    cur = d
    for k in path:
        if not isinstance(cur, dict) or k not in cur:
            return None
        cur = cur[k]
    return cur
errors = {k: v for k, v in d.items() if "error" in k.lower()}
s = {
    "label": label,
    "request_count": g("request_count", "avg"),
    "output_tok_per_s": g("output_token_throughput", "avg"),
    "input_tok_per_s": g("input_token_throughput", "avg"),
    "request_per_s": g("request_throughput", "avg"),
    "request_latency_ms_p50": g("request_latency", "p50"),
    "request_latency_ms_p99": g("request_latency", "p99"),
    "request_latency_ms_avg": g("request_latency", "avg"),
    "ttft_ms_p50": g("time_to_first_token", "p50"),
    "ttft_ms_p99": g("time_to_first_token", "p99"),
    "itl_ms_avg": g("inter_token_latency", "avg"),
    "benchmark_duration_s": g("benchmark_duration", "avg"),
    "errors": errors,
}
err_count = None
for k, v in errors.items():
    if "count" in k and isinstance(v, dict) and "avg" in v:
        err_count = v["avg"]
s["error_count"] = err_count
out = os.path.join(os.path.dirname(art.rstrip("/")), label + ".summary.json")
json.dump(s, open(out, "w"), indent=1)
print("%s: reqs=%s out_tok/s=%s in_tok/s=%s lat_p50=%sms p99=%sms ttft_p50=%sms errors=%s" % (
    label, s["request_count"], s["output_tok_per_s"], s["input_tok_per_s"],
    s["request_latency_ms_p50"], s["request_latency_ms_p99"], s["ttft_ms_p50"], s["error_count"]))
