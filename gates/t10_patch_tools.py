#!/usr/bin/env python3
"""Anchored in-place patcher for the gates tools (235B runs):
  campaign.sh : serve tag + artifact dir overridable; MODEL_NAME passed to the P8/P32 clients (vLLM validates the name)
  bench_seq.py, ident8.py : model name from $MODEL_NAME (default = the 30B name; the InfiniLM server ignores the field)
Usage: t10_patch_tools.py <gates_dir>. Every anchor must occur the expected number of times; a file is written only if all
its anchors match (or were already applied)."""
import sys, os
g = sys.argv[1]
M = '${MODEL_NAME:-Qwen3-30B-A3B-Instruct-2507}'
PATCHES = {
    "campaign.sh": [
        ('A=$G/artifacts/campaign-20261203; mkdir -p "$A"\nSLOG=$L/serve-infinilm-tp4.log\n',
         'A=${CAMPAIGN_DIR:-$G/artifacts/campaign-20261203}; mkdir -p "$A"\n'
         'ST=${SERVE_TAG:-tp4}   # serve_infinilm_tp4.sh (default) or serve_infinilm_tp8.sh (235B)\n'
         'SLOG=$L/serve-infinilm-$ST.log\nSPID=$L/serve-infinilm-$ST.pid\n', 1),
        ('$(cat "$L/serve-infinilm-tp4.pid")', '$(cat "$SPID")', 2),
        ("grep -oE -- '--max-batch-size [0-9]+|--max-cache-len [0-9]+|--enable-graph'",
         "grep -oE -- '--max-batch-size [0-9]+|--max-cache-len [0-9]+|--enable-graph|--tp [0-9]+'", 1),
        ('"$PY" "$G/soak_client.py" --url "$url" --cycle $((r+100))',
         f'"$PY" "$G/soak_client.py" --url "$url" --model "{M}" --cycle $((r+100))', 1),
        ('"$PY" "$G/burst_fixed.py" --url "$url" --concurrency 32',
         f'"$PY" "$G/burst_fixed.py" --url "$url" --model "{M}" --concurrency 32', 1),
    ],
    "bench_seq.py": [
        ("import json, sys, time, urllib.request\n", "import json, os, sys, time, urllib.request\n", 1),
        ('    model = "Qwen3-30B-A3B-Instruct-2507"\n',
         '    model = os.environ.get("MODEL_NAME", "Qwen3-30B-A3B-Instruct-2507")  # vLLM validates; InfiniLM ignores\n', 1),
    ],
    "ident8.py": [
        ('model = "Qwen3-30B-A3B-Instruct-2507"\n', 'model = os.environ.get("MODEL_NAME", "Qwen3-30B-A3B-Instruct-2507")\n', 1),
        ("import json, sys, threading, time, urllib.request\n", "import json, os, sys, threading, time, urllib.request\n", 1),
    ],
}
rc = 0
for name, reps in PATCHES.items():
    p = os.path.join(g, name); s = open(p).read(); orig = s; done = 0
    for old, new, want in reps:
        n = s.count(old)
        if n == 0 and new in s:
            done += 1; continue
        if n != want:
            print(f"FAIL {name}: anchor count {n} (want {want}) for {old[:60]!r}"); rc = 1; break
        s = s.replace(old, new)
    else:
        if s != orig:
            open(p, "w").write(s); print(f"patched {name} ({len(reps)} replacements)")
        else:
            print(f"{name}: already applied")
if rc:
    sys.exit(rc)
