import json

d = json.load(open("/private/zenghua/worktrees-xstream-20261207/shim-v3/"
                   "leg-campaign/cp-tp4/probes/D2_postcap.json"))


def p50(v):
    s = sorted(v)
    return s[len(s) // 2] if s else None


print("label:", d.get("label"), "| graphs_live:", d.get("graphs_live"))
print("step p50 per rank:", [round(p50(v), 2) for v in d.get("cap_step_ms", [])])
print("cap_thread_cpu:", json.dumps(d.get("cap_thread_cpu")))
print("timing_ms_per_step:")
for r, p in enumerate(d.get("timing_ms_per_step", [])):
    print(" r%d" % r, json.dumps({k: v for k, v in p.items() if v}))
print("eager_step p50:", [round(p50(v), 2) for v in d.get("eager_step_ms", [])])
print("devtime:", json.dumps(d.get("devtime")))
