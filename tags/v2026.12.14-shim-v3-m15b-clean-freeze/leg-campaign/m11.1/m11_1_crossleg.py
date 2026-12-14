# Cross-stack text agreement on identical prompts: BP (InfiniLM, exact vs its eager) vs VL.
# baseline = both eager (yesterday) ; fair = both graph-enabled (today).
import glob, json, os
W = "/private/zenghua/worktrees-xstream-20261207/shim-v3/workdir"
def load(d):
    ts = sorted(glob.glob(os.path.join(W, d, "2*")))
    if not ts: return None
    p = glob.glob(os.path.join(ts[-1], "predictions", "*", "general_qa_default.jsonl"))
    if not p: return None
    return [json.loads(l)["model_output"]["choices"][0]["message"]["content"] for l in open(p[0]) if l.strip()]
def cp(x, y):
    i = 0
    while i < min(len(x), len(y)) and x[i] == y[i]: i += 1
    return i
print("exact-equal count and mean common-prefix (BP vs VL, same 10 prompts per cell)")
for wn in ["fid128", "in2k_128", "in2k_512", "in4k_128", "in4k_512"]:
    sfx = "_rerun" if wn == "fid128" else ""
    row = [wn]
    for label, b, v in [("eager-vs-eager", "matrix_BP_TP4_%s%s" % (wn, sfx), "matrix_VL_TP4_%s%s" % (wn, sfx)),
                        ("graph-vs-graph", "m11_1_BPgraph_TP4_%s" % wn, "m11_1_VLgraph_TP4_%s" % wn)]:
        a, c = load(b), load(v)
        if a is None or c is None:
            row.append("%s: SKIP" % label); continue
        n = min(len(a), len(c))
        eq = sum(1 for i in range(n) if a[i] == c[i])
        mp = sum(cp(a[i], c[i]) / max(len(a[i]), 1) for i in range(n)) / n * 100
        row.append("%s: %d/%d equal, %.1f%% prefix" % (label, eq, n, mp))
    print("%-9s | %s | %s" % tuple(row))
