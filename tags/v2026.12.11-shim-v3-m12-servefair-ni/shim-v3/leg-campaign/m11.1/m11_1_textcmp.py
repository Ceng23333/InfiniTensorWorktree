import glob, json, os, re, sys
W = "/private/zenghua/worktrees-xstream-20261207/shim-v3/workdir"
def load(d):
    ts = sorted(glob.glob(os.path.join(W, d, "2*")))
    if not ts: return None
    p = glob.glob(os.path.join(ts[-1], "predictions", "*", "general_qa_default.jsonl"))
    if not p: return None
    out = []
    for l in open(p[0]):
        if not l.strip(): continue
        r = json.loads(l); mo = r["model_output"]
        out.append({"text": mo["choices"][0]["message"]["content"],
                    "finish": mo["choices"][0].get("finish_reason"),
                    "ctok": (mo.get("usage") or {}).get("completion_tokens"),
                    "gold": (r.get("metadata") or {}).get()if False else None})
    return out
def cp(x, y):
    i = 0
    while i < min(len(x), len(y)) and x[i] == y[i]: i += 1
    return i
PAIRS = [("BP","fid128","matrix_BP_TP4_fid128_rerun"),("VL","fid128","matrix_VL_TP4_fid128_rerun"),
         ("BP","in2k_128","matrix_BP_TP4_in2k_128"),("VL","in2k_128","matrix_VL_TP4_in2k_128"),
         ("BP","in2k_512","matrix_BP_TP4_in2k_512"),("VL","in2k_512","matrix_VL_TP4_in2k_512"),
         ("BP","in4k_128","matrix_BP_TP4_in4k_128"),("VL","in4k_128","matrix_VL_TP4_in4k_128"),
         ("BP","in4k_512","matrix_BP_TP4_in4k_512"),("VL","in4k_512","matrix_VL_TP4_in4k_512")]
print(json.dumps({"note":"prefix = common leading chars of generated text, eager vs graph-on, same prompt/order (first 10 rows)" }))
for leg, wn, eager in PAIRS:
    gd = "m11_1_%sgraph_TP4_%s" % (leg, wn)
    a, b = load(eager), load(gd)
    if a is None or b is None:
        print("%s %-9s eager=%s graph=%s SKIP" % (leg, wn, a is not None, b is not None)); continue
    n = min(len(a), len(b))
    pre = [cp(a[i]["text"], b[i]["text"]) for i in range(n)]
    ln = [len(a[i]["text"]) for i in range(n)]
    eq = sum(1 for i in range(n) if a[i]["text"] == b[i]["text"])
    # positional ratio: fraction of the eager text that matches
    ratio = [pre[i] / ln[i] if ln[i] else 1.0 for i in range(n)]
    ct = sorted(set((x["ctok"], y["ctok"]) for x, y in zip(a, b)))
    fin = sorted(set((x["finish"], y["finish"]) for x, y in zip(a, b)))
    print("%s %-9s n=%d exact_equal=%d mean_matching_prefix=%.1f%% min=%.1f%% completion_tokens(eager,graph)=%s finish(eager,graph)=%s" % (
        leg, wn, n, eq, 100*sum(ratio)/n, 100*min(ratio), ct, fin))
    if len(sys.argv) > 1:
        for i in range(n): print("    [%d] %d/%d chars" % (i, pre[i], ln[i]))
