#!/usr/bin/env python3
"""IG1 helper: compare InfiniLM greedy outputs against the vLLM reference(s).
Usage: ref_compare.py <infinilm.json> <ref.json> [ref2.json ...]
Prints exact-match count, mean similarity (difflib), garbage suspects, and per-prompt diffs. Exit 0 if >= 8/10 exact OR
(similarity >= 0.85 and 0 garbage) -- the second criterion mirrors the quant gate's QG2 reading (near-tie style variants)."""
import difflib, json, sys

def load(p):
    return {r["i"]: r for r in json.load(open(p)) if "text" in r}

out = load(sys.argv[1])
rc = 0
for refp in sys.argv[2:]:
    ref = load(refp)
    exact = 0; sims = []; garbage = 0; rows = []
    for i in sorted(ref):
        a = (out.get(i) or {}).get("text", ""); b = ref[i]["text"]
        ok = a.strip() == b.strip(); exact += ok
        s = difflib.SequenceMatcher(None, a, b).ratio(); sims.append(s)
        toks = a.split(); rep = 1 - len(set(toks)) / max(1, len(toks))
        if rep > 0.6 or len(toks) < 3 or i not in out: garbage += 1
        rows.append((i, ok, s, a, b))
    mean = sum(sims) / max(1, len(sims))
    verdict = "PASS" if (exact >= 8 or (mean >= 0.85 and garbage == 0)) else "FAIL"
    if verdict == "FAIL": rc = 2
    print(f"COMPARE {sys.argv[1].split('/')[-1]} vs {refp.split('/')[-1]}: exact {exact}/{len(ref)} mean_sim {mean:.3f} garbage {garbage} -> {verdict}")
    for i, ok, s, a, b in rows:
        if not ok:
            print(f"  [{i}] sim {s:.3f}\n     ilm: {a[:110]!r}\n     ref: {b[:110]!r}")
sys.exit(rc)
