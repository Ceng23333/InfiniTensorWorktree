#!/usr/bin/env python3
"""Campaign matrix from the cell outputs (tj-189): seq32s/seq32 from bench_seq.txt ('SEQ ... tok/s=<x>'), P32 from burst32.json
(tok_s_median), P8 from burst.jsonl (sum tok / sum lat). Usage: campaign_report.py <artifacts_dir>"""
import json, os, re, sys

A = sys.argv[1]
CELLS = [("seq32s", "short/32 greedy seq x32"), ("seq32", "amplified ~600-in/32 seq x32"), ("P8", "8-mixed burst x4"), ("P32", "32 concurrent short/32 x3")]

def seq_tps(d):
    p = os.path.join(d, "bench_seq.txt")
    if not os.path.exists(p): return None
    m = re.search(r"tok/s=([0-9.]+)", open(p).read())
    return float(m.group(1)) if m else None

def p32_tps(d):
    p = os.path.join(d, "burst32.json")
    if not os.path.exists(p): return None
    j = json.load(open(p)); return j.get("tok_s_median")

def p8_tps(d):
    p = os.path.join(d, "burst.jsonl")
    if not os.path.exists(p): return None
    tok = 0; lat = 0.0; n = 0
    for line in open(p):
        try: r = json.loads(line)
        except Exception: continue
        if r.get("kind") == "golden": continue
        tok += r.get("tok") or 0
        ls = r.get("lat") or []
        lat += max(ls) if ls else 0.0; n += 1
    return tok / lat if lat and n else None

GET = {"seq32s": seq_tps, "seq32": seq_tps, "P8": p8_tps, "P32": p32_tps}

rows = []
for cell, desc in CELLS:
    v = GET[cell](os.path.join(A, "vllm-" + cell)); c = GET[cell](os.path.join(A, "infinilm-" + cell))
    ratio = (c / v) if (v and c) else None
    rows.append((cell, desc, v, c, ratio))

readme = open(os.path.join(A, "README.md")).read().splitlines() if os.path.exists(os.path.join(A, "README.md")) else []
print("# Campaign matrix — tj-189\n")
for l in readme[:2]: print(l)
print("\n| cell | load | vLLM TP4 (out tok/s) | InfiniLM TP4 (out tok/s) | ratio |\n|---|---|---|---|---|")
for cell, desc, v, c, ratio in rows:
    fmt = lambda x: f"{x:.1f}" if isinstance(x, (int, float)) else "—"
    print(f"| {cell} | {desc} | {fmt(v)} | {fmt(c)} | {('%.3f' % ratio) if ratio else '—'} |")
