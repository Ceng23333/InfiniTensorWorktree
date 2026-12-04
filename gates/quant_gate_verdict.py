#!/usr/bin/env python3
"""Compare two vLLM reference collections (BF16 vs int8) and two gate summaries -> quant-gate verdict.
Usage: quant_gate_verdict.py <ref_bf16.json> <ref_int8.json> <gate_dir> <label_bf16> <label_int8> <out.json>
Gate (quantization accepted as a Path-2 baseline): QG1 both servers served; QG2 correctness: >= 60 % exact greedy matches on the
10 fixed prompts AND no garbage (rep_ratio <= 0.6 and >= 3 words) in any int8 output; QG3 perf: int8 out-tok/s >= 0.9 x BF16 on the
same Mooncake window with zero request errors."""
import json, sys, difflib
rb, ri, gd, lb, li, out = sys.argv[1:7]
B = json.load(open(rb)); I = json.load(open(ri))
exact, sim, garbage = 0, [], []
for b, i in zip(B, I):
    tb, ti = b.get("text", ""), i.get("text", "")
    if "text" not in i: garbage.append(i); continue
    if tb == ti: exact += 1
    sim.append(difflib.SequenceMatcher(None, tb, ti).ratio())
    if i["rep_ratio"] > 0.6 or len(ti.split()) < 3: garbage.append(i)
def load(l):
    try: return json.load(open(f"{gd}/{l}.summary.json"))
    except Exception: return None
gb, gi = load(lb), load(li)
ratio = (gi["output_tok_per_s"] / gb["output_tok_per_s"]) if gb and gi and gb.get("output_tok_per_s") else None
errs_ok = all((g or {}).get("error_count") in (0, None) for g in (gb, gi)) and gb is not None and gi is not None
qg1 = gb is not None and gi is not None
qg2 = exact >= 6 and not garbage
qg3 = ratio is not None and ratio >= 0.9 and errs_ok
verdict = {"QG1_served": qg1, "QG2_correctness": qg2, "QG3_perf": qg3, "exact_matches": f"{exact}/{len(B)}", "mean_similarity": round(sum(sim)/max(1,len(sim)),3),
           "garbage_outputs": len(garbage), "bf16_out_tok_s": gb and gb.get("output_tok_per_s"), "int8_out_tok_s": gi and gi.get("output_tok_per_s"),
           "int8_over_bf16": ratio, "bf16_errors": gb and gb.get("error_count"), "int8_errors": gi and gi.get("error_count"),
           "GATE": "PASS" if (qg1 and qg2 and qg3) else "FAIL"}
json.dump(verdict, open(out, "w"), indent=1)
print(json.dumps(verdict, indent=1))
for b, i in zip(B, I):
    if b.get("text") != i.get("text"):
        print(f"--- prompt {b['i']}: {b['prompt'][:60]}\n  BF16: {b.get('text','')[:150]!r}\n  INT8: {i.get('text','')[:150]!r}")

