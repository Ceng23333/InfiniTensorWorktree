import glob
import json
import re

files = sorted(glob.glob("/private/zenghua/worktrees-xstream-20261207/shim-v3/"
                        "workdir/evalscope_legCP/*/predictions/"
                        "qwen3-8b-legCP-paged/*.jsonl"))
n, correct = 0, 0
rows = []
for f in files:
    for line in open(f):
        rec = json.loads(line)
        q = rec.get("inputs", {}).get("query", "") if isinstance(rec.get("inputs"), dict) else ""
        gold = rec.get("expected_answer") or rec.get("gold") or ""
        out = rec["model_output"]["choices"][0]["message"]["content"] if \
            isinstance(rec.get("model_output"), dict) else str(rec.get("model_output"))
        nums = re.findall(r"-?\d+(?:\.\d+)?", out.replace(",", ""))
        pred = nums[-1] if nums else None
        ok = pred is not None and str(pred) == str(gold)
        # also scan: does the gold appear as a number anywhere in output?
        gold_in_out = bool(gold) and gold.replace(",", "") in out.replace(",", "")
        n += 1
        correct += ok
        rows.append({"q_tail": q[-60:], "gold": gold, "pred": pred, "ok": ok,
                     "gold_in_output": gold_in_out, "out_head": out[:80]})
res = {"n": n, "numeric_correct": correct, "accuracy": correct / n if n else None,
       "rows": rows}
out = "/private/zenghua/worktrees-xstream-20261207/shim-v3/artifacts/m9/es_paged_numeric_accuracy.json"
json.dump(res, open(out, "w"), indent=1)
for r in rows:
    print(r["gold"], r["pred"], r["ok"], r["gold_in_output"], "|", r["out_head"][:60])
print("numeric accuracy:", correct, "/", n)
