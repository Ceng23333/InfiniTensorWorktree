"""Post-hoc numeric accuracy for an evalscope leg (generalization of numeric_check.py).

Usage: numeric_check_leg.py <leg_workdir_basename> <model_name> <out_json>
e.g.: numeric_check_leg.py evalscope_legVL qwen3-8b-legVL-vllm \
        artifacts/m9/es_vllm_numeric_accuracy.json
"""
import glob
import json
import re
import sys

LEG = sys.argv[1]
MODEL = sys.argv[2]
OUT = sys.argv[3]
W = "/private/zenghua/worktrees-xstream-20261207/shim-v3"

files = sorted(glob.glob(f"{W}/workdir/{LEG}/*/predictions/{MODEL}/*.jsonl"))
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
        gold_in_out = bool(gold) and gold.replace(",", "") in out.replace(",", "")
        n += 1
        correct += ok
        rows.append({"q_tail": q[-60:], "gold": gold, "pred": pred, "ok": ok,
                     "gold_in_output": gold_in_out, "out_head": out[:80]})
res = {"leg": LEG, "n": n, "numeric_correct": correct,
       "accuracy": correct / n if n else None, "rows": rows}
json.dump(res, open(f"{W}/{OUT}", "w"), indent=1)
for r in rows:
    print(r["gold"], r["pred"], r["ok"], r["gold_in_output"], "|", r["out_head"][:60])
print(f"NUMERIC {LEG}: {correct}/{n}")
