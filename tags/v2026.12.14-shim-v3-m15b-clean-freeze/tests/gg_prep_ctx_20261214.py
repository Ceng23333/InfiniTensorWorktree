"""GG-M3 W-L0: build gsm8k200-ctx512 / gsm8k200-ctx1k prompt sets.

Same discipline as the existing gsm8k200-ctx2k/-ctx4k sets: the ORIGINAL
question text is preserved VERBATIM at the tail; synthetic 'Ref table'
blocks are prepended to land near the target TOKEN length (Qwen3 tokenizer,
tolerance +/-16 tokens); answers unchanged; deterministic (seeded).
"""
import json
import os
import random

from transformers import AutoTokenizer

TOKDIR = "/private/zenghua/Qwen3-8B"
BASE = "/private/zenghua/evaldata/gsm8k200/default_test.jsonl"
TOL = 16

tok = AutoTokenizer.from_pretrained(TOKDIR)


def ref_block(i, rng):
    price = round(rng.uniform(1.0, 20.0), 2)
    vol = rng.randint(1, 12)
    rebate = rng.choice([2, 4, 5, 6, 8, 10, 12, 14, 15])
    freight = round(rng.uniform(1.0, 9.75), 2)
    return (f"Ref table {i}: item {i} unit price {price} dollars, "
            f"volume {vol} crates, rebate {rebate} percent, freight "
            f"{freight} dollars per crate.")


def build(target_tokens, out_path):
    rng = random.Random(20261214)
    rows = [json.loads(l) for l in open(BASE)]
    out_rows = []
    for idx, r in enumerate(rows):
        blocks = [ref_block(idx * 1000 + j, rng) for j in range(600)]
        q = r["question"]
        lo, hi = 1, len(blocks) - 1
        best = None
        while lo <= hi:
            mid = (lo + hi) // 2
            cand = " ".join(blocks[:mid]) + " " + q
            n = len(tok(cand)["input_ids"])
            best = cand
            if n < target_tokens - TOL:
                lo = mid + 1
            elif n > target_tokens + TOL:
                hi = mid - 1
            else:
                break
        out_rows.append({"question": best, "answer": r["answer"]})
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        for r in out_rows:
            f.write(json.dumps(r) + "\n")
    lens = [len(tok(r["question"])["input_ids"]) for r in out_rows]
    print(out_path, "rows:", len(out_rows), "token len min/med/max:",
          min(lens), sorted(lens)[len(lens) // 2], max(lens))


build(512, "/private/zenghua/evaldata/gsm8k200-ctx512/default_test.jsonl")
build(1024, "/private/zenghua/evaldata/gsm8k200-ctx1k/default_test.jsonl")
