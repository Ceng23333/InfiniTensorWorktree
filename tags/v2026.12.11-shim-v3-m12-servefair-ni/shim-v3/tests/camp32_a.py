"""CAMPAIGN 32B Arm A — native torch+HF, 56L truncation, greedy 16 tokens."""
import json
import os
import statistics
import sys
import time

import torch as real_torch
from transformers import AutoModelForCausalLM, AutoConfig, AutoTokenizer

MODEL_DIR = os.environ.get("MODEL_DIR", "/private/zenghua/Qwen3-32B")
LAYERS = 56
NEW = 16
IDX = 0
PROMPT = "The capital of France is"
OUT = sys.argv[1] if len(sys.argv) > 1 else "artifacts/camp32_a.json"

tok = AutoTokenizer.from_pretrained(MODEL_DIR)
pids = tok(PROMPT, return_tensors="pt").input_ids.cuda(IDX)
T = int(pids.shape[1])
cfg = AutoConfig.from_pretrained(MODEL_DIR)
cfg.num_hidden_layers = LAYERS
cfg._attn_implementation = "eager"
hf = AutoModelForCausalLM.from_pretrained(MODEL_DIR, config=cfg,
                                          torch_dtype=real_torch.bfloat16).cuda(IDX).eval()
with real_torch.no_grad():
    out = hf(input_ids=pids, use_cache=True)
    pf_argmax = int(out.logits[:, -1, :].argmax(-1))
    past = out.past_key_values
    nxt = int(out.logits[:, -1, :].argmax(-1))
    ms, toks = [], []
    for _ in range(NEW - 1):
        t = time.perf_counter()
        out = hf(input_ids=real_torch.tensor([[nxt]]).cuda(IDX), past_key_values=past, use_cache=True)
        real_torch.cuda.synchronize(IDX)
        ms.append((time.perf_counter() - t) * 1e3)
        nxt = int(out.logits[:, -1, :].argmax(-1))
        past = out.past_key_values
        toks.append(nxt)
res = {
    "arm": "A_native_torch_hf", "ms_tok": round(statistics.mean(ms[-8:]), 1),
    "prefill_argmax": pf_argmax,
    "tokens_after_prefill_first": toks[0], "tokens_after_prefill": toks,
    "text": tok.decode(toks),
}
os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
json.dump(res, open(OUT, "w"), indent=1)
print("[camp32-A]", json.dumps({k: res[k] for k in ("ms_tok", "prefill_argmax")}))
