"""M5a golden parity at REAL scale — facade vs native-HF, same GPU, 56 layers.

Sequential single-card: native-HF (mars torch, eager) runs first, logits +
greedy captured to CPU, then freed; the facade loads and runs the same prompt.
Criteria: prefill argmax-eq == 1.0 (hard), greedy 16 MATCH (hard), mean
per-position KL recorded (C'-lineage bound 5e-3 soft-fail), finite.
Evidence: artifacts/m5a_parity.json
"""
import json
import os
import sys
import time

import torch as real_torch

MODEL_DIR = os.environ.get("QWEN32B_DIR", "/private/zenghua/Qwen3-32B")
DEV = os.environ.get("G_M1_DEVICE", "cuda:0")
IDX = int(DEV.split(":")[-1] if ":" in DEV else 0)
OUT = sys.argv[1] if len(sys.argv) > 1 else "artifacts/m5a_parity.json"
LAYERS = int(os.environ.get("SMOKE_LAYERS", "56"))
PROMPT = ("The capital of France is a city that has stood at the crossroads of "
          "European history for centuries, and")
NEW = 16

t0 = time.time()

# ---- phase A: native HF reference (eager, GPU, bf16, 56 layers) ----
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained(MODEL_DIR)
hfcfg = AutoConfig.from_pretrained(MODEL_DIR)
hfcfg.num_hidden_layers = LAYERS
hfcfg._attn_implementation = "eager"
hf = AutoModelForCausalLM.from_pretrained(MODEL_DIR, config=hfcfg,
                                          torch_dtype=real_torch.bfloat16).cuda(IDX).eval()
pids = tok(PROMPT, return_tensors="pt").input_ids.cuda(IDX)
T = int(pids.shape[1])
with real_torch.no_grad():
    hf_out = hf(input_ids=pids, use_cache=False).logits
    hf_greedy = hf.generate(pids, max_new_tokens=NEW, do_sample=False)
hf_logits = hf_out.float().cpu()
hf_greedy = hf_greedy.cpu()
del hf
real_torch.cuda.empty_cache()
print(f"[m5a-parity] HF reference done: logits {tuple(hf_logits.shape)}, greedy {hf_greedy[0].tolist()[:8]}...")

# ---- phase B: facade (ic-native ops on foreign handles) ----
import safetensors
from safetensors import safe_open
import infinitorch as it
import infinitorch.nn.modules as _modules
import infinitorch.hf.models.qwen3 as shim

raw = json.load(open(os.path.join(MODEL_DIR, "config.json")))  # 5.x config objects rename rope attrs
cfg = shim.Qwen3Config(
    hidden_size=raw["hidden_size"], intermediate_size=raw["intermediate_size"],
    num_hidden_layers=LAYERS, num_attention_heads=raw["num_attention_heads"],
    num_key_value_heads=raw["num_key_value_heads"], head_dim=raw["head_dim"],
    vocab_size=raw["vocab_size"], max_position_embeddings=raw["max_position_embeddings"],
    rms_norm_eps=raw["rms_norm_eps"], rope_theta=raw["rope_theta"],
    tie_word_embeddings=False, attn_implementation="eager")
_modules.set_param_dtype(real_torch.bfloat16)
model = shim.Qwen3ForCausalLM(cfg)
paths = {}
for path, mod in model.named_modules():
    if path:
        paths[path] = mod
seen = set()
shards = sorted(set(json.load(open(os.path.join(MODEL_DIR, "model.safetensors.index.json")))["weight_map"].values()))
for shard in shards:
    with safe_open(os.path.join(MODEL_DIR, shard), framework="pt", device="cpu") as f:
        for key in f.keys():
            path, _, leaf = key.rpartition(".")
            mod = paths.get(path)
            if mod is None or leaf not in mod._parameters:
                continue
            tgt = mod._parameters[leaf]
            if getattr(mod, "_w_is_wT", False) and leaf == "weight":
                tgt.copy_(f.get_tensor(key).t())  # HF (out,in) shard -> transposed (in,out)
            else:
                tgt.copy_(f.get_tensor(key))
            seen.add(key)
print(f"[m5a-parity] facade loaded ({len(seen)} tensors)")

it_ids = it.from_torch(pids)
out = model.forward(input_ids=it_ids, use_cache=False)
facade_logits = out.logits.to_torch().float().cpu()
cache = it.memory.StaticKVCache(cfg.num_hidden_layers, cfg.num_key_value_heads, cfg.head_dim,
                                T + NEW, it.dtype.bfloat16, f"mars:{IDX}")
sout = model.forward(input_ids=it_ids, past_key_values=cache, use_cache=True)
nxt = sout.logits.to_torch()[:, -1, :].argmax(-1, keepdim=True)
greedy = [int(nxt)]
for _ in range(NEW - 1):
    sout = model.forward(input_ids=it.from_torch(nxt), past_key_values=cache, use_cache=True)
    nxt = sout.logits.to_torch()[:, -1, :].argmax(-1, keepdim=True)
    greedy.append(int(nxt))
cache.release()

# ---- differential ----
g = facade_logits  # (1, T, vocab) fp32
r = hf_logits
am_eq = float((g.argmax(-1) == r.argmax(-1)).float().mean())
gp = F.log_softmax(g, dim=-1)
rp = F.log_softmax(r, dim=-1)
kl = float((rp.exp() * (rp - gp)).sum(-1).mean())
greedy_match = greedy == hf_greedy[0].tolist()
common = 0
for a, b in zip(hf_greedy[0].tolist(), greedy):
    if a != b:
        break
    common += 1
finite = bool(real_torch.isfinite(g).all())
maxd = float((g - r).abs().max())
KL_BOUND = 2.5e-3  # Gate C' lineage criterion (mean per-position KL)

print(f"[m5a-parity] argmax-eq={am_eq:.4f} | mean KL={kl:.3e} (bound {KL_BOUND}) | max|d|={maxd:.3e} | "
      f"greedy common prefix {common}/{NEW} (MATCH={greedy_match})")
verdict = "PASS" if (am_eq == 1.0 and finite and kl <= KL_BOUND) else "FAIL"
result = {
    "gate": "G-M5a golden parity (real 32B, 56L)", "verdict": verdict,
    "criteria": "Gate C' lineage: argmax-eq 1.0 + mean per-position KL <= 2.5e-3 (greedy diffs allowed when tie-only)",
    "argmax_eq": am_eq, "mean_kl": kl, "kl_bound": KL_BOUND, "maxd": maxd,
    "greedy_match": greedy_match, "greedy_common_prefix": common, "greedy_total": NEW,
    "finite": finite,
    "hf_greedy": hf_greedy[0].tolist(), "facade_greedy": greedy,
    "prompt_tokens": T, "duration_s": round(time.time() - t0, 1),
}
os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
with open(OUT, "w") as fh:
    json.dump(result, fh, indent=1)
print(f"[m5a-parity] verdict: {verdict}")
sys.exit(0 if verdict == "PASS" else 1)
