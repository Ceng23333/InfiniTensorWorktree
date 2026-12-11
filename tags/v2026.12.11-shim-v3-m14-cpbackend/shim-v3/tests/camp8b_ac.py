"""CAMPAIGN 8B arms A+C — native torch+HF vs infinitorch shim (PROFILED LEG:
captured pre_attn/tail decode, post-L4b/L4c tree). Single process; A freed
before C's capture. Usage: camp8b_ac.py <out.json>
"""
import json
import os
import statistics
import sys
import time

import torch as real_torch
from transformers import AutoModelForCausalLM, AutoConfig, AutoTokenizer

MODEL_DIR = os.environ.get("MODEL_DIR", "/private/zenghua/Qwen3-8B")
LAYERS = int(os.environ.get("SMOKE_LAYERS", "36"))
NEW = int(os.environ.get("CAMP_NEW", "32"))
IDX = 0
PROMPT = "The capital of France is"
OUT = sys.argv[1] if len(sys.argv) > 1 else "artifacts/camp8b_ac.json"

results = {"model": MODEL_DIR, "layers": LAYERS, "new_tokens": NEW, "prompt": PROMPT, "arms": {}}

tok = AutoTokenizer.from_pretrained(MODEL_DIR)
pids = tok(PROMPT, return_tensors="pt").input_ids.cuda(IDX)
T = int(pids.shape[1])

# ---------------- Arm A: native torch+HF ----------------
cfg = AutoConfig.from_pretrained(MODEL_DIR)
cfg.num_hidden_layers = LAYERS
cfg._attn_implementation = "eager"
hf = AutoModelForCausalLM.from_pretrained(MODEL_DIR, config=cfg,
                                          torch_dtype=real_torch.bfloat16).cuda(IDX).eval()
ids = pids
past = None
with real_torch.no_grad():
    out = hf(input_ids=ids, use_cache=True)
    past = out.past_key_values
    nxt = int(out.logits[:, -1, :].argmax(-1))
    ms = []
    toks_a = [nxt]
    for _ in range(NEW - 1):
        t = time.perf_counter()
        out = hf(input_ids=real_torch.tensor([[nxt]]).cuda(IDX), past_key_values=past, use_cache=True)
        real_torch.cuda.synchronize(IDX)
        ms.append((time.perf_counter() - t) * 1e3)
        nxt = int(out.logits[:, -1, :].argmax(-1))
        past = out.past_key_values
        toks_a.append(nxt)
del hf, past, out
real_torch.cuda.empty_cache()
results["arms"]["A_native_torch_hf"] = {
    "ms_tok_decode": round(statistics.mean(ms[-NEW // 2:]), 1),
    "tokens_after_prefill": toks_a[1:],
    "text": tok.decode(toks_a[1:]),
}
print(f"[camp8b] A done: {results['arms']['A_native_torch_hf']['ms_tok_decode']} ms/tok", flush=True)

# ---------------- Arm C: shim, PROFILED captured decode ----------------
import infinitorch as it
from infinitorch import from_torch
import infinitorch.nn.modules as _modules
import infinitorch.hf.models.qwen3 as shim
from infinitorch.services.foreign_stream import foreign_stream_attach

_modules.set_param_dtype(real_torch.bfloat16)
cfgd = json.load(open(os.path.join(MODEL_DIR, "config.json")))
scfg = shim.Qwen3Config(hidden_size=cfgd["hidden_size"], intermediate_size=cfgd["intermediate_size"],
                        num_hidden_layers=LAYERS, num_attention_heads=cfgd["num_attention_heads"],
                        num_key_value_heads=cfgd["num_key_value_heads"], head_dim=cfgd["head_dim"],
                        vocab_size=cfgd["vocab_size"], max_position_embeddings=cfgd["max_position_embeddings"],
                        rms_norm_eps=cfgd["rms_norm_eps"], rope_theta=cfgd["rope_theta"],
                        tie_word_embeddings=False, attn_implementation="eager")
model = shim.Qwen3ForCausalLM(scfg)
paths = {}
for path, mod in model.named_modules():
    if path:
        paths[path] = mod
from safetensors import safe_open
idxp = os.path.join(MODEL_DIR, "model.safetensors.index.json")
shards = sorted(set(json.load(open(idxp))["weight_map"].values()))
for shard in shards:
    with safe_open(os.path.join(MODEL_DIR, shard), framework="pt", device="cpu") as f:
        for key in f.keys():
            path, _, leaf = key.rpartition(".")
            mod = paths.get(path)
            if mod is None or leaf not in mod._parameters:
                continue
            tgt = mod._parameters[leaf]
            if getattr(mod, "_w_is_wT", False) and leaf == "weight":
                tgt.copy_(f.get_tensor(key).t())
            else:
                tgt.copy_(f.get_tensor(key))
foreign_stream_attach()

cache = it.memory.StaticKVCache(LAYERS, scfg.num_key_value_heads, scfg.head_dim,
                                T + NEW + 8, it.dtype.bfloat16, f"mars:{IDX}")
with open(os.devnull, "w") as devnull:
    so = sys.stdout
    sys.stdout = devnull
    out = model.forward(input_ids=from_torch(pids), past_key_values=cache, use_cache=True)
    sys.stdout = so
nxt = int(out.logits.to_torch()[:, -1, :].argmax(-1))
decoder = shim.CapturedStaticDecoder(model, cache, device_index=IDX)
decoder.capture()
toks_c = []
ms_c = []
for _ in range(NEW):
    t = time.perf_counter()
    lg = decoder.step(int(nxt))
    real_torch.cuda.synchronize(IDX)
    ms_c.append((time.perf_counter() - t) * 1e3)
    nxt = int(lg.to_torch().reshape(1, -1).argmax(-1))
    toks_c.append(nxt)
results["arms"]["C_shim_profiled_captured"] = {
    "ms_tok_decode": round(statistics.mean(ms_c[-NEW // 2:]), 1),
    "tokens_after_prefill": toks_c[:-1],
    "text": tok.decode(toks_c[:-1]),
}
print(f"[camp8b] C done: {results['arms']['C_shim_profiled_captured']['ms_tok_decode']} ms/tok", flush=True)

ta = results["arms"]["A_native_torch_hf"]["tokens_after_prefill"]
tc = results["arms"]["C_shim_profiled_captured"]["tokens_after_prefill"]
n = min(len(ta), len(tc))
results["parity_A_vs_C"] = {
    "matching_prefix": next((i for i in range(n) if ta[i] != tc[i]), n),
    "match_count": sum(1 for i in range(n) if ta[i] == tc[i]),
    "of": n,
}
os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
json.dump(results, open(OUT, "w"), indent=1, default=str)
print(json.dumps(results["parity_A_vs_C"], indent=1))
print(json.dumps({k: v["ms_tok_decode"] for k, v in results["arms"].items()}, indent=1))
