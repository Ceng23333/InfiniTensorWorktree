"""CAMPAIGN 32B Arm C — infinitorch shim (HF plan-bind-style construction),
static-KV greedy 16 tokens with timing."""
import json
import os
import statistics
import sys
import time

import torch as real_torch
from transformers import AutoTokenizer

MODEL_DIR = os.environ.get("MODEL_DIR", "/private/zenghua/Qwen3-32B")
LAYERS = 56
NEW = 16
IDX = 0
PROMPT = "The capital of France is"
OUT = sys.argv[1] if len(sys.argv) > 1 else "artifacts/camp32_c.json"

tok = AutoTokenizer.from_pretrained(MODEL_DIR)
pids = tok(PROMPT, return_tensors="pt").input_ids.cuda(IDX)
T = int(pids.shape[1])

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

t = time.perf_counter()
gen = model.generate(from_torch(pids), max_new_tokens=NEW, cache="static")
real_torch.cuda.synchronize(IDX)
dt = time.perf_counter() - t
toks_all = gen[0].tolist()
toks_c = toks_all[T:]
res = {
    "arm": "C_shim_hf_infinicore",
    "ms_tok_total_incl_prefill": round(dt / (T + len(toks_c) - 1) * 1e3, 1),
    "prefill_argmax": toks_all[T - 1],
    "tokens_after_prefill": toks_c[1:],
    "text": tok.decode(toks_c[1:]),
}
os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
json.dump(res, open(OUT, "w"), indent=1)
print("[camp32-C]", json.dumps({k: res[k] for k in ("ms_tok_total_incl_prefill", "prefill_argmax")}))
