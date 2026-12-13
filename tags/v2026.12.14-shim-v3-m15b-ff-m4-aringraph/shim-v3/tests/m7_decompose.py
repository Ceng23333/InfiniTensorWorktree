"""M7 stitch decomposition — time every component of one decode step
separately (with per-component sync where meaningful):
  embed, rope-prelude (cos/sin/mask), per-layer {proj_replay, rope_eager,
  append, attn_replay, o_replay, mlp_replay}, tail (norm+lm_head)
Usage: m7_decompose.py <model_dir> <layers> <new_tokens>
"""
import contextlib
import json
import os
import statistics
import sys
import time

import torch as real_torch
import torch as _torch
from transformers import AutoTokenizer

MODEL_DIR = sys.argv[1]
LAYERS = int(sys.argv[2])
NEW = int(sys.argv[3])
OUT = sys.argv[4] if len(sys.argv) > 4 else "artifacts/m7_decompose.json"
IDX = 0
PROMPT = "The capital of France is"

import infinitorch as it
from infinitorch import from_torch
import infinitorch.nn.modules as _modules
import infinitorch.hf.models.qwen3 as shim
from infinitorch.services.foreign_stream import foreign_stream_attach
from infinicore import context as _ctx
from infinicore.lib import _infinicore as _C

_modules.set_param_dtype(real_torch.bfloat16)
cfgd = json.load(open(os.path.join(MODEL_DIR, "config.json")))
cfg = shim.Qwen3Config(hidden_size=cfgd["hidden_size"], intermediate_size=cfgd["intermediate_size"],
                       num_hidden_layers=LAYERS, num_attention_heads=cfgd["num_attention_heads"],
                       num_key_value_heads=cfgd["num_key_value_heads"], head_dim=cfgd["head_dim"],
                       vocab_size=cfgd["vocab_size"], max_position_embeddings=cfgd["max_position_embeddings"],
                       rms_norm_eps=cfgd["rms_norm_eps"], rope_theta=cfgd["rope_theta"],
                       tie_word_embeddings=False, attn_implementation="eager")
model = shim.Qwen3ForCausalLM(cfg)
paths = {}
for path, mod in model.named_modules():
    if path:
        paths[path] = mod
from safetensors import safe_open
idxp = os.path.join(MODEL_DIR, "model.safetensors.index.json")
shards = sorted(set(json.load(open(idxp))["weight_map"].values())) if os.path.exists(idxp) else ["model.safetensors"]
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

tok = AutoTokenizer.from_pretrained(MODEL_DIR)
pids = tok(PROMPT, return_tensors="pt").input_ids.cuda(IDX)
T = int(pids.shape[1])

cache = it.memory.StaticKVCache(LAYERS, cfg.num_key_value_heads, cfg.head_dim,
                                T + NEW + 4, it.dtype.bfloat16, f"mars:{IDX}")
decoder = shim.CapturedStaticDecoder(model, cache, device_index=IDX)
with contextlib.redirect_stdout(open(os.devnull, "w")):
    out = model.forward(input_ids=from_torch(pids), past_key_values=cache, use_cache=True)
nxt = int(out.logits.to_torch()[:, -1, :].argmax(-1))
decoder.capture()

H, KV, HD = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
HID = cfgd["hidden_size"]
w_emb = from_torch(model.model.embed_tokens.weight)._u
C = _C
rh_t = shim.rh_t

acc = {}
def tick(key, t0):
    acc.setdefault(key, []).append((time.perf_counter() - t0) * 1e6)

rows = []
for step_i in range(NEW):
    t = time.perf_counter()
    decoder.tokv.fill_(nxt)
    C.embedding_(decoder.h._u, decoder.tok._u, decoder._get_w(model.model.embed_tokens.weight)._u)
    tick("embed", t)

    t = time.perf_counter()
    tt = cache.seq_length(0)
    decoder.cos_step.copy_(decoder.cos_tab[tt:tt + 1].view(1, 1, 1, HD))
    decoder.sin_step.copy_(decoder.sin_tab[tt:tt + 1].view(1, 1, 1, HD))
    decoder.mask[:, :, :, :tt + 1] = 0
    decoder.mask[:, :, :, tt + 1:] = _torch.finfo(_torch.bfloat16).min
    tick("rope_prelude_mask", t)

    for li in range(LAYERS):
        t = time.perf_counter()
        decoder.coord.replay(f"proj_{li}")
        _ctx.sync_stream()
        tick("proj_replay", t)

        t = time.perf_counter()
        wqn = decoder._get_w(model.model.layers[li].self_attn.q_norm.weight).to_torch()
        wkn = decoder._get_w(model.model.layers[li].self_attn.k_norm.weight).to_torch()
        q4 = decoder._rope_rn(decoder.q2v[li].view(1, H, 1, HD), wqn)
        k4 = decoder._rope_rn(decoder.k2v[li].view(1, KV, 1, HD), wkn)
        decoder.q_rope[li].to_torch().copy_(q4 * decoder.cos + rh_t(q4) * decoder.sin)
        decoder.k_rope[li].to_torch().copy_(k4 * decoder.cos + rh_t(k4) * decoder.sin)
        tick("rope_eager", t)

        t = time.perf_counter()
        cache.update(li, decoder.k_rope[li],
                     from_torch(decoder.v2v[li].view(1, KV, 1, HD).contiguous()))
        tick("kv_append", t)

        t = time.perf_counter()
        decoder.coord.replay(f"attn_{li}")
        _ctx.sync_stream()
        tick("attn_replay", t)

        t = time.perf_counter()
        decoder.coord.replay(f"o_{li}")
        tick("o_replay", t)

        t = time.perf_counter()
        decoder.coord.replay(f"mlp_{li}")
        tick("mlp_replay", t)

    t = time.perf_counter()
    C.rms_norm_(decoder.norm_out._u, decoder.h._u, decoder._get_w(model.model.norm.weight)._u, cfg.rms_norm_eps)
    C.matmul_(decoder.logits._u, decoder.norm_out._u, decoder._get_w(model.lm_head.weight)._u, 1.0)
    _ctx.sync_stream()
    tick("tail_norm_lmhead", t)

    t = time.perf_counter()
    nxt = int(decoder.logits.to_torch().reshape(1, -1).argmax(-1))
    tick("argmax_read", t)
    rows.append(dict(acc))

half = rows[len(rows) // 2:]
agg = {k: round(statistics.mean(r[k] for r in half) / 1e3, 3) for k in half[0]}
total = round(sum(agg.values()), 3)
res = {"model": MODEL_DIR, "layers": LAYERS, "steps": len(half),
       "stage_ms_per_tok": agg, "sum_ms_per_tok": total,
       "verdict": "OK"}
os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
json.dump(res, open(OUT, "w"), indent=1)
print("[m7dec]", json.dumps(res))
