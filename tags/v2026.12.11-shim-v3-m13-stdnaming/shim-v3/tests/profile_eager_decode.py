"""M5a profile — per-stage eager decode cost (the M4 coordinator design input).

Times each stage of one decode step (synced per stage; profile ratios, not
absolute latencies), grouped into: ic GEMMs, ic norms, ic embed, bridge-torch,
residual. Also ic census per step. Evidence: artifacts/m5a_profile.json
"""
import json
import os
import sys
import time

import torch as real_torch

import infinitorch as it
import infinitorch.nn.modules as _modules
import infinitorch.hf.models.qwen3 as shim
from infinitorch import from_torch
from infinitorch.tensor import empty, add as ic_add

MODEL_DIR = os.environ.get("QWEN32B_DIR", "/private/zenghua/Qwen3-32B")
DEV = os.environ.get("G_M1_DEVICE", "cuda:0")
IDX = int(DEV.split(":")[-1] if ":" in DEV else 0)
OUT = sys.argv[1] if len(sys.argv) > 1 else "artifacts/m5a_profile.json"
LAYERS = int(os.environ.get("SMOKE_LAYERS", "56"))
N_STEPS = int(os.environ.get("PROFILE_STEPS", "8"))

def sync():
    real_torch.cuda.synchronize(IDX)

t0 = time.time()
from safetensors import safe_open
with open(os.path.join(MODEL_DIR, "config.json")) as fh:
    hfcfg = json.load(fh)
cfg = shim.Qwen3Config(
    hidden_size=hfcfg["hidden_size"], intermediate_size=hfcfg["intermediate_size"],
    num_hidden_layers=LAYERS, num_attention_heads=hfcfg["num_attention_heads"],
    num_key_value_heads=hfcfg["num_key_value_heads"], head_dim=hfcfg["head_dim"],
    vocab_size=hfcfg["vocab_size"], max_position_embeddings=hfcfg["max_position_embeddings"],
    rms_norm_eps=hfcfg["rms_norm_eps"], rope_theta=hfcfg["rope_theta"],
    tie_word_embeddings=False, attn_implementation="eager")
H, KV = cfg.num_attention_heads, cfg.num_key_value_heads
_modules.set_param_dtype(real_torch.bfloat16)
model = shim.Qwen3ForCausalLM(cfg)
paths = {}
for path, mod in model.named_modules():
    if path:
        paths[path] = mod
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
print(f"[m5a-prof] loaded ({time.time()-t0:.0f}s)")

from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(MODEL_DIR)
pids = tok("The capital of France is", return_tensors="pt").input_ids.cuda(IDX)

cache = it.memory.StaticKVCache(cfg.num_hidden_layers, cfg.num_key_value_heads, cfg.head_dim,
                                64, it.dtype.bfloat16, f"mars:{IDX}")
model.forward(input_ids=it.from_torch(pids), past_key_values=cache, use_cache=True)  # warm prefill
sync()

STAGE = {}
def stage(name, fn):
    sync(); t = time.perf_counter()
    r = fn()
    sync()
    STAGE[name] = STAGE.get(name, 0.0) + (time.perf_counter() - t) * 1e3
    return r

acc = {}
for step in range(N_STEPS):
    nxt = from_torch(real_torch.randint(0, cfg.vocab_size, (1, 1), device=DEV))
    hidden = stage("embed", lambda: model.model.embed_tokens(nxt))
    pos = real_torch.arange(cache.seq_length(0), device=DEV).view(1, -1)[..., -1:]
    cos, sin = stage("rotary", lambda: model.model.rotary_emb(hidden, pos))
    mask = None  # single decode token: causal over full kv -> no additive mask needed (HF builds one; measure without)
    layer_ms = 0.0
    for li, layer in enumerate(model.model.layers):
        res = hidden
        h = stage(f"ln", lambda: layer.input_layernorm(hidden))
        attnm = layer.self_attn
        shape = (1, 1, -1, cfg.head_dim)
        q = stage("qkv_proj", lambda: (attnm.q_proj(h).view(shape), attnm.k_proj(h).view(shape), attnm.v_proj(h).view(shape)))
        qq, kk, vv = q
        q = stage("qk_norm", lambda: (attnm.q_norm(qq), attnm.k_norm(kk)))
        qq, kk = q
        qq = stage("transpose", lambda: qq.transpose(1, 2))
        kk = stage("transpose", lambda: kk.transpose(1, 2))
        vv = stage("transpose", lambda: vv.transpose(1, 2))
        qk = stage("rope", lambda: shim._apply_rotary_pos_emb(qq, kk, cos, sin))
        k_full, v_full = stage("kv_append", lambda: cache.update(li, qk[1], vv))
        def eager(qq_, kk_, vv_):
            import torch.nn.functional as F
            dt = qq_.to_torch().dtype
            def rep(x, n):
                if n == 1: return x
                ht = x.to_torch(); b, h, s, d = ht.shape
                return it.from_torch(ht[:, :, None, :, :].expand(b, h, n, s, d).reshape(b, h * n, s, d))
            kr, vr = rep(kk_, H // KV), rep(vv_, H // KV)
            w = it.from_torch(real_torch.matmul(qq_.to_torch(), kr.to_torch().transpose(2, 3)) * attnm.scaling)
            p = it.from_torch(F.softmax(w.to_torch(), dim=-1, dtype=real_torch.float32).to(dt))
            return it.from_torch(real_torch.matmul(p.to_torch(), vr.to_torch()).transpose(1, 2).contiguous())
        ao = stage("attn_bridge", lambda: eager(qk[0], k_full, v_full))
        o = stage("o_proj", lambda: attnm.o_proj(ao.reshape(1, 1, -1)))
        hidden = stage("residual", lambda: it.from_torch(res.to_torch() + o.to_torch()))
        res = hidden
        h2 = stage("ln", lambda: layer.post_attention_layernorm(hidden))
        gate = stage("gate_up_proj", lambda: (layer.mlp.gate_proj(h2), layer.mlp.up_proj(h2)))
        act = stage("silu_mul", lambda: it.from_torch(real_torch.nn.functional.silu(gate[0].to_torch()) * gate[1].to_torch()))
        mlp = stage("down_proj", lambda: layer.mlp.down_proj(act))
        hidden = stage("residual", lambda: it.from_torch(res.to_torch() + mlp.to_torch()))
    h = stage("final_norm", lambda: model.model.norm(hidden))
    logits = stage("lm_head", lambda: model.lm_head(h))
    nxt = stage("argmax", lambda: it.from_torch(logits.to_torch()[:, -1, :].argmax(-1, keepdim=True)))
sync()

from infinicore import context as _ctx
ic = dict(_ctx.memory_stats())
groups = {"ic_gemm": ["qkv_proj", "o_proj", "gate_up_proj", "down_proj", "embed", "lm_head"],
          "ic_norm": ["ln", "qk_norm", "final_norm"], "bridge_torch": ["rope", "silu_mul", "residual", "attn_bridge"],
          "kv_append": ["kv_append"], "other": ["transpose", "argmax", "rotary"]}
table = {k: round(v, 2) for k, v in sorted(STAGE.items(), key=lambda kv: -kv[1])}
group_totals = {g: round(sum(STAGE.get(s, 0) for s in members) / N_STEPS, 2) for g, members in groups.items()}
per_step = {k: round(v / N_STEPS, 2) for k, v in table.items()}
print(f"[m5a-prof] per-step ms by stage (mean of {N_STEPS}): {per_step}")
print(f"[m5a-prof] groups: {group_totals} | ic live={ic['live_bytes']} allocs={ic['alloc_count']}")
result = {
    "profile": "eager decode per-stage (56L bf16, ratios via per-stage sync)",
    "per_step_ms": per_step, "group_ms": group_totals,
    "ic": {"live_bytes": ic["live_bytes"], "alloc_count": ic["alloc_count"]},
    "note": "sync-per-stage inflates absolute numbers; use ratios",
}
os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
with open(OUT, "w") as fh:
    json.dump(result, fh, indent=1)
print(f"[m5a-prof] done -> {OUT}")
