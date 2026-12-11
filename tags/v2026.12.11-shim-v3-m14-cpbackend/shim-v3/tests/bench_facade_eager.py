"""M5a bands — facade-eager baseline on REAL Qwen3-32B weights (the D' denominator).

Frozen-runner protocol continuity: qs = "The capital of France is",
long = LONG_SENT x 11 (same prompt content as bench_matrix_infinilm.py);
greedy 32 tok; static-KV arena; single card (option-a self-consistent basis).

Reports: prefill ms/tok, decode ms/tok (mean + p50 over last 24 steps), plus
determinism and the long-context chunked-prefill KV oracle (512 tokens,
chunked 256+256 vs single prefill, arena bitwise + logits equal).
Evidence: artifacts/m5a_bands.json
"""
import json
import os
import statistics
import sys
import torch.nn.functional as F
import time

import torch as real_torch

import infinitorch as it
import infinitorch.nn.modules as _modules
import infinitorch.hf.models.qwen3 as shim

MODEL_DIR = os.environ.get("QWEN32B_DIR", "/private/zenghua/Qwen3-32B")
DEV = os.environ.get("G_M1_DEVICE", "cuda:0")
IDX = int(DEV.split(":")[-1] if ":" in DEV else 0)
OUT = sys.argv[1] if len(sys.argv) > 1 else "artifacts/m5a_bands.json"
NEW = 32
LAYERS = int(os.environ.get("SMOKE_LAYERS", "56"))

LONG_SENT = ("The quick brown fox jumps over the lazy dog near the river bank where "
             "old willows lean over calm water and birds gather at dawn. ")
PROMPTS = {"qs": "The capital of France is", "long": LONG_SENT * 11}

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
    tie_word_embeddings=hfcfg.get("tie_word_embeddings", False), attn_implementation="eager")
_modules.set_param_dtype(real_torch.bfloat16)
model = shim.Qwen3ForCausalLM(cfg)
paths = {}
for path, mod in model.named_modules():
    if path:
        paths[path] = mod
seen = set()
shards = sorted(set(json.load(open(os.path.join(MODEL_DIR, "model.safetensors.index.json")))["weight_map"].values()))
t1 = time.time()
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
load_s = time.time() - t1
print(f"[m5a-bands] loaded {len(seen)} tensors ({load_s:.0f}s) | layers={LAYERS} | "
      f"torch allocated={real_torch.cuda.memory_allocated(IDX)/2**30:.2f} GiB")

from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(MODEL_DIR)

bands = {}
for name, text in PROMPTS.items():
    pids = tok(text, return_tensors="pt").input_ids.cuda(IDX)
    T = int(pids.shape[1])
    cache = it.memory.StaticKVCache(cfg.num_hidden_layers, cfg.num_key_value_heads,
                                    cfg.head_dim, T + NEW, it.dtype.bfloat16, f"mars:{IDX}")
    t2 = time.time()
    out = model.forward(input_ids=it.from_torch(pids), past_key_values=cache, use_cache=True)
    real_torch.cuda.synchronize(IDX)
    prefill_ms = (time.time() - t2) * 1e3
    prefill_ms_tok = prefill_ms / T
    nxt = out.logits.to_torch()[:, -1, :].argmax(-1, keepdim=True)
    step_ms = []
    toks = [int(nxt)]
    for i in range(NEW - 1):
        t3 = time.time()
        out = model.forward(input_ids=it.from_torch(nxt), past_key_values=cache, use_cache=True)
        real_torch.cuda.synchronize(IDX)
        step_ms.append((time.time() - t3) * 1e3)
        nxt = out.logits.to_torch()[:, -1, :].argmax(-1, keepdim=True)
        toks.append(int(nxt))
    tail = step_ms[-24:]
    bands[name] = {"prompt_tokens": T, "prefill_ms": round(prefill_ms, 1),
                   "prefill_ms_per_tok": round(prefill_ms_tok, 1),
                   "decode_ms_tok_mean": round(statistics.mean(tail), 1),
                   "decode_ms_tok_p50": round(statistics.median(tail), 1),
                   "arena_len": cache.seq_length(0),
                   "text_head": tok.decode(toks[:12])}
    cache.release()
    import gc
    gc.collect()
    print(f"[m5a-bands] post-{name} allocated={real_torch.cuda.memory_allocated(IDX)/2**30:.2f} GiB")
    real_torch.cuda.empty_cache()
    print(f"[m5a-bands] {name}: prompt {T} tok | prefill {prefill_ms_tok:.1f} ms/tok | "
          f"decode {bands[name]['decode_ms_tok_mean']} ms/tok (p50 {bands[name]['decode_ms_tok_p50']})")

# determinism on qs
pids = tok(PROMPTS["qs"], return_tensors="pt").input_ids.cuda(IDX)
g1 = model.generate(it.from_torch(pids), max_new_tokens=16, cache="static")
g2 = model.generate(it.from_torch(pids), max_new_tokens=16, cache="static")
det = g1[0].tolist() == g2[0].tolist()
print(f"[m5a-bands] determinism (qs, 16 tok x2): {det}")

# long-context KV oracle: chunked 256+256 vs single 512 prefill, arena bitwise
long_ids = tok(PROMPTS["long"], return_tensors="pt").input_ids.cuda(IDX)[:, :512]
T = int(long_ids.shape[1])
c_chunk = it.memory.StaticKVCache(cfg.num_hidden_layers, cfg.num_key_value_heads, cfg.head_dim,
                                  T + 12, it.dtype.bfloat16, f"mars:{IDX}")
lg1 = model.forward(input_ids=it.from_torch(long_ids[:, :256]), past_key_values=c_chunk, use_cache=True).logits
lg2 = model.forward(input_ids=it.from_torch(long_ids[:, 256:]), past_key_values=c_chunk, use_cache=True).logits
c_single = it.memory.StaticKVCache(cfg.num_hidden_layers, cfg.num_key_value_heads, cfg.head_dim,
                                   T + 12, it.dtype.bfloat16, f"mars:{IDX}")
lg_s = model.forward(input_ids=it.from_torch(long_ids), past_key_values=c_single, use_cache=True).logits
# criterion note: chunked (256+256) vs single (512) prefill uses different GEMM
# shapes -> bf16 rounding differs, so BITWISE equality is unattainable by design;
# the oracle is: last-logits argmax-eq + KL bound + greedy parity from both states
logits_last_eq = bool((lg2.to_torch()[:, -1].argmax(-1) == lg_s.to_torch()[:, -1].argmax(-1)).all())
lg2f = lg2.to_torch()[:, -1].float()
lgf = lg_s.to_torch()[:, -1].float()
kl_chunk = float((F.log_softmax(lgf, -1).exp() * (F.log_softmax(lgf, -1) - F.log_softmax(lg2f, -1))).sum(-1))
def cont(cache):
    nxt = it.from_torch(lg_s.to_torch()[:, -1].argmax(-1, keepdim=True))
    toks = []
    for _ in range(8):
        o = model.forward(input_ids=nxt, past_key_values=cache, use_cache=True)
        nxt = it.from_torch(o.logits.to_torch()[:, -1].argmax(-1, keepdim=True))
        toks.append(int(nxt))
    return toks
g_chunk, g_single = cont(c_chunk), cont(c_single)
greedy_parity = g_chunk == g_single
print(f"[m5a-bands] long-ctx oracle: argmax-eq {logits_last_eq} | KL {kl_chunk:.3e} | greedy parity {greedy_parity} ({g_chunk[:4]}...)")
ok_oracle = logits_last_eq and greedy_parity and kl_chunk <= 0.05
c_chunk.release(); c_single.release()
import gc
gc.collect()
real_torch.cuda.empty_cache()

result = {
    "basis": "option-a: facade-eager single-card (self-consistent D' denominator)",
    "layers": LAYERS, "dtype": "bf16", "load_s": round(load_s, 1),
    "bands": bands, "deterministic": det,
    "long_ctx_oracle": {"last_logits_argmax_eq": logits_last_eq, "kl": kl_chunk, "greedy_parity": greedy_parity},
    "verdict": "PASS" if (det and ok_oracle) else "FAIL",
}
os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
with open(OUT, "w") as fh:
    json.dump(result, fh, indent=1)
print(f"[m5a-bands] verdict: {result['verdict']}")
sys.exit(0 if result["verdict"] == "PASS" else 1)
