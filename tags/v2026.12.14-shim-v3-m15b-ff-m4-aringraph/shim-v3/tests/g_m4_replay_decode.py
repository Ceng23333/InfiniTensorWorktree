"""G-M4-3 — captured replay decode on REAL Qwen3-32B (56L): correctness + perf.

  eager baseline : static-KV eager decode (M3/M5a-proven path) -> tokens_ref
  captured replay: CapturedStaticDecoder (ic segments + torch attention segment,
                   S^2 stitch) from the SAME prefill state
  gates: tokens bitwise-equal to eager; ic allocation-free across replays;
         replay decode ms/tok vs the eager denominator (target <= 222).
Evidence: artifacts/g_m4_replay_decode.json
"""
import json
import os
import statistics
import sys
import time

import torch as real_torch

MODEL_DIR = os.environ.get("QWEN32B_DIR", "/private/zenghua/Qwen3-32B")
DEV = os.environ.get("G_M1_DEVICE", "cuda:0")
IDX = int(DEV.split(":")[-1] if ":" in DEV else 0)
OUT = sys.argv[1] if len(sys.argv) > 1 else "artifacts/g_m4_replay_decode.json"
LAYERS = int(os.environ.get("SMOKE_LAYERS", "56"))
NEW = int(os.environ.get("G_M4_NEW", "16"))

t0 = time.time()
from transformers import AutoTokenizer
import infinitorch as it
from infinitorch import from_torch
import infinitorch.nn.modules as _modules
import infinitorch.hf.models.qwen3 as shim
from infinitorch.services.foreign_stream import foreign_stream_attach

_modules.set_param_dtype(real_torch.bfloat16)
cfgd = json.load(open(f"{MODEL_DIR}/config.json"))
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
if os.path.exists(f"{MODEL_DIR}/model.safetensors.index.json"):
    shards = sorted(set(json.load(open(f"{MODEL_DIR}/model.safetensors.index.json"))["weight_map"].values()))
else:
    shards = ["model.safetensors"]
for shard in shards:
    with safe_open(f"{MODEL_DIR}/{shard}", framework="pt", device="cpu") as f:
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
pids = tok("The capital of France is", return_tensors="pt").input_ids.cuda(IDX)
T = int(pids.shape[1])
print(f"[g-m4-3] loaded 56L ({time.time()-t0:.0f}s) | prompt {T} tok | new {NEW}")

# ---- eager baseline (static-KV, M3-proven path) ----
def eager_static_steps(prompt_ids, n):
    cache = it.memory.StaticKVCache(cfg.num_hidden_layers, cfg.num_key_value_heads, cfg.head_dim,
                                    T + n + 4, it.dtype.bfloat16, f"mars:{IDX}")
    out = model.forward(input_ids=it.from_torch(prompt_ids), past_key_values=cache, use_cache=True)
    nxt = out.logits.to_torch()[:, -1, :].argmax(-1, keepdim=True)
    toks, ms = [int(nxt)], []
    for _ in range(n - 1):
        t = time.perf_counter()
        out = model.forward(input_ids=it.from_torch(nxt), past_key_values=cache, use_cache=True)
        real_torch.cuda.synchronize(IDX)
        ms.append((time.perf_counter() - t) * 1e3)
        nxt = out.logits.to_torch()[:, -1, :].argmax(-1, keepdim=True)
        toks.append(int(nxt))
    return toks, cache, ms

t1 = time.time()
toks_ref, cache_ref, eager_ms = eager_static_steps(pids, NEW)
eager_s = time.time() - t1
eager_ms_tok = statistics.mean(eager_ms[-12:])
print(f"[g-m4-3] eager static: {toks_ref} | {eager_ms_tok:.1f} ms/tok ({eager_s:.1f}s)")
cache_ref.release()

# ---- captured replay decode ----
from infinicore import context as ctx
cache = it.memory.StaticKVCache(cfg.num_hidden_layers, cfg.num_key_value_heads, cfg.head_dim,
                                T + NEW + 4, it.dtype.bfloat16, f"mars:{IDX}")
decoder = shim.CapturedStaticDecoder(model, cache, device_index=IDX)
out = model.forward(input_ids=it.from_torch(pids), past_key_values=cache, use_cache=True)
nxt = out.logits.to_torch()[:, -1, :].argmax(-1, keepdim=True)
toks_cap_first = int(nxt)
t2 = time.time()
decoder.capture()
capture_s = time.time() - t2
print(f"[g-m4-3] capture: {capture_s:.1f}s | states READY={sum(1 for s in decoder.states().values() if s == 'READY')}/{len(decoder.states())}")

# replay 1: first step from the prefill state -> must match eager first step
lg = decoder.step(int(nxt))
real_torch.cuda.synchronize(IDX)
tok_replay1 = int(lg.to_torch().reshape(1, -1).argmax(-1))
toks_ref_first = toks_ref[1] if NEW > 1 else None
h_norm = float(decoder.h.to_torch().float().norm())
lg_max = float(lg.to_torch().float().abs().max())
lg_nan = int(real_torch.isnan(lg.to_torch().float()).sum())
print(f"[g-m4-3] replay step1 token {tok_replay1} (eager: {toks_ref_first}) | "
      f"h_norm={h_norm:.3e} logits_max={lg_max:.3e} logits_nan={lg_nan}")
print(f"[g-m4-3] attn_out0 norm={float(decoder.attn_out[0].to_torch().float().norm()):.3e} "
      f"h norm mid={float(decoder.h.to_torch().float().norm()):.3e}")

ic0 = dict(ctx.memory_stats())
t3 = time.time()
toks_cap = [tok_replay1]
ms_cap = []
for _ in range(NEW - 2):
    t4 = time.perf_counter()
    lg = decoder.step(int(lg.to_torch().reshape(1, -1).argmax(-1)))
    real_torch.cuda.synchronize(IDX)
    ms_cap.append((time.perf_counter() - t4) * 1e3)
    toks_cap.append(int(lg.to_torch().reshape(1, -1).argmax(-1)))
ic1 = dict(ctx.memory_stats())
cap_ms_tok = statistics.mean(ms_cap[-10:])
print(f"[g-m4-3] captured replay: {toks_cap} | {cap_ms_tok:.1f} ms/tok")
alloc_free = ic1["alloc_count"] == ic0["alloc_count"]

# gates
ref_tail = toks_ref[1:]                     # eager tokens after prefill
cap_tail = [toks_cap_first] + toks_cap      # captured tokens after prefill
parity = cap_tail[1: len(ref_tail) + 1] == ref_tail
target = float(os.environ.get("G_M4_TARGET", "222"))
perf_ok = cap_ms_tok <= target
verdict = "PASS" if (parity and alloc_free and perf_ok) else "FAIL"
result = {
    "gate": "G-M4-3", "verdict": verdict,
    "eager_ms_tok": round(eager_ms_tok, 1), "replay_ms_tok": round(cap_ms_tok, 1),
    "speedup_vs_eager": round(eager_ms_tok / cap_ms_tok, 2), "target_ms_tok": target,
    "replay_parity_with_eager": parity,
    "tokens_eager": ref_tail, "tokens_captured": cap_tail,
    "alloc_free_replay": alloc_free,
    "ic_alloc_delta": ic1["alloc_count"] - ic0["alloc_count"],
    "capture_s": round(capture_s, 2),
    "segments": len(decoder.states()),
    "duration_s": round(time.time() - t0, 1),
}
os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
with open(OUT, "w") as fh:
    json.dump(result, fh, indent=1)
print(f"[g-m4-3] verdict: {verdict} | replay {cap_ms_tok:.1f} vs eager {eager_ms_tok:.1f} ms/tok "
      f"({result['speedup_vs_eager']}x) | parity={parity} alloc_free={alloc_free}")
# FIX 5 (F-3 boundary guard): evidence is on disk — leave via guarded_exit so
# the vendor exit-path storm/hang never runs. Exit code preserved.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from infinitorch.teardown_guard import guarded_exit
guarded_exit(0 if verdict == "PASS" else 1)
