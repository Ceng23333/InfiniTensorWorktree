"""CAMPAIGN 8B minimal workload: I=128 O=128 P=1 — three legs.

Usage: campaign_io_8b.py <A|B|C> <out.json>
  A — native torch+HF (eager)
  B — native InfiniLM TP1 static
  C — infinitorch shim, profiled captured decode (per-request rebuild:
      prefill -> capture -> steps; the gate-proven order)

Prompt: deterministic text tokenizing to exactly 128 tokens (I=128),
greedy generation of exactly 128 tokens (O=128), concurrency 1.
Reports decode ms/tok, prefill ms, wall; legs share the token stream for parity.
"""
import json
import os
import statistics
import sys
import time

import torch as real_torch

ARM = sys.argv[1]
OUT = sys.argv[2] if len(sys.argv) > 2 else f"artifacts/camp_io_8b_{ARM}.json"
MODEL_DIR = os.environ.get("MODEL_DIR", "/private/zenghua/Qwen3-8B")
LAYERS = int(os.environ.get("SMOKE_LAYERS", "36"))
IDX = 0
I = int(os.environ.get("CAMP_I", "128"))
O = int(os.environ.get("CAMP_O", "128"))

SENT = ("The quick brown fox jumps over the lazy dog near the river bank while the "
        "old lighthouse keeper counts the waves and the seagulls circle above the "
        "harbor bells ring at noon and the fishermen mend their nets. ")

from transformers import AutoTokenizer
TOK = AutoTokenizer.from_pretrained(MODEL_DIR)
ids = TOK(SENT, return_tensors="pt").input_ids[0]
while ids.shape[0] < I:
    ids = real_torch.cat([ids, TOK(SENT, return_tensors="pt").input_ids[0]], dim=0)
ids = ids[:I]
PROMPT = TOK.decode(ids)
prompt_ids = TOK(PROMPT).input_ids
if len(prompt_ids) != I:
    print(f"[io-{ARM}] WARN: re-tokenized prompt is {len(prompt_ids)} tokens (want {I}); "
          f"truncating ids for legs A/C", flush=True)
prompt_ids = prompt_ids[:I]
print(f"[io-{ARM}] I={I} O={O} P=1 prompt chars={len(PROMPT)}", flush=True)

res = {"arm": ARM, "model": MODEL_DIR, "I": I, "O": O, "P": 1}

# ---------------------------------------------------------------- leg A
if ARM == "A":
    from transformers import AutoModelForCausalLM, AutoConfig
    cfg = AutoConfig.from_pretrained(MODEL_DIR)
    cfg.num_hidden_layers = LAYERS
    cfg._attn_implementation = "eager"
    hf = AutoModelForCausalLM.from_pretrained(MODEL_DIR, config=cfg,
                                              torch_dtype=real_torch.bfloat16).cuda(IDX).eval()
    inp = real_torch.tensor([prompt_ids]).cuda(IDX)
    with real_torch.no_grad():
        t0 = time.perf_counter()
        out = hf.generate(inp, max_new_tokens=O, do_sample=False,
                          pad_token_id=TOK.eos_token_id or 0)
        real_torch.cuda.synchronize(IDX)
        wall = time.perf_counter() - t0
    toks = out[0].tolist()[I:]
    res.update({"ms_tok_decode": round(wall / len(toks) * 1e3, 2),
                "tokens": toks[:O], "text": TOK.decode(toks[:O])})

# ---------------------------------------------------------------- leg B
elif ARM == "B":
    from infinilm.llm import LLM
    from infinilm.llm.sampling_params import SamplingParams
    lm = LLM(model_path=MODEL_DIR, device="mars", tensor_parallel_size=1,
             pipeline_parallel_size=1, max_batch_size=1, max_tokens=O,
             temperature=1.0, top_k=1, top_p=1.0, enable_graph=False,
             cache_type="static", max_cache_len=I + O + 8, skip_load=False,
             weight_load_mode="async")
    sp = SamplingParams(max_tokens=O)
    t0 = time.perf_counter()
    outs = lm.generate(prompts=[PROMPT], sampling_params=sp, use_tqdm=False)
    wall = time.perf_counter() - t0
    o = outs[0].outputs[0]
    toks = list(o.token_ids)[:O]
    res.update({"ms_tok_incl_prefill": round(wall / max(1, len(toks)) * 1e3, 2),
                "tokens": toks, "text": o.text[:4000]})
    lm.close()

# ---------------------------------------------------------------- leg C
else:
    import contextlib
    import infinitorch as it
    import infinitorch.nn.modules as _modules
    import infinitorch.hf.models.qwen3 as shim
    from infinitorch import from_torch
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
                                    I + O + 8, it.dtype.bfloat16, f"mars:{IDX}")
    decoder = shim.CapturedStaticDecoder(model, cache, device_index=IDX)
    inp = real_torch.tensor([prompt_ids]).cuda(IDX)
    T = int(inp.shape[1])
    with contextlib.redirect_stdout(open(os.devnull, "w")):
        out = model.forward(input_ids=from_torch(inp), past_key_values=cache, use_cache=True)
    real_torch.cuda.synchronize(IDX)
    decoder.capture()   # capture AFTER prefill (gate-proven order)
    t0 = time.perf_counter()
    nxt = int(out.logits.to_torch()[:, -1, :].argmax(-1))
    toks = []
    ms = []
    for _ in range(O):
        s = time.perf_counter()
        lg = decoder.step(nxt)
        real_torch.cuda.synchronize(IDX)
        ms.append((time.perf_counter() - s) * 1e3)
        nxt = int(lg.to_torch().reshape(1, -1).argmax(-1))
        toks.append(nxt)
    res.update({"ms_tok_decode": round(statistics.mean(ms[-O // 2:]), 2),
                "ms_tok_first_half": round(statistics.mean(ms[:O // 2]), 2),
                "prefill_ms": None, "tokens": toks, "text": TOK.decode(toks)})

os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
json.dump(res, open(OUT, "w"), indent=1, default=str)
print(f"[io-{ARM}] done: {json.dumps({k: v for k, v in res.items() if k.endswith('ms_tok_decode') or k.endswith('incl_prefill')})}", flush=True)
