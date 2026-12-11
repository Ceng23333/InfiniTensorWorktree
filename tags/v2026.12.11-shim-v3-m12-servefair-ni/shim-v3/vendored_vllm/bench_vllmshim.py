#!/usr/bin/env python
"""Shim-path runner for the VENDORED vLLM qwen3.py model (Scenario C):
vllm's model code + shim/infinilm engine components (vllm_compat), on the shim's
native infinicore tier, PP4 across 4 mars cards, same protocol as the other legs.
"""
import argparse
import glob
import json
import os
import sys
import time

os.environ.setdefault("INFINILM_MARS_GEMM_BACKEND", "infiniops")

import infinitorch as torch
from infinitorch import loader
from transformers import AutoTokenizer

sys.path.insert(0, "/private/zenghua/projects/infini-torch-shim")
import vllm_compat
from vllm_compat import VllmConfig
import vllm_qwen3_model as vq

MODEL = "/private/zenghua/Qwen3-32B"
log = lambda *a: print(*a, flush=True)

LONG_SENT = ("The quick brown fox jumps over the lazy dog near the river bank where "
             "old willows lean over calm water and birds gather at dawn. ")
PROMPTS = {"qs": "The capital of France is", "long": LONG_SENT * 11}

ap = argparse.ArgumentParser()
ap.add_argument("--cards", type=int, default=4)
ap.add_argument("--max-new", type=int, default=32)
ap.add_argument("--json-out", default=None)
args = ap.parse_args()


def main():
    torch.cuda.set_device(0)
    torch.selftest("cuda:0")
    torch.set_construction_device("cpu")
    torch.set_default_dtype(torch.bfloat16)
    torch.nn.set_lazy_init(True)

    t0 = time.time()
    hf_config = vq.Qwen3Config.from_pretrained("/private/zenghua/Qwen3-32B")
    set_default_rope_theta = vq.set_default_rope_theta
    set_default_rope_theta(hf_config, default_theta=1000000)
    vllm_config = VllmConfig(hf_config=hf_config, max_len=1024)
    model = vq.Qwen3ForCausalLM(vllm_config=vllm_config, prefix="")
    t_build = time.time() - t0
    n_params = sum(p.numel() for p in model.parameters())
    log(f"[vshim] built in {t_build:.1f}s | params {n_params}")

    t0 = time.time()
    n = loader.load_safetensors(model, MODEL, workers=6)
    torch.cuda.synchronize()
    t_load = time.time() - t0
    log(f"[vshim] LOADED {n} tensors in {t_load:.1f}s")

    # PP{cards} placement: embed+layers[0:16] -> mars:0, etc., norm+lm_head -> last
    NL = len(list(model.model.layers))
    lpc = NL // args.cards
    devs = [f"cuda:{i}" for i in range(args.cards)]
    t0 = time.time()
    model.model.embed_tokens.to(devs[0])
    for i, layer in enumerate(model.model.layers):
        layer.to(devs[min(i // lpc, args.cards - 1)])
    model.model.norm.to(devs[-1])
    model.lm_head.to(devs[-1])
    torch.cuda.synchronize()
    t_place = time.time() - t0
    layer_dev = [next(model.model.layers[i].parameters()).device.index for i in range(NL)]
    per_card = [layer_dev.count(i) for i in range(args.cards)]
    log(f"[vshim] PP{args.cards} placed in {t_place:.1f}s | layers/card {per_card}")

    mem = {}
    for i in range(args.cards):
        free, total = torch.cuda.mem_get_info(i)
        mem[f"mars:{i}"] = round((total - free) / 2**30, 1)
    log(f"[vshim] mem after load: {mem}")

    tok = AutoTokenizer.from_pretrained("/private/zenghua/Qwen3-32B")

    embed = model.model.embed_tokens
    layers = [model.model.layers[i] for i in range(NL)]
    final_norm = model.model.norm
    lm_head = model.lm_head
    layer_devs = [torch.device(devs[min(i // lpc, args.cards - 1)]) for i in range(NL)]
    last_dev = torch.device(devs[-1])

    def forward_layers(x, p):
        for i, layer in enumerate(layers):
            x = x.to(layer_devs[i])
            pp = p.to(layer_devs[i])
            x, _ = layer(pp, x, None)
        return x.to(last_dev)

    def generate(prompt, max_new):
        ids = tok(prompt)["input_ids"]
        for c in _all_attn:
            c.reset()
        x = torch.tensor([ids], dtype=torch.int64, device=devs[0])
        p = torch.arange(len(ids), dtype=torch.int64, device=devs[0])
        torch.cuda.synchronize()
        t0 = time.time()
        h = forward_layers(embed(x), p)
        logits = model.compute_logits(h)
        torch.cuda.synchronize()
        t_prefill = time.time() - t0
        nxt = logits[:, -1, :].argmax(dim=-1)
        gen = list(nxt.flatten().tolist())
        t_dec = 0.0
        for step in range(max_new - 1):
            x = nxt.view(1, 1).to(devs[0])
            p = torch.tensor([len(ids) + step], dtype=torch.int64, device=devs[0])
            torch.cuda.synchronize()
            t0 = time.time()
            h = forward_layers(embed(x), p)
            logits = model.compute_logits(h)
            torch.cuda.synchronize()
            t_dec += time.time() - t0
            nxt = logits[:, -1, :].argmax(dim=-1)
            gen.extend(nxt.flatten().tolist())
        return gen, t_prefill, t_dec / max(max_new - 1, 1) * 1e3

    _all_attn = []
    for layer in layers:
        for m in layer.modules():
            if hasattr(m, "reset") and hasattr(m, "k_cache"):
                _all_attn.append(m)

    results = {
        "runner": "shim + vendored vLLM qwen3.py (vllm_compat engine components, PP4)",
        "model": "/private/zenghua/Qwen3-32B", "dtype": "bfloat16",
        "params": n_params,
        "placement": f"PP{args.cards} (vllm qwen3.py layers, {lpc}/card, mars:0..{args.cards-1})",
        "build_s": round(t_build, 1), "load_s": round(t_load, 1), "place_s": round(t_place, 1),
        "mem_after_load": mem,
        "cases": {},
    }

    for name, prompt in PROMPTS.items():
        n_in = len(tok(prompt)["input_ids"])
        log(f"[vshim] case {name}: {n_in} prompt tokens")
        generate(prompt, 4)                                    # warmup
        _, pf, _ = generate(prompt, 1)                         # prefill timing
        gen, _, decode_ms = generate(prompt, args.max_new)     # measured
        text = tok.decode(gen, skip_special_tokens=True)
        results["cases"][name] = {
            "n_prompt_tokens": n_in, "prefill_1tok_s": round(pf, 3),
            "n_gen": len(gen), "decode_ms_per_token": round(decode_ms, 1),
            "text": text,
        }
        log(f"[vshim] case {name}: decode {decode_ms:.0f} ms/tok prefill {pf:.2f}s -> {text!r}")

    if args.json_out:
        json.dump(results, open(args.json_out, "w"), indent=1)
        log("[vshim] saved", args.json_out)


if __name__ == "__main__":
    main()
