#!/usr/bin/env python3
"""RTN int8 quantization of the 235B routed experts (compressed-tensors W8A8, per-channel symmetric weights, dynamic per-token
activations). Streams shard by shard on CPU; non-expert tensors are copied as BF16; the original checkpoint is never modified.

Usage: quantize_experts_int8.py --src <bf16 dir> --dst <int8 dir> [--workers 16] [--threads 8] [--dry-run N] [--quant-config-only]
Output: same shard names, int8 `weight` + bf16 `weight_scale` [out] per expert projection, rebuilt model.safetensors.index.json,
config.json with `quantization_config` (targets: expert projections), tokenizer files copied, QUANT_MANIFEST.json.
Resumable: a shard whose output exists with the expected tensor count is skipped.
"""
import argparse, json, os, re, shutil, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
import torch

EXPERT_RE = re.compile(r"^model\.layers\.\d+\.mlp\.experts\.\d+\.(gate_proj|up_proj|down_proj)\.weight$")
TARGETS = [r"re:.*mlp\.experts.*"]  # matches the expert projections and whatever key vLLM probes the FusedMoE layer with (weight_packed / w13_weight)

def quant_config():
    return {
        "config_groups": {
            "group_0": {
                "input_activations": {"dynamic": True, "num_bits": 8, "strategy": "token", "symmetric": True, "type": "int"},
                "output_activations": None,
                "targets": TARGETS,
                "weights": {"num_bits": 8, "strategy": "channel", "symmetric": True, "type": "int"},
            }
        },
        "format": "pack-quantized",
        "kv_cache_quant_params": None,
        "quant_method": "compressed-tensors",
        "quantization_status": "compressed",
        "sparsity_config": {},
    }

def quantize_tensor(w):
    """Per-output-channel symmetric int8 RTN. Returns (int8 weight [out,in], fp32 scale [out,1], stats).
    Scale layout [out,1] float32 = vLLM 0.30's ChannelQuantScaleParameter for W8A8 MoE (a 1-D scale fails to copy_)."""
    wf = w.float()
    amax = wf.abs().amax(dim=1)
    scale = (amax / 127.0).clamp(min=1e-8)
    q = torch.clamp(torch.round(wf / scale.unsqueeze(1)), -128, 127).to(torch.int8)
    err = (q.float() * scale.unsqueeze(1) - wf).abs()
    stats = {"mean_rel_err": float(err.mean() / amax.mean().clamp(min=1e-8)), "max_rel_err_rowmean": float((err.max(dim=1).values / amax.clamp(min=1e-8)).mean())}
    return q, scale.float().unsqueeze(1), stats

def fix_scales_shard(args):
    """Rewrite an existing int8 shard in place: every *.weight_scale -> float32 [out,1]. Returns summary."""
    dst, shard, threads = args
    import torch
    from safetensors.torch import save_file, load_file
    p = os.path.join(dst, shard)
    d = load_file(p)
    n = 0
    for k in list(d.keys()):
        if k.endswith(".weight_scale"):
            t = d[k]
            if t.dim() == 1:
                d[k] = t.float().unsqueeze(1); n += 1
            elif t.dtype != torch.float32:
                d[k] = t.float()
    if n:
        tmp = p + ".tmp"; save_file(d, tmp, metadata={"format": "pt"}); os.replace(tmp, p)
    return {"shard": shard, "reshaped": n}

def process_shard(args):
    src, dst, shard, threads = args
    torch.set_num_threads(threads)
    from safetensors.torch import save_file
    from safetensors import safe_open
    t0 = time.time()
    out = {}
    stats = {"shard": shard, "n_expert": 0, "n_other": 0, "mean_rel_err": 0.0, "max_rel_err_rowmean": 0.0, "bytes": 0}
    with safe_open(os.path.join(src, shard), framework="pt", device="cpu") as f:
        for name in f.keys():
            w = f.get_tensor(name)
            if EXPERT_RE.match(name):
                q, s, st = quantize_tensor(w)
                out[name] = q
                out[name.replace(".weight", ".weight_scale")] = s
                stats["n_expert"] += 1
                stats["mean_rel_err"] += st["mean_rel_err"]; stats["max_rel_err_rowmean"] += st["max_rel_err_rowmean"]
            else:
                out[name] = w
                stats["n_other"] += 1
    n = max(1, stats["n_expert"])
    stats["mean_rel_err"] /= n; stats["max_rel_err_rowmean"] /= n
    tmp = os.path.join(dst, shard + ".tmp")
    save_file(out, tmp, metadata={"format": "pt"})
    os.replace(tmp, os.path.join(dst, shard))
    stats["bytes"] = os.path.getsize(os.path.join(dst, shard))
    stats["seconds"] = round(time.time() - t0, 1)
    stats["n_tensors"] = len(out)
    return stats

def shard_is_done(src, dst, shard):
    """Output exists with original count + one scale per expert tensor."""
    from safetensors import safe_open
    p = os.path.join(dst, shard)
    if not os.path.exists(p):
        return False
    try:
        with safe_open(os.path.join(src, shard), framework="pt", device="cpu") as f:
            names = list(f.keys())
        with safe_open(p, framework="pt", device="cpu") as g:
            out = set(g.keys())
        want = len(names) + sum(1 for x in names if EXPERT_RE.match(x))
        return len(out) == want and all(x in out for x in names)
    except Exception:
        return False

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True); ap.add_argument("--dst", required=True)
    ap.add_argument("--workers", type=int, default=16); ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--dry-run", type=int, default=0, help="process only the first N shards sequentially, verbose")
    ap.add_argument("--quant-config-only", action="store_true", help="only write config/index/tokenizer (after shards exist)")
    ap.add_argument("--fix-scales", action="store_true", help="rewrite existing int8 shards: weight_scale -> float32 [out,1] (vLLM 0.30 layout)")
    a = ap.parse_args()
    import torch
    os.makedirs(a.dst, exist_ok=True)
    idx = json.load(open(os.path.join(a.src, "model.safetensors.index.json")))
    weight_map = idx["weight_map"]
    shards = sorted(set(weight_map.values()))
    t0 = time.time(); results = []
    if a.fix_scales:
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            futs = [ex.submit(fix_scales_shard, (a.dst, s, a.threads)) for s in shards]
            for fut in as_completed(futs): results.append(fut.result())
        print(f"[{time.strftime('%T')}] fix-scales: {sum(r['reshaped'] for r in results)} scales reshaped over {len(results)} shards in {time.time()-t0:.0f}s", flush=True)
    # 1) shards
    if not a.fix_scales:
        todo = [s for s in shards if not shard_is_done(a.src, a.dst, s)]
        print(f"[{time.strftime('%T')}] {len(shards)} shards, {len(todo)} to do, {len(shards)-len(todo)} already done", flush=True)
        if a.dry_run:
            for s in todo[: a.dry_run]:
                r = process_shard((a.src, a.dst, s, a.threads)); results.append(r); print(json.dumps(r), flush=True)
        elif todo and not a.quant_config_only:
            with ProcessPoolExecutor(max_workers=a.workers) as ex:
                futs = {ex.submit(process_shard, (a.src, a.dst, s, a.threads)): s for s in todo}
                for i, fut in enumerate(as_completed(futs), 1):
                    r = fut.result(); results.append(r)
                    if i % 8 == 0 or i == len(futs):
                        print(f"[{time.strftime('%T')}] {i}/{len(futs)} shards  last: {r['shard']} {r['seconds']}s "
                              f"{r['n_expert']} experts err {r['mean_rel_err']:.4f}  elapsed {time.time()-t0:.0f}s", flush=True)
    # 2) index: same shard assignment, plus the scales
    wm = dict(weight_map)
    for name, shard in weight_map.items():
        if EXPERT_RE.match(name):
            wm[name.replace(".weight", ".weight_scale")] = shard
    # total_size from actual files
    total = sum(os.path.getsize(os.path.join(a.dst, s)) for s in shards if os.path.exists(os.path.join(a.dst, s)))
    json.dump({"metadata": {"total_size": total}, "weight_map": dict(sorted(wm.items()))}, open(os.path.join(a.dst, "model.safetensors.index.json"), "w"), indent=2)
    # 3) config + tokenizer files
    cfg = json.load(open(os.path.join(a.src, "config.json")))
    cfg["quantization_config"] = quant_config()
    cfg["torch_dtype"] = "bfloat16"
    json.dump(cfg, open(os.path.join(a.dst, "config.json"), "w"), indent=2)
    for f in os.listdir(a.src):
        if f.endswith((".json", ".txt", ".md")) and f not in ("config.json", "model.safetensors.index.json") and not f.startswith("model-"):
            shutil.copy2(os.path.join(a.src, f), os.path.join(a.dst, f))
    # 4) manifest
    qres = [r for r in results if "mean_rel_err" in r]
    man = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"), "src": a.src, "dst": a.dst,
        "scheme": "compressed-tensors W8A8 int8: weights per-output-channel symmetric int8 (RTN), scales float32 [out,1]; activations dynamic per-token symmetric int8",
        "targets": TARGETS, "expert_tensors": sum(1 for k in weight_map if EXPERT_RE.match(k)),
        "shards": len(shards), "shards_processed_this_run": len(results), "total_size_bytes": total,
        "round_trip": {"mean_rel_err": sum(r["mean_rel_err"] for r in qres) / max(1, len(qres)),
                       "max_rel_err_rowmean": sum(r["max_rel_err_rowmean"] for r in qres) / max(1, len(qres))} if qres else "unchanged (fix-scales/config-only pass)",
        "per_shard": sorted(results, key=lambda r: r["shard"]),
    }
    json.dump(man, open(os.path.join(a.dst, "QUANT_MANIFEST.json"), "w"), indent=1)
    print(f"[{time.strftime('%T')}] DONE: {len(results)} shards processed this run, total_size {total/1e9:.1f} GB, "
          f"round-trip {man['round_trip'] if qres else 'n/a'}; wall {time.time()-t0:.0f}s", flush=True)

if __name__ == "__main__":
    main()

