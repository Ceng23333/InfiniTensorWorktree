#!/usr/bin/env python3
"""M1 reshard: minicpm5.16a3.v0314 pytorch_model.bin -> sharded safetensors.

Fidelity gate: per-tensor sha256 computed on the bin tensors, then every
tensor re-read from the written shards and re-hashed — parity is asserted,
not assumed. Original dir is never modified.
"""
import hashlib
import json
import os
import shutil
import sys

import torch
from safetensors.torch import save_file

SRC = "/models/minicpm5.16a3.v0314"
DST = "/models/minicpm5.16a3.v0314-st"
SHARD_BYTES = 4 * 1024**3
MANIFEST = "/fx/m1_reshard_manifest.json"


def thash(t) -> str:
    b = t.contiguous().flatten().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(b).hexdigest()


def main():
    print(f"[reshard] loading {SRC}/pytorch_model.bin (weights_only)", flush=True)
    try:
        sd = torch.load(f"{SRC}/pytorch_model.bin", map_location="cpu", weights_only=True)
    except Exception as e:
        print(f"[reshard] weights_only load failed ({e!r}); retrying full pickle", flush=True)
        sd = torch.load(f"{SRC}/pytorch_model.bin", map_location="cpu", weights_only=False)
    sd = {k: v for k, v in sd.items() if isinstance(v, torch.Tensor)}
    print(f"[reshard] {len(sd)} tensors", flush=True)

    os.makedirs(DST, exist_ok=True)
    for f in os.listdir(SRC):
        if f != "pytorch_model.bin" and os.path.isfile(os.path.join(SRC, f)):
            shutil.copy2(os.path.join(SRC, f), os.path.join(DST, f))

    manifest = {}
    prepared = {}
    for k, v in sd.items():
        t = v.detach().cpu().contiguous().clone()
        prepared[k] = t
        manifest[k] = {"sha256": thash(t), "shape": list(t.shape), "dtype": str(t.dtype)}
        del v
    del sd

    keys = sorted(prepared.keys())
    shards, cur, cur_bytes = [], {}, 0
    for k in keys:
        t = prepared[k]
        nbytes = t.numel() * t.element_size()
        if cur and cur_bytes + nbytes > SHARD_BYTES:
            shards.append(cur)
            cur, cur_bytes = {}, 0
        cur[k] = t
        cur_bytes += nbytes
    if cur:
        shards.append(cur)

    weight_map = {}
    for i, shard in enumerate(shards, 1):
        name = f"model-{i:05d}-of-{len(shards):05d}.safetensors"
        print(f"[reshard] writing {name} ({len(shard)} tensors)", flush=True)
        save_file(shard, os.path.join(DST, name), metadata={"format": "pt"})
        for k in shard:
            weight_map[k] = name
    index = {"metadata": {"total_size": sum(m["shape"] and int(__import__("math").prod(m["shape"])) * (
        2 if "bfloat16" in m["dtype"] else 4 if "float32" in m["dtype"] else 2 if "float16" in m["dtype"] else 8)
        for m in manifest.values())}, "weight_map": weight_map}
    with open(os.path.join(DST, "model.safetensors.index.json"), "w") as f:
        json.dump(index, f, indent=2)

    print("[reshard] verify pass: re-read every shard, re-hash", flush=True)
    from safetensors import safe_open
    bad = 0
    for i in range(1, len(shards) + 1):
        name = f"model-{i:05d}-of-{len(shards):05d}.safetensors"
        with safe_open(os.path.join(DST, name), framework="pt") as f:
            for k in f.keys():
                t = f.get_tensor(k).contiguous()
                if thash(t) != manifest[k]["sha256"]:
                    print(f"[reshard] PARITY FAIL: {k}", flush=True)
                    bad += 1
    checked = len(manifest)
    print(f"[reshard] parity: {checked - bad}/{checked} tensors byte-identical", flush=True)
    with open(MANIFEST, "w") as f:
        json.dump({"src": SRC, "dst": DST, "tensors": checked, "parity_fail": bad,
                   "shards": len(shards), "keys": manifest}, f, indent=1)
    if bad:
        sys.exit(1)
    print("M1_RESHARD_PARITY_OK", flush=True)


if __name__ == "__main__":
    main()
