#!/bin/bash
sudo -n docker exec c610-m3-boot bash -c '
grep -A6 rope /models/minicpm5.16a3.v0314-st/config.json | head -12
python3 - <<PYEOF
import json, torch
cfg = json.load(open("/models/minicpm5.16a3.v0314-st/config.json"))
rp = cfg.get("rope_scaling") or cfg.get("rope_parameters")
print("rope_scaling type:", rp.get("rope_type", rp.get("type")))
print("keys:", sorted(rp.keys()))
print("factor:", rp.get("factor"), "orig_max:", rp.get("original_max_position_embeddings"))
sf = rp.get("short_factor")[:4]; lf = rp.get("long_factor")[:4]
print("short[:4]:", sf, "long[:4]:", lf)
from vllm.model_executor.layers.rotary_embedding import get_rope
rope = get_rope(128, max_position=131072, rope_scaling=rp, rope_type=rp.get("rope_type", rp.get("type")))
inv = rope.inv_freq.float().cpu()
print("VLLM-ROPE inv_freq[:6]:", [round(v, 6) for v in inv[:6].tolist()])
print("VLLM-ROPE type:", type(rope).__name__)
# vendored hand-rolled comparison (transformers-style short branch)
sf_t = torch.tensor(rp.get("short_factor"), dtype=torch.float32)
theta = float(rp.get("rope_theta", cfg.get("rope_theta", 10000.0)))
vend = 1.0 / (sf_t * theta ** (torch.arange(0, 128, 2).float() / 128))
print("VENDORED inv_freq[:6]:", [round(v, 6) for v in vend[:6].tolist()])
print("MATCH:", bool(torch.allclose(inv, vend, rtol=1e-4)))
PYEOF
'
