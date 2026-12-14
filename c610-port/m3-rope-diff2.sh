#!/bin/bash
sudo -n docker exec c610-m3-boot bash -c '
VLLM_PLUGINS="" python3 - <<PYEOF
import json, torch
cfg = json.load(open("/models/minicpm5.16a3.v0314-st/config.json"))
rp = dict(cfg.get("rope_scaling"))
from vllm.model_executor.layers.rotary_embedding import get_rope
rope = get_rope(128, 131072, rope_parameters=rp)
inv = rope.inv_freq.float().reshape(-1).cpu()
print("VLLM type:", type(rope).__name__)
print("VLLM inv[:6]:", [round(v, 6) for v in inv[:6].tolist()])
sf_t = torch.tensor(rp["short_factor"], dtype=torch.float32)
vend = 1.0 / (sf_t * 10000.0 ** (torch.arange(0, 128, 2).float() / 128))
print("VEND inv[:6]:", [round(v, 6) for v in vend[:6].tolist()])
print("MATCH:", bool(torch.allclose(inv, vend, rtol=1e-4)))
pos = torch.arange(16, dtype=torch.float32)
q = torch.ones(16, 128, dtype=torch.float32)
try:
    r = rope.forward(pos, q, q)
except Exception:
    r = rope.forward_native(pos, q, q)
qr = r[0].float() if isinstance(r, tuple) else r.float()
print("VLLM q_out[0,:6]:", [round(v, 4) for v in qr[0, :6].tolist()], "shape:", tuple(qr.shape))
print("ROPE-DONE")
PYEOF
'
