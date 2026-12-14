import importlib.util
import json
import os
import sys

import torch

D = "/models/minicpm5.16a3.v0314-st"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["VLLM_PLUGINS"] = ""

sys.path.insert(0, D)

IDS = [130072, 8448, 70, 47, 2928, 454, 279, 54175, 1378, 32581, 111381,
       47, 130073, 130072, 130071]

# 1) import the model's own code (as a package: relative imports inside)
import types

pkg = types.ModuleType("minicpm5_st")
pkg.__path__ = [D]
sys.modules["minicpm5_st"] = pkg
spec = importlib.util.spec_from_file_location(
    "minicpm5_st.modeling_minicpm", D + "/modeling_minicpm.py")
mod = importlib.util.module_from_spec(spec)
sys.modules["minicpm5_st.modeling_minicpm"] = mod
spec.loader.exec_module(mod)
print("HFREF: model module imported", flush=True)

# 2) compat shim: 4.57-era create_causal_mask -> additive causal mask
def _shim_create_causal_mask(*args, **kwargs):
    ce = kwargs.get("cache_position")
    if ce is None and len(args) > 3:
        ce = args[3]
    ie = kwargs.get("input_embeds")
    T = ie.shape[1] if ie is not None else (int(ce.shape[-1]) if ce is not None else 15)
    dev = ie.device if ie is not None else "cpu"
    dt = ie.dtype if ie is not None else torch.float32
    minv = torch.finfo(dt).min
    m = torch.full((T, T), minv, device=dev, dtype=dt)
    m = torch.triu(m, diagonal=1)
    return m[None, None]

mod.create_causal_mask = _shim_create_causal_mask
print("HFREF: mask shim installed", flush=True)

# 3) config + model
cfg_dict = json.load(open(D + "/config.json"))
cfg = mod.MiniCPM5MoEConfig.from_dict(cfg_dict)
cfg._attn_implementation = "eager"
cfg.use_cache = False
model = mod.MiniCPM5MoEForCausalLM.from_pretrained(
    D, config=cfg, torch_dtype=torch.bfloat16, attn_implementation="eager")
model.eval()
print("HFREF: model loaded", flush=True)

# 4b) materialize meta rope buffers (non-persistent buffers stay meta after
#     the fast-loading path) — the HF model has ONE rotary at the model level
r = model.model.rotary_emb
inv, scaling = r.rope_init_fn(r.config, None)
r.inv_freq = inv
r.original_inv_freq = inv.clone()
print("HFREF: rope buffers materialized", flush=True)

# 4) hooks: capture each decoder layer's INPUT (the accumulated residual
#    stream entering the layer)
caps = []
for li, layer in enumerate(model.model.layers):
    def mk(li):
        def hook(module, args):
            hs = args[0].detach().float().cpu()
            caps.append((li, hs))
        return hook
    layer.register_forward_pre_hook(mk(li))

ids = torch.tensor([IDS])
with torch.no_grad():
    out = model(input_ids=ids, use_cache=False)
lg = out.logits[0, -1].float().cpu()
top = lg.topk(5)
print(f"[HFREF] logits top5 ids={top.indices.tolist()} "
      f"vals={[round(v, 2) for v in top.values.tolist()]}", flush=True)
for li, t in caps:
    print(f"[HFREF] L{li} resIN_std={t.std().item():.4g} "
          f"resIN_absmax={t.abs().max().item():.4g} "
          f"x0={[round(v, 4) for v in t[0, :4].tolist()]}", flush=True)
print("HFREF-DONE")
