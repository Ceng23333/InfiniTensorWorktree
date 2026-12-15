import importlib.util
import json
import os
import sys
import types

import torch

D = "/models/minicpm5.16a3.v0314-st"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["VLLM_PLUGINS"] = ""

sys.path.insert(0, D)

IDS = [130072, 8448, 70, 47, 2928, 454, 279, 54175, 1378, 32581, 111381,
       47, 130073, 130072, 130071]

pkg = types.ModuleType("minicpm5_st")
pkg.__path__ = [D]
sys.modules["minicpm5_st"] = pkg
spec = importlib.util.spec_from_file_location(
    "minicpm5_st.modeling_minicpm", D + "/modeling_minicpm.py")
mod = importlib.util.module_from_spec(spec)
sys.modules["minicpm5_st.modeling_minicpm"] = mod
spec.loader.exec_module(mod)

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

cfg_dict = json.load(open(D + "/config.json"))
cfg = mod.MiniCPM5MoEConfig.from_dict(cfg_dict)
cfg._attn_implementation = "eager"
model = mod.MiniCPM5MoEForCausalLM.from_pretrained(
    D, config=cfg, torch_dtype=torch.bfloat16, attn_implementation="eager")
model.eval()
rot = model.model.rotary_emb
inv, scaling = rot.rope_init_fn(rot.config, None)
rot.inv_freq = inv
rot.original_inv_freq = inv.clone()
print("HFMLP: loaded", flush=True)


def _stats(t, tag, extra=""):
    tf = t.detach().float().cpu().reshape(-1, t.shape[-1])
    print(f"{tag} std={tf.std().item():.4g} absmax={tf.abs().max().item():.4g} "
          f"x0={[round(v, 4) for v in tf[0, :4].tolist()]} {extra}", flush=True)


# Runtime monkeypatches — live instance wrappers, immune to stale-file issues.
for li in (0, 1, 2):
    mlp = model.model.layers[li].mlp
    _orig = mlp.forward
    def _wrap(x, _orig=_orig, _li=li):
        out = _orig(x)
        _stats(x, f"[HFMLP] L{_li} IN", extra="shape=" + str(tuple(x.shape)))
        o = out[0] if isinstance(out, tuple) else out
        _stats(o, f"[HFMLP] L{_li} OUT", extra="shape=" + str(tuple(o.shape)))
        return out
    mlp.forward = _wrap

for li in (0, 1):
    attn = model.model.layers[li].self_attn
    _origa = attn.forward
    def _wrapa(hidden_states=None, *a, _li=li, **kw):
        out = _origa(hidden_states=hidden_states, *a, **kw)
        o = out[0] if isinstance(out, tuple) else out
        _stats(o, f"[HFATTN] L{_li} OUT", extra="shape=" + str(tuple(o.shape)))
        return out
    attn.forward = _wrapa

ids = torch.tensor([IDS])
with torch.no_grad():
    h = model.model.embed_tokens(ids)                    # [1, 15, 2048]
    pe = model.model.rotary_emb(h, position_ids=torch.arange(15)[None])
    mask = torch.full((15, 15), torch.finfo(torch.bfloat16).min).triu(1)[None, None].to(h.device)
    cp = torch.arange(15)
    for li, layer in enumerate(model.model.layers):
        pre = h[0].float().cpu()
        out = layer(hidden_states=h, attention_mask=mask,
                    position_ids=cp[None], past_key_values=None,
                    use_cache=False, cache_position=cp[None],
                    position_embeddings=pe)
        h = out[0] if isinstance(out, tuple) else out
        po = h[0].float().cpu()
        print(f"[HFSTEP] L{li} IN std={pre.std().item():.4g} absmax={pre.abs().max().item():.4g} "
              f"x0={[round(v, 4) for v in pre[0, :4].tolist()]} | "
              f"OUT std={po.std().item():.4g} absmax={po.abs().max().item():.4g} "
              f"x0={[round(v, 4) for v in po[0, :4].tolist()]}", flush=True)
    hf = model.model.norm(h)
lg = model.lm_head(hf)[0, -1].float().cpu()
top = lg.topk(5)
print(f"[HFMLP] logits top5 ids={top.indices.tolist()} "
      f"vals={[round(v, 2) for v in top.values.tolist()]}", flush=True)
print("HFMLP-DONE")
