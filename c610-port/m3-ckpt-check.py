from safetensors import safe_open
import json, torch

D = '/models/minicpm5.16a3.v0314-st'
idx = json.load(open(D + '/model.safetensors.index.json'))
wm = idx['weight_map']

def full(k):
    with safe_open(D + '/' + wm[k], 'pt') as fh:
        return fh.get_tensor(k)

def probe(k):
    s = full(k)
    f = s.float()
    print(f"{k}\n  shape={tuple(s.shape)} dtype={s.dtype} absmax={float(f.abs().max()):.4g} std={float(f.std()):.4g}")
    return s

for L in (1, 2, 3):
    b = probe(f'model.layers.{L}.mlp.gate.e_score_correction_bias')
    print(f'  bias sum={float(b.sum()):.4f} first8={[round(float(x), 4) for x in b[:8]]}')

q = probe('model.layers.1.self_attn.q_proj.weight')
h1 = q[:q.shape[0] // 2].float()
h2 = q[q.shape[0] // 2:].float()
print(f'  half1(absmax={float(h1.abs().max()):.4g}) half2(absmax={float(h2.abs().max()):.4g})')

e = probe('model.layers.1.mlp.experts.3.down_proj.weight')
g = probe('model.layers.1.mlp.experts.3.gate_proj.weight')
sh = probe('model.layers.1.mlp.shared_experts.down_proj.weight')
gw = probe('model.layers.1.mlp.gate.weight')
emb = probe('model.embed_tokens.weight')
lm = probe('lm_head.weight')
print('CKPT_CHECK_DONE')
