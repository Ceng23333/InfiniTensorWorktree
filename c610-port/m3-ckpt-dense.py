from safetensors.torch import load_file
import json

D = '/models/minicpm5.16a3.v0314-st'
idx = json.load(open(D + '/model.safetensors.index.json'))['weight_map']

def full(k):
    return load_file(D + '/' + idx[k], device='cpu')[k].float()

g = full('model.layers.0.mlp.gate_proj.weight')
h1, h2 = g[:4096], g[4096:]
print(f'L0 gate half1 absmax={h1.abs().max():.4g} std={h1.std():.4g} '
      f'row0={h1[0].abs().max():.4g} rowlast={h1[-1].abs().max():.4g}')
print(f'L0 gate half2 absmax={h2.abs().max():.4g} std={h2.std():.4g}')
u = full('model.layers.0.mlp.up_proj.weight')
print(f'L0 up full absmax={u.abs().max():.4g} std={u.std():.4g}')
d = full('model.layers.0.mlp.down_proj.weight')
print(f'L0 down full absmax={d.abs().max():.4g} std={d.std():.4g} shape={tuple(d.shape)}')
print('CKPT-DONE')
