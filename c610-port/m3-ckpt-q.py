from safetensors.torch import load_file
import json

D = '/models/minicpm5.16a3.v0314-st'
idx = json.load(open(D + '/model.safetensors.index.json'))['weight_map']

def full(k):
    return load_file(D + '/' + idx[k], device='cpu')[k].float()

for L in (0, 1):
    q = full(f'model.layers.{L}.self_attn.q_proj.weight')
    h1, h2 = q[:4096], q[4096:]
    print(f'L{L} q_proj half1 absmax={h1.abs().max():.4g} std={h1.std():.4g} '
          f'row0={h1[0].abs().max():.4g} row127={h1[127].abs().max():.4g} '
          f'row128={h1[128].abs().max():.4g} row4095={h1[4095].abs().max():.4g}')
    print(f'L{L} q_proj half2 absmax={h2.abs().max():.4g} std={h2.std():.4g}')
w = full('model.layers.0.input_layernorm.weight')
print(f'L0 input_layernorm std={w.std():.4g} absmax={w.abs().max():.4g}')
print('CKPT-DONE')
