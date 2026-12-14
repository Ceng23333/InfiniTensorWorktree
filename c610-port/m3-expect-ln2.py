import json
import torch
from safetensors.torch import load_file

D = '/models/minicpm5.16a3.v0314-st'
idx = json.load(open(D + '/model.safetensors.index.json'))['weight_map']

def full(k):
    return load_file(D + '/' + idx[k], device='cpu')[k].float()

emb = full('model.embed_tokens.weight')
wln = full('model.layers.0.input_layernorm.weight')
print('wln[:8] =', [round(v, 4) for v in wln[:8].tolist()])
row = emb[130072]
rms = torch.rsqrt(row.pow(2).mean() + 1e-6)
xhat = row / rms
normed = xhat * wln
print('xhat[:8] =', [round(v, 4) for v in xhat[:8].tolist()])
print('normed[:8] =', [round(v, 4) for v in normed[:8].tolist()])
print('normed absmax =', round(normed.abs().max().item(), 4),
      ' argmax =', int(normed.abs().argmax().item()))
print('EXPECT-DONE')
