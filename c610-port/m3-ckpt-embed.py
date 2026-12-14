import json
import torch
from safetensors.torch import load_file

D = '/models/minicpm5.16a3.v0314-st'
idx = json.load(open(D + '/model.safetensors.index.json'))['weight_map']
f = idx['model.embed_tokens.weight']
w = load_file(D + '/' + f, device='cpu')['model.embed_tokens.weight'].float()
print('CKPT shape:', tuple(w.shape), 'std:', round(w.std().item(), 5))
for tid in (130072, 8448, 0, 1):
    r = w[tid]
    print(f'CKPT row {tid}: {[round(v, 4) for v in r[:4].tolist()]} '
          f'absmax={r.abs().max().item():.4g}')
print('row8448:', [round(v, 4) for v in w[8448][:4].tolist()])
print('CKPT-DONE')
