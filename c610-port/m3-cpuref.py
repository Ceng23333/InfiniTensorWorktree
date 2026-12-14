"""CPU ground-truth forward for minicpm5.16a3 — plain torch, no transformers.
Semantics transcribed from modeling_minicpm.py (HF) + config.json.
Input: the 16-token thinking prompt. Prints per-layer norms + top-5 logits.
"""
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

D = '/models/minicpm5.16a3.v0314-st'
cfg = json_load = __import__('json').load(open(D + '/config.json'))
idx = __import__('json').load(open(D + '/model.safetensors.index.json'))['weight_map']
_cache = {}

def W(k):
    """bf16 cached; callers cast .float() as needed."""
    if k not in _cache:
        _cache[k] = load_file(D + '/' + idx[k], device='cpu')[k]
    return _cache[k]

IDS = [130072, 8448, 70, 47, 2928, 454, 279, 54175, 1378, 32581, 111381,
       47, 130073, 130072, 130071, 8]
Tn = len(IDS)
H = cfg['hidden_size']
NH = cfg['num_attention_heads']
KVH = cfg['num_key_value_heads']
HD = cfg['head_dim']
EPS = cfg['rms_norm_eps']
NL = cfg['num_hidden_layers']
INTER = cfg['intermediate_size']
MOEI = cfg['moe_intermediate_size']
NE = cfg['n_routed_experts']
TOPK = cfg['num_experts_per_tok']
SCALE = cfg['routed_scaling_factor']
NORMTOPK = cfg.get('norm_topk_prob', True)
FIRSTK = cfg.get('first_k_dense_replace', 0)
rp = cfg['rope_scaling']
THETA = float(rp.get('rope_theta', 10000.0))
SHORT = [float(v) for v in rp.get('short_factor', [1.0] * (HD // 2))]
print(f'cfg: H={H} NH={NH} KVH={KVH} HD={HD} L={NL} inter={INTER} '
      f'moei={MOEI} NE={NE} topk={TOPK} scale={SCALE} firstk={FIRSTK}', flush=True)

def rms(x, w):
    w = w.float()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * w

# longrope short branch (positions < original_max)
inv = 1.0 / (torch.tensor(SHORT) * THETA ** (torch.arange(0, HD, 2).float() / HD))
freqs = torch.arange(Tn).float()[:, None] * inv[None, :]   # [T, HD/2]
cos, sin = freqs.cos(), freqs.sin()

def rope(t):  # t [T, nh, HD]
    t1, t2 = t[..., : HD // 2], t[..., HD // 2:]
    c, s = cos[: t.shape[0]].unsqueeze(1), sin[: t.shape[0]].unsqueeze(1)
    out1 = t1 * c - t2 * s
    out2 = t1 * s + t2 * c
    return torch.cat([out1, out2], -1)

def attn(li, h):
    p = f'model.layers.{li}.self_attn.'
    qx = h.float() @ W(p + 'q_proj.weight').float().t()      # [T, NH*2HD]
    qg = qx.view(Tn, NH, 2 * HD)                              # per-head [q|gate]
    gx = qg[..., HD:].reshape(Tn, NH * HD)                    # per-head gate
    q = qg[..., :HD].reshape(Tn, NH * HD).view(Tn, NH, HD)
    k = (h.float() @ W(p + 'k_proj.weight').float().t()).view(Tn, KVH, HD)
    v = (h.float() @ W(p + 'v_proj.weight').float().t()).view(Tn, KVH, HD)
    q, k = rope(q), rope(k)
    att = torch.einsum('thd,skd->hts', q, k) * (HD ** -0.5)
    mask = torch.triu(torch.full((Tn, Tn), torch.finfo(att.dtype).min), 1)
    att = F.softmax(att + mask[None], -1)
    vx = torch.repeat_interleave(v, NH // KVH, dim=1)        # [T, NH, HD]
    o = torch.einsum('hts,shd->thd', att, vx).reshape(Tn, NH * HD)
    o = o * torch.sigmoid(gx)
    if li <= 2:
        print(f'[CPUREF] L{li} qmean={q.abs().mean().item():.4f} '
              f'gatesig mean={torch.sigmoid(gx).mean().item():.4f} '
              f'min={torch.sigmoid(gx).min().item():.4f} '
              f'max={torch.sigmoid(gx).max().item():.4f} '
              f'gx_mean={gx.mean().item():.4f}', flush=True)
        print(f'[CPUREF] L{li} attnIN mean={h.mean().item():.4g} '
              f'std={h.std().item():.4g} absmax={h.abs().max().item():.4g}', flush=True)
    return o @ W(p + 'o_proj.weight').float().t()

def mlp(h, li):
    p = f'model.layers.{li}.mlp.'
    g = h.float() @ W(p + 'gate_proj.weight').float().t()
    u = h.float() @ W(p + 'up_proj.weight').float().t()
    hh = F.silu(g) * u
    if li == 0:
        print(f'[CPUREF] L0 mlp g={g.abs().max().item():.4g} '
              f'u={u.abs().max().item():.4g} hh={hh.abs().max().item():.4g} '
              f'gstd={g.std().item():.4g}', flush=True)
    return hh @ W(p + 'down_proj.weight').float().t()

def moe(h, li):
    p = f'model.layers.{li}.mlp.'
    logits = h.float() @ W(p + 'gate.weight').float().t()
    scores = logits.sigmoid()
    choice = scores + W(p + 'gate.e_score_correction_bias').float()
    ti = torch.topk(choice, TOPK, -1, sorted=False)[1]
    tw = scores.gather(-1, ti)
    if NORMTOPK:
        tw = tw / (tw.sum(-1, keepdim=True) + 1e-20)
    tw = tw * SCALE
    out = torch.zeros_like(h)
    for tk in range(Tn):
        for slot in range(TOPK):
            e = int(ti[tk, slot])
            ew = W(f'{p}experts.{e}.gate_proj.weight').float()
            uw = W(f'{p}experts.{e}.up_proj.weight').float()
            dw = W(f'{p}experts.{e}.down_proj.weight').float()
            xs = h[tk: tk + 1].float()
            hh = F.silu(xs @ ew.t()) * (xs @ uw.t())
            out[tk] += (hh @ dw.t())[0] * tw[tk, slot]
    sh = (F.silu(h.float() @ W(p + 'shared_experts.gate_proj.weight').float().t())
          * (h.float() @ W(p + 'shared_experts.up_proj.weight').float().t())) \
        @ W(p + 'shared_experts.down_proj.weight').float().t()
    if li == 1:
        print(f'[CPUREF] L1 routed_absmax={out.abs().max().item():.4g} '
              f'shared_absmax={sh.abs().max().item():.4g} '
              f'x_absmax={h.abs().max().item():.4g} '
              f'routed00={out[0, :4].tolist()}', flush=True)
    return out + sh

with torch.no_grad():
    h = W('model.embed_tokens.weight').float()[IDS]   # branch output
    res = None                                         # accumulated residual
    for li in range(NL):
        w_in = W(f'model.layers.{li}.input_layernorm.weight').float()
        if res is None:
            res = h
            hn = rms(h, w_in)
        else:
            res = res + h                              # mlp_out(prev) + acc
            hn = rms(h, w_in)                          # norm the BRANCH only
        a = attn(li, hn)
        if li <= 1:
            print(f'[CPUREF] L{li} attnOUT absmax={a.abs().max().item():.4g} '
                  f'std={a.std().item():.4g}', flush=True)
        res = res + a
        h = rms(a, W(f'model.layers.{li}.post_attention_layernorm.weight'))
        h = moe(h, li) if li >= FIRSTK else mlp(h, li)
        if li <= 1:
            print(f'[CPUREF] L{li} mlpOUT absmax={h.abs().max().item():.4g} '
                  f'std={h.std().item():.4g}', flush=True)
        print(f'[CPUREF] L{li} res_std={res.std().item():.4g} '
              f'res_absmax={res.abs().max().item():.4g}', flush=True)
    hf = rms(h + res, W('model.norm.weight'))
    lg = hf[-1] @ W('lm_head.weight').float().t()
    top = lg.topk(5)
    print('[CPUREF] top5 ids =', top.indices.tolist())
    print('[CPUREF] top5 vals =', [round(v, 2) for v in top.values.tolist()])
print('CPUREF-DONE')
