import os
import sys

os.environ.setdefault("INFINILM_MARS_GEMM_BACKEND", "infiniops")
os.environ.setdefault("M9_IC_GEMM", "1")
os.environ["M9CAP_EAGER"] = "ln1,proj,pre_attn,o,ln2,mlpa,act,mlpb,lnf,lmh,attn"

import torch as _torch
import torch.nn.functional as _F

WORKTREE = "/private/zenghua/worktrees-xstream-20261207/shim-v3"
sys.path.insert(0, os.path.join(WORKTREE, "vendored_vllm"))
sys.path.insert(0, os.path.join(WORKTREE, "tests"))
import m8_vllm_paged as m8
from m9_captured_paged import CapturedPagedDecoder

mp, ms, svc, tok, cfg, engine = m8.build_all("/private/zenghua/Qwen3-0.6B",
                                             pool_source=m8.POOL_SRC)
dec = CapturedPagedDecoder(mp, svc, partial=True)
ids = tok("The capital of France is")["input_ids"]
ids_t = _torch.tensor(ids, dtype=_torch.int64)
svc.register("C")
nxt = m8.greedy_step(mp, svc, "C", ids_t, 0)
lg = dec.step("C", int(nxt.argmax(-1)))

li = 0
q_rope = dec.q_rope_t[li]
kbuf = dec.kbuf_t[li]
vbuf = dec.vbuf_t[li]
mask = dec.mask_t
H, KV, HD, MAXL, scale = dec.H, dec.KV, dec.HD, dec.MAXL, dec.scale
rep = H // KV
print("q finite:", bool(_torch.isfinite(q_rope.float()).all()),
      "kbuf[:7] finite:", bool(_torch.isfinite(kbuf.view(MAXL, -1)[:7].float()).all()),
      "mask[4:8]:", mask[0,0,0,4:8].tolist())
kr = kbuf[:, :, None, :, :].expand(1, KV, rep, MAXL, HD).reshape(1, H, MAXL, HD)
vr = vbuf[:, :, None, :, :].expand(1, KV, rep, MAXL, HD).reshape(1, H, MAXL, HD)
sc = _torch.matmul(q_rope.view(1, H, 1, HD), kr.transpose(2, 3)) * scale + mask
print("sc finite:", bool(_torch.isfinite(sc.float()).all()))
if not bool(_torch.isfinite(sc.float()).all()):
    bad = (~_torch.isfinite(sc.float())).nonzero()[:5]
    print("bad sc idx:", bad.tolist())
    for h, c in bad.tolist()[:3]:
        print(f"  head{h} col{c}: qk={float((_torch.matmul(q_rope.view(1,H,1,HD), kr.transpose(2,3)))[0,h,0,c]):.3e} krow_norm={float(kr[0,h,c].float().norm()):.3e}")
p = _F.softmax(sc, dim=-1, dtype=_torch.float32).to(q_rope.dtype)
print("p finite:", bool(_torch.isfinite(p.float()).all()))
ao = _torch.matmul(p, vr)
print("ao finite:", bool(_torch.isfinite(ao.float()).all()))

from vllm_compat_v3 import _scores_out
ctx = svc.step_ctx
pk, pv = svc.layer_views(li)
kh = pk[ctx["table"]].reshape(-1, KV, HD)
vh = pv[ctx["table"]].reshape(-1, KV, HD)
_torch.cuda.synchronize()
kh_snap = kh.clone()
print("kh[1,0,:4] read1:", kh[1, 0, :4].tolist())
ref = _scores_out(q_rope, kh, vh, 1, ctx["t0"], H, KV, HD, scale)
dd = lambda a, b: float((a.float() - b.float()).abs().max())
print("seg-vs-ref:", dd(ao.reshape(1, -1), ref))
t0p = ctx["t0"] + 1
# bisect: sc over padded vs plain
krT = kr.transpose(2, 3)
sc_plain = _torch.matmul(q_rope.view(1, H, 1, HD), kr.transpose(2, 3))[..., :t0p] * scale
kh4 = kh[:t0p].view(1, KV, t0p, HD)
krep = kh4[:, :, None, :, :].expand(1, KV, rep, t0p, HD).reshape(1, H, t0p, HD)
sc_ref = _torch.matmul(q_rope.view(1, H, 1, HD), krep.transpose(2, 3)) * scale
print("sc padded[:t] vs sc_ref:", dd(sc[..., :t0p], sc_ref))
pp = _F.softmax(sc_ref, dim=-1, dtype=_torch.float32).to(q_rope.dtype)
v4 = vh[:t0p].view(1, KV, t0p, HD)
vrep = v4[:, :, None, :, :].expand(1, KV, rep, t0p, HD).reshape(1, H, t0p, HD)
ao_ref = _torch.matmul(pp, vrep)
print("seg ao vs plain-ao:", dd(ao.reshape(1, H, HD), ao_ref))
print("plain ao vs ref:", dd(ao_ref.reshape(1, -1), ref))
# replicate _scores_out internals exactly
B, q_len, t_tot = 1, 1, t0p
qs = q_rope.view(B, q_len, H, HD).transpose(1, 2)
ks = kh[:t_tot].view(B, t_tot, KV, HD).transpose(1, 2)
vs = vh[:t_tot].view(B, t_tot, KV, HD).transpose(1, 2)
b, kvh, tt, d = ks.shape
ks2 = ks[:, :, None, :, :].expand(b, kvh, rep, tt, d).reshape(b, kvh * rep, tt, d)
vs2 = vs[:, :, None, :, :].expand(b, kvh, rep, tt, d).reshape(b, kvh * rep, tt, d)
aw = _torch.matmul(qs, ks2.transpose(2, 3)) * scale
aw2 = aw + 0.0
pr = _F.softmax(aw2, dim=-1, dtype=_torch.float32).to(qs.dtype)
aor = _torch.matmul(pr, vs2).transpose(1, 2).reshape(1, H * HD)
print("ref-replica vs ref:", dd(aor, ref))
print("matmul-scale vs ref aw:", dd(aw, aw2))
print("my sc_ref vs ref aw:", dd(sc_ref, aw))
print("ks2 vs krep:", dd(ks2, krep), " mykr[:t] vs ks2:", dd(kr[:, :, :t0p], ks2))
print("krep contiguous:", krep.is_contiguous(), "ks2 contiguous:", ks2.is_contiguous())
dm = (ks2.float() != krep.float()).nonzero()[:6]
print("ks2-vs-krep diff idx:", dm.tolist(),
      "vals krep:", [float(krep[tuple(i)]) for i in dm.tolist()[:3]],
      "ks2:", [float(ks2[tuple(i)]) for i in dm.tolist()[:3]])
print("kh[1,0,:4] read2:", kh[1, 0, :4].tolist(), " snap:", kh_snap[1, 0, :4].tolist())
print("kh vs snap d:", dd(kh[:7], kh_snap[:7]))
print("pk[62,1,0,:4]:", pk[62, 1, 0, :4].tolist() if svc.tables["C"] == [62] else svc.tables["C"])

