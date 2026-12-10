import os
os.environ.setdefault("INFINILM_MARS_GEMM_BACKEND", "infiniops")
import torch as _torch
import torch.nn.functional as _F

torch = _torch
torch.manual_seed(1)
dev = "cuda:0"
H, KV, HD, MAXL, t0 = 16, 8, 128, 1024, 5
rep = H // KV
q = torch.randn(1, H, HD, device=dev, dtype=torch.bfloat16)
kbuf = torch.zeros(1, KV, MAXL, HD, device=dev, dtype=torch.bfloat16)
vbuf = torch.zeros(1, KV, MAXL, HD, device=dev, dtype=torch.bfloat16)
kbuf.view(MAXL, KV, HD)[:t0 + 1] = torch.randn(t0 + 1, KV, HD, device=dev).to(torch.bfloat16)
vbuf.view(MAXL, KV, HD)[:t0 + 1] = torch.randn(t0 + 1, KV, HD, device=dev).to(torch.bfloat16)
mask = torch.zeros(1, 1, 1, MAXL, device=dev, dtype=torch.bfloat16)
mask[..., t0 + 1:] = torch.finfo(torch.bfloat16).min
scale = HD ** -0.5

kr = kbuf[:, :, None, :, :].expand(1, KV, rep, MAXL, HD).reshape(1, H, MAXL, HD)
vr = vbuf[:, :, None, :, :].expand(1, KV, rep, MAXL, HD).reshape(1, H, MAXL, HD)
sc = torch.matmul(q.view(1, H, 1, HD), kr.transpose(2, 3)) * scale + mask
print("sc finite:", bool(torch.isfinite(sc.float()).all()),
      "sc min/max", float(sc.float().min()), float(sc.float().max()))
p = _F.softmax(sc, dim=-1, dtype=torch.float32).to(q.dtype)
print("p finite:", bool(torch.isfinite(p.float()).all()),
      "p sum", float(p.float().sum(-1).mean()))
ao = torch.matmul(p, vr)
print("ao finite:", bool(torch.isfinite(ao.float()).all()))

# now with the PaddedZeros case: what if mask min_val added in bf16 makes -inf?
big = torch.tensor([3e38], device=dev, dtype=torch.bfloat16)
print("3e38 bf16:", big.item(), " min+pos:", (torch.finfo(torch.bfloat16).min + big).item())
