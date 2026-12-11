import os
os.environ.setdefault("INFINILM_MARS_GEMM_BACKEND", "infiniops")
import torch as _torch

_torch.manual_seed(2)
dev = "cuda:0"
torch = _torch
H, HD, t, MAXL = 16, 128, 6, 1024
q = torch.randn(1, H, 1, HD, device=dev, dtype=torch.bfloat16)
k = torch.randn(t, H, HD, device=dev, dtype=torch.bfloat16)  # [t, H, D] staged

# padded arena: [1,H,MAXL,D] with rows 0..t-1 = k
kp = torch.zeros(1, H, MAXL, HD, device=dev, dtype=torch.bfloat16)
kp[0, :, :t] = k.transpose(0, 1)

a = torch.matmul(q, kp.transpose(2, 3))[..., :t]     # padded GEMM
b = torch.matmul(q, k.transpose(0, 1).view(1, H, HD, t).transpose(2, 3) if False else
                 k.permute(1, 0, 2).unsqueeze(0).transpose(2, 3))  # exact-N GEMM
print("valid-col sc padded vs exact:", float((a.float() - b.float()).abs().max()))

# expand-materialize equivalence
krp = kp[:, :, None, :, :].expand(1, H, 1, MAXL, HD)[:, :, 0]  # no, keep simple:
ke = kp.unsqueeze(2).expand(1, H, 1, MAXL, HD).reshape(1, H, MAXL, HD)
print("expand-materialize == kp:", torch.equal(ke, kp))
c = torch.matmul(q, ke.transpose(2, 3))[..., :t]
print("materialized vs view:", float((c.float() - a.float()).abs().max()))
print("bitwise a==c:", torch.equal(a, c))
