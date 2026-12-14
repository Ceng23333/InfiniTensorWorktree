import torch

# Precision audit: qy-device bf16 matmul vs CPU fp32 reference.
dev = torch.device('cuda') if torch.cuda.is_available() else None
print('cuda-available:', torch.cuda.is_available(), 'dev:', dev)
if dev is None:
    print('BRIDGE-AUDIT-SKIPPED')
    raise SystemExit

torch.manual_seed(0)
x32 = torch.randn(15, 2048, device=dev) * 0.8          # activation-scale
w32 = torch.randn(8192, 2048, device=dev) * 0.025      # weight-scale
ref = (x32 @ w32.t())                                   # fp32 on device
xb = x32.to(torch.bfloat16)
wb = w32.to(torch.bfloat16)
out = xb @ wb.t()                                       # bf16 on device
out32 = out.float()
rel = ((out32 - ref).abs() / (ref.abs() + 1e-6))
big = (ref.abs() > 0.05)
print(f'bf16-vs-fp32 rel-err mean={rel[big].mean().item():.4f} '
      f'p95={rel[big].quantile(0.95).item():.4f} '
      f'absmax_dev={(out32 - ref).abs().max().item():.4g} '
      f'ref_absmax={ref.abs().max().item():.4g}')
# large-matrix case (lm_head-like): 15 x 130560 x 2048 would be slow on CPU;
# use the CPU for the reference on a 15x4096x2048 slice instead
w2 = w32[:4096]
ref2 = (x32 @ w2.t()).cpu()
out2 = (xb @ wb[:4096].t()).float().cpu()
rel2 = ((out2 - ref2).abs() / (ref2.abs() + 1e-6))
b2 = ref2.abs() > 0.05
print(f'4096-slice rel-err mean={rel2[b2].mean().item():.4f} '
      f'p95={rel2[b2].quantile(0.95).item():.4f}')
# CPU bf16 matmul comparison (does CPU bf16 match fp32 closely?)
xc = x32.cpu().to(torch.bfloat16)
wc = w2.cpu().to(torch.bfloat16)
oc = (xc @ wc.t()).float()
rel3 = ((oc - ref2).abs() / (ref2.abs() + 1e-6))
print(f'CPU-bf16 rel-err mean={rel3[b2].mean().item():.4f} '
      f'p95={rel3[b2].quantile(0.95).item():.4f}')
print('BRIDGE-AUDIT-DONE')
