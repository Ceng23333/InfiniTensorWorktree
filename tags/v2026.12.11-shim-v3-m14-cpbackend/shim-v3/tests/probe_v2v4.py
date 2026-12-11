import os
os.environ.setdefault("INFINILM_MARS_GEMM_BACKEND", "infiniops")
import sys
import torch as t

sys.path.insert(0, "/private/zenghua/worktrees-xstream-20261207/shim-v3/tests")
import importlib.util
spec = importlib.util.spec_from_file_location(
    "m9h", "/private/zenghua/worktrees-xstream-20261207/shim-v3/tests/m9_iclinear_matrix.py")
m9h = importlib.util.module_from_spec(spec)
# load module top-level without running main()
import types
src = open(spec.origin).read()
exec(compile(src.split("def main")[0], spec.origin, "exec"), m9h.__dict__)

g = t.Generator(device="cpu").manual_seed(1)
x2 = t.randn(1, 1024, generator=g).bfloat16().to(m9h.DEV)
w = t.randn(1024, 2048, generator=g).bfloat16().to(m9h.DEV)
out = t.zeros(1, 2048, dtype=t.bfloat16, device=m9h.DEV)
for v in ("v2", "v4"):
    try:
        out.zero_()
        m9h.run_variant(x2, w.t().contiguous().t(), out, v)
        ref = x2.float().cpu() @ w.float().cpu()
        rel = ((out.float().cpu() - ref).norm() / ref.norm().clamp_min(1e-9)).item()
        print(v, "OK rel=%.5f" % rel)
    except Exception as e:
        print(v, "ERR:", repr(e)[:160])
