#!/usr/bin/env python
"""P2 applier v2 — correct anchors. Env-gated ic GEMM path in
vendored_vllm/vllm_compat_v3.py Linear.forward. Idempotent.
"""
import os
import shutil
import sys

P = "/private/zenghua/worktrees-xstream-20261207/shim-v3/vendored_vllm/vllm_compat_v3.py"
src = open(P).read()

if "M9_IC_GEMM" in src:
    print("already patched")
    sys.exit(0)

if "M9_IC_GEMM" in open(P + ".bak-M9").read():
    print("BACKUP_CONTAMINATED — refusing")
    sys.exit(1)

OLD = '''    def forward(self, x):
        xt = x if isinstance(x, _torch.Tensor) else x.to_torch()
        out = xt @ self.weight.t()
        if "bias" in self._parameters:
            out = out + self._parameters["bias"]'''

NEW = '''    def forward(self, x):
        xt = x if isinstance(x, _torch.Tensor) else x.to_torch()
        if _os.environ.get("M9_IC_GEMM") == "1":
            # P2 ic GEMM path (F-M9-1: F-M8-P1-4 does not reproduce after the
            # F-M8-P1-3/P1-6 fixes; evidence artifacts/m9/m9_iclinear_matrix*.json).
            # weight (out,in) -> (in,out) contiguous once per load; cache keyed
            # on tensor _version so load_state_dict copy_ refreshes it.
            ver = int(self.weight._version)
            if getattr(self, "_wt_ver", -1) != ver:
                self._wt_ic = self.weight.t().contiguous()
                self._wt_ver = ver
            res = _icF.linear(xt, self._wt_ic,
                              self._parameters.get("bias") if "bias" in self._parameters else None,
                              weight_is_wT=True)
            # F-M8-P1-8 barrier kept (hcblas stream visibility)
            _torch.cuda.synchronize()
            return res
        out = xt @ self.weight.t()
        if "bias" in self._parameters:
            out = out + self._parameters["bias"]'''

if OLD not in src:
    print("PATCH_FAIL: anchor not found")
    sys.exit(1)

src = src.replace(OLD, NEW, 1)

ANCH = "from infinitorch import from_torch"
if "_icF.linear" in src and "from infinitorch.nn import functional as _icF" not in src:
    assert ANCH in src, "import anchor missing"
    src = src.replace(ANCH, ANCH + "\nfrom infinitorch.nn import functional as _icF  # ic GEMM (P2)", 1)

open(P, "w").write(src)
print("PATCHED_OK")
