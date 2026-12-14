#!/bin/bash
# M3DBG2 instrumentation inside TPQwen2MLP (the class actually used at TP).
set -e
FX=/home/admin01/workspace_c610/shim-freeze-20261214
C=$FX/refined/repo/vendored_vllm/vllm_compat_il.py
cp $C $C.orig-c610-m3dbg
python3 - "$C" <<'PYEOF'
import sys
p = sys.argv[1]
src = open(p).read()
old = """    def forward(self, x):
        gate = self.gate_proj(x).to_torch().clone()
        up = self.up_proj(x).to_torch().clone()
        h = _F.silu(gate) * up
        return self.down_proj(from_torch(h.contiguous()))"""
new = """    def forward(self, x):
        gate = self.gate_proj(x).to_torch().clone()
        up = self.up_proj(x).to_torch().clone()
        h = _F.silu(gate) * up
        import os as _os
        if _os.environ.get("M3DBG2") == "1":
            try:
                print(f"[M3DBG2] q2tp gate={gate.abs().max().item():.4g} "
                      f"up={up.abs().max().item():.4g} hh={h.abs().max().item():.4g} "
                      f"shape={tuple(h.shape)} gstd={gate.std().item():.4g}", flush=True)
            except Exception:
                pass
        out = self.down_proj(from_torch(h.contiguous()))
        if _os.environ.get("M3DBG2") == "1":
            try:
                _o = out[0] if isinstance(out, tuple) else out
                _of = _o.to_torch().detach().float()
                print(f"[M3DBG2] q2tp out={_of.abs().max().item():.4g} "
                      f"std={_of.std().item():.4g} tuple={isinstance(out, tuple)} "
                      f"shape={tuple(_of.shape)}", flush=True)
            except Exception:
                pass
        return out"""
c = src.count(old)
assert c == 1, c
open(p, 'w').write(src.replace(old, new))
print("Q2TP-PATCHED")
PYEOF
sudo -n docker exec c610-m3-boot python3 -c "import ast; ast.parse(open('/fx/refined/repo/vendored_vllm/vllm_compat_il.py').read()); print('SYNTAX_OK')"
echo Q2TP_DONE