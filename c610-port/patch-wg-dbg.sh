#!/bin/bash
set -e
FX=/home/admin01/workspace_c610/shim-freeze-20261214
C=$FX/refined/repo/vendored_vllm/vllm_compat_il.py
python3 - "$C" <<'PYEOF'
import sys
p = sys.argv[1]
src = open(p).read()
old = """        if _os.environ.get("M3DBG2") == "1":
            try:
                print(f"[M3DBG2] q2tp gate={gate.abs().max().item():.4g} \""""
new = """        if _os.environ.get("M3DBG2") == "1":
            try:
                _wg = self.gate_proj.weight
                _wgf = (_wg if isinstance(_wg, _torch.Tensor)
                        else _wg.to_torch()).detach().float()
                print(f"[M3DBG2] q2tp Wg shape={tuple(_wgf.shape)} "
                      f"absmax={_wgf.abs().max().item():.4g} "
                      f"std={_wgf.std().item():.4g} "
                      f"row0={_wgf[0].abs().max().item():.4g} "
                      f"rowlast={_wgf[-1].abs().max().item():.4g}", flush=True)
                print(f"[M3DBG2] q2tp gate={gate.abs().max().item():.4g} \""""
c = src.count(old)
assert c == 1, c
open(p, 'w').write(src.replace(old, new))
print("WG-PATCHED")
PYEOF
sudo -n docker exec c610-m3-boot python3 -c "import ast; ast.parse(open('$C').read()); print('SYNTAX_OK')"