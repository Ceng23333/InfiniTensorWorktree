#!/bin/bash
set -e
FX=/home/admin01/workspace_c610/shim-freeze-20261214
C=$FX/refined/repo/vendored_vllm/vllm_compat_il.py
python3 - "$C" <<'PYEOF'
import sys
p = sys.argv[1]
src = open(p).read()
old = """            if _dbg:
                _kf = kh.float()
                _vf = vh.float()
                print(f"[ff-attn] L{self.layer_idx} gather DONE "
                      f"rows={kh.shape[0]} kh_absmax={_kf.abs().max().item():.4g} "
                      f"kh_std={_kf.std().item():.4g} "
                      f"vh_absmax={_vf.abs().max().item():.4g}", flush=True)"""
new = """            if _dbg:
                _kf = kh.float()
                _vf = vh.float()
                _t16 = int(ctx.get("t0", 0)) + T
                _k16 = _kf[:_t16]
                _v16 = _vf[:_t16]
                _qf = qt.float()
                print(f"[ff-attn] L{self.layer_idx} gather DONE "
                      f"rows={kh.shape[0]} kh16_absmax={_k16.abs().max().item():.4g} "
                      f"kh16_std={_k16.std().item():.4g} "
                      f"vh16_absmax={_v16.abs().max().item():.4g} "
                      f"q_absmax={_qf.abs().max().item():.4g} "
                      f"q_std={_qf.std().item():.4g}", flush=True)"""
c = src.count(old)
assert c == 1, c
open(p, 'w').write(src.replace(old, new))
print("K16-PATCHED")
PYEOF
sudo -n docker exec c610-m3-boot python3 -c "import ast; ast.parse(open('/fx/refined/repo/vendored_vllm/vllm_compat_il.py').read()); print('SYNTAX_OK')"