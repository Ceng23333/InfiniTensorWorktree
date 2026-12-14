#!/bin/bash
# Extend the FF_DBG_ATTN hook: gathered-KV + attention-out stats per layer.
set -e
FX=/home/admin01/workspace_c610/shim-freeze-20261214
C=$FX/refined/repo/vendored_vllm/vllm_compat_il.py
python3 - "$C" <<'PYEOF'
import sys
p = sys.argv[1]
src = open(p).read()
old = """            kh = pool_k[table].reshape(-1, self.num_kv_heads, self.head_dim)
            vh = pool_v[table].reshape(-1, self.num_kv_heads, self.head_dim)
            if _dbg:
                print(f"[ff-attn] L{self.layer_idx} gather DONE "
                      f"rows={kh.shape[0]}", flush=True)"""
new = """            kh = pool_k[table].reshape(-1, self.num_kv_heads, self.head_dim)
            vh = pool_v[table].reshape(-1, self.num_kv_heads, self.head_dim)
            if _dbg:
                _kf = kh.float()
                _vf = vh.float()
                print(f"[ff-attn] L{self.layer_idx} gather DONE "
                      f"rows={kh.shape[0]} kh_absmax={_kf.abs().max().item():.4g} "
                      f"kh_std={_kf.std().item():.4g} "
                      f"vh_absmax={_vf.abs().max().item():.4g}", flush=True)"""
c1 = src.count(old)
assert c1 == 1, c1
src = src.replace(old, new)
old2 = """            out = _scores_out(qt.view(T, self.num_heads, self.head_dim),
                              kh, vh, T, ctx["t0"], self.num_heads,
                              self.num_kv_heads, self.head_dim, self.scaling)"""
new2 = """            out = _scores_out(qt.view(T, self.num_heads, self.head_dim),
                              kh, vh, T, ctx["t0"], self.num_heads,
                              self.num_kv_heads, self.head_dim, self.scaling)
            if _dbg:
                _of = out.float()
                print(f"[ff-attn] L{self.layer_idx} OUT absmax={_of.abs().max().item():.4g} "
                      f"std={_of.std().item():.4g}", flush=True)"""
c2 = src.count(old2)
assert c2 == 1, c2
src = src.replace(old2, new2)
open(p, 'w').write(src)
print("FFDBG-EXT-PATCHED")
PYEOF
sudo -n docker exec c610-m3-boot python3 -c "import ast; ast.parse(open('/fx/refined/repo/vendored_vllm/vllm_compat_il.py').read()); print('SYNTAX_OK')"