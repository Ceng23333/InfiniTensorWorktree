#!/bin/bash
set -e
FX=/home/admin01/workspace_c610/shim-freeze-20261214
C=$FX/refined/repo/vendored_vllm/vllm_compat_il.py
cp $C $C.orig-c610-p20
python3 - "$C" <<'PYEOF'
import sys
p = sys.argv[1]
src = open(p).read()
old = """def from_torch(t):
    if _CAPTURE:
        return _CaptureTensor(t)
    return _from_torch_ic(t)"""
new = """_FT_OWNERS = []


def from_torch(t):
    if _CAPTURE:
        ft = _CaptureTensor(t)
    else:
        ft = _from_torch_ic(t)
    # P20 (2026-12-15): keep the torch tensor ALIVE as long as the facade
    # wrapper is referenced — infinitorch's from_torch wraps the storage
    # without holding the owner, so the wrapper could point at freed and
    # recycled memory (use-after-free -> nondeterministic corruption).
    try:
        ft._torch_owner = t
    except Exception:
        _FT_OWNERS.append(t)
    return ft"""
c = src.count(old)
assert c == 1, c
src = src.replace(old, new)
open(p, "w").write(src)
import ast
ast.parse(open(p).read())
print("P20-PATCHED+SYNTAX_OK")
PYEOF
echo P20-DONE