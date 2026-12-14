#!/bin/bash
# P6 port patch: env-selected device type in shim_engine.py (C610 copy ONLY).
# Frozen publish tree untouched; recorded diff lands in tree/patches/.
set -e
FX=/home/admin01/workspace_c610/shim-freeze-20261214
cd $FX/tree
if [ -f shim_engine.py.orig-c610 ]; then echo "already patched (orig present)"; exit 0; fi
cp shim_engine.py shim_engine.py.orig-c610
python3 - <<'PYEOF'
p = "/home/admin01/workspace_c610/shim-freeze-20261214/tree/shim_engine.py"
src = open(p).read()
anchor = '_DEV = int(os.environ.get("INFINITORCH_M15_DEV", "0"))'
assert src.count(anchor) == 1
src = src.replace(anchor, anchor +
    '\n_DEV_TYPE = os.environ.get("INFINITORCH_DEVICE_TYPE", "mars")'
    '  # C610 port P6: device type env-selected (qy on C610)')
reps = [
    ('_ic.context.set_device(_ic.device("mars", card))',
     '_ic.context.set_device(_ic.device(_DEV_TYPE, card))', 1),
    ('card=mars:{card}', 'card={_DEV_TYPE}:{card}', 2),
    ('_ic.context.set_device(_ic.device("mars", _DEV))',
     '_ic.context.set_device(_ic.device(_DEV_TYPE, _DEV))', 1),
    ('for mars:{_DEV}', 'for {_DEV_TYPE}:{_DEV}', 1),
]
for old, new, n in reps:
    c = src.count(old)
    assert c == n, (old, c, n)
    src = src.replace(old, new)
open(p, "w").write(src)
print("P6 patch applied: 5 sites, env INFINITORCH_DEVICE_TYPE (default mars)")
PYEOF
mkdir -p patches
diff -u shim_engine.py.orig-c610 shim_engine.py > patches/c610-port-shim_engine.diff || true
echo "--- residual mars mentions (expect comment + default only) ---"
grep -n "mars" shim_engine.py | grep -v "orig-c610" || true
md5sum shim_engine.py shim_engine.py.orig-c610
echo P6_PATCH_DONE
