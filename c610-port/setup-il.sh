#!/bin/bash
# C610 port assembly: freeze IL tree + qy-built _infinicore graft.
# Recorded substitution: native .so files come from the C610 unified-20261117
# build root (py312, Denglin qy); python layer from the freeze vendored IL
# (IL_TREE 62db3a86... = Nov-25 base + 9 campaign patches).
set -e
FX=/home/admin01/workspace_c610/shim-freeze-20261214
UNI_INFC=/home/admin01/workspace_c610/repro-minicpm5-16a3/InfiniTensorWorktree-unified-20261117/InfiniLM/python/infinicore/lib
cd "$FX"
mkdir -p tree/InfiniLM
tar -xf il-tree-m15b.tar -C tree/InfiniLM
echo "--- IL tree extracted; grafting qy native build ---"
cp -v "$UNI_INFC/_infinicore.cpython-312-x86_64-linux-gnu.so" tree/InfiniLM/python/infinicore/lib/
cp -v "$UNI_INFC/libinfinicore_runtime.so" tree/InfiniLM/python/infinicore/lib/
# Recorded substitution (C610 port): the freeze wrapper's device table expects
# _infinicore.Device.Type.MARS which the qy build does not expose. Set the
# mars-era wrapper aside; `infinicore` resolves from the unified-20261117
# tree (matches the qy .so), `infinilm` (shim server + 9 patches) stays
# from the freeze tree.
if [ -d tree/InfiniLM/python/infinicore ] && [ ! -d tree/InfiniLM/python/infinicore.mars-era-src ]; then
  mv tree/InfiniLM/python/infinicore tree/InfiniLM/python/infinicore.mars-era-src
  echo "set aside: tree/InfiniLM/python/infinicore -> infinicore.mars-era-src"
fi
ls -la tree/InfiniLM/python/infinicore/lib/ | head
echo "--- server entry present? ---"
ls tree/InfiniLM/python/infinilm/server/inference_server.py
echo SETUP_IL_DONE
