#!/bin/bash
# M15 — rebuild the _infinilm pybind module with the SAME toolchain
# generation as the rebuilt _infinicore (g++ 13 + pybind 2.13.6 headers),
# so cross-module casting (ic device Type enum -> InferEngine ctor)
# works again. Additive-preserving: same vendor sources; rollback
# _infinilm.so.bak-m15e2. Pre-swap smoke constructs the InferEngine
# THROUGH the new module against the deployed _infinicore.
set -e
IL=/private/zenghua/worktrees-xstream-20261207/InfiniTensorWorktree-qwen3-235b/InfiniLM
Q=/private/zenghua/worktrees-xstream-20261207/InfiniTensorWorktree-qwen3-235b
PY=/opt/conda/bin/python
PB_INC=/private/zenghua/tools/pybind11-2.13.6/pybind11/include
PY_INC=$($PY -c "import sysconfig; print(sysconfig.get_paths()['include'])")
LIBD=$IL/python/infinilm/lib
TORCH_LIB=/opt/conda/lib/python3.10/site-packages/torch/lib
OUT=$LIBD/_infinilm.cpython-310-x86_64-linux-gnu.so
WORK=/tmp/m15ilm_build
mkdir -p "$WORK"

echo "== compiling csrc/pybind11/bindings.cc (pybind 2.13, same as _infinicore)"
g++ -O2 -shared -fPIC -std=c++17 \
  -I"$IL/csrc" \
  -I"$IL/csrc/pybind11" \
  -I"$IL/csrc/infinicore/include" \
  -I"$Q/build/prefix/include" \
  -I/opt/hpcc/include \
  -I/opt/htdriver/include \
  -I"$IL/third_party/spdlog/include" \
  -I"$IL/third_party/json/include" \
  -I"$PB_INC" \
  -I"$PY_INC" \
  "$IL/csrc/pybind11/bindings.cc" \
  "$LIBD/_infinilm.cpython-310-x86_64-linux-gnu.so" \
  -o "$WORK/_infinilm.new.so" \
  -L"$LIBD" -L"$IL/python/infinicore/lib" -linfinicore_runtime \
  -L"$TORCH_LIB" -ltorch \
  -Wl,-rpath,"$LIBD:$IL/python/infinicore/lib" 2>&1 | tail -12

echo "== compile OK — pre-swap cross-module smoke"
cp "$WORK/_infinilm.new.so" "$WORK/_infinilm.so"
export LD_LIBRARY_PATH=$IL/python/infinicore/lib:$LIBD:$IL/python/infinilm/lib:$Q/build/prefix/lib:/opt/hpcc/lib:/opt/hpcc/htshmem/lib:/opt/hpcc/ompi/lib:/opt/htdriver/lib:/opt/conda/lib:${LD_LIBRARY_PATH:-}
export HPCC_HOME=/opt/hpcc
PYTHONPATH=/private/zenghua/worktrees-xstream-20261207/shim-v3:$IL/python:/private/zenghua/worktrees-xstream-20261207/shim-v3/tests $PY - <<'EOF'
import sys
import importlib.util
import torch
import infinicore

# load the REBUILT module under the _infinilm name FIRST, so the deployed
# infinilm python binds against it (single registration, same toolchain)
spec = importlib.util.spec_from_file_location(
    "_infinilm", "/tmp/m15ilm_build/_infinilm.so")
new = importlib.util.module_from_spec(spec)
sys.modules["_infinilm"] = new
spec.loader.exec_module(new)
print("new _infinilm loaded; has InferEngine:", hasattr(new, "InferEngine"))

import infinilm  # binds against the loaded (new) module
import infinilm.cache.cache as cc
from infinilm.distributed import DistConfig

dist = DistConfig(4)
paged = cc.PagedKVCacheConfig(num_blocks=8, block_size=256, max_batch_size=1)
# the InferEngine ctor expects the Device-scoped Type registration —
# construct it BY VALUE (the module-level Type instance is a different
# pybind registration and does not convert)
DT = infinicore.lib._infinicore.Device.Type
dev_type = DT(9)
eng = new.InferEngine(
    '{"model_type":"qwen3"}', dist._underlying, dev_type,
    paged, False, "flash-attn", None, False, "async", False)
print("CROSS-MODULE CONSTRUCT OK:", type(eng).__module__, type(eng).__name__)
EOF
echo "== SMOKE OK — swapping in (rollback: _infinilm.so.bak-m15e2)"
cp "$OUT" "$OUT.bak-m15e2" 2>/dev/null || true
cp "$WORK/_infinilm.new.so" "$OUT"
echo "== swapped: $OUT"
PYTHONPATH=$IL/python $PY - <<'EOF'
import torch
from infinilm.llm import AsyncLLMEngine  # deployed path uses the new module
print("M15_INFINILM_REBUILD_OK")
EOF
echo "M15_INFINILM_REBUILD_DONE"
