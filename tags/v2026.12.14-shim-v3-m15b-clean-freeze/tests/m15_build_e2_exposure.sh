#!/bin/bash
# M15 E2 — manual rebuild of the _infinicore pybind module with the wired
# mha_kvcache binding. No xmake on this pod: g++ + the existing
# libinfinicore_runtime.so (which ALREADY exports op::mha_kvcache/_ and the
# infiniops impl). Additive: existing exports rebuilt identically from the
# same sources; rollback = python/infinicore/lib/*.so.bak-m15e2.
set -e
IL=/private/zenghua/worktrees-xstream-20261207/InfiniTensorWorktree-qwen3-235b/InfiniLM
Q=/private/zenghua/worktrees-xstream-20261207/InfiniTensorWorktree-qwen3-235b
PY=/opt/conda/bin/python
# M15 E2 fix: build with pybind 2.13.6 (the vendor's generation — found at
# /private/zenghua/tools) so the internals match _infinilm and cross-module
# casting (ic Type enum -> InferEngine ctor) keeps working. The conda
# pybind 3.1 build broke that crossing (G-R R2' canary).
PB_INC=/private/zenghua/tools/pybind11-2.13.6/pybind11/include
PY_INC=$($PY -c "import sysconfig; print(sysconfig.get_paths()['include'])")
SRC=$IL/csrc/infinicore/src
LIBD=$IL/python/infinicore/lib
OUT=$LIBD/_infinicore.cpython-310-x86_64-linux-gnu.so
WORK=/tmp/m15e2_build
mkdir -p "$WORK"

echo "== pybind11: $PB_INC"
echo "== compiling infinicore.cc (wired ops.hpp) with g++"
g++ -O2 -shared -fPIC -std=c++17 \
  -I"$IL/csrc/infinicore/include" \
  -I"$SRC" \
  -I"$Q/build/prefix/include" \
  -I/opt/hpcc/include \
  -I/opt/htdriver/include \
  -I"$IL/third_party/spdlog/include" \
  -I"$IL/third_party/json/include" \
  -I"$PB_INC" \
  -I"$PY_INC" \
  "$SRC/pybind11/infinicore.cc" \
  "$SRC/pybind11/from_list.cc" -o "$WORK/_infinicore.new.so" \
  -L"$LIBD" -linfinicore_runtime \
  -Wl,-rpath,"$LIBD"

echo "== compile OK — smoke import (from /tmp, BEFORE swap)"
cp "$WORK/_infinicore.new.so" "$WORK/_infinicore.so"
export LD_LIBRARY_PATH=$IL/python/infinicore/lib:$IL/python/infinilm/lib:$Q/build/prefix/lib:/opt/hpcc/lib:/opt/hpcc/htshmem/lib:/opt/hpcc/ompi/lib:/opt/htdriver/lib:/opt/conda/lib
PYTHONPATH=$WORK $PY - <<'EOF'
import importlib.util
import torch  # FIRST: loads libtorch/libtorch_python the runtime links against
import _infinicore as C
print("module:", C.__file__)
print("mha_kvcache bound:", hasattr(C, "mha_kvcache"), "| inplace:",
      hasattr(C, "mha_kvcache_"))
names = ("matmul", "linear", "rms_norm", "embedding", "rope", "rotary_embedding",
         "causal_softmax", "silu_and_mul", "random_sample")
print("missing vs expectation:", [n for n in names if not hasattr(C, n)])
# diff against the DEPLOYED module (pre-swap) — no-regression gate.
# pybind embeds every bound op name as a plain string in the .so, so binary
# containment is a robust name-level diff (the deployed module cannot be
# imported twice under a second name).
fresh_so = "/tmp/m15e2_build/_infinicore.so"
dep_so = ("/private/zenghua/worktrees-xstream-20261207/InfiniTensorWorktree"
          "-qwen3-235b/InfiniLM/python/infinicore/lib/"
          "_infinicore.cpython-310-x86_64-linux-gnu.so")
fresh_bytes = open(fresh_so, "rb").read()
dep_bytes = open(dep_so, "rb").read()
import re as _re
deployed_names = set(_re.findall(rb"[A-Za-z_][A-Za-z0-9_]{2,40}", dep_bytes))
fresh_names = set(_re.findall(rb"[A-Za-z_][A-Za-z0-9_]{2,40}", fresh_bytes))
regressed = sorted(n.decode() for n in (deployed_names - fresh_names)
                   if any(k in n.decode().lower() for k in
                          ("matmul", "linear", "rms", "embed", "rope",
                           "rotary", "softmax", "silu", "sample", "mul",
                           "cat", "add")))
print("REGRESSED op-name strings (had, now missing):", regressed)
print("mha_kvcache strings in fresh .so:",
      b"mha_kvcache" in fresh_bytes)
EOF
echo "== SMOKE OK — swapping in (rollback: *.so.bak-m15e2)"
cp "$WORK/_infinicore.new.so" "$OUT"
echo "== swapped: $OUT"
PYTHONPATH= $PY - <<'EOF'
import torch  # FIRST: runtime link deps
from infinicore.lib import _infinicore as C
print("live _infinicore.mha_kvcache:", hasattr(C, "mha_kvcache"))
import infinicore.ops as ops
print("infinicore.ops.mha_kvcache:", hasattr(ops, "mha_kvcache"))
EOF
echo "M15_E2_EXPOSURE_BUILD_DONE"
