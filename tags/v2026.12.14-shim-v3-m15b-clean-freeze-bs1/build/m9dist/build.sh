#!/bin/bash
# Build _m9dist (guest pybind transport) into shim-v3/vendored_vllm/lib/.
# Opt-in: does NOT touch the IL tree or build/prefix.
set -e
W=/private/zenghua/worktrees-xstream-20261207
QREPO=$W/InfiniTensorWorktree-qwen3-235b
IL=$QREBO
IL=$QREPO/InfiniLM
V=$W/shim-v3
PY=/opt/conda/bin/python
PB=$($PY -c "import pybind11,sys;print(pybind11.get_include())")
PINC=$($PY -c "import sysconfig;print(sysconfig.get_paths()['include'])")
FP=$(md5sum "$QREPO/build/prefix/lib/libinfiniccl.so" | cut -d' ' -f1)
mkdir -p $V/build/m9dist $V/vendored_vllm/lib
cd $V/build/m9dist
g++ -O2 -shared -std=c++17 -fPIC \
  -I"$PB" -I"$PINC" \
  -I"$IL/csrc/infinicore/include" \
  -I"/private/zenghua/worktrees-xstream-20261207/InfiniTensorWorktree-qwen3-235b/InfiniCore/submodules/InfiniRT/include" \
  -I"$QREPO/build/prefix/include" \
  -I/opt/hpcc-3.9.0/include \
  -DM9DIST_ABI_FP='"'"$FP"'"' \
  _m9dist.cpp \
  -L"$QREPO/build/prefix/lib" -linfiniccl \
  -L"$IL/python/infinicore/lib" -linfinicore_runtime \
  -Wl,-rpath,"$QREPO/build/prefix/lib" \
  -Wl,-rpath,"$IL/python/infinicore/lib" \
  -Wl,-rpath,"\$ORIGIN" \
  -Wl,-rpath,/opt/conda/lib/python3.10/site-packages/torch/lib \
  -L/opt/conda/lib/python3.10/site-packages/torch/lib \
  -o "$V/vendored_vllm/lib/_m9dist.cpython-310-x86_64-linux-gnu.so"
echo "BUILD OK: $V/vendored_vllm/lib/_m9dist.cpython-310-x86_64-linux-gnu.so (fp=$FP)"
