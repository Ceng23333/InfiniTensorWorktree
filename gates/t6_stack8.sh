#!/bin/bash
# Build the InfiniRT -> InfiniOps -> InfiniCCL stack on metax-8 into build/prefix-arm64 (the lost INFINI_ROOT).
# Gotchas from the metax-9 campaign encoded explicitly. Runs INSIDE qwen3-gates. Idempotent: skips a stage whose lib exists.
set -euo pipefail
export XMAKE_ROOT=y
export HPCC_PATH=/opt/hpcc-3.7.0
export CUDA_PATH=$HPCC_PATH CUDA_HOME=$HPCC_PATH
export PATH=$HPCC_PATH/bin:$HPCC_PATH/htgpu_llvm/bin:$PATH
export LD_LIBRARY_PATH=$HPCC_PATH/lib:/opt/conda/lib:$LD_LIBRARY_PATH
WT=/workspace/worktree; IC=$WT/InfiniCore/submodules
PFX=$WT/build/prefix-arm64; BLD=$WT/build
mkdir -p $PFX $BLD
echo "=== $(date '+%F %T') stack build start ==="
# (a) nlohmann_json: InfiniOps wants >=3.12.0 via CONFIG, else FetchContent from GitHub (blocked here). conda has 3.11.3
#     (API-compatible for InfiniOps' usage) -> a version-override shim (t6_jsonshim8.sh) satisfies find_package offline.
JSON_DIR=/workspace/worktree/build/nlohmann_json-shim/share/cmake/nlohmann_json
[ -f $JSON_DIR/nlohmann_jsonConfig.cmake ] || { echo "json shim missing — run t6_jsonshim8.sh first"; exit 2; }
echo "nlohmann_json: shim ($JSON_DIR) -> conda 3.11.3"
# toolchain: the Mars wrapper is htcc (clang) via the cu-bridge; find what the image provides
CCXX=$(ls $HPCC_PATH/bin/htcc $HPCC_PATH/htgpu_llvm/bin/clang++ $HPCC_PATH/tools/cu-bridge/bin/htcc 2>/dev/null | head -1 || true)
echo "mars C++ compiler: ${CCXX:-/usr/bin/g++}"
stage() { # name src extra-cmake-args... ; builds into build/<name>-arm64, installs into $PFX (lib/ or lib64/)
  local name=$1 src=$2; shift 2
  local have; have=$(find $PFX -maxdepth 2 -name "lib${name}.so" 2>/dev/null | head -1 || true)
  if [ -n "$have" ]; then echo "--- $name: already installed ($have)"; return; fi
  echo "--- $(date '+%T') configure $name"
  cmake -S $src -B $BLD/${name}-arm64 -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=$PFX -DCMAKE_PREFIX_PATH=$PFX \
    -DWITH_CPU=ON -DWITH_MARS=ON -DWITH_NVIDIA=OFF -DWITH_METAX=OFF -DAUTO_DETECT_DEVICES=OFF \
    -DINFINI_RT_ROOT=$PFX -DCMAKE_MODULE_PATH=$PFX/lib/cmake \
    -DNLOHMANN_JSON_SOURCE_DIR=/opt/conda/include \
    ${JSON_DIR:+-Dnlohmann_json_DIR=$JSON_DIR} \
    -DBUILD_EXAMPLES=OFF -DINFINI_RT_BUILD_TESTING=OFF -DINFINI_OPS_BUILD_DOCS=OFF \
    "$@" 2>&1 | tail -25
  echo "--- $(date '+%T') build $name (nproc=$(nproc))"
  cmake --build $BLD/${name}-arm64 --parallel $(nproc) 2>&1 | grep -E 'error|Error|FAILED|warning: unknown|Linking|\.so' | grep -vE 'warning' | tail -25
  echo "--- $(date '+%T') install $name"
  cmake --install $BLD/${name}-arm64 2>&1 | tail -3
  find $PFX -maxdepth 2 -name "lib${name}.so" -exec ls -la {} \; 2>/dev/null | awk '{print $5, $9}' || true
}
stage infiniRT $IC/InfiniRT
stage infiniops $IC/InfiniOps -DWITH_LINKED=ON -DWITH_TORCH=ON -DPython_EXECUTABLE=/opt/conda/bin/python -Dpybind11_DIR=/opt/conda/lib/python3.10/site-packages/pybind11/share/cmake/pybind11 -DGENERATE_OPERATOR_CALL_INSTANTIATIONS=ON
stage infiniccl $IC/InfiniCCL -DWITH_HCCL=ON -DWITH_NCCL=OFF -DWITH_OMPI=OFF -DWITH_MPICH=OFF
echo "=== prefix contents ==="; ls $PFX/lib*/ | tr '\n' ' '; echo; ls $PFX/include | head -12 | tr '\n' ' '; echo
echo "=== $(date '+%F %T') stack build done ==="
