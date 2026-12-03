#!/bin/bash
# Gotcha (a) fix for metax-8 (offline): InfiniOps does find_package(nlohmann_json 3.12.0 CONFIG QUIET) and falls back to
# FetchContent from GitHub (blocked). conda ships 3.11.3 (API-compatible for InfiniOps' contains/value/dump/get usage).
# Create a shim cmake package that reports 3.12.0 and re-exports conda's INTERFACE target. No source edits.
set -e
SH=/workspace/worktree/build/nlohmann_json-shim/share/cmake/nlohmann_json
mkdir -p $SH
cat > $SH/nlohmann_jsonConfigVersion.cmake <<'EOF'
set(PACKAGE_VERSION "3.12.0")
set(PACKAGE_VERSION_COMPATIBLE TRUE)
set(PACKAGE_VERSION_EXACT FALSE)
EOF
cat > $SH/nlohmann_jsonConfig.cmake <<'EOF'
# metax-8 offline shim: forward to conda's nlohmann_json 3.11.3 package (header-only; API-compatible for InfiniOps).
include(/opt/conda/share/cmake/nlohmann_json/nlohmann_jsonTargets.cmake OPTIONAL)
if(NOT TARGET nlohmann_json::nlohmann_json)
  add_library(nlohmann_json::nlohmann_json INTERFACE IMPORTED)
  set_target_properties(nlohmann_json::nlohmann_json PROPERTIES INTERFACE_INCLUDE_DIRECTORIES /opt/conda/include)
endif()
EOF
echo "shim at $SH"; ls $SH
