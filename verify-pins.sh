#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
. ./MANIFEST
check_pin() {
    local parent=$1 path=$2 sha=$3 tree=$4
    test "$(git -C "$parent" rev-parse "HEAD:$path")" = "$sha"
    test "$(git -C "$parent/$path" rev-parse HEAD)" = "$sha"
    test "$(git -C "$parent/$path" rev-parse 'HEAD^{tree}')" = "$tree"
    echo "OK $parent/$path $sha"
}
check_pin . InfiniLM "$IL_SHA" "$IL_TREE"
check_pin . InfiniCore "$IC_SHA" "$IC_TREE"
check_pin InfiniLM third_party/InfiniCore "$IC_SHA" "$IC_TREE"
for core in InfiniCore InfiniLM/third_party/InfiniCore; do
    check_pin "$core" submodules/InfiniRT "$RT_SHA" "$RT_TREE"
    check_pin "$core" submodules/InfiniOps "$OPS_SHA" "$OPS_TREE"
    check_pin "$core" submodules/InfiniCCL "$CCL_SHA" "$CCL_TREE"
done
