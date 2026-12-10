#!/bin/bash
# Full regression suite on the FIXED shim-v3 tree (post rope-order/norm/sync fixes)
source /private/zenghua/worktrees-xstream-20261207/env_v3.sh
cd "$V"
export INFINILM_MARS_GEMM_BACKEND=infiniops
A=artifacts/postfix
L=logs/postfix
mkdir -p "$L"
run() {
  local name="$1"; shift
  echo "=== $name ==="
  timeout 1200 "$PY" "$@" > "$L/$name.log" 2>&1
  local rc=$?
  echo "$name EXIT=$rc"
  grep -v "bad ptr" "$L/$name.log" | tail -2
  echo ""
}
run selftest        /tmp/run_selftest.py
run m1_functional   tests/g_m1_functional.py     "$A/g_m1_functional.json"
run m1_race         tests/g_m1_race.py           "$A/g_m1_race.json"
run m1_lifetime     tests/g_m1_lifetime.py       "$A/g_m1_lifetime.json"
run m1_scope        tests/g_m1_scope.py          "$A/g_m1_scope.json"
run m1_capture      tests/g_m1_capture_probe.py  "$A/g_m1_capture_probe.json"
run m1_selftest_gate tests/gate_b_reference.py --help 2>/dev/null || true
run gateb_fp32      tests/gate_b_shim_v3.py refs/gate_b_tiny.pt eager fp32  "$A/gate_b_fp32.json"
run gateb_bf16      tests/gate_b_shim_v3.py refs/gate_b_tiny.pt eager bf16  "$A/gate_b_bf16.json"
run m4_oracle       tests/g_m4_capture_oracle.py "$A/g_m4_capture_oracle.json"
run m4_lifecycle    tests/g_m4_lifecycle.py      "$A/g_m4_lifecycle.json"
run m3_arena        tests/g_m3_arena_lifetime.py "$A/g_m3_arena_lifetime.json"
run m3_allocfree    tests/g_m3_alloc_free.py     "$A/g_m3_alloc_free.json"
run m3_static       tests/g_m3_static_parity.py  "$A/g_m3_static_parity.json"
echo "=== SUITE DONE ==="
for f in "$A"/*.json; do
  echo "--- $f"
  grep -o '"verdict"[^,}]*' "$f" | head -1
  grep -o '"pass"[^,}]*' "$f" | head -1
done
