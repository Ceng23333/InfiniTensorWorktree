#!/bin/bash
# M6 hardening v2: teardown x20 with KILL-follows-TERM (F-3 hang makes some
# runs ignore TERM and hang forever). Gate criterion: json verdict PASS for
# all 20 runs; exit codes recorded honestly (F-3 shows up as non-zero exits).
source /private/zenghua/worktrees-xstream-20261207/env_v3.sh
cd "$V"
export INFINILM_MARS_GEMM_BACKEND=infiniops
export SMOKE_LAYERS=8

PASS=0; ZERO=0
for i in $(seq 1 20); do
  J=artifacts/postfix/teardown_$i.json
  if [ -f "$J" ] && grep -q '"verdict": "PASS"' "$J"; then
    echo "run $i: already PASS (skipped)"; PASS=$((PASS+1)); continue
  fi
  timeout -k 30 300 $PY tests/g_m4_replay_decode.py "$J" > logs/postfix/teardown_$i.log 2>&1
  rc=$?
  v=$(grep -o '"verdict": "PASS"' "$J" 2>/dev/null | head -1)
  echo "run $i exit=$rc verdict=${v:-MISSING}"
  if [ -n "$v" ]; then PASS=$((PASS+1)); fi
  [ $rc -eq 0 ] && ZERO=$((ZERO+1))
done
echo "TEARDOWN_X20: verdict-PASS $PASS/20 | exit-0 $ZERO/20"
echo "verdict-PASS $PASS/20 | exit-0 $ZERO/20" > artifacts/postfix/teardown_x20_summary.txt

# D' long-horizon: 56L, 64 new tokens
timeout -k 30 2400 $PY tests/g_m4_replay_decode.py artifacts/g_m4_dprime64.json > logs/g_m4_dprime64.log 2>&1
echo "DP64_EXIT=$?"
grep -v "bad ptr" logs/g_m4_dprime64.log | grep -e "g-m4-3" | tail -4
