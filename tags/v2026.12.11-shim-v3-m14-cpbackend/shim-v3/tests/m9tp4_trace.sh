#!/bin/bash
# cp-tp4 campaign hcTracer capture (PROFILED / diagnostic; never a gate input).
#   tests/m9tp4_trace.sh <label> <max-new> [pin:0|1]
# Wraps the campaign runner in hcTracer -t api,stream (V-trace vertex analog of
# the CP-leg campaign). Output: $SUITE/profile/traces/<label>-<ts>/raw/tp4-*.json
# + runner.json (native tids + epoch-ns window bounds for the window cut).
source /private/zenghua/worktrees-xstream-20261207/env_v3.sh
export M9_IC_GEMM=1
export PYTHONUNBUFFERED=1
W=/private/zenghua/worktrees-xstream-20261207/shim-v3
SUITE=$W/leg-campaign/cp-tp4
PY=/opt/conda/bin/python
L=$1; N=$2; PIN=${3:-0}
TR=$SUITE/profile/traces/$L-$(date +%Y%m%d%H%M%S)
mkdir -p "$TR"
cd "$TR" || exit 1
export M9TP4_PIN=$PIN M9TP4_TIMING=0 PYTHONFAULTHANDLER=1
TYPES=${M9TP4_TRACE_TYPES:-api,stream}
# M9TP4_TRACE_EXTRA: extra runner args (e.g. "--skip-eager": hcTracer segfaults
# on the 4-thread eager reference phase; diagnostic traces skip it)
EXTRA=${M9TP4_TRACE_EXTRA:-}
pkill -9 -f 'tests/m9tp4_runner\.py' 2>/dev/null; sleep 2
if ! ht-smi 2>/dev/null | sed -n '/Process:/,$p' | grep -Eq '^\|\s*[0-9]+\s'; then :; else
  echo "TRACE_GPU_BUSY"; ht-smi 2>/dev/null | tail -12; exit 97
fi
T0=$(date +%s)
timeout 1800 /opt/hpcc-3.9.0/bin/hcTracer -t "$TYPES" --odname raw --name tp4 \
  "$PY" "$W/tests/m9tp4_runner.py" --model "${M9TP4_MODEL:-/private/zenghua/Qwen3-8B}" \
  --max-new "$N" --skip-hf $EXTRA --json "$TR/runner.json" --label "$L" > "$TR/runner.log" 2>&1
RC=$?
echo "trace $L rc=$RC wall=$(( $(date +%s) - T0 ))s dir=$TR pin=$PIN max_new=$N"
ls -la "$TR" "$TR/raw" 2>/dev/null | grep -vE '^total|^d' | cut -c1-140
grep -E 'graphs live|step ms p50|first divergence|Traceback|Error' "$TR/runner.log" | cut -c1-240
exit $RC
