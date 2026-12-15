#!/bin/bash
# cp-tp4 campaign DIAGNOSTIC launcher (profiled / diagnostic runs; never gates).
#   tests/m9tp4_diag.sh <label> <pin:0|1> <timing:0|1> <max-new> [extra runner args...]
# Writes $SUITE/probes/<label>.json + .log
source /private/zenghua/worktrees-xstream-20261207/env_v3.sh
export M9_IC_GEMM=1
export PYTHONUNBUFFERED=1
W=/private/zenghua/worktrees-xstream-20261207/shim-v3
SUITE=$W/leg-campaign/cp-tp4
PY=/opt/conda/bin/python
L=$1; export M9TP4_PIN=$2 M9TP4_TIMING=$3; N=$4; shift 4
mkdir -p "$SUITE/probes"
cd "$W" || exit 1
pkill -9 -f 'tests/m9tp4_runner\.py' 2>/dev/null; sleep 2
T0=$(date +%s)
timeout 1500 $PY tests/m9tp4_runner.py --model "${M9TP4_MODEL:-/private/zenghua/Qwen3-8B}" \
  --max-new "$N" --json "$SUITE/probes/$L.json" --label "$L" "$@" > "$SUITE/probes/$L.log" 2>&1
RC=$?
echo "diag $L rc=$RC wall=$(( $(date +%s) - T0 ))s pin=$M9TP4_PIN timing=$M9TP4_TIMING max_new=$N"
grep -E 'graphs live|step ms p50|first divergence' "$SUITE/probes/$L.log" | cut -c1-260
$PY tests/m9tp4_phases.py "$SUITE/probes/$L.json"
exit $RC
