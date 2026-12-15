#!/usr/bin/env bash
# cp-tp4 campaign RE-RUN on the frozen tag tree v2026.12.10-shim-v3-m10-cptp4
# (lever md5 425aded77e6087fb03a168381390bd6b). N independent unprofiled
# observes through the campaign observe script (same sanity gates: bitwise vs
# eager, votes match, 32 tok / 31 steps x 4 ranks). Diagnostic/characterization
# only: each run's ##autohelix value is recorded verbatim; nothing here edits
# the lever tree, the baseline, or the ledger. Result -> Lustre suite dir.
#
# Usage: tests/m9tp4_rerun.sh <label> <N>
set -u
source /private/zenghua/worktrees-xstream-20261207/env_v3.sh
export M9_IC_GEMM=1 PYTHONUNBUFFERED=1
W=/private/zenghua/worktrees-xstream-20261207/shim-v3
SUITE=$W/leg-campaign/cp-tp4
LABEL=${1:-rerun}
N=${2:-5}
D=$SUITE/reruns/$LABEL
mkdir -p "$D"
cd "$W" || exit 1
EXPECT=425aded77e6087fb03a168381390bd6b
MD5=$(md5sum vendored_vllm/m9_tp4_captured.py | cut -d' ' -f1)
echo "tree md5 $MD5 (expect $EXPECT)" | tee "$D/summary.txt"
[ "$MD5" = "$EXPECT" ] || { echo "ABORT: tree is not the frozen tag tree" | tee -a "$D/summary.txt"; exit 2; }
: > "$D/values.txt"
for i in $(seq 1 "$N"); do
  if ht-smi 2>/dev/null | sed -n '/Process:/,$p' | grep -Eq '^\|\s*[0-9]+\s'; then
    echo "run $i: GPU_BUSY, wait 60s"; sleep 60
  fi
  T0=$(date +%s)
  OUT=$(bash tests/m9tp4_observe.sh 2>&1); RC=$?
  V=$(echo "$OUT" | sed -n 's/.*##autohelix\[cp_tp4_decode_ms_tok=\([0-9.]*\)\].*/\1/p' | tail -1)
  G=$(echo "$OUT" | sed -n 's/^diag_graphs_live=//p')
  P=$(echo "$OUT" | sed -n 's/^diag_step_p50_per_rank=//p')
  M=$(echo "$OUT" | sed -n 's/^diag_captured_md5=//p')
  J=$(echo "$OUT" | sed -n 's/^diag_json=//p')
  echo "run $i rc=$RC value=${V:-NA} wall=$(( $(date +%s) - T0 ))s graphs=$G p50_per_rank=$P md5=$M json=$J" | tee -a "$D/summary.txt"
  [ $RC -eq 0 ] && [ -n "$V" ] && echo "$V" >> "$D/values.txt"
  sleep 5
done
/opt/conda/bin/python - "$D" "$LABEL" "$EXPECT" <<'PYEOF'
import json, os, sys, statistics as st
D, label, md5 = sys.argv[1], sys.argv[2], sys.argv[3]
v = [float(x) for x in open(os.path.join(D, "values.txt")).read().split()] if os.path.exists(os.path.join(D, "values.txt")) else []
res = {"campaign": "cp-tp4-profile-8b", "kind": "rerun-characterization", "label": label,
       "tag": "v2026.12.10-shim-v3-m10-cptp4", "lever_md5": md5, "metric": "cp_tp4_decode_ms_tok",
       "goal": "<= 33.79", "baseline_pinned": 154.6394, "iter1": 65.6867, "iter2_gate": 22.36,
       "n_ok": len(v), "values": v}
if v:
    s = sorted(v)
    res.update(min=round(min(v), 4), median=round(st.median(v), 4), mean=round(st.mean(v), 4),
               max=round(max(v), 4), stdev=round(st.pstdev(v), 4) if len(v) > 1 else 0.0,
               goal_met_every_run=all(x <= 33.79 for x in v),
               spread_pct=round(100.0 * (max(v) - min(v)) / min(v), 2))
json.dump(res, open(os.path.join(D, "rerun_result.json"), "w"), indent=1)
print("RERUN_RESULT", json.dumps({k: res[k] for k in res if k != "values"}))
PYEOF
echo "RERUN_DONE $D" | tee -a "$D/summary.txt"
