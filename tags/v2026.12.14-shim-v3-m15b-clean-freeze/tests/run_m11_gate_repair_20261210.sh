#!/bin/bash
set -u
# M11 GATE REPAIR + ARMS — chained kick-off after the gen256 ladder cell timed out
# (rc=124 at 1500s; capture-economics at ~260 positions, not a parity failure).
# 1. wait for TP4_LADDER_DONE (ladder campaign owns cards 4-7 until then)
# 2. rerun CP gen256 with timeout 3000s, append row to the ladder jsonl (idempotent:
#    skipped if a sane gen256 row already exists)
# 3. run the M11 A/B arms driver (it re-checks gates G1/G2/G3 itself)
source /private/zenghua/worktrees-xstream-20261207/env_v3.sh
export M9_IC_GEMM=1
export PYTHONUNBUFFERED=1
PY=/opt/conda/bin/python
W=/private/zenghua/worktrees-xstream-20261207/shim-v3
MDIR=$W/artifacts/m9/matrix_tp4_ladder_20261210
RES=$MDIR/matrix_tp4_ladder.jsonl
LADLOG=$W/logs/m9/matrix_tp4_ladder_launcher.log
MODEL=/private/zenghua/Qwen3-8B

# ---- 1. wait for ladder campaign ----
echo "repair waiting for ladder campaign $(date +%H:%M:%S)"
for i in $(seq 1 90); do
  grep -q "TP4_LADDER_DONE" "$LADLOG" 2>/dev/null && break
  sleep 60
done
grep -q "TP4_LADDER_DONE" "$LADLOG" 2>/dev/null || { echo "REPAIR_TIMEOUT ladder not done in 90min"; exit 1; }
echo "ladder done $(date +%H:%M:%S)"

# ---- 2. idempotent gen256 retry ----
NEED=1
if [ -f "$RES" ]; then
  $PY - "$RES" <<'PYEOF' && NEED=0
import json,sys
for l in open(sys.argv[1]):
    r=json.loads(l)
    if r.get("workload")=="gen256" and r.get("sanity") is True and r.get("decode_p50"):
        sys.exit(0)
sys.exit(1)
PYEOF
fi
if [ "$NEED" = "1" ]; then
  echo "=== CP gen256 RETRY (timeout 3000s) $(date +%H:%M:%S) ==="
  pkill -9 -f 'tests/m9tp4_runner\.py' 2>/dev/null; sleep 2
  OUT=$MDIR/CP_TP4_gen256_retry.json
  LOG=$W/logs/m9/matrix_tp4_ladder/CP_TP4_gen256_retry.log
  cd "$W"
  timeout 3000 $PY tests/m9tp4_runner.py --model "$MODEL" --max-new 256 \
    --json "$OUT" --label ladder_gen256_retry > "$LOG" 2>&1
  RC=$?
  echo "gen256 retry rc=$RC"
  $PY - "$OUT" "$RC" "$RES" <<'PYEOF'
import json,sys,os
out,rc,res=sys.argv[1],int(sys.argv[2]),sys.argv[3]
def p50(v):
    s=sorted(v); return s[len(s)//2] if s else None
if rc!=0 or not os.path.exists(out):
    open(res,"a").write(json.dumps({"leg":"CP","tp":4,"workload":"gen256","max_new":256,"runner_fail":True,"rc":rc,"note":"retry timeout 3000s"})+"\n")
    print("ROW: gen256 retry FAILED rc=%d"%rc); sys.exit(0)
d=json.load(open(out))
steps=d.get("cap_step_ms") or [[],[],[],[]]
checks={"runner_ok":bool(d.get("ok")),"bitwise_vs_eager":d.get("bitwise_vs_eager") is True,
        "votes_match":d.get("votes_match_across_ranks") is True,
        "ntok":len(d.get("cap_tokens",[]))==256,
        "steps":len(steps)==4 and all(len(s)==255 for s in steps)}
row={"leg":"CP","tp":4,"workload":"gen256","harness":"m9_tp4_captured_runner","max_new":256,
     "prompt_tokens":len(d.get("prompt_ids",[])),
     "decode_p50":p50(steps[0]) if checks["steps"] else None,
     "eager_step_p50":p50((d.get("eager_step_ms") or [[None]])[0]),
     "bitwise_vs_eager":d.get("bitwise_vs_eager"),"votes_match":d.get("votes_match_across_ranks"),
     "first_divergence_vs_hf":d.get("first_divergence_vs_hf"),
     "captured_md5":d.get("src",{}).get("md5",{}).get("vendored_vllm/m9_tp4_captured.py"),
     "sanity":all(checks.values()),"checks":checks,"obs_json":out,
     "note":"retry after 1500s timeout; FROZEN-TREE CAP: MAXLEN=512 KV positions"}
open(res,"a").write(json.dumps(row)+"\n")
print("ROW:",json.dumps(row))
PYEOF
else
  echo "gen256 already sane — retry skipped"
fi

# ---- 3. M11 A/B arms (script self-gates on G1/G2/G3) ----
cd "$W"
bash tests/run_m11_graphfix_tp4_20261210.sh
echo "M11_CHAIN_EXIT=$?"
