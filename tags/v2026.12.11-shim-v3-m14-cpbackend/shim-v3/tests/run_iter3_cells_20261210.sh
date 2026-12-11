#!/bin/bash
set -u
# iter-3 (L-spanpool) G3 cells: gen64 + gen256 on the 221d2092 tree.
# Rows appended to the ladder jsonl in the campaign schema (notes carry the
# iter-3 tree md5 so mixed-tree provenance is explicit).
source /private/zenghua/worktrees-xstream-20261207/env_v3.sh
export M9_IC_GEMM=1
export PYTHONUNBUFFERED=1
PY=/opt/conda/bin/python
W=/private/zenghua/worktrees-xstream-20261207/shim-v3
MDIR=$W/artifacts/m9/matrix_tp4_ladder_20261210
RES=$MDIR/matrix_tp4_ladder.jsonl
MODEL=/private/zenghua/Qwen3-8B
cd "$W"
pkill -9 -f 'tests/m9tp4_runner\.py' 2>/dev/null; sleep 2
for spec in "gen64:64:1500" "gen256:256:3000"; do
  WN=${spec%%:*}; REST=${spec#*:}; MN=${REST%%:*}; TMO=${REST##*:}
  echo "=== iter-3 $WN (max_new=$MN, timeout=${TMO}s) $(date +%H:%M:%S) ==="
  OUT=$MDIR/CP_TP4_${WN}_iter3.json
  LOG=$W/logs/m9/matrix_tp4_ladder/CP_TP4_${WN}_iter3.log
  timeout $TMO $PY tests/m9tp4_runner.py --model "$MODEL" --max-new "$MN" \
    --json "$OUT" --label "ladder_iter3_${WN}" > "$LOG" 2>&1
  RC=$?
  echo "iter-3 $WN runner rc=$RC"
  $PY - "$WN" "$MN" "$RC" "$OUT" "$RES" <<'PYEOF'
import json,sys,os
wn,mn,rc,out,res=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),sys.argv[4],sys.argv[5]
def p50(v):
    s=sorted(v); return s[len(s)//2] if s else None
if rc!=0 or not os.path.exists(out):
    open(res,"a").write(json.dumps({"leg":"CP","tp":4,"workload":wn,"max_new":mn,"runner_fail":True,"rc":rc,"note":"iter-3 L-spanpool tree 221d2092"})+"\n")
    print("ROW: %s FAILED rc=%d"%(wn,rc)); sys.exit(0)
d=json.load(open(out))
steps=d.get("cap_step_ms") or [[],[],[],[]]
checks={"runner_ok":bool(d.get("ok")),"bitwise_vs_eager":d.get("bitwise_vs_eager") is True,
        "votes_match":d.get("votes_match_across_ranks") is True,
        "ntok":len(d.get("cap_tokens",[]))==mn,
        "steps":len(steps)==4 and all(len(s)==mn-1 for s in steps)}
row={"leg":"CP","tp":4,"workload":wn,"harness":"m9_tp4_captured_runner","max_new":mn,
     "prompt_tokens":len(d.get("prompt_ids",[])),
     "decode_p50":p50(steps[0]) if checks["steps"] else None,
     "eager_step_p50":p50((d.get("eager_step_ms") or [[None]])[0]),
     "bitwise_vs_eager":d.get("bitwise_vs_eager"),"votes_match":d.get("votes_match_across_ranks"),
     "first_divergence_vs_hf":d.get("first_divergence_vs_hf"),
     "captured_md5":d.get("src",{}).get("md5",{}).get("vendored_vllm/m9_tp4_captured.py"),
     "sanity":all(checks.values()),"checks":checks,"obs_json":out,
     "note":"iter-3 L-spanpool tree 221d2092 (fresh span pools + sampled validation); FROZEN-TREE CAP: MAXLEN=512 KV positions"}
open(res,"a").write(json.dumps(row)+"\n")
print("ROW:",json.dumps(row))
PYEOF
done
grep -E "L-spanpool" logs/m9/matrix_tp4_ladder/CP_TP4_gen256_iter3.log | head -8
echo "ITER3_CELLS_DONE $(date +%H:%M:%S)"
