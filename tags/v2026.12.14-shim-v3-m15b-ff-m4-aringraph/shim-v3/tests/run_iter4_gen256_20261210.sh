#!/bin/bash
set -u
# iter-4 (L-lockstepspan) G3 cell: gen256, timeout 3000s, row -> ladder jsonl.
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
echo "=== iter-4 gen256 (max_new=256, timeout=3000s) $(date +%H:%M:%S) ==="
OUT=$MDIR/CP_TP4_gen256_iter4.json
LOG=$W/logs/m9/matrix_tp4_ladder/CP_TP4_gen256_iter4.log
timeout 3000 $PY tests/m9tp4_runner.py --model "$MODEL" --max-new 256 \
  --json "$OUT" --label "ladder_iter4_gen256" > "$LOG" 2>&1
RC=$?
echo "iter-4 gen256 runner rc=$RC"
$PY - "$OUT" "$RC" "$RES" <<'PYEOF'
import json,sys,os
out,rc,res=sys.argv[1],int(sys.argv[2]),sys.argv[3]
def p50(v):
    s=sorted(v); return s[len(s)//2] if s else None
if rc!=0 or not os.path.exists(out):
    open(res,"a").write(json.dumps({"leg":"CP","tp":4,"workload":"gen256","max_new":256,"runner_fail":True,"rc":rc,"note":"iter-4 L-lockstepspan tree 96191792"})+"\n")
    print("ROW: gen256 FAILED rc=%d"%rc); sys.exit(0)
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
     "note":"iter-4 L-lockstepspan tree 96191792 (fresh span pools + sampled validation + per-span rank barriers); FROZEN-TREE CAP: MAXLEN=512 KV positions"}
open(res,"a").write(json.dumps(row)+"\n")
print("ROW:",json.dumps(row))
PYEOF
grep -E "L-lockstepspan" "$LOG" | head -12
echo "ITER4_GEN256_DONE $(date +%H:%M:%S)"
