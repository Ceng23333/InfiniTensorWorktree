#!/usr/bin/env bash
# CP TP=4 leg campaign HARD CONSTRAINTS (AutoHelix constraint phase,
# campaign cp-tp4-profile-8b). Three modes:
#
#   tests/m9tp4_constraint.sh baseline            # BEFORE iter 1 (pre-lever tree):
#                                                 # record reference greedy streams
#   tests/m9tp4_constraint.sh manifest <iter>     # BEFORE the lever edit: md5
#                                                 # manifest of executed code
#   tests/m9tp4_constraint.sh run <iter>          # AFTER the lever edit: C1..C3
#
#   C1 scope      : manifest diff vs <iter> pre-manifest ⊆ scope.editable
#                   (vendored_vllm/m9_tp4_captured.py, vendored_vllm/m9_tp4_model.py)
#   C2 parity     : INDEPENDENT workload (alt prompt, 64 greedy tokens):
#                   runner rc 0, captured == TP4-eager bitwise, votes match
#                   across ranks, 64 tokens, token stream IDENTICAL to the
#                   pre-lever reference stream, HF-divergence class unchanged
#   C3 tree sanity: campaign tooling itself unchanged (observe/constraint/runner md5s
#                   == pre-iter values)
# Exit 0 iff all constraints pass. Records under $SUITE/constraints/<iter>/.
set -u
source /private/zenghua/worktrees-xstream-20261207/env_v3.sh
export M9_IC_GEMM=1
export PYTHONUNBUFFERED=1
W=/private/zenghua/worktrees-xstream-20261207/shim-v3
SUITE=$W/leg-campaign/cp-tp4
PY=/opt/conda/bin/python
MODEL=${M9TP4_MODEL:-/private/zenghua/Qwen3-8B}
ALT_PROMPT="Explain in one short paragraph why the sky is blue."
ALT_N=64
SCOPE_RE='^(vendored_vllm/m9_tp4_captured\.py|vendored_vllm/m9_tp4_model\.py)$'
TOOLING="tests/m9tp4_runner.py tests/m9tp4_observe.sh tests/m9tp4_constraint.sh tests/m9ccl.py tests/m9_tp4_captured_runner.py"
cd "$W" || exit 1
MODE=${1:-}
ITER=${2:-}

manifest () {  # md5 of every top-level py/sh in vendored_vllm + tests
  ( find vendored_vllm tests -maxdepth 1 -type f \( -name '*.py' -o -name '*.sh' \) | LC_ALL=C sort | xargs md5sum ) 2>/dev/null
}

gpu_free () {
  ! ht-smi 2>/dev/null | sed -n '/Process:/,$p' | grep -Eq '^\|\s*[0-9]+\s'
}

RC_RUN=0
run_parity () {  # $1 out json, $2 log ; result in RC_RUN
  local out=$1 log=$2
  pkill -9 -f 'tests/m9tp4_runner\.py' 2>/dev/null; sleep 2
  if ! gpu_free; then echo "CONSTRAINT_GPU_BUSY"; RC_RUN=97; return; fi
  timeout 1500 $PY tests/m9tp4_runner.py --model "$MODEL" --max-new $ALT_N \
    --prompt "$ALT_PROMPT" --json "$out" --label "constraint-$ITER" > "$log" 2>&1
  RC_RUN=$?
}

case "$MODE" in
baseline)
  mkdir -p "$SUITE/constraints/reference"
  OUT=$SUITE/constraints/reference/parity_alt.json
  LOG=$SUITE/constraints/reference/parity_alt.log
  run_parity "$OUT" "$LOG"; rc=$RC_RUN
  $PY - "$OUT" "$rc" "$SUITE/constraints/reference/reference_tokens.json" <<'PYEOF'
import json, os, sys
out, rc, refp = sys.argv[1], int(sys.argv[2]), sys.argv[3]
if rc != 0 or not os.path.exists(out):
    print("REFERENCE_RUN_FAIL rc=%d" % rc); sys.exit(1)
d = json.load(open(out))
ok = (d.get("bitwise_vs_eager") is True and d.get("votes_match_across_ranks") is True
      and len(d["cap_tokens"]) == d["max_new"])
ref = {"workload": {"prompt": d["prompt"], "max_new": d["max_new"]},
       "cap_tokens": d["cap_tokens"], "eager_tokens": d["eager_tokens"],
       "first_divergence_vs_hf": d.get("first_divergence_vs_hf"),
       "captured_md5": d["src"]["md5"]["vendored_vllm/m9_tp4_captured.py"],
       "bitwise_vs_eager": d.get("bitwise_vs_eager"),
       "votes_match_across_ranks": d.get("votes_match_across_ranks")}
json.dump(ref, open(refp, "w"), indent=1)
print("reference stream: n=%d bitwise=%s votes_match=%s div_hf=%s md5=%s"
      % (len(ref["cap_tokens"]), ref["bitwise_vs_eager"],
         ref["votes_match_across_ranks"], ref["first_divergence_vs_hf"],
         ref["captured_md5"]))
sys.exit(0 if ok else 1)
PYEOF
  exit $?
  ;;

manifest)
  [ -z "$ITER" ] && { echo "usage: $0 manifest <iter>"; exit 2; }
  D=$SUITE/constraints/$ITER; mkdir -p "$D"
  manifest > "$D/manifest_pre.md5"
  ( cd "$W" && md5sum $TOOLING ) > "$D/tooling_pre.md5"
  wc -l "$D/manifest_pre.md5" "$D/tooling_pre.md5"
  ;;

run)
  [ -z "$ITER" ] && { echo "usage: $0 run <iter>"; exit 2; }
  D=$SUITE/constraints/$ITER; mkdir -p "$D"
  FAIL=0
  # ---- C1 scope -----------------------------------------------------------
  manifest > "$D/manifest_post.md5"
  CHANGED=$(diff "$D/manifest_pre.md5" "$D/manifest_post.md5" | grep -E '^[<>]' | awk '{print $3}' | sort -u)
  echo "$CHANGED" > "$D/changed_files.txt"
  OUTSCOPE=$(echo "$CHANGED" | grep -Ev "$SCOPE_RE" | grep -v '^$' || true)
  if [ -n "$OUTSCOPE" ]; then
    echo "C1_SCOPE_FAIL out-of-scope changes:"; echo "$OUTSCOPE"; FAIL=1
  else
    echo "C1_SCOPE_PASS changed=[$(echo "$CHANGED" | tr '\n' ' ')]"
  fi
  # ---- C2 parity (independent workload) ------------------------------------
  OUT=$D/parity_alt.json; LOG=$D/parity_alt.log
  run_parity "$OUT" "$LOG"; rc=$RC_RUN
  echo $rc > "$D/parity_rc"
  $PY - "$OUT" "$rc" "$SUITE/constraints/reference/reference_tokens.json" <<'PYEOF'
import json, os, sys
out, rc, refp = sys.argv[1], int(sys.argv[2]), sys.argv[3]
if rc != 0 or not os.path.exists(out):
    print("C2_PARITY_FAIL runner rc=%d" % rc); sys.exit(1)
d = json.load(open(out)); ref = json.load(open(refp))
c = {"bitwise_vs_eager": d.get("bitwise_vs_eager") is True,
     "votes_match": d.get("votes_match_across_ranks") is True,
     "ntok": len(d["cap_tokens"]) == d["max_new"],
     "stream_identical": d["cap_tokens"] == ref["cap_tokens"],
     "hf_div_class": d.get("first_divergence_vs_hf") == ref["first_divergence_vs_hf"]}
if not all(c.values()):
    print("C2_PARITY_FAIL", json.dumps(c), "div=%s" % d.get("first_divergence_vs_eager"))
    sys.exit(1)
print("C2_PARITY_PASS bitwise votes ntok stream_identical(%d) hf_div=%s"
      % (len(d["cap_tokens"]), d.get("first_divergence_vs_hf")))
PYEOF
  [ $? -ne 0 ] && FAIL=1
  # ---- C3 tooling sanity ----------------------------------------------------
  ( cd "$W" && md5sum $TOOLING ) > "$D/tooling_post.md5"
  if ! diff -q "$D/tooling_pre.md5" "$D/tooling_post.md5" >/dev/null; then
    echo "C3_TOOLING_FAIL campaign tooling changed during the iter"; FAIL=1
  else
    echo "C3_TOOLING_PASS"
  fi
  echo "CONSTRAINT_VERDICT $([ $FAIL -eq 0 ] && echo PASS || echo FAIL) iter=$ITER"
  [ $FAIL -eq 0 ] && exit 0 || exit 1
  ;;
*) echo "usage: $0 baseline | manifest <iter> | run <iter>"; exit 2 ;;
esac
