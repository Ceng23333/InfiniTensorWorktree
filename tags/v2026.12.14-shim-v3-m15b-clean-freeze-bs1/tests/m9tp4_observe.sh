#!/usr/bin/env bash
# CP TP=4 leg campaign OBSERVE (AutoHelix soft-harness, campaign cp-tp4-profile-8b).
#
# Runs the campaign runner (tests/m9tp4_runner.py = canonical TP4 captured
# harness + instrumentation only): CapturedTP4, thread per rank on cards 4-7,
# prompt "The capital of France is", 32 greedy tokens, UNPROFILED, and emits
#
#   ##autohelix[cp_tp4_decode_ms_tok=<p50 per-step decode_step wall, rank 0>]
#
# (ms/step, lower is better) + diag_* lines. Sanity gates (fail closed, exit 1):
# runner rc 0, bitwise vs TP4-eager (recomputed in-process), votes match across
# ranks, 32 tokens, 31 timed steps on every rank.
set -u
source /private/zenghua/worktrees-xstream-20261207/env_v3.sh
export M9_IC_GEMM=1
export PYTHONUNBUFFERED=1
W=/private/zenghua/worktrees-xstream-20261207/shim-v3
SUITE=$W/leg-campaign/cp-tp4
PY=/opt/conda/bin/python
MODEL=${M9TP4_MODEL:-/private/zenghua/Qwen3-8B}
mkdir -p "$SUITE/observes"
TS=$(date +%Y%m%d%H%M%S)
OUT=$SUITE/observes/obs_$TS.json
LOG=$SUITE/observes/obs_$TS.log
cd "$W" || exit 1

# ---- takeover discipline: stale campaign harness; fail closed on GPU tenants
pkill -9 -f 'tests/m9tp4_runner\.py' 2>/dev/null; sleep 2
if ht-smi 2>/dev/null | sed -n '/Process:/,$p' | grep -Eq '^\|\s*[0-9]+\s'; then
  echo "OBSERVE_GPU_BUSY"; ht-smi 2>/dev/null | tail -12; exit 1
fi

timeout 1500 $PY tests/m9tp4_runner.py --model "$MODEL" --max-new 32 \
  --json "$OUT" --label observe > "$LOG" 2>&1
RC=$?

$PY - "$OUT" "$RC" <<'PYEOF'
import json, os, sys
out, rc = sys.argv[1], int(sys.argv[2])
if rc != 0 or not os.path.exists(out):
    print("OBSERVE_RUNNER_FAIL rc=%d log=%s" % (rc, out.replace(".json", ".log")))
    sys.exit(1)
d = json.load(open(out))


def p50(v):
    s = sorted(v)
    return s[len(s) // 2] if s else None


steps = d.get("cap_step_ms") or [[], [], [], []]
toks = d.get("cap_tokens", [])
n_exp = d["max_new"]
checks = {
    "runner_ok": bool(d.get("ok")),
    "bitwise_vs_eager": d.get("bitwise_vs_eager") is True,
    "votes_match": d.get("votes_match_across_ranks") is True,
    "ntok": len(toks) == n_exp,
    "steps": len(steps) == 4 and all(len(s) == n_exp - 1 for s in steps),
}
if not all(checks.values()):
    print("OBSERVE_SANITY_FAIL %s div_eager=%s ntok=%d"
          % (json.dumps(checks), d.get("first_divergence_vs_eager"), len(toks)))
    sys.exit(1)
p = p50(steps[0])
print("##autohelix[cp_tp4_decode_ms_tok=%.4f]" % p)
print("diag_harness_cap_ms_tok=%.4f" % d["cap_ms_tok"])
print("diag_eager_step_p50_ms=%.4f" % p50(d["eager_step_ms"][0]))
print("diag_step_p50_per_rank=%s"
      % ",".join("%.3f" % p50(s) for s in steps))
print("diag_step_mean_rank0=%.4f" % (sum(steps[0]) / len(steps[0])))
print("diag_step_min_rank0=%.4f" % min(steps[0]))
print("diag_step_max_rank0=%.4f" % max(steps[0]))
print("diag_graphs_live=%s"
      % "/".join(",".join(map(str, g)) for g in d["graphs_live"]))
print("diag_captured_md5=%s" % d["src"]["md5"]["vendored_vllm/m9_tp4_captured.py"])
print("diag_div_vs_hf=%s" % d.get("first_divergence_vs_hf"))
print("diag_json=%s" % out)
print("READY")
PYEOF
status=$?
[ $status -ne 0 ] && exit 1
exit 0
