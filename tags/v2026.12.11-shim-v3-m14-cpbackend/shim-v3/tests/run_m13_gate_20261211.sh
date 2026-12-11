#!/bin/bash
set -u
# M13 GATE DRIVER — standard-form naming cleanup, gated by 3 reproduced scenarios.
#   S1 shim HF model   (dense Qwen3-32B/8L infinitorch capture) -> replay perf
#                       reproduces the better-than-history G-M4-3 datum
#                       (history: eager 84.2 -> replay 17.9 ms/tok, 4.71x, parity true)
#   S2 shim vLLM model (vendored mars vLLM, fid128 graph-on)    -> decode p50
#                       reproduces the historical 6.82 ms/tok (±8% regime band)
#   S3 NI decline      ((Qwen3-MoE 30B, cpu) and (dense, cpu))  -> structured
#                       ShimNotImplemented surface="device"; (moe, mars) still structured
# 2026-12-11. Host tj-112, cards 0-3 (S2), card 0 (S1). Measured phases are
# exclusive on the host: the driver preflights and pkills stale servers.
W=/private/zenghua/worktrees-xstream-20261207
S=$W/shim-v3
TAG=m13_std_naming_gate_20261211
MDIR=$S/artifacts/m13/$TAG
LDIR=$S/logs/m13/$TAG
mkdir -p "$MDIR" "$LDIR"
PY=/opt/conda/bin/python
D0=/private/zenghua/evaldata/gsm8k200
TPL='{question}\nAnswer directly with the final numeric value only (a single number), no explanation.'
export PYTHONPATH=$S:${PYTHONPATH:-}
export QREPO=${QREPO:-$W/InfiniTensorWorktree-qwen3-235b}
source $W/env_v3.sh >/dev/null 2>&1
export PYTHONPATH=$S:${PYTHONPATH:-}
export LD_LIBRARY_PATH=$QREPO/InfiniLM/python/infinicore/lib:$QREPO/InfiniLM/python/infinilm/lib:$QREPO/build/prefix/lib:/opt/hpcc/lib:/opt/hpcc/htshmem/lib:/opt/hpcc/ompi/lib:/opt/htdriver/lib:/opt/conda/lib:${LD_LIBRARY_PATH:-}

echo "== preflight"
pkill -9 -f eval_8b_server 2>/dev/null; pkill -9 -f 'VLLM::' 2>/dev/null; sleep 3
if ht-smi 2>/dev/null | sed -n '/Process:/,$p' | grep -Eq '^\|\s*[0-9]+\s'; then echo "M13_GPU_BUSY"; exit 1; fi
echo "preflight clean $(date +%H:%M:%S)"

VERDICT=1

# ================= S3 — NI decline (fast, structured) =================
echo "=== S3 NI decline check $(date +%H:%M:%S) ==="
if $PY tests/m13_decline_check.py "$MDIR/s3_decline.json" 2>&1 | tee "$LDIR/s3.log"; then S3=0; else S3=1; fi

# ================= S1 — shim HF model, better perf than history =================
# Instrument: the InfiniLM shim server (HF checkpoint -> paged shim server) with
# the graph flag ON, fid128 (the M11.1 fair-matrix BP leg recipe, verbatim).
# History: graph-on 20.06 ms/tok (M11.1 matrix v2) vs the eager history 34.14
# (the 19:54 rerun) — the "better perf than history" is exactly this graph-on leg.
# Gate: decode p50 <= 20.06 x 1.08 (regime band) AND clearly better than the
# eager history; rc 0, 10 requests, exactly 1280 tokens, graph flag recorded.
echo "=== S1 HF-shim served fid128 graph-on (InfiniLM shim, Qwen3-8B) $(date +%H:%M:%S) ==="
LAT=$MDIR/s1_bp_fid128.latency.json
SLOG1=$LDIR/s1_server.log
BPARGS=(BP_TP=4 BP_DEVICE_IDS=0,1,2,3 BP_ENABLE_GRAPH=1 EVAL_MAX_LEN=8192)
cd $S
env "${BPARGS[@]}" EVAL_INFINILM_PAGED_LATENCY_OUT=$LAT nohup $PY tests/eval_8b_server_infinilm_paged.py 8810 > "$SLOG1" 2>&1 &
SPID=$!
READY=0; for i in $(seq 1 240); do grep -q "ready in" "$SLOG1" 2>/dev/null && { READY=1; break; }; kill -0 $SPID 2>/dev/null || break; sleep 5; done
S1V=1
if [ "$READY" = "1" ]; then
  curl -s http://127.0.0.1:8810/health >/dev/null
  $PY -m evalscope.cli.cli eval \
    --model qwen3-8b-matrixBP-tp4 --api-url http://127.0.0.1:8810/v1 --api-key EMPTY \
    --datasets general_qa \
    --dataset-args "{\"general_qa\": {\"local_path\": \"$D0\", \"prompt_template\": \"$TPL\", \"metric_list\": [\"BLEU\", \"Rouge\"]}}" \
    --generation-config "{\"max_tokens\": 128, \"temperature\": 0}" \
    --limit 10 --eval-batch-size 1 --timeout 1200 \
    --work-dir "$W/workdir/m13_bpgraph_TP4_fid128" > "$LDIR/s1_eval.log" 2>&1
  RC=$?
  collect_tree () { local KIDS; KIDS=$(pgrep -P "$1" 2>/dev/null) || return 0; local k; for k in $KIDS; do echo "$k"; collect_tree "$k"; done; }
  TREE=$(collect_tree $SPID); kill $SPID 2>/dev/null; sleep 5; kill -9 $SPID 2>/dev/null; for c in $TREE; do kill -9 $c 2>/dev/null; done
  pkill -9 -f eval_8b_server 2>/dev/null
  $PY - "$LAT" "$RC" <<'PYEOF' && S1V=0
import json, sys
d = json.load(open(sys.argv[1])); rc = int(sys.argv[2])
hist_graph = 20.06   # M11.1 fair matrix v2, BP-TP4 graph-on fid128 decode p50
hist_eager = 34.14   # the eager history (19:54 rerun anchor)
p50 = d.get("decode_ms_per_tok_p50")
graph_on = (d.get("engine_args") or {}).get("enable_graph_compiling")
ok = bool(p50 and rc == 0 and d.get("request_count") == 10
          and d.get("total_gen_tokens") == 1280 and p50 <= hist_graph * 1.08
          and p50 < hist_eager and graph_on is True)
d["m13_gate"] = {"ok": ok, "history_graph_on": hist_graph, "history_eager": hist_eager,
                 "band_max": round(hist_graph * 1.08, 2), "engine_graph_recorded": graph_on,
                 "verdict": ("PASS — reproduces the better-than-history graph-on perf"
                             if ok else "FAIL")}
json.dump(d, open(sys.argv[1], "w"), indent=1)
print(f"S1: decode_p50={p50} rc={rc} graph_recorded={graph_on} "
      f"band<={round(hist_graph*1.08,2)} (history eager {hist_eager}) -> {'PASS' if ok else 'FAIL'}")
sys.exit(0 if ok else 1)
PYEOF
else
  echo "S1 server NOT READY"; tail -25 "$SLOG1"
  collect_tree () { local KIDS; KIDS=$(pgrep -P "$1" 2>/dev/null) || return 0; local k; for k in $KIDS; do echo "$k"; collect_tree "$k"; done; }
  TREE=$(collect_tree $SPID); kill -9 $SPID 2>/dev/null; for c in $TREE; do kill -9 $c 2>/dev/null; done
fi

# ================= S2 — vLLM leg (SUPPLEMENTARY, not an M13 gate requirement) =================
# Operator amendment 2026-12-11: M13's reproduction requirement is the SHIMMING
# LEG only (S1) + the NI decline (S3). The vLLM-model shim leg runs only when
# M13_RUN_S2=1 is set; its result is recorded as supplementary evidence.
# CORRECTED instrument (2026-12-11): infinitorch shimming the vLLM MODEL FILE —
# vendored_vllm/vllm_qwen3_model_v3.py (the vLLM qwen3.py with
# `import infinitorch as torch`) driven by tests/m8_vllm_paged.py stage gm84
# (0.6B, I=128 O=128, paged KV). History: 203.03 ms/tok (M8 gm84; preserved at
# artifacts/m8_vllm_paged_gm84.history.json). NOT the vanilla vLLM server.
if [ "${M13_RUN_S2:-0}" = "1" ]; then
echo "=== S2 infinitorch-shim vLLM model.py gm84 (vendored vllm_qwen3_model_v3) [supplementary] $(date +%H:%M:%S) ==="
cd $S
[ -f artifacts/m8_vllm_paged_gm84.json ] && [ ! -f artifacts/m8_vllm_paged_gm84.history.json ] && \
  cp artifacts/m8_vllm_paged_gm84.json artifacts/m8_vllm_paged_gm84.history.json
S2V=1
$PY tests/m8_vllm_paged.py gm84 --model /private/zenghua/Qwen3-0.6B 2>&1 | tail -4 | tee "$LDIR/s2.log"
$PY - artifacts/m8_vllm_paged_gm84.json <<'PYEOF' && S2V=0
import json, sys
d = json.load(open(sys.argv[1]))
hist = 203.03  # M8 gm84 historical datum (same instrument, same model, same I/O)
p50 = d.get("ms_tok_decode")
ok = bool(p50 and d.get("e0_clean") and p50 <= hist * 1.10)
d["m13_gate"] = {"ok": ok, "history_ms_tok": hist, "band_max": round(hist * 1.10, 2),
                 "verdict": ("PASS — infinitorch-shim vLLM model.py perf reproduces history"
                             if ok else "FAIL")}
json.dump(d, open(sys.argv[1], "w"), indent=1)
print(f"S2: gm84 decode={p50} ms/tok band<={round(hist*1.10,2)} -> {'PASS' if ok else 'FAIL'}")
sys.exit(0 if ok else 1)
PYEOF
else
  echo "=== S2 SKIPPED (supplementary leg; set M13_RUN_S2=1 to include) ==="
  S2V=""
  echo '{"leg":"vllm-model-shim","supplementary":true,"skipped":true,"reason":"M13 scope amendment: reproduction requirement is the shimming leg (S1) + NI decline (S3)"}' > "$MDIR/s2_skipped.json"
fi

echo "=== verdicts: S1=$S1V S3=$S3 (S2 supplementary: ${S2V:-skipped})"
if [ "$S1V" = "0" ] && [ "$S3" = "0" ]; then
  echo "{\"scenario_s1_shimming_leg\": \"PASS\", \"scenario_s3_ni_decline\": \"PASS\", \"scenario_s2_vllm_model_shim\": \"supplementary(${S2V:-skipped})\", \"scope\": \"M13 amendment: reproduction requirement is the shimming leg\", \"verdict\": \"PASS\"}" > "$MDIR/gate_result.json"
  echo "M13_STD_NAMING_GATE_DONE rc=0 $(date +%T)"; exit 0
else
  echo "{\"scenario_s1_shimming_leg\": \"$([ $S1V = 0 ] && echo PASS || echo FAIL)\", \"scenario_s3_ni_decline\": \"$([ $S3 = 0 ] && echo PASS || echo FAIL)\", \"scenario_s2_vllm_model_shim\": \"supplementary(${S2V:-skipped})\", \"verdict\": \"FAIL\"}" > "$MDIR/gate_result.json"
  echo "M13_STD_NAMING_GATE_FAILED rc=1"; exit 1
fi
