#!/bin/bash
# M14 addendum — fill the InfiniLM NATIVE column of the quickstart perf matrix:
# production entry over the 5-cell ladder (fid128 + in2k/in4k x 128/512),
# client-side streaming accounting (leg_stream_probe, the same family as the
# M11 anchors 28.99/27.03). Host-exclusive: preflight pkills + ht-smi check.
set -u
W=/private/zenghua/worktrees-xstream-20261207
S=$W/shim-v3
TAG=native_column_20261212
MDIR=$S/artifacts/m14/$TAG
LDIR=$S/logs/m14/$TAG
mkdir -p "$MDIR" "$LDIR"
PY=/opt/conda/bin/python
ISO=/private/zenghua/worktrees-iso-20261206/dsv4-round27/hybrid-graphfix

export PYTHONPATH=$ISO
export LD_LIBRARY_PATH=$ISO/infinicore/lib:$ISO/infinilm/lib:\
$W/InfiniTensorWorktree-qwen3-235b/build/prefix/lib:\
/opt/hpcc/lib:/opt/hpcc/htshmem/lib:/opt/hpcc/ompi/lib:/opt/htdriver/lib:/opt/conda/lib:${LD_LIBRARY_PATH:-}
export INFINILM_MARS_GEMM_BACKEND=infiniops
export INFINILM_MARS_PAGED_CACHE_BACKEND=native   # F-M9-8a
export HCCL_SOCKET_IFNAME=eth0
export INFINI_MAX_NUM_BATCHED_TOKENS=4096
export INFINI_LONG_PREFILL_THRESHOLD=2048
export HPCC_PATH=/opt/hpcc   # REQUIRED: vllm_mars kernel bridge import fails without it

echo "== preflight $(date +%H:%M:%S)"
pkill -9 -f inference_server.py 2>/dev/null; pkill -9 -f eval_8b_server 2>/dev/null
pkill -9 -f m11_cp_tp4_server 2>/dev/null; pkill -9 -f 'VLLM::' 2>/dev/null; sleep 5
if ht-smi 2>/dev/null | sed -n '/Process:/,$p' | grep -Eq '^\|\s*[0-9]+\s'; then echo "NATIVE_GPU_BUSY"; exit 1; fi
echo "preflight clean"

pkill -9 -f inference_server.py 2>/dev/null; sleep 3
env $PY $ISO/infinilm/server/inference_server.py \
  --model /private/zenghua/Qwen3-8B --device mars --tp 4 \
  --enable-paged-attn --block-size 256 --num-blocks 512 \
  --max-new-tokens 512 --ignore-eos --enable-graph \
  --host 127.0.0.1 --port 8821 > "$LDIR/server.log" 2>&1 &
SPID=$!
READY=0; for i in $(seq 1 360); do
  curl -sf http://127.0.0.1:8821/health >/dev/null 2>&1 && { READY=1; break; }
  kill -0 $SPID 2>/dev/null || break; sleep 5; done
if [ "$READY" != "1" ]; then echo "NATIVE_SERVER_NOT_READY"; tail -30 "$LDIR/server.log" | cut -c1-400; exit 1; fi
sleep 10
echo "server ready $(date +%H:%M:%S)"

collect_tree () { local KIDS; KIDS=$(pgrep -P "$1" 2>/dev/null) || return 0; local k; for k in $KIDS; do echo "$k"; collect_tree "$k"; done; }

D0=/private/zenghua/evaldata/gsm8k200
D2=/private/zenghua/evaldata/gsm8k200-ctx2k
D4=/private/zenghua/evaldata/gsm8k200-ctx4k
FAIL=0
probe () { # cell dataset max_tokens
  local WN=$1 DSET=$2 MT=$3
  echo "=== native $WN (maxtok=$MT) $(date +%H:%M:%S) ==="
  LEG_PROBE_OUT=$MDIR/native_${WN}.json $PY $S/tests/leg_stream_probe.py \
    --port 8821 --model qwen3-8b --leg BPprod_${WN} --max-tokens $MT \
    --dataset $DSET/default_test.jsonl > "$LDIR/${WN}.log" 2>&1
  local RC=$?
  tail -3 "$LDIR/${WN}.log"
  if [ "$RC" != "0" ]; then echo "PROBE_FAIL $WN rc=$RC"; FAIL=1; fi
}
probe fid128   "$D0" 128
probe in2k_128 "$D2" 128
probe in2k_512 "$D2" 512
probe in4k_128 "$D4" 128
probe in4k_512 "$D4" 512

TREE=$(collect_tree $SPID); kill $SPID 2>/dev/null; sleep 8; kill -9 $SPID 2>/dev/null; for c in $TREE; do kill -9 $c 2>/dev/null; done
pkill -9 -f inference_server.py 2>/dev/null
echo "== column done rc=$FAIL $(date +%H:%M:%S)"
$PY - "$MDIR" <<'PYEOF'
import json, glob, sys
for f in sorted(glob.glob(sys.argv[1] + "/native_*.json")):
    d = json.load(open(f))
    print(f.split("native_")[1].replace(".json", ""), "p50=", d.get("decode_ms_per_tok_p50"),
          "reqs=", d.get("requests"), "err=", d.get("errors"), "tok=", d.get("total_tokens"))
PYEOF
exit $FAIL
