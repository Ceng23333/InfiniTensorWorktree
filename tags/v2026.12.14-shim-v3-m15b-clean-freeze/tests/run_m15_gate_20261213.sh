#!/bin/bash
set -u
set -o pipefail
# M15 GATE DRIVER — tests/run_m15_gate_20261213.sh (W5 of
# PLAN-M15-il-provider-ruleset-20261212.md, v5).
#
# This run stages **G-0 ruleset bench** (W1+W2, pre-engine) formally:
#   G-0a  ruleset first-break 0.6B (vllm_compat_il vs real v3, bitwise)
#   G-0b  provider prototype 8B TP1 (V ruleset / H HF-bound, fiducials)
# G-0 PASS -> marker logs/m15/M15_RULESET_DONE (S3 exit criterion).
#
# The hosted stages (G-A/G-B), the campaign rerun (G-R) and the stretch
# columns (G-E/G-F) are added to this driver when W0 sign-off + W3 (the
# C++ InfiniTorchModelProvider hook) land — the current hard blocker.
# Host tj-112. Measured phases are host-exclusive: fail-closed preflight.
W=/private/zenghua/worktrees-xstream-20261207
S=$W/shim-v3
TAG=m15_il_provider_gate_20261213
MDIR=$S/artifacts/m15/$TAG
LDIR=$S/logs/m15/$TAG
mkdir -p "$MDIR" "$LDIR"
PY=/opt/conda/bin/python
QREPO=$W/InfiniTensorWorktree-qwen3-235b
source $W/env_v3.sh >/dev/null 2>&1 || true
export PYTHONPATH=$S:$S/tests:${PYTHONPATH:-}
export LD_LIBRARY_PATH=$QREPO/InfiniLM/python/infinicore/lib:$QREPO/InfiniLM/python/infinilm/lib:$QREPO/build/prefix/lib:/opt/hpcc/lib:/opt/hpcc/htshmem/lib:/opt/hpcc/ompi/lib:/opt/htdriver/lib:/opt/conda/lib:${LD_LIBRARY_PATH:-}
export INFINILM_MARS_GEMM_BACKEND=infiniops
export INFINILM_MARS_PAGED_CACHE_BACKEND=native   # F-M9-8a: REQUIRED for paged
export HCCL_SOCKET_IFNAME=eth0
export INFINITORCH_NI_LEDGER=$MDIR/m15_ni_ledger.jsonl
: > "$INFINITORCH_NI_LEDGER"
cd $S

echo "== preflight $(date +%H:%M:%S)"
pkill -9 -f m11_cp_tp4_server 2>/dev/null; pkill -9 -f eval_8b_server 2>/dev/null
pkill -9 -f inference_server.py 2>/dev/null; pkill -9 -f 'VLLM::' 2>/dev/null
sleep 5
BUSY=1
for i in $(seq 1 12); do
  if ! ht-smi 2>/dev/null | sed -n '/Process:/,$p' | grep -Eq '^\|\s*[0-9]+\s'; then BUSY=0; break; fi
  sleep 15
done
[ "$BUSY" = "0" ] || { echo "M15_GPU_BUSY"; ht-smi | tail -14; exit 1; }
echo "preflight clean"

VERDICTS=""

# ================= G-0 ruleset bench (W1+W2, pre-engine) ====================
echo "=== G-0a ruleset first-break 0.6B $(date +%H:%M:%S) ==="
if $PY tests/m15_ruleset_first_break.py \
     --json-out "$MDIR/g_0_first_break_0p6b.json" 2>&1 | tee "$LDIR/g_0a.log"; then
  VERDICTS="$VERDICTS G0a=PASS"; G0A=0
else
  VERDICTS="$VERDICTS G0a=FAIL"; G0A=1
fi

echo "=== G-0b provider prototype 8B TP1 (V ruleset / H HF-bound) $(date +%H:%M:%S) ==="
if $PY tests/m15_provider_proto.py \
     --json-out "$MDIR/proto_fiducial.json" 2>&1 | tee "$LDIR/g_0b.log"; then
  VERDICTS="$VERDICTS G0b=PASS"; G0B=0
else
  VERDICTS="$VERDICTS G0b=FAIL"; G0B=1
fi

# ============================ verdict =======================================
echo "verdicts:$VERDICTS"
if [ "$G0A" = "0" ] && [ "$G0B" = "0" ]; then
  printf '{"g_0_first_break":"PASS","g_0_proto_fiducial":"PASS","verdict":"PASS"}\n' \
    > "$MDIR/gate_result.json"
  touch logs/m15/M15_RULESET_DONE
  echo "M15_IL_PROVIDER_GATE_G0_DONE rc=0 $(date +%T)"; exit 0
else
  printf '{"g_0_first_break":"%s","g_0_proto_fiducial":"%s","verdict":"FAIL"}\n' \
    "$([ "$G0A" = 0 ] && echo PASS || echo FAIL)" \
    "$([ "$G0B" = 0 ] && echo PASS || echo FAIL)" > "$MDIR/gate_result.json"
  echo "M15_IL_PROVIDER_GATE_FAILED rc=1"; exit 1
fi
