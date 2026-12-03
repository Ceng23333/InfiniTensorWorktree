#!/bin/bash
# Lever 1b — HCCL transport matrix (env-only), host-direct on tj-189, GPUs 4-7. Logs: logs/t6-hccl-transport/<label>.log
# Guard: refuse while a harness/spawn/repro is live on the node (F10). Fixed store port. Never kill during ctx creation.
source /root/zenghua/qwen3-transfer/worktree/gates/gate_env.sh
L=$G/logs/t6-hccl-transport; mkdir -p "$L"
if pgrep -af 'test_infer|multiprocessing.spawn|t6_hccl_graph_repro|inference_server.py' | grep -q .; then
  echo "BUSY: harness/spawn/repro/server live — not starting."; pgrep -af 'test_infer|spawn|repro|inference_server' | cut -c1-120; exit 3
fi
export HPCC_VISIBLE_DEVICES=${GPUS:-4,5,6,7} CUDA_VISIBLE_DEVICES=${GPUS:-4,5,6,7}
export UID_BYTES=$(grep -oE 'define INFINICCL_UNIQUE_ID_BYTES [0-9]+' "$INFINI_ROOT/include/infiniccl/comm.h" | awk '{print $3}')
echo "UID_BYTES=${UID_BYTES:-?} time $(date '+%F %T')"
run() {  # $1 = label; rest = KEY=VAL env pairs
  local label=$1; shift
  env "$@" HCCL_DEBUG=INFO timeout "${TMO:-300}" "$PY" "$G/ccl_bench_fixedport.py" > "$L/$label.log" 2>&1
  local rc=$?
  sleep 3
  printf '%-14s rc=%s  ' "$label" "$rc"
  grep -aE '^[[:space:]]*[0-9]+[[:space:]]+[0-9]+KB' "$L/$label.log" | head -1 | awk '{printf "4KB=%sus  ", $3}'
  grep -aoE 'localSize [0-9]+|directLinkGroup [0-9]+|totalGpu [0-9]+|Using network [A-Za-z]+|Using [A-Za-z0-9]+ [Tt]ransport|via [A-Za-z]+|peer -?[0-9]+|transport[^,]{0,30}' "$L/$label.log" | sort | uniq -c | sort -rn | head -6 | awk '{$1=$1};1' | tr '\n' ';'; echo
  grep -aiE 'trap|error|fail' "$L/$label.log" | grep -viE 'HCCL_DEBUG|WARN|error_rate' | head -2 | cut -c1-160
}
ONLY=${ONLY:-baseline topodump hostid cliqueignore shm p2p_pix p2p_sys intranet netdisintra}
for v in $ONLY; do
  case $v in
    baseline)      run baseline ;;
    topodump)      run topodump      HCCL_TOPO_DUMP_FILE=/tmp/hccl_topo HCCL_TOPO_DUMP_FILE_RANK=0 ;;
    hostid)        run hostid        HCCL_HOSTID=tj189-local ;;
    cliqueignore)  run cliqueignore  HCCL_CLIQUE_IGNORE_TOPO=1 ;;
    shm)           run shm           HCCL_SHM_DISABLE=0 ;;
    p2p_pix)       run p2p_pix       HCCL_P2P_LEVEL=PIX ;;
    p2p_sys)       run p2p_sys       HCCL_P2P_LEVEL=SYS ;;
    intranet)      run intranet      HCCL_ENABLE_INTRANET=1 ;;
    netdisintra)   run netdisintra   HCCL_NET_DISABLE_INTRA=1 ;;
  esac
done
echo "=== topo dump ==="; ls -la /tmp/hccl_topo* 2>/dev/null | head -3; head -c 1500 "$(ls /tmp/hccl_topo* 2>/dev/null | head -1)" 2>/dev/null | cut -c1-160
echo "=== baseline: locality / topology lines ==="; grep -aiE 'local|clique|host|topo|transport|socket|p2p|shm|directLink|peer' "$L/baseline.log" 2>/dev/null | head -14 | cut -c1-170
echo "=== time === $(date '+%F %T')"
