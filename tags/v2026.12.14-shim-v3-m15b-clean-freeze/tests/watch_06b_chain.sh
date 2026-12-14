#!/bin/bash
# Watch for /private/zenghua/Qwen3-0.6B sync completion, then run the
# single-card full-64L validation chain before any parallel work.
source /private/zenghua/worktrees-xstream-20261207/env_v3.sh
cd "$V"
export INFINILM_MARS_GEMM_BACKEND=infiniops
export QWEN32B_DIR=/private/zenghua/Qwen3-0.6B
D=/private/zenghua/Qwen3-0.6B

# --- wait for sync: dir exists, weights present, size stable 2x60s ---
echo "[watch] waiting for $D ..."
stable=0; prev=-1
for i in $(seq 1 480); do   # up to 8 h, 60 s cadence
  if [ -d "$D" ]; then
    cfg=$([ -f "$D/config.json" ] && echo 1 || echo 0)
    w=0
    [ -f "$D/model.safetensors" ] && w=1
    [ -f "$D/model.safetensors.index.json" ] && w=1
    cur=$(du -sb "$D" 2>/dev/null | cut -f1)
    echo "[watch] poll $i: cfg=$cfg weights=$w size=$cur"
    if [ "$cfg" = "1" ] && [ "$w" = "1" ] && [ -n "$cur" ] && [ "$cur" = "$prev" ]; then
      stable=$((stable+1))
    else
      stable=0
    fi
    prev=$cur
    [ "$stable" -ge 2 ] && { echo "[watch] SYNC READY"; break; }
  fi
  sleep 60
done
[ "$stable" -ge 2 ] || { echo "[watch] sync not ready after 8h, abort"; exit 9; }

# --- config sanity: 64 layers expected ---
NL=$(python3 - <<'EOF'
import json
print(json.load(open("/private/zenghua/Qwen3-0.6B/config.json"))["num_hidden_layers"])
EOF
)
echo "[watch] num_hidden_layers=$NL"
export SMOKE_LAYERS=$NL

# --- validation chain, single card ---
run() { local n="$1"; shift; timeout -k 30 1200 "$PY" "$@" > "logs/postfix/${n}.log" 2>&1; echo "$n EXIT=$?"; grep -v "bad ptr" "logs/postfix/${n}.log" | tail -2; }

run s64_selftest /tmp/run_selftest.py
run s64_replay   tests/g_m4_replay_decode.py artifacts/postfix/s64_replay.json
run s64_gate_a   tests/gate_a_entry_v3.py    artifacts/postfix/s64_gate_a.json
echo "=== 0.6B CHAIN DONE ==="
for f in artifacts/postfix/s64_*.json; do
  echo "--- $f"; grep -o '"verdict": "[A-Z]*"' "$f" | head -1
done
