#!/bin/bash
# GG-M3 io-length ladder — (128/512/1024/2048-in) x (128/512/1024-out),
# 3 tool-routed observes per cell (the GG-M2 G-E trio protocol, instrumented
# into artifacts/gg/ladder_<date>/rows.jsonl), GENERIC arm; two eager-control
# cross-checks at the end (canonical cell + the old coverage-cliff cell).
# Host-exclusive per observe: the cell driver's preflight is fail-closed.
set -u
S=/private/zenghua/worktrees-xstream-20261207/shim-v3
D128=/private/zenghua/evaldata/gsm8k200/default_test.jsonl
D512=/private/zenghua/evaldata/gsm8k200-ctx512/default_test.jsonl
D1K=/private/zenghua/evaldata/gsm8k200-ctx1k/default_test.jsonl
D2K=/private/zenghua/evaldata/gsm8k200-ctx2k/default_test.jsonl

run () { # in_tag dataset out obs generic capture
  IN=$1; DS=$2; OUT=$3; OBS=$4; GEN=$5; CAP=$6
  echo "=== cell ${IN}in_${OUT}out obs=$OBS generic=$GEN capture=$CAP $(date +%T)"
  GEN_IN_TAG=$IN GEN_DATASET=$DS GEN_OUT=$OUT GEN_OBS=$OBS \
  INFINITORCH_M15_TP_GENERIC=$GEN INFINITORCH_M15_TP_CAPTURE=$CAP \
    bash $S/tests/gg_ladder_observe.sh || echo "CELL_FAIL ${IN}in_${OUT}out obs=$OBS"
}

for out in 128 512 1024; do
  for obs in 1 2 3; do run 128 $D128 $out $obs 1 1; done
done
for out in 128 512 1024; do
  for obs in 1 2 3; do run 512 $D512 $out $obs 1 1; done
done
for out in 128 512 1024; do
  for obs in 1 2 3; do run 1024 $D1K $out $obs 1 1; done
done
for out in 128 512 1024; do
  for obs in 1 2 3; do run 2048 $D2K $out $obs 1 1; done
done
# eager-control cross-checks (outside the GENERIC trio; honest comparators)
run 128 $D128 128 4 0 0
run 2048 $D2K 512 4 0 0
echo "GG_LADDER_ALL_DONE $(date +%T)"
