#!/bin/bash
# cp-tp4 lever apply / revert (operator tooling; the scope check itself is the
# C1 constraint in tests/m9tp4_constraint.sh). Install this file twice:
#   tests/m9tp4_apply.sh  <iter> <relpath-under-shim-v3>   (staged file: $SUITE/iters/<iter>/<basename>)
#   tests/m9tp4_revert.sh <iter> <relpath-under-shim-v3>
# Both overwrite the worktree file IN PLACE (cat >), preserving owner/mode.
W=/private/zenghua/worktrees-xstream-20261207/shim-v3
SUITE=$W/leg-campaign/cp-tp4
MODE=$(basename "$0" | sed -E 's/^m9tp4_(apply|revert)\.sh$/\1/')
IT=$1; REL=$2
[ -z "$IT" ] || [ -z "$REL" ] && { echo "usage: $0 <iter> <relpath>"; exit 2; }
case "$REL" in vendored_vllm/m9_tp4_captured.py|vendored_vllm/m9_tp4_model.py) ;; *) echo "REFUSED: $REL is outside scope.editable"; exit 2 ;; esac
B=$(basename "$REL")
D=$SUITE/iters/$IT; mkdir -p "$D"
case "$MODE" in
apply)
  [ -f "$D/$B" ] || { echo "APPLY_FAIL staged file missing: $D/$B"; exit 2; }
  if [ ! -f "$D/$B.pre" ]; then cat "$W/$REL" > "$D/$B.pre"; fi
  echo "pre  md5 $(md5sum < "$W/$REL")  ($REL)"
  cat "$D/$B" > "$W/$REL"
  echo "post md5 $(md5sum < "$W/$REL")  ($REL)";;
revert)
  [ -f "$D/$B.pre" ] || { echo "REVERT_FAIL no pre snapshot: $D/$B.pre"; exit 2; }
  cat "$D/$B.pre" > "$W/$REL"
  echo "reverted $REL -> pre md5 $(md5sum < "$W/$REL")";;
esac
