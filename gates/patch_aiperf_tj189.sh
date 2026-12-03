#!/bin/bash
# Patch aiperf 0.13 in the tj-189 cp312 venv: a local tokenizer directory is already a resolved snapshot.
# (Parallel-decode workers force HF offline mode and reach _resolve_local_snapshot with the raw --tokenizer path;
#  snapshot_download rejects local dirs.) Idempotent. Also stages the local tokenizer copy.
source /root/zenghua/qwen3-transfer/worktree/gates/gate_env.sh
V=/private/zenghua/tools/aiperf-0.13.0-cp312
T=$(ls "$V"/lib/python3.12/site-packages/aiperf/common/tokenizer.py 2>/dev/null)
[ -n "$T" ] || { echo "aiperf tokenizer.py not found under $V"; exit 1; }
if grep -q 'takeover fix' "$T"; then echo "already patched: $T"; else
  cp -n "$T" "$T.orig-20261203" && echo "backup: $T.orig-20261203"
  "$PY" - "$T" <<'PY'
import sys
p = sys.argv[1]; s = open(p).read()
anchor = '        candidates = [name]\n        if "/" not in name:\n            cached_alias = cls._find_cached_model_for_alias(name)'
assert s.count(anchor) == 1, f"anchor count {s.count(anchor)}"
patch = ('        # takeover fix 2026-12-03: a local directory is already a resolved snapshot.\n'
         '        # (Parallel-decode workers force offline mode and reach this method with the\n'
         '        # raw --tokenizer path; snapshot_download only accepts repo ids.)\n'
         '        if os.path.isdir(name):\n            return name\n') + anchor
s = s.replace(anchor, patch, 1)
if "\nimport os\n" not in s:
    s = s.replace("\nimport ", "\nimport os\nimport ", 1)
open(p, "w").write(s); print("patched _resolve_local_snapshot")
PY
fi
"$V/bin/python" -m py_compile "$T" && echo "compiles"
# local tokenizer copy (never read from Lustre during a gate)
mkdir -p "$TOKENIZER_LOCAL"
for f in tokenizer.json tokenizer_config.json vocab.json merges.txt special_tokens_map.json generation_config.json config.json; do
  [ -f "$MODEL/$f" ] && cp -n "$MODEL/$f" "$TOKENIZER_LOCAL/"; done
ls "$TOKENIZER_LOCAL" | tr '\n' ' '; echo
echo "aiperf: $("$AIPERF" --version 2>&1 | tail -1)"
echo "venv transformers: $("$V/bin/python" -c 'import transformers; print(transformers.__version__)' 2>&1 | tail -1)"
echo "tokenizer loads: $("$V/bin/python" -c "from transformers import AutoTokenizer; t=AutoTokenizer.from_pretrained('$TOKENIZER_LOCAL', trust_remote_code=True); print(type(t).__name__, len(t('hello world').input_ids))" 2>&1 | tail -1)"
